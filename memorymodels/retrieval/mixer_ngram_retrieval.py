import torch
from einops import rearrange
import transformers
from transformers import AutoTokenizer
import torch.nn as nn
from datasets import load_dataset
import json
import numpy as np
import random
from safetensors.torch import safe_open
from tqdm import tqdm

import torch
from einops import rearrange
import transformers
from transformers import LlamaConfig, LlamaForCausalLM, LlamaModel, AutoTokenizer, BertConfig, BertModel
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, Trainer
from safetensors.torch import load_model, safe_open
import random
import threading
import os
from dotenv import load_dotenv
import warnings
import datasets
from datasets import load_from_disk, Features, Sequence, Value
import shutil
from .transformer_autoencoder import UnrolledAutoencodingTransformer, AbbreviatedModel
from torch.utils.data import DataLoader, BatchSampler, RandomSampler
from torch.utils.data import Sampler, DistributedSampler

from ..mixer_autoencoder import AutoencodingMixer, MixerBlock
from ..mixer_clm_compiled import LanguageMixer as CompLanguageMixer

class LanguageMixer(nn.Module):

	def __init__(self, n_vocab, dim, depth, tie_weights=False):
		super().__init__()
		self.wte = nn.Embedding(n_vocab, dim)
		self.mixerblocks = nn.ModuleList(
			[MixerBlock(
				dim = dim,
				length = tokenized_length,
				)
			for i in range(depth)]
			).to(device)
		self.lm_head = nn.Linear(dim, n_vocab, bias=False)
		if tie_weights:
			self.wte.weight = self.lm_head.weight
		self.cel = nn.CrossEntropyLoss()

	def forward(self, input_ids, labels=None):
		x = input_ids
		x = x.to(device)
		x = self.wte(x)
		for block in self.mixerblocks:
			x = block(x)
		output = x
		return output

class BidirectionalMixerBlock(nn.Module):

	def __init__(self, dim, length):
		super().__init__()
		self.patch_layernorm = nn.LayerNorm(dim)
		self.seq_layernorm = nn.LayerNorm(dim)
		self.dim = dim
		self.length = length
		self.patch_ff = FeedForward(dim)
		self.conv = nn.Conv1d(length, length, 1)

	def forward(self, x: torch.tensor):
		if x.dim() > 3:
			x = rearrange(x, 'b p t f -> (b p) t f')

		residual = x
		x = self.seq_layernorm(x)
		x = self.conv(x) + residual
		residual = x
		x = self.patch_layernorm(x)
		x = self.patch_ff(x) + residual
		return x


class RetrievalMixer(nn.Module):

	def __init__(self, dim, depth, n_samples, kernel=1):
		super().__init__()
		self.mixerblocks = nn.ModuleList(
			[MixerBlock(
				dim = dim,
				length = n_samples,
				causal=False,
				kernel=kernel
				)
			for i in range(depth)]
			).to(device)
		self.retrieval_head = nn.Linear(dim, 1, bias=True)
		self.cel = nn.CrossEntropyLoss()

	def forward(self, input_ids, labels=None):
		# input_ids shape: [query_emb, target_emb_1, target_emb_2,...]
		# labels have dim (input_ids-1) and are one-hot
		x = input_ids
		x = x.to(device)
		# look up tensors for each index
		for block in self.mixerblocks:
			x = block(x)
		output = self.retrieval_head(x)
		target_output = output # output[..., 1:, :].contiguous() # first output is from query
		#labels = torch.unsqueeze(labels, 1) # or target_output = torch.squeeze(target_output, dim=-1)
		loss = self.cel(target_output, labels) # compare predicted to actual match
		return loss, target_output


class RetrievalAutoencoderMixer(nn.Module):

	def __init__(self, model, decoder_dim=512, encoder_dim=512, custom_decoder=None, embed_comparison=256, pad_ngram=True, pad_token_id=1, padding_side='left', ngram_size=7, freeze_encoder=True):

		super().__init__()
		self.wte = model.wte
		if isinstance(model, CompLanguageMixer):
			self.encoderblocks = model.mixerblocks
		else:
			self.encoderblocks = model.encoderblocks
		self.lm_head = model.lm_head
		if freeze_encoder:	
			# freeze the encoder
			for name, param in self.encoderblocks.named_parameters():
				param.requires_grad = False
			for name, param in self.wte.named_parameters():
				param.requires_grad = False
		# trainable decoder
		if custom_decoder:
			self.decoder = custom_decoder
		else:
			self.decoder = model.decoder
		self.ngram_size = ngram_size
		self.pad_token_id = pad_token_id
		self.padding_side = padding_side
		self.retrieval_head = nn.Linear(decoder_dim, 1, bias=False)
		self.cel = torch.nn.CrossEntropyLoss()
		self.embed_comparison = embed_comparison
		self.pad_ngram=pad_ngram
		self.counter = 0
		if encoder_dim != decoder_dim:
			self.bridge_proj = nn.Linear(encoder_dim, decoder_dim)

	def select_ngram(self, input_ids):
		# expects inputs to be of shape [b, t]
		sample_index = random.randint(1, input_ids.shape[0]-1) # the first sample will be replaced with the input embedding
		ngram_index = random.randint(0, input_ids.shape[1] - self.ngram_size)
		sample_ngram = input_ids[sample_index, ngram_index: ngram_index + self.ngram_size]
		return sample_index, sample_ngram

	def forward(self, input_ids, attention_mask=None, embeddings=None, labels=None, **kwargs):
		if self.training:
			self.counter += 1
		if self.counter < 20000:
			cos_decay = (np.cos(self.counter / 20000 * np.pi)+1)/2
		else:
			cos_decay = 0
		self.ngram_size = int(max(0, 256 * cos_decay))
		self.ngram_size = max(self.ngram_size, 7)
		if input_ids.dim() > 2:
			input_ids = input_ids.squeeze(0) # p b t -> b t
		n_microbatches = input_ids.shape[0] // self.embed_comparison
		all_indices, all_ngrams = [], []
		for n in range(n_microbatches):
			matching_index, sample_ngram = self.select_ngram(input_ids[n*self.embed_comparison:n*self.embed_comparison+self.embed_comparison, :])
			if self.pad_ngram:
				pad_ngram = (torch.ones(input_ids.shape[1] - self.ngram_size) * self.pad_token_id).to(torch.long).to(input_ids.device)
				if self.padding_side == 'right':
					sample_ngram = torch.cat((sample_ngram, pad_ngram), dim=0)
				elif self.padding_side == 'left':
					sample_ngram = torch.cat((pad_ngram, sample_ngram), dim=0)

			all_indices.append(matching_index)
			all_ngrams.append(sample_ngram)

		all_ngrams = torch.stack((all_ngrams), dim=0).to(input_ids.device)
		if self.wte:
			sample_embeddings = self.wte(all_ngrams)
		for block in self.encoderblocks:
			sample_embeddings = block(sample_embeddings) # shape [b t e]
		sample_embeddings = sample_embeddings[:, -1, :]  # [:, -1, :]
		embedding_swap_indices = [n*self.embed_comparison for n in range(n_microbatches)]
		embeddings[embedding_swap_indices] = sample_embeddings
		# reshape embeddings into minibatches
		embeddings = rearrange(embeddings, '(b c) h -> b c h', c=self.embed_comparison)
		# label reassignment
		labels = torch.tensor(all_indices, dtype=torch.long).to(input_ids.device)
		labels -= 1 # no score on query
		embeddings = self.bridge_proj(embeddings)
		#_, output = self.decoder(embeddings, labels=labels) # for innate loss calc
		for block in self.decoder.mixerblocks:
			embeddings = block(embeddings)
		output = self.retrieval_head(embeddings).squeeze(-1) # shape [b c]
		output = output[:, 1:] # no score on query
		#print (torch.argmax(output, dim=1))	
		if not self.training:
			# top-1 retrieval accuracy metric
			predicted_matches = torch.argmax(output, dim=1)
			correct_samples = torch.where(predicted_matches==labels, 1, 0).to(torch.long)
			loss = torch.sum(correct_samples) / n_microbatches
		else:
			loss = self.cel(output, labels)
		return loss, output


def half_data(example):
	example['input_ids'] = example['input_ids'][256:]
	if 'attention_mask' in example:
		example['attention_mask'] = example['attention_mask'][256:]
	return example

@torch.no_grad()
def embed_data(example):
	x = torch.tensor(example['input_ids']).to(rank)
	x = autoencoder.wte(x)
	if isinstance(autoencoder._orig_mod, CompLanguageMixer):
		for i in range(len(autoencoder.mixerblocks)):
			x = autoencoder.mixerblocks[i](x)
	else:
		for i in range(len(autoencoder.encoderblocks)):
			x = autoencoder.encoderblocks[i](x)
	x = x.to('cpu')
	x = x.numpy().astype("float32")
	# x has shape [b, t, e]
	example['embeddings'] = x[:, -1, :]
	return example

if __name__ == '__main__':
	device = 'cuda' if torch.cuda.is_available() else 'cpu'
	warnings.filterwarnings(action='ignore')
	load_dotenv()
	checkpoint_root = os.getenv('CHECKPOINT_ROOT')
	data_root = os.getenv('DATA_ROOT')

	# random inits different for each GPU
	local_rank = threading.get_ident() % 1231
	torch.manual_seed(local_rank)
	random.seed(local_rank) 
	torch.cuda.manual_seed(local_rank)

	tokenizer = AutoTokenizer.from_pretrained(f"{data_root}/tokenizer_fineweb_8k")
	tokenizer.pad_token = tokenizer.eos_token

	tokenized_length = 256
	dim = 512
	n_layers = 16
	n_heads = 0
	n_context = tokenized_length
	ngram = 255
	kernel = 4

	vocab_size = len(tokenizer)
	n_vocab = len(tokenizer)
	embed_comparison = 32
	
	compression = 1
	decoder_dim = 512
	encoder_dim = 512
	autoencoder = AutoencodingMixer(n_vocab, encoder_dim, n_layers, tokenized_length, compression=compression, n_heads=n_heads, kernel=kernel, unroll=True, random=False, frozen_encoder=None, clm_encoder=False)
	load_model(autoencoder, '/home/bbadger/Desktop/fineweb_autoencoding_mixer_512c1_d512_n16_c256_b32x4/checkpoint-200001/model.safetensors')
	
	#autoencoder = CompLanguageMixer(n_vocab, encoder_dim, n_layers, tokenized_length, n_heads=n_heads, kernel=kernel)
	#load_model(autoencoder, '/home/bbadger/Desktop/fineweb_mixer_512c1_d512_n16_c256_b32x4/checkpoint-200000/model.safetensors')
	decoder_layers = 16
	decoder_dim = 1024
	decoder = RetrievalMixer(decoder_dim, decoder_layers, embed_comparison, kernel=kernel)
	model = RetrievalAutoencoderMixer(autoencoder, encoder_dim=encoder_dim, decoder_dim=decoder_dim, custom_decoder=decoder, ngram_size=ngram, embed_comparison=embed_comparison, padding_side='left', pad_token_id=tokenizer.pad_token_id, freeze_encoder=False).to(device)

	train_path = f"{data_root}/fineweb-edu-tokenized-train-lpad-c512"
	test_path = f"{data_root}/fineweb-edu-tokenized-test-lpad-c512"
	
	datasets.config.IN_MEMORY_MAX_SIZE = 10 * 1024**3
	rank = int(os.environ["RANK"])
	world_size = int(os.environ["WORLD_SIZE"])
	autoencoder = torch.compile(autoencoder).to(rank)
	train_dataset = load_from_disk(train_path).take(1000000).map(half_data, batched=False, num_proc=16).map(embed_data, batched=True, batch_size=256) # 1000000
	test_dataset = load_from_disk(test_path).take(50000).map(half_data, batched=False, num_proc=16).map(embed_data, batched=True, batch_size=256)

	train_dataset = train_dataset.cast_column("embeddings", Sequence(Value("float32"), length=512))	
	train_dataset = train_dataset.with_format("torch", columns=["embeddings", "input_ids"], output_all_columns=False)

	test_dataset = test_dataset.cast_column("embeddings", Sequence(Value("float32"), length=512))	
	test_dataset = test_dataset.with_format("torch", columns=["embeddings", "input_ids"], output_all_columns=False)
	
	tokenizer.pad_token = tokenizer.eos_token
	pad_token = int(tokenizer.encode(tokenizer.pad_token)[-1])

	batch_size = 64
	total_sample_size = batch_size * embed_comparison
	n_devices = 4

	# get number of devices (assumes that all visible devices are used for training)
	if torch.cuda.is_available():
		n_devices = torch.cuda.device_count()

	# descriptive name for output
	output_dir = f'{checkpoint_root}/fineweb_pretrainedauto_mixer_unfrozenenc_50kannealed_{ngram}gram_decoder_e32\
_{decoder_layers}\
_n{n_layers}\
_c{tokenized_length}_b{batch_size}x{n_devices}'

	training_arguments = transformers.TrainingArguments(
		num_train_epochs=2,
		per_device_train_batch_size=total_sample_size,
		per_device_eval_batch_size=total_sample_size,
		gradient_accumulation_steps=1,
		warmup_steps=500,
		eval_steps=10000,
		save_steps=10000,
		logging_steps=500,
		learning_rate=2e-4,
		fp16=True,
		eval_strategy='steps',
		output_dir=output_dir,
		optim='adamw_torch',
		overwrite_output_dir=True,
		save_safetensors=True,
		max_steps=200000,
		torch_compile=True,
		report_to='none',
		dataloader_num_workers=4,
		dataloader_pin_memory=True,
		dataloader_prefetch_factor=4,
		dataloader_persistent_workers=True,
		ignore_data_skip=True
	)

	class RepeatSampler(Sampler):
	    """Yields the base sampler's indices n_repeats times."""
	    def __init__(self, base, n_repeats):
	        self.base, self.n = base, n_repeats
	    def __iter__(self):
	        for _ in range(self.n):
	            yield from self.base
	    def __len__(self):
	        return len(self.base) * self.n

	class BatchedTrainer(Trainer):
	    def get_train_dataloader(self):
	        ds = self.train_dataset
	        sampler = DistributedSampler(
	            ds, num_replicas=self.args.world_size, rank=self.args.process_index,
	            shuffle=True, seed=self.args.seed,
	        )
	        return DataLoader(
	            ds,
	            sampler=BatchSampler(sampler, self.args.per_device_train_batch_size, drop_last=True),
	            batch_size=None,
	            num_workers=self.args.dataloader_num_workers,
	            pin_memory=self.args.dataloader_pin_memory,
	            prefetch_factor=self.args.dataloader_prefetch_factor,
	            persistent_workers=self.args.dataloader_persistent_workers,
	        )
	    def __get_eval_dataloader(self, eval_dataset=None):
		    ds = eval_dataset if eval_dataset is not None else self.eval_dataset
		    base = DistributedSampler(ds, num_replicas=self.args.world_size,
		                              rank=self.args.process_index, shuffle=False)
		    sampler = RepeatSampler(base, n_repeats=50)
		    return DataLoader(
		        ds,
		        sampler=BatchSampler(sampler, self.args.per_device_eval_batch_size, drop_last=False),
		        batch_size=None,
		        num_workers=self.args.dataloader_num_workers,
		        pin_memory=self.args.dataloader_pin_memory,
		        persistent_workers=True,
		        prefetch_factor=self.args.dataloader_prefetch_factor,
		    )

	trainer =BatchedTrainer(
		model=model,
		train_dataset=train_dataset,
		eval_dataset=test_dataset,
		args=training_arguments,
		data_collator=transformers.DataCollatorForLanguageModeling(tokenizer, mlm=False),
	)
	print (f"training model, saving to {output_dir}")
	# save driver code snapshot in checkpoint dir
	code_path = os.path.abspath(__file__)
	if not os.path.isdir(output_dir):
		os.mkdir(output_dir)
	shutil.copy(code_path, output_dir)

	trainer.train()
