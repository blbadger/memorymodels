import torch
from einops import rearrange
import transformers
from transformers import LlamaConfig, LlamaForCausalLM, LlamaModel, AutoTokenizer
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from safetensors.torch import load_model, safe_open
import random
import threading
import os
from dotenv import load_dotenv
import warnings
import datasets
from datasets import load_from_disk

from transformer_autoencoder import UnrolledAutoencodingTransformer, AbbreviatedModel
from memory_transformer import VariableMemoryTransformer
from accuracy import infonce_accuracy, preprocess_embeddings_for_metrics


class RetrievalTransformer(nn.Module):

	def __init__(self, model, pad_token_id=1, padding_side='right', nbag_size=7):
		super().__init__()
		self.model = model.model if isinstance(model, LlamaForCausalLM) else model
		self.nbag_size = nbag_size
		self.pad_token_id = pad_token_id
		self.padding_side=padding_side

	def select_nbag(self, input_ids):
		# expects inputs to be of shape [b, t]
		sample_index = torch.randint(1, input_ids.shape[0]-1, (1,)) # the first sample will be replaced with the input
		random_bag = torch.randperm(input_ids.shape[-1])[:self.nbag_size]
		sample_nbag = input_ids[sample_index, random_bag]
		return sample_index, sample_nbag

	def forward(self, input_ids, attention_mask, labels=None, **kwargs):
		if input_ids.dim() > 2:
			input_ids = input_ids.squeeze(0) # p b t -> b t
		matching_index, sample_ngram = self.select_nbag(input_ids)
		pad_ngram = (torch.ones(input_ids.shape[1] - self.nbag_size) * self.pad_token_id).to(torch.long).to(input_ids.device)
		pad_attention = torch.zeros
		if self.padding_side == 'right':
			sample_ngram = torch.cat((sample_ngram, pad_ngram), dim=0)
			attention_ngram = torch.cat((torch.ones(self.nbag_size, dtype=torch.long), torch.zeros(input_ids.shape[1] - self.nbag_size, dtype=torch.long)), dim=0).to(input_ids.device)
		elif self.padding_side == 'left':
			sample_ngram = torch.cat((pad_ngram, sample_ngram), dim=0)
			attention_ngram = torch.cat((torch.zeros(input_ids.shape[1] - self.nbag_size, dtype=torch.long), torch.ones(self.nbag_size, dtype=torch.long)), dim=0).to(input_ids.device)

		input_ids[0] = sample_ngram # zeroth batch element is the query phrase
		attention_mask[0] = attention_ngram
		x = self.model(input_ids, attention_mask=attention_mask).last_hidden_state
		embedding_indices = -1
		if not self.training:
			loss = infonce_accuracy(x[:, -1, :], matching_index)
		else:
			loss = infoNCEloss(x, matching_index=matching_index, embedding_index=embedding_indices)

		return loss, x

class RetrievalAutoencoderTransformer(nn.Module):

	def __init__(self, model, pad_token_id=1, padding_side='right', nbag_size=7):
		super().__init__()
		if not isinstance(model.encoder, LlamaModel):
			self.wte = model.wte
		else:
			self.wte = None

		self.model = model.encoder 
		self.nbag_size = nbag_size
		self.pad_token_id = pad_token_id
		self.padding_side = padding_side

	def select_nbag(self, input_ids):
		# expects inputs to be of shape [b, t]
		sample_index = random.randint(1, input_ids.shape[0]-1) # the first sample will be replaced with the input
		random_bag = torch.randperm(input_ids.shape[-1])[:self.nbag_size]
		sample_nbag = input_ids[sample_index, random_bag]
		return sample_index, sample_nbag


	def forward(self, input_ids, attention_mask, labels=None, **kwargs):
		if input_ids.dim() > 2:
			input_ids = input_ids.squeeze(0) # p b t -> b t
		matching_index, sample_nbag = self.select_nbag(input_ids)
		pad_nbag = (torch.ones(input_ids.shape[1] - self.nbag_size) * self.pad_token_id).to(torch.long).to(input_ids.device)
		pad_attention = torch.zeros
		if self.padding_side == 'right':
			sample_nbag = torch.cat((sample_nbag, pad_nbag), dim=0)
			attention_nbag = torch.cat((torch.ones(self.nbag_size, dtype=torch.long), torch.zeros(input_ids.shape[1] - self.nbag_size, dtype=torch.long)), dim=0).to(input_ids.device)
		elif self.padding_side == 'left':
			sample_ngram = torch.cat((pad_nbag, sample_ngram), dim=0)
			attention_nbag = torch.cat((torch.zeros(input_ids.shape[1] - self.nbag_size, dtype=torch.long), torch.ones(self.nbag_size, dtype=torch.long)), dim=0).to(input_ids.device)

		input_ids[0] = sample_nbag # zeroth batch element is the query phrase
		attention_mask[0] = attention_nbag
		if self.wte:
			x = self.wte(input_ids)
		else:
			x = input_ids
		x = self.model(x) # no attention mask for autoencoder training
		embedding_indices = -1
		if not self.training:
			loss = infonce_accuracy(x[:, -1, :], matching_index)
		else:
			loss = infoNCEloss(x, matching_index=matching_index, embedding_index=embedding_indices)
		return loss, x


def infoNCEloss(output, matching_index=None, embedding_index=-2, temp=0.02):
	"""
	Implements Noise-Contrastive Loss. Assumes that there is one positive pair per batch and all 
	the rest are negative samples.

	args:
		output: torch.tensor, shape [batch, token, embedding]

	kwargs:
		matching_index: Optional[None, int], integer index of correct retrieval match
		embedding_index: Union[int, arr[int]], index or indicies of the last non-pad token
	"""
	if not isinstance(embedding_index, int):
		query_embedding = output[0, embedding_index[0], :].unsqueeze(0)
		match_embedding = output[matching_index, embedding_index[matching_index], :]
		other_embeddings = []
		for i in range(1, matching_index):
			other_embeddings.append(output[i, embedding_index[i], :])
		for i in range(matching_index+1, len(output)):
			other_embeddings.append(output[i, embedding_index[i], :])
		nonmatch_embeddings = torch.stack(other_embeddings)

	else:
		query_embedding = output[0, embedding_index, :].unsqueeze(0) # b t e shape
		match_embedding = output[matching_index, embedding_index, :]
		nonmatch_embeddings = torch.cat((output[1:matching_index, embedding_index, :], output[matching_index+1:, embedding_index, :]), dim=0)

	cosine_sim = torch.nn.CosineSimilarity(dim=1)
	codists = torch.exp((1/temp)*cosine_sim(query_embedding, match_embedding)) # temperature=0.01
	nondists = torch.sum(torch.exp((1/temp)*cosine_sim(query_embedding, nonmatch_embeddings)))
	loss = -torch.sum(torch.log(codists / (codists + nondists)))
	return loss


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
	n_heads = 4
	n_context = tokenized_length
	nbag = 7

	vocab_size = len(tokenizer)
	llama_config_kwargs = {
	    'hidden_size':dim,
	    'intermediate_size': 4*dim,
	    'num_hidden_layers': n_layers,
	    'num_attention_heads': n_heads,
	    'vocab_size': vocab_size
	}
	print (llama_config_kwargs)
	# Initializing a LLaMA model
	configuration = LlamaConfig(**llama_config_kwargs)

	# loads a pretrained (on FineWeb) CLM model
	model = LlamaForCausalLM(configuration)
	load_model(model, f"{checkpoint_root}/fineweb_training/fineweb_llama_n16_h4_b32/checkpoint-200000/model.safetensors")

	#model = VariableMemoryTransformer(vocab_size, 512, 512, n_layers, n_context, n_heads=n_heads, n_chunks=4, fixed_memory=True, frozen_encoder=None, no_memory=False, copy=True, blank_copy=False)

	#load_model(model, f"{checkpoint_root}/fineweb_copy_memtrans_c256x4_512c1_d512_n16_c256_b8x4x2/checkpoint-100000/model.safetensors")

	model = RetrievalTransformer(model, nbag_size=nbag, padding_side='right', pad_token_id=tokenizer.pad_token_id)

	train_path = f"{data_root}/fineweb-edu-tokenized-train-c512-8k"
	test_path = f"{data_root}/fineweb-edu-tokenized-test-c512-8k"
	# datasets.config.IN_MEMORY_MAX_SIZE = 1e9
	# train_dataset = load_from_disk(train_path)
	# test_dataset = load_from_disk(test_path)
	#decoder_dim=512
	
	#encoder_model = AbbreviatedModel(LlamaForCausalLM(configuration), tokenized_length=tokenized_length)
	#decoder_model = AbbreviatedModel(LlamaForCausalLM(configuration), tokenized_length=tokenized_length)
	#autoencoder = UnrolledAutoencodingTransformer(vocab_size, dim, encoder_model, decoder_model, tokenized_length=tokenized_length, compression=1, freeze_encoder=False)
	#load_model(autoencoder, '/home/bbadger/Desktop/fineweb_autoencoding_transformer_512c1_d512_n8_c256_b32x4/checkpoint-200000/model.safetensors')
	#model = RetrievalAutoencoderTransformer(autoencoder, nbag_size=nbag, padding_side='right', pad_token_id=tokenizer.pad_token_id)

	def half_data(example):
	    example['input_ids'] = example['input_ids'][:256]
	    if 'attention_mask' in example:
	        example['attention_mask'] = example['attention_mask'][:256]
	    return example

	datasets.config.IN_MEMORY_MAX_SIZE = 1e9 
	train_dataset = load_from_disk(train_path).take(50000).map(half_data, batched=False, num_proc=16)
	test_dataset = load_from_disk(test_path).map(half_data, batched=False, num_proc=16)

	tokenizer.pad_token = tokenizer.eos_token
	pad_token = int(tokenizer.encode(tokenizer.pad_token)[-1])

	batch_size = 128
	n_devices = 4

	# get number of devices (assumes that all visible devices are used for training)
	if torch.cuda.is_available():
	    n_devices = torch.cuda.device_count()

	# descriptive name for output
	output_dir = f'{checkpoint_root}/fineweb_pretrainedclm_{nbag}bag_infonce\
_{dim}\
_n{n_layers}\
_c{tokenized_length}_b{batch_size}x{n_devices}'

	training_arguments = transformers.TrainingArguments(
		num_train_epochs=2,
		per_device_train_batch_size=batch_size,
		per_device_eval_batch_size=batch_size,
		warmup_steps=500,
		eval_steps=1000,
		save_steps=10000,
		logging_steps=500,
		gradient_accumulation_steps=1,
		learning_rate=1e-4,
		fp16=True,
		eval_strategy='steps',
		output_dir=output_dir,
		optim='adamw_torch',
		overwrite_output_dir=True,
		save_safetensors=True,
		max_steps=200000,
		torch_compile=True,
		report_to='none'
	)

	trainer = transformers.Trainer(
		model=model,
		train_dataset=train_dataset,
		eval_dataset=test_dataset,
		args=training_arguments,
		data_collator=transformers.DataCollatorForLanguageModeling(tokenizer, mlm=False),
		#compute_metrics = infonce_accuracy,
		#preprocess_logits_for_metrics=preprocess_embeddings_for_metrics
	)

	trainer.train()
