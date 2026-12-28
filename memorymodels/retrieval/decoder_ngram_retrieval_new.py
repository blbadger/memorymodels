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
from transformer_autoencoder import UnrolledAutoencodingTransformer, AbbreviatedModel
from torch.utils.data import DataLoader, BatchSampler, RandomSampler
from torch.utils.data import Sampler, DistributedSampler
import faiss

class RetrievalTransformer(nn.Module):

	def __init__(self, model, pad_token_id=1, padding_side='right', ngram_size=7):
		super().__init__()
		if not isinstance(model.encoder, LlamaModel):
			self.wte = model.wte
		else:
			self.wte = None

		self.encoder = model.encoder
		# freeze the encoder
		for name, param in self.encoder.named_parameters():
			param.requires_grad = False

		# trainable decoder
		self.decoder = model.decoder
		self.ngram_size = ngram_size
		self.pad_token_id = pad_token_id
		self.padding_side = padding_side

	def select_ngram(self, input_ids):
		# expects inputs to be of shape [b, t]
		cumul_alltrain_unfrozenauto_7gram_decoder_e32_1024_n1_c256_b4x4x2rample_index = random.randint(1, input_ids.shape[0]-1) # the first sample will be replaced with the input embedding
		ngram_index = random.randint(0, input_ids.shape[1] - self.ngram_size)
		sample_ngram = input_ids[sample_index, ngram_index: ngram_index + self.ngram_size]
		return sample_index, sample_ngram, ngram_index
        
	def forward(self, input_ids, attention_mask, embeddings, labels=None, **kwargs):
		if input_ids.dim() > 2:
			input_ids = input_ids.squeeze(0) # p b t -> b t
		matching_index, sample_ngram, ngram_index = self.select_ngram(input_ids)
		
		input_ids = self.mutate_inputs(input_ids, matching_index, sample_ngram, sample_index, ngram_index)
		
		pad_ngram = (torch.ones(input_ids.shape[1] - self.ngram_size) * self.pad_token_id).to(torch.long).to(input_ids.device)
		pad_attention = torch.zeros
		if self.padding_side == 'right':
			sample_ngram = torch.cat((sample_ngram, pad_ngram), dim=0)
			attention_ngram = torch.cat((torch.ones(self.ngram_size, dtype=torch.long), torch.zeros(input_ids.shape[1] - self.ngram_size, dtype=torch.long)), dim=0).to(input_ids.device)
		elif self.padding_side == 'left':
			sample_ngram = torch.cat((pad_ngram, sample_ngram), dim=0)
			attention_ngram = torch.cat((torch.zeros(input_ids.shape[1] - self.ngram_size, dtype=torch.long), torch.ones(self.ngram_size, dtype=torch.long)), dim=0).to(input_ids.device)

		if self.wte:
			sample_ngram = self.wte(sample_ngram)
		sample_ngram_embedding = self.encoder(sample_ngram)
		embeddings[0] = sample_ngram_embedding # zeroth batch element is the query phrase
		output = self.decoder(embeddings)
		loss = self.cel(output, labels)
		return loss, output

class RetrievalAutoencoderTransformer(nn.Module):

	def __init__(self, 
		model, 
		custom_decoder=None, 
		encoder_dim=512, 
		decoder_dim=512, 
		embed_comparison=256, 
		pad_ngram=True, 
		pad_token_id=1, 
		padding_side='left', 
		ngram_size=7, 
		freeze_encoder=True, 
		train_embedder=False, 
		similar_data=False,
		mutate_data=False,
		train_dataset=None
		):
		super().__init__()
		if not isinstance(model.encoder, LlamaModel):
			self.wte = model.wte
		else:
			self.wte = None

		self.encoder = model.encoder
		self.lm_head = model.lm_head
		# freeze the encoder
		if freeze_encoder:
			for name, param in self.encoder.named_parameters():
				param.requires_grad = False

		# trainable decoder
		if custom_decoder:
			self.decoder = custom_decoder
		else:
			self.decoder = model.decoder
		self.projection = None
		if encoder_dim != decoder_dim:
			self.projection = nn.Linear(encoder_dim, decoder_dim, bias=True)
		self.ngram_size = ngram_size
		self.pad_token_id = pad_token_id
		self.padding_side = padding_side
		self.retrieval_head = nn.Linear(decoder_dim, 1, bias=True)
		self.cel = torch.nn.CrossEntropyLoss()
		self.embed_comparison = embed_comparison
		self.pad_ngram=pad_ngram
		self.train_embedder = train_embedder
		self.similar_data = similar_data
		self.mutate_data = mutate_data
		self.train_dataset = train_dataset
		self.count = 0

	def select_ngram(self, input_ids):
		# expects inputs to be of shape [b, t]
		sample_index = random.randint(1, input_ids.shape[0]-1) # the first sample will be replaced with the input embedding
		ngram_index = random.randint(0, input_ids.shape[1] - self.ngram_size)
		sample_ngram = input_ids[sample_index, ngram_index: ngram_index + self.ngram_size]
		return sample_index, sample_ngram, ngram_index

	def _mutate_inputs(self, input_ids, corruption_frequency=0.05): 
		starting_input = input_ids[0]
		random_tokens = torch.permute(input_ids[0]) # sample tokens in-distribution to input mask =
		mask = torch.rand(input_ids.shape, device=input_ids.device) < corruption_frequency
		input_ids = torch.where(mask, random_tokens, input_ids) 
		return input_ids
	
	def mutate_inputs(self, input_ids, matching_index, sample_ngram, sample_index, ngram_index, permute_ngram=True):
                sample = input_ids[matching_index]
                samples = sample.repeat(input_ids.shape[0], 1)
                unique_tokens = 1 
    
                # random insertion into ngram
                if not permute_ngram:
                        samples[:, ngram_index:ngram_index+unique_tokens] = torch.randint(1000, 6000, (input_ids.shape[0],unique_tokens))
  
                # random permutations of ngram
                else:
                        indices = torch.rand((input_ids.shape[0], self.ngram_size)).argsort(dim=1).to(sample.device)
                        samples[:, ngram_index:ngram_index+self.ngram_size] = torch.gather(samples[:, ngram_index:ngram_index+self.ngram_size], dim=1, index=indices)
    
                # reassign query ngram
                sample_ngram = samples[matching_index, ngram_index:ngram_index + self.ngram_size] 
                input_ids = samples.to(input_ids.device).to(input_ids.dtype)
                return input_ids
 
	def forward(self, input_ids, attention_mask=None, embeddings=None, labels=None, **kwargs):
		self.count += 1
		if self.count > 10000:
			self.train_embedder=True
		
		if input_ids.dim() > 2:
			input_ids = input_ids.squeeze(0) # p b t -> b t
		n_microbatches = input_ids.shape[0] // self.embed_comparison
		all_indices, all_ngrams = [], []
		all_embeddings = []
		if self.mutate_data:
			input_ids = self.mutate_inputs(input_ids)

		for n in range(n_microbatches):
			microbatch = input_ids[n*self.embed_comparison:n*self.embed_comparison+self.embed_comparison, :]

			# Form a dataset of similar inputs
			if self.similar_data:
				batch_size = microbatch.shape[0]
				_, examples = train_dataset.get_nearest_examples("embeddings", embeddings[0].cpu().numpy(), self.embed_comparison-1)
				microbatch[1:] = torch.tensor(examples['input_ids']).to(input_ids.device).to(input_ids.dtype)
				embeddings[n*self.embed_comparison+1:n*self.embed_comparison+self.embed_comparison, :] = torch.tensor(examples['embeddings']).to(embeddings.dtype).to(embeddings.device)
				microbatch_labels = torch.tensor(examples['input_ids'])
				#attention_mask[n*self.embed_comparison+1:(n+1)*self.embed_comparison, :] = torch.tensor(examples['attention_mask']).to(attention_mask.device).to(attention_mask.dtype)
			matching_index, sample_ngram, ngram_index = self.select_ngram(microbatch)
			if self.mutate_data:
				input_ids = self.mutate_inputs(microbatch, matching_index, sample_ngram, sample_index, ngram_index) 
				with torch.no_grad():
					embeddings = self.encoder(self.wte(microbatch))[:, -1, :]
				all_embeddings.append(embeddings)

			if self.pad_ngram:
				pad_ngram = (torch.ones(input_ids.shape[1] - self.ngram_size) * self.pad_token_id).to(torch.long).to(input_ids.device)
				if self.padding_side == 'right':
					sample_ngram = torch.cat((sample_ngram, pad_ngram), dim=0)
					attention_ngram = torch.cat((torch.ones(self.ngram_size, dtype=torch.long), torch.zeros(input_ids.shape[1] - self.ngram_size, dtype=torch.long)), dim=0).to(input_ids.device)
				elif self.padding_side == 'left':
					sample_ngram = torch.cat((pad_ngram, sample_ngram), dim=0)
					attention_ngram = torch.cat((torch.zeros(input_ids.shape[1] - self.ngram_size, dtype=torch.long), torch.ones(self.ngram_size, dtype=torch.long)), dim=0).to(input_ids.device)

			if self.train_embedder:
				embeddings = self.encoder(self.wte(microbatch))[:, -1, :]
				all_embeddings.append(embeddings)

			all_indices.append(matching_index)
			all_ngrams.append(sample_ngram)

		all_ngrams = torch.stack((all_ngrams), dim=0).to(input_ids.device)
		if self.wte:
			all_ngrams = self.wte(all_ngrams)
		sample_embeddings = self.encoder(all_ngrams) if isinstance(self.encoder, AbbreviatedModel) else self.encoder(all_ngrams).last_hidden_state
		sample_embeddings = sample_embeddings[:, -1, :] 
		embedding_swap_indices = [n*self.embed_comparison for n in range(n_microbatches)]
		if all_embeddings:
			embeddings = torch.cat((all_embeddings), dim=0).to(input_ids.device)
		embeddings[embedding_swap_indices] = sample_embeddings
		
		# reshape embeddings into minibatches
		embeddings = rearrange(embeddings, '(b c) h -> b c h', c=self.embed_comparison)

		# label reassignment
		labels = torch.tensor(all_indices, dtype=torch.long).unsqueeze(1).to(input_ids.device)
		if self.projection:
			embeddings = self.projection(embeddings)
		if isinstance(self.decoder, AbbreviatedModel):
			output = self.decoder(embeddings)
		else:
			output = self.decoder(inputs_embeds=embeddings).last_hidden_state # assumes a LlamaModel
		output = self.retrieval_head(output)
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
	if isinstance(autoencoder.encoder, AbbreviatedModel):
		x = autoencoder.wte(x)
		x = autoencoder.encoder(x).to('cpu')
	else:
		x = autoencoder.encoder(x).last_hidden_state.to('cpu')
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
	n_layers = 8
	n_heads = 4
	n_context = tokenized_length
	ngram = 7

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
	embed_comparison = 32

	# loads a pretrained (on FineWeb) CLM model
	#model = LlamaForCausalLM(configuration)
	#load_model(model, f"{checkpoint_root}/fineweb_training/fineweb_llama_n16_h4_b32/checkpoint-200000/model.safetensors")
	#encoder = model.model #LlamaModel object
	
	decoder_layers = 8
	decoder_dim = 1024
	decoder_config_kwargs = { 
                'hidden_size':decoder_dim,
                'intermediate_size': 4*dim,
                'num_hidden_layers': decoder_layers,
                'num_attention_heads': n_heads,
                'vocab_size': vocab_size
        }
	decoder_config = LlamaConfig(**decoder_config_kwargs)
	decoder_model = AbbreviatedModel(LlamaForCausalLM(configuration), tokenized_length=embed_comparison)
	#autoencoder = UnrolledAutoencodingTransformer(vocab_size, dim, encoder, decoder_model, tokenized_length=tokenized_length, compression=1, freeze_encoder=False)

	train_path = f"{data_root}/fineweb-edu-tokenized-train-lpad-c512" 
	test_path = f"{data_root}/fineweb-edu-tokenized-train-lpad-c512"

	dim = 512
	encoder_model = AbbreviatedModel(LlamaForCausalLM(configuration), tokenized_length=tokenized_length)
	decoder_model = AbbreviatedModel(LlamaForCausalLM(configuration), tokenized_length=tokenized_length)
	autoencoder = UnrolledAutoencodingTransformer(vocab_size, dim, encoder_model, decoder_model, tokenized_length=tokenized_length, compression=1, freeze_encoder=False).to(device)
	original_encoder = autoencoder.state_dict()
	load_model(autoencoder, '/home/bbadger/Desktop/fineweb_autoencoding_transformer_512c1_d512_n8_c256_b32x4/checkpoint-200000/model.safetensors')
	decoder = LlamaModel(decoder_config)
	similar_data = False
	mutate_data = False
	model = RetrievalAutoencoderTransformer(autoencoder, 
		encoder_dim=dim, 
		decoder_dim=decoder_dim, 
		custom_decoder=decoder, 
		ngram_size=ngram, 
		embed_comparison=embed_comparison, 
		padding_side='left', 
		pad_token_id=tokenizer.pad_token_id, 
		freeze_encoder=False, 
		train_embedder=False, 
		similar_data=similar_data,
		mutate_data=mutate_data,
	)

	datasets.config.IN_MEMORY_MAX_SIZE = 10 * 1024**3
	rank = int(os.environ["RANK"])
	world_size = int(os.environ["WORLD_SIZE"])
	autoencoder = torch.compile(autoencoder).to(rank)
	train_dataset = load_from_disk(train_path).take(1000000).map(half_data, batched=False, num_proc=16).map(embed_data, batched=True, batch_size=256) # 1000000
	test_dataset = load_from_disk(test_path).take(50000).map(half_data, batched=False, num_proc=16).map(embed_data, batched=True, batch_size=256)
	
	train_dataset = train_dataset.cast_column("embeddings", Sequence(Value("float32"), length=512))	
	train_dataset = train_dataset.with_format("torch", columns=["input_ids", "embeddings"], output_all_columns=False)
	test_dataset = test_dataset.cast_column("embeddings", Sequence(Value("float32"), length=512))
	test_dataset = test_dataset.with_format("torch", columns=["input_ids", "embeddings"], output_all_columns=False)
	if similar_data:
		train_dataset.add_faiss_index(column="embeddings", metric_type=faiss.METRIC_INNER_PRODUCT, string_factory="HNSW32")
		test_dataset.add_faiss_index(column="embeddings", metric_type=faiss.METRIC_INNER_PRODUCT, string_factory="HNSW32")
	
	print ('dataset loaded and processed')
	tokenizer.pad_token = tokenizer.eos_token
	pad_token = int(tokenizer.encode(tokenizer.pad_token)[-1])

	batch_size = 4
	total_sample_size = batch_size * embed_comparison
	n_devices = 4

	# get number of devices (assumes that all visible devices are used for training)
	if torch.cuda.is_available():
		n_devices = torch.cuda.device_count()

	# descriptive name for output
	output_dir = f'{checkpoint_root}/fineweb_curricumul_alltrain_unfrozenauto_{ngram}gram_decoder_e32\
_{decoder_dim}\
_n{decoder_layers}\
_c{tokenized_length}_b{batch_size}x{n_devices}x2'

	training_arguments = transformers.TrainingArguments(
		num_train_epochs=2,
		per_device_train_batch_size=total_sample_size,
		per_device_eval_batch_size=total_sample_size,
		gradient_accumulation_steps=1,
		warmup_steps=500,
		eval_steps=10000,
		save_steps=10000,
		logging_steps=500,
		learning_rate=1e-4,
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
		dataloader_persistent_workers=True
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

	trainer = BatchedTrainer(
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
