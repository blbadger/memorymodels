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
from decoder_ngram_retrieval_new import  RetrievalAutoencoderTransformer, RetrievalTransformer
import faiss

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
	model = LlamaForCausalLM(configuration)
	load_model(model, f"{checkpoint_root}/fineweb_training/fineweb_llama_n16_h4_b32/checkpoint-200000/model.safetensors")
	encoder = model.model #LlamaModel object
	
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

	train_path = f"{data_root}/finemath-4-tokenized-train-c512-lpad-8k" 
	test_path = f"{data_root}/finemath-4-tokenized-test-c512-lpad-8k"

	decoder = LlamaModel(decoder_config)
	decoder_model = AbbreviatedModel(LlamaForCausalLM(configuration), tokenized_length=embed_comparison)
	autoencoder = UnrolledAutoencodingTransformer(vocab_size, dim, encoder, decoder_model, tokenized_length=tokenized_length, compression=1, freeze_encoder=False)
	rank = int(os.environ["RANK"])
	world_size = int(os.environ["WORLD_SIZE"])
	autoencoder = torch.compile(autoencoder).to(rank)
	datasets.config.IN_MEMORY_MAX_SIZE = 10 * 1024**3
	
	similar_data = False
	mutate_data = True

	train_dataset = load_from_disk(train_path).take(1000000).map(half_data, batched=False, num_proc=16)#.map(embed_data, batched=True, batch_size=256) # 1000000
	test_dataset = load_from_disk(test_path).take(50000).map(half_data, batched=False, num_proc=16)#.map(embed_data, batched=True, batch_size=256)

	columns = ["input_ids"]
	if "embeddings" in train_dataset[0]:
		train_dataset = train_dataset.cast_column("embeddings", Sequence(Value("float32"), length=512))
		test_dataset = test_dataset.cast_column("embeddings", Sequence(Value("float32"), length=512))
		columns.append("embeddings")
	
	train_dataset = train_dataset.with_format("torch", columns=columns, output_all_columns=False)
	test_dataset = test_dataset.with_format("torch", columns=columns, output_all_columns=False)

	if similar_data:
		train_dataset.add_faiss_index(column="embeddings", metric_type=faiss.METRIC_INNER_PRODUCT, string_factory="HNSW32")
		test_dataset.add_faiss_index(column="embeddings", metric_type=faiss.METRIC_INNER_PRODUCT, string_factory="HNSW32")

	model = RetrievalAutoencoderTransformer(autoencoder, 
		encoder_dim=dim, 
		decoder_dim=decoder_dim, 
		custom_decoder=decoder, 
		ngram_size=ngram, 
		embed_comparison=embed_comparison, 
		padding_side='left', 
		pad_token_id=tokenizer.pad_token_id, 
		freeze_encoder=True, 
		train_embedder=False, 
		similar_data=similar_data,
		mutate_data=mutate_data,
		train_dataset=train_dataset
	)

	print ('dataset loaded and processed')
	tokenizer.pad_token = tokenizer.eos_token
	pad_token = int(tokenizer.encode(tokenizer.pad_token)[-1])

	batch_size = 4
	total_sample_size = batch_size * embed_comparison
	n_devices = 4
	grad_accum_steps = 1
	# get number of devices (assumes that all visible devices are used for training)
	if torch.cuda.is_available():
		n_devices = torch.cuda.device_count()

	# descriptive name for output
	output_dir = f'{checkpoint_root}/fineweb_pretrainedclm_permutation_{ngram}gram_decoder_e{embed_comparison}\
_{decoder_dim}\
_n{decoder_layers}\
_c{tokenized_length}_b{batch_size}x{n_devices}x{grad_accum_steps}'

	training_arguments = transformers.TrainingArguments(
		num_train_epochs=2,
		per_device_train_batch_size=total_sample_size,
		per_device_eval_batch_size=total_sample_size,
		gradient_accumulation_steps=grad_accum_steps,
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
