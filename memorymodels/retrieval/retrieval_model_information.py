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

from .transformer_autoencoder import UnrolledAutoencodingTransformer, AbbreviatedModel
from .memory_transformer import VariableMemoryTransformer
from .accuracy import infonce_accuracy, preprocess_embeddings_for_metrics
from .infonce_ngram_retrieval import RetrievalTransformer, RetrievalAutoencoderTransformer, half_data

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
# Initializing a LLaMA model
configuration = LlamaConfig(**llama_config_kwargs)

# loads a pretrained (on FineWeb) CLM model
model = LlamaForCausalLM(configuration)
model = RetrievalTransformer(model, ngram_size=ngram, padding_side='right', pad_token_id=tokenizer.pad_token_id)
load_model(model, f"{checkpoint_root}/fineweb_pretrainedclm_7gram_maybepermuted_infonce_512_n16_c256_b32x4/checkpoint-200000/model.safetensors")

# decoder spec
dim = 512
n_layers = 8
n_heads = 4
n_context = tokenized_length

vocab_size = len(tokenizer)
llama_config_kwargs = {
    'hidden_size':dim,
    'intermediate_size': 4*dim,
    'num_hidden_layers': n_layers,
    'num_attention_heads': n_heads,
    'vocab_size': vocab_size
}
# Initializing a LLaMA model
decoder_configuration = LlamaConfig(**llama_config_kwargs)
decoder = LlamaModel(decoder_configuration)
encoder = model.model # LlamaModel object
autoencoder = UnrolledAutoencodingTransformer(
	vocab_size, 
	dim, 
	encoder, 
	decoder, 
	decoder_dim=dim, 
	tokenized_length=n_context, 
	freeze_encoder=True
)

train_path = f"{data_root}/fineweb-edu-tokenized-train-lpad-c512"
test_path = f"{data_root}/fineweb-edu-tokenized-test-lpad-c512"

datasets.config.IN_MEMORY_MAX_SIZE = 1e9 
train_dataset = load_from_disk(train_path).map(half_data, batched=False, num_proc=16)
test_dataset = load_from_disk(test_path).map(half_data, batched=False, num_proc=16)

tokenizer.pad_token = tokenizer.eos_token
pad_token = int(tokenizer.encode(tokenizer.pad_token)[-1])

batch_size = 32
n_devices = 4

# get number of devices (assumes that all visible devices are used for training)
if torch.cuda.is_available():
    n_devices = torch.cuda.device_count()

# descriptive name for output
output_dir = f'{checkpoint_root}/fineweb_pretrainedclm_{ngram}gram_maybepermuted_information\
_{dim}\
_n{n_layers}\
_c{tokenized_length}_b{batch_size}x{n_devices}'

training_arguments = transformers.TrainingArguments(
	num_train_epochs=2,
	per_device_train_batch_size=batch_size,
	per_device_eval_batch_size=batch_size,
	warmup_steps=50,
	eval_steps=4000,
	save_steps=10000,
	logging_steps=500,
	gradient_accumulation_steps=1,
	learning_rate=2e-4,
	fp16=True,
	eval_strategy='steps',
	output_dir=output_dir,
	optim='adamw_torch',
	overwrite_output_dir=True,
	save_safetensors=True,
	max_steps=200000,
    report_to='none',
	torch_compile=True
)

trainer = transformers.Trainer(
	model=autoencoder,
	train_dataset=train_dataset,
	eval_dataset=test_dataset,
	args=training_arguments,
	data_collator=transformers.DataCollatorForLanguageModeling(tokenizer, mlm=False)
)

trainer.train()
