# # train_llama3_reasoning.py
# import torch
# from datasets import load_dataset
# from transformers import (
#     AutoTokenizer,
#     AutoModelForCausalLM,
#     BitsAndBytesConfig,
#     TrainingArguments,
#     Trainer,
#     DataCollatorForLanguageModeling,
# )
# from peft import LoraConfig, get_peft_model, TaskType, PeftModel

# # -------------------------------
# # 1. Load Dataset
# # -------------------------------
# print("Loading Natural Reasoning dataset...")
# dataset = load_dataset("facebook/natural_reasoning")
# print(dataset)

# # -------------------------------
# # 2. Load Tokenizer & Model (8-bit quantized)
# # -------------------------------
# model_path = "C:/Users/hasan/.llama/checkpoints/Llama Hasan's Version"
# print("Loading tokenizer...")
# tokenizer = AutoTokenizer.from_pretrained(model_path)
# if tokenizer.pad_token is None:
#     tokenizer.pad_token = tokenizer.eos_token

# print("Loading 8-bit model with CPU+GPU offloading...")
# bnb_config = BitsAndBytesConfig(
#     load_in_8bit=True,
#     llm_int8_threshold=6.0,
#     llm_int8_has_fp16_weight=False
# )
# model = AutoModelForCausalLM.from_pretrained(
#     model_path,
#     quantization_config=bnb_config,
#     device_map="auto",
#     torch_dtype=torch.float16
# )

# # -------------------------------
# # 3. Apply LoRA adapters
# # -------------------------------
# print("Adding LoRA adapters...")
# lora_config = LoraConfig(
#     r=16,
#     lora_alpha=32,
#     target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
#     lora_dropout=0.05,
#     bias="none",
#     task_type=TaskType.CAUSAL_LM,
# )
# model = get_peft_model(model, lora_config)

# # Ensure model is in training mode and LoRA parameters require gradients
# model.train()
# for name, param in model.named_parameters():
#     if "lora" in name:
#         param.requires_grad = True
#     else:
#         param.requires_grad = False

# # Print trainable parameters
# print("Trainable parameters:")
# for name, param in model.named_parameters():
#     if param.requires_grad:
#         print(f"  {name}: {param.shape}")

# # -------------------------------
# # 4. Preprocess Data
# # -------------------------------
# def format_and_tokenize(example):
#     question = example["question"]
#     answer = example["reference_answer"]
#     text = f"Question: {question}\nAnswer: {answer}"
#     tokenized = tokenizer(
#         text,
#         padding=False,
#         truncation=True,
#         max_length=512,
#         return_tensors=None
#     )
#     return {
#         "input_ids": tokenized["input_ids"],
#         "attention_mask": tokenized["attention_mask"],
#         "labels": tokenized["input_ids"].copy()
#     }

# print("Preprocessing datasets...")
# splits = dataset["train"].train_test_split(test_size=0.05, seed=42)
# train_val = splits["train"].train_test_split(test_size=0.05, seed=42)
# train_dataset = train_val["train"].map(format_and_tokenize, remove_columns=dataset["train"].column_names)
# val_dataset = train_val["test"].map(format_and_tokenize, remove_columns=dataset["train"].column_names)
# test_dataset = splits["test"].map(format_and_tokenize, remove_columns=dataset["train"].column_names)

# # For testing, reduce dataset size
# train_dataset = train_dataset.select(range(1000))
# val_dataset = val_dataset.select(range(100))

# # -------------------------------
# # 5. Training Config
# # -------------------------------
# print("Setting training arguments...")
# training_args = TrainingArguments(
#     output_dir="./lama3.2_Updated_by_Hasan",
#     per_device_train_batch_size=1,
#     gradient_accumulation_steps=16,
#     num_train_epochs=3,
#     learning_rate=2e-4,
#     save_strategy="epoch",
#     eval_strategy="steps",
#     eval_steps=50,
#     logging_steps=10,
#     fp16=True,
#     optim="paged_adamw_8bit",
#     gradient_checkpointing=False,
#     report_to="none",
#     remove_unused_columns=False,
# )

# # Use default data collator
# data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

# # -------------------------------
# # 6. Trainer with Debugging
# # -------------------------------
# print("Starting training...")

# class CustomTrainer(Trainer):
#     def training_step(self, model, inputs, num_items_in_batch):
#         model.train()
#         inputs = self._prepare_inputs(inputs)
#         outputs = model(**inputs)
#         loss = outputs.loss
#         print(f"Loss: {loss.item()}, Requires Grad: {loss.requires_grad}")
#         self.accelerator.backward(loss)
#         return loss  # Return the loss tensor

# trainer = CustomTrainer(
#     model=model,
#     train_dataset=train_dataset,
#     eval_dataset=val_dataset,
#     args=training_args,
#     data_collator=data_collator
# )

# trainer.train()

# # -------------------------------
# # 7. Save LoRA Adapter
# # -------------------------------
# print("Saving LoRA adapter...")
# model.save_pretrained("./llama3.2_Updated_by_Hasan")
# tokenizer.save_pretrained("./llama3.2_Updated_by_Hasan")

# # -------------------------------
# # 8. Final Test Evaluation
# # -------------------------------
# print("Evaluating on test set...")
# results = trainer.evaluate(test_dataset)
# print("Final Test Results:", results)



########################## test 2 ##########################
# train_llama32_vision_text_reasoning_lora.py
# traing_fixed.py
import os
import torch
from datasets import load_dataset
from torch.utils.data import IterableDataset
from transformers import (
    AutoProcessor,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType

# ---------------------------------------------
# reproducibility & minor cuda tweaks
# ---------------------------------------------
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(42)

# ---------------------------------------------
# 1) DATA: Natural Reasoning (streaming)
# ---------------------------------------------
print("Loading Natural Reasoning dataset with streaming...")
dataset = load_dataset("facebook/natural_reasoning", streaming=True)

raw_train_stream = dataset["train"].shuffle(buffer_size=10_000)
val_stream = raw_train_stream.take(5_000)
train_stream = raw_train_stream.skip(5_000)
test_stream = dataset["train"].shuffle(buffer_size=10_000).take(1_000)

# ---------------------------------------------
# 2) MODEL + PROCESSOR (local path)
# ---------------------------------------------
model_path = r"C:/Users/hasan/.llama/checkpoints/Llama Hasan's Version"

print("Loading processor...")
processor = AutoProcessor.from_pretrained(model_path)
tokenizer = processor.tokenizer
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Loading 8-bit model with CPU+GPU offloading...")
bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_threshold=6.0,
    llm_int8_has_fp16_weight=False,
)

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16,
)

# Disable model gradient checkpointing to avoid interactions with PEFT on quantized models.
# (You can re-enable later if you test it and it works)
try:
    model.gradient_checkpointing_disable()
except Exception:
    # Not all model wrappers expose this, ignore safely
    pass

if hasattr(model.config, "use_cache"):
    model.config.use_cache = False

# ---------------------------------------------
# 3) LoRA adapters (text-attention and optional cross-attn)
# ---------------------------------------------
print("Adding LoRA adapters...")
target_candidates = [
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "cross_attn.q_proj", "cross_attn.k_proj", "cross_attn.v_proj", "cross_attn.o_proj",
]

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=target_candidates,
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Ensure trainable LoRA params require grad (mostly redundant, but explicit)
for name, param in model.named_parameters():
    if "lora" in name:
        param.requires_grad_(True)

# ---------------------------------------------
# 4) Tokenization on-the-fly for streaming
# ---------------------------------------------
MAX_LEN = 384

def format_and_tokenize(example):
    question = example.get("question", "")
    answer = example.get("reference_answer", "")
    text = f"Question: {question}\nAnswer: {answer}"

    enc = processor(
        text=text,
        images=None,
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    )

    input_ids = enc["input_ids"].squeeze(0)
    attention_mask = enc["attention_mask"].squeeze(0)
    labels = input_ids.clone()

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

class HFStreamingIterable(IterableDataset):
    def __init__(self, hf_stream, map_fn):
        super().__init__()
        self.hf_stream = hf_stream
        self.map_fn = map_fn

    def __iter__(self):
        for ex in self.hf_stream:
            try:
                yield self.map_fn(ex)
            except Exception:
                continue

train_dataset = HFStreamingIterable(train_stream, format_and_tokenize)

def materialize_small_split(hf_stream, map_fn, limit=None):
    out = []
    for i, ex in enumerate(hf_stream):
        out.append(map_fn(ex))
        if limit is not None and (i + 1) >= limit:
            break
    return out

val_dataset = materialize_small_split(val_stream, format_and_tokenize, limit=2_000)
test_dataset = materialize_small_split(test_stream, format_and_tokenize, limit=1_000)

# ---------------------------------------------
# 5) TrainingArguments
# ---------------------------------------------
print("Setting training arguments...")
training_args = TrainingArguments(
    output_dir="./checkpoints",
    overwrite_output_dir=True,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=2e-4,
    max_steps=5000,            # REQUIRED for iterable train_dataset
    warmup_steps=50,
    logging_steps=10,
    save_steps=500,
    save_total_limit=2,
    fp16=True,                 # keeps AMP enabled; Trainer will manage GradScaler
    dataloader_pin_memory=False,
    gradient_checkpointing=False,  # we've disabled model checkpointing above
    report_to="none",
)

# ---------------------------------------------
# 6) Data collator
# ---------------------------------------------
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

# ---------------------------------------------
# 7) Trainer (use default Trainer so HF/Accelerate handles AMP/grad scaling)
# ---------------------------------------------
print("Starting training...")

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
)

# ---------------------------------------------
# 8) Train
# ---------------------------------------------
trainer.train()

# ---------------------------------------------
# 9) Save adapter + processor
# ---------------------------------------------
save_dir = "./llama32_vision_text_reasoning_lora/final_adapter"
os.makedirs(save_dir, exist_ok=True)
print("Saving LoRA adapter and processor...")
model.save_pretrained(save_dir)
processor.save_pretrained(save_dir)

# ---------------------------------------------
# 10) Eval
# ---------------------------------------------
print("Evaluating on test set...")
results = trainer.evaluate(test_dataset)
print("Final Test Results:", results)


