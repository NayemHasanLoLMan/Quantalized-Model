import torch
import gc
import os
import json
import glob
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
import math
from datetime import datetime

# -------------------------------
# Configuration and State Management
# -------------------------------
class TrainingState:
    """Manages training state for resumable training"""
    def __init__(self, state_file="training_state.json"):
        self.state_file = state_file
        self.state = {
            "current_epoch": 0,
            "current_chunk": 0,
            "completed_chunks": 0,
            "total_chunks": 0,
            "chunk_size": 0,
            "training_start_time": None,
            "last_checkpoint": None,
            "best_eval_loss": float('inf'),
            "training_complete": False
        }
        self.load_state()
    
    def save_state(self):
        """Save current training state"""
        with open(self.state_file, 'w') as f:
            json.dump(self.state, f, indent=2)
        print(f"Training state saved: Epoch {self.state['current_epoch']}, Chunk {self.state['current_chunk']}")
    
    def load_state(self):
        """Load training state if exists"""
        if os.path.exists(self.state_file):
            with open(self.state_file, 'r') as f:
                self.state.update(json.load(f))
            print(f"Resuming from: Epoch {self.state['current_epoch']}, Chunk {self.state['current_chunk']}")
        else:
            print("Starting fresh training")
    
    def update_state(self, **kwargs):
        """Update training state"""
        self.state.update(kwargs)
        self.save_state()

# -------------------------------
# Memory Management Functions
# -------------------------------
def clear_gpu_memory():
    """Clear GPU memory cache"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

def get_gpu_memory_info():
    """Get current GPU memory usage"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        reserved = torch.cuda.memory_reserved() / 1024**3    # GB
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3  # GB
        print(f"GPU Memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB, Total: {total:.2f}GB")
        return allocated, reserved, total
    return 0, 0, 0

# -------------------------------
# Model Inspection and Setup
# -------------------------------
def inspect_model_modules(model, pattern="proj"):
    """Inspect model to find available modules for LoRA targeting"""
    print(f"🔍 Inspecting model for modules containing '{pattern}':")
    found_modules = []
    
    for name, module in model.named_modules():
        if pattern in name and hasattr(module, 'weight'):
            print(f"  ✓ Found: {name} - {type(module)} - Shape: {module.weight.shape}")
            found_modules.append(name.split('.')[-1])  # Get the module type
    
    # Get unique module types
    unique_modules = list(set(found_modules))
    print(f"📋 Unique module types: {unique_modules}")
    return unique_modules

def setup_lora_with_inspection(model):
    """Setup LoRA with dynamic module inspection"""
    print("🔧 Setting up LoRA with model inspection...")
    
    # First, inspect the model to find available projection modules
    available_modules = inspect_model_modules(model, "proj")
    
    # Common LoRA targets for different architectures
    potential_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    
    # Filter to only include modules that exist in the model
    target_modules = [module for module in potential_targets if module in available_modules]
    
    if not target_modules:
        print("⚠️ No standard projection modules found. Trying alternative approach...")
        # Fallback: look for any linear layers
        target_modules = ["q_proj", "v_proj"]  # Minimal fallback
    
    print(f"🎯 Selected target modules: {target_modules}")
    
    # Configure LoRA
    lora_config = LoraConfig(
        r=8,  # Increased rank for better performance
        lora_alpha=16,
        target_modules=target_modules,
        lora_dropout=0.1,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    
    # Apply LoRA
    model = get_peft_model(model, lora_config)
    return model

def verify_and_fix_gradients(model, force_enable=True):
    """Verify and fix gradient setup for LoRA parameters"""
    print("🔍 Verifying LoRA gradient setup...")
    
    lora_params = []
    trainable_params = 0
    all_params = 0
    
    for name, param in model.named_parameters():
        all_params += param.numel()
        
        # More comprehensive LoRA parameter detection
        is_lora = any(lora_key in name for lora_key in ["lora_A", "lora_B", "lora_"])
        
        if is_lora:
            lora_params.append((name, param))
            if force_enable:
                param.requires_grad = True
            
            if param.requires_grad:
                trainable_params += param.numel()
                print(f"  ✓ Trainable: {name} - Shape: {param.shape} - Grad: {param.requires_grad}")
            else:
                print(f"  ❌ Not trainable: {name} - Shape: {param.shape}")
        else:
            param.requires_grad = False
    
    print(f"📊 LoRA Parameters Summary:")
    print(f"  - Total LoRA params found: {len(lora_params)}")
    print(f"  - Trainable params: {trainable_params:,}")
    print(f"  - All params: {all_params:,}")
    print(f"  - Trainable percentage: {100 * trainable_params / all_params:.4f}%")
    
    if trainable_params == 0:
        raise ValueError("❌ No trainable LoRA parameters found!")
    
    return len(lora_params), trainable_params

# -------------------------------
# Model Loading with Fixes
# -------------------------------
def load_model_and_tokenizer(model_path, resume_from_checkpoint=None):
    """Load model and tokenizer with proper LoRA setup"""
    print("📖 Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
        print(f"🔄 Loading model from checkpoint: {resume_from_checkpoint}")
        # Load base model
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=6.0,
            llm_int8_has_fp16_weight=False,
            bnb_4bit_compute_dtype=torch.float16,
        )
        
        base_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            trust_remote_code=True
        )
        
        # Load LoRA adapter
        model = PeftModel.from_pretrained(base_model, resume_from_checkpoint)
        print(f"✅ Successfully loaded from checkpoint")
    else:
        print("🚀 Loading fresh model with quantization...")
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=6.0,
            llm_int8_has_fp16_weight=False,
            bnb_4bit_compute_dtype=torch.float16,
        )

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            trust_remote_code=True
        )

        # Setup LoRA with inspection
        model = setup_lora_with_inspection(model)

    # Critical setup for training
    model.train()
    
    # Verify and fix gradients
    lora_count, trainable_count = verify_and_fix_gradients(model, force_enable=True)
    
    return model, tokenizer

# -------------------------------
# Data Processing
# -------------------------------
def format_and_tokenize(example, tokenizer, max_length=512):
    """Format and tokenize examples"""
    question = example["question"]
    answer = example["reference_answer"]
    text = f"Question: {question}\nAnswer: {answer}"
    
    tokenized = tokenizer(
        text,
        padding= "max_length",
        truncation=True,
        max_length=max_length,
        return_tensors=None
    )
    return {
        "input_ids": tokenized["input_ids"],
        "attention_mask": tokenized["attention_mask"],
        "labels": tokenized["input_ids"].copy()
    }

# -------------------------------
# Checkpoint Management
# -------------------------------
def save_checkpoint(model, tokenizer, checkpoint_name, training_state, is_best=False):
    """Save model checkpoint with metadata"""
    checkpoint_dir = f"./checkpoints/{checkpoint_name}"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Save LoRA adapter
    model.save_pretrained(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)
    
    # Save metadata
    metadata = {
        "checkpoint_name": checkpoint_name,
        "save_time": datetime.now().isoformat(),
        "training_state": training_state.state.copy(),
        "is_best": is_best
    }
    
    with open(os.path.join(checkpoint_dir, "metadata.json"), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"💾 Checkpoint saved: {checkpoint_dir}")
    training_state.update_state(last_checkpoint=checkpoint_dir)
    return checkpoint_dir

def find_latest_checkpoint():
    """Find the most recent checkpoint"""
    checkpoint_pattern = "./checkpoints/*/metadata.json"
    checkpoints = glob.glob(checkpoint_pattern)
    
    if not checkpoints:
        return None
    
    latest_checkpoint = None
    latest_time = None
    
    for metadata_file in checkpoints:
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        save_time = datetime.fromisoformat(metadata["save_time"])
        if latest_time is None or save_time > latest_time:
            latest_time = save_time
            latest_checkpoint = os.path.dirname(metadata_file)
    
    return latest_checkpoint

# -------------------------------
# Enhanced Training with Better Error Handling
# -------------------------------
def train_single_chunk(model, trainer, chunk_idx, max_retries=3):
    """Train a single chunk with retry logic"""
    
    for attempt in range(max_retries):
        try:
            print(f"📚 Training chunk {chunk_idx + 1} (Attempt {attempt + 1}/{max_retries})...")
            
            # Verify gradients before training
            grad_count = sum(1 for name, param in model.named_parameters() 
                           if param.requires_grad and "lora_" in name)
            
            if grad_count == 0:
                print("🔧 Re-enabling LoRA gradients...")
                verify_and_fix_gradients(model, force_enable=True)
            
            # Ensure training mode
            model.train()
            
            # Start training
            result = trainer.train()
            print(f"✅ Successfully completed chunk {chunk_idx + 1}")
            return True
            
        except RuntimeError as e:
            if "does not require grad" in str(e):
                print(f"⚠️ Gradient error on attempt {attempt + 1}: {e}")
                if attempt < max_retries - 1:
                    print("🔧 Fixing gradients and retrying...")
                    verify_and_fix_gradients(model, force_enable=True)
                    clear_gpu_memory()
                    continue
                else:
                    print(f"❌ Failed after {max_retries} attempts")
                    return False
            else:
                print(f"❌ Runtime error: {e}")
                return False
                
        except torch.cuda.OutOfMemoryError as e:
            print(f"💾 GPU memory error: {e}")
            clear_gpu_memory()
            if attempt < max_retries - 1:
                print("🔄 Retrying after memory cleanup...")
                continue
            return False
            
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
            return False
    
    return False

def resumable_progressive_training(model_path, num_epochs=3, chunk_size=2000, 
                                 checkpoint_every_n_chunks=5, max_checkpoints=10):
    """Enhanced resumable training with better error handling"""
    
    # Initialize training state
    training_state = TrainingState()
    
    # Check for existing checkpoints
    latest_checkpoint = find_latest_checkpoint()
    if latest_checkpoint and not training_state.state["training_complete"]:
        print(f"🔄 Found existing checkpoint: {latest_checkpoint}")
        resume_from = latest_checkpoint
    else:
        resume_from = None
        if training_state.state["training_complete"]:
            print("✅ Training already completed!")
            return
    
    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(model_path, resume_from)
    
    # Load dataset
    print("📊 Loading Natural Reasoning dataset...")
    dataset = load_dataset("facebook/natural_reasoning")
    print(f"📈 Total dataset size: {len(dataset['train'])}")
    
    # Prepare data splits
    splits = dataset["train"].train_test_split(test_size=0.05, seed=42)
    train_val = splits["train"].train_test_split(test_size=0.05, seed=42)
    full_train_dataset = train_val["train"]
    val_dataset = train_val["test"].map(
        lambda x: format_and_tokenize(x, tokenizer), 
        remove_columns=dataset["train"].column_names
    )
    
    # Reduce validation set for memory efficiency
    val_dataset = val_dataset.select(range(min(100, len(val_dataset))))
    
    # Calculate training plan
    total_samples = len(full_train_dataset)
    total_chunks = math.ceil(total_samples / chunk_size)
    
    # Update training state
    if resume_from is None:
        training_state.update_state(
            total_chunks=total_chunks,
            chunk_size=chunk_size,
            training_start_time=datetime.now().isoformat()
        )
    
    print(f"📋 Training Plan:")
    print(f"  - Epochs: {num_epochs}")
    print(f"  - Total chunks: {total_chunks}")
    print(f"  - Chunk size: {chunk_size}")
    print(f"  - Starting from: Epoch {training_state.state['current_epoch']}, Chunk {training_state.state['current_chunk']}")
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
    
    # Training loop
    for epoch in range(training_state.state['current_epoch'], num_epochs):
        print(f"\n{'='*60}")
        print(f"🎯 EPOCH {epoch + 1}/{num_epochs}")
        print(f"{'='*60}")
        
        start_chunk = training_state.state['current_chunk'] if epoch == training_state.state['current_epoch'] else 0
        
        for chunk_idx in range(start_chunk, total_chunks):
            print(f"\n📦 Processing Chunk {chunk_idx + 1}/{total_chunks}")
            
            # Clear memory and show status
            clear_gpu_memory()
            get_gpu_memory_info()
            
            # Create chunk data
            start_idx = chunk_idx * chunk_size
            end_idx = min(start_idx + chunk_size, total_samples)
            chunk_indices = list(range(start_idx, end_idx))
            
            print(f"📊 Sample range: {start_idx} to {end_idx-1} ({len(chunk_indices)} samples)")
            
            # Process chunk
            chunk_dataset = full_train_dataset.select(chunk_indices)
            chunk_dataset = chunk_dataset.map(
                lambda x: format_and_tokenize(x, tokenizer),
                remove_columns=dataset["train"].column_names,
                batch_size=100
            )
            
            # Enhanced training arguments
            training_args = TrainingArguments(
                output_dir=f"./temp_training",
                per_device_train_batch_size=1,
                gradient_accumulation_steps=8,  # Reduced for stability
                num_train_epochs=1,
                learning_rate=2e-5,  # More conservative learning rate
                save_strategy="no",
                eval_strategy="steps",
                eval_steps=100,# Disable evaluation during chunks to save memory
                logging_steps=20,
                fp16=True,
                optim="paged_adamw_8bit",
                gradient_checkpointing=False,  # Disabled to prevent LoRA conflicts
                report_to="none",
                remove_unused_columns=False,
                dataloader_pin_memory=False,
                dataloader_num_workers=0,
                warmup_steps=10,
                ddp_find_unused_parameters=False,
                max_grad_norm=1.0,  # Gradient clipping for stability
            )
            
            # Create trainer
            trainer = Trainer(
                model=model,
                train_dataset=chunk_dataset,
                eval_dataset=val_dataset, 
                args=training_args,
                data_collator=data_collator
            )
            
            # Train with retry logic
            success = train_single_chunk(model, trainer, chunk_idx)
            
            if success:
                # Update progress
                training_state.update_state(
                    current_chunk=chunk_idx,
                    completed_chunks=training_state.state['completed_chunks'] + 1
                )
                
                # Save checkpoint if needed
                if (chunk_idx + 1) % checkpoint_every_n_chunks == 0:
                    checkpoint_name = f"epoch_{epoch+1}_chunk_{chunk_idx+1}_samples_{end_idx}"
                    save_checkpoint(model, tokenizer, checkpoint_name, training_state)
                    
                    progress = (training_state.state['completed_chunks'] / (total_chunks * num_epochs)) * 100
                    print(f"📈 Overall Progress: {progress:.1f}%")
            else:
                print(f"⚠️ Skipping failed chunk {chunk_idx + 1}")
            
            # Cleanup
            del chunk_dataset, trainer
            clear_gpu_memory()
        
        # Update epoch completion
        training_state.update_state(
            current_epoch=epoch + 1,
            current_chunk=0
        )
        
        # Save epoch checkpoint
        epoch_checkpoint_name = f"epoch_{epoch+1}_complete"
        save_checkpoint(model, tokenizer, epoch_checkpoint_name, training_state)
        
        print(f"🎉 Epoch {epoch + 1} completed!")
    
    # Mark training as complete
    training_state.update_state(training_complete=True)
    
    # Save final model
    final_checkpoint_name = f"final_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    save_checkpoint(model, tokenizer, final_checkpoint_name, training_state, is_best=True)
    
    print("🏆 Training completed successfully!")
    return model

# -------------------------------
# Main Execution
# -------------------------------
if __name__ == "__main__":
    # Configuration
    MODEL_PATH = "C:/Users/hasan/.llama/checkpoints/Llama Hasan's Version"
    NUM_EPOCHS = 3
    CHUNK_SIZE = 1500  # Reduced for better memory management
    CHECKPOINT_EVERY_N_CHUNKS = 3  # More frequent checkpoints
    MAX_CHECKPOINTS = 15
    
    print("🚀 Starting Enhanced Resumable Training")
    print("=" * 60)
    print(f"📋 Configuration:")
    print(f"  - Model: {os.path.basename(MODEL_PATH)}")
    print(f"  - Epochs: {NUM_EPOCHS}")
    print(f"  - Chunk size: {CHUNK_SIZE}")
    print(f"  - Checkpoint frequency: Every {CHECKPOINT_EVERY_N_CHUNKS} chunks")
    print(f"  - Max checkpoints: {MAX_CHECKPOINTS}")
    print("=" * 60)
    
    # Set memory optimization
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    get_gpu_memory_info()
    
    try:
        model = resumable_progressive_training(
            model_path=MODEL_PATH,
            num_epochs=NUM_EPOCHS,
            chunk_size=CHUNK_SIZE,
            checkpoint_every_n_chunks=CHECKPOINT_EVERY_N_CHUNKS,
            max_checkpoints=MAX_CHECKPOINTS
        )
        
        print("\n🎉 Training completed successfully!")
        
    except KeyboardInterrupt:
        print("\n⏸️ Training interrupted by user")
        print("💾 Progress has been saved automatically")
        print("🔄 Run the script again to resume from the last checkpoint")
        
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        print("📄 Check training_state.json for the last saved progress")
        import traceback
        traceback.print_exc()
        
    finally:
        clear_gpu_memory()
        print("\n📊 Final GPU Memory Status:")
        get_gpu_memory_info()