# Add these functions to your existing code for post-training validation

import torch
import json
import math
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import PeftModel
import numpy as np
from datetime import datetime
import os

def load_trained_model(checkpoint_path, base_model_path):
    """Load your trained model for validation"""
    print(f"🔄 Loading trained model from: {checkpoint_path}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load base model with quantization
    from transformers import BitsAndBytesConfig
    
    bnb_config = BitsAndBytesConfig(
        load_in_8bit=True,
        llm_int8_threshold=6.0,
        llm_int8_has_fp16_weight=False,
        bnb_4bit_compute_dtype=torch.float16,
    )
    
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        trust_remote_code=True
    )
    
    # Load LoRA adapter
    model = PeftModel.from_pretrained(base_model, checkpoint_path)
    model.eval()  # Set to evaluation mode
    
    print("✅ Model loaded successfully for validation")
    return model, tokenizer

def comprehensive_validation_suite(model, tokenizer, validation_size=1000):
    """Complete validation suite after training"""
    print("🔍 Starting Comprehensive Validation Suite")
    print("=" * 60)
    
    # Load validation dataset
    print("📊 Loading validation dataset...")
    dataset = load_dataset("facebook/natural_reasoning")
    
    # Create proper train/test split
    splits = dataset["train"].train_test_split(test_size=0.1, seed=42)
    val_dataset = splits["test"]
    
    # Limit validation size for memory management
    if len(val_dataset) > validation_size:
        val_dataset = val_dataset.select(range(validation_size))
    
    print(f"📈 Validation dataset size: {len(val_dataset)}")
    
    # Tokenize validation data
    def format_and_tokenize_val(example, tokenizer, max_length=512):
        question = example["question"]
        answer = example["reference_answer"]
        text = f"Question: {question}\nAnswer: {answer}"
        
        tokenized = tokenizer(
            text,
            padding=False,
            truncation=True,
            max_length=max_length,
            return_tensors=None
        )
        return {
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
            "labels": tokenized["input_ids"].copy()
        }
    
    val_dataset_tokenized = val_dataset.map(
        lambda x: format_and_tokenize_val(x, tokenizer),
        remove_columns=val_dataset.column_names,
        batch_size=100,
        desc="Tokenizing validation data"
    )
    
    return val_dataset, val_dataset_tokenized

def calculate_validation_metrics(model, val_dataset_tokenized, tokenizer, batch_size=1):
    """Calculate comprehensive validation metrics"""
    print("\n📊 Calculating Validation Metrics...")
    
    # Setup for evaluation
    data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
    
    eval_args = TrainingArguments(
        output_dir="./temp_validation",
        per_device_eval_batch_size=batch_size,
        fp16=True,
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
    )
    
    # Create trainer for evaluation
    trainer = Trainer(
        model=model,
        eval_dataset=val_dataset_tokenized,
        args=eval_args,
        data_collator=data_collator
    )
    
    # Run evaluation
    print("🔄 Computing validation loss...")
    eval_results = trainer.evaluate()
    
    # Extract metrics
    val_loss = eval_results.get('eval_loss', float('inf'))
    val_perplexity = math.exp(val_loss) if val_loss < 20 else float('inf')
    
    # Additional metrics
    eval_runtime = eval_results.get('eval_runtime', 0)
    samples_per_second = eval_results.get('eval_samples_per_second', 0)
    
    print(f"✅ Validation Metrics:")
    print(f"  📈 Loss: {val_loss:.4f}")
    print(f"  📊 Perplexity: {val_perplexity:.2f}")
    print(f"  ⏱️  Runtime: {eval_runtime:.2f}s")
    print(f"  🚀 Samples/sec: {samples_per_second:.2f}")
    
    # Cleanup
    del trainer
    clear_gpu_memory()
    
    return {
        'val_loss': val_loss,
        'val_perplexity': val_perplexity,
        'runtime': eval_runtime,
        'samples_per_second': samples_per_second,
        'total_samples': len(val_dataset_tokenized),
        'validation_date': datetime.now().isoformat()
    }

def qualitative_evaluation(model, tokenizer, val_dataset, num_samples=10):
    """Generate sample outputs to evaluate quality"""
    print(f"\n🎯 Qualitative Evaluation ({num_samples} samples)")
    print("=" * 60)
    
    model.eval()
    results = []
    
    # Select random samples
    sample_indices = np.random.choice(len(val_dataset), min(num_samples, len(val_dataset)), replace=False)
    
    for i, idx in enumerate(sample_indices):
        sample = val_dataset[int(idx)]
        question = sample["question"]
        reference_answer = sample["reference_answer"]
        
        print(f"\n📝 Sample {i+1}/{num_samples}")
        print(f"❓ Question: {question[:200]}...")
        print(f"✅ Reference: {reference_answer[:200]}...")
        
        # Generate model response
        prompt = f"Question: {question}\nAnswer:"
        inputs = tokenizer(prompt, return_tensors="pt", max_length=400, truncation=True)
        
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1
            )
        
        # Decode response
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract just the answer part
        if "Answer:" in generated_text:
            model_answer = generated_text.split("Answer:")[-1].strip()
        else:
            model_answer = generated_text.strip()
        
        print(f"🤖 Model: {model_answer[:200]}...")
        
        # Simple scoring (you can make this more sophisticated)
        score = simple_answer_similarity(model_answer, reference_answer)
        print(f"📊 Similarity Score: {score:.2f}/10")
        
        results.append({
            'question': question,
            'reference_answer': reference_answer,
            'model_answer': model_answer,
            'similarity_score': score
        })
        
        print("-" * 60)
    
    # Calculate average score
    avg_score = np.mean([r['similarity_score'] for r in results])
    print(f"\n🏆 Average Similarity Score: {avg_score:.2f}/10")
    
    return results, avg_score

def simple_answer_similarity(model_answer, reference_answer):
    """Simple similarity scoring - you can improve this"""
    # Convert to lowercase and split into words
    model_words = set(model_answer.lower().split())
    reference_words = set(reference_answer.lower().split())
    
    if not reference_words:
        return 0.0
    
    # Calculate Jaccard similarity
    intersection = len(model_words & reference_words)
    union = len(model_words | reference_words)
    
    jaccard = intersection / union if union > 0 else 0
    
    # Scale to 0-10
    return jaccard * 10

def compare_with_baseline(model, tokenizer, val_dataset_tokenized):
    """Compare with a baseline (like pre-trained model performance)"""
    print("\n⚖️ Baseline Comparison")
    print("=" * 40)
    
    print("📊 Your trained model performance already calculated above")
    print("📝 For baseline comparison, you would need to:")
    print("  1. Load the original un-trained model")
    print("  2. Run the same validation metrics")
    print("  3. Compare the results")
    print("\n💡 Tip: Save these results and compare with future training runs!")

def save_validation_results(results, checkpoint_path, filename="validation_results.json"):
    """Save validation results to file"""
    results_file = os.path.join(checkpoint_path, filename)
    
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"💾 Validation results saved to: {results_file}")
    return results_file

def post_training_validation_pipeline(checkpoint_path, base_model_path, validation_size=1000):
    """Complete post-training validation pipeline"""
    print("🚀 Starting Post-Training Validation Pipeline")
    print("=" * 70)
    
    try:
        # 1. Load trained model
        model, tokenizer = load_trained_model(checkpoint_path, base_model_path)
        
        # 2. Prepare validation data
        val_dataset, val_dataset_tokenized = comprehensive_validation_suite(model, tokenizer, validation_size)
        
        # 3. Calculate quantitative metrics
        quantitative_results = calculate_validation_metrics(model, val_dataset_tokenized, tokenizer)
        
        # 4. Perform qualitative evaluation
        qualitative_results, avg_similarity = qualitative_evaluation(model, tokenizer, val_dataset, num_samples=10)
        
        # 5. Combine results
        final_results = {
            'checkpoint_path': checkpoint_path,
            'validation_timestamp': datetime.now().isoformat(),
            'quantitative_metrics': quantitative_results,
            'qualitative_metrics': {
                'samples': qualitative_results,
                'average_similarity_score': avg_similarity
            },
            'model_info': {
                'base_model': base_model_path,
                'validation_samples': validation_size
            }
        }
        
        # 6. Save results
        results_file = save_validation_results(final_results, checkpoint_path)
        
        # 7. Print summary
        print("\n🎉 VALIDATION COMPLETE!")
        print("=" * 50)
        print(f"📊 Validation Loss: {quantitative_results['val_loss']:.4f}")
        print(f"📈 Perplexity: {quantitative_results['val_perplexity']:.2f}")
        print(f"🎯 Avg Similarity: {avg_similarity:.2f}/10")
        print(f"📁 Results saved: {results_file}")
        
        return final_results
        
    except Exception as e:
        print(f"❌ Validation failed: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    finally:
        clear_gpu_memory()

def clear_gpu_memory():
    """Frees GPU memory by clearing CUDA cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

import glob

def find_latest_checkpoint(checkpoints_dir="checkpoints"):
    """Find the latest checkpoint directory by modification time."""
    checkpoint_paths = glob.glob(os.path.join(checkpoints_dir, "*"))
    checkpoint_paths = [p for p in checkpoint_paths if os.path.isdir(p)]
    if not checkpoint_paths:
        return None
    latest = max(checkpoint_paths, key=os.path.getmtime)
    return latest

# Simple usage function
def validate_my_model():
    """Simple function to validate your latest checkpoint"""
    
    # Find latest checkpoint
    latest_checkpoint = find_latest_checkpoint()
    if not latest_checkpoint:
        print("❌ No checkpoints found!")
        return
    
    print(f"🔍 Found latest checkpoint: {latest_checkpoint}")
    
    # Your model path
    BASE_MODEL_PATH = "C:/Users/hasan/.llama/checkpoints/Llama Hasan's Version"
    
    # Run validation
    results = post_training_validation_pipeline(
        checkpoint_path=latest_checkpoint,
        base_model_path=BASE_MODEL_PATH,
        validation_size=500  # Adjust based on your memory
    )
    
    return results

# Add this to the end of your main training script
def main_with_post_validation():
    """Modified main function that includes post-training validation"""
    
    # Your existing training code here...
    # ... (all your current training code remains unchanged)
    
    # After training completes, add this:
    print("\n" + "="*70)
    print("🔍 STARTING POST-TRAINING VALIDATION")
    print("="*70)
    
    # Run comprehensive validation
    validation_results = validate_my_model()
    
    if validation_results:
        print("✅ Training and Validation completed successfully!")
    else:
        print("⚠️ Training completed, but validation had issues")

# Standalone validation script (run this separately after training)
if __name__ == "__main__":
    # Uncomment the line below to run validation on your latest checkpoint
    validate_my_model()
    
    # Or validate a specific checkpoint:
    # results = post_training_validation_pipeline(
    #     checkpoint_path="./checkpoints/your_checkpoint_name",
    #     base_model_path="C:/Users/hasan/.llama/checkpoints/Llama Hasan's Version"
    # )