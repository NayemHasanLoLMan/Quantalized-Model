import torch
import json
from transformers import AutoTokenizer, AutoModelForCausalLM, LlamaTokenizer
from PIL import Image
import requests

# Specify the model path
model_path = "C:/Users/hasan/.llama/checkpoints/Llama-3.2-11B-Vision-Instruct/"

print("Checking CUDA availability...")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device count: {torch.cuda.device_count()}")
    print(f"Current CUDA device: {torch.cuda.current_device()}")
    print(f"CUDA device name: {torch.cuda.get_device_name()}")

# Set device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

try:
    # Method 1: Try to load with AutoTokenizer first (recommended)
    print("Loading tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        print("✓ Loaded tokenizer with AutoTokenizer")
    except Exception as e:
        print(f"AutoTokenizer failed: {e}")
        print("Trying LlamaTokenizer...")
        tokenizer = LlamaTokenizer.from_pretrained(model_path, legacy=False)
        print("✓ Loaded tokenizer with LlamaTokenizer")
    
    # Load the model
    print("Loading model...")
    try:
        # For official Meta models, use AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=True
        )
        print("✓ Model loaded successfully with AutoModelForCausalLM")
    except Exception as e:
        print(f"AutoModelForCausalLM failed: {e}")
        
        # Fallback: Try loading manually with transformers
        from transformers import LlamaForCausalLM
        model = LlamaForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None
        )
        print("✓ Model loaded with LlamaForCausalLM")
    
    # Move model to device if not using device_map
    if device == "cpu":
        model = model.to(device)
    
    print(f"Model device: {next(model.parameters()).device}")
    print(f"Model dtype: {next(model.parameters()).dtype}")
    
    # Example prompt
    prompt = "Once upon a time, in a land far, far away,"
    print(f"\nInput prompt: '{prompt}'")
    
    # Tokenize the input
    print("Tokenizing input...")
    inputs = tokenizer(prompt, return_tensors="pt")
    
    # Move inputs to the correct device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    print(f"Input shape: {inputs['input_ids'].shape}")
    
    # Generate text
    print("Generating text...")
    with torch.no_grad():
        # Use generate method for better results
        outputs = model.generate(
            inputs['input_ids'],
            max_length=100,
            num_return_sequences=1,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Decode the output
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"\nGenerated text: {generated_text}")
    
    # Memory usage info
    if device == "cuda":
        print(f"\nGPU Memory allocated: {torch.cuda.memory_allocated()/1024**3:.2f} GB")
        print(f"GPU Memory cached: {torch.cuda.memory_reserved()/1024**3:.2f} GB")

except Exception as e:
    print(f"Error occurred: {e}")
    print("\n--- Alternative approach ---")
    
    # Alternative: Manual loading approach
    try:
        print("Trying manual model loading...")
        
        # Load configuration
        config_path = model_path + "params.json"
        with open(config_path, "r") as f:
            model_config = json.load(f)
        
        print(f"Model config loaded: {model_config.keys()}")
        
        # For manual loading, you'd need to properly reconstruct the model
        # This is complex and not recommended for official models
        print("For manual loading of official Meta models, please use transformers library")
        print("or check if you have the correct model files and permissions")
        
    except Exception as e2:
        print(f"Manual loading also failed: {e2}")
        
        # Troubleshooting info
        print("\n--- Troubleshooting ---")
        import os
        print(f"Model path exists: {os.path.exists(model_path)}")
        if os.path.exists(model_path):
            files = os.listdir(model_path)
            print(f"Files in model directory: {files}")
            
            # Check for required files
            required_files = ['config.json', 'tokenizer.json', 'tokenizer_config.json']
            for file in required_files:
                if file in files:
                    print(f"✓ {file} found")
                else:
                    print(f"✗ {file} missing")
        
        print("\nPossible solutions:")
        print("1. Make sure you have the complete model download from Meta")
        print("2. Check if you need to convert the model format")
        print("3. Ensure you have the latest transformers library")
        print("4. Try using the official Meta Llama repository")

# Check transformers version
try:
    import transformers
    print(f"\nTransformers version: {transformers.__version__}")
except:
    print("\nCould not check transformers version")