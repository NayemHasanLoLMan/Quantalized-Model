# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig


# # Set the model and tokenizer paths
# model_path = "C:/Users/hasan/.llama/checkpoints/Llama-3.2-11B-Vision-Instruct"  # Adjust this path
# tokenizer_path = "C:/Users/hasan/.llama/checkpoints/Llama3.2-11B-Vision-Instruct"  # Path to folder containing 'tokenizer.model'

# # Load the tokenizer
# tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, legacy=False)

# # Try loading the configuration using AutoConfig
# config = AutoConfig.from_pretrained(model_path)

# # Load the model in a more generic manner (works for both Llama and Mllama models)
# model = AutoModelForCausalLM.from_pretrained(model_path, config=config)

# # Move model to GPU if available
# device = "cuda" if torch.cuda.is_available() else "cpu"
# model.to(device)

# # Example text for inference
# input_text = "Hello, how are you?"

# # Tokenize the input text
# inputs = tokenizer(input_text, return_tensors="pt").to(device)

# # Generate response from the model
# with torch.no_grad():
#     outputs = model.generate(inputs["input_ids"], max_length=50, num_return_sequences=1)

# # Decode and print the generated text
# generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
# print("Generated Text: ", generated_text)




########################################################################################

# import os
# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM, logging

# # ------------------ DEBUGGING SETUP ------------------ #
# logging.set_verbosity_debug()  # Transformer debug logs
# torch.set_printoptions(profile="full")  # Show full tensors if printed
# print("🔹 Python version:", os.sys.version)
# print("🔹 Torch version:", torch.__version__)
# print("🔹 CUDA available:", torch.cuda.is_available())
# if torch.cuda.is_available():
#     print("🔹 CUDA device count:", torch.cuda.device_count())
#     print("🔹 Current device:", torch.cuda.current_device())
#     print("🔹 Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))
# print("----------------------------------------------------\n")

# # ------------------ PATHS ------------------ #

# # Set the model and tokenizer paths
# model_path = "C:/Users/hasan/.llama/checkpoints/Llama-3.2-11B-Vision-Instruct"  # Adjust this path
# tokenizer_path = "C:/Users/hasan/.llama/checkpoints/Llama3.2-11B-Vision-Instruct"  # Path to folder containing 'tokenizer.model'


# # ------------------ TOKENIZER ------------------ #
# try:
#     tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
#     print("✅ Tokenizer loaded successfully")
# except Exception as e:
#     print("⚠️ Tokenizer failed to load:", e)
#     print("Attempting fallback...")
#     from transformers import LlamaTokenizer
#     tokenizer = LlamaTokenizer.from_pretrained(tokenizer_path)
#     print("✅ Fallback tokenizer loaded")

# # ------------------ MODEL ------------------ #
# device = "cuda" if torch.cuda.is_available() else "cpu"

# try:
#     print("\n🔹 Loading model...")
#     model = AutoModelForCausalLM.from_pretrained(
#         model_path,
#         device_map="auto",           # Automatically place layers on GPU
#         torch_dtype=torch.float16,   # Use half precision for speed and memory
#         low_cpu_mem_usage=True,      # Reduce CPU RAM usage
#         use_safetensors=True         # Using safetensors for faster load
#     )

#     # Force the model to use CUDA if available
#     model.to(device)
#     print("✅ Model loaded successfully on", device)

# except Exception as e:
#     print("❌ Model failed to load:", e)
#     print("💡 Possible causes: mismatched config, shards, or tokenizer")
#     exit(1)

# # ------------------ TEST GENERATION ------------------ #
# try:
#     prompt = "Hello, I am testing Llama 3.2 on my 4060 Ti."
#     inputs = tokenizer(prompt, return_tensors="pt").to(device)
#     print("\n🔹 Generating text...")
#     outputs = model.generate(
#         **inputs,
#         max_new_tokens=50,
#         do_sample=True,
#         temperature=0.7,
#         top_p=0.9
#     )
#     decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
#     print("\n💬 Generated text:\n", decoded)
# except Exception as e:
#     print("❌ Generation failed:", e)

# print("\n🚀 Done!")




#########################################################################

import os
import torch
from transformers import AutoTokenizer, AutoProcessor, MllamaForConditionalGeneration, logging
from PIL import Image
import requests

# ------------------ DEBUGGING SETUP ------------------ #
logging.set_verbosity_info()  # Reduce verbosity to avoid clutter
torch.set_printoptions(profile="full")
print("🔹 Python version:", os.sys.version)
print("🔹 Torch version:", torch.__version__)
print("🔹 CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("🔹 CUDA device count:", torch.cuda.device_count())
    print("🔹 Current device:", torch.cuda.current_device())
    print("🔹 Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))
    print("🔹 GPU Memory:", f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
print("----------------------------------------------------\n")

# ------------------ PATHS ------------------ #
# Use consistent path naming
model_path = "C:/Users/hasan/.llama/checkpoints/Llama-3.2-11B-Vision-Instruct"
tokenizer_path = model_path  # Use same path for consistency

# ------------------ PROCESSOR & TOKENIZER ------------------ #
try:
    print("🔹 Loading processor and tokenizer...")
    # For vision models, use AutoProcessor instead of AutoTokenizer
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    print("✅ Processor loaded successfully")
except Exception as e:
    print("❌ Processor failed to load:", e)
    exit(1)

# ------------------ MODEL ------------------ #
try:
    print("\n🔹 Loading model...")
    
    # Check available GPU memory
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"🔹 Available GPU memory: {gpu_memory:.1f} GB")
        
        if gpu_memory < 16:  # If less than 16GB, use CPU offloading
            print("🔹 Using CPU offloading due to limited GPU memory...")
            model = MllamaForConditionalGeneration.from_pretrained(
                model_path,
                device_map="auto",  # Let it handle device placement automatically
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                use_safetensors=True,
                offload_folder="./offload",  # Temporary offload folder
            )
        else:
            print("🔹 Loading model entirely on GPU...")
            model = MllamaForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                use_safetensors=True,
            ).cuda()
    else:
        print("🔹 Loading model on CPU...")
        model = MllamaForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float32,  # Use float32 for CPU
            low_cpu_mem_usage=True,
            use_safetensors=True,
        )
    
    print("✅ Model loaded successfully")
    
    # Print model device information
    print("🔹 Model device mapping:")
    if hasattr(model, 'hf_device_map'):
        for name, device in model.hf_device_map.items():
            print(f"   {name}: {device}")
    
except Exception as e:
    print("❌ Model failed to load:", e)
    print("💡 Try reducing batch size or using CPU-only mode")
    exit(1)

# ------------------ TEST GENERATION (TEXT ONLY) ------------------ #
def test_text_generation():
    try:
        prompt = "<|begin_of_text|>Hello, I am testing Llama 3.2 Vision model. Can you tell me about yourself?"
        
        print("\n🔹 Testing text generation...")
        inputs = processor(text=prompt, return_tensors="pt")
        
        # Move inputs to appropriate device
        if torch.cuda.is_available() and not hasattr(model, 'hf_device_map'):
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=processor.tokenizer.eos_token_id
            )
        
        decoded = processor.decode(outputs[0], skip_special_tokens=True)
        print("\n💬 Generated text:")
        print(decoded)
        
    except Exception as e:
        print("❌ Text generation failed:", e)

# ------------------ TEST VISION GENERATION ------------------ #
def test_vision_generation():
    try:
        print("\n🔹 Testing vision + text generation...")
        
        # Create a simple test image or load one
        try:
            # Try to load a test image from the internet
            url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/0052a70beed5bf71b92610a43a52df6d286cd5f3/diffusers/rabbit.jpg"
            image = Image.open(requests.get(url, stream=True).raw)
            print("✅ Loaded test image from web")
        except:
            # Create a simple colored image if internet fails
            image = Image.new('RGB', (224, 224), color='red')
            print("✅ Created simple test image")
        
        prompt = "<|begin_of_text|><|image|>What do you see in this image?"
        
        inputs = processor(text=prompt, images=image, return_tensors="pt")
        
        # Move inputs to appropriate device
        if torch.cuda.is_available() and not hasattr(model, 'hf_device_map'):
            inputs = {k: v.cuda() if torch.is_tensor(v) else v for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=processor.tokenizer.eos_token_id
            )
        
        decoded = processor.decode(outputs[0], skip_special_tokens=True)
        print("\n👁️ Vision + Text response:")
        print(decoded)
        
    except Exception as e:
        print("❌ Vision generation failed:", e)
        print("💡 This might be normal if the model setup doesn't include vision components")

# ------------------ MAIN EXECUTION ------------------ #
if __name__ == "__main__":
    print("\n" + "="*50)
    print("🚀 Starting Llama 3.2 Vision Model Tests")
    print("="*50)
    
    # Test text generation
    test_text_generation()
    
    # Test vision generation
    test_vision_generation()
    
    # Memory cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"\n🔹 GPU Memory after cleanup: {torch.cuda.memory_allocated()/1024**3:.2f} GB allocated")
    
    print("\n🚀 Done!")