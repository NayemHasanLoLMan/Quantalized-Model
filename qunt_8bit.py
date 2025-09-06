import os
import torch
from transformers import (
    AutoProcessor, 
    MllamaForConditionalGeneration, 
    BitsAndBytesConfig,
    AutoConfig
)
from pathlib import Path
import shutil
import json

class ModelQuantizer:
    def __init__(self, original_model_path: str, quantized_model_path: str):
        """
        Initialize the Model Quantizer
        
        Args:
            original_model_path: Path to your current 50GB model
            quantized_model_path: Where to save the new quantized model
        """
        self.original_model_path = original_model_path
        self.quantized_model_path = quantized_model_path
        
    def quantize_and_save_8bit(self):
        """
        Create a permanent 8-bit quantized model and save it
        """
        print("🔄 Starting 8-bit quantization process...")
        print("=" * 60)
        print(f"📂 Original model: {self.original_model_path}")
        print(f"💾 Quantized model will be saved to: {self.quantized_model_path}")
        print("=" * 60)
        
        # Create output directory
        os.makedirs(self.quantized_model_path, exist_ok=True)
        
        try:
            # Step 1: Load processor and copy it
            print("🔄 Step 1: Loading and saving processor...")
            processor = AutoProcessor.from_pretrained(self.original_model_path, trust_remote_code=True)
            processor.save_pretrained(self.quantized_model_path)
            print("✅ Processor saved")
            
            # Step 2: Load model with 8-bit quantization
            print("🔄 Step 2: Loading model with 8-bit quantization...")
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=True
            )
            
            model = MllamaForConditionalGeneration.from_pretrained(
                self.original_model_path,
                quantization_config=quantization_config,
                device_map="auto",
                low_cpu_mem_usage=True,
                use_safetensors=True,
            )
            print("✅ Model loaded with 8-bit quantization")
            
            # Step 3: Save the quantized model
            print("🔄 Step 3: Saving quantized model...")
            model.save_pretrained(
                self.quantized_model_path,
                safe_serialization=True,
                max_shard_size="2GB"  # Split into manageable chunks
            )
            print("✅ Quantized model saved")
            
            # Step 4: Copy configuration files
            print("🔄 Step 4: Copying configuration files...")
            config_files = [
                "config.json", 
                "generation_config.json",
                "preprocessor_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
                "merges.txt",
                "special_tokens_map.json"
            ]
            
            for config_file in config_files:
                src_path = os.path.join(self.original_model_path, config_file)
                dst_path = os.path.join(self.quantized_model_path, config_file)
                if os.path.exists(src_path):
                    shutil.copy2(src_path, dst_path)
                    print(f"   ✅ Copied {config_file}")
            
            # Step 5: Create a quantization info file
            print("🔄 Step 5: Creating quantization info...")
            quant_info = {
                "quantization_method": "8bit",
                "original_model_path": self.original_model_path,
                "quantization_config": {
                    "load_in_8bit": True,
                    "llm_int8_enable_fp32_cpu_offload": True
                },
                "created_by": "ModelQuantizer",
                "description": "8-bit quantized version of Llama 3.2 Vision model"
            }
            
            with open(os.path.join(self.quantized_model_path, "quantization_info.json"), "w") as f:
                json.dump(quant_info, f, indent=2)
            
            print("✅ Quantization info saved")
            
            # Step 6: Check sizes
            self._compare_sizes()
            
            print("\n🎉 Quantization completed successfully!")
            print(f"📁 Your new quantized model is ready at: {self.quantized_model_path}")
            
        except Exception as e:
            print(f"❌ Error during quantization: {e}")
            raise
    
    def quantize_and_save_4bit(self):
        """
        Create a permanent 4-bit quantized model (even smaller)
        """
        print("🔄 Starting 4-bit quantization process...")
        print("=" * 60)
        print(f"📂 Original model: {self.original_model_path}")
        print(f"💾 Quantized model will be saved to: {self.quantized_model_path}")
        print("=" * 60)
        
        # Create output directory
        os.makedirs(self.quantized_model_path, exist_ok=True)
        
        try:
            # Step 1: Load processor and copy it
            print("🔄 Step 1: Loading and saving processor...")
            processor = AutoProcessor.from_pretrained(self.original_model_path, trust_remote_code=True)
            processor.save_pretrained(self.quantized_model_path)
            print("✅ Processor saved")
            
            # Step 2: Load model with 4-bit quantization
            print("🔄 Step 2: Loading model with 4-bit quantization...")
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16
            )
            
            model = MllamaForConditionalGeneration.from_pretrained(
                self.original_model_path,
                quantization_config=quantization_config,
                device_map="auto",
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                use_safetensors=True,
            )
            print("✅ Model loaded with 4-bit quantization")
            
            # Step 3: Save the quantized model
            print("🔄 Step 3: Saving quantized model...")
            model.save_pretrained(
                self.quantized_model_path,
                safe_serialization=True,
                max_shard_size="1GB"  # Smaller chunks for 4-bit
            )
            print("✅ Quantized model saved")
            
            # Copy configs and create info (similar to 8-bit method)
            self._copy_configs_and_create_info("4bit")
            self._compare_sizes()
            
            print("\n🎉 4-bit Quantization completed successfully!")
            print(f"📁 Your new quantized model is ready at: {self.quantized_model_path}")
            
        except Exception as e:
            print(f"❌ Error during quantization: {e}")
            raise
    
    def _copy_configs_and_create_info(self, quant_method):
        """Helper method to copy configs and create info file"""
        print("🔄 Step 4: Copying configuration files...")
        config_files = [
            "config.json", 
            "generation_config.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "special_tokens_map.json"
        ]
        
        for config_file in config_files:
            src_path = os.path.join(self.original_model_path, config_file)
            dst_path = os.path.join(self.quantized_model_path, config_file)
            if os.path.exists(src_path):
                shutil.copy2(src_path, dst_path)
                print(f"   ✅ Copied {config_file}")
        
        print("🔄 Step 5: Creating quantization info...")
        quant_config = {
            "8bit": {
                "load_in_8bit": True,
                "llm_int8_enable_fp32_cpu_offload": True
            },
            "4bit": {
                "load_in_4bit": True,
                "bnb_4bit_use_double_quant": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": "bfloat16"
            }
        }
        
        quant_info = {
            "quantization_method": quant_method,
            "original_model_path": self.original_model_path,
            "quantization_config": quant_config[quant_method],
            "created_by": "ModelQuantizer",
            "description": f"{quant_method} quantized version of Llama 3.2 Vision model"
        }
        
        with open(os.path.join(self.quantized_model_path, "quantization_info.json"), "w") as f:
            json.dump(quant_info, f, indent=2)
        
        print("✅ Quantization info saved")
    
    def _compare_sizes(self):
        """Compare original and quantized model sizes"""
        original_size = self._get_folder_size(self.original_model_path)
        quantized_size = self._get_folder_size(self.quantized_model_path)
        
        print("\n📊 Size Comparison:")
        print(f"   Original model: {original_size / (1024**3):.2f} GB")
        print(f"   Quantized model: {quantized_size / (1024**3):.2f} GB")
        print(f"   Size reduction: {((original_size - quantized_size) / original_size) * 100:.1f}%")
        print(f"   Space saved: {(original_size - quantized_size) / (1024**3):.2f} GB")
    
    def _get_folder_size(self, folder_path):
        """Calculate total size of a folder"""
        total_size = 0
        for dirpath, dirnames, filenames in os.walk(folder_path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                if os.path.exists(filepath):
                    total_size += os.path.getsize(filepath)
        return total_size

# Simple chatbot class that works with the quantized model
class SimpleQuantizedChatbot:
    def __init__(self, quantized_model_path: str):
        """Load a pre-quantized model"""
        self.model_path = quantized_model_path
        self.processor = None
        self.model = None
        self._load_quantized_model()
    
    def _load_quantized_model(self):
        """Load the pre-quantized model"""
        print("🔄 Loading pre-quantized model...")
        
        # Load processor
        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        
        # Check quantization info
        quant_info_path = os.path.join(self.model_path, "quantization_info.json")
        quant_method = "8bit"  # default
        
        if os.path.exists(quant_info_path):
            with open(quant_info_path, 'r') as f:
                quant_info = json.load(f)
            quant_method = quant_info['quantization_method']
            print(f"📋 Quantization method: {quant_method}")
        
        # Load the quantized model with appropriate quantization config
        if quant_method == "8bit":
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=True
            )
            self.model = MllamaForConditionalGeneration.from_pretrained(
                self.model_path,
                quantization_config=quantization_config,
                device_map="auto",
                low_cpu_mem_usage=True,
            )
        elif quant_method == "4bit":
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16
            )
            self.model = MllamaForConditionalGeneration.from_pretrained(
                self.model_path,
                quantization_config=quantization_config,
                device_map="auto",
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            )
        else:
            # Fallback for other quantization methods
            self.model = MllamaForConditionalGeneration.from_pretrained(
                self.model_path,
                device_map="auto",
                low_cpu_mem_usage=True,
                torch_dtype=torch.float16,
            )
        
        print("✅ Pre-quantized model loaded successfully!")
    
    def generate_response(self, prompt: str, max_new_tokens: int = 256):
        """Generate a response"""
        messages = [{"role": "user", "content": prompt}]
        formatted_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=formatted_prompt, return_tensors="pt")
        
        # Move to GPU if available
        if torch.cuda.is_available():
            inputs = {k: v.cuda() if torch.is_tensor(v) else v for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.processor.tokenizer.eos_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )
        
        full_response = self.processor.decode(outputs[0], skip_special_tokens=True)
        
        # Extract response
        if "<|start_header_id|>assistant<|end_header_id|>" in full_response:
            response = full_response.split("<|start_header_id|>assistant<|end_header_id|>")[-1].strip()
            response = response.replace("<|eot_id|>", "").strip()
        else:
            response = full_response[len(formatted_prompt):].strip()
        
        return response

def main():
    """Main function to quantize and test the model"""
    
    # Paths
    original_model = "C:/Users/hasan/.llama/checkpoints/Llama-3.2-11B-Vision-Instruct"
    quantized_8bit_model = "C:/Users/hasan/.llama/checkpoints/Llama-3.2-11B-Vision-Instruct-8bit"
    quantized_4bit_model = "C:/Users/hasan/.llama/checkpoints/Llama-3.2-11B-Vision-Instruct-4bit"
    
    print("🤖 Llama 3.2 Vision Model Quantizer")
    print("=" * 50)
    print("Choose quantization method:")
    print("1. 8-bit quantization (recommended - good balance)")
    print("2. 4-bit quantization (maximum compression)")
    print("3. Load existing quantized model")
    
    choice = input("\nEnter your choice (1-3): ").strip()
    
    if choice == "1":
        print("\n🔄 Starting 8-bit quantization...")
        quantizer = ModelQuantizer(original_model, quantized_8bit_model)
        quantizer.quantize_and_save_8bit()
        
        print("\n🧪 Testing quantized model...")
        chatbot = SimpleQuantizedChatbot(quantized_8bit_model)
        response = chatbot.generate_response("Hello, how are you?")
        print(f"🤖 Test response: {response}")
        
    elif choice == "2":
        print("\n🔄 Starting 4-bit quantization...")
        quantizer = ModelQuantizer(original_model, quantized_4bit_model)
        quantizer.quantize_and_save_4bit()
        
        print("\n🧪 Testing quantized model...")
        chatbot = SimpleQuantizedChatbot(quantized_4bit_model)
        response = chatbot.generate_response("Hello, how are you?")
        print(f"🤖 Test response: {response}")
        
    elif choice == "3":
        model_path = input("Enter path to quantized model: ").strip()
        if os.path.exists(model_path):
            chatbot = SimpleQuantizedChatbot(model_path)
            
            print("\n💬 Simple chat (type 'quit' to exit):")
            while True:
                user_input = input("You: ").strip()
                if user_input.lower() in ['quit', 'exit']:
                    break
                response = chatbot.generate_response(user_input)
                print(f"Bot: {response}")
        else:
            print("❌ Model path not found!")
    
    else:
        print("❌ Invalid choice!")

if __name__ == "__main__":
    main()