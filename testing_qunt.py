import os
import torch
from transformers import AutoProcessor, MllamaForConditionalGeneration, BitsAndBytesConfig
from PIL import Image
import requests
from pathlib import Path
import base64
from io import BytesIO
import json
from typing import Optional, Union
import time

class WorkingQuantizedChatbot:
    def __init__(self, quantized_model_path: str):
        """
        Load and use your quantized model properly
        
        Args:
            quantized_model_path: Path to your quantized model folder
        """
        self.model_path = quantized_model_path
        self.processor = None
        self.model = None
        self.conversation_history = []
        
        print(f"🤖 Loading Quantized Llama 3.2 Vision Chatbot")
        print(f"📁 Model path: {quantized_model_path}")
        print("=" * 60)
        
        self._load_quantized_model()
        
    def _load_quantized_model(self):
        """Properly load the quantized model"""
        try:
            # Step 1: Load processor
            print("🔄 Loading processor...")
            self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
            print("✅ Processor loaded")
            
            # Step 2: Check quantization info
            quant_info_path = os.path.join(self.model_path, "quantization_info.json")
            quant_method = "8bit"  # default assumption
            
            if os.path.exists(quant_info_path):
                with open(quant_info_path, 'r') as f:
                    quant_info = json.load(f)
                quant_method = quant_info.get('quantization_method', '8bit')
                print(f"📋 Detected quantization: {quant_method}")
            else:
                print("📋 No quantization info found, assuming 8bit")
            
            # Step 3: Load model with proper quantization config
            print(f"🔄 Loading {quant_method} quantized model...")
            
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
                # Fallback loading
                self.model = MllamaForConditionalGeneration.from_pretrained(
                    self.model_path,
                    device_map="auto",
                    torch_dtype=torch.float16,
                    low_cpu_mem_usage=True,
                )
            
            print("✅ Quantized model loaded successfully!")
            self._print_model_info()
            
        except Exception as e:
            print(f"❌ Error loading quantized model: {e}")
            print("\n🔧 Troubleshooting tips:")
            print("1. Make sure bitsandbytes is installed: pip install bitsandbytes")
            print("2. Try loading with different parameters")
            print("3. Check if CUDA is available")
            raise
    
    def _print_model_info(self):
        """Print model information"""
        print("\n🔹 Model Information:")
        
        # GPU memory usage
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            print(f"   📊 GPU Memory Used: {allocated:.2f} GB")
            
        # Device mapping info
        if hasattr(self.model, 'hf_device_map'):
            gpu_layers = sum(1 for device in self.model.hf_device_map.values() if str(device) == '0')
            cpu_layers = sum(1 for device in self.model.hf_device_map.values() if device == 'cpu')
            print(f"   📊 GPU layers: {gpu_layers}")
            print(f"   📊 CPU layers: {cpu_layers}")
        
        print("   ✅ Model ready for inference!")
    
    def generate_response(self, 
                         prompt: str, 
                         image: Optional[Union[str, Image.Image]] = None,
                         max_new_tokens: int = 5000 ,
                         do_sample: bool = False,
                         temperature: float = 0.6,
                         top_p: float = 0.9):
        """
        Generate response from the quantized model
        """
        try:
            start_time = time.time()
            
            # Process image if provided
            processed_image = None
            if image is not None:
                processed_image = self._process_image(image)
                if processed_image is None:
                    return {"error": "Failed to process image"}
            
            # Prepare inputs with chat template
            if processed_image is not None:
                messages = [
                    {
                        "role": "user", 
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": prompt}
                        ]
                    }
                ]
            else:
                messages = [{"role": "user", "content": prompt}]
            
            formatted_prompt = self.processor.apply_chat_template(
                messages, 
                add_generation_prompt=True, 
                tokenize=False
            )
            
            # Tokenize
            inputs = self.processor(
                text=formatted_prompt, 
                images=processed_image, 
                return_tensors="pt"
            )
            
            # Move to appropriate device
            if torch.cuda.is_available():
                inputs = {k: v.cuda() if torch.is_tensor(v) else v for k, v in inputs.items()}
            
            print("🔄 Generating response...")
            
            # Generate
            generation_kwargs = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": self.processor.tokenizer.eos_token_id,
                "eos_token_id": self.processor.tokenizer.eos_token_id,
                "use_cache": True,
                "do_sample": do_sample,
            }
            
            if do_sample:
                generation_kwargs.update({
                    "temperature": temperature,
                    "top_p": top_p,
                })
            
            with torch.no_grad():
                outputs = self.model.generate(**inputs, **generation_kwargs)
            
            # Decode response
            full_response = self.processor.decode(outputs[0], skip_special_tokens=True)
            
            # Extract assistant response
            if "<|start_header_id|>assistant<|end_header_id|>" in full_response:
                response = full_response.split("<|start_header_id|>assistant<|end_header_id|>")[-1].strip()
                response = response.replace("<|eot_id|>", "").strip()
            else:
                # Fallback extraction
                response = full_response[len(formatted_prompt):].strip()
            
            # Calculate metrics
            generation_time = time.time() - start_time
            tokens_generated = len(outputs[0]) - len(inputs['input_ids'][0])
            tokens_per_second = tokens_generated / generation_time if generation_time > 0 else 0
            
            # Store in history
            self.conversation_history.append({
                "prompt": prompt,
                "response": response,
                "has_image": processed_image is not None,
                "generation_time": generation_time,
                "tokens_per_second": tokens_per_second,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            })
            
            return {
                "response": response,
                "tokens_generated": tokens_generated,
                "generation_time": generation_time,
                "tokens_per_second": tokens_per_second,
                "has_image": processed_image is not None
            }
            
        except Exception as e:
            print(f"❌ Generation error: {e}")
            return {"error": f"Generation failed: {e}"}
    
    def _process_image(self, image: Union[str, Image.Image]) -> Optional[Image.Image]:
        """Process different image input types"""
        try:
            if isinstance(image, str):
                if image.startswith(('http://', 'https://')):
                    # URL
                    response = requests.get(image, stream=True)
                    response.raise_for_status()
                    return Image.open(BytesIO(response.content)).convert('RGB')
                elif os.path.exists(image):
                    # File path
                    return Image.open(image).convert('RGB')
                else:
                    # Base64 string
                    try:
                        image_data = base64.b64decode(image)
                        return Image.open(BytesIO(image_data)).convert('RGB')
                    except:
                        print("❌ Invalid image input")
                        return None
            elif isinstance(image, Image.Image):
                return image.convert('RGB')
            else:
                print("❌ Unsupported image type")
                return None
                
        except Exception as e:
            print(f"❌ Error processing image: {e}")
            return None
    
    def chat_interactive(self):
        """Interactive chat session"""
        print(f"\n🤖 Quantized Llama 3.2 Vision Chat Ready!")
        print("💬 Commands:")
        print("   - Type your message and press Enter")
        print("   - Type 'image:path/to/image.jpg your question' for image analysis")
        print("   - Type 'quit' or 'exit' to end")
        print("   - Type 'memory' to check GPU memory usage")
        print("=" * 60)
        
        while True:
            try:
                user_input = input("\n👤 You: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ['quit', 'exit', 'bye']:
                    print("👋 Goodbye!")
                    break
                
                if user_input.lower() == 'memory':
                    self._show_memory_usage()
                    continue
                
                # Parse image input
                image = None
                prompt = user_input
                
                if user_input.startswith('image:'):
                    parts = user_input.split(' ', 1)
                    if len(parts) > 1:
                        image_path = parts[0][6:]  # Remove 'image:' prefix
                        prompt = parts[1]
                        image = image_path
                
                # Generate response
                result = self.generate_response(prompt, image)
                
                if "error" in result:
                    print(f"❌ {result['error']}")
                else:
                    print(f"\n🤖 Response: {result['response']}")
                    print(f"📊 {result['tokens_generated']} tokens | "
                          f"{result['generation_time']:.2f}s | "
                          f"{result['tokens_per_second']:.1f} tok/s")
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
    
    def _show_memory_usage(self):
        """Show current memory usage"""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            cached = torch.cuda.memory_reserved() / 1024**3
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            
            print(f"🧠 GPU Memory Usage:")
            print(f"   Used: {allocated:.2f} GB")
            print(f"   Cached: {cached:.2f} GB")
            print(f"   Total: {total:.2f} GB")
            print(f"   Usage: {(allocated/total)*100:.1f}%")
        else:
            print("🧠 Running on CPU - no GPU memory stats")

# Simple usage example
def quick_test(model_path: str):
    """Quick test of the quantized model"""
    print("🧪 Quick Test of Quantized Model")
    print("-" * 40)
    
    try:
        chatbot = WorkingQuantizedChatbot(model_path)
        
        # Test simple response
        result = chatbot.generate_response("Hello! How are you today?")
        
        if "error" in result:
            print(f"❌ Test failed: {result['error']}")
        else:
            print(f"✅ Test successful!")
            print(f"🤖 Response: {result['response']}")
            print(f"📊 Speed: {result['tokens_per_second']:.1f} tokens/second")
            
        return chatbot
        
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        return None

if __name__ == "__main__":
    # Your quantized model path
    quantized_model_path = "C:/Users/hasan/.llama/checkpoints/Llama-3.2-11B-Vision-Instruct-8bit"
    
    print("🚀 Choose an option:")
    print("1. Quick test")
    print("2. Interactive chat")
    
    choice = input("Enter choice (1-2): ").strip()
    
    if choice == "1":
        chatbot = quick_test(quantized_model_path)
    elif choice == "2":
        try:
            chatbot = WorkingQuantizedChatbot(quantized_model_path)
            chatbot.chat_interactive()
        except Exception as e:
            print(f"❌ Failed to start chatbot: {e}")
    else:
        print("❌ Invalid choice!")