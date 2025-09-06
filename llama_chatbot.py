import os
import torch
from transformers import AutoProcessor, MllamaForConditionalGeneration, logging
from PIL import Image
import requests
from pathlib import Path
import base64
from io import BytesIO
import json
from typing import Optional, Union, List, Dict

class LlamaVisionChatbot:
    def __init__(self, model_path: str):
        """Initialize the Llama Vision Chatbot"""
        self.model_path = model_path
        self.processor = None
        self.model = None
        self.conversation_history = []
        self.device_info = {}
        self.input_device = None
        
        # Set up logging
        logging.set_verbosity_warning()
        
        # Initialize the model and processor
        self._setup_environment()
        self._load_model()
    
    def _setup_environment(self):
        """Setup and display environment information"""
        print("🤖 Llama 3.2 Vision Chatbot Initializing...")
        print("=" * 50)
        print(f"🔹 Python version: {os.sys.version.split()[0]}")
        print(f"🔹 Torch version: {torch.__version__}")
        print(f"🔹 CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            self.device_info = {
                'cuda_available': True,
                'device_count': torch.cuda.device_count(),
                'current_device': torch.cuda.current_device(),
                'device_name': torch.cuda.get_device_name(torch.cuda.current_device()),
                'total_memory': torch.cuda.get_device_properties(0).total_memory / 1024**3
            }
            
            print(f"🔹 CUDA device: {self.device_info['device_name']}")
            print(f"🔹 GPU Memory: {self.device_info['total_memory']:.1f} GB")
        else:
            self.device_info['cuda_available'] = False
            print("🔹 Running on CPU")
        print("=" * 50)
    
    def _load_model(self):
        """Load the model and processor"""
        try:
            print("🔄 Loading processor...")
            self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
            print("✅ Processor loaded successfully")
            
            print("🔄 Loading model...")
            if self.device_info.get('cuda_available', False):
                if self.device_info['total_memory'] >= 16:
                    print("🔄 Loading model on GPU...")
                    self.model = MllamaForConditionalGeneration.from_pretrained(
                        self.model_path,
                        device_map="auto",
                        torch_dtype=torch.float16,
                        low_cpu_mem_usage=True,
                        use_safetensors=True,
                    )
                else:
                    print("🔄 Loading model with CPU offloading...")
                    self.model = MllamaForConditionalGeneration.from_pretrained(
                        self.model_path,
                        device_map="auto",
                        torch_dtype=torch.float16,
                        low_cpu_mem_usage=True,
                        use_safetensors=True,
                        offload_folder="./offload",
                    )
            else:
                print("🔄 Loading model on CPU...")
                self.model = MllamaForConditionalGeneration.from_pretrained(
                    self.model_path,
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=True,
                    use_safetensors=True,
                )
            
            print("✅ Model loaded successfully")
            self._print_device_mapping()
            
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            raise
    
    def _print_device_mapping(self):
        """Print model device mapping for debugging"""
        if hasattr(self.model, 'hf_device_map'):
            print("🔹 Model device mapping:")
            gpu_layers = sum(1 for device in self.model.hf_device_map.values() if str(device) == '0')
            cpu_layers = sum(1 for device in self.model.hf_device_map.values() if device == 'cpu')
            disk_layers = sum(1 for device in self.model.hf_device_map.values() if device == 'disk')
            
            print(f"   📊 GPU layers: {gpu_layers}")
            print(f"   📊 CPU layers: {cpu_layers}")
            print(f"   📊 Disk layers: {disk_layers}")
            
            # Find and store the input device for later use
            self.input_device = self._get_input_device()
            print(f"   🎯 Input device: {self.input_device}")
    
    def _get_input_device(self):
        """Determine the correct device for inputs"""
        if not hasattr(self.model, 'hf_device_map'):
            return 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Look for embedding layer first
        for name, device in self.model.hf_device_map.items():
            if any(keyword in name.lower() for keyword in ['embed_tokens', 'embed', 'embedding']):
                return device
        
        # Look for the first language model layer
        for name, device in self.model.hf_device_map.items():
            if 'language_model.layers.0' in name:
                return device
        
        # Fallback to first device in mapping
        return list(self.model.hf_device_map.values())[0]
    
    def _prepare_inputs(self, prompt: str, image: Optional[Image.Image] = None):
        """Prepare inputs for the model"""
        if image is not None:
            # Format prompt for vision input with proper chat template
            messages = [
                {
                    "role": "user", 
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt}
                    ]
                }
            ]
            formatted_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            inputs = self.processor(text=formatted_prompt, images=image, return_tensors="pt")
        else:
            # Format prompt for text-only input with proper chat template
            messages = [{"role": "user", "content": prompt}]
            formatted_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            inputs = self.processor(text=formatted_prompt, return_tensors="pt")
        
        return inputs, formatted_prompt
    
    def generate_response(self, 
                         prompt: str, 
                         image: Optional[Union[str, Image.Image]] = None,
                         max_new_tokens: int = 5000,
                         do_sample: bool = False,
                         repetition_penalty: float = 1.1) -> Dict[str, str]:
        """
        Generate a response from the chatbot
        
        Args:
            prompt: Text input/question
            image: Optional image (file path, URL, or PIL Image)
            max_new_tokens: Maximum number of new tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            do_sample: Whether to use sampling
            
        Returns:
            Dictionary containing the response and metadata
        """
        
        try:
            # Process image if provided
            processed_image = None
            if image is not None:
                processed_image = self._process_image(image)
                if processed_image is None:
                    return {"error": "Failed to process image", "response": ""}
            
            # Prepare inputs
            inputs, formatted_prompt = self._prepare_inputs(prompt, processed_image)
            
            # Move inputs to appropriate device
            inputs = self._move_inputs_to_device(inputs)
            
            # Generate response
            print("🔄 Generating response...")
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    repetition_penalty=repetition_penalty,
                    pad_token_id=self.processor.tokenizer.eos_token_id,
                    eos_token_id=self.processor.tokenizer.eos_token_id,
                )
            
            # Decode response
            full_response = self.processor.decode(outputs[0], skip_special_tokens=True)
            
            # Extract only the new generated part (remove the original prompt)
            # For chat templates, look for assistant response markers
            if "<|start_header_id|>assistant<|end_header_id|>" in full_response:
                # Extract everything after the assistant marker
                parts = full_response.split("<|start_header_id|>assistant<|end_header_id|>")
                if len(parts) > 1:
                    response = parts[-1].strip()
                    # Remove any end tokens that might be present
                    response = response.replace("<|eot_id|>", "").strip()
                else:
                    response = full_response.strip()
            elif full_response.startswith(formatted_prompt):
                response = full_response[len(formatted_prompt):].strip()
            else:
                # Fallback: try to extract the last part after input tokens
                input_length = len(inputs['input_ids'][0])
                output_tokens = outputs[0][input_length:]
                response = self.processor.decode(output_tokens, skip_special_tokens=True).strip()
            
            # Add to conversation history
            conversation_entry = {
                "prompt": prompt,
                "response": response,
                "has_image": processed_image is not None,
                "timestamp": self._get_timestamp()
            }
            self.conversation_history.append(conversation_entry)
            
            return {
                "response": response,
                "full_response": full_response,
                "tokens_generated": len(outputs[0]) - len(inputs['input_ids'][0]),
                "has_image": processed_image is not None
            }
            
        except Exception as e:
            error_msg = f"Error generating response: {str(e)}"
            print(f"❌ {error_msg}")
            return {"error": error_msg, "response": ""}
    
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
    
    def _move_inputs_to_device(self, inputs):
        """Move inputs to the correct device based on model's device mapping"""
        try:
            target_device = self.input_device or self._get_input_device()
            
            # Only move if target device is GPU
            if target_device not in ['cpu', 'disk'] and target_device is not None:
                device_str = f"cuda:{target_device}" if isinstance(target_device, int) else str(target_device)
                inputs = {k: v.to(device_str) if torch.is_tensor(v) else v for k, v in inputs.items()}
                # Only print this message once to avoid spam
                if not hasattr(self, '_device_move_logged'):
                    print(f"🔄 Moving inputs to device: {device_str}")
                    self._device_move_logged = True
            
            return inputs
            
        except Exception as e:
            print(f"⚠️ Warning: Could not move inputs to optimal device: {e}")
            return inputs
    
    def _get_timestamp(self):
        """Get current timestamp"""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    def chat_interactive(self):
        """Start an interactive chat session"""
        print("\n🤖 Llama 3.2 Vision Chatbot Ready!")
        print("📝 Commands:")
        print("   - Type your message and press Enter")
        print("   - Type 'image:path/to/image.jpg your question' to include an image")
        print("   - Type 'url:https://example.com/image.jpg your question' to use web image")
        print("   - Type 'quit' or 'exit' to end the chat")
        print("   - Type 'history' to see conversation history")
        print("   - Type 'clear' to clear conversation history")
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
                
                if user_input.lower() == 'history':
                    self._show_history()
                    continue
                
                if user_input.lower() == 'clear':
                    self.conversation_history = []
                    print("🗑️ Conversation history cleared!")
                    continue
                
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
                
                elif user_input.startswith('url:'):
                    parts = user_input.split(' ', 1)
                    if len(parts) > 1:
                        image_url = parts[0][4:]  # Remove 'url:' prefix
                        prompt = parts[1]
                        image = image_url
                
                # Generate response
                result = self.generate_response(prompt, image)
                
                if "error" in result:
                    print(f"❌ {result['error']}")
                else:
                    print(f"\n🤖 Llama: {result['response']}")
                    if 'tokens_generated' in result:
                        print(f"📊 Tokens generated: {result['tokens_generated']}")
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ An error occurred: {e}")
    
    def _show_history(self):
        """Show conversation history"""
        if not self.conversation_history:
            print("📝 No conversation history yet.")
            return
        
        print(f"\n📜 Conversation History ({len(self.conversation_history)} entries):")
        print("-" * 50)
        for i, entry in enumerate(self.conversation_history[-5:], 1):  # Show last 5
            icon = "🖼️" if entry['has_image'] else "💬"
            print(f"{i}. {icon} [{entry['timestamp']}]")
            print(f"   👤: {entry['prompt'][:60]}{'...' if len(entry['prompt']) > 60 else ''}")
            print(f"   🤖: {entry['response'][:60]}{'...' if len(entry['response']) > 60 else ''}")
            print()
    
    def _show_memory_usage(self):
        """Show GPU memory usage"""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            cached = torch.cuda.memory_reserved() / 1024**3
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            
            print(f"🧠 GPU Memory Usage:")
            print(f"   Allocated: {allocated:.2f} GB")
            print(f"   Cached: {cached:.2f} GB") 
            print(f"   Total: {total:.2f} GB")
            print(f"   Usage: {(allocated/total)*100:.1f}%")
        else:
            print("🧠 Running on CPU - no GPU memory to display")
    
    def cleanup(self):
        """Cleanup GPU memory"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("🧹 GPU memory cleared")

# Convenience function for single responses
def ask_llama(prompt: str, 
              image: Optional[Union[str, Image.Image]] = None,
              model_path: str = "C:/Users/hasan/.llama/checkpoints/Llama-3.2-11B-Vision-Instruct",
              **kwargs) -> str:
    """
    Quick function to get a single response from Llama
    
    Args:
        prompt: Question or text input
        image: Optional image (path, URL, or PIL Image)
        model_path: Path to the model
        **kwargs: Additional generation parameters
    
    Returns:
        Generated response text
    """
    global _chatbot_instance
    
    # Use global instance to avoid reloading model
    if '_chatbot_instance' not in globals() or _chatbot_instance is None:
        _chatbot_instance = LlamaVisionChatbot(model_path)
    
    result = _chatbot_instance.generate_response(prompt, image, **kwargs)
    return result.get('response', result.get('error', 'No response generated'))

# Global instance for the convenience function
_chatbot_instance = None

# Main execution
if __name__ == "__main__":
    model_path = "C:/Users/hasan/.llama/checkpoints/Llama-3.2-11B-Vision-Instruct"
    
    try:
        # Initialize chatbot
        chatbot = LlamaVisionChatbot(model_path)
        
        # Start interactive chat
        chatbot.chat_interactive()
        
        # Cleanup
        chatbot.cleanup()
        
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        print(f"❌ Fatal error: {e}")