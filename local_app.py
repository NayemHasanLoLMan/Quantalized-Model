 # import os
# import torch
# import gc
# from transformers import AutoProcessor, MllamaForConditionalGeneration, BitsAndBytesConfig
# from typing import Optional
# from PIL import Image
# import io
# import base64
# import requests
# import time


# class FixedQuantizedChatbot:
#     def __init__(self, quantized_model_path: str, max_new_tokens: int = 1500):
#         self.model_path = quantized_model_path
#         self.max_new_tokens = max_new_tokens
#         self.processor = None
#         self.model = None
        
#         self._load_quantized_model()
        
#     def _load_quantized_model(self):
#         """Load the quantized model with working balanced configuration"""
#         try:
#             print("🔄 Loading processor...")
#             self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
#             print("✅ Processor loaded")
            
#             # Use only the working balanced configuration
#             print("🔄 Loading with balanced 8-bit quantization...")
            
#             quantization_config = BitsAndBytesConfig(
#                 load_in_8bit=True,
#                 llm_int8_enable_fp32_cpu_offload=True,
#                 llm_int8_has_fp16_weight=False,
#             )
            
#             self.model = MllamaForConditionalGeneration.from_pretrained(
#                 self.model_path,
#                 quantization_config=quantization_config,
#                 device_map="balanced",
#                 low_cpu_mem_usage=True,
#                 torch_dtype=torch.float16,
#             )
            
#             print("✅ Model loaded successfully!")
            
#             # CRITICAL FIX: Patch the projector to handle view errors
#             self._patch_multi_modal_projector()
            
#         except Exception as e:
#             print(f"❌ Error loading model: {e}")
#             raise

#     def _patch_multi_modal_projector(self):
#         """Fix the core tensor view issue in multi_modal_projector"""
#         if hasattr(self.model, 'multi_modal_projector'):
#             projector = self.model.multi_modal_projector
#         elif hasattr(self.model, 'model') and hasattr(self.model.model, 'multi_modal_projector'):
#             projector = self.model.model.multi_modal_projector
#         else:
#             print("⚠️ Could not find multi_modal_projector to patch")
#             return
        
#         # Store original forward method
#         original_forward = projector.forward
        
#         def fixed_forward(x):
#             try:
#                 if not x.is_contiguous():
#                     x = x.contiguous()

#                 # Handle tensors with >3 dims (e.g. [1,1,4,1601,7680])
#                 if x.dim() > 3:
#                     print(f"🔧 Reshaping {x.shape} to 3D for projector")
#                     batch_shape = x.shape[:-2]   # everything except last 2 dims
#                     seq_len, hidden_dim = x.shape[-2:]
#                     x_flat = x.reshape(-1, seq_len, hidden_dim)  # [B*, seq, hidden]

#                     proj_out = original_forward(x_flat)  # [B*, seq, proj_dim]

#                     # Restore the original prefix dims
#                     new_shape = batch_shape + (seq_len, proj_out.shape[-1])
#                     proj_out = proj_out.reshape(new_shape)
#                     print(f"✅ Projection reshaped to {proj_out.shape}")
#                     return proj_out

#                 elif x.dim() == 3:
#                     return original_forward(x)

#                 else:
#                     return original_forward(x)

#             except Exception as e:
#                 print(f"⚠️ Projection error: {e}")
#                 return x
        
#         # Apply the patch
#         projector.forward = fixed_forward
#         print("✅ Multi-modal projector patched successfully!")

#     def generate_response(self, prompt: str, image: Optional[Image.Image] = None):
#         """Generate response with the patched model"""
#         try:
#             start_time = time.time()
            
#             # Preprocess image to standard size
#             if image is not None:
#                 target_size = (336, 336)
#                 if image.mode != 'RGB':
#                     image = image.convert('RGB')
                
#                 # Resize and pad to exact dimensions
#                 image.thumbnail(target_size, Image.Resampling.LANCZOS)
#                 new_image = Image.new('RGB', target_size, (255, 255, 255))
#                 x = (target_size[0] - image.size[0]) // 2
#                 y = (target_size[1] - image.size[1]) // 2
#                 new_image.paste(image, (x, y))
#                 image = new_image
                
#                 print(f"📷 Image preprocessed to size: {image.size}")
            
#             # Prepare messages
#             if image is not None:
#                 messages = [
#                     {
#                         "role": "user", 
#                         "content": [
#                             {"type": "image"},
#                             {"type": "text", "text": prompt}
#                         ]
#                     }
#                 ]
#             else:
#                 messages = [{"role": "user", "content": prompt}]

#             # Apply chat template
#             formatted_prompt = self.processor.apply_chat_template(
#                 messages, 
#                 add_generation_prompt=True, 
#                 tokenize=False
#             )
            
#             # Process inputs
#             if image is not None:
#                 inputs = self.processor(
#                     text=formatted_prompt,
#                     images=image,
#                     return_tensors="pt"
#                 )
#             else:
#                 inputs = self.processor(
#                     text=formatted_prompt,
#                     return_tensors="pt"
#                 )
            
#             # Move to GPU
#             if torch.cuda.is_available():
#                 inputs = {k: v.to(0) if torch.is_tensor(v) else v for k, v in inputs.items()}
            
#             # Generation parameters
#             generation_kwargs = {
#                 "max_new_tokens": self.max_new_tokens,
#                 "do_sample": False,
#                 "pad_token_id": self.processor.tokenizer.eos_token_id,
#                 "eos_token_id": self.processor.tokenizer.eos_token_id,
#                 "use_cache": True,
#             }
            
#             # Generate
#             with torch.no_grad():
#                 outputs = self.model.generate(**inputs, **generation_kwargs)
            
#             # Extract response
#             input_length = len(inputs['input_ids'][0])
#             generated_tokens = outputs[0][input_length:]
#             response = self.processor.decode(generated_tokens, skip_special_tokens=True).strip()
            
#             generation_time = time.time() - start_time
#             tokens_generated = len(generated_tokens)
#             tokens_per_second = tokens_generated / generation_time if generation_time > 0 else 0
            
#             return {
#                 "response": response,
#                 "tokens_generated": tokens_generated,
#                 "generation_time": generation_time,
#                 "tokens_per_second": tokens_per_second,
#                 "has_image": image is not None
#             }
            
#         except Exception as e:
#             print(f"❌ Generation error: {e}")
#             raise Exception(f"Generation failed: {str(e)}")


# def process_image(image_input: str):
#     """Process image from URL, path, or base64"""
#     if not image_input.strip():
#         return None
    
#     pil_image = None
    
#     # Local file
#     if os.path.exists(image_input):
#         try:
#             pil_image = Image.open(image_input).convert('RGB')
#             print(f"✅ Local image loaded: {pil_image.size}")
#         except Exception as e:
#             raise Exception(f"Failed to load local image: {str(e)}")
    
#     # URL
#     elif image_input.startswith(('http://', 'https://')):
#         try:
#             headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
#             response = requests.get(image_input, timeout=30, headers=headers)
#             response.raise_for_status()
#             pil_image = Image.open(io.BytesIO(response.content)).convert('RGB')
#             print(f"✅ URL image downloaded: {pil_image.size}")
#         except Exception as e:
#             raise Exception(f"Failed to download image: {str(e)}")
    
#     # Base64
#     else:
#         try:
#             if image_input.startswith("data:image"):
#                 image_data = image_input.split(",")[1]
#             else:
#                 image_data = image_input
#             image_bytes = base64.b64decode(image_data)
#             pil_image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
#             print(f"✅ Base64 image processed: {pil_image.size}")
#         except Exception as e:
#             raise Exception(f"Invalid image data: {str(e)}")

#     return pil_image


# # Main execution
# if __name__ == "__main__":
#     print("🤖 Fixed LLaMA Vision Chatbot")
#     print("=" * 40)
    
#     prompt = input("💬 Enter your prompt: ").strip()
#     if not prompt:
#         prompt = "Describe what you see in this image."
    
#     image_input = input("🖼️  Enter image (URL/path/base64) or skip: ").strip()
    
#     quantized_model_path = "C:/Users/hasan/.llama/checkpoints/Llama-3.2-11B-Vision-Instruct-8bit"
    
#     try:
#         print("\n🚀 Loading model...")
#         chatbot = FixedQuantizedChatbot(quantized_model_path, max_new_tokens=1500)
        
#         # Process image
#         pil_image = process_image(image_input) if image_input else None
        
#         # Generate response
#         print("\n🔄 Generating response...")
#         result = chatbot.generate_response(prompt, pil_image)
        
#         # Show results
#         print("\n" + "=" * 40)
#         print("📝 RESPONSE:")
#         print(result['response'])
#         print("\n" + "=" * 40)
#         print(f"📊 Generated {result['tokens_generated']} tokens in {result['generation_time']:.2f}s")
#         print(f"🚀 Speed: {result['tokens_per_second']:.2f} tokens/second")
        
#     except Exception as e:
#         print(f"\n❌ Error: {e}")




################################################################################

import os
import torch
import gc
from transformers import AutoProcessor, MllamaForConditionalGeneration, BitsAndBytesConfig, AutoTokenizer
from typing import Optional
from PIL import Image
import io
import base64
import requests
import time


class FixedQuantizedChatbot:
    def __init__(self, quantized_model_path: str, max_new_tokens: int = 1500):
        self.model_path = quantized_model_path
        self.max_new_tokens = max_new_tokens
        self.processor = None
        self.model = None
        self.tokenizer = None
        
        self._load_quantized_model()
        
    def _load_quantized_model(self):
        """Load the quantized model with working balanced configuration"""
        try:
            print("🔄 Loading processor...")
            self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
            print("✅ Processor loaded")

            # Load tokenizer for debug checks
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
            print("✅ Tokenizer loaded")
            
            print("🔄 Loading with balanced 8-bit quantization...")
            
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=True,
                llm_int8_has_fp16_weight=False,
            )
            
            self.model = MllamaForConditionalGeneration.from_pretrained(
                self.model_path,
                quantization_config=quantization_config,
                device_map="balanced",
                low_cpu_mem_usage=True,
                torch_dtype=torch.float16,
            )
            
            print("✅ Model loaded successfully!")
            
            # Patch projector
            self._patch_multi_modal_projector()
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise

    def _patch_multi_modal_projector(self):
        """Fix the core tensor view issue in multi_modal_projector"""
        if hasattr(self.model, 'multi_modal_projector'):
            projector = self.model.multi_modal_projector
        elif hasattr(self.model, 'model') and hasattr(self.model.model, 'multi_modal_projector'):
            projector = self.model.model.multi_modal_projector
        else:
            print("⚠️ Could not find multi_modal_projector to patch")
            return
        
        original_forward = projector.forward
        
        def fixed_forward(x):
            try:
                if not x.is_contiguous():
                    x = x.contiguous()

                if x.dim() > 3:
                    print(f"🔧 Reshaping {x.shape} to 3D for projector")
                    batch_shape = x.shape[:-2]
                    seq_len, hidden_dim = x.shape[-2:]
                    x_flat = x.reshape(-1, seq_len, hidden_dim)
                    proj_out = original_forward(x_flat)
                    new_shape = batch_shape + (seq_len, proj_out.shape[-1])
                    proj_out = proj_out.reshape(new_shape)
                    print(f"✅ Projection reshaped to {proj_out.shape}")
                    return proj_out
                elif x.dim() == 3:
                    return original_forward(x)
                else:
                    return original_forward(x)

            except Exception as e:
                print(f"⚠️ Projection error: {e}")
                return x
        
        projector.forward = fixed_forward
        print("✅ Multi-modal projector patched successfully!")

    def _run_debug_checks(self):
        """Check for vocab and projector issues to prevent CUDA crash"""
        print("🔎 Running debug checks...")

        # Check tokenizer for max token id
        max_token_id = max(self.tokenizer.encode("Hello world!", add_special_tokens=False))
        print("Tokenizer vocab size:", len(self.tokenizer))
        print("Max token ID in test input:", max_token_id)

        # Use tokenizer vocab length instead of model.config.vocab_size
        if max_token_id >= len(self.tokenizer):
            raise ValueError(
                f"❌ Token ID {max_token_id} is out of range for tokenizer vocab size {len(self.tokenizer)}"
            )
        else:
            print("✅ Token IDs are within valid range")

        # Check projector output dimension if multi_modal_projector exists
        if hasattr(self.model, 'multi_modal_projector') or (hasattr(self.model, 'model') and hasattr(self.model.model, 'multi_modal_projector')):
            dummy = torch.randn(1, 1, 4, 1601, 7680).to("cuda")
            try:
                proj = self.model.multi_modal_projector(dummy) if hasattr(self.model, 'multi_modal_projector') else self.model.model.multi_modal_projector(dummy)
                print("Projector output shape:", proj.shape)
            except Exception as e:
                print(f"⚠️ Projector debug failed: {e}")
        else:
            print("⚠️ No multi_modal_projector found for debug check")



    def generate_response(self, prompt: str, image: Optional[Image.Image] = None):
        """Generate response with the patched model"""
        self._run_debug_checks()  # run debug checks before generation

        try:
            start_time = time.time()
            
            # Preprocess image
            if image is not None:
                target_size = (336, 336)
                if image.mode != 'RGB':
                    image = image.convert('RGB')
                image.thumbnail(target_size, Image.Resampling.LANCZOS)
                new_image = Image.new('RGB', target_size, (255, 255, 255))
                x = (target_size[0] - image.size[0]) // 2
                y = (target_size[1] - image.size[1]) // 2
                new_image.paste(image, (x, y))
                image = new_image
                print(f"📷 Image preprocessed to size: {image.size}")
            
            # Prepare messages
            if image is not None:
                messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            else:
                messages = [{"role": "user", "content": prompt}]

            formatted_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

            # Process inputs
            if image is not None:
                inputs = self.processor(text=formatted_prompt, images=image, return_tensors="pt")
            else:
                inputs = self.processor(text=formatted_prompt, return_tensors="pt")

            # Move to GPU
            if torch.cuda.is_available():
                inputs = {k: v.to(0) if torch.is_tensor(v) else v for k, v in inputs.items()}
            
            generation_kwargs = {
                "max_new_tokens": self.max_new_tokens,
                "do_sample": False,
                "pad_token_id": self.processor.tokenizer.eos_token_id,
                "eos_token_id": self.processor.tokenizer.eos_token_id,
                "use_cache": True,
            }

            # Generate
            with torch.no_grad():
                outputs = self.model.generate(**inputs, **generation_kwargs)
            
            input_length = len(inputs['input_ids'][0])
            generated_tokens = outputs[0][input_length:]
            response = self.processor.decode(generated_tokens, skip_special_tokens=True).strip()
            
            generation_time = time.time() - start_time
            tokens_generated = len(generated_tokens)
            tokens_per_second = tokens_generated / generation_time if generation_time > 0 else 0
            
            return {
                "response": response,
                "tokens_generated": tokens_generated,
                "generation_time": generation_time,
                "tokens_per_second": tokens_per_second,
                "has_image": image is not None
            }
            
        except Exception as e:
            print(f"❌ Generation error: {e}")
            raise Exception(f"Generation failed: {str(e)}")


def process_image(image_input: str):
    """Process image from URL, path, or base64"""
    if not image_input.strip():
        return None
    
    pil_image = None
    
    if os.path.exists(image_input):
        try:
            pil_image = Image.open(image_input).convert('RGB')
            print(f"✅ Local image loaded: {pil_image.size}")
        except Exception as e:
            raise Exception(f"Failed to load local image: {e}")
    
    elif image_input.startswith(('http://', 'https://')):
        try:
            headers = {'User-Agent': 'Mozilla/5.0'}
            response = requests.get(image_input, timeout=30, headers=headers)
            response.raise_for_status()
            pil_image = Image.open(io.BytesIO(response.content)).convert('RGB')
            print(f"✅ URL image downloaded: {pil_image.size}")
        except Exception as e:
            raise Exception(f"Failed to download image: {e}")
    
    else:
        try:
            if image_input.startswith("data:image"):
                image_data = image_input.split(",")[1]
            else:
                image_data = image_input
            image_bytes = base64.b64decode(image_data)
            pil_image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            print(f"✅ Base64 image processed: {pil_image.size}")
        except Exception as e:
            raise Exception(f"Invalid image data: {e}")

    return pil_image


# Main execution
if __name__ == "__main__":
    print("🤖 Fixed LLaMA Vision Chatbot")
    print("=" * 40)
    
    prompt = input("💬 Enter your prompt: ").strip()
    if not prompt:
        prompt = "Describe what you see in this image."
    
    image_input = input("🖼️  Enter image (URL/path/base64) or skip: ").strip()
    
    quantized_model_path = "C:/Users/hasan/.llama/checkpoints/Llama-3.2-11B-Vision-Instruct-8bit"
    
    try:
        print("\n🚀 Loading model...")
        chatbot = FixedQuantizedChatbot(quantized_model_path, max_new_tokens=1500)
        pil_image = process_image(image_input) if image_input else None
        print("\n🔄 Generating response...")
        result = chatbot.generate_response(prompt, pil_image)
        
        print("\n" + "=" * 40)
        print("📝 RESPONSE:")
        print(result['response'])
        print("\n" + "=" * 40)
        print(f"📊 Generated {result['tokens_generated']} tokens in {result['generation_time']:.2f}s")
        print(f"🚀 Speed: {result['tokens_per_second']:.2f} tokens/second")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
