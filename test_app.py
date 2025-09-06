# import os
# import torch
# from transformers import AutoProcessor, MllamaForConditionalGeneration, BitsAndBytesConfig
# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel
# import time

# class WorkingQuantizedChatbot:
#     def __init__(self, quantized_model_path: str, max_new_tokens: int = 5000):
#         """
#         Load and use your quantized model properly (8bit model with CUDA only)
        
#         Args:
#             quantized_model_path: Path to your quantized model folder
#             max_new_tokens: Fixed number of tokens to generate
#         """
#         self.model_path = quantized_model_path
#         self.max_new_tokens = max_new_tokens  # Fixed token count
#         self.processor = None
#         self.model = None
        
#         self._load_quantized_model()
        
#     def _load_quantized_model(self):
#         """Properly load the 8bit quantized model with CUDA"""
#         try:
#             # Step 1: Load processor
#             print("🔄 Loading processor...")
#             self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
#             print("✅ Processor loaded")
            
#             # Step 2: Load model with 8bit quantization config
#             print("🔄 Loading 8bit quantized model...")
#             quantization_config = BitsAndBytesConfig(
#                 load_in_8bit=True,
#                 llm_int8_enable_fp32_cpu_offload=True
#             )
            
#             self.model = MllamaForConditionalGeneration.from_pretrained(
#                 self.model_path,
#                 quantization_config=quantization_config,
#                 device_map="auto",
#                 low_cpu_mem_usage=True,
#             )
#             print("✅ Quantized 8bit model loaded successfully!")
            
#         except Exception as e:
#             print(f"❌ Error loading quantized model: {e}")
#             raise HTTPException(status_code=500, detail="Error loading quantized model")
    
#     def generate_response(self, prompt: str):
#         """Generate response from the quantized model (using only CUDA)"""
#         try:
#             start_time = time.time()
            
#             # Prepare inputs
#             formatted_prompt = self.processor.apply_chat_template(
#                 [{"role": "user", "content": prompt}], 
#                 add_generation_prompt=True, 
#                 tokenize=False
#             )
            
#             inputs = self.processor(text=formatted_prompt, return_tensors="pt")
            
#             # Move to CUDA device (ensure CUDA is available)
#             if torch.cuda.is_available():
#                 inputs = {k: v.cuda() if torch.is_tensor(v) else v for k, v in inputs.items()}
#             else:
#                 raise HTTPException(status_code=400, detail="CUDA is not available")
            
#             # Generate response
#             generation_kwargs = {
#                 "max_new_tokens": self.max_new_tokens,
#                 "pad_token_id": self.processor.tokenizer.eos_token_id,
#                 "eos_token_id": self.processor.tokenizer.eos_token_id,
#                 "use_cache": True
#             }
            
#             with torch.no_grad():
#                 outputs = self.model.generate(**inputs, **generation_kwargs)
            
#             # Extract only the newly generated tokens (assistant response)
#             input_length = len(inputs['input_ids'][0])
#             generated_tokens = outputs[0][input_length:]
            
#             # Decode only the generated part
#             response = self.processor.decode(generated_tokens, skip_special_tokens=True).strip()
            
#             generation_time = time.time() - start_time
#             tokens_generated = len(generated_tokens)
#             tokens_per_second = tokens_generated / generation_time if generation_time > 0 else 0
            
#             return {
#                 "response": response,
#                 "tokens_generated": tokens_generated,
#                 "generation_time": generation_time,
#                 "tokens_per_second": tokens_per_second,
#             }
            
#         except Exception as e:
#             print(f"❌ Generation error: {e}")
#             raise HTTPException(status_code=500, detail="Generation failed")

# # FastAPI setup
# app = FastAPI()

# class PromptRequest(BaseModel):
#     prompt: str
#     # Removed max_new_tokens from request body

# # Initialize the chatbot with fixed token count
# quantized_model_path = "C:/Users/hasan/.llama/checkpoints/Llama-3.2-11B-Vision-Instruct-8bit"
# chatbot = WorkingQuantizedChatbot(quantized_model_path, max_new_tokens=500)  # Fixed token count

# @app.post("/generate-response/")
# async def generate_response(request: PromptRequest):
#     try:
#         result = chatbot.generate_response(request.prompt)  # No token parameter
#         return {
#             "response": result["response"],
#             "tokens_generated": result["tokens_generated"],
#             "generation_time": result["generation_time"],
#             "tokens_per_second": result["tokens_per_second"]
#         }
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))

# @app.get("/")
# async def root():
#     return {"message": "Quantized Llama Chatbot is running!"}



import os
import torch
from transformers import AutoProcessor, MllamaForConditionalGeneration, BitsAndBytesConfig
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from PIL import Image
import io
import base64
import requests
import time

class WorkingQuantizedChatbot:
    def __init__(self, quantized_model_path: str, max_new_tokens: int = 5000):
        """
        Load and use your quantized model properly (8bit model with CUDA only)
        
        Args:
            quantized_model_path: Path to your quantized model folder
            max_new_tokens: Fixed number of tokens to generate
        """
        self.model_path = quantized_model_path
        self.max_new_tokens = max_new_tokens  # Fixed token count
        self.processor = None
        self.model = None
        
        self._load_quantized_model()
        
    def _load_quantized_model(self):
        """Properly load the 8bit quantized model with CUDA"""
        try:
            # Step 1: Load processor
            print("Loading processor...")
            self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
            print("Processor loaded")
            
            # Step 2: Load model with 8bit quantization config
            print("Loading 8bit quantized model...")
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
            print("Quantized 8bit model loaded successfully!")
            
        except Exception as e:
            print(f"Error loading quantized model: {e}")
            raise HTTPException(status_code=500, detail="Error loading quantized model")
    
    def generate_response(self, prompt: str, image: Optional[Image.Image] = None):
        """Generate response from the quantized model (using only CUDA)"""
        try:
            start_time = time.time()
            
            # Prepare the message content
            if image is not None:
                # For vision models, use the proper multimodal format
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
                # Text-only format
                messages = [{"role": "user", "content": prompt}]
            
            # Apply chat template
            formatted_prompt = self.processor.apply_chat_template(
                messages, 
                add_generation_prompt=True, 
                tokenize=False
            )
            
            # Process inputs with proper handling for images
            if image is not None:
                inputs = self.processor(
                    text=formatted_prompt,
                    images=image,
                    return_tensors="pt"
                )
            else:
                inputs = self.processor(
                    text=formatted_prompt,
                    return_tensors="pt"
                )
            
            # Move to CUDA device (ensure CUDA is available)
            if torch.cuda.is_available():
                inputs = {k: v.cuda() if torch.is_tensor(v) else v for k, v in inputs.items()}
            else:
                raise HTTPException(status_code=400, detail="CUDA is not available")
            
            # Generate response with proper parameters
            generation_kwargs = {
                "max_new_tokens": self.max_new_tokens,
                "do_sample": False,  # Use greedy decoding for stability
                "pad_token_id": self.processor.tokenizer.eos_token_id,
                "eos_token_id": self.processor.tokenizer.eos_token_id,
                "use_cache": True
            }
            
            with torch.no_grad():
                outputs = self.model.generate(**inputs, **generation_kwargs)
            
            # Extract only the newly generated tokens (assistant response)
            input_length = len(inputs['input_ids'][0])
            generated_tokens = outputs[0][input_length:]
            
            # Decode only the generated part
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
            print(f"Generation error: {e}")
            raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

# FastAPI setup
app = FastAPI()

class PromptRequest(BaseModel):
    prompt: str
    image: Optional[str] = ""  # Base64 encoded image string OR image URL (optional)

# Initialize the chatbot with fixed token count
quantized_model_path = "C:/Users/hasan/.llama/checkpoints/Llama-3.2-11B-Vision-Instruct-8bit"
chatbot = WorkingQuantizedChatbot(quantized_model_path, max_new_tokens=500)  # Fixed token count

@app.post("/generate-response/")
async def generate_response(request: PromptRequest):
    try:
        # Process image if provided
        pil_image = None
        if request.image and request.image.strip():
            try:
                # Check if it's a URL
                if request.image.startswith(('http://', 'https://')):
                    # Download image from URL
                    response = requests.get(request.image, timeout=10, headers={'User-Agent': 'Mozilla/5.0'})
                    response.raise_for_status()
                    pil_image = Image.open(io.BytesIO(response.content)).convert('RGB')
                    
                    # Resize image if too large (optional, helps with memory)
                    max_size = (1024, 1024)
                    pil_image.thumbnail(max_size, Image.Resampling.LANCZOS)
                else:
                    # Handle base64 encoded image
                    # Remove data URL prefix if present (e.g., "data:image/jpeg;base64,")
                    if request.image.startswith("data:image"):
                        image_data = request.image.split(",")[1]
                    else:
                        image_data = request.image
                    
                    # Decode base64 image
                    image_bytes = base64.b64decode(image_data)
                    pil_image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
                    
                    # Resize image if too large (optional, helps with memory)
                    max_size = (1024, 1024)
                    pil_image.thumbnail(max_size, Image.Resampling.LANCZOS)
            except requests.RequestException as e:
                raise HTTPException(status_code=400, detail=f"Failed to download image from URL: {str(e)}")
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Invalid image data: {str(e)}")
        
        result = chatbot.generate_response(request.prompt, pil_image)
        return {
            "response": result["response"],
            "tokens_generated": result["tokens_generated"],
            "generation_time": result["generation_time"],
            "tokens_per_second": result["tokens_per_second"],
            "has_image": result["has_image"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/generate-text/")
async def generate_text_get(prompt: str):
    """GET endpoint for text-only requests"""
    try:
        result = chatbot.generate_response(prompt, None)
        return {
            "response": result["response"],
            "tokens_generated": result["tokens_generated"],
            "generation_time": result["generation_time"],
            "tokens_per_second": result["tokens_per_second"],
            "has_image": result["has_image"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    return {
        "message": "Quantized Llama Vision Chatbot is running!",
        "endpoints": {
            "POST /generate-response/": "For text with optional image (JSON body)",
            "GET /generate-text/": "For text-only queries (URL parameter)"
        },
        "usage": {
            "post_text_only": {
                "prompt": "Your text prompt here",
                "image": ""
            },
            "post_with_image_url": {
                "prompt": "Describe this image",
                "image": "https://example.com/image.jpg"
            },
            "post_with_base64": {
                "prompt": "Describe this image",
                "image": "base64_encoded_image_string_here"
            },
            "get_text_only": "GET /generate-text/?prompt=Your%20question%20here"
        }
    }