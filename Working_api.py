import os
import torch
import gc
from transformers import AutoProcessor, MllamaForConditionalGeneration, BitsAndBytesConfig, AutoTokenizer
from typing import Optional, List
from PIL import Image
import io
import base64
import requests
import time
import re

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import uvicorn


class GenerateRequest(BaseModel):
    prompt: str
    image: Optional[str] = None  # URL, path, or base64
    max_new_tokens: Optional[int] = 2500  # Reduced default


class GenerateResponse(BaseModel):
    response: str
    tokens_generated: int
    generation_time: float
    tokens_per_second: float
    has_image: bool
    stop_reason: str


class FixedQuantizedChatbot:
    def __init__(self, quantized_model_path: str, max_new_tokens: int = 2500):
        self.model_path = quantized_model_path
        self.max_new_tokens = max_new_tokens
        self.processor = None
        self.model = None
        self.tokenizer = None
        
        self._load_quantized_model()
        
    def _load_quantized_model(self):
        """Load the quantized model with working balanced configuration"""
        try:
            print("Loading processor...")
            self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
            print("Processor loaded")

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                use_fast=False
            )
            print("Tokenizer loaded")

            # ✅ Fix pad_token_id right after tokenizer load
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token
            self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id
            print("pad_token_id set safely")

            print("Loading with balanced 8-bit quantization...")
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=True,
                llm_int8_has_fp16_weight=False,
            )

            # ✅ actually load the model
            self.model = MllamaForConditionalGeneration.from_pretrained(
                self.model_path,
                quantization_config=quantization_config,
                device_map="balanced",
                low_cpu_mem_usage=True,
                torch_dtype=torch.float16,
            )

            if self.model is None:
                raise RuntimeError(f"❌ Model failed to load from {self.model_path}")

            # ✅ resize embeddings AFTER model is loaded
            self.model.resize_token_embeddings(len(self.tokenizer))

            print("Model loaded successfully!")
            self._patch_multi_modal_projector()

        except Exception as e:
            print(f"Error loading model: {e}")
            raise

    def _patch_multi_modal_projector(self):
        """Fix the core tensor view issue in multi_modal_projector"""
        if hasattr(self.model, 'multi_modal_projector'):
            projector = self.model.multi_modal_projector
        elif hasattr(self.model, 'model') and hasattr(self.model.model, 'multi_modal_projector'):
            projector = self.model.model.multi_modal_projector
        else:
            print("Could not find multi_modal_projector to patch")
            return
        
        original_forward = projector.forward
        
        def fixed_forward(x):
            try:
                if not x.is_contiguous():
                    x = x.contiguous()

                if x.dim() > 3:
                    batch_shape = x.shape[:-2]
                    seq_len, hidden_dim = x.shape[-2:]
                    x_flat = x.reshape(-1, seq_len, hidden_dim)
                    proj_out = original_forward(x_flat)
                    new_shape = batch_shape + (seq_len, proj_out.shape[-1])
                    proj_out = proj_out.reshape(new_shape)
                    return proj_out
                elif x.dim() == 3:
                    return original_forward(x)
                else:
                    return original_forward(x)

            except Exception as e:
                print(f"Projection error: {e}")
                return x
        
        projector.forward = fixed_forward
        print("Multi-modal projector patched successfully!")

    def _create_custom_stopping_criteria(self, max_tokens: int):
        """Simplified stopping criteria to avoid CUDA issues"""
        return None  # Disable custom stopping for now to avoid CUDA errors

    def _optimize_token_limit(self, prompt: str, has_image: bool, requested_tokens: int) -> int:
        prompt_complexity = len(prompt.split())
        if has_image:
            base_tokens = 2500 if "describe" in prompt.lower() else 1000
        else:
            base_tokens = 3500 if prompt_complexity > 150 else 2500
        
        return min(requested_tokens, base_tokens)

    def _validate_and_fix_tokens(self, inputs: dict) -> dict:
        """Comprehensive token validation and fixing"""
        if 'input_ids' not in inputs:
            return inputs
        
        # Get vocabulary info
        vocab_size = len(self.processor.tokenizer)
        special_tokens = {
            'pad': self.processor.tokenizer.pad_token_id or 0,
            'eos': self.processor.tokenizer.eos_token_id or 1,
            'bos': self.processor.tokenizer.bos_token_id or 2,
            'unk': self.processor.tokenizer.unk_token_id or 3
        }
        
        print(f"Vocab size: {vocab_size}")
        print(f"Special tokens: {special_tokens}")
        
        # Validate and fix input_ids
        input_ids = inputs['input_ids']
        original_shape = input_ids.shape
        print(f"Input IDs shape: {original_shape}")
        print(f"Input IDs range: {input_ids.min().item()} - {input_ids.max().item()}")
        
        # Clamp all tokens to valid range
        input_ids = torch.clamp(input_ids, 0, vocab_size - 1)
        
        # Replace any problematic tokens with UNK
        mask = (input_ids >= vocab_size) | (input_ids < 0)
        input_ids[mask] = special_tokens['unk']
        
        inputs['input_ids'] = input_ids
        print(f"Fixed input IDs range: {input_ids.min().item()} - {input_ids.max().item()}")
        
        return inputs

    def generate_response(self, prompt: str, image: Optional[Image.Image] = None, 
                         max_new_tokens: Optional[int] = None):
        """Generate response with comprehensive error handling"""
        try:
            start_time = time.time()
            
            # Clear CUDA cache first
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
            # Optimize token limit
            requested_tokens = max_new_tokens if max_new_tokens is not None else self.max_new_tokens
            optimized_tokens = self._optimize_token_limit(prompt, image is not None, requested_tokens)
            print(f"Using {optimized_tokens} tokens for generation")
            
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
            
            # Prepare messages with safer approach
            if image is not None:
                messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            else:
                messages = [{"role": "user", "content": prompt}]

            try:
                formatted_prompt = self.processor.apply_chat_template(
                    messages, 
                    add_generation_prompt=True, 
                    tokenize=False
                )
                print(f"Formatted prompt length: {len(formatted_prompt)}")
            except Exception as e:
                print(f"Chat template error: {e}")
                # Fallback to simple prompt
                formatted_prompt = f"<|user|>\n{prompt}\n<|assistant|>\n"

            # Process inputs with error handling
            try:
                if image is not None:
                    inputs = self.processor(
                        text=formatted_prompt, 
                        images=image, 
                        return_tensors="pt", 
                        padding=True,
                        truncation=True,
                        max_length=4096  # Prevent overly long inputs
                    )
                else:
                    inputs = self.processor(
                        text=formatted_prompt, 
                        return_tensors="pt", 
                        padding=True,
                        truncation=True,
                        max_length=4096
                    )
            except Exception as e:
                print(f"Processor error: {e}")
                raise Exception("Failed to process inputs")

            # Comprehensive token validation
            inputs = self._validate_and_fix_tokens(inputs)

            # Move to GPU with error handling
            if torch.cuda.is_available():
                try:
                    inputs = {k: v.to(0, non_blocking=True) if torch.is_tensor(v) else v for k, v in inputs.items()}
                    torch.cuda.synchronize()
                except Exception as e:
                    print(f"GPU transfer error: {e}")
                    raise Exception("Failed to move tensors to GPU")
            
            input_length = len(inputs['input_ids'][0])
            print(f"Input length: {input_length}")
            
            # Safer generation parameters (remove problematic options)
            generation_kwargs = {
                "max_new_tokens": optimized_tokens,
                "do_sample": False,
                "pad_token_id": self.processor.tokenizer.pad_token_id or self.processor.tokenizer.eos_token_id,
                "eos_token_id": [self.processor.tokenizer.eos_token_id],
                "use_cache": True,
                "repetition_penalty": 1.15,  
                "no_repeat_ngram_size": 6,   
                "output_attentions": False,
                "output_hidden_states": False,
                "return_dict_in_generate": False,
            }

            print("Starting generation...")
            
            # Generate with comprehensive error handling
            with torch.no_grad():
                try:
                    outputs = self.model.generate(**inputs, **generation_kwargs)
                    torch.cuda.synchronize()
                except RuntimeError as e:
                    if "CUDA" in str(e):
                        print(f"CUDA error during generation: {e}")
                        # Try CPU fallback
                        print("Attempting CPU fallback...")
                        inputs = {k: v.cpu() if torch.is_tensor(v) else v for k, v in inputs.items()}
                        self.model = self.model.cpu()
                        outputs = self.model.generate(**inputs, **generation_kwargs)
                    else:
                        raise e
            
            generated_tokens = outputs[0][input_length:]
            
            # Safe decoding
            try:
                response = self.processor.decode(generated_tokens, skip_special_tokens=True).strip()
            except Exception as e:
                print(f"Decoding error: {e}")
                # Fallback decoding
                response = self.processor.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
            
            # Post-process
            response = self._clean_response(response)
            
            generation_time = time.time() - start_time
            tokens_generated = len(generated_tokens)
            tokens_per_second = tokens_generated / generation_time if generation_time > 0 else 0
            
            print(f"Generated {tokens_generated} tokens in {generation_time:.2f}s")
            
            return {
                "response": response,
                "tokens_generated": tokens_generated,
                "generation_time": generation_time,
                "tokens_per_second": tokens_per_second,
                "has_image": image is not None,
                "stop_reason": "completed"
            }
            
        except Exception as e:
            # Comprehensive cleanup on error
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            gc.collect()
            print(f"Generation error: {str(e)}")
            raise Exception(f"Generation failed: {str(e)}")

    def _clean_response(self, response: str) -> str:
        """Clean response to remove repetitive and looping content"""
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', response)
        cleaned_sentences = []
        seen_phrases = set()

        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 5:
                continue

            # Simplify for duplicate detection (lowercase + remove punctuation)
            simplified = re.sub(r'[^\w\s]', '', sentence.lower())

            # Check for near-duplicate by using substring overlap
            if any(simplified in prev or prev in simplified for prev in seen_phrases):
                continue

            seen_phrases.add(simplified)
            cleaned_sentences.append(sentence)

        # Extra safeguard: stop if same phrase pattern is repeated at the end
        if len(cleaned_sentences) > 3:
            tail = cleaned_sentences[-3:]
            if len(set(tail)) == 1:
                cleaned_sentences = cleaned_sentences[:-2]  # Drop looping part

        return " ".join(cleaned_sentences).strip()


def process_image(image_input: str):
    """Process image from URL, path, or base64"""
    if not image_input.strip():
        return None
    
    pil_image = None
    
    if os.path.exists(image_input):
        try:
            pil_image = Image.open(image_input).convert('RGB')
            print(f"Local image loaded: {pil_image.size}")
        except Exception as e:
            raise Exception(f"Failed to load local image: {e}")
    
    elif image_input.startswith(('http://', 'https://')):
        try:
            headers = {'User-Agent': 'Mozilla/5.0'}
            response = requests.get(image_input, timeout=30, headers=headers)
            response.raise_for_status()
            pil_image = Image.open(io.BytesIO(response.content)).convert('RGB')
            print(f"URL image downloaded: {pil_image.size}")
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
            print(f"Base64 image processed: {pil_image.size}")
        except Exception as e:
            raise Exception(f"Invalid image data: {e}")

    return pil_image


# Initialize FastAPI app
app = FastAPI(title="Optimized LLaMA Vision API", version="1.0.0")

# Global chatbot instance
chatbot = None

@app.on_event("startup")
async def startup_event():
    global chatbot
    quantized_model_path = "C:/Users/hasan/.llama/checkpoints/Llama-3.2-11B-Vision-Instruct-8bit"
    print("Loading model...")
    chatbot = FixedQuantizedChatbot(quantized_model_path, max_new_tokens=2500)  # Reduced default
    print("Model loaded and API ready!")


@app.post("/generate", response_model=GenerateResponse)
async def generate_text(request: GenerateRequest):
    global chatbot
    
    if chatbot is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Process image if provided
        pil_image = None
        if request.image:
            pil_image = process_image(request.image)
        
        # Generate response with optimized parameters
        result = chatbot.generate_response(
            request.prompt, 
            pil_image, 
            request.max_new_tokens
        )
        
        return GenerateResponse(**result)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": chatbot is not None}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
