# import os
# import torch
# import gc
# from transformers import AutoProcessor, MllamaForConditionalGeneration, BitsAndBytesConfig, AutoTokenizer, TextStreamer
# from typing import Optional
# from PIL import Image
# import io
# import base64
# import requests
# import time
# import re
# import sys
# import argparse
# import threading
# import queue
# from rich.console import Console
# from rich.markdown import Markdown
# from rich.syntax import Syntax
# from rich.panel import Panel
# from rich.markdown import Markdown
# from rich.live import Live
# from rich.text import Text

# import warnings
# warnings.filterwarnings("ignore")

# import transformers
# transformers.logging.set_verbosity_error()


# def fix_markdown(text: str) -> str:
#     """Ensure Markdown is well-formed (especially code blocks)."""
#     # If there's an unmatched code fence, close it
#     if text.count("```") % 2 != 0:
#         text += "\n```"
#     return text

# def render_output(text: str):
#     """Render full response with proper formatting for mixed content."""
#     # First, fix any malformed markdown
#     text = fix_markdown(text)
    
#     # Check if text contains code blocks
#     if "```" in text:
#         # Split text into parts (before code, code blocks, after code, etc.)
#         parts = []
#         current_text = text
        
#         while "```" in current_text:
#             # Find the start of a code block
#             start_idx = current_text.find("```")
            
#             # Add any text before the code block
#             if start_idx > 0:
#                 before_code = current_text[:start_idx].strip()
#                 if before_code:
#                     parts.append(("text", before_code))
            
#             # Find the end of the code block
#             remaining = current_text[start_idx + 3:]
#             end_idx = remaining.find("```")
            
#             if end_idx == -1:
#                 # Unclosed code block, treat rest as code
#                 code_content = remaining
#                 current_text = ""
#             else:
#                 code_content = remaining[:end_idx]
#                 current_text = remaining[end_idx + 3:]
            
#             # Determine language and content
#             lines = code_content.split('\n', 1)
#             if len(lines) > 1:
#                 language = lines[0].strip().lower()
#                 code = lines[1]
#             else:
#                 language = lines[0].strip().lower() if lines[0].strip() and not '\n' in lines[0] else 'text'
#                 code = code_content if language == 'text' else lines[0]
            
#             # Map common language aliases
#             language_map = {
#                 'py': 'python',
#                 'js': 'javascript',
#                 'ts': 'typescript',
#                 'sh': 'bash',
#                 'shell': 'bash'
#             }
#             language = language_map.get(language, language)
            
#             parts.append(("code", code, language))
        
#         # Add any remaining text after the last code block
#         if current_text.strip():
#             parts.append(("text", current_text.strip()))
        
#         # If we have multiple parts, render them separately and combine
#         if len(parts) > 1:
#             rendered_parts = []
#             for part in parts:
#                 if part[0] == "text":
#                     rendered_parts.append(Markdown(part[1]))
#                 elif part[0] == "code":
#                     code_content, language = part[1], part[2]
#                     if language and language != 'text':
#                         rendered_parts.append(Panel(
#                             Syntax(code_content, language, theme="monokai", line_numbers=False),
#                             title=f"Code ({language})",
#                             border_style="blue"
#                         ))
#                     else:
#                         rendered_parts.append(Panel(
#                             Text(code_content, style="white on black"),
#                             title="Code",
#                             border_style="blue"
#                         ))
            
#             # For multiple parts, we need to print them sequentially
#             # since Rich doesn't easily combine different renderable types
#             return ("multi", rendered_parts)
#         else:
#             # Single code block, use original logic
#             if parts and parts[0][0] == "code":
#                 code_content, language = parts[0][1], parts[0][2]
#                 if language and language != 'text':
#                     return Panel(
#                         Syntax(code_content, language, theme="monokai", line_numbers=False),
#                         title=f"Code ({language})",
#                         border_style="blue"
#                     )
    
#     # Default: render as Markdown
#     return Markdown(text)

# class FixedQuantizedChatbot:
#     def __init__(self, quantized_model_path: str, max_new_tokens: int = 4500):
#         self.model_path = quantized_model_path
#         self.max_new_tokens = max_new_tokens
#         self.processor = None
#         self.model = None
#         self.tokenizer = None
        
#         self._load_quantized_model()
        
#     def _load_quantized_model(self):
#         """Load the quantized model silently"""
#         try:
#             self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
#             self.tokenizer = AutoTokenizer.from_pretrained(
#                 self.model_path,
#                 trust_remote_code=True,
#                 use_fast=False
#             )

#             # Fix pad_token_id
#             self.tokenizer.pad_token = self.tokenizer.eos_token
#             self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
#             self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token
#             self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id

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
#                 dtype=torch.float16,
#             )

#             if self.model is None:
#                 raise RuntimeError(f"Model failed to load from {self.model_path}")

#             self.model.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)
#             self._patch_multi_modal_projector()

#         except Exception as e:
#             print(f"Failed to load model: {e}")
#             raise

#     def _patch_multi_modal_projector(self):
#         """Fix the core tensor view issue in multi_modal_projector"""
#         if hasattr(self.model, 'multi_modal_projector'):
#             projector = self.model.multi_modal_projector
#         elif hasattr(self.model, 'model') and hasattr(self.model.model, 'multi_modal_projector'):
#             projector = self.model.model.multi_modal_projector
#         else:
#             return
        
#         original_forward = projector.forward
        
#         def fixed_forward(x):
#             try:
#                 if not x.is_contiguous():
#                     x = x.contiguous()

#                 if x.dim() > 3:
#                     batch_shape = x.shape[:-2]
#                     seq_len, hidden_dim = x.shape[-2:]
#                     x_flat = x.reshape(-1, seq_len, hidden_dim)
#                     proj_out = original_forward(x_flat)
#                     new_shape = batch_shape + (seq_len, proj_out.shape[-1])
#                     proj_out = proj_out.reshape(new_shape)
#                     return proj_out
#                 elif x.dim() == 3:
#                     return original_forward(x)
#                 else:
#                     return original_forward(x)

#             except Exception:
#                 return x
        
#         projector.forward = fixed_forward

#     def _optimize_token_limit(self, prompt: str, has_image: bool, requested_tokens: int) -> int:
#         prompt_complexity = len(prompt.split())
#         if has_image:
#             base_tokens = 2500 if "describe" in prompt.lower() else 1000
#         else:
#             base_tokens = 3500 if prompt_complexity > 150 else 2500
        
#         return min(requested_tokens, base_tokens)

#     def _validate_and_fix_tokens(self, inputs: dict) -> dict:
#         """Comprehensive token validation and fixing"""
#         if 'input_ids' not in inputs:
#             return inputs
        
#         vocab_size = len(self.processor.tokenizer)
#         special_tokens = {
#             'pad': self.processor.tokenizer.pad_token_id or 0,
#             'eos': self.processor.tokenizer.eos_token_id or 1,
#             'bos': self.processor.tokenizer.bos_token_id or 2,
#             'unk': self.processor.tokenizer.unk_token_id or 3
#         }
        
#         input_ids = inputs['input_ids']
#         input_ids = torch.clamp(input_ids, 0, vocab_size - 1)
#         mask = (input_ids >= vocab_size) | (input_ids < 0)
#         input_ids[mask] = special_tokens['unk']
#         inputs['input_ids'] = input_ids
        
#         return inputs

#     def prepare_inputs(self, prompt: str, image: Optional[Image.Image] = None, 
#                        max_new_tokens: Optional[int] = None):
#         """Prepare inputs and kwargs for generation"""
#         if torch.cuda.is_available():
#             torch.cuda.empty_cache()
#             torch.cuda.synchronize()
        
#         requested_tokens = max_new_tokens if max_new_tokens is not None else self.max_new_tokens
#         optimized_tokens = self._optimize_token_limit(prompt, image is not None, requested_tokens)
        
#         # Preprocess image
#         if image is not None:
#             target_size = (336, 336)
#             if image.mode != 'RGB':
#                 image = image.convert('RGB')
#             image.thumbnail(target_size, Image.Resampling.LANCZOS)
#             new_image = Image.new('RGB', target_size, (255, 255, 255))
#             x = (target_size[0] - image.size[0]) // 2
#             y = (target_size[1] - image.size[1]) // 2
#             new_image.paste(image, (x, y))
#             image = new_image
        
#         # Prepare messages
#         if image is not None:
#             messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
#         else:
#             messages = [{"role": "user", "content": prompt}]        

#         try:
#             formatted_prompt = self.processor.apply_chat_template(
#                 messages, 
#                 add_generation_prompt=True, 
#                 tokenize=False
#             )
#         except Exception:
#             formatted_prompt = f"<|user|>\n{prompt}\n<|assistant|>\n"

#         # Process inputs
#         try:
#             if image is not None:
#                 inputs = self.processor(
#                     text=formatted_prompt, 
#                     images=image, 
#                     return_tensors="pt", 
#                     padding=True,
#                     truncation=True,
#                     max_length=4096
#                 )
#             else:
#                 inputs = self.processor(
#                     text=formatted_prompt, 
#                     return_tensors="pt", 
#                     padding=True,
#                     truncation=True,
#                     max_length=4096
#                 )
#         except Exception:
#             raise Exception("Failed to process inputs")

#         inputs = self._validate_and_fix_tokens(inputs)

#         # Move to GPU
#         if torch.cuda.is_available():
#             try:
#                 inputs = {k: v.to(0, non_blocking=True) if torch.is_tensor(v) else v for k, v in inputs.items()}
#                 torch.cuda.synchronize()
#             except Exception:
#                 raise Exception("Failed to move tensors to GPU")
        
#         generation_kwargs = {
#             "max_new_tokens": optimized_tokens,
#             "do_sample": False,
#             "pad_token_id": self.processor.tokenizer.pad_token_id or self.processor.tokenizer.eos_token_id,
#             "eos_token_id": [self.processor.tokenizer.eos_token_id],
#             "use_cache": True,
#             "repetition_penalty": 1.15,  
#             "no_repeat_ngram_size": 6,   
#             "output_attentions": False,
#             "output_hidden_states": False,
#             "return_dict_in_generate": False,
#         }
        
#         return inputs, generation_kwargs

#     def _clean_response(self, response: str) -> str:
#         """Clean response to remove repetitive and looping content"""
#         sentences = re.split(r'(?<=[.!?])\s+', response)
#         cleaned_sentences = []
#         seen_phrases = set()

#         for sentence in sentences:
#             sentence = sentence.strip()
#             if len(sentence) < 5:
#                 continue

#             simplified = re.sub(r'[^\w\s]', '', sentence.lower())

#             if any(simplified in prev or prev in simplified for prev in seen_phrases):
#                 continue

#             seen_phrases.add(simplified)
#             cleaned_sentences.append(sentence)

#         if len(cleaned_sentences) > 3:
#             tail = cleaned_sentences[-3:]
#             if len(set(tail)) == 1:
#                 cleaned_sentences = cleaned_sentences[:-2]

#         return " ".join(cleaned_sentences).strip()


# class QueueStreamer(TextStreamer):
#     def __init__(self, tokenizer, q, skip_prompt=True):
#         super().__init__(tokenizer, skip_prompt=skip_prompt, decode_kwargs={"skip_special_tokens": True})
#         self.q = q

#     def on_finalized_text(self, text: str, stream_end: bool = False):
#         self.q.put(text)
#         if stream_end:
#             self.q.put(None)

#     def end(self):
#         self.q.put(None)


# def process_image(image_input: str):
#     """Process image from URL, path, or base64"""
#     if not image_input.strip():
#         return None
    
#     pil_image = None
    
#     if os.path.exists(image_input):
#         try:
#             pil_image = Image.open(image_input).convert('RGB')
#         except Exception as e:
#             raise Exception(f"Failed to load local image: {e}")
    
#     elif image_input.startswith(('http://', 'https://')):
#         try:
#             headers = {'User-Agent': 'Mozilla/5.0'}
#             response = requests.get(image_input, timeout=30, headers=headers)
#             response.raise_for_status()
#             pil_image = Image.open(io.BytesIO(response.content)).convert('RGB')
#         except Exception as e:
#             raise Exception(f"Failed to download image: {e}")
    
#     else:
#         try:
#             if image_input.startswith("data:image"):
#                 image_data = image_input.split(",")[1]
#             else:
#                 image_data = image_input
#             image_bytes = base64.b64decode(image_data)
#             pil_image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
#         except Exception as e:
#             raise Exception(f"Invalid image data: {e}")

#     return pil_image


# def show_thinking_animation(console: Console, stop_event: threading.Event):
#     """Show thinking animation in a separate thread"""
#     thinking_text = Text("Thinking", style="dim cyan")
#     with Live(thinking_text, console=console, refresh_per_second=2) as live:
#         dots = 0
#         while not stop_event.is_set():
#             dots = (dots + 1) % 4
#             thinking_display = "Thinking" + "." * dots
#             live.update(Text(thinking_display, style="dim cyan"))
#             time.sleep(0.5)


# def main():
#     parser = argparse.ArgumentParser(description="Hasan's Version of Chat-Bot CLI")
#     parser.add_argument("--model-path", 
#                        default=r"C:\Users\hasan\.llama\checkpoints\Llama Hasan's Version",
#                        help="Path to the model directory")
#     parser.add_argument("--max-tokens", type=int, default=2500,
#                        help="Maximum tokens to generate")
    
#     args = parser.parse_args()
    
#     if not os.path.exists(args.model_path):
#         print(f"Error: Model path does not exist: {args.model_path}")
#         sys.exit(1)
    
#     console = Console()
    
#     with console.status("[cyan]Loading model...", spinner="dots"):
#         try:
#             # Suppress warnings and loading bars
#             import warnings
#             warnings.filterwarnings("ignore")
            
#             import transformers
#             transformers.logging.set_verbosity_error()
            
#             # Redirect stdout temporarily to hide loading progress
#             import contextlib
#             import io as stdio
            
#             with contextlib.redirect_stdout(stdio.StringIO()), contextlib.redirect_stderr(stdio.StringIO()):
#                 chatbot = FixedQuantizedChatbot(args.model_path, max_new_tokens=args.max_tokens)
        
#         except Exception as e:
#             console.print(f"[red]Failed to initialize: {e}[/red]")
#             sys.exit(1)
    
#     console.print("[green]Ready![/green]\n")
#     console.print("[dim]Commands: '/bye' to quit, '/clear' to clear screen, 'image <prompt>' for vision[/dim]\n")
    

#     # Clean conversation loop
#     while True:
#         try:
#             user_input = console.input("[bold blue]>[/bold blue] ").strip()
            
#             if user_input.lower() in ['/bye']:
#                 console.print("[dim]Goodbye![/dim]")
#                 break
            
#             if user_input.lower() == '/clear':
#                 console.clear()
#                 continue
            
#             if not user_input:
#                 continue

#             image = None
#             if user_input.lower().startswith('image'):
#                 parts = user_input.split(maxsplit=1)
#                 if len(parts) > 1:
#                     user_prompt = parts[1]
#                 else:
#                     user_prompt = console.input("[dim]Prompt: [/dim]").strip()
#                     if not user_prompt:
#                         continue
                
#                 image_input = console.input("[dim]Image path/URL: [/dim]").strip()
#                 if image_input:
#                     try:
#                         with console.status("[cyan]Loading image...", spinner="dots"):
#                             image = process_image(image_input)
#                     except Exception as e:
#                         console.print(f"[red]Image error: {e}[/red]")
#                         continue
#             else:
#                 user_prompt = user_input

#             # Prepare inputs
#             try:
#                 inputs, generation_kwargs = chatbot.prepare_inputs(user_prompt, image)
#             except Exception as e:
#                 console.print(f"[red]Error: {e}[/red]")
#                 continue

   
#             # Set up queue and streamer
#             q = queue.Queue()
#             streamer = QueueStreamer(chatbot.tokenizer, q)

#             # Generation in thread
#             def generate_func():
#                 try:
#                     with torch.no_grad():
#                         if torch.cuda.is_available():
#                             # ✅ only ONE generate call
#                             chatbot.model.generate(**inputs, streamer=streamer, **generation_kwargs)
#                         else:
#                             # CPU fallback
#                             inputs_cpu = {k: v.cpu() if torch.is_tensor(v) else v for k, v in inputs.items()}
#                             chatbot.model = chatbot.model.cpu()
#                             chatbot.model.generate(**inputs_cpu, streamer=streamer, **generation_kwargs)
#                 except Exception as e:
#                     q.put(f"Error: {str(e)}")
#                 finally:
#                     if torch.cuda.is_available():
#                         torch.cuda.empty_cache()
#                         torch.cuda.synchronize()
#                     gc.collect()

#             generate_thread = threading.Thread(target=generate_func)
#             generate_thread.start()
#             console.print()  # Add blank line
#            # Display with Live
#             response = ""
#             with Live(console=console, refresh_per_second=4) as live:
#                 live.update(Text("Thinking...", style="dim cyan"))
                
#                 while True:
#                     item = q.get()
#                     if item is None:
#                         break
#                     elif isinstance(item, str) and item.startswith("Error:"):
#                         live.update(Text(item, style="red"))
#                         break
#                     else:
#                         response += item
#                         cleaned = chatbot._clean_response(response)
#                         live.update(render_output(cleaned))



#             # Do nothing – response already streamed
#             pass

     
#             console.print("\n")

#         except KeyboardInterrupt:
#             console.print("\n[dim]Interrupted[/dim]")
#             break
#         except Exception as e:
#             console.print(f"[red]Error: {e}[/red]")


# if __name__ == "__main__":
#     main()




#####################################################################
# Fixed the Rendering of Mixed Markdown and Code Blocks
####################################################################


# import os
# import torch
# import gc
# from transformers import AutoProcessor, MllamaForConditionalGeneration, BitsAndBytesConfig, AutoTokenizer, TextStreamer
# from typing import Optional, List, Tuple
# from PIL import Image
# import io
# import base64
# import requests
# import time
# import re
# import sys
# import argparse
# import threading
# import queue
# from rich.console import Console
# from rich.markdown import Markdown
# from rich.syntax import Syntax
# from rich.panel import Panel
# from rich.live import Live
# from rich.text import Text
# from rich.columns import Columns
# from rich.console import Group

# import warnings
# warnings.filterwarnings("ignore")

# import transformers
# transformers.logging.set_verbosity_error()


# def parse_mixed_content(text: str) -> List[Tuple[str, str, str]]:
#     """
#     Parse text into segments of ('type', 'content', 'language')
#     where type is either 'text' or 'code'
#     """
#     # Ensure markdown is well-formed
#     if text.count("```") % 2 != 0:
#         text += "\n```"
    
#     segments = []
#     current_pos = 0
    
#     while True:
#         # Find next code block
#         code_start = text.find("```", current_pos)
        
#         if code_start == -1:
#             # No more code blocks, add remaining text if any
#             remaining_text = text[current_pos:].strip()
#             if remaining_text:
#                 segments.append(("text", remaining_text, ""))
#             break
        
#         # Add text before code block
#         before_code = text[current_pos:code_start].strip()
#         if before_code:
#             segments.append(("text", before_code, ""))
        
#         # Find end of code block
#         code_end = text.find("```", code_start + 3)
#         if code_end == -1:
#             # Unclosed code block, treat rest as code
#             code_content = text[code_start + 3:]
#             segments.append(("code", code_content.strip(), "text"))
#             break
        
#         # Extract code block
#         code_content = text[code_start + 3:code_end]
        
#         # Determine language
#         lines = code_content.split('\n', 1)
#         if len(lines) > 1 and lines[0].strip() and not any(char in lines[0] for char in [' ', '\t', '{', '}', '(', ')']):
#             language = lines[0].strip().lower()
#             code = lines[1] if len(lines) > 1 else ""
#         else:
#             language = "text"
#             code = code_content
        
#         # Map common language aliases
#         language_map = {
#             'py': 'python',
#             'js': 'javascript',
#             'ts': 'typescript',
#             'sh': 'bash',
#             'shell': 'bash',
#             'yml': 'yaml'
#         }
#         language = language_map.get(language, language)
        
#         if code.strip():
#             segments.append(("code", code.strip(), language))
        
#         current_pos = code_end + 3
    
#     return segments


# def create_content_display(text: str) -> Group:
#     """
#     Create a Rich Group that properly displays mixed markdown and code content
#     """
#     segments = parse_mixed_content(text)
    
#     if not segments:
#         return Group(Markdown(""))
    
#     renderables = []
    
#     for segment_type, content, language in segments:
#         if segment_type == "text":
#             if content.strip():
#                 renderables.append(Markdown(content))
#         elif segment_type == "code":
#             if content.strip():
#                 if language and language != 'text':
#                     code_panel = Panel(
#                         Syntax(content, language, theme="monokai", line_numbers=False, word_wrap=True),
#                         title=f"Code ({language})",
#                         border_style="blue",
#                         padding=(0, 1)
#                     )
#                 else:
#                     code_panel = Panel(
#                         Text(content, style="white on black"),
#                         title="Code",
#                         border_style="blue",
#                         padding=(0, 1)
#                     )
#                 renderables.append(code_panel)
    
#     return Group(*renderables) if renderables else Group(Markdown(""))


# class FixedQuantizedChatbot:
#     def __init__(self, quantized_model_path: str, max_new_tokens: int = 4500):
#         self.model_path = quantized_model_path
#         self.max_new_tokens = max_new_tokens
#         self.processor = None
#         self.model = None
#         self.tokenizer = None
        
#         self._load_quantized_model()
        
#     def _load_quantized_model(self):
#         """Load the quantized model silently"""
#         try:
#             self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
#             self.tokenizer = AutoTokenizer.from_pretrained(
#                 self.model_path,
#                 trust_remote_code=True,
#                 use_fast=False
#             )

#             # Fix pad_token_id
#             self.tokenizer.pad_token = self.tokenizer.eos_token
#             self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
#             self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token
#             self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id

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
#                 dtype=torch.float16,
#             )

#             if self.model is None:
#                 raise RuntimeError(f"Model failed to load from {self.model_path}")

#             self.model.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)
#             self._patch_multi_modal_projector()

#         except Exception as e:
#             print(f"Failed to load model: {e}")
#             raise

#     def _patch_multi_modal_projector(self):
#         """Fix the core tensor view issue in multi_modal_projector"""
#         if hasattr(self.model, 'multi_modal_projector'):
#             projector = self.model.multi_modal_projector
#         elif hasattr(self.model, 'model') and hasattr(self.model.model, 'multi_modal_projector'):
#             projector = self.model.model.multi_modal_projector
#         else:
#             return
        
#         original_forward = projector.forward
        
#         def fixed_forward(x):
#             try:
#                 if not x.is_contiguous():
#                     x = x.contiguous()

#                 if x.dim() > 3:
#                     batch_shape = x.shape[:-2]
#                     seq_len, hidden_dim = x.shape[-2:]
#                     x_flat = x.reshape(-1, seq_len, hidden_dim)
#                     proj_out = original_forward(x_flat)
#                     new_shape = batch_shape + (seq_len, proj_out.shape[-1])
#                     proj_out = proj_out.reshape(new_shape)
#                     return proj_out
#                 elif x.dim() == 3:
#                     return original_forward(x)
#                 else:
#                     return original_forward(x)

#             except Exception:
#                 return x
        
#         projector.forward = fixed_forward

#     def _optimize_token_limit(self, prompt: str, has_image: bool, requested_tokens: int) -> int:
#         prompt_complexity = len(prompt.split())
#         if has_image:
#             base_tokens = 2500 if "describe" in prompt.lower() else 1000
#         else:
#             base_tokens = 3500 if prompt_complexity > 150 else 2500
        
#         return min(requested_tokens, base_tokens)

#     def _validate_and_fix_tokens(self, inputs: dict) -> dict:
#         """Comprehensive token validation and fixing"""
#         if 'input_ids' not in inputs:
#             return inputs
        
#         vocab_size = len(self.processor.tokenizer)
#         special_tokens = {
#             'pad': self.processor.tokenizer.pad_token_id or 0,
#             'eos': self.processor.tokenizer.eos_token_id or 1,
#             'bos': self.processor.tokenizer.bos_token_id or 2,
#             'unk': self.processor.tokenizer.unk_token_id or 3
#         }
        
#         input_ids = inputs['input_ids']
#         input_ids = torch.clamp(input_ids, 0, vocab_size - 1)
#         mask = (input_ids >= vocab_size) | (input_ids < 0)
#         input_ids[mask] = special_tokens['unk']
#         inputs['input_ids'] = input_ids
        
#         return inputs

#     def prepare_inputs(self, prompt: str, image: Optional[Image.Image] = None, 
#                        max_new_tokens: Optional[int] = None):
#         """Prepare inputs and kwargs for generation"""
#         if torch.cuda.is_available():
#             torch.cuda.empty_cache()
#             torch.cuda.synchronize()
        
#         requested_tokens = max_new_tokens if max_new_tokens is not None else self.max_new_tokens
#         optimized_tokens = self._optimize_token_limit(prompt, image is not None, requested_tokens)
        
#         # Preprocess image
#         if image is not None:
#             target_size = (336, 336)
#             if image.mode != 'RGB':
#                 image = image.convert('RGB')
#             image.thumbnail(target_size, Image.Resampling.LANCZOS)
#             new_image = Image.new('RGB', target_size, (255, 255, 255))
#             x = (target_size[0] - image.size[0]) // 2
#             y = (target_size[1] - image.size[1]) // 2
#             new_image.paste(image, (x, y))
#             image = new_image
        
#         # Prepare messages
#         if image is not None:
#             messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
#         else:
#             messages = [{"role": "user", "content": prompt}]        

#         try:
#             formatted_prompt = self.processor.apply_chat_template(
#                 messages, 
#                 add_generation_prompt=True, 
#                 tokenize=False
#             )
#         except Exception:
#             formatted_prompt = f"<|user|>\n{prompt}\n<|assistant|>\n"

#         # Process inputs
#         try:
#             if image is not None:
#                 inputs = self.processor(
#                     text=formatted_prompt, 
#                     images=image, 
#                     return_tensors="pt", 
#                     padding=True,
#                     truncation=True,
#                     max_length=4096
#                 )
#             else:
#                 inputs = self.processor(
#                     text=formatted_prompt, 
#                     return_tensors="pt", 
#                     padding=True,
#                     truncation=True,
#                     max_length=4096
#                 )
#         except Exception:
#             raise Exception("Failed to process inputs")

#         inputs = self._validate_and_fix_tokens(inputs)

#         # Move to GPU
#         if torch.cuda.is_available():
#             try:
#                 inputs = {k: v.to(0, non_blocking=True) if torch.is_tensor(v) else v for k, v in inputs.items()}
#                 torch.cuda.synchronize()
#             except Exception:
#                 raise Exception("Failed to move tensors to GPU")
        
#         generation_kwargs = {
#             "max_new_tokens": optimized_tokens,
#             "do_sample": False,
#             "pad_token_id": self.processor.tokenizer.pad_token_id or self.processor.tokenizer.eos_token_id,
#             "eos_token_id": [self.processor.tokenizer.eos_token_id],
#             "use_cache": True,
#             "repetition_penalty": 1.15,  
#             "no_repeat_ngram_size": 6,   
#             "output_attentions": False,
#             "output_hidden_states": False,
#             "return_dict_in_generate": False,
#         }
        
#         return inputs, generation_kwargs

#     def _clean_response(self, response: str) -> str:
#         """Clean response to remove repetitive and looping content"""
#         # Remove any unwanted prefixes or artifacts
#         response = re.sub(r'^(assistant|Assistant):\s*', '', response.strip())
#         response = re.sub(r'^[<>|\s]*', '', response)
        
#         # Split into sentences for repetition checking
#         sentences = re.split(r'(?<=[.!?])\s+', response)
#         cleaned_sentences = []
#         seen_phrases = set()

#         for sentence in sentences:
#             sentence = sentence.strip()
#             if len(sentence) < 5:
#                 continue

#             # Create simplified version for comparison
#             simplified = re.sub(r'[^\w\s]', '', sentence.lower())

#             # Check for repetition
#             if any(simplified in prev or prev in simplified for prev in seen_phrases):
#                 continue

#             seen_phrases.add(simplified)
#             cleaned_sentences.append(sentence)

#         # Remove repetitive endings
#         if len(cleaned_sentences) > 3:
#             tail = cleaned_sentences[-3:]
#             if len(set(tail)) == 1:
#                 cleaned_sentences = cleaned_sentences[:-2]

#         return " ".join(cleaned_sentences).strip()


# class QueueStreamer(TextStreamer):
#     def __init__(self, tokenizer, q, skip_prompt=True):
#         super().__init__(tokenizer, skip_prompt=skip_prompt, decode_kwargs={"skip_special_tokens": True})
#         self.q = q

#     def on_finalized_text(self, text: str, stream_end: bool = False):
#         self.q.put(text)
#         if stream_end:
#             self.q.put(None)

#     def end(self):
#         self.q.put(None)


# def process_image(image_input: str):
#     """Process image from URL, path, or base64"""
#     if not image_input.strip():
#         return None
    
#     pil_image = None
    
#     if os.path.exists(image_input):
#         try:
#             pil_image = Image.open(image_input).convert('RGB')
#         except Exception as e:
#             raise Exception(f"Failed to load local image: {e}")
    
#     elif image_input.startswith(('http://', 'https://')):
#         try:
#             headers = {'User-Agent': 'Mozilla/5.0'}
#             response = requests.get(image_input, timeout=30, headers=headers)
#             response.raise_for_status()
#             pil_image = Image.open(io.BytesIO(response.content)).convert('RGB')
#         except Exception as e:
#             raise Exception(f"Failed to download image: {e}")
    
#     else:
#         try:
#             if image_input.startswith("data:image"):
#                 image_data = image_input.split(",")[1]
#             else:
#                 image_data = image_input
#             image_bytes = base64.b64decode(image_data)
#             pil_image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
#         except Exception as e:
#             raise Exception(f"Invalid image data: {e}")

#     return pil_image


# def main():
#     parser = argparse.ArgumentParser(description="Hasan's Version of Chat-Bot CLI")
#     parser.add_argument("--model-path", 
#                        default=r"C:\Users\hasan\.llama\checkpoints\Llama Hasan's Version",
#                        help="Path to the model directory")
#     parser.add_argument("--max-tokens", type=int, default=2500,
#                        help="Maximum tokens to generate")
    
#     args = parser.parse_args()
    
#     if not os.path.exists(args.model_path):
#         print(f"Error: Model path does not exist: {args.model_path}")
#         sys.exit(1)
    
#     console = Console()
    
#     with console.status("[cyan]Loading model...", spinner="dots"):
#         try:
#             # Suppress warnings and loading bars
#             import warnings
#             warnings.filterwarnings("ignore")
            
#             import transformers
#             transformers.logging.set_verbosity_error()
            
#             # Redirect stdout temporarily to hide loading progress
#             import contextlib
#             import io as stdio
            
#             with contextlib.redirect_stdout(stdio.StringIO()), contextlib.redirect_stderr(stdio.StringIO()):
#                 chatbot = FixedQuantizedChatbot(args.model_path, max_new_tokens=args.max_tokens)
        
#         except Exception as e:
#             console.print(f"[red]Failed to initialize: {e}[/red]")
#             sys.exit(1)
    
#     console.print("[green]Ready![/green]\n")
#     console.print("[dim]Commands: '/bye' to quit, '/clear' to clear screen, 'image <prompt>' for vision[/dim]\n")
    
#     # Clean conversation loop
#     while True:
#         try:
#             user_input = console.input("[bold blue]>[/bold blue] ").strip()
            
#             if user_input.lower() in ['/bye']:
#                 console.print("[dim]Goodbye![/dim]")
#                 break
            
#             if user_input.lower() == '/clear':
#                 console.clear()
#                 continue
            
#             if not user_input:
#                 continue

#             image = None
#             if user_input.lower().startswith('image'):
#                 parts = user_input.split(maxsplit=1)
#                 if len(parts) > 1:
#                     user_prompt = parts[1]
#                 else:
#                     user_prompt = console.input("[dim]Prompt: [/dim]").strip()
#                     if not user_prompt:
#                         continue
                
#                 image_input = console.input("[dim]Image path/URL: [/dim]").strip()
#                 if image_input:
#                     try:
#                         with console.status("[cyan]Loading image...", spinner="dots"):
#                             image = process_image(image_input)
#                     except Exception as e:
#                         console.print(f"[red]Image error: {e}[/red]")
#                         continue
#             else:
#                 user_prompt = user_input

#             # Prepare inputs
#             try:
#                 inputs, generation_kwargs = chatbot.prepare_inputs(user_prompt, image)
#             except Exception as e:
#                 console.print(f"[red]Error: {e}[/red]")
#                 continue

#             # Set up queue and streamer
#             q = queue.Queue()
#             streamer = QueueStreamer(chatbot.tokenizer, q)

#             # Generation in thread
#             def generate_func():
#                 try:
#                     with torch.no_grad():
#                         if torch.cuda.is_available():
#                             chatbot.model.generate(**inputs, streamer=streamer, **generation_kwargs)
#                         else:
#                             # CPU fallback
#                             inputs_cpu = {k: v.cpu() if torch.is_tensor(v) else v for k, v in inputs.items()}
#                             chatbot.model = chatbot.model.cpu()
#                             chatbot.model.generate(**inputs_cpu, streamer=streamer, **generation_kwargs)
#                 except Exception as e:
#                     q.put(f"Error: {str(e)}")
#                 finally:
#                     if torch.cuda.is_available():
#                         torch.cuda.empty_cache()
#                         torch.cuda.synchronize()
#                     gc.collect()

#             generate_thread = threading.Thread(target=generate_func)
#             generate_thread.start()
#             console.print()  # Add blank line
            
#             # Display with Live streaming
#             response = ""
#             with Live(console=console, refresh_per_second=4, transient=False) as live:
#                 live.update(Text("Thinking...", style="dim cyan"))
                
#                 while True:
#                     item = q.get()
#                     if item is None:
#                         break
#                     elif isinstance(item, str) and item.startswith("Error:"):
#                         live.update(Text(item, style="red"))
#                         break
#                     else:
#                         response += item
#                         cleaned_response = chatbot._clean_response(response)
#                         # Use the new content display function
#                         content_display = create_content_display(cleaned_response)
#                         live.update(content_display)

#             # Wait for generation to complete
#             generate_thread.join()
#             console.print("\n")

#         except KeyboardInterrupt:
#             console.print("\n[dim]Interrupted[/dim]")
#             break
#         except Exception as e:
#             console.print(f"[red]Error: {e}[/red]")


# if __name__ == "__main__":
#     main()



####################################################################
#
####################################################################

import os
import torch
import gc
from transformers import AutoProcessor, MllamaForConditionalGeneration, BitsAndBytesConfig, AutoTokenizer, TextStreamer
from typing import Optional, List, Tuple
from PIL import Image
import io
import base64
import requests
import time
import re
import sys
import argparse
import threading
import queue
from rich.console import Console
from rich.markdown import Markdown
from rich.syntax import Syntax
from rich.panel import Panel
from rich.live import Live
from rich.text import Text
from rich.columns import Columns
from rich.console import Group

import warnings
warnings.filterwarnings("ignore")

import transformers
transformers.logging.set_verbosity_error()


def parse_mixed_content(text: str) -> List[Tuple[str, str, str]]:
    """
    Parse text into segments of ('type', 'content', 'language')
    where type is either 'text' or 'code'
    """
    # Ensure markdown is well-formed
    if text.count("```") % 2 != 0:
        text += "\n```"
    
    segments = []
    current_pos = 0
    
    while True:
        # Find next code block
        code_start = text.find("```", current_pos)
        
        if code_start == -1:
            # No more code blocks, add remaining text if any
            remaining_text = text[current_pos:].strip()
            if remaining_text:
                segments.append(("text", remaining_text, ""))
            break
        
        # Add text before code block
        before_code = text[current_pos:code_start].strip()
        if before_code:
            segments.append(("text", before_code, ""))
        
        # Find end of code block
        code_end = text.find("```", code_start + 3)
        if code_end == -1:
            # Unclosed code block, treat rest as code
            code_content = text[code_start + 3:]
            segments.append(("code", code_content.strip(), "text"))
            break
        
        # Extract code block
        code_content = text[code_start + 3:code_end]
        
        # Determine language
        lines = code_content.split('\n', 1)
        if len(lines) > 1 and lines[0].strip() and not any(char in lines[0] for char in [' ', '\t', '{', '}', '(', ')']):
            language = lines[0].strip().lower()
            code = lines[1] if len(lines) > 1 else ""
        else:
            language = "text"
            code = code_content
        
        # Map common language aliases
        language_map = {
            'py': 'python',
            'js': 'javascript',
            'ts': 'typescript',
            'sh': 'bash',
            'shell': 'bash',
            'yml': 'yaml'
        }
        language = language_map.get(language, language)
        
        if code.strip():
            segments.append(("code", code.strip(), language))
        
        current_pos = code_end + 3
    
    return segments


def create_content_display(text: str) -> Group:
    """
    Create a Rich Group that properly displays mixed markdown and code content
    """
    segments = parse_mixed_content(text)
    
    if not segments:
        return Group(Markdown(""))
    
    renderables = []
    
    for segment_type, content, language in segments:
        if segment_type == "text":
            if content.strip():
                renderables.append(Markdown(content))
        elif segment_type == "code":
            if content.strip():
                if language and language != 'text':
                    code_panel = Panel(
                        Syntax(content, language, theme="monokai", line_numbers=False, word_wrap=True),
                        title=f"Code ({language})",
                        border_style="blue",
                        padding=(0, 1)
                    )
                else:
                    code_panel = Panel(
                        Text(content, style="white on black"),
                        title="Code",
                        border_style="blue",
                        padding=(0, 1)
                    )
                renderables.append(code_panel)
    
    return Group(*renderables) if renderables else Group(Markdown(""))


class FixedQuantizedChatbot:
    def __init__(self, quantized_model_path: str, max_new_tokens: int = 4500):
        self.model_path = quantized_model_path
        self.max_new_tokens = max_new_tokens
        self.processor = None
        self.model = None
        self.tokenizer = None
        
        self._load_quantized_model()
        
    def _load_quantized_model(self):
        """Load the quantized model silently"""
        try:
            self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                use_fast=True
            )

            # Fix pad_token_id
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token
            self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id

            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=True,
                llm_int8_has_fp16_weight=False,
            )

            self.model = MllamaForConditionalGeneration.from_pretrained(
                self.model_path,
                quantization_config=quantization_config,
                device_map="auto",
                low_cpu_mem_usage=True,
                dtype=torch.float16,
            )

            if self.model is None:
                raise RuntimeError(f"Model failed to load from {self.model_path}")

            self.model.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)
            self._patch_multi_modal_projector()

        except Exception as e:
            print(f"Failed to load model: {e}")
            raise

    def _patch_multi_modal_projector(self):
        """Fix the core tensor view issue in multi_modal_projector"""
        if hasattr(self.model, 'multi_modal_projector'):
            projector = self.model.multi_modal_projector
        elif hasattr(self.model, 'model') and hasattr(self.model.model, 'multi_modal_projector'):
            projector = self.model.model.multi_modal_projector
        else:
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

            except Exception:
                return x
        
        projector.forward = fixed_forward

    def _optimize_token_limit(self, prompt: str, has_image: bool, requested_tokens: int) -> int:
        prompt_complexity = len(prompt.split())
        if has_image:
            base_tokens = 4500 if "describe" in prompt.lower() else 1500
        else:
            base_tokens = 3500 if prompt_complexity > 150 else 2500
        
        return min(requested_tokens, base_tokens)

    def _validate_and_fix_tokens(self, inputs: dict) -> dict:
        """Comprehensive token validation and fixing"""
        if 'input_ids' not in inputs:
            return inputs
        
        vocab_size = len(self.processor.tokenizer)
        special_tokens = {
            'pad': self.processor.tokenizer.pad_token_id or 0,
            'eos': self.processor.tokenizer.eos_token_id or 1,
            'bos': self.processor.tokenizer.bos_token_id or 2,
            'unk': self.processor.tokenizer.unk_token_id or 3
        }
        
        input_ids = inputs['input_ids']
        input_ids = torch.clamp(input_ids, 0, vocab_size - 1)
        mask = (input_ids >= vocab_size) | (input_ids < 0)
        input_ids[mask] = special_tokens['unk']
        inputs['input_ids'] = input_ids
        
        return inputs

    def prepare_inputs(self, prompt: str, image: Optional[Image.Image] = None, 
                       max_new_tokens: Optional[int] = None):
        """Prepare inputs and kwargs for generation"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        requested_tokens = max_new_tokens if max_new_tokens is not None else self.max_new_tokens
        optimized_tokens = requested_tokens  # Use full token limit
        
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
        
        # Prepare messages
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
        except Exception:
            formatted_prompt = f"<|user|>\n{prompt}\n<|assistant|>\n"

        # Process inputs
        try:
            if image is not None:
                inputs = self.processor(
                    text=formatted_prompt, 
                    images=image, 
                    return_tensors="pt", 
                    padding=True,
                    truncation=True,
                    max_length=4096
                )
            else:
                inputs = self.processor(
                    text=formatted_prompt, 
                    return_tensors="pt", 
                    padding=True,
                    truncation=True,
                    max_length=4096
                )
        except Exception:
            raise Exception("Failed to process inputs")

        inputs = self._validate_and_fix_tokens(inputs)

        # Move to GPU
        if torch.cuda.is_available():
            try:
                inputs = {k: v.to(0, non_blocking=True) if torch.is_tensor(v) else v for k, v in inputs.items()}
                torch.cuda.synchronize()
            except Exception:
                raise Exception("Failed to move tensors to GPU")
        
        generation_kwargs = {
            "max_new_tokens": optimized_tokens,
            "do_sample": True,
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 50,
            "pad_token_id": self.processor.tokenizer.pad_token_id or self.processor.tokenizer.eos_token_id,
            "eos_token_id": None,
            "use_cache": True,
            "repetition_penalty": 1.15,  
            "no_repeat_ngram_size": 6,   
            "output_attentions": False,
            "output_hidden_states": False,
            "return_dict_in_generate": False,
        }
        
        return inputs, generation_kwargs

    def _clean_response(self, response: str) -> str:
        """Clean response to remove repetitive and looping content"""
        # New: Remove hallucinated special token strings
        response = re.sub(r'<\|[\w_]+\|>', '', response)
        response = re.sub(r'<\|end_header_id\|>', '', response)
        # Remove any unwanted prefixes or artifacts
        response = re.sub(r'^(assistant|Assistant):\s*', '', response.strip())
        response = re.sub(r'^[<>|\s]*', '', response)
        
        # Split into sentences for repetition checking
        sentences = re.split(r'(?<=[.!?])\s+', response)
        cleaned_sentences = []
        seen_phrases = set()

        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 5:
                continue

            # Create simplified version for comparison
            simplified = re.sub(r'[^\w\s]', '', sentence.lower())

            # Check for repetition
            if any(simplified in prev or prev in simplified for prev in seen_phrases):
                continue

            seen_phrases.add(simplified)
            cleaned_sentences.append(sentence)

        # Remove repetitive endings
        if len(cleaned_sentences) > 3:
            tail = cleaned_sentences[-3:]
            if len(set(tail)) == 1:
                cleaned_sentences = cleaned_sentences[:-2]

        return " ".join(cleaned_sentences).strip()


class QueueStreamer(TextStreamer):
    def __init__(self, tokenizer, q, skip_prompt=True):
        super().__init__(tokenizer, skip_prompt=skip_prompt, decode_kwargs={"skip_special_tokens": False})
        self.q = q

    def on_finalized_text(self, text: str, stream_end: bool = False):
        self.q.put(text)
        if stream_end:
            self.q.put(None)

    def end(self):
        self.q.put(None)


class BufferedStreamer(TextStreamer):
    """Custom streamer with minimal buffering for smooth high-FPS streaming"""
    def __init__(self, tokenizer, q, skip_prompt=True, buffer_size=1):
        super().__init__(tokenizer, skip_prompt=skip_prompt, decode_kwargs={"skip_special_tokens": False})
        self.q = q
        self.buffer = []
        self.buffer_size = buffer_size
        self.total_tokens = 0

    def on_finalized_text(self, text: str, stream_end: bool = False):
        if text:  # Don't filter out any text
            self.buffer.append(text)
            self.total_tokens += 1
        
        # Send immediately for high FPS or when buffer is full
        if len(self.buffer) >= self.buffer_size or stream_end or self.total_tokens % 1 == 0:
            if self.buffer:  # Only send if we have content
                buffered_text = ''.join(self.buffer)
                self.q.put(buffered_text)
                self.buffer = []
            
        if stream_end:
            self.q.put(None)

    def end(self):
        # Send any remaining buffered content
        if self.buffer:
            buffered_text = ''.join(self.buffer)
            self.q.put(buffered_text)
        self.q.put(None)


def process_image(image_input: str):
    """Process image from URL, path, or base64"""
    if not image_input.strip():
        return None
    
    pil_image = None
    
    if os.path.exists(image_input):
        try:
            pil_image = Image.open(image_input).convert('RGB')
        except Exception as e:
            raise Exception(f"Failed to load local image: {e}")
    
    elif image_input.startswith(('http://', 'https://')):
        try:
            headers = {'User-Agent': 'Mozilla/5.0'}
            response = requests.get(image_input, timeout=30, headers=headers)
            response.raise_for_status()
            pil_image = Image.open(io.BytesIO(response.content)).convert('RGB')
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
        except Exception as e:
            raise Exception(f"Invalid image data: {e}")
    
    return pil_image



def main():
    parser = argparse.ArgumentParser(description="Hasan's Version of Chat-Bot CLI")
    parser.add_argument("--model-path", 
                       default=r"C:\Users\hasan\.llama\checkpoints\Llama Hasan's Version",
                       help="Path to the model directory")
    parser.add_argument("--max-tokens", type=int, default=2500,
                       help="Maximum tokens to generate")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.model_path):
        print(f"Error: Model path does not exist: {args.model_path}")
        sys.exit(1)
    
    console = Console()
    
    with console.status("[cyan]Loading model...", spinner="dots"):
        try:
            # Suppress warnings and loading bars
            import warnings
            warnings.filterwarnings("ignore")
            
            import transformers
            transformers.logging.set_verbosity_error()
            
            # Redirect stdout temporarily to hide loading progress
            import contextlib
            import io as stdio
            
            with contextlib.redirect_stdout(stdio.StringIO()), contextlib.redirect_stderr(stdio.StringIO()):
                chatbot = FixedQuantizedChatbot(args.model_path, max_new_tokens=args.max_tokens)
        
        except Exception as e:
            console.print(f"[red]Failed to initialize: {e}[/red]")
            sys.exit(1)
    
    console.print("[green]Ready![/green]\n")
    console.print("[dim]Commands: '/bye' to quit, '/clear' to clear screen, 'image <prompt>' for vision[/dim]\n")
    
    # Clean conversation loop
    while True:
        try:
            user_input = console.input("[bold blue]>[/bold blue] ").strip()
            
            if user_input.lower() in ['/bye']:
                console.print("[dim]Goodbye![/dim]")
                break
            
            if user_input.lower() == '/clear':
                console.clear()
                continue
            
            if not user_input:
                continue

            image = None
            if user_input.lower().startswith('image'):
                parts = user_input.split(maxsplit=1)
                if len(parts) > 1:
                    user_prompt = parts[1]
                else:
                    user_prompt = console.input("[dim]Prompt: [/dim]").strip()
                    if not user_prompt:
                        continue
                
                image_input = console.input("[dim]Image path/URL: [/dim]").strip()
                if image_input:
                    try:
                        with console.status("[cyan]Loading image...", spinner="dots"):
                            image = process_image(image_input)
                    except Exception as e:
                        console.print(f"[red]Image error: {e}[/red]")
                        continue
            else:
                user_prompt = user_input
                console.print("\n")
            # Prepare inputs
            try:
                inputs, generation_kwargs = chatbot.prepare_inputs(user_prompt, image)
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
                continue


            # Set up queue and streamer with minimal buffering for high FPS
            q = queue.Queue()
            streamer = BufferedStreamer(chatbot.tokenizer, q, buffer_size=1)

            # Generation in thread
            def generate_func():
                try:
                    with torch.no_grad():
                        if torch.cuda.is_available():
                            chatbot.model.generate(**inputs, streamer=streamer, **generation_kwargs)
                        else:
                            # CPU fallback
                            inputs_cpu = {k: v.cpu() if torch.is_tensor(v) else v for k, v in inputs.items()}
                            chatbot.model = chatbot.model.cpu()
                            chatbot.model.generate(**inputs_cpu, streamer=streamer, **generation_kwargs)
                    streamer.end()  # Ensure None is put in queue after generation
                except Exception as e:
                    q.put(f"Error: {str(e)}")
                    q.put(None)
                finally:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                    gc.collect()

            generate_thread = threading.Thread(target=generate_func)
            generate_thread.start()
            
            # High FPS streaming display - increased to 30 FPS
            response = ""
            update_counter = 0
            
            with Live(console=console, refresh_per_second=30, transient=False) as live:
                live.update(Text("Thinking...", style="dim cyan"))
                
                while True:
                    try:
                        # Short timeout for responsiveness
                        item = q.get(timeout=5)  # 300 second timeout
                    except queue.Empty:
                        console.print("[yellow]Generation timeout - finalizing response[/yellow]")
                        break
                        
                    if item is None:
                        break
                    elif isinstance(item, str) and item.startswith("Error:"):
                        live.update(Text(item, style="red"))
                        break
                    else:
                        response += item
                        update_counter += 1
                        
                        if "<|eot_id|>" in response:
                            response = response.split("<|eot_id|>")[0].strip()
                            if response:  # Only update if there's content
                                cleaned_response = chatbot._clean_response(response)
                                if cleaned_response:
                                    content_display = create_content_display(cleaned_response)
                                    live.update(content_display)
                            break  # Stop processing further queue items
                        
                        # Update every token for smooth streaming (high FPS)
                        # Apply cleaning to stop at proper tokens during streaming
                        if response.strip():
                            cleaned_response = chatbot._clean_response(response)
                            if cleaned_response:  # Only update if we have actual content
                                content_display = create_content_display(cleaned_response)
                                live.update(content_display)
                
                # Final update with cleaned response
                if response:
                    final_response = chatbot._clean_response(response)
                    if final_response:
                        final_display = create_content_display(final_response)
                        live.update(final_display)

            # Wait for generation to complete
            generate_thread.join(timeout=1)  # 300 second timeout for thread join
            console.print("\n")

        except KeyboardInterrupt:
            console.print("\n[dim]Interrupted[/dim]")
            break
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")


if __name__ == "__main__":
    main()