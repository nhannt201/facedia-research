"""Model Loader for FaceDia Chat.
Loads the fine-tuned Gemma 3 1B GGUF model using llama-cpp-python.
Model was trained to:
- Auto-detect language from user input
- Return JSON with: answer, related_questions, language
- Handle topic filtering (skincare/acne only)
"""

import json
from pathlib import Path
from typing import Optional, Dict

# Use llama-cpp-python for GGUF models (optimized for CPU/Pi 4)
from llama_cpp import Llama


# Default fallback message when JSON parsing fails
DEFAULT_ERROR_RESPONSE = {
    "answer": "Xin lỗi, tôi gặp sự cố khi xử lý câu hỏi. / Sorry, I encountered an error processing your question.",
    "related_questions": [],
    "language": "vi",
    "refuse": False
}


class ModelInference:
    """Model inference class for the fine-tuned multilingual skincare chatbot.
    
    The model was trained on /home/nhan/llm-custom to:
    - Auto-detect language from user input
    - Return structured JSON responses
    - Handle topic filtering internally (trained with refusal examples)
    
    Uses llama-cpp-python for GGUF model inference (CPU optimized).
    """
    
    def __init__(self, model_path: str, device: str = "cpu"):
        print(f"Loading GGUF model from {model_path}...")
        
        # Resolve model path - support both directory and direct file path
        path = Path(model_path)
        if path.is_dir():
            # Look for .gguf file in directory
            gguf_files = list(path.glob("*.gguf"))
            if gguf_files:
                model_file = str(gguf_files[0])
            else:
                # Fallback to default name
                model_file = str(path / "gemma3-1b-acne.gguf")
        else:
            model_file = str(path)
        
        print(f"Using model file: {model_file}")
        
        # Load model with llama-cpp (optimized for Pi 4 4GB ARM64)
        self.model = Llama(
            model_path=model_file,
            n_ctx=256,          # ↓ context nhỏ = nhanh hơn, đủ cho Q&A ngắn
            n_batch=8,          # ↓ batch nhỏ = ít RAM
            n_threads=4,        # Pi 4 có 4 core
            n_gpu_layers=0,     # CPU only
            use_mmap=True,      # ⭐ load nhanh, ít RAM
            use_mlock=False,    # Pi 4 RAM ít, không lock
            logits_all=False,   # Tiết kiệm compute
            vocab_only=False,
            verbose=False
        )

        
        print("✅ Model loaded successfully")
    
    def _extract_json(self, text: str) -> Optional[Dict]:
        """Extract JSON object from model output text."""
        start = text.find('{')
        end = text.rfind('}')
        
        if start != -1 and end != -1 and end > start:
            json_str = text[start:end+1]
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass
        return None
    
    def _build_prompt(self, question: str) -> str:
        """Build instruction prompt matching the training format.
        
        Training data uses this format with JSON schema requirement.
        Model learns to auto-detect language and respond in same language.
        """
        return f"""### Instruction:
{question}
Requirement: Return exactly one JSON object with keys: `answer` (string), `related_questions` (array of strings), `language` (e.g. 'vi'). Do not return any extra text outside the JSON.

### Response:
"""
    
    def generate(self, question: str, max_new_tokens: int = 256) -> Dict:
        """Generate response from the model.
        
        The model handles:
        - Language detection automatically
        - Topic filtering (skincare/acne only - trained with refusal examples)
        - Generating related questions
        
        Args:
            question: User's question in any supported language
            max_new_tokens: Maximum tokens to generate
            
        Returns:
            Dict with keys: answer, related_questions, language, (optional) refuse
        """
        prompt = self._build_prompt(question)
        
        # Generate with llama-cpp (Pi 4 optimized)
        output = self.model(
            prompt,
            max_tokens=128,         # ↓ giới hạn output = nhanh hơn
            stop=["### Instruction:", "\n\n\n", "}"],  # Stop ngay khi xong JSON
            echo=False,
            temperature=0.1,        # ↓ deterministic = nhanh
            top_k=10,               # ↓ ít lựa chọn = nhanh
            top_p=0.5,              # ↓ nucleus sampling nhỏ
            repeat_penalty=1.0,     # Tắt penalty = nhanh hơn
        )
        
        # Extract generated text
        generated_text = output['choices'][0]['text'] if output['choices'] else ""
        
        # Thêm lại } nếu bị cắt bởi stop token
        if generated_text and not generated_text.rstrip().endswith('}'):
            generated_text = generated_text.rstrip() + '}'
        
        # Extract JSON from model output
        json_result = self._extract_json(generated_text)
        
        if json_result and 'answer' in json_result:
            # Ensure all expected fields exist
            if 'related_questions' not in json_result:
                json_result['related_questions'] = []
            if 'language' not in json_result:
                json_result['language'] = 'vi'
            return json_result
        
        # Fallback if JSON parsing failed
        print(f"[ModelInference] Failed to parse JSON from: {generated_text[:200]}...")
        return DEFAULT_ERROR_RESPONSE.copy()
