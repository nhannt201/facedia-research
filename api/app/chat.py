"""
FaceDia Chat Module - AI-powered skincare chatbot.
Uses custom fine-tuned Gemma 3 1B model for acne consultation.
"""

import os
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any
from .model_loader import ModelInference

# =============================================================================
# CONFIGURATION
# =============================================================================

# Model path - can be overridden with environment variable
MODEL_PATH = os.getenv("MODEL_PATH", str(Path(__file__).parent.parent / "models" / "gemma3-1b-acne-merged"))

# Max tokens for generation (optimized for fast response, ~80-120 words)
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "120"))

# Global model instance (loaded once at startup)
_model_instance: Optional[ModelInference] = None


def get_logger(language: str) -> logging.Logger:
    """Get logger for specific language."""
    logger = logging.getLogger(f'chat_{language}')
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
        logger.addHandler(handler)
    return logger


def get_model() -> ModelInference:
    """Get or initialize the model instance (singleton pattern)."""
    global _model_instance
    if _model_instance is None:
        print(f"[Chat] Loading model from {MODEL_PATH}...")
        _model_instance = ModelInference(MODEL_PATH, device="cpu")
        print(f"[Chat] Model loaded successfully!")
    return _model_instance


# =============================================================================
# CHATBOT CLASS
# =============================================================================

class Chatbot:
    """
    FaceDia skincare chatbot using custom fine-tuned Gemma 3 1B model.
    """
    
    def __init__(self, language: str = 'vi'):
        self.language = language
        self.model = get_model()
    
    def get_response(self, user_input: str) -> Dict[str, Any]:
        """
        Get chatbot response.
        
        Returns:
            {
                'response': str,
                'suggested_questions': List[str]
            }
        """
        print(f"[Chat] Processing question: '{user_input[:50]}...'")
        
        # Log question
        logger = get_logger(self.language)
        logger.info(user_input)
        
        try:
            # Detect language and check if allowed topic
            lang, is_allowed = self.model.detect_language_and_allowed(user_input)
            
            if not is_allowed:
                return {
                    'response': "Tôi chỉ có thể trả lời câu hỏi về chăm sóc da và mụn.",
                    'suggested_questions': []
                }
            
            # Create prompt with instruction for concise answer
            prompt = f"Trả lời ngắn gọn, súc tích dưới 100 từ.\n\nUser: {user_input}\nAssistant:"
            
            # Generate response
            answer = self.model.generate_response(prompt, max_tokens=MAX_TOKENS)
            
            return {
                'response': answer,
                'suggested_questions': []
            }
            
        except Exception as e:
            print(f"[Chat] Model error: {e}")
            import traceback
            traceback.print_exc()
            return {
                'response': "Xin lỗi, tôi gặp sự cố khi xử lý câu hỏi.",
                'suggested_questions': []
            }
