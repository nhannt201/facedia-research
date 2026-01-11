"""
FaceDia Chat Module - AI-powered skincare chatbot.
Uses custom fine-tuned Gemma 3 1B model for acne consultation.
Model returns JSON with: answer, related_questions, language
"""

import os
import logging
from pathlib import Path
from typing import Optional, Dict, Any
from .model_loader import ModelInference

# =============================================================================
# CONFIGURATION
# =============================================================================

# Model path - can be overridden with environment variable
# Default points to GGUF model file
MODEL_PATH = os.getenv("MODEL_PATH", str(Path(__file__).parent.parent / "models" / "gemma3-1b-acne.gguf"))

# Max tokens for generation
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "256"))

# Global model instance (loaded once at startup)
_model_instance: Optional[ModelInference] = None


def get_logger() -> logging.Logger:
    """Get logger for chat."""
    logger = logging.getLogger('chat')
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
    Model is trained to return JSON with answer, related_questions, and language.
    """
    
    def __init__(self, language: str = 'vi'):
        # Language hint is optional - model auto-detects from input
        self.language = language
        self.model = get_model()
    
    def get_response(self, user_input: str) -> Dict[str, Any]:
        """
        Get chatbot response.
        
        Model returns JSON with:
        - answer: The response text
        - related_questions: List of suggested follow-up questions
        - language: Detected language code
        - refuse: (optional) True if topic is not allowed
        
        Returns:
            {
                'response': str,
                'suggested_questions': List[str]
            }
        """
        print(f"[Chat] Processing question: '{user_input[:50]}...'")
        
        logger = get_logger()
        logger.info(f"Question: {user_input}")
        
        try:
            # Generate response - model handles language detection and returns JSON
            result = self.model.generate(user_input, max_new_tokens=MAX_TOKENS)
            
            # Extract from model's JSON response
            answer = result.get('answer', '')
            related_questions = result.get('related_questions', [])
            detected_lang = result.get('language', 'vi')
            
            logger.info(f"Response [{detected_lang}]: {answer[:100]}...")
            
            return {
                'response': answer,
                'suggested_questions': related_questions
            }
            
        except Exception as e:
            print(f"[Chat] Model error: {e}")
            import traceback
            traceback.print_exc()
            return {
                'response': "Xin lỗi, tôi gặp sự cố khi xử lý câu hỏi.",
                'suggested_questions': []
            }
