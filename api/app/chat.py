"""
FaceDia Chat Module - AI-powered skincare chatbot.
Uses Ollama API.
"""

import os
import logging
import re
from typing import Optional, Dict, Any, List
from .ollama_client import OllamaClient, OllamaRateLimitError, OllamaServiceBusyError

# =============================================================================
# CONFIGURATION
# =============================================================================

# Configuration is handled inside OllamaClient via env vars
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "256"))

OLLAMA_FALLBACK_MESSAGE = os.getenv(
    "OLLAMA_FALLBACK_MESSAGE",
    "The system is currently busy or overloaded. Please try again later."
)

# Global Ollama client
_client_instance: Optional[OllamaClient] = None

def get_logger() -> logging.Logger:
    """Get logger for chat."""
    logger = logging.getLogger('chat')
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
        logger.addHandler(handler)
    return logger


def get_ollama_client() -> OllamaClient:
    """Get or initialize the Ollama client (singleton)."""
    global _client_instance
    if _client_instance is None:
        _client_instance = OllamaClient()
    return _client_instance


def _clean_markdown(text: Optional[str]) -> str:
    """Remove common Markdown artifacts from text and normalize whitespace."""
    if not text:
        return ""
    s = str(text)
    # Remove fenced code blocks
    s = re.sub(r"```.*?```", "", s, flags=re.DOTALL)
    # Remove inline code
    s = re.sub(r"`([^`]*)`", r"\1", s)
    # Remove headings
    s = re.sub(r"^#{1,6}\s*", "", s, flags=re.M)
    # Replace links
    s = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", s)
    # Remove emphasis
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"\*([^*]+)\*", r"\1", s)
    # Remove bullet markers
    s = re.sub(r"^[\-\*]\s+", "", s, flags=re.M)
    # Collapse whitespace
    s = re.sub(r"\s+", " ", s)
    return s.strip()


class Chatbot:
    """
    FaceDia skincare chatbot using Ollama.
    """

    def __init__(self, language: str = 'vi'):
        self.language = language
        self.client = get_ollama_client()

    def get_response(self, user_input: str, language: Optional[str] = None) -> Dict[str, Any]:
        """Get chatbot response in structured format."""
        lang = language or self.language
        logger = get_logger()
        logger.info(f"Question (lang={lang}): {user_input}")

        try:
            # 1. Get Main Answer (Direct prompt)
            # Enforce language in system prompt even for small models to ensure correctness
            # Limit length significantly instructions
            prompt_main = f"User asks: '{user_input}'. Answer in {lang} very briefly (max 2-3 sentences)."
            
            raw_response = self.client.generate(prompt_main, max_tokens=150)
            answer_text = _clean_markdown(raw_response)

            # 2. Get Related Questions (Separate lightweight call)
            suggested_questions = []
            try:
                # Ask specifically for 3 lines, output ONLY questions
                prompt_suggest = f"Generate 3 short related questions in {lang} for topic: '{user_input}'. No numbering. One per line."
                
                raw_suggest = self.client.generate(prompt_suggest, max_tokens=100)
                
                lines = raw_suggest.split('\n')
                for line in lines:
                    cleaned = _clean_markdown(line).strip()
                    # Basic filter for valid questions
                    if 5 < len(cleaned) < 100 and "?" in cleaned:
                         suggested_questions.append(cleaned)
                        
                suggested_questions = suggested_questions[:3]
            except Exception as e:
                logger.warning(f"Failed to generate suggestions: {e}")
                # Continue without suggestions

            return {
                'response': answer_text if answer_text else OLLAMA_FALLBACK_MESSAGE,
                'suggested_questions': suggested_questions
            }

        except Exception as e:
            logger.exception("Unexpected error calling Ollama")
            return {
                'response': OLLAMA_FALLBACK_MESSAGE,
                'suggested_questions': []
            }

