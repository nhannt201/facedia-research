"""
FaceDia Chat Module - AI-powered skincare chatbot.
Uses Google Gemini API for responses.
"""

import os
import json
import logging
import requests
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass
import numpy as np

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


# =============================================================================
# CONFIGURATION
# =============================================================================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")  # Use stable version

# Data directory for chat cache
DATA_DIR = Path(__file__).parent.parent / "data"


def get_logger(language: str) -> logging.Logger:
    """Get logger for specific language."""
    logger = logging.getLogger(f'chat_{language}')
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(DATA_DIR / f'chat_log_{language}.log', encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
        logger.addHandler(handler)
    return logger


# =============================================================================
# GEMINI API
# =============================================================================

def call_gemini_api(user_input: str, language: str = "vi") -> Tuple[Optional[str], List[str]]:
    """
    Call Gemini API for chat response.
    
    Returns:
        Tuple of (answer, suggested_questions)
    """
    if not GEMINI_API_KEY:
        return None, []
    
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
        
        prompt = (
            f"Bạn là trợ lý chatbot của FaceDia, chuyên tư vấn giải đáp tất cả các vấn đề về mụn, chăm sóc da, skincare. "
            f"Hãy trả lời câu hỏi sau bằng ngôn ngữ {language} một cách đầy đủ. "
            f"Sau đó, thêm một dòng '---', rồi liệt kê 3 câu hỏi liên quan mà người dùng có thể quan tâm, mỗi câu trên một dòng. "
            f"Không sử dụng markdown. "
            f"Câu hỏi: {user_input}"
        )
        
        payload = {
            "contents": [{
                "parts": [{"text": prompt}]
            }]
        }
        
        response = requests.post(url, headers={'Content-Type': 'application/json'}, json=payload, timeout=30)
        
        if response.status_code == 200:
            data = response.json()
            full_text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            
            # Split by separator
            parts = full_text.split('---')
            answer = parts[0].strip()
            suggestions = []
            
            if len(parts) >= 2:
                suggestions = [s.strip() for s in parts[1].strip().split('\n') if s.strip()]
            
            # Remove markdown artifacts
            answer = answer.replace('**', '').replace('*', '')
            suggestions = [s.replace('**', '').replace('*', '') for s in suggestions]
            
            return answer, suggestions[:3]
        else:
            print(f"[Chat] Gemini API error: {response.text}")
            return None, []
            
    except Exception as e:
        print(f"[Chat] Error calling Gemini API: {e}")
        return None, []


# =============================================================================
# CHATBOT CLASS
# =============================================================================

class Chatbot:
    """
    FaceDia skincare chatbot.
    Uses TF-IDF for similar question matching and Gemini API for responses.
    """
    
    def __init__(self, language: str = 'vi'):
        self.language = language
        self.data = self._load_data()
        self.vectorizer = None
        self.embeddings = None
        
        if HAS_SKLEARN and self.data:
            self.vectorizer = TfidfVectorizer()
            self.embeddings = self.vectorizer.fit_transform([q for q, _ in self.data])
    
    def _load_data(self) -> List[Tuple[str, str]]:
        """Load Q&A data from files."""
        data = []
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        
        # Load main data file
        data_file = DATA_DIR / f'data_{self.language}.txt'
        if data_file.exists():
            with open(data_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if '|' in line:
                        q, a = line.strip().split('|', 1)
                        data.append((q, a))
        
        # Load cache file
        cache_file = DATA_DIR / f'data_{self.language}_cache.txt'
        if cache_file.exists():
            with open(cache_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if '|' in line:
                        q, a = line.strip().split('|', 1)
                        # Avoid duplicates
                        if not any(existing_q.lower() == q.lower() for existing_q, _ in data):
                            data.append((q, a))
        
        return data
    
    def _save_to_cache(self, question: str, answer: str):
        """Save Q&A pair to cache."""
        cache_file = DATA_DIR / f'data_{self.language}_cache.txt'
        q_clean = question.replace('\n', '\\n').strip()
        a_clean = answer.replace('\n', '\\n').strip()
        
        with open(cache_file, 'a', encoding='utf-8') as f:
            f.write(f"{q_clean}|{a_clean}\n")
        
        # Update internal data
        self.data.append((question, a_clean))
        if HAS_SKLEARN and self.vectorizer:
            self.vectorizer = TfidfVectorizer()
            self.embeddings = self.vectorizer.fit_transform([q for q, _ in self.data])
    
    def _get_cached_answer(self, question: str) -> Optional[str]:
        """Find exact match in cache."""
        for q, a in self.data:
            if q.strip().lower() == question.strip().lower():
                return a.replace('\\n', '\n')
        return None
    
    def _suggest_questions(self, user_input: str) -> List[str]:
        """Get similar questions from data."""
        if not HAS_SKLEARN or not self.data or self.vectorizer is None:
            return []
        
        try:
            user_vec = self.vectorizer.transform([user_input])
            similarities = cosine_similarity(user_vec, self.embeddings)[0]
            indices = np.argsort(similarities)[::-1]
            
            suggestions = []
            seen = set()
            for i in indices:
                q = self.data[i][0].replace('\\n', '\n')
                if q.lower() not in seen:
                    suggestions.append(q)
                    seen.add(q.lower())
                if len(suggestions) >= 3:
                    break
            return suggestions
        except Exception:
            return []
    
    def get_response(self, user_input: str) -> Dict[str, Any]:
        """
        Get chatbot response.
        
        Returns:
            {
                'response': str,
                'suggested_questions': List[str]
            }
        """
        # Log question
        logger = get_logger(self.language)
        logger.info(user_input)
        
        # Check cache first
        cached = self._get_cached_answer(user_input)
        if cached:
            return {
                'response': cached,
                'suggested_questions': self._suggest_questions(user_input)
            }
        
        # Check similar questions (>80% match)
        local_suggestions = self._suggest_questions(user_input)
        if HAS_SKLEARN and self.data and self.vectorizer is not None:
            try:
                user_vec = self.vectorizer.transform([user_input])
                similarities = cosine_similarity(user_vec, self.embeddings)[0]
                if np.max(similarities) >= 0.8:
                    idx = np.argmax(similarities)
                    return {
                        'response': self.data[idx][1].replace('\\n', '\n'),
                        'suggested_questions': local_suggestions
                    }
            except Exception:
                pass
        
        # Call Gemini API
        answer, api_suggestions = call_gemini_api(user_input, self.language)
        
        if answer:
            # Cache the response
            self._save_to_cache(user_input, answer)
            return {
                'response': answer,
                'suggested_questions': api_suggestions if api_suggestions else local_suggestions
            }
        
        return {
            'response': "Xin lỗi, tôi không thể trả lời câu hỏi này. Vui lòng thử lại sau.",
            'suggested_questions': local_suggestions
        }
