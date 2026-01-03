"""
FaceDia Chat Module - AI-powered skincare chatbot.
Uses Ollama for self-hosted LLM responses.
"""

import os
import logging
import requests
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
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

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://100.91.45.66:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:1b-it-qat")

# Ollama generation options (optimized for speed)
OLLAMA_OPTIONS = {
    "num_ctx": 512,         # Context window (smaller = faster, reduced from 1024)
    "num_predict": 150,     # Max tokens to generate (shorter = faster, reduced from 256)
    "temperature": 0.5,     # Lower creativity = faster decisions
    "top_k": 20,            # Reduced top-k sampling (faster)
    "top_p": 0.8,           # Tighter nucleus sampling
    "repeat_penalty": 1.05, # Lighter penalty
    "num_thread": 4,        # CPU threads for Pi 4 (4 cores)
    "num_batch": 256,       # Batch size for prompt processing
    "num_gpu": 0,           # Disable GPU if not available
}

# Similarity threshold for cache matching (lower = more cache hits, less Ollama calls)
SIMILARITY_THRESHOLD = 0.55  # Lowered from 0.7 to use cache more aggressively

# Data directory for chat cache
DATA_DIR = Path(__file__).parent.parent / "data"


def get_logger(language: str) -> logging.Logger:
    """Get logger for specific language."""
    logger = logging.getLogger(f'chat_{language}')
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(DATA_DIR / f'user_questions_{language}.log', encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
        logger.addHandler(handler)
    return logger


# =============================================================================
# OLLAMA API
# =============================================================================

def call_ollama_api(user_input: str, language: str = "vi") -> Tuple[Optional[str], List[str]]:
    """
    Call Ollama API for chat response.
    
    Returns:
        Tuple of (answer, suggested_questions)
    """
    try:
        url = f"{OLLAMA_HOST}/api/generate"
        
        prompt = (
            f"Bạn là trợ lý chatbot của FaceDia, chuyên tư vấn giải đáp tất cả các vấn đề về mụn, chăm sóc da, skincare. "
            f"Hãy trả lời câu hỏi sau bằng ngôn ngữ {language} một cách đầy đủ trên một dòng, có thể dài một chút như đoạn văn linh hoạt dựa theo câu hỏi. Sau đó, ở dòng tiếp theo, "
            f"chỉ cần thêm một dòng chứa '---' (ba dấu gạch ngang), và tiếp theo, liệt kê 3 câu hỏi liên quan (không thêm số thứ tự đầu câu) mà "
            f"người dùng có thể quan tâm, mỗi câu hỏi trên một dòng. Đảm bảo rằng cả câu trả lời và các câu hỏi liên quan "
            f"đều không chứa định dạng markdown (không có dấu **, * hoặc ). "
            f"Câu hỏi: {user_input}"
        )
        
        payload = {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": OLLAMA_OPTIONS
        }
        
        response = requests.post(url, json=payload, timeout=120)  # Longer timeout for Pi 4
        
        if response.status_code == 200:
            data = response.json()
            full_text = data.get("response", "").strip()
            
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
            print(f"[Chat] Ollama API error: {response.status_code} - {response.text}")
            return None, []
        
    except Exception as e:
        print(f"[Chat] Ollama API error: {e}")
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
        main_count = 0
        if data_file.exists():
            with open(data_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if '|' in line:
                        q, a = line.strip().split('|', 1)
                        data.append((q, a))
                        main_count += 1
        
        # Load cache file
        cache_file = DATA_DIR / f'data_{self.language}_cache.txt'
        cache_count = 0
        if cache_file.exists():
            with open(cache_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if '|' in line:
                        q, a = line.strip().split('|', 1)
                        # Avoid duplicates
                        if not any(existing_q.lower() == q.lower() for existing_q, _ in data):
                            data.append((q, a))
                            cache_count += 1
        
        print(f"[Chat] Loaded {main_count} from main file, {cache_count} from cache. Total: {len(data)} Q&A pairs")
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
    
    def _normalize_question(self, text: str) -> str:
        """Normalize question for better matching."""
        import re
        # Lowercase, remove extra spaces, remove punctuation at end
        text = text.strip().lower()
        text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
        text = re.sub(r'[?!.,;:]+$', '', text)  # Remove trailing punctuation
        text = re.sub(r'^[\s\-–—]+|[\s\-–—]+$', '', text)  # Strip dashes
        # Normalize common variations (keep Vietnamese accents)
        text = text.replace('không', 'ko').replace('được', 'dc').replace('với', 'vs')
        text = text.replace('ạ', '').replace('nhé', '').replace('nha', '').replace('vậy', '')
        return text.strip()
    
    def _get_cached_answer(self, question: str) -> Optional[str]:
        """Find exact match in cache (with normalization)."""
        norm_q = self._normalize_question(question)
        for q, a in self.data:
            if self._normalize_question(q) == norm_q:
                print(f"[Chat] Exact cache hit: '{question[:50]}...'")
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
        print(f"[Chat] === Processing question: '{user_input[:50]}...' ===")
        print(f"[Chat] Data loaded: {len(self.data)} Q&A pairs, sklearn={HAS_SKLEARN}")
        
        # Log question
        logger = get_logger(self.language)
        logger.info(user_input)
        
        # Check cache first (exact match)
        print(f"[Chat] Step 1: Checking exact match...")
        cached = self._get_cached_answer(user_input)
        if cached:
            print(f"[Chat] ✓ EXACT MATCH FOUND - returning cached answer")
            return {
                'response': cached,
                'suggested_questions': self._suggest_questions(user_input)
            }
        print(f"[Chat] Step 1: No exact match found")
        
        # Check similar questions - prioritize cache over Ollama
        print(f"[Chat] Step 2: Checking similar questions (threshold={SIMILARITY_THRESHOLD})...")
        local_suggestions = self._suggest_questions(user_input)
        if HAS_SKLEARN and self.data and self.vectorizer is not None:
            try:
                user_vec = self.vectorizer.transform([user_input])
                similarities = cosine_similarity(user_vec, self.embeddings)[0]
                max_sim = np.max(similarities)
                idx = np.argmax(similarities)
                matched_q = self.data[idx][0][:60]
                
                # Log for debugging
                print(f"[Chat] Best match: '{matched_q}...' (similarity: {max_sim:.2f})")
                
                if max_sim >= SIMILARITY_THRESHOLD:  # Using global threshold (default 0.55)
                    print(f"[Chat] ✓ Cache HIT - returning cached answer")
                    return {
                        'response': self.data[idx][1].replace('\\n', '\n'),
                        'suggested_questions': local_suggestions
                    }
                else:
                    print(f"[Chat] ✗ Cache MISS (threshold: {SIMILARITY_THRESHOLD}) - calling Ollama")
            except Exception as e:
                print(f"[Chat] Similarity check error: {e}")
        
        # Fallback: Call Ollama API (only if no cache match)
        answer, api_suggestions = call_ollama_api(user_input, self.language)
        
        if answer:
            # Cache the response
            self._save_to_cache(user_input, answer)
            return {
                'response': answer,
                'suggested_questions': api_suggestions if api_suggestions else local_suggestions
            }
        
        return {
            'response': "unknown",
            'suggested_questions': local_suggestions
        }
