#!/usr/bin/env python3
"""Test cache matching for chat module."""
import sys
import os

# Setup path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from app.chat import Chatbot, SIMILARITY_THRESHOLD, HAS_SKLEARN
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

print(f'=== Cache Statistics ===')
print(f'sklearn available: {HAS_SKLEARN}')
print(f'Similarity threshold: {SIMILARITY_THRESHOLD}')
print()

bot = Chatbot('vi')
print(f'Total Q&A pairs loaded: {len(bot.data)}')
print(f'First 5 questions:')
for q, a in bot.data[:5]:
    print(f'  - {q[:50]}...')
print()

# Test questions
test_questions = [
    'FaceDia là gì?',                      # Exact match in data_vi.txt
    'facedia la gi',                       # Variations - should match
    'FaceDia có miễn phí không?',          # Exact match
    'facedia có miễn phí ko?',             # Variation
    'Da dầu nên dùng gì?',                 # Similar to cached
    'Mụn trứng cá là gì?',                 # Should match similar
    'kem chống nắng cho da dầu',           # Should find similar
    'tư vấn sản phẩm cho da mụn',          # Should match
    'da dầu bị mụn đầu đen',               # Should match cached
]

print('=== Testing Question Matching ===')
for q in test_questions:
    print(f'\nQ: "{q}"')
    
    # Check exact match first
    cached = bot._get_cached_answer(q)
    if cached:
        print(f'  → EXACT match! Answer: {cached[:80]}...')
        continue
    
    # Check similarity
    if bot.vectorizer:
        user_vec = bot.vectorizer.transform([q])
        similarities = cosine_similarity(user_vec, bot.embeddings)[0]
        max_sim = np.max(similarities)
        idx = np.argmax(similarities)
        matched_q = bot.data[idx][0]
        
        if max_sim >= SIMILARITY_THRESHOLD:
            print(f'  → SIMILAR match ({max_sim:.2f}): "{matched_q[:60]}..."')
        else:
            print(f'  → NO MATCH (best: {max_sim:.2f} < {SIMILARITY_THRESHOLD})')
            print(f'    Closest: "{matched_q[:50]}..."')
            print(f'    ⚠ Would call Ollama!')
