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

# Language mapping: short code -> human-readable language name
LANG_MAP = {
    "vi": "Vietnamese",
    "en": "English",
    "ar": "Arabic",
    "hi": "Hindi",
    "id": "Indonesian",
    "km": "Khmer",
    "zh": "Chinese",
    "es": "Spanish",
    "tr": "Turkish",
    "ne": "Nepali",
    "fr": "French",
    "pt": "Portuguese",
    "de": "German",
    "th": "Thai",
    "ja": "Japanese",
    "ko": "Korean",
}

# Refusal templates per language (short polite refusal when off-topic)
REFUSAL_TEMPLATES = {
    "vi": "Xin lỗi, tôi chỉ trả lời các câu hỏi liên quan tới mụn, chăm sóc da, mỹ phẩm/thành phần, dị ứng da, các loại da, nguyên nhân, cách chăm sóc và các vấn đề tâm lý liên quan đến da. Nếu là vấn đề y tế, tôi sẽ khuyên bạn gặp chuyên gia y tế.",
    "en": "Sorry, I can only answer questions related to acne, skincare, cosmetics/ingredients, allergic reactions, skin types, causes, care, and psychological concerns related to skin. For medical issues, I can give general guidance but recommend consulting a healthcare professional.", 
    "ar": "عذرًا، أستطيع الإجابة فقط عن أسئلة حول حب الشباب والعناية بالبشرة.",
    "hi": "क्षमा करें, मैं केवल मुँहासे और त्वचा की देखभाल से संबंधित प्रश्नों का उत्तर दे सकता/सकती हूँ.",
    "id": "Maaf, saya hanya dapat menjawab pertanyaan tentang jerawat dan perawatan kulit.",
    "km": "សុំទោស ខ្ញុំអាចឆ្លើយបានតែសំនួរពាក់ព័ន្ធនឹងមុន និងការថែទាំស្បែក។",
    "zh": "抱歉，我只能回答有关痤疮和护肤的问题。",
    "es": "Lo siento, solo puedo responder preguntas sobre el acné y el cuidado de la piel.",
    "tr": "Üzgünüm, yalnızca sivilce ve cilt bakımıyla ilgili soruları yanıtlayabilirim.",
    "ne": "क्षमा गर्नुहोस्, म केवल पिम्पल र छालाको हेरचाह सम्बन्धी प्रश्नहरूको उत्तर दिन सक्छु।",
    "fr": "Désolé, je ne peux répondre qu'aux questions sur l'acné et les soins de la peau.",
    "pt": "Desculpe, só posso responder perguntas sobre acne e cuidados com a pele.",
    "de": "Entschuldigung, ich kann nur Fragen zu Akne und Hautpflege beantworten.",
    "th": "ขออภัย ฉันสามารถตอบคำถามเกี่ยวกับสิวและการดูแลผิวได้เท่านั้น",
    "ja": "申し訳ありませんが、私はニキビとスキンケアに関する質問にのみお答えできます。",
    "ko": "죄송합니다. 저는 여드름 및 피부 관리에 관한 질문에만 답변할 수 있습니다."
}

# Identity templates per language
IDENTITY_TEMPLATES = {
    "vi": "Tôi là Chatbot FaceDia, chuyên giải đáp về mụn và chăm sóc da.",
    "en": "I am FaceDia chatbot, specialized in acne and skincare.",
    "ar": "أنا شات بوت FaceDia، متخصص في حب الشباب والعناية بالبشرة.",
    "hi": "मैं FaceDia चैटबोट हूँ, जो मुँहासे और त्वचा देखभाल में विशेषज्ञ है।",
    "id": "Saya adalah Chatbot FaceDia, khusus untuk pertanyaan tentang jerawat dan perawatan kulit.",
    "km": "ខ្ញុំជា Chatbot FaceDia ដែលឯកទេសផ្នែកមុន និងការថែទាំស្បែក។",
    "zh": "我是 FaceDia 聊天机器人，专门回答有关痤疮和护肤的问题。",
    "es": "Soy Chatbot FaceDia, especializado en acné y cuidado de la piel.",
    "tr": "Ben FaceDia sohbet botuyum, sivilce ve cilt bakımı konusunda uzmanım.",
    "ne": "म FaceDia च्याटबट हुँ, जो पिम्पल र छालाको हेरचाहमा विशेषज्ञ हो।",
    "fr": "Je suis le chatbot FaceDia, spécialisé dans l'acné et les soins de la peau.",
    "pt": "Sou o chatbot FaceDia, especializado em acne e cuidados com a pele.",
    "de": "Ich bin der FaceDia-Chatbot, spezialisiert auf Akne und Hautpflege.",
    "th": "ฉันคือ Chatbot FaceDia ซึ่งเชี่ยวชาญเรื่องสิวและการดูแลผิว",
    "ja": "私は FaceDia チャットボットで、ニキビとスキンケアを専門としています。",
    "ko": "저는 여드름 및 스킨케어 전문 FaceDia 챗봇입니다."
}

def get_language_name(code: str) -> str:
    """Return full language name for given short code, default to English."""
    return LANG_MAP.get(code, "English")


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
            language_name = get_language_name(lang)
            logger.info(f"Using language: {language_name}")

            # Prepare instruction with refusal for off-topic. Allow medical skin questions for reference only.
            refusal_text = REFUSAL_TEMPLATES.get(lang, REFUSAL_TEMPLATES.get('en'))

            # Minimal system prompt — answer the user's question directly and concisely
            prompt_main = (
                f"You are the FaceDia chatbot, an expert on skincare, cosmetics, and acne. "
                f"Answer the user's question directly in {language_name}, focusing on the question's intent. "
                f"Provide up to 3 short numbered steps when asked for routines or how-to guidance; otherwise keep answers concise. "
                f"User: {user_input}"
            )

            raw_response = self.client.generate(prompt_main, max_tokens=256)
            answer_text = _clean_markdown(raw_response)
            # Note: Return the model's answer as-is (no post hoc stripping of refusal text).

            # 2. Get Related Questions (Separate lightweight call)
            suggested_questions = []
            # Always attempt to generate suggested questions (we avoid strict refusals now).

            try:
                # Ask specifically for 3 lines, output ONLY questions in same language
                prompt_suggest = (
                    f"Create 3 short, on-topic user questions (about skincare, cosmetics, acne, or care routines) in {language_name} for the topic: '{user_input}'. "
                    f"Output exactly one question per line, no numbering, each line must be a single question ending with a question mark and contain no commentary."
                )

                raw_suggest = self.client.generate(prompt_suggest, max_tokens=80)

                lines = raw_suggest.split('\n')
                # Helper: valid question must end with '?' and have reasonable length
                def _is_valid_suggest(q: str) -> bool:
                    q = q.strip()
                    if not q.endswith('?'):
                        return False
                    if len(q) < 7 or len(q) > 120:
                        return False
                    # avoid suggestions that contain refusal tokens
                    low = q.lower()
                    for tok in ["sorry", "xin lỗi", "抱歉", "lo siento"]:
                        if tok in low:
                            return False
                    return True

                for line in lines:
                    cleaned = _clean_markdown(line).strip()
                    if _is_valid_suggest(cleaned):
                        suggested_questions.append(cleaned)

                suggested_questions = suggested_questions[:3]
                # If no valid suggestions, leave list empty instead of returning unrelated text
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

