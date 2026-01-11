import json
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Optional, Dict

# Keywords for language detection
ALLOWED_KEYWORDS = {
    'vi': ['mụn', 'da', 'trị', 'làn da', 'mặt', 'sạch', 'chăm sóc', 'kem', 'sữa rửa mặt', 'toner', 'serum'],
    'en': ['acne', 'skin', 'pimple', 'skincare', 'face', 'cleanser', 'treatment', 'cream', 'toner', 'serum'],
    'ar': ['حب الشباب', 'بشرة', 'علاج', 'وجه', 'عناية'],
    'hi': ['मुँहासे', 'त्वचा', 'चेहरा', 'उपचार', 'देखभाल'],
    'id': ['jerawat', 'kulit', 'wajah', 'perawatan', 'krim'],
    'km': ['មុន', 'ស្បែក', 'មុខ', 'ថែទាំ', 'ព្យាបាល'],
    'zh': ['痘痘', '皮肤', '脸', '护肤', '治疗', '面膜', '洁面'],
    'es': ['acné', 'piel', 'rostro', 'tratamiento', 'cuidado'],
    'tr': ['akne', 'cilt', 'yüz', 'tedavi', 'bakım'],
    'ne': ['दाग', 'छाला', 'अनुहार', 'उपचार', 'हेरचाह'],
    'fr': ['acné', 'peau', 'visage', 'traitement', 'soin'],
    'pt': ['acne', 'pele', 'rosto', 'tratamento', 'cuidado'],
    'de': ['akne', 'haut', 'gesicht', 'behandlung', 'pflege'],
    'th': ['สิว', 'ผิว', 'หน้า', 'ดูแล', 'รักษา'],
    'ja': ['ニキビ', '肌', '顔', 'スキンケア', '治療'],
    'ko': ['여드름', '피부', '얼굴', '관리', '치료'],
}

REFUSAL_MESSAGES = {
    'vi': "Tôi chỉ có thể trả lời câu hỏi về chăm sóc da và mụn. Vui lòng hỏi về chủ đề này.",
    'en': "I can only answer questions about skin care and acne. Please ask about this topic.",
    'ar': "يمكنني فقط الإجابة على أسئلة حول العناية بالبشرة وحب الشباب. يرجى السؤال عن هذا الموضوع.",
    'hi': "मैं केवल त्वचा देखभाल और मुँहासे के बारे में सवालों का जवाब दे सकता हूं।",
    'id': "Saya hanya bisa menjawab pertanyaan tentang perawatan kulit dan jerawat.",
    'km': "ខ្ញុំអាចឆ្លើយតែសំណួរអំពីការថែទាំស្បែកនិងមុន។",
    'zh': "我只能回答关于护肤和痘痘的问题。",
    'es': "Solo puedo responder preguntas sobre el cuidado de la piel y el acné.",
    'tr': "Sadece cilt bakımı ve akne hakkındaki soruları cevaplayabilirim.",
    'ne': "म केवल छाला र अनुहार हेरचाह बारे प्रश्नको उत्तर दिन सक्छु।",
    'fr': "Je ne peux répondre qu'aux questions sur les soins de la peau et l'acné.",
    'pt': "Só posso responder perguntas sobre cuidados com a pele e acne.",
    'de': "Ich kann nur Fragen zur Hautpflege und Akne beantworten.",
    'th': "ฉันสามารถตอบคำถามเกี่ยวกับการดูแลผิวและสิวเท่านั้น",
    'ja': "スキンケアとニキビに関する質問にのみお答えできます。",
    'ko': "저는 스킨케어와 여드름에 관한 질문만 답변할 수 있습니다.",
}


class ModelInference:
    def __init__(self, model_path: str, device: str = "cpu"):
        # Force CPU for Raspberry Pi 4 (no GPU)
        self.device = "cpu"
        print(f"Loading model from {model_path} on {self.device}...")
        print("Note: For optimal Pi 4 performance, use quantized model (Q4_K_M GGUF format)")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, 
            use_fast=True,
            trust_remote_code=True,
            local_files_only=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.float32,  # Use FP32 for CPU
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            local_files_only=True  # Load from local path, not HuggingFace Hub
        ).to(self.device)
        
        print("✅ Model loaded successfully")
    
    def detect_language_and_allowed(self, question: str) -> tuple:
        """Detect language and check if question is about allowed topics"""
        q_lower = question.lower()
        
        # Try to detect language by keywords
        for lang, keywords in ALLOWED_KEYWORDS.items():
            if any(kw.lower() in q_lower for kw in keywords):
                return lang, True
        
        # Default to Vietnamese if no match (common case)
        return 'vi', False
    
    def extract_json(self, text: str) -> Optional[Dict]:
        """Extract JSON from model output"""
        # Try to find JSON in the response
        start = text.find('{')
        end = text.rfind('}')
        
        if start != -1 and end != -1 and end > start:
            json_str = text[start:end+1]
            try:
                return json.loads(json_str)
            except:
                pass
        return None
    
    def build_prompt(self, question: str) -> str:
        """Build instruction prompt with JSON schema requirement"""
        return f"""### Instruction:
{question}
Requirement: Return exactly one JSON object with keys: `answer` (string), `related_questions` (array of strings), `language` (e.g. 'vi'). Do not return any extra text outside the JSON.

### Response:
"""
    
    def generate(self, question: str, max_new_tokens: int = 256) -> Dict:
        """Generate response with enforcement"""
        # Detect language and check if allowed
        detected_lang, is_allowed = self.detect_language_and_allowed(question)
        
        # If question is not about allowed topics, return refusal
        if not is_allowed:
            return {
                "answer": REFUSAL_MESSAGES.get(detected_lang, REFUSAL_MESSAGES['en']),
                "related_questions": [],
                "language": detected_lang,
                "refuse": True
            }
        
        # Build prompt and generate
        prompt = self.build_prompt(question)
        inputs = self.tokenizer(prompt, return_tensors='pt').to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract JSON
        json_result = self.extract_json(decoded)
        
        if json_result and 'answer' in json_result and 'related_questions' in json_result:
            # Ensure language field exists
            if 'language' not in json_result:
                json_result['language'] = detected_lang
            return json_result
        
        # Fallback: return refusal if parsing failed
        return {
            "answer": REFUSAL_MESSAGES.get(detected_lang, REFUSAL_MESSAGES['en']),
            "related_questions": [],
            "language": detected_lang,
            "refuse": True
        }
