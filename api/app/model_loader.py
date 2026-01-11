"""
FaceDia Chat Model Loader - GGUF Only
Optimized for Raspberry Pi 4 using llama-cpp-python
"""

import os
from typing import Optional, Dict
from llama_cpp import Llama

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
    """GGUF Model Inference using llama.cpp (optimized for Pi 4)"""
    
    def __init__(self, model_path: str, device: str = "cpu"):
        if not model_path.endswith('.gguf'):
            raise ValueError(f"Model must be GGUF format (.gguf), got: {model_path}")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"GGUF model not found: {model_path}")
        
        print(f"[Chat Model] Loading GGUF from {model_path}...")
        print(f"[Chat Model] Engine: llama.cpp | Device: CPU | Format: FP16 GGUF")
        
        self.model = Llama(
            model_path=model_path,
            n_ctx=2048,  # Context window
            n_threads=4,  # Pi 4 has 4 cores
            n_gpu_layers=0,  # CPU only
            verbose=False
        )
        
        print(f"✅ GGUF model loaded successfully")
        print(f"💡 GGUF provides 2-3x faster inference on Pi 4")
    
    def detect_language_and_allowed(self, question: str) -> tuple:
        """Detect language and check if question is about allowed topics"""
        q_lower = question.lower()
        
        for lang, keywords in ALLOWED_KEYWORDS.items():
            if any(kw.lower() in q_lower for kw in keywords):
                return lang, True
        
        return 'vi', False
    
    def generate_response(self, prompt: str, max_tokens: int = 200) -> str:
        """Generate response from GGUF model"""
        output = self.model(
            prompt,
            max_tokens=max_tokens,
            temperature=0.5,
            top_p=0.85,
            echo=False,
            stop=["<end_of_turn>", "User:", "\nUser:"]
        )
        
        response = output['choices'][0]['text'].strip()
        return response
