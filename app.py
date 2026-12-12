import streamlit as st
from transformers import BlipProcessor, BlipForConditionalGeneration, AutoTokenizer, AutoModelForSeq2SeqLM
from PIL import Image
import torch

# Настройки страницы
st.set_page_config(
    page_title="Что на фото?",
    page_icon="📸",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Кастомные стили
st.markdown("""
<style>
    .main {
        background-color: #0f1117;
    }
    .stApp {
        background: linear-gradient(180deg, #0f1117 0%, #1a1d29 100%);
    }
    h1 {
        text-align: center;
        color: #ffffff !important;
        font-weight: 700 !important;
        margin-bottom: 0.3rem !important;
    }
    .subtitle {
        text-align: center;
        color: #a0aec0;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .result-box {
        background: #1e2330;
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 1.5rem;
        margin-top: 1.5rem;
    }
    .result-label {
        color: #63b3ed;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.4rem;
    }
    .result-text {
        color: #e2e8f0;
        font-size: 1.15rem;
        line-height: 1.6;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 1.5rem;
        font-size: 1.05rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.35);
    }
    .uploadedFile {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Заголовок
st.markdown("<h1>Что на фото? 📸</h1>", unsafe_allow_html=True)
st.markdown('<p class="subtitle">Загрузи изображение — нейросеть подробно опишет, что на нём изображено</p>', unsafe_allow_html=True)

@st.cache_resource
def load_models():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    caption_model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    ).to(device)

    tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-ru")
    translator_model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-ru").to(device)

    return processor, caption_model, tokenizer, translator_model, device

processor, caption_model, tokenizer, translator_model, device = load_models()

def translate_en_to_ru(text):
    inputs = tokenizer(text, return_tensors="pt", padding=True).to(device)
    outputs = translator_model.generate(**inputs, max_length=150)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Загрузка изображения
uploaded_file = st.file_uploader(
    "Выбери или перетащи фото",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="collapsed"
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    
    # Центрируем изображение
    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        st.image(image, use_container_width=True)

    st.write("")  # небольшой отступ

    if st.button("🔍 Описать изображение"):
        with st.spinner("Анализирую изображение, подожди немного..."):
            # Более подробное описание
            inputs = processor(images=image, return_tensors="pt").to(device)
            
            # Увеличиваем max_new_tokens и добавляем параметры для более развёрнутого описания
            out = caption_model.generate(
                **inputs,
                max_new_tokens=80,
                num_beams=5,
                length_penalty=1.2,
                no_repeat_ngram_size=2
            )
            
            english_caption = processor.decode(out[0], skip_special_tokens=True)
            russian_caption = translate_en_to_ru(english_caption)

            # Красивый вывод результата
            st.markdown(f"""
            <div class="result-box">
                <div class="result-label">English</div>
                <div class="result-text">{english_caption}</div>
                <br>
                <div class="result-label">Русский</div>
                <div class="result-text">{russian_caption}</div>
            </div>
            """, unsafe_allow_html=True)

else:
    st.info("⬆️ Загрузи изображение, чтобы получить описание")
