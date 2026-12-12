import streamlit as st
from transformers import BlipProcessor, BlipForConditionalGeneration, AutoTokenizer, AutoModelForSeq2SeqLM
from PIL import Image
import torch

st.set_page_config(
    page_title="Что на фото?",
    page_icon="📸",
    layout="centered"
)

st.title("Что на фото? 📸")
st.write("Загрузи любое изображение — нейросеть опишет его на английском и русском")

@st.cache_resource
def load_models():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Модель описания изображений
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    caption_model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    ).to(device)

    # Модель перевода (надёжный способ)
    tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-ru")
    translator_model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-ru").to(device)

    return processor, caption_model, tokenizer, translator_model, device

processor, caption_model, tokenizer, translator_model, device = load_models()

def translate_en_to_ru(text):
    inputs = tokenizer(text, return_tensors="pt", padding=True).to(device)
    outputs = translator_model.generate(**inputs, max_length=100)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

uploaded_file = st.file_uploader("Загрузи фото", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Загруженное изображение", use_container_width=True)

    if st.button("Описать", type="primary"):
        with st.spinner("Анализирую изображение..."):
            # Генерация описания
            inputs = processor(images=image, return_tensors="pt").to(device)
            out = caption_model.generate(**inputs, max_new_tokens=50)
            english_caption = processor.decode(out[0], skip_special_tokens=True)

            # Перевод
            russian_caption = translate_en_to_ru(english_caption)

            st.subheader("Результат:")
            st.markdown(f"**English:** {english_caption}")
            st.markdown(f"**Русский:** {russian_caption}")
