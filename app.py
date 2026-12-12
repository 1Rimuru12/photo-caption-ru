import streamlit as st
from transformers import BlipProcessor, BlipForConditionalGeneration, pipeline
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
    
    # Модель перевода (исправленный способ)
    translator = pipeline(
        "translation_en_to_ru",
        model="Helsinki-NLP/opus-mt-en-ru",
        device=0 if device == "cuda" else -1
    )
    
    return processor, caption_model, translator, device

processor, caption_model, translator, device = load_models()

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
            russian_caption = translator(english_caption)[0]["translation_text"]
            
            st.subheader("Результат:")
            st.markdown(f"**English:** {english_caption}")
            st.markdown(f"**Русский:** {russian_caption}")
