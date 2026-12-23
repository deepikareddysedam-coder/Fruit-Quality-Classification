import numpy as np, streamlit as st, tensorflow as tf
from PIL import Image
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input

classes = ["freshapples", "freshbanana", "freshoranges",
           "rottenapples", "rottenbanana", "rottenoranges"]

@st.cache_resource
def load():
    base = VGG16(weights="imagenet", include_top=False, pooling="avg",
                 input_shape=(224, 224, 3))
    return base, tf.keras.models.load_model("head.keras")

st.title("Fruit Quality Classification (VGG16)")
st.write("Upload a photo of an apple, banana or orange.")
base, head = load()
file = st.file_uploader("Fruit image", type=["jpg", "jpeg", "png"])
if file:
    img = Image.open(file).convert("RGB")
    st.image(img, width=300)
    x = np.array(img.resize((224, 224)), dtype="float32")[None]
    p = head.predict(base.predict(preprocess_input(x)))[0]
    name = classes[p.argmax()]
    quality = "FRESH" if name.startswith("fresh") else "ROTTEN"
    show = st.success if quality == "FRESH" else st.error
    show(f"Quality: {quality} ({name})")
    st.write(f"Confidence: {p.max():.1%}")
    st.bar_chart({c: float(v) for c, v in zip(classes, p)})
