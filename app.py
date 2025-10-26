import streamlit as st
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas

# --- Page Setup ---
st.set_page_config(page_title="🧮 Handwritten Digit Recognizer", layout="wide")
st.title("🧠 Handwritten Digit Recognition App")
st.markdown("Draw a digit (0–9) below, and the model will predict it!")

# --- Load Model ---
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model/digit_cnn.h5")

model = load_model()

# --- Drawing Canvas ---
st.markdown("### ✏️ Draw a digit below")
canvas_result = st_canvas(
    fill_color="white",
    stroke_width=10,
    stroke_color="black",
    background_color="white",
    width=280,
    height=280,
    key="canvas",
)

# --- Prediction Button ---
if st.button("🔍 Predict Digit"):
    if canvas_result.image_data is not None:
        # Convert drawing to numpy array
        img = np.array(canvas_result.image_data)

        # Convert RGBA → Grayscale
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)

        # Invert colors: MNIST expects white digits on black background
        img = cv2.bitwise_not(img)

        # Resize to 28x28 pixels
        img = cv2.resize(img, (28, 28))

        # Normalize to [0,1]
        img = img / 255.0

        # Reshape to match CNN input (1, 28, 28, 1)
        img = img.reshape(1, 28, 28, 1)

        # --- Predict ---
        pred = model.predict(img)
        digit = np.argmax(pred)

        # --- Display Results ---
        st.success(f"✅ Predicted Digit: **{digit}**")
        st.bar_chart(pred[0])
    else:
        st.warning("Please draw a digit first!")

# --- Footer ---
st.caption("Model trained on MNIST dataset | Built by Anvay Sharma")
