"""
Intel Scene Classification — Streamlit Deployment App
Task 7: Interactive image classifier with confidence visualisation and Grad-CAM overlay.

Run with:
    streamlit run app.py
"""

import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
import io
import os

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Scene Classifier",
    page_icon="🛰️",
    layout="wide",
)

CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
CLASS_ICONS = {
    "buildings": "🏢", "forest": "🌲", "glacier": "🧊",
    "mountain": "⛰️", "sea": "🌊", "street": "🛣️",
}
IMG_SIZE = (150, 150)
MODEL_PATH = "scene_classifier_final.keras"


# ── Load model (cached) ───────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Model file `{MODEL_PATH}` not found. "
            "Please train the model first by running the notebook, "
            "then place the saved model in the same directory as app.py."
        )
        return None
    return tf.keras.models.load_model(MODEL_PATH)


def preprocess_image(pil_image: Image.Image) -> np.ndarray:
    """Resize, convert, preprocess for EfficientNetV2."""
    img = pil_image.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32)
    arr = preprocess_input(arr)
    return np.expand_dims(arr, 0)


def get_gradcam(model, img_array: np.ndarray) -> np.ndarray:
    """Return Grad-CAM heatmap using the EfficientNetV2 'top_conv' layer."""
    try:
        backbone = model.layers[1]  # EfficientNetV2S backbone
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[backbone.get_layer("top_conv").output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(img_array)
            pred_idx = tf.argmax(preds[0]).numpy()
            class_score = preds[:, pred_idx]

        grads = tape.gradient(class_score, conv_out)
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.maximum(conv_out[0] @ pooled[..., tf.newaxis], 0)
        heatmap = tf.squeeze(heatmap)
        heatmap = (heatmap / (tf.reduce_max(heatmap) + 1e-8)).numpy()
        return heatmap
    except Exception:
        return None


def overlay_heatmap(orig_img: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Overlay Grad-CAM heatmap on original PIL image."""
    colormap = cm.get_cmap("jet")
    heatmap_colored = np.uint8(255 * colormap(heatmap)[:, :, :3])
    heatmap_pil = Image.fromarray(heatmap_colored).resize(
        orig_img.size, resample=Image.BILINEAR
    )
    orig_arr = np.array(orig_img, dtype=np.float32)
    heat_arr = np.array(heatmap_pil, dtype=np.float32)
    blended  = np.uint8(orig_arr * (1 - alpha) + heat_arr * alpha)
    return Image.fromarray(blended)


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🛰️ Natural Scene Classifier")
st.markdown(
    "Upload a natural scene image and get an instant AI-powered classification "
    "across 6 categories: **buildings, forest, glacier, mountain, sea, street**."
)
st.markdown("---")

col_upload, col_result = st.columns([1, 1], gap="large")

with col_upload:
    st.subheader("📤 Upload Image")
    uploaded_file = st.file_uploader(
        "Choose an image (JPG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
    )

    show_gradcam = st.toggle("Show Grad-CAM interpretability overlay", value=True)

    if uploaded_file:
        pil_image = Image.open(uploaded_file)
        st.image(pil_image, caption="Uploaded Image", use_container_width=True)

with col_result:
    st.subheader("🔍 Prediction")

    if uploaded_file:
        model = load_model()

        if model is not None:
            with st.spinner("Classifying..."):
                img_array = preprocess_image(pil_image)
                preds = model.predict(img_array, verbose=0)[0]
                pred_idx = int(np.argmax(preds))
                pred_class = CLASS_NAMES[pred_idx]
                confidence = float(preds[pred_idx])

            # ── Result card ───────────────────────────────────────────────────
            icon = CLASS_ICONS[pred_class]
            st.markdown(
                f"""
                <div style="background:#1e2130;border-radius:12px;padding:20px;
                            text-align:center;margin-bottom:16px;">
                  <div style="font-size:56px">{icon}</div>
                  <div style="font-size:28px;font-weight:700;color:#e0e0e0;
                              text-transform:capitalize;">{pred_class}</div>
                  <div style="font-size:20px;color:#4ade80;font-weight:600;">
                      {confidence:.1%} confidence
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # ── Confidence bar chart ──────────────────────────────────────────
            st.markdown("**All class probabilities:**")
            sorted_idx = np.argsort(preds)[::-1]
            for idx in sorted_idx:
                cls  = CLASS_NAMES[idx]
                prob = float(preds[idx])
                bar_color = "#4ade80" if idx == pred_idx else "#6b7280"
                st.markdown(
                    f"""
                    <div style="margin-bottom:6px;">
                      <span style="display:inline-block;width:90px;font-size:13px;
                                   color:#ccc;">{CLASS_ICONS[cls]} {cls}</span>
                      <div style="display:inline-block;background:{bar_color};
                                  height:12px;border-radius:6px;
                                  width:{prob*100:.1f}%;vertical-align:middle;"></div>
                      <span style="font-size:12px;color:#aaa;margin-left:6px;">{prob:.1%}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # ── Grad-CAM ──────────────────────────────────────────────────────
            if show_gradcam:
                st.markdown("---")
                st.subheader("🔬 Grad-CAM Interpretability")
                with st.spinner("Generating explanation..."):
                    heatmap = get_gradcam(model, img_array)

                if heatmap is not None:
                    display_img = pil_image.convert("RGB").resize(IMG_SIZE)
                    overlaid = overlay_heatmap(display_img, heatmap)

                    cam_col1, cam_col2 = st.columns(2)
                    with cam_col1:
                        st.image(display_img, caption="Original (resized)", use_container_width=True)
                    with cam_col2:
                        st.image(overlaid, caption="Grad-CAM Overlay", use_container_width=True)
                    st.caption(
                        "🔴 Red/warm regions = areas the model focused on most. "
                        "🔵 Blue/cool regions = less influential areas."
                    )
                else:
                    st.info("Grad-CAM not available for this model configuration.")
    else:
        st.info("👈 Upload an image to get started.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#666;font-size:12px;'>"
    "Intel Image Classification · EfficientNetV2S Transfer Learning · "
    "Built with TensorFlow & Streamlit"
    "</div>",
    unsafe_allow_html=True,
)
