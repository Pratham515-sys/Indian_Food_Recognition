import os
import sys
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so non_dish_check is importable

import base64
import hashlib
import io
import json
import threading
import time

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="Indian Food Recognizer", page_icon="🍛", layout="wide")

st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .title { text-align: center; font-size: 2.5rem; font-weight: 800;
             background: linear-gradient(90deg, #ff6b35, #f7c59f);
             -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .subtitle { text-align: center; color: #888; margin-bottom: 2rem; }
    .dish-card { background: #1e2130; border-radius: 15px; padding: 20px;
                 border-left: 4px solid #ff6b35; margin: 10px 0; }
</style>
""", unsafe_allow_html=True)

# Resolve paths from the project root so the app works no matter where it is launched from
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "food_model.keras")
CLASS_INDICES_PATH = os.path.join(BASE_DIR, "model", "class_indices.json")
NUTRITION_PATH = os.path.join(BASE_DIR, "nutrition.csv")

def load_model():
    # TensorFlow is imported here, not at the top, so the page can appear before it has loaded
    import tensorflow as tf
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    # Direct eager call warms up the graph much faster than model.predict()
    model(np.zeros((1, 224, 224, 3), dtype=np.float32), training=False)
    return model

def load_checker():
    # CLIP model used as a second opinion for unsupported foods/images (juice, pizza, people, ...).
    # Uses local cache + cached prompt embeddings so startup stays fast.
    try:
        from non_dish_check import NonDishChecker
        return NonDishChecker()
    except Exception:
        return None

class BackgroundLoad:
    """Runs a slow loader in a background thread; get() waits for it only when the result is needed."""
    def __init__(self, loader, wait_for=None):
        self._result, self._error = None, None
        self._thread = threading.Thread(target=self._run, args=(loader, wait_for), daemon=True)
        self._thread.start()

    def _run(self, loader, wait_for):
        if wait_for is not None:
            wait_for._thread.join()
        try:
            self._result = loader()
        except Exception as e:
            self._error = e

    def ready(self):
        return not self._thread.is_alive()

    def get(self):
        self._thread.join()
        if self._error is not None:
            raise self._error
        return self._result

@st.cache_resource(show_spinner=False)
def start_loading():
    # Started once per server run. Load MobileNetV2 first, then CLIP sequentially in the
    # background so TensorFlow and PyTorch never fight for CPU cores during page startup.
    model_job = BackgroundLoad(load_model)
    checker_job = BackgroundLoad(load_checker, wait_for=model_job)
    return model_job, checker_job

@st.cache_resource(show_spinner=False)
def load_classes():
    with open(CLASS_INDICES_PATH) as f:
        class_indices = json.load(f)
    return {v: k for k, v in class_indices.items()}

@st.cache_data
def load_nutrition():
    return pd.read_csv(NUTRITION_PATH)

def open_image(file_bytes):
    # Apply EXIF rotation so phone photos are not fed to the model sideways
    return ImageOps.exif_transpose(Image.open(io.BytesIO(file_bytes))).convert("RGB")

def predict(image, model, idx_to_class, top_k=3):
    # Nearest-neighbour resize matches Keras flow_from_directory used in training
    img = image.resize((224, 224), Image.NEAREST)
    img_array = np.asarray(img, dtype=np.float32) * (1.0 / 255.0)
    img_array = np.expand_dims(img_array, axis=0)
    # Direct eager call avoids Keras DataAdapter overhead (~5-10x faster for single images)
    preds = model(img_array, training=False).numpy()[0]
    top_indices = np.argsort(preds)[::-1][:top_k]
    return [(idx_to_class[i], float(preds[i]) * 100) for i in top_indices]

@st.cache_data
def generate_audio(text):
    from gtts import gTTS
    tts = gTTS(text=text, lang="en", tld="co.in")
    audio_bytes = io.BytesIO()
    tts.write_to_fp(audio_bytes)
    audio_bytes.seek(0)
    return base64.b64encode(audio_bytes.read()).decode()

missing = [p for p in (MODEL_PATH, CLASS_INDICES_PATH, NUTRITION_PATH) if not os.path.exists(p)]
if missing:
    st.error("Required files are missing:\n\n" + "\n".join(f"- `{p}`" for p in missing))
    st.stop()

model_job, checker_job = start_loading()
idx_to_class = load_classes()
nutrition_df = load_nutrition()

if "tracker" not in st.session_state:
    st.session_state.tracker = []
if "play_audio" not in st.session_state:
    st.session_state.play_audio = None
if "stop_audio" not in st.session_state:
    st.session_state.stop_audio = False
if "analysis_cache" not in st.session_state:
    st.session_state.analysis_cache = {}

# Header
st.markdown('<p class="title">🍛 Indian Food Recognizer</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Identify Indian dishes, get nutrition info and track your calories</p>', unsafe_allow_html=True)

if not model_job.ready() or not checker_job.ready():
    st.caption("⏳ Warming up models in the background — you can pick an image now.")
elif checker_job.get() is None:
    st.warning("⚠️ The unsupported-food check (CLIP) is not active, so foods outside the 16 dishes "
               "(e.g. juice, pizza) may be shown as a similar dish. Install `torch` and `transformers` "
               "for the Python that runs this app, then restart it.")

left_col, right_col = st.columns([1.2, 1])

with left_col:
    # Input mode selector
    input_mode = st.radio("📷 Choose Input Method", ["Upload Image", "Live Camera"], horizontal=True)

    image = None
    image_bytes = None
    if input_mode == "Upload Image":
        uploaded_file = st.file_uploader("Choose a food image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        if uploaded_file:
            try:
                image_bytes = uploaded_file.getvalue()
                image = open_image(image_bytes)
                st.image(image, width="stretch", caption="Uploaded Image")
            except Exception:
                st.error("❌ Could not read this file. Please upload a valid JPG or PNG image.")
    else:
        camera_photo = st.camera_input("Take a photo of your food")
        if camera_photo:
            image_bytes = camera_photo.getvalue()
            image = open_image(image_bytes)

    if image and image_bytes is not None:
        CONFIDENCE_THRESHOLD = 75  # predictions below this are reported as unrecognized
        cache_key = hashlib.sha256(image_bytes).hexdigest()

        if cache_key in st.session_state.analysis_cache:
            predictions, conflict, elapsed_s = st.session_state.analysis_cache[cache_key]
        else:
            t0 = time.perf_counter()
            with st.spinner("🔍 Analyzing your food..."):
                try:
                    model = model_job.get()  # waits only if the model is still loading
                except Exception:
                    st.error("❌ The food recognition model could not be loaded. Check `model/food_model.keras` "
                             "and restart the app.")
                    st.stop()
                predictions = predict(image, model, idx_to_class)
                dish, confidence = predictions[0]
                conflict = None
                if dish != "other" and confidence >= CONFIDENCE_THRESHOLD:
                    checker = checker_job.get()  # waits only if CLIP is still finishing background load
                    if checker is not None:
                        conflict = checker.check(image, dish)
            elapsed_s = time.perf_counter() - t0
            # Keep only the latest result so session memory stays tiny
            st.session_state.analysis_cache = {cache_key: (predictions, conflict, elapsed_s)}

        dish, confidence = predictions[0]
        dish_display = dish.replace("_", " ").title()
        info = nutrition_df[nutrition_df["dish"] == dish]

        st.markdown("---")
        st.caption(f"⚡ Analyzed in {elapsed_s:.2f}s")

        if dish == "other":
            st.error("🚫 Non-Food Image Detected! The uploaded photo does not appear to be an Indian food dish.")
            st.info("💡 Please upload a clear photo of an Indian food dish from the supported list below.")
            st.markdown("**Supported dishes:** " + ", ".join([d.replace("_", " ").title() for d in idx_to_class.values() if d != "other"]))
        elif confidence < CONFIDENCE_THRESHOLD or conflict:
            st.error("❌ Food Not Recognized! Please upload a clearer image of a known Indian dish.")
            st.markdown("**Supported dishes:** " + ", ".join([d.replace("_", " ").title() for d in idx_to_class.values() if d != "other"]))
        else:
            st.markdown(f"### ✅ {dish_display}")

            if not info.empty:
                row = info.iloc[0]

                # Voice output button
                col_voice1, col_voice2 = st.columns([1, 1])
                if col_voice1.button("🔊 Read Aloud", key="voice"):
                    try:
                        st.session_state.play_audio = generate_audio(f"This is {dish_display}. It contains {row['calories']} calories, {row['protein']} grams of protein, {row['carbs']} grams of carbohydrates and {row['fat']} grams of fat per 100 grams.")
                        st.session_state.stop_audio = False
                    except Exception:
                        # gTTS needs an internet connection
                        st.warning("🔇 Voice output needs an internet connection.")
                if col_voice2.button("⏹️ Stop", key="stop"):
                    st.session_state.play_audio = None
                    st.session_state.stop_audio = True

                if st.session_state.play_audio and not st.session_state.stop_audio:
                    unique = int(time.time())
                    st.markdown(f'<audio id="audio_{unique}" autoplay><source src="data:audio/mp3;base64,{st.session_state.play_audio}" type="audio/mp3"></audio>', unsafe_allow_html=True)

                # Description
                st.markdown(f'<div class="dish-card">📖 <b>About:</b> {row["description"]}<br><br>🌍 <b>Region:</b> {row["region"]}</div>', unsafe_allow_html=True)

                # Nutrition metrics
                st.markdown("#### 🔬 Nutrition per 100g")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("🔥 Calories", f"{row['calories']} kcal")
                c2.metric("💪 Protein", f"{row['protein']}g")
                c3.metric("🌾 Carbs", f"{row['carbs']}g")
                c4.metric("🧈 Fat", f"{row['fat']}g")
                st.caption("ℹ️ Values are approximate (sources: USDA, FatSecret). Actual calories vary with recipe, oil and cooking method.")

                # Nutrition pie chart
                import plotly.graph_objects as go
                fig = go.Figure(data=[go.Pie(
                    labels=["Protein", "Carbs", "Fat"],
                    values=[row["protein"], row["carbs"], row["fat"]],
                    hole=0.4,
                    marker_colors=["#ff6b35", "#f7c59f", "#ffd166"]
                )])
                fig.update_layout(
                    showlegend=True, height=250,
                    margin=dict(t=10, b=10, l=10, r=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color="white"
                )
                st.plotly_chart(fig, width='stretch')

            # Top 3 predictions
            st.markdown("#### 🎯 Top Predictions")
            for d, conf in predictions:
                st.markdown(f"**{d.replace('_', ' ').title()}** — {conf:.1f}%")
                st.progress(conf / 100)

            # Add to tracker
            if not info.empty:
                if st.button(f"➕ Add {dish_display} to Calorie Tracker"):
                    st.session_state.tracker.append({
                        "dish": f"{dish_display} (100g)",
                        "calories": int(row["calories"]),
                        "protein": float(row["protein"]),
                        "carbs": float(row["carbs"]),
                        "fat": float(row["fat"])
                    })
                    st.success(f"✅ {dish_display} added to tracker!")

            if confidence < 85:
                st.warning("⚠️ Low confidence — try a clearer, closer image of the dish.")

with right_col:
    st.markdown("### 📊 Calorie Tracker")

    if not st.session_state.tracker:
        st.info("Upload a food image and add dishes to start tracking your calories!")
    else:
        total_cal     = sum(i["calories"] for i in st.session_state.tracker)
        total_protein = sum(i["protein"]  for i in st.session_state.tracker)
        total_carbs   = sum(i["carbs"]    for i in st.session_state.tracker)
        total_fat     = sum(i["fat"]      for i in st.session_state.tracker)

        t1, t2, t3, t4 = st.columns(4)
        t1.metric("🔥 Total Cal", f"{total_cal}")
        t2.metric("💪 Protein",   f"{total_protein:.1f}g")
        t3.metric("🌾 Carbs",     f"{total_carbs:.1f}g")
        t4.metric("🧈 Fat",       f"{total_fat:.1f}g")

        daily_goal = st.number_input("🎯 Daily calorie goal (kcal)", min_value=500, max_value=5000, value=2000, step=100)
        st.markdown(f"**Daily Goal Progress ({total_cal}/{daily_goal} kcal)**")
        st.progress(min(total_cal / daily_goal, 1.0))
        if total_cal > daily_goal:
            st.error(f"⚠️ Exceeded daily goal by {total_cal - daily_goal} kcal!")
        else:
            st.success(f"✅ {daily_goal - total_cal} kcal remaining for today")

        st.markdown("#### 🍽️ Today's Meals")
        for i, item in enumerate(st.session_state.tracker):
            col_a, col_b = st.columns([3, 1])
            col_a.markdown(f"**{item['dish']}** — {item['calories']} kcal")
            if col_b.button("🗑️", key=f"del_{i}"):
                st.session_state.tracker.pop(i)
                st.rerun()

        st.markdown("#### 📈 Nutrition Breakdown")
        import plotly.graph_objects as go
        fig2 = go.Figure(data=[
            go.Bar(name="Protein", x=["Nutrition"], y=[total_protein], marker_color="#ff6b35"),
            go.Bar(name="Carbs",   x=["Nutrition"], y=[total_carbs],   marker_color="#f7c59f"),
            go.Bar(name="Fat",     x=["Nutrition"], y=[total_fat],     marker_color="#ffd166"),
        ])
        fig2.update_layout(
            barmode="group", height=250,
            margin=dict(t=10, b=10, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="white",
            legend=dict(orientation="h")
        )
        st.plotly_chart(fig2, width='stretch')

        st.download_button(
            "⬇️ Download Meal Log (CSV)",
            pd.DataFrame(st.session_state.tracker).to_csv(index=False),
            file_name="meal_log.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Clear All"):
            st.session_state.tracker = []
            st.rerun()
