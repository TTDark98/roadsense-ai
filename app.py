"""Local Streamlit demo for the India-only RoadSense AI mini prototype."""

import tempfile
from io import BytesIO
from pathlib import Path

import cv2
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from roadsense.config import ROOT

MAX_PREVIEW_FRAMES = 30
DEFAULT_WEIGHTS = "runs/detect/roadsense_india_tiny/weights/best.pt"
SAMPLE_DIR = ROOT / "data" / "rdd2022" / "images" / "test"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv"}
CLASS_LEGEND = {
    "D00": "longitudinal crack",
    "D10": "transverse crack",
    "D20": "alligator crack",
    "D40": "pothole",
}

st.set_page_config(page_title="RoadSense AI", page_icon="🛣️", layout="wide")
st.title("🛣️ RoadSense AI")
st.caption(
    "Educational 20-image India prototype. Upload a road image or a short clip "
    "to inspect predicted damage boxes. Not a road-safety inspection tool."
)

weights_path = st.sidebar.text_input("Model weights", value=DEFAULT_WEIGHTS)
confidence = st.sidebar.slider(
    "Confidence threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05
)
st.sidebar.caption(
    "This checkpoint was trained on 12 images, so predictions are a pipeline demo, "
    "not a reliable detector. Lower the threshold to see weaker candidates."
)
with st.sidebar.expander("Class legend"):
    for code, label in CLASS_LEGEND.items():
        st.write(f"**{code}** — {label}")


@st.cache_resource(show_spinner=False)
def load_model(path: str, modified: float):
    return YOLO(path)


def resolve_weights(value: str) -> Path:
    weights = Path(value).expanduser()
    return weights if weights.is_absolute() else ROOT / weights


def show_detections(result, image, model) -> None:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        st.warning(f"No damage detected at confidence {confidence:.2f}.")
        probe = result
        if confidence > 0.02:
            probe = model.predict(image, conf=0.01, verbose=False)[0]
        candidates = [] if probe.boxes is None else [float(box.conf.item()) for box in probe.boxes]
        if candidates:
            st.caption(
                f"The strongest candidate scored {max(candidates):.2f}. "
                f"Move the confidence slider below that value to see it."
            )
        else:
            st.caption(
                "The model found no candidate boxes at all. With 12 training images, "
                "this is expected on unfamiliar roads."
            )
        return

    st.success(f"{len(boxes)} detection(s) at confidence ≥ {confidence:.2f}.")
    rows = []
    for box in boxes:
        class_id = int(box.cls.item())
        name = result.names[class_id]
        rows.append(
            {
                "Code": name,
                "Damage type": CLASS_LEGEND.get(name, name),
                "Confidence": round(float(box.conf.item()), 3),
            }
        )
    rows.sort(key=lambda row: row["Confidence"], reverse=True)
    if rows[0]["Confidence"] < 0.30:
        st.warning(
            "Low-confidence guesses (below 0.30). On this 12-image model they are "
            "often wrong; raise the slider to hide them."
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)


weights = resolve_weights(weights_path)
if not weights.is_file():
    st.error(
        f"Checkpoint not found at `{weights}`. The public repo does not include "
        "trained weights, so train the mini model first."
    )
    st.code(
        "python scripts/train.py --model yolo11n.pt --name roadsense_india_tiny",
        language="bash",
    )
    st.stop()

st.sidebar.success(f"Checkpoint ready: {weights.name}")

uploaded = st.file_uploader(
    "Choose a road image or video",
    type=["jpg", "jpeg", "png", "mp4", "mov", "avi", "mkv"],
)
st.caption("After you choose a file, results appear below in a moment.")

samples = (
    sorted(
        path
        for path in SAMPLE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if SAMPLE_DIR.is_dir()
    else []
)
sample_path: Path | None = None
if samples:
    with st.expander("No image handy? Run one of the four test images", expanded=not uploaded):
        sample_names = [path.name for path in samples]
        sample_name = st.selectbox("Sample test image", sample_names)
        if st.button("Run this sample", type="primary"):
            st.session_state["run_sample"] = sample_name
        if st.session_state.get("run_sample") in sample_names:
            sample_path = SAMPLE_DIR / st.session_state["run_sample"]

source = uploaded if uploaded is not None else sample_path
if source is None:
    st.info("Upload an image or video above, or run a sample test image.")
    st.stop()

model = load_model(str(weights.resolve()), weights.stat().st_mtime)

is_video = uploaded is not None and (
    (uploaded.type or "").startswith("video/")
    or Path(uploaded.name).suffix.lower() in VIDEO_SUFFIXES
)

if not is_video:
    try:
        if uploaded is not None:
            image = Image.open(uploaded)
        else:
            image = Image.open(source)
        image.load()
        image = image.convert("RGB")
    except Exception as exc:  # noqa: BLE001 - show a clear UI error
        st.error(f"Could not decode this image: {exc}")
        st.stop()

    with st.spinner("Running the model..."):
        result = model.predict(image, conf=confidence, verbose=False)[0]

    annotated = Image.fromarray(cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB))
    left, right = st.columns(2)
    left.image(image, caption="Input", use_container_width=True)
    right.image(annotated, caption="Road damage detections", use_container_width=True)

    image_buffer = BytesIO()
    annotated.save(image_buffer, format="PNG")
    st.download_button(
        "Download annotated image",
        image_buffer.getvalue(),
        file_name="roadsense_annotated.png",
        mime="image/png",
    )
    show_detections(result, image, model)
else:
    suffix = Path(uploaded.name).suffix or ".mp4"
    source_path: str | None = None
    capture = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as source_file:
            source_file.write(uploaded.getbuffer())
            source_path = source_file.name

        capture = cv2.VideoCapture(source_path)
        if not capture.isOpened():
            st.error("Could not open this video. Try MP4 (H.264) or a shorter clip.")
            st.stop()

        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS) or 0
        st.caption(
            f"Video: {frame_count} frames · {fps:.1f} FPS. "
            f"Previewing up to {MAX_PREVIEW_FRAMES} frames."
        )
        preview = st.empty()
        processed = 0
        detections = 0
        with st.spinner("Processing video frames..."):
            while processed < MAX_PREVIEW_FRAMES:
                ok, frame = capture.read()
                if not ok:
                    break
                result = model.predict(frame, conf=confidence, verbose=False)[0]
                if result.boxes is not None:
                    detections += len(result.boxes)
                preview.image(
                    cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB),
                    channels="RGB",
                    use_container_width=True,
                )
                processed += 1
        capture.release()

        if processed == 0:
            st.error("No frames could be decoded from this video.")
        else:
            st.success(
                f"Processed {processed} frames with {detections} detections. "
                "Video is preview-only in this prototype."
            )
        if frame_count > MAX_PREVIEW_FRAMES:
            st.info(
                f"Preview limited to the first {MAX_PREVIEW_FRAMES} frames "
                "to keep the local demo responsive."
            )
    finally:
        if capture is not None:
            capture.release()
        if source_path:
            Path(source_path).unlink(missing_ok=True)
