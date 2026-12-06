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
    "not a reliable detector."
)
uploaded = st.file_uploader(
    "Choose a road image or video",
    type=["jpg", "jpeg", "png", "mp4", "mov", "avi", "mkv"],
)


@st.cache_resource(show_spinner=False)
def load_model(path: str):
    return YOLO(path)


def resolve_weights(value: str) -> Path:
    weights = Path(value).expanduser()
    return weights if weights.is_absolute() else ROOT / weights


if uploaded:
    weights = resolve_weights(weights_path)
    if not weights.is_file():
        st.error(f"Weights not found: {weights}. Train the mini model first.")
        st.stop()

    model = load_model(str(weights.resolve()))
    is_video = (uploaded.type or "").startswith("video/") or Path(uploaded.name).suffix.lower() in {
        ".mp4",
        ".mov",
        ".avi",
        ".mkv",
    }

    if not is_video:
        try:
            image = Image.open(uploaded)
            image.load()
            image = image.convert("RGB")
        except Exception as exc:  # noqa: BLE001 - show a clear UI error
            st.error(f"Could not decode this image: {exc}")
            st.stop()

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

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            st.info("No detections above the selected confidence threshold.")
        else:
            rows = []
            for box in boxes:
                class_id = int(box.cls.item())
                rows.append(
                    {
                        "Damage type": result.names[class_id],
                        "Confidence": round(float(box.conf.item()), 3),
                    }
                )
            st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        suffix = Path(uploaded.name).suffix or ".mp4"
        source_path: str | None = None
        capture = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as source:
                source.write(uploaded.getbuffer())
                source_path = source.name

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
else:
    st.info("Choose a trained checkpoint in the sidebar, then upload an image or video.")
