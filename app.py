"""Streamlit interface for the face mask detector."""
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import streamlit as st
from PIL import Image, ImageOps

from model import CLASS_NAMES, draw, inference

SAMPLES = sorted((Path(__file__).parent / "samples").glob("*.png"))
MAX_VIDEO_FRAMES = 300

st.set_page_config(page_title="Face Mask Detection", page_icon="😷", layout="wide")
st.title("Face Mask Detection")
st.write("Finds every face in an image and says whether it is **with a mask**, "
         "**without a mask**, or **wearing it incorrectly**.")

with st.sidebar:
    st.header("Settings")
    conf = st.slider("Minimum confidence", 0.10, 0.90, 0.48, 0.01,
                     help="Raise it to hide uncertain detections.")
    iou = st.slider("Overlap threshold (NMS)", 0.10, 0.90, 0.50, 0.05,
                    help="Lower it if one face gets several boxes.")
    st.caption("Model: YOLO11n fine-tuned on 3 classes. Predictions can be wrong, "
               "especially for incorrectly worn masks and very small faces.")


def show_result(image: Image.Image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    detections = inference(image, conf, iou)
    left, right = st.columns([3, 2])
    left.image(draw(image, detections), caption="Detections")
    with right:
        if not detections:
            st.info("No faces found. Try a lower minimum confidence.")
            return
        counts = Counter(d.label for d in detections)
        for col, name, title in zip(st.columns(3), CLASS_NAMES, ["With", "Without", "Incorrect"]):
            col.metric(title, counts.get(name, 0))
        st.dataframe(
            [{"Face": i, "Prediction": d.label, "Confidence": d.confidence}
             for i, d in enumerate(detections, 1)],
            hide_index=True,
            column_config={"Confidence": st.column_config.ProgressColumn(
                min_value=0.0, max_value=1.0, format="percent")},
        )


def process_video(uploaded):
    with tempfile.NamedTemporaryFile(suffix=Path(uploaded.name).suffix, delete=False) as f:
        f.write(uploaded.getbuffer())
    capture = cv2.VideoCapture(f.name)
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, -(-total // MAX_VIDEO_FRAMES))
        frame_view, progress = st.empty(), st.progress(0.0)
        index = shown = 0
        while capture.grab():
            if index % step == 0:
                ok, frame = capture.retrieve()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_view.image(draw(rgb, inference(rgb, conf, iou)))
                shown += 1
                progress.progress(min(1.0, (index + 1) / max(total, 1)))
            index += 1
        progress.empty()
        if shown:
            st.success(f"Processed {shown} of {index} frames.")
        else:
            st.error("This video could not be read. Try an MP4 file.")
    finally:
        capture.release()
        Path(f.name).unlink(missing_ok=True)


image_tab, camera_tab, video_tab, live_tab = st.tabs(
    ["Upload image", "Take a photo", "Upload video", "Live webcam"])

with image_tab:
    uploaded = st.file_uploader("Image", type=["jpg", "jpeg", "png", "webp"])
    sample = st.selectbox("Or try a sample", SAMPLES, index=None,
                          format_func=lambda p: p.stem, placeholder="Choose a sample")
    if uploaded or sample:
        show_result(Image.open(uploaded or sample))

with camera_tab:
    if st.toggle("Turn on camera"):
        photo = st.camera_input("Photo")
        if photo:
            show_result(Image.open(photo))

with video_tab:
    video = st.file_uploader("Video", type=["mp4", "avi", "mov"])
    if video and st.button("Detect in video", type="primary"):
        process_video(video)

with live_tab:
    st.write("Runs on every frame. It works best when the app runs on your own computer.")
    if st.toggle("Enable live webcam"):
        import av
        from streamlit_webrtc import webrtc_streamer

        def on_frame(frame):
            rgb = frame.to_ndarray(format="rgb24")
            result = draw(rgb, inference(rgb, conf, iou))
            return av.VideoFrame.from_ndarray(result, format="rgb24")

        webrtc_streamer(
            key="live", video_frame_callback=on_frame, async_processing=True,
            media_stream_constraints={"video": True, "audio": False},
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        )
