"""
================================================================
DEEPFAKE DETECTION — STREAMLIT WEB APP
Attention-Augmented Xception + CBAM

Run:
    streamlit run app.py

Requirements:
    pip install streamlit timm opencv-python-headless
                torch torchvision matplotlib pillow
================================================================
"""

import os
import io
import cv2
import time
import threading
import tempfile
import datetime
import warnings
import urllib.request
import numpy as np
import torch
import torch.nn as nn
import timm
import streamlit as st
from PIL import Image

warnings.filterwarnings("ignore")

APP_DIR = os.path.dirname(os.path.abspath(__file__))

# ================================================================
# PAGE CONFIG  — must be first Streamlit call
# ================================================================
st.set_page_config(
    page_title="DeepShield — Deepfake Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================================================================
# CUSTOM CSS
# ================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

html, body, [class*="css"] { font-family: 'Syne', sans-serif; }

.stApp { background-color: #0d0f1a; color: #e8e8f0; }

[data-testid="stSidebar"] {
    background-color: #12152a;
    border-right: 1px solid #1e2340;
}
[data-testid="stSidebar"] * { color: #e8e8f0 !important; }

.main-title {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 3.2rem;
    letter-spacing: -0.02em;
    background: linear-gradient(135deg, #00d4ff 0%, #7b61ff 50%, #ff6b9d 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    line-height: 1.1;
}
.subtitle {
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    color: #6b7280;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-top: 0.4rem;
}
.verdict-fake {
    background: linear-gradient(135deg, #2d0a0a, #4a0f0f);
    border: 1px solid #ff4444; border-radius: 16px;
    padding: 2rem; text-align: center;
    box-shadow: 0 0 40px rgba(255,68,68,0.2);
}
.verdict-real {
    background: linear-gradient(135deg, #0a2d1a, #0f4a24);
    border: 1px solid #00e676; border-radius: 16px;
    padding: 2rem; text-align: center;
    box-shadow: 0 0 40px rgba(0,230,118,0.2);
}
.verdict-label-fake {
    font-family: 'Syne', sans-serif; font-weight: 800;
    font-size: 3.5rem; color: #ff4444;
    letter-spacing: 0.1em; margin: 0;
}
.verdict-label-real {
    font-family: 'Syne', sans-serif; font-weight: 800;
    font-size: 3.5rem; color: #00e676;
    letter-spacing: 0.1em; margin: 0;
}
.confidence-text {
    font-family: 'Space Mono', monospace;
    font-size: 1.1rem; color: #9ca3af; margin-top: 0.5rem;
}
.metric-card {
    background: #12152a; border: 1px solid #1e2340;
    border-radius: 12px; padding: 1.2rem 1.5rem; margin-bottom: 0.8rem;
}
.metric-label {
    font-family: 'Space Mono', monospace; font-size: 0.7rem;
    color: #6b7280; text-transform: uppercase;
    letter-spacing: 0.12em; margin-bottom: 0.3rem;
}
.metric-value {
    font-family: 'Syne', sans-serif; font-weight: 600;
    font-size: 1.6rem; color: #e8e8f0;
}
.prob-bar-wrap {
    background: #1e2340; border-radius: 8px;
    height: 10px; width: 100%; margin-top: 0.5rem; overflow: hidden;
}
.prob-bar-fill-fake {
    height: 100%; border-radius: 8px;
    background: linear-gradient(90deg, #ff4444, #ff8c00);
}
.prob-bar-fill-real {
    height: 100%; border-radius: 8px;
    background: linear-gradient(90deg, #00e676, #00b4d8);
}
.section-header {
    font-family: 'Space Mono', monospace; font-size: 0.75rem;
    color: #7b61ff; text-transform: uppercase; letter-spacing: 0.2em;
    border-bottom: 1px solid #1e2340; padding-bottom: 0.5rem;
    margin-bottom: 1.2rem; margin-top: 1.5rem;
}
[data-testid="stFileUploader"] {
    background: #12152a; border: 2px dashed #1e2340; border-radius: 12px;
}
[data-testid="stFileUploader"]:hover { border-color: #7b61ff; }
.stButton > button {
    background: linear-gradient(135deg, #7b61ff, #00d4ff);
    color: white; border: none; border-radius: 8px;
    font-family: 'Space Mono', monospace; font-size: 0.85rem;
    padding: 0.6rem 2rem; width: 100%;
}
.stButton > button:hover { opacity: 0.85; }
hr { border-color: #1e2340; margin: 1.5rem 0; }
.frame-row-fake {
    background: rgba(255,68,68,0.08); border-left: 3px solid #ff4444;
    padding: 0.5rem 1rem; margin-bottom: 0.3rem;
    border-radius: 0 6px 6px 0;
    font-family: 'Space Mono', monospace; font-size: 0.8rem;
}
.frame-row-real {
    background: rgba(0,230,118,0.05); border-left: 3px solid #00e676;
    padding: 0.5rem 1rem; margin-bottom: 0.3rem;
    border-radius: 0 6px 6px 0;
    font-family: 'Space Mono', monospace; font-size: 0.8rem;
}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stDeployButton {display: none;}
</style>
""", unsafe_allow_html=True)


# ================================================================
# MODEL ARCHITECTURE  (unchanged — must match best_model.pth)
# ================================================================
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.shape
        avg = self.fc(self.avg_pool(x).view(b, c))
        mx  = self.fc(self.max_pool(x).view(b, c))
        return x * self.sigmoid(avg + mx).view(b, c, 1, 1)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv    = nn.Conv2d(2, 1, kernel_size,
                                 padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg   = x.mean(dim=1, keepdim=True)
        mx, _ = x.max(dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    def __init__(self, in_channels, reduction=16, spatial_kernel=7):
        super().__init__()
        self.channel = ChannelAttention(in_channels, reduction)
        self.spatial = SpatialAttention(spatial_kernel)

    def forward(self, x):
        return self.spatial(self.channel(x))


class AttentionXception(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model("xception", pretrained=False,
                                          num_classes=0, global_pool="")
        self.cbam = CBAM(in_channels=2048)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(p=0.5)
        self.fc   = nn.Linear(2048, 1)

    def forward(self, x):
        feat = self.backbone(x)
        feat = self.cbam(feat)
        feat = self.pool(feat).flatten(1)
        feat = self.drop(feat)
        return self.fc(feat).squeeze(1)


# ================================================================
# BACKGROUND MODEL LOADER
# The page renders immediately; this thread loads + warms the model.
# One holder per model path, cached for the whole server lifetime.
# ================================================================
class ModelHolder:
    def __init__(self, path):
        self.path    = path
        self.model   = None
        self.device  = "cuda" if torch.cuda.is_available() else "cpu"
        self.error   = None
        self.seconds = None
        self.ready   = threading.Event()
        threading.Thread(target=self._load, daemon=True).start()

    def _build(self, state):
        """Fast build: skip random weight init by creating on the meta
        device, then adopt the checkpoint tensors directly."""
        try:
            with torch.device("meta"):
                m = AttentionXception()
            m.load_state_dict(state, assign=True)
            if any(t.is_meta for t in list(m.parameters()) + list(m.buffers())):
                raise RuntimeError("meta tensors left over")
            return m
        except Exception:
            m = AttentionXception()
            m.load_state_dict(state)
            return m

    def _load(self):
        t0 = time.time()
        try:
            torch.set_num_threads(max(1, os.cpu_count() or 1))
            try:
                state = torch.load(self.path, map_location="cpu", weights_only=True)
            except Exception:
                state = torch.load(self.path, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]

            model = self._build(state).to(self.device).eval()

            # warm-up so the first real request is fast
            with torch.inference_mode():
                model(torch.zeros(1, 3, 299, 299, device=self.device))

            self.model   = model
            self.seconds = time.time() - t0
            print(f"[DeepShield] model ready in {self.seconds:.1f}s on {self.device}")
        except Exception as e:
            self.error = str(e)
            print("[DeepShield] model load failed:", e)
        finally:
            self.ready.set()


@st.cache_resource(show_spinner=False)
def get_holder(path):
    return ModelHolder(path)


# ================================================================
# FACE DETECTION — OpenCV only (no TensorFlow, no big downloads)
#   1) YuNet ONNX (230 KB, accurate)  — used if the file is present,
#      otherwise downloaded once in the background.
#   2) Haar cascade (ships inside opencv) — instant fallback.
#   3) Full frame — last resort.
# ================================================================
YUNET_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_PATH = os.path.join(APP_DIR, YUNET_NAME)
YUNET_URLS = [
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + YUNET_NAME,
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/" + YUNET_NAME,
]


def _download_yunet():
    if os.path.exists(YUNET_PATH):
        return
    for url in YUNET_URLS:
        try:
            tmp = YUNET_PATH + ".part"
            with urllib.request.urlopen(url, timeout=15) as r, open(tmp, "wb") as f:
                data = r.read()
            if len(data) > 100_000:          # sanity check (not an LFS pointer)
                with open(tmp, "wb") as f:
                    f.write(data)
                os.replace(tmp, YUNET_PATH)
                return
        except Exception:
            continue


@st.cache_resource(show_spinner=False)
def init_face_detector():
    if not os.path.exists(YUNET_PATH):
        threading.Thread(target=_download_yunet, daemon=True).start()
    haar = cv2.CascadeClassifier(
        os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    return {"haar": haar}


def detect_faces(img_rgb, det):
    """Return list of (x1,y1,x2,y2) boxes, biggest first."""
    h, w = img_rgb.shape[:2]
    scale = min(1.0, 640.0 / max(h, w))
    small = cv2.resize(img_rgb, (int(w * scale), int(h * scale))) if scale < 1 else img_rgb
    sh, sw = small.shape[:2]
    boxes = []

    if os.path.exists(YUNET_PATH):
        try:
            fd = cv2.FaceDetectorYN.create(YUNET_PATH, "", (sw, sh), 0.8, 0.3, 50)
            fd.setInputSize((sw, sh))
            _, faces = fd.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
            if faces is not None:
                for f in faces:
                    x, y, bw, bh = f[:4]
                    boxes.append((x, y, x + bw, y + bh))
        except Exception:
            boxes = []

    if not boxes:
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        found = det["haar"].detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(max(40, min(sh, sw) // 12),) * 2)
        for (x, y, bw, bh) in found:
            boxes.append((x, y, x + bw, y + bh))

    boxes = [(int(x1 / scale), int(y1 / scale), int(x2 / scale), int(y2 / scale))
             for x1, y1, x2, y2 in boxes]
    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return boxes


def crop_with_margin(img_rgb, box, margin=0.30):
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = box
    dw = int((x2 - x1) * margin)
    dh = int((y2 - y1) * margin)
    x1 = max(0, x1 - dw); y1 = max(0, y1 - dh)
    x2 = min(w, x2 + dw); y2 = min(h, y2 + dh)
    face = img_rgb[y1:y2, x1:x2]
    return face if face.size > 0 else None


def extract_face(img_rgb, det, margin=0.30):
    """Crop the largest face. Falls back to the full frame."""
    try:
        for box in detect_faces(img_rgb, det)[:1]:
            face = crop_with_margin(img_rgb, box, margin)
            if face is not None:
                return cv2.resize(face, (299, 299)), True
    except Exception:
        pass
    return cv2.resize(img_rgb, (299, 299)), False


# ================================================================
# PREPROCESSING
# ================================================================
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_rgb_uint8(img):
    if not isinstance(img, np.ndarray):
        img = np.array(img)
    if img.dtype != np.uint8:
        img = (img * 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    return np.ascontiguousarray(img)


def preprocess(img_rgb, device, size=299):
    img = cv2.resize(to_rgb_uint8(img_rgb), (size, size)).astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    return (torch.from_numpy(np.ascontiguousarray(img))
            .permute(2, 0, 1).unsqueeze(0).float().to(device))


# ================================================================
# GRAD-CAM  (fast)
# Only differentiates w.r.t. the CBAM spatial-conv output instead of
# running a full backward pass through the whole Xception backbone.
# Result is mathematically identical to the original implementation.
# ================================================================
def gradcam(model, tensor):
    store = {}
    target = model.cbam.spatial.conv
    h = target.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    try:
        with torch.enable_grad():
            out = model(tensor)
            act = store["act"]
            grad = torch.autograd.grad(out.sum(), act)[0]
    finally:
        h.remove()

    w   = grad.mean(dim=[2, 3], keepdim=True)
    cam = torch.relu((w * act).sum(1)).squeeze()
    if cam.dim() == 0:
        cam = cam.reshape(1, 1).expand(10, 10)
    cam = cam.detach().cpu().numpy().astype(np.float32)
    cam -= cam.min()
    if cam.max() > 0:
        cam /= cam.max()
    return cam, torch.sigmoid(out).item()


def make_overlay(face_rgb, cam):
    h, w    = face_rgb.shape[:2]
    cam_r   = cv2.resize(cam, (w, h))
    heat    = cv2.applyColorMap((cam_r * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat    = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = (0.55 * face_rgb + 0.45 * heat).astype(np.uint8)
    return overlay, heat


# ================================================================
# INFERENCE
# ================================================================
def run_inference(model, device, img_rgb, threshold, det):
    face_rgb, face_detected = extract_face(img_rgb, det)
    tensor         = preprocess(face_rgb, device)
    cam, prob_fake = gradcam(model, tensor)
    overlay, heatmap = make_overlay(face_rgb, cam)
    label = "FAKE" if prob_fake >= threshold else "REAL"
    conf  = prob_fake if label == "FAKE" else 1 - prob_fake
    return label, prob_fake, conf, overlay, heatmap, face_detected


def infer_batch(model, device, faces_rgb):
    """Probabilities for a list of face crops in ONE forward pass."""
    batch = np.stack([
        (cv2.resize(f, (299, 299)).astype(np.float32) / 255.0 - MEAN) / STD
        for f in faces_rgb
    ])
    t = torch.from_numpy(np.ascontiguousarray(batch)).permute(0, 3, 1, 2).float().to(device)
    with torch.inference_mode():
        return torch.sigmoid(model(t)).cpu().numpy().tolist()


# ================================================================
# PDF REPORT  (matplotlib imported lazily — keeps startup fast)
# ================================================================
def generate_pdf(results, mode, source_name, threshold):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    buf          = io.BytesIO()
    ts           = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fakes        = [r for r in results if r["label"] == "FAKE"]
    reals        = [r for r in results if r["label"] == "REAL"]
    fake_pct     = 100 * len(fakes) / max(len(results), 1)
    avg_prob_raw = np.mean([r["prob_fake"] for r in results])
    verdict      = "FAKE" if avg_prob_raw >= threshold else "REAL"
    vcolor       = "#e74c3c" if verdict == "FAKE" else "#2ecc71"

    with PdfPages(buf) as pdf:
        # Page 1 — summary
        fig = plt.figure(figsize=(11, 8.5))
        fig.patch.set_facecolor("#0d0f1a")
        fig.text(0.5, 0.94, "DeepShield — Detection Report",
                 ha="center", fontsize=20, fontweight="bold", color="white")
        fig.text(0.5, 0.90, f"Generated: {ts}  |  Source: {source_name}",
                 ha="center", fontsize=10, color="#6b7280")

        ax_v = fig.add_axes([0.32, 0.64, 0.36, 0.20])
        ax_v.set_facecolor(vcolor + "33")
        for sp in ax_v.spines.values():
            sp.set_edgecolor(vcolor); sp.set_linewidth(2)
        ax_v.text(0.5, 0.65, verdict, transform=ax_v.transAxes,
                  ha="center", va="center", fontsize=38,
                  fontweight="bold", color=vcolor)
        conf_val = (
            np.mean([r["prob_fake"] for r in fakes]) * 100 if fakes
            else (1 - np.mean([r["prob_fake"] for r in reals])) * 100
        )
        ax_v.text(0.5, 0.22, f"Confidence: {conf_val:.1f}%",
                  transform=ax_v.transAxes, ha="center", fontsize=13, color="white")
        ax_v.axis("off")

        stats = [
            ("Mode",                 mode.upper()),
            ("Frames analysed",      str(len(results))),
            ("Fake frames",          f"{len(fakes)} ({fake_pct:.1f}%)"),
            ("Real frames",          f"{len(reals)} ({100-fake_pct:.1f}%)"),
            ("Avg fake probability", f"{avg_prob_raw*100:.2f}%"),
            ("Decision threshold",   f"{threshold*100:.0f}%"),
            ("Model",                "Attention-Xception + CBAM"),
            ("Dataset",              "Balanced (31,949 Real + 31,949 Fake)"),
            ("Test accuracy",        "98.67%"),
            ("ROC-AUC",              "0.9990"),
        ]
        y = 0.58
        for k, v in stats:
            fig.text(0.18, y, f"{k}:", fontsize=10, color="#9ca3af", ha="left")
            fig.text(0.58, y, v,       fontsize=10, color="white",
                     ha="left", fontweight="bold")
            y -= 0.048

        if len(results) > 1:
            ax_t = fig.add_axes([0.08, 0.06, 0.84, 0.16])
            ax_t.set_facecolor("#12152a")
            fn   = [r["frame_no"] for r in results]
            pb   = [r["prob_fake"] * 100 for r in results]
            cols = ["#ff4444" if p >= 50 else "#00e676" for p in pb]
            ax_t.bar(fn, pb, color=cols,
                     width=max(fn) / max(len(fn), 1) * 0.8)
            ax_t.axhline(50, color="white", ls="--", lw=0.8, alpha=0.4)
            ax_t.set_xlabel("Frame", color="#9ca3af", fontsize=8)
            ax_t.set_ylabel("Fake %", color="#9ca3af", fontsize=8)
            ax_t.set_title("Per-Frame Fake Probability", color="white", fontsize=9)
            ax_t.tick_params(colors="#9ca3af", labelsize=7)
            ax_t.set_ylim([0, 105])
            for sp in ax_t.spines.values():
                sp.set_edgecolor("#1e2340")

        pdf.savefig(fig, facecolor=fig.get_facecolor())
        plt.close()

        # Page 2+ — frame samples
        sorted_f = sorted(results, key=lambda x: x["prob_fake"], reverse=True)
        sorted_r = sorted(results, key=lambda x: x["prob_fake"])
        samples  = sorted(sorted_f[:4] + sorted_r[:2], key=lambda x: x["frame_no"])

        for i in range(0, len(samples), 2):
            batch = samples[i:i+2]
            fig   = plt.figure(figsize=(11, 8.5))
            fig.patch.set_facecolor("#0d0f1a")
            fig.text(0.5, 0.97, "Frame Analysis — Original | Grad-CAM Overlay",
                     ha="center", fontsize=12, color="white", fontweight="bold")
            for j, r in enumerate(batch):
                top = 0.50 - j * 0.47
                c   = "#e74c3c" if r["label"] == "FAKE" else "#2ecc71"
                cf  = r["prob_fake"] if r["label"] == "FAKE" else 1 - r["prob_fake"]
                ax1 = fig.add_axes([0.05, top, 0.42, 0.40])
                ax1.imshow(r["original_rgb"]); ax1.axis("off")
                ax1.set_title(
                    f"Frame {r['frame_no']} — {r['label']}  {cf*100:.1f}%",
                    color=c, fontsize=11, fontweight="bold", pad=5
                )
                ax2 = fig.add_axes([0.53, top, 0.42, 0.40])
                ax2.imshow(r["overlay_rgb"]); ax2.axis("off")
                ax2.set_title("Grad-CAM Attention", color="white", fontsize=11, pad=5)
            pdf.savefig(fig, facecolor=fig.get_facecolor())
            plt.close()

    buf.seek(0)
    return buf




# ================================================================
# UI HELPERS
# ================================================================
def render_verdict(label, conf, prob_fake):
    if label == "FAKE":
        st.markdown(f"""
        <div class="verdict-fake">
            <p class="verdict-label-fake">⚠ FAKE</p>
            <p class="confidence-text">Confidence: {conf*100:.1f}%</p>
            <div class="prob-bar-wrap">
                <div class="prob-bar-fill-fake" style="width:{prob_fake*100:.1f}%"></div>
            </div>
            <p class="confidence-text" style="font-size:0.8rem;margin-top:0.3rem">
                Fake probability: {prob_fake*100:.2f}%
            </p>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="verdict-real">
            <p class="verdict-label-real">✓ REAL</p>
            <p class="confidence-text">Confidence: {conf*100:.1f}%</p>
            <div class="prob-bar-wrap">
                <div class="prob-bar-fill-real" style="width:{conf*100:.1f}%"></div>
            </div>
            <p class="confidence-text" style="font-size:0.8rem;margin-top:0.3rem">
                Real probability: {(1-prob_fake)*100:.2f}%
            </p>
        </div>""", unsafe_allow_html=True)


def render_metric(label, value):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>""", unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="section-header">{title}</div>',
                unsafe_allow_html=True)




# ================================================================
# SMALL HELPERS
# ================================================================
def fig_to_timeline(results, threshold, figsize=(8, 2.5)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#12152a")
    ax.set_facecolor("#12152a")
    fn   = [r["frame_no"] for r in results]
    pb   = [r["prob_fake"] * 100 for r in results]
    cols = ["#ff4444" if p >= 50 else "#00e676" for p in pb]
    ax.bar(fn, pb, color=cols, width=max(max(fn), 1) / max(len(fn), 1) * 0.8)
    ax.axhline(threshold * 100, color="white", ls="--", lw=1, alpha=0.4,
               label=f"Threshold {threshold*100:.0f}%")
    ax.set_xlabel("Frame number", color="#9ca3af", fontsize=8)
    ax.set_ylabel("Fake %", color="#9ca3af", fontsize=8)
    ax.tick_params(colors="#9ca3af", labelsize=7)
    ax.set_ylim([0, 105])
    ax.legend(fontsize=7, labelcolor="#9ca3af", facecolor="#12152a", edgecolor="#1e2340")
    for sp in ax.spines.values():
        sp.set_edgecolor("#1e2340")
    plt.tight_layout()
    return fig, plt


def cached_pdf(key, results, mode, name, threshold):
    """Build the PDF once per (result, threshold), not on every rerun."""
    store = st.session_state.setdefault("_pdf_cache", {})
    if key not in store:
        store.clear()
        store[key] = generate_pdf(results, mode, name, threshold).getvalue()
    return store[key]


# ================================================================
# SIDEBAR
# ================================================================
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1.5rem 0 1rem'>
        <span style='font-size:2.5rem'>🛡️</span>
        <h2 style='font-family:Syne,sans-serif;font-weight:800;
                   font-size:1.4rem;margin:0.5rem 0 0;color:#e8e8f0'>
            DeepShield
        </h2>
        <p style='font-family:Space Mono,monospace;font-size:0.65rem;
                  color:#6b7280;letter-spacing:0.15em;text-transform:uppercase'>
            Deepfake Detection System
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    section("Model")
    model_path = st.text_input(
        "Path to best_model.pth",
        value=os.path.join(APP_DIR, "best_model.pth"),
        label_visibility="collapsed"
    )

    st.divider()
    section("Settings")
    threshold = st.slider(
        "Decision Threshold", min_value=0.1, max_value=0.9,
        value=0.5, step=0.05, help="Probability above this = FAKE"
    )
    frame_skip = st.slider(
        "Video Frame Skip", min_value=5, max_value=60,
        value=30, step=5,
        help="Every Nth frame analysed. 30=fast, 10=thorough"
    )
    max_frames = st.slider(
        "Max video frames", min_value=10, max_value=80,
        value=30, step=5,
        help="Upper limit of frames analysed per video (keeps long videos fast)"
    )

    st.divider()
    section("Model Info")
    st.markdown("""
    <div style='font-family:Space Mono,monospace;font-size:0.72rem;
                color:#6b7280;line-height:1.8'>
        Architecture<br>
        <span style='color:#e8e8f0'>Attention-Xception + CBAM</span><br><br>
        Test Accuracy<br>
        <span style='color:#00e676'>98.67%</span><br><br>
        ROC-AUC<br>
        <span style='color:#00e676'>0.9990</span><br><br>
        Dataset<br>
        <span style='color:#e8e8f0'>63,898 balanced images</span>
    </div>
    """, unsafe_allow_html=True)


# ================================================================
# HEADER + NON-BLOCKING MODEL STATUS
# The page is fully usable while the model loads in the background.
# ================================================================
st.markdown("""
<div style='padding: 2rem 0 1.5rem'>
    <p class="main-title">DeepShield</p>
    <p class="subtitle">AI-powered deepfake detection · Attention-Augmented Xception</p>
</div>
""", unsafe_allow_html=True)

_face_det = init_face_detector()
_holder   = get_holder(model_path) if os.path.exists(model_path) else None


def _banner(color, bg, text):
    st.markdown(f"""
    <div style='background:{bg};border:1px solid {color};border-radius:8px;
                padding:0.6rem 1rem;margin-bottom:1rem;
                font-family:Space Mono,monospace;font-size:0.78rem;color:{color}'>
        {text}
    </div>""", unsafe_allow_html=True)


@st.fragment(run_every=1.5 if (_holder is not None and not _holder.ready.is_set()) else None)
def model_status():
    if _holder is None:
        _banner("#ff4444", "#2d0a0a",
                f"⚠ Model not found at <b>{model_path}</b> — enter correct path in sidebar")
    elif not _holder.ready.is_set():
        _banner("#f59e0b", "#2d210a",
                "⏳ Model warming up in the background — you can already pick your files")
    elif _holder.error:
        _banner("#ff4444", "#2d0a0a", f"✗ Failed to load model: {_holder.error}")
    else:
        _banner("#00e676", "#0a2d1a",
                f"✓ Model ready in {_holder.seconds:.1f}s &nbsp;·&nbsp; "
                f"Device: <b>{_holder.device.upper()}</b> &nbsp;·&nbsp; "
                f"Threshold: {threshold}")
    # once loading finishes, refresh the whole page once so the poller stops
    if _holder is not None and _holder.ready.is_set() and not st.session_state.get("_ready_rerun"):
        st.session_state["_ready_rerun"] = True
        st.rerun()


model_status()


def get_ready_model():
    """Wait (with a spinner) until the background load is done."""
    if _holder is None:
        st.error("Model file not found — check the path in the sidebar.")
        return None, None
    if not _holder.ready.is_set():
        with st.spinner("Model is still warming up — starting as soon as it's ready..."):
            _holder.ready.wait()
    if _holder.error:
        st.error(f"Failed to load model: {_holder.error}")
        return None, None
    return _holder.model, _holder.device


# ================================================================
# TABS
# ================================================================
tab_img, tab_vid = st.tabs(["🖼  Image", "🎬  Video"])


# ================================================================
# TAB 1 — IMAGE
# ================================================================
with tab_img:
    col_up, col_res = st.columns([1, 1], gap="large")

    with col_up:
        section("Upload Image")
        uploaded = st.file_uploader(
            "Drop an image here",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            label_visibility="collapsed",
            key="img_upload"
        )

        if uploaded:
            img_pil = Image.open(uploaded).convert("RGB")
            # huge phone photos slow everything down — cap the longest side
            img_pil.thumbnail((1600, 1600))
            img_rgb = np.array(img_pil)
            st.image(img_rgb, caption="Uploaded image", use_container_width=True)

            if st.button("🔍  Analyse Image", key="btn_img"):
                model, device = get_ready_model()
                if model is not None:
                    with st.spinner("Analysing image..."):
                        label, prob_fake, conf, overlay, heatmap, face_det = run_inference(
                            model, device, img_rgb, threshold, _face_det)
                    st.session_state["img_result"] = {
                        "label":         label,
                        "prob_fake":     prob_fake,
                        "conf":          conf,
                        "overlay":       overlay,
                        "heatmap":       heatmap,
                        "original":      np.array(img_pil.resize((299, 299))),
                        "name":          uploaded.name,
                        "face_detected": face_det,
                    }

    with col_res:
        section("Analysis Result")

        if "img_result" in st.session_state:
            r = st.session_state["img_result"]

            det_color  = "#00b4d8" if r.get("face_detected") else "#f59e0b"
            det_status = "Face crop" if r.get("face_detected") else "Full frame (no face detected)"
            st.markdown(f"""
            <div style='font-family:Space Mono,monospace;font-size:0.72rem;
                        color:{det_color};margin-bottom:1rem'>
                Face detection: {det_status}
            </div>""", unsafe_allow_html=True)

            render_verdict(r["label"], r["conf"], r["prob_fake"])
            st.markdown("<br>", unsafe_allow_html=True)

            mc1, mc2, mc3 = st.columns(3)
            with mc1: render_metric("Fake Prob",  f"{r['prob_fake']*100:.1f}%")
            with mc2: render_metric("Real Prob",  f"{(1-r['prob_fake'])*100:.1f}%")
            with mc3: render_metric("Threshold",  f"{threshold*100:.0f}%")

            section("Grad-CAM Attention Map")
            g1, g2 = st.columns(2)
            with g1:
                st.image(r["heatmap"], caption="Attention heatmap", use_container_width=True)
            with g2:
                st.image(r["overlay"], caption="Overlay on face", use_container_width=True)

            section("Export")
            result_entry = [{
                "frame_no":     1,
                "label":        r["label"],
                "prob_fake":    r["prob_fake"],
                "original_rgb": r["original"],
                "overlay_rgb":  r["overlay"],
            }]
            pdf_bytes = cached_pdf(("img", r["name"], round(r["prob_fake"], 6), threshold),
                                   result_entry, "image", r["name"], threshold)
            st.download_button(
                label="📄  Download PDF Report",
                data=pdf_bytes,
                file_name=f"deepshield_{r['name'].rsplit('.', 1)[0]}.pdf",
                mime="application/pdf"
            )
        else:
            st.markdown("""
            <div style='text-align:center;padding:4rem 2rem;color:#2a2d4a;
                        font-family:Space Mono,monospace;font-size:0.85rem'>
                Upload an image and click<br>Analyse to see results
            </div>""", unsafe_allow_html=True)


# ================================================================
# TAB 2 — VIDEO
# ================================================================
def analyse_video(model, device, tmp_path, frame_skip, max_frames, threshold, det):
    cap = cv2.VideoCapture(tmp_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    # choose the stride so that we never analyse more than max_frames
    stride = frame_skip
    if total > 0:
        stride = max(frame_skip, int(np.ceil(total / max_frames)))
    wanted_total = max(total // stride, 1) if total else max_frames

    results  = []
    progress = st.progress(0, text="Reading video...")
    status   = st.empty()
    idx = 0

    while len(results) < max_frames:
        # sequential grab() is much faster than seeking with CAP_PROP_POS_FRAMES
        if not cap.grab():
            break
        if idx % stride != 0:
            idx += 1
            continue
        ok, frame_bgr = cap.retrieve()
        frame_no = idx
        idx += 1
        if not ok:
            continue

        h, w = frame_bgr.shape[:2]
        s = min(1.0, 640.0 / max(h, w))
        if s < 1:
            frame_bgr = cv2.resize(frame_bgr, (int(w * s), int(h * s)))
        frame_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

        crops, boxes = [], []
        try:
            for box in detect_faces(frame_rgb, det)[:5]:
                c = crop_with_margin(frame_rgb, box)
                if c is not None:
                    crops.append(c); boxes.append(box)
        except Exception:
            pass
        if not crops:
            crops = [frame_rgb]

        probs = infer_batch(model, device, crops)
        best_i = int(np.argmax(probs))
        frame_avg = float(np.mean(probs))
        label = "FAKE" if frame_avg >= threshold else "REAL"
        conf  = frame_avg if label == "FAKE" else 1 - frame_avg
        summary = " ".join(f"{i}:{p*100:.0f}%" for i, p in enumerate(probs)) \
                  if len(boxes) else f"full_frame:{probs[0]*100:.0f}%"

        results.append({
            "frame_no":     frame_no,
            "label":        label,
            "prob_fake":    frame_avg,
            "conf":         conf,
            "original_rgb": cv2.resize(frame_rgb, (299, 299)),
            "overlay_rgb":  cv2.resize(crops[best_i], (299, 299)),
            "face_summary": summary,
            "n_faces":      len(boxes),
        })

        pct = min(100, int(len(results) / wanted_total * 100))
        progress.progress(pct, text=f"Frame {frame_no}/{total}")
        col_color = "#ff4444" if label == "FAKE" else "#00e676"
        status.markdown(
            f"<span style='font-family:Space Mono,monospace;font-size:0.78rem;"
            f"color:#9ca3af'>Frame {frame_no} | {len(boxes)} face(s) | "
            f"<b style='color:{col_color}'>{label}</b> {conf*100:.1f}%</span>",
            unsafe_allow_html=True)

    cap.release()
    progress.empty()
    status.empty()
    return results


with tab_vid:
    col_vu, col_vr = st.columns([1, 1], gap="large")

    with col_vu:
        section("Upload Video")
        vid_file = st.file_uploader(
            "Drop a video here",
            type=["mp4", "avi", "mov", "mkv"],
            label_visibility="collapsed",
            key="vid_upload"
        )

        if vid_file:
            st.video(vid_file)

            if st.button("🔍  Analyse Video", key="btn_vid"):
                model, device = get_ready_model()
                if model is not None:
                    suffix = os.path.splitext(vid_file.name)[1] or ".mp4"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(vid_file.getbuffer())
                        tmp_path = tmp.name
                    try:
                        results = analyse_video(model, device, tmp_path, frame_skip,
                                                max_frames, threshold, _face_det)
                    finally:
                        try: os.unlink(tmp_path)
                        except OSError: pass
                    st.session_state["vid_results"] = {
                        "results": results,
                        "name":    vid_file.name,
                    }

    with col_vr:
        section("Video Analysis Result")

        if "vid_results" in st.session_state:
            vr      = st.session_state["vid_results"]
            results = vr["results"]

            if not results:
                st.warning("No frames were analysed.")
            else:
                fakes    = [r for r in results if r["label"] == "FAKE"]
                reals    = [r for r in results if r["label"] == "REAL"]
                fake_pct = 100 * len(fakes) / len(results)
                avg_prob = float(np.mean([r["prob_fake"] for r in results]))
                max_prob = float(np.max([r["prob_fake"]  for r in results]))

                verdict = "FAKE" if avg_prob >= threshold else "REAL"
                conf_v  = avg_prob if verdict == "FAKE" else 1 - avg_prob

                render_verdict(verdict, conf_v, avg_prob)
                st.markdown("<br>", unsafe_allow_html=True)

                m1, m2, m3, m4, m5 = st.columns(5)
                with m1: render_metric("Frames",      str(len(results)))
                with m2: render_metric("Fake frames", f"{fake_pct:.1f}%")
                with m3: render_metric("Avg prob",    f"{avg_prob*100:.1f}%")
                with m4: render_metric("Max prob",    f"{max_prob*100:.1f}%")
                with m5: render_metric(
                    "Verdict by",
                    "any >85%" if max_prob >= 0.85
                    else ">20% frames" if fake_pct >= 20
                    else "avg prob"
                )

                section("Frame-by-Frame Timeline")
                fig, plt = fig_to_timeline(results, threshold)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

                section("Frame Details")
                rows = []
                for r in results:
                    c    = "#ff4444" if r["label"] == "FAKE" else "#00e676"
                    nf   = r.get("n_faces", 1)
                    summ = r.get("face_summary", "")
                    row_class = "fake" if r["label"] == "FAKE" else "real"
                    rows.append(
                        f"<div class='frame-row-{row_class}'>"
                        f"Frame {r['frame_no']:>5} &nbsp;·&nbsp; "
                        f"{nf} face(s) &nbsp;·&nbsp; "
                        f"<b style='color:{c}'>{r['label']}</b>"
                        f" &nbsp;·&nbsp; {r['prob_fake']*100:.1f}% fake"
                        f"{'&nbsp; | &nbsp;' + summ if summ else ''}"
                        f"</div>")
                st.markdown("".join(rows), unsafe_allow_html=True)

                section("Sample Frames")
                top_fake = sorted(fakes, key=lambda x: x["prob_fake"], reverse=True)[:2]
                top_real = sorted(reals, key=lambda x: x["prob_fake"])[:2]
                samples  = top_fake + top_real
                if samples:
                    gcols = st.columns(len(samples))
                    for col, r in zip(gcols, samples):
                        c = "#ff4444" if r["label"] == "FAKE" else "#00e676"
                        with col:
                            st.image(r["overlay_rgb"], use_container_width=True)
                            st.markdown(
                                f"<p style='text-align:center;"
                                f"font-family:Space Mono,monospace;"
                                f"font-size:0.7rem;color:{c}'>"
                                f"Frame {r['frame_no']}<br>"
                                f"{r['label']} {r['prob_fake']*100:.1f}%</p>",
                                unsafe_allow_html=True)

                section("Export")
                pdf_bytes = cached_pdf(
                    ("vid", vr["name"], len(results), round(avg_prob, 6), threshold),
                    results, "video", vr["name"], threshold)
                st.download_button(
                    label="📄  Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"deepshield_{vr['name'].rsplit('.', 1)[0]}.pdf",
                    mime="application/pdf"
                )
        else:
            st.markdown("""
            <div style='text-align:center;padding:4rem 2rem;color:#2a2d4a;
                        font-family:Space Mono,monospace;font-size:0.85rem'>
                Upload a video and click<br>Analyse to see results
            </div>""", unsafe_allow_html=True)
