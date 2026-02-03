from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

import numpy as np
import cv2
from ultralytics import YOLO
import io
import os
import json
import base64
from PIL import Image

import torch
import segmentation_models_pytorch as smp
from torch.cuda.amp import autocast

# =============================
# App + CORS
# =============================
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten later in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================
# CONFIG
# =============================
MODEL_PATH = os.path.join("model", "best.pt")
SEG_MODEL_PATH = os.path.join("model", "segmentation.pt")

# ✅ MUST MATCH TRAINING ORDER EXACTLY
ALLOWED_CLASSES = [6, 5, 2, 1, 3, 7, 13, 8, 16, 4, 20, 9, 15, 25, 17]

# YOLO idx -> ARCADE ID (string)
YOLO_TO_ARCADE = {i: str(cid) for i, cid in enumerate(ALLOWED_CLASSES)}

# YOLO inference settings
CONF_THR = 0.10
IMGSZ = 896
MASK_IOU_THR = 0.55
MIN_MASK_PIXELS = 20

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =============================
# Load YOLO model (once)
# =============================
assert os.path.exists(MODEL_PATH), f"Model not found: {MODEL_PATH}"
model = YOLO(MODEL_PATH)

# =============================
# Load Segmentation Model (once)
# =============================
print(f"Loading segmentation model from {SEG_MODEL_PATH}...")
seg_model = smp.UnetPlusPlus(
    encoder_name="timm-efficientnet-b3",
    encoder_weights="imagenet",
    in_channels=3,
    classes=1,
    activation=None
).to(DEVICE)

if os.path.exists(SEG_MODEL_PATH):
    seg_model.load_state_dict(torch.load(SEG_MODEL_PATH, map_location=DEVICE))
    seg_model.eval()
    print("Segmentation model loaded.")
else:
    print(f"Warning: Segmentation model not found at {SEG_MODEL_PATH}")
    seg_model = None

# =============================
# Load vessel info (✅ FIXED PATH)
# =============================
VESSEL_INFO_PATH = "vessel_info.json"
if os.path.exists(VESSEL_INFO_PATH):
    with open(VESSEL_INFO_PATH, "r", encoding="utf-8") as f:
        VESSEL_INFO = json.load(f)
else:
    VESSEL_INFO = {}
    print(f"Warning: vessel_info.json not found at {VESSEL_INFO_PATH}")

def get_vessel_info(arcade_id_str: str):
    info = VESSEL_INFO.get(arcade_id_str)
    if info:
        return (
            info.get("name", f"ID {arcade_id_str}"),
            info.get("description", "No description available."),
            info.get("significance", "-"),
        )
    return (f"Unknown (ID {arcade_id_str})", "No description available.", "-")

# =============================
# Paper-exact preprocessing for YOLO
# =============================
def preprocess_xca_paper(img_gray: np.ndarray) -> np.ndarray:
    """
    ARCADE paper preprocessing:
    1) invert
    2) white tophat (50x50) on inverted
    3) subtract tophat from original
    4) clip negatives
    5) CLAHE (2.0, 8x8)
    """
    img_not = cv2.bitwise_not(img_gray)
    kernel = np.ones((50, 50), np.uint8)
    tophat = cv2.morphologyEx(img_not, cv2.MORPH_TOPHAT, kernel)

    raw_minus = img_gray.astype(np.int32) - tophat.astype(np.int32)
    raw_minus = np.maximum(raw_minus, 0).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(raw_minus)
    return enhanced

# =============================
# Segmentation Helpers (Notebook-style)
# =============================
def normalize_img_u8(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, (1, 99))
    img = np.clip(img, lo, hi)
    img = (img - img.min()) / (img.max() - img.min() + 1e-6)
    return (img * 255).astype(np.uint8)

def postprocess_seg(prob: np.ndarray, thr=0.4, closing_k=5, min_area=150) -> np.ndarray:
    from skimage.measure import label, regionprops

    m = (prob > thr).astype(np.uint8)

    if closing_k > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (closing_k, closing_k))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)

    lab = label(m)
    if lab.max() == 0:
        return m

    out = np.zeros_like(m)
    for r in regionprops(lab):
        if r.area >= min_area:
            out[lab == r.label] = 1

    # keep component containing max-prob pixel
    yy, xx = np.unravel_index(np.argmax(prob), prob.shape)
    lab2 = label(out)
    if lab2.max() > 0 and lab2[yy, xx] != 0:
        out = (lab2 == lab2[yy, xx]).astype(np.uint8)

    return out

def overlay_seg_mask_on_gray(img_u8: np.ndarray, mask01: np.ndarray, alpha=0.45) -> np.ndarray:
    """
    Returns RGB uint8 image (like your notebook)
    """
    base = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2RGB).astype(np.float32)
    color = np.zeros_like(base)
    color[..., 1] = 255.0  # green
    m = mask01.astype(bool)
    base[m] = (1 - alpha) * base[m] + alpha * color[m]
    return base.clip(0, 255).astype(np.uint8)

def png_base64_from_array(arr: np.ndarray) -> str:
    """
    arr:
      - HxW uint8 grayscale
      - HxWx3 uint8 (BGR or RGB both OK for PNG encoding)
    returns: base64 png str (no data:image prefix)
    """
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise ValueError("Failed to encode PNG")
    return base64.b64encode(buf.tobytes()).decode("utf-8")

# =============================
# YOLO Mask helpers
# =============================
def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / (union + 1e-9))

PALETTE = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255),
    (255, 255, 0), (255, 0, 255), (0, 255, 255),
    (200, 200, 0), (200, 0, 200), (0, 200, 200),
    (255, 128, 0), (128, 0, 255), (0, 128, 255),
    (128, 255, 0), (255, 0, 128), (0, 255, 128),
]

def overlay_prediction(pre_bgr: np.ndarray, result):
    overlay = pre_bgr.copy()
    H, W = overlay.shape[:2]

    if result.masks is None or result.boxes is None:
        return overlay, []

    masks = result.masks.data.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    scores = result.boxes.conf.cpu().numpy()

    # Resize masks -> (H,W) + binarize
    bin_masks = []
    for m in masks:
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        bin_masks.append(m > 0.5)

    order = np.argsort(-scores)

    # 1) mask-NMS per YOLO class
    keep = []
    for idx in order:
        cls_idx = classes[idx]
        m = bin_masks[idx]

        if scores[idx] < CONF_THR:
            continue
        if m.sum() < MIN_MASK_PIXELS:
            continue

        suppressed = False
        for k in keep:
            if classes[k] == cls_idx and mask_iou(m, bin_masks[k]) > MASK_IOU_THR:
                suppressed = True
                break

        if not suppressed:
            keep.append(idx)

    if len(keep) == 0:
        return overlay, []

    # 2) dedup by ARCADE ID (keep best confidence)
    best_by_arcade = {}
    for idx in keep:
        yolo_cls = int(classes[idx])
        score = float(scores[idx])
        arcade_id = YOLO_TO_ARCADE.get(yolo_cls, str(yolo_cls))

        if (arcade_id not in best_by_arcade) or (score > best_by_arcade[arcade_id]["confidence"]):
            best_by_arcade[arcade_id] = {
                "idx": idx,
                "yolo_class": yolo_cls,
                "arcade_id": arcade_id,
                "confidence": score
            }

    final = list(best_by_arcade.values())
    final.sort(key=lambda x: x["confidence"], reverse=True)

    preds_json = []

    for rank, item in enumerate(final):
        idx = item["idx"]
        yolo_cls = item["yolo_class"]
        arcade_id = item["arcade_id"]
        score = item["confidence"]
        mask = bin_masks[idx]

        color_bgr = PALETTE[yolo_cls % len(PALETTE)]

        overlay[mask] = (0.65*np.array(color_bgr) + 0.35*overlay[mask]).astype(np.uint8)

        ys, xs = np.where(mask)
        if len(xs) > 0:
            cx, cy = int(xs.mean()), int(ys.mean())
            tx = cx + (rank % 4) * 18
            ty = cy + (rank // 4) * 18

            cv2.putText(overlay, arcade_id, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(overlay, arcade_id, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 1, cv2.LINE_AA)

        rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
        hex_color = "#{:02x}{:02x}{:02x}".format(*rgb)

        name, desc, sig = get_vessel_info(arcade_id)

        preds_json.append({
            "yolo_class": int(yolo_cls),
            "arcade_id": arcade_id,
            "name": name,
            "confidence": float(score),
            "color": hex_color,
            "description": desc,
            "significance": sig
        })

    return overlay, preds_json

# =============================
# API Endpoint
# =============================
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
    img_rgb = np.array(pil_img)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    # original grayscale (for segmentation)
    img_gray_orig = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1) YOLO preprocessing
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    pre = preprocess_xca_paper(gray)
    pre_bgr = cv2.cvtColor(pre, cv2.COLOR_GRAY2BGR)

    # 2) YOLO inference
    results = model.predict(
        source=pre_bgr,
        conf=CONF_THR,
        imgsz=IMGSZ,
        verbose=False
    )
    res0 = results[0]

    # 3) YOLO overlay + predictions
    overlay_bgr, preds_json = overlay_prediction(pre_bgr, res0)

    # encode YOLO overlay as base64 PNG (RGB for PIL)
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
    out_pil = Image.fromarray(overlay_rgb)
    buf = io.BytesIO()
    out_pil.save(buf, format="PNG")
    yolo_overlay_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    # 4) Segmentation visualization pack (notebook-style)
    seg_vis = None
    if seg_model is not None:
        THR = 0.40
        INFER_SIZE = 512
        CLOSING_K = 5
        MIN_COMPONENT_AREA = 150

        seg_norm = normalize_img_u8(img_gray_orig)
        seg_img = cv2.resize(seg_norm, (INFER_SIZE, INFER_SIZE), interpolation=cv2.INTER_LINEAR)

        seg_in = np.stack([seg_img, seg_img, seg_img], axis=-1)
        seg_tensor = torch.from_numpy(seg_in).permute(2, 0, 1).float() / 255.0
        seg_tensor = seg_tensor.unsqueeze(0).to(DEVICE)

        with torch.no_grad(), autocast(enabled=(DEVICE == "cuda")):
            logits = seg_model(seg_tensor)
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()

        prob_vis = (prob * 255).clip(0, 255).astype(np.uint8)
        raw = ((prob > THR).astype(np.uint8) * 255)
        post01 = postprocess_seg(prob, thr=THR, closing_k=CLOSING_K, min_area=MIN_COMPONENT_AREA).astype(np.uint8)
        post = (post01 * 255)

        overlay_rgb2 = overlay_seg_mask_on_gray(seg_img, post01, alpha=0.45)  # RGB
        overlay_bgr2 = cv2.cvtColor(overlay_rgb2, cv2.COLOR_RGB2BGR)

        seg_vis = {
            "thr": THR,
            "input_png_base64": png_base64_from_array(seg_img),
            "prob_png_base64": png_base64_from_array(prob_vis),
            "raw_png_base64": png_base64_from_array(raw),
            "post_png_base64": png_base64_from_array(post),
            "overlay_png_base64": png_base64_from_array(overlay_bgr2),
        }

    return JSONResponse({
        "predictions": preds_json,
        "overlay_png_base64": yolo_overlay_b64,
        "segmentation": seg_vis
    })
