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
# CONFIG (keep consistent)
# =============================
MODEL_PATH = os.path.join("model", "best.pt")

# ✅ IMPORTANT: MUST MATCH TRAINING ORDER EXACTLY
# Your training order:
ALLOWED_CLASSES = [6, 5, 2, 1, 3, 7, 13, 8, 16, 4, 20, 9, 15, 25, 17]

# YOLO idx -> ARCADE ID (string)
YOLO_TO_ARCADE = {i: str(cid) for i, cid in enumerate(ALLOWED_CLASSES)}

# Inference settings
CONF_THR = 0.10   # show only >=40% confidence
IMGSZ = 896
MASK_IOU_THR = 0.55  # mask NMS threshold
MIN_MASK_PIXELS = 20 # ignore tiny fragments

# =============================
# Load model (once)
# =============================
assert os.path.exists(MODEL_PATH), f"Model not found: {MODEL_PATH}"
model = YOLO(MODEL_PATH)

# =============================
# Load vessel info
# =============================
VESSEL_INFO_PATH = "vessel_info.json"
if os.path.exists(VESSEL_INFO_PATH):
    with open(VESSEL_INFO_PATH, "r", encoding="utf-8") as f:
        VESSEL_INFO = json.load(f)
else:
    VESSEL_INFO = {}

def get_vessel_info(arcade_id_str: str):
    """
    Returns (name, description, significance) with safe fallbacks.
    """
    info = VESSEL_INFO.get(arcade_id_str)
    if info:
        return (
            info.get("name", f"ID {arcade_id_str}"),
            info.get("description", "No description available."),
            info.get("significance", "-"),
        )
    return (f"Unknown (ID {arcade_id_str})", "No description available.", "-")

# =============================
# Paper-exact preprocessing
# =============================
def preprocess_xca_paper(img_gray: np.ndarray) -> np.ndarray:
    """
    ARCADE paper-exact preprocessing:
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
# Mask helpers
# =============================
def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / (union + 1e-9))

# Palette (BGR)
PALETTE = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255),
    (255, 255, 0), (255, 0, 255), (0, 255, 255),
    (200, 200, 0), (200, 0, 200), (0, 200, 200),
    (255, 128, 0), (128, 0, 255), (0, 128, 255),
    (128, 255, 0), (255, 0, 128), (0, 255, 128),
]

def overlay_prediction(pre_bgr: np.ndarray, result):
    """
    Produces:
      - overlay image (colored vessels + ARCADE ID labels)
      - JSON list of unique vessel predictions (one per ARCADE ID)
    Strategy:
      1) Mask-NMS per YOLO class
      2) Then dedup by ARCADE ID (keep max confidence per vessel ID)
      3) Render only that final set
    """
    overlay = pre_bgr.copy()
    H, W = overlay.shape[:2]

    if result.masks is None or result.boxes is None:
        return overlay, []

    masks = result.masks.data.cpu().numpy()                 # (N,h,w) float
    classes = result.boxes.cls.cpu().numpy().astype(int)    # (N,)
    scores  = result.boxes.conf.cpu().numpy()               # (N,)

    # Resize masks -> (H,W) + binarize
    bin_masks = []
    for m in masks:
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        bin_masks.append(m > 0.5)

    # sort by score descending
    order = np.argsort(-scores)

    # --------------- 1) mask-NMS per YOLO class ---------------
    keep = []
    for idx in order:
        cls_idx = classes[idx]
        m = bin_masks[idx]

        if scores[idx] < CONF_THR:
            continue
        if m.sum() < MIN_MASK_PIXELS:
            continue

        # suppress if overlaps with already kept mask of same YOLO class
        suppressed = False
        for k in keep:
            if classes[k] == cls_idx:
                if mask_iou(m, bin_masks[k]) > MASK_IOU_THR:
                    suppressed = True
                    break
        if not suppressed:
            keep.append(idx)

    if len(keep) == 0:
        return overlay, []

    # --------------- 2) dedup by ARCADE ID (one per vessel) ---------------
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

    # Final chosen predictions
    final = list(best_by_arcade.values())
    final.sort(key=lambda x: x["confidence"], reverse=True)

    # --------------- 3) render overlay + build JSON ---------------
    preds_json = []

    for rank, item in enumerate(final):
        idx = item["idx"]
        yolo_cls = item["yolo_class"]
        arcade_id = item["arcade_id"]
        score = item["confidence"]
        mask = bin_masks[idx]

        # color per YOLO class index
        color_bgr = PALETTE[yolo_cls % len(PALETTE)]

        # overlay fill
        overlay[mask] = (0.65*np.array(color_bgr) + 0.35*overlay[mask]).astype(np.uint8)

        # centroid for label placement
        ys, xs = np.where(mask)
        if len(xs) > 0:
            cx, cy = int(xs.mean()), int(ys.mean())
            tx = cx + (rank % 4) * 18
            ty = cy + (rank // 4) * 18

            # label should show ARCADE ID (NOT YOLO class)
            cv2.putText(overlay, arcade_id, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(overlay, arcade_id, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 1, cv2.LINE_AA)

        # color hex for frontend (RGB)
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
    # 1) read upload bytes
    contents = await file.read()
    pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
    img_rgb = np.array(pil_img)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    # 2) preprocessing (paper exact)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    pre = preprocess_xca_paper(gray)
    pre_bgr = cv2.cvtColor(pre, cv2.COLOR_GRAY2BGR)

    # 3) inference (keep consistent with Kaggle)
    # NOTE: Provide numpy image directly; YOLO will resize/pad internally.
    results = model.predict(
        source=pre_bgr,
        conf=CONF_THR,
        imgsz=IMGSZ,
        verbose=False
    )
    res0 = results[0]

    # 4) overlay + json
    overlay_bgr, preds_json = overlay_prediction(pre_bgr, res0)

    # 5) encode overlay PNG as base64
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
    out_pil = Image.fromarray(overlay_rgb)

    buf = io.BytesIO()
    out_pil.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    return JSONResponse({
        "predictions": preds_json,
        "overlay_png_base64": base64.b64encode(img_bytes).decode("utf-8")
    })
