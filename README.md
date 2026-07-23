# XCA UI — Coronary Angiogram Vessel Analysis

An AI-powered web app for analyzing X-ray Coronary Angiograms (XCA). It detects and segments coronary vessels in an uploaded angiogram image using a YOLOv8 instance-segmentation model, maps detections to standard ARCADE vessel-segment IDs, and (optionally) runs a second dedicated segmentation model for the primary vessel/lesion mask. Results are shown in a modern Next.js UI with a color-coded overlay and a per-vessel breakdown (name, confidence, clinical description, and clinical significance).

> **Domain disclaimer:** This is a research/engineering demo, not a certified medical device. It should not be used for real clinical diagnosis or treatment decisions.

---

## Table of Contents

- [1. What This Project Does](#1-what-this-project-does)
- [2. Architecture Overview](#2-architecture-overview)
- [3. Repository Structure](#3-repository-structure)
- [4. Prerequisites](#4-prerequisites)
- [5. Getting the Model Files](#5-getting-the-model-files)
- [6. Backend Setup (FastAPI)](#6-backend-setup-fastapi)
- [7. Frontend Setup (Next.js)](#7-frontend-setup-nextjs)
- [8. Running the Full App](#8-running-the-full-app)
- [9. API Reference](#9-api-reference)
- [10. Configuration Notes](#10-configuration-notes)
- [11. Known Gaps / TODO for the Next Developer](#11-known-gaps--todo-for-the-next-developer)
- [12. Troubleshooting](#12-troubleshooting)
- [13. Tech Stack Summary](#13-tech-stack-summary)

---

## 1. What This Project Does

1. A user uploads an angiogram image (PNG/JPG) via the web UI.
2. The frontend sends the image to the backend `/predict` endpoint.
3. The backend:
   - Preprocesses the image using an ARCADE-paper-style pipeline (invert → white top-hat → subtract → CLAHE contrast enhancement).
   - Runs a **YOLOv8 segmentation model** on the preprocessed image to detect vessel segments.
   - Applies mask-based NMS and de-duplicates detections per ARCADE vessel ID, keeping the highest-confidence detection per vessel.
   - Runs a separate **U-Net++ (segmentation_models_pytorch) segmentation model** (EfficientNet-B3 encoder) to produce a general vessel/lesion probability mask, with post-processing (thresholding, morphological closing, connected-component filtering).
   - Looks up a human-readable name, description, and clinical significance for each detected vessel ID from `vessel_info.json`.
   - Returns a color-coded overlay image (base64 PNG), the list of predictions, and the segmentation visualization pack (also base64 PNGs).
4. The frontend renders the original image side-by-side with the YOLO overlay, plus a scrollable "Vessel Breakdown" panel with confidence scores, descriptions, and significance notes for each detected vessel.

---

## 2. Architecture Overview

```
┌──────────────────────┐        multipart/form-data POST        ┌───────────────────────────┐
│   Frontend (Next.js)  │ ─────────────────────────────────────▶ │   Backend (FastAPI)        │
│   http://localhost:3000│        POST /predict (image file)     │   http://localhost:8000    │
│                        │ ◀───────────────────────────────────── │                            │
│  - Upload UI           │        JSON: predictions + base64 PNGs │  - YOLOv8 (ultralytics)     │
│  - Drag & drop          │                                        │  - U-Net++ (smp)            │
│  - Results dashboard    │                                        │  - OpenCV preprocessing     │
└──────────────────────┘                                        │  - vessel_info.json lookup  │
                                                                   └───────────────────────────┘
```

- **Frontend**: Single-page Next.js (App Router) app. All logic lives in `frontend/app/page.tsx`. No routing, no state management library — plain React hooks (`useState`, `useRef`).
- **Backend**: A single-file FastAPI app (`backend/app.py`) that loads both models once at startup and exposes one endpoint, `POST /predict`.
- **Communication**: The frontend currently calls a **hardcoded** backend URL (`http://localhost:8000/predict`) — see [Known Gaps](#11-known-gaps--todo-for-the-next-developer).

---

## 3. Repository Structure

```
xca-ui/
├── backend/
│   ├── app.py                 # FastAPI app: preprocessing, inference, API endpoint
│   ├── requirements.txt       # Python dependencies (incomplete — see Section 6)
│   ├── vessel_info.json       # ARCADE vessel ID -> name/description/significance lookup
│   └── model/                 # NOT included in repo — you must add this (see Section 5)
│       ├── best.pt            # YOLOv8 segmentation weights
│       └── segmentation.pt    # U-Net++ segmentation weights (state_dict)
│
├── frontend/
│   ├── app/
│   │   ├── page.tsx           # Entire UI: upload, results, vessel breakdown
│   │   ├── layout.tsx         # Root layout, fonts
│   │   └── globals.css        # Theme (dark, glassmorphism, custom CSS vars)
│   ├── public/                # Static assets (icons, hero image)
│   ├── package.json           # Next.js 16 / React 19 project
│   ├── next.config.ts
│   ├── tsconfig.json
│   └── eslint.config.mjs
│
└── .gitignore                 # Excludes node_modules, .next, __pycache__, *.pt, .env
```

---

## 4. Prerequisites

| Tool | Version used | Notes |
|---|---|---|
| Python | 3.10+ recommended | 3.11 known to work well with the ML stack |
| Node.js | 18.18+ / 20+ | Required by Next.js 16 |
| npm | bundled with Node | `package-lock.json` is committed, so `npm ci` is preferred |
| GPU (optional) | NVIDIA + CUDA | The backend auto-detects CUDA (`torch.cuda.is_available()`) and falls back to CPU. GPU is strongly recommended for real-time inference but not required. |

---

## 5. Getting the Model Files

The backend expects two model files that are **not committed to the repo** (they're excluded via `.gitignore`'s `*.pt` rule, and `backend/model/` doesn't exist yet):

```
backend/model/best.pt            # YOLOv8-seg weights, trained on ARCADE-style data
backend/model/segmentation.pt    # torch state_dict for a UnetPlusPlus (timm-efficientnet-b3 encoder)
```

**Download the weights here:**

| File | Link |
|---|---|
| `segmentation.pt` | https://drive.google.com/file/d/1L5GN8G3Mm4d1rIo56B4WtYXfM7xOMEyV/view?usp=sharing |
| `best.pt` | https://drive.google.com/file/d/1AvJTtVlvgSPDs0QW40FeXHmcMOeLIc1m/view?usp=sharing |

Download both, keep their filenames as `segmentation.pt` and `best.pt`, and place them in `backend/model/` (create the `model/` folder if it doesn't exist):

```
backend/
└── model/
    ├── best.pt
    └── segmentation.pt
```

- `best.pt` is loaded via `ultralytics.YOLO("model/best.pt")`.
- `segmentation.pt` is loaded via `torch.load(...)` into a `smp.UnetPlusPlus(encoder_name="timm-efficientnet-b3", encoder_weights="imagenet", in_channels=3, classes=1)` model.

> **Note on distribution:** These are hosted on Google Drive for convenience, not checked into the repo (see `.gitignore`'s `*.pt` rule). Google Drive links can expire or have access permissions change over time — for a more durable setup, consider migrating these to Git LFS, a cloud storage bucket (S3/GCS), or the Hugging Face Hub, and updating this section accordingly.

**If `segmentation.pt` is missing**, the backend still runs — it logs a warning and skips segmentation (`seg_vis` in the response will be `null`). **If `best.pt` is missing, the app will fail to start** (there's a hard `assert` on it).

The class order in `app.py` (`ALLOWED_CLASSES`) **must exactly match the class order used when the YOLO model was trained** — do not reorder or "fix" this list without also retraining/re-exporting the model, or predictions will be mislabeled.

---

## 6. Backend Setup (FastAPI)

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

> **Important — `requirements.txt` is incomplete.** As shipped, it only lists:
> ```
> fastapi
> uvicorn
> python-multipart
> opencv-python
> numpy
> ultralytics
> pillow
> ```
> But `app.py` also imports **`torch`**, **`segmentation_models_pytorch`**, and **`skimage`** (scikit-image), none of which are listed. Install them explicitly:
>
> ```bash
> pip install torch torchvision            # pick the right index-url for your CUDA version, see pytorch.org
> pip install segmentation-models-pytorch
> pip install scikit-image
> pip install timm                          # segmentation_models_pytorch's "timm-efficientnet-b3" encoder needs timm
> ```
>
> For a CUDA build of PyTorch, follow the official selector at https://pytorch.org/get-started/locally/ and use the matching `--index-url`. For CPU-only, plain `pip install torch torchvision` works but inference will be slower.
>
> This README's TODO list (Section 11) includes fixing `requirements.txt` permanently — do that as your first PR.

Place your model files as described in [Section 5](#5-getting-the-model-files), then start the server from inside `backend/`:

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

You should see console output confirming the segmentation model loaded (or a warning if it's missing), and the server will be available at `http://localhost:8000`.

---

## 7. Frontend Setup (Next.js)

```bash
cd frontend
npm install        # or: npm ci   (uses the committed package-lock.json)
npm run dev
```

The app will be available at `http://localhost:3000`. Next.js dev mode supports hot reload — editing `app/page.tsx` updates the browser automatically.

Other available scripts:
```bash
npm run build   # production build
npm run start   # serve the production build (run `build` first)
npm run lint    # ESLint
```

---

## 8. Running the Full App

You need **both servers running simultaneously**, in two terminals:

**Terminal 1 — backend:**
```bash
cd backend
source venv/bin/activate   # if using a venv
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

**Terminal 2 — frontend:**
```bash
cd frontend
npm run dev
```

Then open `http://localhost:3000`, upload a PNG/JPG angiogram, and click **Analyze Angiogram**.

### Running on a different machine

- The frontend currently talks to the backend at a **hardcoded** `http://localhost:8000/predict` (see `frontend/app/page.tsx`, inside `handleUpload`). If you deploy the backend somewhere other than `localhost:8000` (a different PC, a server, a container), you **must** update that URL — ideally by replacing the hardcoded string with an environment variable (see [Section 11](#11-known-gaps--todo-for-the-next-developer)).
- CORS is currently wide open (`allow_origins=["*"]`) on the backend, so cross-origin requests from any frontend origin will work as-is — just fix the target URL on the frontend side.
- If running the backend on a separate machine from the browser, make sure port `8000` is reachable (firewall rules, etc.).

---

## 9. API Reference

### `POST /predict`

Runs vessel detection + segmentation on an uploaded angiogram image.

**Request:** `multipart/form-data`
| Field | Type | Required | Notes |
|---|---|---|---|
| `file` | image file (PNG/JPG) | yes | Any image `PIL.Image` can open; internally converted to RGB |

**Response:** `200 OK`, `application/json`

```jsonc
{
  "predictions": [
    {
      "yolo_class": 5,                  // raw YOLO class index
      "arcade_id": "13",                // mapped ARCADE vessel-segment ID (string)
      "name": "OM1 (LCX)",              // human-readable vessel name
      "confidence": 0.83,               // 0-1 detection confidence
      "color": "#ff0000",               // hex color used for this vessel's overlay mask
      "description": "...",             // clinical description from vessel_info.json
      "significance": "..."             // clinical significance from vessel_info.json
    }
  ],
  "overlay_png_base64": "iVBORw0KGgո...",   // YOLO overlay image, base64-encoded PNG (no data: prefix)
  "segmentation": {                          // null if segmentation.pt wasn't loaded
    "thr": 0.4,
    "input_png_base64": "...",
    "prob_png_base64": "...",     // raw sigmoid probability map, visualized 0-255
    "raw_png_base64": "...",      // thresholded mask before post-processing
    "post_png_base64": "...",     // mask after morphological closing + component filtering
    "overlay_png_base64": "..."   // segmentation mask overlaid (green) on the grayscale image
  }
}
```

Note: the frontend currently only reads `overlay_png_base64` (top-level, YOLO) and `predictions`. The `segmentation` object is computed and returned by the backend but **not yet displayed in the UI** — see Section 11.

---

## 10. Configuration Notes

Key tunables live at the top of `backend/app.py`:

| Constant | Meaning | Default |
|---|---|---|
| `ALLOWED_CLASSES` | Ordered list mapping YOLO class index → ARCADE vessel ID. **Must match training order.** | 15 classes |
| `CONF_THR` | Minimum YOLO detection confidence kept | `0.10` |
| `IMGSZ` | Inference resolution passed to YOLO | `896` |
| `MASK_IOU_THR` | IoU threshold for mask-based NMS within the same class | `0.55` |
| `MIN_MASK_PIXELS` | Minimum mask size (pixels) to keep a detection | `20` |
| `THR` (segmentation) | Sigmoid probability threshold for the U-Net++ mask | `0.40` |
| `INFER_SIZE` (segmentation) | Resize dimension fed to the segmentation model | `512` |
| `CLOSING_K` / `MIN_COMPONENT_AREA` | Morphological closing kernel size / min blob area for post-processing | `5` / `150` |

`vessel_info.json` holds a dictionary keyed by ARCADE ID (string) → `{ name, description, significance }`. It currently defines **19 vessel segments** (IDs `1–17, 20, 25`). If you add new detectable classes to the YOLO model, add matching entries here or the UI will show a generic "Unknown (ID …)" fallback.

---

## 11. Known Gaps / TODO for the Next Developer

These are real issues in the current codebase worth fixing early:

1. **Hardcoded backend URL in the frontend.** `frontend/app/page.tsx` calls `fetch("http://localhost:8000/predict", ...)` directly. Replace with an environment variable, e.g. `process.env.NEXT_PUBLIC_API_URL`, defaulting to `http://localhost:8000` for local dev, and configurable via `.env.local` for other environments/deployments.
2. **`backend/requirements.txt` is incomplete.** It's missing `torch`, `torchvision`, `segmentation-models-pytorch`, `scikit-image`, and `timm`, all of which `app.py` depends on. Pin versions and regenerate with `pip freeze` (ideally inside a clean venv) so installs are reproducible.
3. **Model weights are only linked, not versioned or documented.** `best.pt` / `segmentation.pt` are downloadable from Google Drive (Section 5), but there's still no record of what data they were trained on, what training run produced them, hyperparameters used, or how to reproduce/retrain them. There's also no guarantee the Drive links stay valid long-term. Consider: linking to the training notebook/repo, migrating weights to Git LFS or a cloud bucket with versioned filenames, and adding a `download_models.sh`/`download_models.py` script so setup is a single command instead of a manual download-and-place step.
4. **Segmentation results aren't rendered in the UI.** The backend computes and returns a full segmentation visualization pack (`segmentation.*_png_base64`), but `page.tsx` never reads or displays it. Wiring this up (e.g., a toggle between "YOLO overlay" and "Segmentation mask" views) would surface functionality that's already built server-side.
5. **CORS is fully open (`allow_origins=["*"]`).** Fine for local dev; tighten before any public/production deployment.
6. **No environment config for production.** No `.env.example`, no Docker setup, no deployment docs. If this needs to run somewhere other than two local dev servers, that infra doesn't exist yet.
7. **No automated tests.** Neither frontend nor backend currently has any test suite.
8. **No image size/type validation on the backend.** `/predict` will attempt to process anything `PIL.Image.open()` can open; large uploads or malformed files aren't explicitly guarded against.
9. **`torch.cuda.amp.autocast` is deprecated** in newer PyTorch versions in favor of `torch.amp.autocast('cuda', ...)`. Worth updating when bumping PyTorch versions.

---

## 12. Troubleshooting

**`AssertionError: Model not found: model/best.pt`**
You haven't placed the YOLO weights file. See [Section 5](#5-getting-the-model-files). Make sure you run `uvicorn` from inside the `backend/` directory, since the model path is relative.

**`ModuleNotFoundError: No module named 'torch'` (or `segmentation_models_pytorch`, `skimage`, `timm`)**
`requirements.txt` doesn't list these — install them manually as described in [Section 6](#6-backend-setup-fastapi).

**Frontend shows "Failed to connect to the backend."**
- Confirm the backend is running (`uvicorn` output, visit `http://localhost:8000/docs` for the auto-generated FastAPI Swagger UI).
- Confirm the frontend and backend URL match — if you changed the backend port or are running it on another machine, update the hardcoded URL in `page.tsx` ([Section 11](#11-known-gaps--todo-for-the-next-developer)).
- Check the browser console/network tab for the actual error (CORS, connection refused, timeout).

**Segmentation always returns `null`**
`segmentation.pt` wasn't found at `backend/model/segmentation.pt`. Check the console warning at server startup. The app runs fine without it — you just won't get the `segmentation` field in responses.

**Very slow inference**
You're likely running on CPU. Check the backend console log for the loaded device (`DEVICE = "cuda"` vs `"cpu"`). Install a CUDA-enabled PyTorch build and confirm `torch.cuda.is_available()` returns `True` if you have an NVIDIA GPU.

---

## 13. Tech Stack Summary

**Frontend**
- Next.js 16 (App Router), React 19, TypeScript
- Tailwind CSS 4 (via `@tailwindcss/postcss`)
- Framer Motion (animations/transitions)
- lucide-react (icons)
- clsx / tailwind-merge (conditional classnames)

**Backend**
- FastAPI + Uvicorn
- Ultralytics YOLOv8 (instance segmentation)
- PyTorch + segmentation_models_pytorch (U-Net++ with a `timm-efficientnet-b3` encoder)
- OpenCV, NumPy, Pillow, scikit-image for image processing/post-processing

**Data**
- `vessel_info.json`: static lookup table mapping ARCADE vessel-segment IDs to clinical names/descriptions/significance, used to enrich model output for display.
