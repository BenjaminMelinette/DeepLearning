import io
import json
import os
import pickle
import re
import shutil
import subprocess
import threading
import uuid
from pathlib import Path

import nibabel as nib
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image

app = Flask(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE         = Path(__file__).resolve().parent.parent.parent          # …/AI/
PREPROCESSED = BASE / "nnunet_data/nnUNet_preprocessed/Dataset001_BraTS2020"
PLANS_2D     = PREPROCESSED / "nnUNetPlans_2d"
GT_SEG       = PREPROCESSED / "gt_segmentations"
RESULTS_FOLD    = (BASE / "nnunet_data/nnUNet_results/Dataset001_BraTS2020"
                        / "nnUNetTrainer__nnUNetPlans__2d/fold_0")
RESULTS_TRAINER = RESULTS_FOLD.parent
SPLITS       = PREPROCESSED / "splits_final.json"
RAW          = BASE / "nnunet_data/nnUNet_raw"
IMAGES_TS    = RAW / "Dataset001_BraTS2020/imagesTs"
PREDICTIONS  = BASE / "nnunet_data/predictions_webapp"
UPLOAD_CASES = BASE / "nnunet_data/uploaded_cases"

# ── Startup ───────────────────────────────────────────────────────────────────
with open(SPLITS) as f:
    _all_splits = json.load(f)
VAL_CASES = _all_splits[0]["val"]  # fold 0, kept for backwards-compat

PREDICTIONS.mkdir(parents=True, exist_ok=True)
UPLOAD_CASES.mkdir(parents=True, exist_ok=True)

# In-memory cache for NIfTI volumes (test cases only; val cases use mmap'd npy)
_nii_cache: dict = {}
_z_offset_cache: dict = {}  # case_id -> z offset between npy crop and full NIfTI
_bbox_cache: dict = {}       # case_id -> (bbox, (npy_H, npy_W))
_jobs: dict = {}   # job_id -> {status, message, case_id}

# ── Image helpers ─────────────────────────────────────────────────────────────

MASK_COLORS = {
    1: (65,  105, 225, 200),   # NCR — royal blue
    2: (255, 193,   7, 200),   # ED  — amber
    3: (220,  50,  47, 200),   # ET  — red
    4: (220,  50,  47, 200),   # ET  — original BraTS label 4
}


def arr_to_png(arr2d: np.ndarray) -> io.BytesIO:
    a = np.array(arr2d, dtype=float)
    p1, p99 = np.percentile(a, [1, 99])
    a = np.clip((a - p1) / (p99 - p1 + 1e-9), 0, 1)
    img = Image.fromarray((a * 255).astype(np.uint8), "L").convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    buf.seek(0)
    return buf


def mask_to_png(seg2d: np.ndarray) -> io.BytesIO:
    h, w = seg2d.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    for label, color in MASK_COLORS.items():
        m = seg2d == label
        if m.any():
            rgba[m] = color
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    buf.seek(0)
    return buf


def _available_folds() -> list:
    """Return fold indices that have a checkpoint_latest.pth, fall back to ['0']."""
    folds = [
        str(f) for f in range(5)
        if (RESULTS_TRAINER / f"fold_{f}" / "checkpoint_latest.pth").exists()
    ]
    return folds or ["0"]


def load_nii(path: str) -> np.ndarray:
    if path not in _nii_cache:
        _nii_cache[path] = nib.load(path).get_fdata()
    return _nii_cache[path]

# ── Routes: metrics ───────────────────────────────────────────────────────────

@app.get("/api/metrics")
def api_metrics():
    fold = request.args.get('fold', '0')
    fold_dir = RESULTS_TRAINER / f"fold_{fold}"
    seen: dict = {}
    for log in sorted(fold_dir.glob("training_log_*.txt")):
        lines = log.read_text(errors="replace").splitlines()
        for i, line in enumerate(lines):
            m = re.search(r"Epoch (\d+)\s*$", line)
            if not m:
                continue
            ep = int(m.group(1))
            entry: dict = {"epoch": ep}
            for j in range(i + 1, min(i + 14, len(lines))):
                l = lines[j]
                if mm := re.search(r"train_loss\s+([-\d.]+)", l):
                    entry["train_loss"] = float(mm.group(1))
                if mm := re.search(r"val_loss\s+([-\d.]+)", l):
                    entry["val_loss"] = float(mm.group(1))
                if "Pseudo dice" in l:
                    nums = re.findall(r"[\d.]+(?=\))", l)
                    if len(nums) >= 3:
                        entry.update(dice_ncr=float(nums[0]),
                                     dice_ed=float(nums[1]),
                                     dice_et=float(nums[2]))
            if "train_loss" in entry:
                seen[ep] = entry
    return jsonify(sorted(seen.values(), key=lambda x: x["epoch"]))

# ── Routes: case lists ────────────────────────────────────────────────────────

@app.get("/api/folds")
def api_folds():
    out = []
    for fold, split in enumerate(_all_splits):
        val_cases = split["val"]
        fold_val_dir = RESULTS_TRAINER / f"fold_{fold}" / "validation"
        has_preds = any(
            (fold_val_dir / f"{c}.nii.gz").exists() for c in val_cases[:5]
        )
        out.append({"fold": fold, "n_val": len(val_cases), "has_predictions": has_preds})
    return jsonify(out)


@app.get("/api/cases/val")
def api_cases_val():
    out = []
    for cid in sorted(VAL_CASES):
        npy = PLANS_2D / f"{cid}.npy"
        if not npy.exists():
            continue
        try:
            d = np.load(npy, mmap_mode="r")
            out.append({
                "id": cid,
                "n_slices": int(d.shape[1]),
                "has_prediction": (RESULTS_FOLD / "validation" / f"{cid}.nii.gz").exists(),
            })
        except Exception:
            pass
    return jsonify(out)


@app.get("/api/cases/val/<int:fold>")
def api_cases_val_fold(fold):
    if fold >= len(_all_splits):
        return jsonify([])
    val_cases = _all_splits[fold]["val"]
    fold_val_dir = RESULTS_TRAINER / f"fold_{fold}" / "validation"
    out = []
    for cid in sorted(val_cases):
        npy = PLANS_2D / f"{cid}.npy"
        if not npy.exists():
            continue
        try:
            d = np.load(npy, mmap_mode="r")
            out.append({
                "id": cid,
                "n_slices": int(d.shape[1]),
                "has_prediction": (fold_val_dir / f"{cid}.nii.gz").exists(),
            })
        except Exception:
            pass
    return jsonify(out)


@app.get("/api/cases/test")
def api_cases_test():
    seen: set = set()
    out = []
    for f in sorted(IMAGES_TS.glob("*_0000.nii.gz")):
        cid = f.name.replace("_0000.nii.gz", "")
        if cid not in seen:
            seen.add(cid)
            out.append({"id": cid,
                        "has_prediction": (PREDICTIONS / f"{cid}.nii.gz").exists()})
    return jsonify(out)


@app.get("/api/case_info/<case_id>")
def api_case_info(case_id):
    npy = PLANS_2D / f"{case_id}.npy"
    if npy.exists():
        d = np.load(npy, mmap_mode="r")
        return jsonify({"id": case_id, "n_slices": int(d.shape[1])})
    flair = IMAGES_TS / f"{case_id}_0000.nii.gz"
    if flair.exists():
        img = nib.load(str(flair))
        return jsonify({"id": case_id, "n_slices": int(img.shape[2])})
    return jsonify({"error": "not found"}), 404

# ── Routes: slices (val cases — preprocessed npy) ─────────────────────────────

@app.get("/api/slice/<case_id>/<int:z>")
def api_slice(case_id, z):
    npy = PLANS_2D / f"{case_id}.npy"
    if not npy.exists():
        return "not found", 404
    d = np.load(npy, mmap_mode="r")
    z = max(0, min(z, d.shape[1] - 1))
    return send_file(arr_to_png(d[0, z]), mimetype="image/png")


@app.get("/api/mask/<case_id>/<int:z>/gt")
def api_mask_gt(case_id, z):
    seg_npy = PLANS_2D / f"{case_id}_seg.npy"
    if not seg_npy.exists():
        return "not found", 404
    s = np.load(seg_npy, mmap_mode="r")
    z = max(0, min(z, s.shape[1] - 1))
    return send_file(mask_to_png(s[0, z].astype(np.int32)), mimetype="image/png")


def _load_case_props(case_id: str):
    """Load and cache bbox + z-offset + npy shape from the nnU-Net pkl file."""
    if case_id in _bbox_cache:
        return _z_offset_cache[case_id], _bbox_cache[case_id]
    z_offset = 0
    bbox_and_shape = None
    try:
        pkl_path = PLANS_2D / f"{case_id}.pkl"
        if pkl_path.exists():
            with open(pkl_path, "rb") as f:
                props = pickle.load(f)
            bbox = props["bbox_used_for_cropping"]  # [[z0,z1],[y0,y1],[x0,x1]]
            z_offset = int(bbox[0][0])
            npy = PLANS_2D / f"{case_id}.npy"
            npy_shape = None
            if npy.exists():
                d = np.load(npy, mmap_mode="r")
                npy_shape = (int(d.shape[2]), int(d.shape[3]))  # (H, W)
            bbox_and_shape = (bbox, npy_shape)
    except Exception:
        pass
    _z_offset_cache[case_id] = z_offset
    _bbox_cache[case_id] = bbox_and_shape
    return z_offset, bbox_and_shape


@app.get("/api/mask/<case_id>/<int:z>/pred")
def api_mask_pred(case_id, z):
    fold = request.args.get('fold', '0')
    pred = RESULTS_TRAINER / f"fold_{fold}" / "validation" / f"{case_id}.nii.gz"
    if not pred.exists():
        pred = PREDICTIONS / f"{case_id}.nii.gz"
    if not pred.exists():
        return "no prediction", 404
    vol = load_nii(str(pred)).astype(np.int32)
    z_offset, bbox_and_shape = _load_case_props(case_id)
    z_nii = max(0, min(z + z_offset, vol.shape[2] - 1))
    # nibabel returns (X,Y,Z); transpose to (Y,X) = (P-A, L-R) matching npy convention
    sl = vol[:, :, z_nii].T
    # Crop to the same brain bounding box used during preprocessing
    if bbox_and_shape is not None:
        bbox, npy_shape = bbox_and_shape
        y0, y1 = bbox[1]
        x0, x1 = bbox[2]
        sl = sl[y0:y1, x0:x1]
        # Resize to exactly match the npy (H, W) — nnU-Net resamples to a fixed spacing
        if npy_shape is not None and sl.shape != npy_shape:
            sl = np.array(
                Image.fromarray(sl.astype(np.uint8)).resize(
                    (npy_shape[1], npy_shape[0]), Image.NEAREST
                )
            )
    return send_file(mask_to_png(sl), mimetype="image/png")

# ── Routes: slices (test cases — raw NIfTI) ───────────────────────────────────

@app.get("/api/slice_test/<case_id>/<int:z>")
def api_slice_test(case_id, z):
    flair = IMAGES_TS / f"{case_id}_0000.nii.gz"
    if not flair.exists():
        return "not found", 404
    vol = load_nii(str(flair))
    z = max(0, min(z, vol.shape[2] - 1))
    return send_file(arr_to_png(vol[:, :, z]), mimetype="image/png")


@app.get("/api/mask_test/<case_id>/<int:z>")
def api_mask_test(case_id, z):
    pred = PREDICTIONS / f"{case_id}.nii.gz"
    if not pred.exists():
        return "no prediction", 404
    vol = load_nii(str(pred)).astype(np.int32)
    z = max(0, min(z, vol.shape[2] - 1))
    return send_file(mask_to_png(vol[:, :, z]), mimetype="image/png")

# ── Routes: inference ─────────────────────────────────────────────────────────

def _run_inference(job_id: str, case_id: str):
    _jobs[job_id]["status"] = "running"
    _jobs[job_id]["message"] = "Preparing input…"

    tmp_in = PREDICTIONS / f"_tmp_{job_id}"
    tmp_in.mkdir(parents=True, exist_ok=True)

    for mod in range(4):
        src = IMAGES_TS / f"{case_id}_{mod:04d}.nii.gz"
        dst = tmp_in / f"{case_id}_{mod:04d}.nii.gz"
        if src.exists() and not dst.exists():
            try:
                dst.symlink_to(src)
            except Exception:
                shutil.copy2(src, dst)

    env = os.environ.copy()
    env["nnUNet_raw"]          = str(RAW)
    env["nnUNet_preprocessed"] = str(PREPROCESSED.parent)
    env["nnUNet_results"]      = str(RAW.parent / "nnUNet_results")

    _jobs[job_id]["message"] = "Running nnU-Net inference (2–5 min)…"
    try:
        r = subprocess.run(
            ["nnUNetv2_predict",
             "-i", str(tmp_in),
             "-o", str(PREDICTIONS),
             "-d", "001", "-c", "2d", "-f", "0",
             "-chk", "checkpoint_latest.pth"],
            env=env, capture_output=True, text=True, timeout=600,
        )
        if r.returncode == 0:
            _jobs[job_id].update(status="done", message="Inference complete.")
        else:
            _jobs[job_id].update(status="error",
                                  message=(r.stderr or "Unknown error")[-600:])
    except subprocess.TimeoutExpired:
        _jobs[job_id].update(status="error", message="Timed out after 10 min.")
    except Exception as exc:
        _jobs[job_id].update(status="error", message=str(exc))
    finally:
        shutil.rmtree(tmp_in, ignore_errors=True)


@app.post("/api/infer")
def api_infer():
    data = request.get_json(silent=True) or {}
    case_id = data.get("case_id", "").strip()
    if not case_id:
        return jsonify({"error": "case_id required"}), 400

    if (PREDICTIONS / f"{case_id}.nii.gz").exists():
        return jsonify({"job_id": "__cached__", "status": "done",
                        "message": "Prediction already cached."})

    jid = str(uuid.uuid4())[:8]
    _jobs[jid] = {"status": "queued", "message": "Queued.", "case_id": case_id}
    threading.Thread(target=_run_inference, args=(jid, case_id), daemon=True).start()
    return jsonify({"job_id": jid})


@app.get("/api/infer/status/<job_id>")
def api_infer_status(job_id):
    if job_id == "__cached__":
        return jsonify({"status": "done", "message": "Prediction already cached."})
    job = _jobs.get(job_id)
    if not job:
        return jsonify({"status": "error", "message": "Job not found."}), 404
    return jsonify(job)

# ── Routes: upload & inference ────────────────────────────────────────────────

def _run_inference_upload(job_id: str, case_dir: Path):
    _jobs[job_id]["status"] = "running"
    folds = _available_folds()
    _jobs[job_id]["message"] = f"Running nnU-Net inference on fold(s) {', '.join(folds)} — 2–10 min…"
    env = os.environ.copy()
    env["nnUNet_raw"]          = str(RAW)
    env["nnUNet_preprocessed"] = str(PREPROCESSED.parent)
    env["nnUNet_results"]      = str(RAW.parent / "nnUNet_results")
    try:
        r = subprocess.run(
            ["nnUNetv2_predict",
             "-i", str(case_dir),
             "-o", str(PREDICTIONS),
             "-d", "001", "-c", "2d",
             "-f", *folds,
             "-chk", "checkpoint_latest.pth"],
            env=env, capture_output=True, text=True, timeout=1200,
        )
        if r.returncode == 0:
            _jobs[job_id].update(status="done", message="Inference complete.")
        else:
            _jobs[job_id].update(status="error",
                                  message=(r.stderr or "Unknown error")[-600:])
    except subprocess.TimeoutExpired:
        _jobs[job_id].update(status="error", message="Timed out after 10 min.")
    except Exception as exc:
        _jobs[job_id].update(status="error", message=str(exc))


@app.post("/api/upload_infer")
def api_upload_infer():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Empty filename"}), 400

    uid = str(uuid.uuid4())[:8]
    case_id = f"Upload_{uid}"
    case_dir = UPLOAD_CASES / case_id
    case_dir.mkdir(parents=True, exist_ok=True)

    flair_path = case_dir / f"{case_id}_0000.nii.gz"
    f.save(str(flair_path))

    try:
        img = nib.load(str(flair_path))
        if len(img.shape) < 3:
            raise ValueError("Expected at least 3 spatial dimensions")
    except Exception as e:
        shutil.rmtree(str(case_dir), ignore_errors=True)
        return jsonify({"error": f"Invalid NIfTI file: {e}"}), 400

    for i in range(1, 4):
        dst = case_dir / f"{case_id}_{i:04d}.nii.gz"
        if not dst.exists():
            try:
                dst.symlink_to(flair_path)
            except Exception:
                shutil.copy2(str(flair_path), str(dst))

    if (PREDICTIONS / f"{case_id}.nii.gz").exists():
        return jsonify({"job_id": "__cached__", "case_id": case_id,
                        "status": "done", "message": "Prediction already cached."})

    jid = str(uuid.uuid4())[:8]
    _jobs[jid] = {"status": "queued", "message": "Queued.", "case_id": case_id}
    threading.Thread(target=_run_inference_upload, args=(jid, case_dir), daemon=True).start()
    return jsonify({"job_id": jid, "case_id": case_id})


@app.get("/api/case_info_upload/<case_id>")
def api_case_info_upload(case_id):
    if not case_id.startswith("Upload_"):
        return jsonify({"error": "forbidden"}), 403
    flair = UPLOAD_CASES / case_id / f"{case_id}_0000.nii.gz"
    if not flair.exists():
        return jsonify({"error": "not found"}), 404
    img = nib.load(str(flair))
    return jsonify({"id": case_id, "n_slices": int(img.shape[2])})


@app.get("/api/slice_upload/<case_id>/<int:z>")
def api_slice_upload(case_id, z):
    if not case_id.startswith("Upload_"):
        return "forbidden", 403
    flair = UPLOAD_CASES / case_id / f"{case_id}_0000.nii.gz"
    if not flair.exists():
        return "not found", 404
    vol = load_nii(str(flair))
    z = max(0, min(z, vol.shape[2] - 1))
    return send_file(arr_to_png(vol[:, :, z]), mimetype="image/png")


@app.get("/api/mask_upload/<case_id>/<int:z>")
def api_mask_upload(case_id, z):
    if not case_id.startswith("Upload_"):
        return "forbidden", 403
    pred = PREDICTIONS / f"{case_id}.nii.gz"
    if not pred.exists():
        return "no prediction", 404
    vol = load_nii(str(pred)).astype(np.int32)
    z = max(0, min(z, vol.shape[2] - 1))
    return send_file(mask_to_png(vol[:, :, z]), mimetype="image/png")


# ── Main ──────────────────────────────────────────────────────────────────────

@app.get("/")
def index():
    return render_template("index.html")


if __name__ == "__main__":
    # use_reloader=False prevents Flask from restarting when it detects changes
    # in torch/nnunet site-packages, which would kill running inference threads
    # and wipe in-memory job state.
    app.run(debug=True, port=5050, threaded=True, use_reloader=False)
