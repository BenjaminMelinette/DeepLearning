# NeuroSeg | Brain Tumor Segmentation with nnU-Net

Automated segmentation of brain tumors from multi-modal MRI using nnU-Net v2 (2D configuration).
Segments three nested sub-regions: Whole Tumor (WT), Tumor Core (TC), Enhancing Tumor (ET).

---

## Environment

| Requirement | Version |
|-------------|---------|
| Python | 3.10 |
| PyTorch | 2.11.0 + CUDA 13.0 |
| nnU-Net | v2.1 |
| GPU (minimum) | 6 GB VRAM (RTX 3060 used) |

Install dependencies:
```bash
pip install -r requirements.txt
```

---

## Dataset

Download **BraTS2020** from the official challenge page (Kaggle mirror also available):
- `MICCAI_BraTS2020_TrainingData` — 369 annotated cases
- `MICCAI_BraTS2020_ValidationData` — 125 unannotated test cases

Place them so the structure is:
```
neuroseg_submission/
└── 1_setup/
    ├── BraTS2020_TrainingData/
    │   └── MICCAI_BraTS2020_TrainingData/
    │       ├── BraTS20_Training_001/
    │       └── ...
    └── BraTS2020_ValidationData/
        └── MICCAI_BraTS2020_ValidationData/
            └── ...
```

---

## Step 1 — Data Conversion

nnU-Net requires data in its own folder format. This script converts BraTS2020,
remaps label 4→3 (BraTS uses label 4 for ET; nnU-Net requires contiguous labels 0–3),
and generates the `dataset.json` descriptor.

```bash
# Edit the three path constants at the top of main.py to point to your data directories:
#   RAW_DIR   -> where nnU-Net raw data will be stored
#   PREP_DIR  -> where nnU-Net preprocessed data will be stored
#   RES_DIR   -> where nnU-Net results/checkpoints will be stored

python 1_setup/main.py
```

If you already converted the data and need to fix labels in-place:
```bash
# Edit labels_dir at the top of fix_labels.py to point to your labelsTr/ folder
python 1_setup/fix_labels.py
```

---

## Step 2 — nnU-Net Preprocessing

Set the three required environment variables (same paths as in `main.py`):

```bash
export nnUNet_raw=/path/to/nnunet_data/nnUNet_raw
export nnUNet_preprocessed=/path/to/nnunet_data/nnUNet_preprocessed
export nnUNet_results=/path/to/nnunet_data/nnUNet_results
```

Then run:
```bash
nnUNetv2_plan_and_preprocess -d 001 --verify_dataset_integrity
```

---

## Step 3 — Training

### Baseline (2D, standard trainer)

```bash
# Train fold 0, produces checkpoint_best.pth and checkpoint_latest.pth
nnUNetv2_train 001 2d 0

# Resume if interrupted
nnUNetv2_train 001 2d 0 --c
```

## Step 4 — Evaluation

Evaluate a checkpoint and get real DSC + HD95 on the 74 validation cases:

```bash
# Full evaluation (runs inference on 74 cases, takes ~5 min)
python 2_training/evaluate_checkpoint.py --epoch 150

# Just parse pseudo-Dice from training logs (instant)
python 2_training/evaluate_checkpoint.py --epoch 150 --pseudo-only

# Evaluate the best checkpoint
python 2_training/evaluate_checkpoint.py --epoch 150 --checkpoint checkpoint_best.pth
```

---

## Step 5 — Webapp

The webapp visualises training curves, lets you browse validation predictions slice-by-slice and runs inference on new cases.

```bash
pip install flask nibabel Pillow numpy   # or: pip install -r 3_webapp/requirements.txt (in the webapp subfolder)

# Set env vars so the webapp can find the data
export nnUNet_raw=/path/to/nnunet_data/nnUNet_raw
export nnUNet_preprocessed=/path/to/nnunet_data/nnUNet_preprocessed
export nnUNet_results=/path/to/nnunet_data/nnUNet_results

python 3_webapp/app.py
# → open http://localhost:5050
```