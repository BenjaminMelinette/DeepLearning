import os, glob, shutil
import torch
import nibabel as nib
import numpy as np

try:
    import nnunetv2
except ImportError:
    raise ImportError("Run: pip install nnunetv2")

HERE       = os.path.dirname(os.path.abspath(__file__))
TRAIN_ROOT = os.path.normpath(os.path.join(HERE, "../BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData"))
VAL_ROOT   = os.path.normpath(os.path.join(HERE, "../BraTS2020_ValidationData/MICCAI_BraTS2020_ValidationData"))

RAW_DIR    = "/home/benjamin/Year_4_Delivery/Semester2/deep-learning/AI/nnunet_data/nnUNet_raw"
PREP_DIR   = "/home/benjamin/Year_4_Delivery/Semester2/deep-learning/AI/nnunet_data/nnUNet_preprocessed"
RES_DIR    = "/home/benjamin/Year_4_Delivery/Semester2/deep-learning/AI/nnunet_data/nnUNet_results"

os.environ.setdefault("nnUNet_raw",          RAW_DIR)
os.environ.setdefault("nnUNet_preprocessed", PREP_DIR)
os.environ.setdefault("nnUNet_results",      RES_DIR)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device               : {DEVICE}")
print(f"nnUNet_raw           : {RAW_DIR}")
print(f"nnUNet_preprocessed  : {PREP_DIR}")
print(f"nnUNet_results       : {RES_DIR}")

DATASET_DIR  = os.path.join(RAW_DIR, "Dataset001_BraTS2020")
IMAGES_TR    = os.path.join(DATASET_DIR, "imagesTr")
LABELS_TR    = os.path.join(DATASET_DIR, "labelsTr")
IMAGES_TS    = os.path.join(DATASET_DIR, "imagesTs")

SUFFIX_MAP = {"flair": "0000", "t1": "0001", "t1ce": "0002", "t2": "0003"}


def remap_labels(path):
    img = nib.load(path)
    data = img.get_fdata()

    data = np.rint(data).astype(np.int32)

    data[data == 4] = 3

    new_img = nib.Nifti1Image(data, img.affine, img.header)
    nib.save(new_img, path)

def convert():
    for d in [IMAGES_TR, LABELS_TR, IMAGES_TS]:
        os.makedirs(d, exist_ok=True)

    train_cases = sorted(glob.glob(os.path.join(TRAIN_ROOT, "BraTS20_Training_*")))
    val_cases   = sorted(glob.glob(os.path.join(VAL_ROOT,   "BraTS20_Validation_*")))
    training_entries = []

    for case_dir in train_cases:
        cid = os.path.basename(case_dir)
        new_id = cid.replace("BraTS20_Training_", "BraTS20_")
        for mod, suffix in SUFFIX_MAP.items():
            src = os.path.join(case_dir, f"{cid}_{mod}.nii")
            dst = os.path.join(IMAGES_TR, f"{new_id}_{suffix}.nii")
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
        seg_src = os.path.join(case_dir, f"{cid}_seg.nii")
        seg_dst = os.path.join(LABELS_TR, f"{new_id}.nii")
        if not os.path.exists(seg_dst):
            shutil.copy2(seg_src, seg_dst)
        remap_labels(seg_dst)
        training_entries.append({"image": f"./imagesTr/{new_id}_0000.nii",
                                  "label": f"./labelsTr/{new_id}.nii"})

    for case_dir in val_cases:
        cid = os.path.basename(case_dir)
        new_id = cid.replace("BraTS20_Validation_", "BraTS20_Val_")
        for mod, suffix in SUFFIX_MAP.items():
            src = os.path.join(case_dir, f"{cid}_{mod}.nii")
            dst = os.path.join(IMAGES_TS, f"{new_id}_{suffix}.nii")
            if not os.path.exists(dst):
                shutil.copy2(src, dst)

    import json
    dataset_json = {
        "channel_names": {"0": "FLAIR", "1": "T1", "2": "T1ce", "3": "T2"},
        "labels": {"background": 0, "NCR": 1, "ED": 2, "ET": 3},
        "numTraining": len(train_cases),
        "file_ending": ".nii",
        "training": training_entries,
    }
    with open(os.path.join(DATASET_DIR, "dataset.json"), "w") as f:
        json.dump(dataset_json, f, indent=2)

    print(f"Converted {len(train_cases)} training + {len(val_cases)} validation cases.")
    print(f"Dataset written to: {DATASET_DIR}")

if os.path.exists(DATASET_DIR):
    print("Dataset already converted — skipping.")
else:
    print("Converting BraTS2020 -> nnU-Net format ...")
    convert()

print()
print("Next steps:")
print("  nnUNetv2_plan_and_preprocess -d 001 --verify_dataset_integrity")
print("  nnUNetv2_train 001 3d_fullres 0")
