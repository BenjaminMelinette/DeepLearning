import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

RAW          = BASE / "nnunet_data" / "nnUNet_raw"
PREPROCESSED = BASE / "nnunet_data" / "nnUNet_preprocessed"
RESULTS      = BASE / "nnunet_data" / "nnUNet_results"
FOLD_DIR     = RESULTS / "Dataset001_BraTS2020" / "nnUNetTrainer__nnUNetPlans__2d" / "fold_0"
LOG_DIR      = FOLD_DIR

def set_env():
    os.environ["nnUNet_raw"]          = str(RAW)
    os.environ["nnUNet_preprocessed"] = str(PREPROCESSED)
    os.environ["nnUNet_results"]      = str(RESULTS)
    os.environ["nnUNet_n_proc_DA"]    = "4"

def get_pseudo_dice_at_epoch(epoch: int) -> dict | None:
    """Parse training logs to find pseudo-Dice values at or near the given epoch."""
    logs = sorted(LOG_DIR.glob("training_log_*.txt"))
    target_line = None
    for log in logs:
        lines = log.read_text().splitlines()
        for i, line in enumerate(lines):
            if f"Epoch {epoch}" in line or f"Epoch {epoch}\n" in line:
                for j in range(i, min(i + 10, len(lines))):
                    if "Pseudo dice" in lines[j]:
                        target_line = lines[j]
                        break
            if target_line:
                break
        if target_line:
            break

    if not target_line:
        return None

    import re
    nums = re.findall(r"[\d.]+(?=\))", target_line)
    if len(nums) == 3:
        return {"NCR": float(nums[0]), "ED": float(nums[1]), "ET": float(nums[2])}
    return None

def run_validation(checkpoint: str = "checkpoint_latest.pth") -> dict | None:
    """Run nnUNetv2_train --val to get real DSC on the fold-0 validation set."""
    cmd = [
        sys.executable, "-m", "nnunetv2.run.run_training",
        "001", "2d", "0",
        "--val",
        "-chk", checkpoint,
    ]
    cli_cmd = [
        "nnUNetv2_train", "001", "2d", "0",
        "--val",
        "-chk", checkpoint,
    ]

    print(f"\nRunning validation with {checkpoint}...")
    print("This will take a few minutes (inference on 74 validation cases).\n")

    result = subprocess.run(cli_cmd, env=os.environ.copy(), capture_output=False)
    if result.returncode != 0:
        print("Validation command failed.")
        return None

    summary_path = FOLD_DIR / "validation" / "summary.json"
    if not summary_path.exists():
        print(f"summary.json not found at {summary_path}")
        return None

    with open(summary_path) as f:
        return json.load(f)

def parse_summary(summary: dict) -> dict:
    """Extract per-sub-region DSC and HD95 from the nnU-Net summary JSON."""
    metrics = {}

    mean = summary.get("mean", {})
    for class_name, vals in mean.items():
        if isinstance(vals, dict):
            metrics[class_name] = {
                "DSC":  round(vals.get("Dice", 0), 4),
                "HD95": round(vals.get("HD95", 0), 2),
            }
    return metrics

def print_results(epoch: int, checkpoint: str, pseudo: dict | None, real: dict | None):
    print("\n" + "=" * 60)
    print(f"  EVALUATION RESULTS — Epoch {epoch} ({checkpoint})")
    print("=" * 60)

    if pseudo:
        print("\n  Pseudo-Dice (validation patches, per class):")
        print(f"    NCR (label 1): {pseudo['NCR']:.4f}")
        print(f"    ED  (label 2): {pseudo['ED']:.4f}")
        print(f"    ET  (label 3): {pseudo['ET']:.4f}")
        avg = (pseudo['NCR'] + pseudo['ED'] + pseudo['ET']) / 3
        print(f"    Mean:          {avg:.4f}")
    else:
        print("\n  Pseudo-Dice: not found in logs for this epoch")

    if real:
        print("\n  Real DSC + HD95 (full 3D inference, 74 validation cases):")
        for label, vals in sorted(real.items()):
            print(f"    {label:30s}  DSC={vals['DSC']:.4f}   HD95={vals['HD95']:.2f} mm")
    else:
        print("\n  Real DSC: validation not run or failed")

    print("\n  Paste into methodology.md results table ↑")
    print("=" * 60 + "\n")

def main():
    parser = argparse.ArgumentParser(description="Evaluate nnU-Net 2D checkpoint")
    parser.add_argument("--epoch", type=int, required=True,
                        help="Training epoch to evaluate (used for logging only)")
    parser.add_argument("--checkpoint", default="checkpoint_latest.pth",
                        help="Checkpoint file name (default: checkpoint_latest.pth)")
    parser.add_argument("--pseudo-only", action="store_true",
                        help="Only parse pseudo-Dice from logs, skip full inference")
    args = parser.parse_args()

    set_env()

    pseudo = get_pseudo_dice_at_epoch(args.epoch)

    real = None
    if not args.pseudo_only:
        ckpt_path = FOLD_DIR / args.checkpoint
        if not ckpt_path.exists():
            print(f"Checkpoint not found: {ckpt_path}")
            print("Run with --pseudo-only to only parse log metrics.")
            sys.exit(1)
        summary = run_validation(args.checkpoint)
        if summary:
            real = parse_summary(summary)

    print_results(args.epoch, args.checkpoint, pseudo, real)

if __name__ == "__main__":
    main()
