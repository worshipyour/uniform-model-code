#!/usr/bin/env python3
"""Compare the original horizontal flip probability with fliplr=0 on SegmentPose."""

import argparse
from collections import deque
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
METRICS = (
    ("Box AP50", "metrics/mAP50(B)"),
    ("Box AP50–95", "metrics/mAP50-95(B)"),
    ("Mask AP50", "metrics/mAP50(M)"),
    ("Mask AP50–95", "metrics/mAP50-95(M)"),
    ("Pose AP50", "metrics/mAP50(P)"),
    ("Pose AP50–95", "metrics/mAP50-95(P)"),
    ("Pose Precision", "metrics/precision(P)"),
    ("Pose Recall", "metrics/recall(P)"),
)


def snapshot_checkpoint(source, target):
    """Give both arms the same bytes, even if another run later updates last.pt."""
    before = source.stat()
    shutil.copyfile(str(source), str(target))
    after = source.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        target.unlink()
        raise RuntimeError("Checkpoint changed during copy. Retry when it has finished writing.")
    digest = hashlib.sha256()
    with target.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def training_args(parsed, source_yaml):
    import yaml

    args = yaml.safe_load(source_yaml.read_text(encoding="utf-8"))
    if not isinstance(args, dict) or args.get("task") != "segment_pose":
        raise ValueError("Use args.yaml from the original segment_pose run.")
    flip = float(args.get("fliplr", 0.0))
    if not 0 < flip <= 1:
        raise ValueError("The original run must have 0 < fliplr <= 1 for this comparison.")
    if args.get("copy_paste", 0):
        print("Note: the original copy_paste setting is kept in both arms. It also mirrors instances.", flush=True)

    data = parsed.data or args.get("data")
    if not data or not Path(data).expanduser().is_file():
        raise ValueError("The original data YAML is unavailable. Pass its server path with --data.")
    batch = parsed.batch if parsed.batch is not None else args.get("batch")
    if not isinstance(batch, int) or batch < 1:
        raise ValueError("Pass a fixed positive --batch so both arms use the same batch size.")

    for key in ("save_dir", "model", "mode", "cfg"):
        args.pop(key, None)
    # An empty GPU device preserves the mask instead of letting this fork replace it.
    args.update(data=str(Path(data).expanduser().resolve()), batch=batch,
                device="cpu" if parsed.device == "cpu" else "",
                epochs=parsed.epochs, resume=False, val=True, save=True, patience=0, exist_ok=False)
    if parsed.no_amp:
        args["amp"] = False
    return args


def cuda_mask(device):
    if device == "cpu":
        return "-1"
    inherited = os.environ.get("CUDA_VISIBLE_DEVICES")
    if inherited is None:
        return device
    visible = inherited.split(",")
    index = int(device)
    if index >= len(visible) or visible[index].strip() in ("", "-1"):
        raise ValueError(f"GPU index {device} is outside CUDA_VISIBLE_DEVICES={inherited!r}.")
    return visible[index].strip()


def train_job(path):
    job = json.loads(Path(path).read_text(encoding="utf-8"))
    # The fork probes CUDA while importing its model modules. Set the mask first.
    os.environ["CUDA_VISIBLE_DEVICES"] = job["cuda_visible_devices"]
    import torch

    if job["training_args"]["device"] != "cpu" and (
        not torch.cuda.is_available() or torch.cuda.device_count() != 1
    ):
        raise RuntimeError(f"Expected one usable CUDA device with mask {job['cuda_visible_devices']!r}.")
    from ultralytics import YOLO

    model = YOLO(job["checkpoint"])
    if model.task != "segment_pose":
        raise ValueError("The starting checkpoint must already have the SegmentPose head.")
    model.train(**job["training_args"])


def last_metrics(csv_path, epochs):
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream, skipinitialspace=True))
    if len(rows) != epochs:
        raise ValueError(f"Expected {epochs} epochs in {csv_path}, found {len(rows)}.")
    row = {key.strip(): value for key, value in rows[-1].items()}
    result = {title: float(row[key]) for title, key in METRICS}
    if any(not math.isfinite(value) for value in result.values()):
        raise ValueError(f"Non-finite validation metric in {csv_path}.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", required=True, type=Path, help="Directory with the original args.yaml and weights/")
    parser.add_argument("--checkpoint", type=Path, help="Default: weights/last.pt under --from-run")
    parser.add_argument("--epochs", type=int, default=10, help="New epochs per arm")
    parser.add_argument("--device", required=True, help="One device shared by both arms, for example 0")
    parser.add_argument("--batch", type=int, help="Fixed batch override for both arms")
    parser.add_argument("--data", type=Path, help="Data YAML override for both arms")
    parser.add_argument("--no-amp", action="store_true",
                        help="Use FP32 in both arms when the AMP check weights are unavailable")
    parsed = parser.parse_args()
    if parsed.epochs < 1 or not (parsed.device.isdecimal() or parsed.device == "cpu"):
        parser.error("Use positive --epochs and a single GPU index or cpu for --device.")

    source = parsed.from_run.expanduser().resolve()
    source_yaml = source / "args.yaml"
    checkpoint = (parsed.checkpoint or source / "weights" / "last.pt").expanduser().resolve()
    if not checkpoint.is_file() or checkpoint.suffix != ".pt":
        raise FileNotFoundError(f"Missing SegmentPose .pt checkpoint: {checkpoint}")
    common = training_args(parsed, source_yaml)
    visible_device = cuda_mask(parsed.device)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d_%H%M%S_%f")
    output = ROOT / "runs" / "pose_flip_ab" / stamp
    output.mkdir(parents=True)
    shutil.copyfile(str(source_yaml), str(output / "source_args.yaml"))
    snapshot = output / "start.pt"
    digest = snapshot_checkpoint(checkpoint, snapshot)
    print(f"Output: {output}\nStarting checkpoint SHA-256: {digest}\nCUDA_VISIBLE_DEVICES={visible_device}", flush=True)
    if parsed.no_amp:
        print(f"AMP disabled for both arms; batch={common['batch']}", flush=True)

    scores = {}
    for name, flip in (("control", common["fliplr"]), ("no_flip", 0.0)):
        args = dict(common, project=str(output), name=name, fliplr=flip)
        job_path = output / f"{name}.json"
        job_path.write_text(json.dumps({"checkpoint": str(snapshot), "sha256": digest,
                                        "cuda_visible_devices": visible_device,
                                        "training_args": args}, indent=2), encoding="utf-8")
        log_path = output / f"{name}.log"
        print(f"{name}: fliplr={flip}, log: {log_path}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--train-job", str(job_path)],
                                    cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            with log_path.open(encoding="utf-8", errors="replace") as log:
                print("".join(deque(log, maxlen=60)), end="", file=sys.stderr)
            raise SystemExit(f"{name} failed with exit code {result.returncode}. Full log: {log_path}")
        scores[name] = last_metrics(output / name / "results.csv", parsed.epochs)

    table = [f"# Pose flip comparison after {parsed.epochs} new epochs", "",
             f"Common options: batch={common['batch']}, amp={common.get('amp', 'default')}", "",
             "| Metric | Original flip | No horizontal flip | Δ (percentage points) |",
             "|---|---:|---:|---:|"]
    for metric, _ in METRICS:
        a, b = scores["control"][metric], scores["no_flip"][metric]
        table.append(f"| {metric} | {100*a:.2f}% | {100*b:.2f}% | {100*(b-a):+.2f} |")
    report = "\n".join(table) + "\n"
    (output / "comparison.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--train-job":
        train_job(sys.argv[2])
    else:
        main()
