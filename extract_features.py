"""Step 1: turn videos into per-frame feature files.

Usage:
  python extract_features.py --manifest manifest.csv --out features

manifest.csv columns (header required):
  video_path   path to the video file
  subject      subject id (used for the subject-level split)
  condition    e.g. bare, glasses, sunglasses_day, night  (optional, used for the breakdown table)
  label        0 = alert, 1 = drowsy for the WHOLE video          (use this OR label_path)
  label_path   text file with one 0/1 per frame (digits, optionally separated by whitespace/commas)

NOTE: check the annotation format of your copy of NTHU-DDD and adapt parse_label_file() if needed.
"""
# cv2 / mediapipe are imported first on purpose: on some Windows setups importing
# pandas first made the process exit silently. This file avoids pandas and tqdm entirely.
import cv2
import mediapipe as mp  # noqa: F401
import argparse, csv, os, re, sys, traceback
import numpy as np
import config as C
from features import make_face_mesh, frame_to_features


def log(*a):
    print(*a, flush=True)


def parse_label_file(path):
    txt = open(path).read()
    return np.array([int(c) for c in re.findall(r"[01]", txt)], dtype=np.int8)


def process_video(path, face_mesh):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"OpenCV could not open video: {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = src_fps / C.SAMPLE_FPS
    feats, src_idx, last, i, next_take = [], [], None, 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i >= next_take:
            f = frame_to_features(face_mesh, frame, last)
            feats.append(f); src_idx.append(i); last = f
            next_take += step
        i += 1
        if i % 200 == 0:
            log(f"    frame {i}")
    cap.release()
    return np.array(feats, dtype=np.float32), np.array(src_idx), src_fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default=C.FEATURE_DIR)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(a.manifest, newline="", encoding="utf-8-sig") as fh:
        rows_in = list(csv.DictReader(fh))
    log(f"manifest: {len(rows_in)} videos")
    face_mesh = make_face_mesh()
    rows_out = []
    for k, r in enumerate(rows_in):
        vid = f"v{k:04d}"
        log(f"[{k + 1}/{len(rows_in)}] {r['video_path']}")
        try:
            feats, idx, fps = process_video(r["video_path"], face_mesh)
        except Exception:
            traceback.print_exc(); log("  skipped (error above)"); continue
        if len(feats) == 0:
            log("  skipped: no frames read"); continue
        lp = (r.get("label_path") or "").strip()
        if lp:
            per_frame = parse_label_file(lp)
            labels = per_frame[np.clip(idx, 0, len(per_frame) - 1)]
        else:
            labels = np.full(len(feats), int(r["label"]), dtype=np.int8)
        np.savez_compressed(os.path.join(a.out, vid + ".npz"), feats=feats, labels=labels, fps=C.SAMPLE_FPS)
        rows_out.append((vid, str(r["subject"]), str(r.get("condition") or "unknown"), len(feats)))
    with open(os.path.join(a.out, "index.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video_id", "subject", "condition", "n_frames"])
        w.writerows(rows_out)
    log(f"done: {len(rows_out)} videos -> {a.out}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)