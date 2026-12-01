# SafeDrive AI: Drowsiness Detection with Temporal Facial Cues

Compares three models on **unseen subjects**:
1. **Frame-level baseline**: classifies a single frame (no temporal context)
2. **Random Forest**: engineered statistics over a 3 s window (PERCLOS, closure duration, blink count, yawn, head pose)
3. **LSTM**: reads the ordered per-frame feature sequence (proposed temporal model)

## Setup
```bash
pip install -r requirements.txt
```

## Run (real data)
1. Get NTHU-DDD (check access/licence) and write `manifest.csv`:
   ```
   video_path,subject,condition,label_path
   data/001/glasses/night_yawning.avi,001,glasses_night,data/001/glasses/night_yawning_drowsiness.txt
   ```
   Use `label` (0/1 for the whole video) instead of `label_path` if you only have clip-level labels.
   **Check the annotation format of your dataset copy** and adapt `parse_label_file()` in `extract_features.py`.
2. `python extract_features.py --manifest manifest.csv --out features`
3. `python train.py --features features` (add `--no-lstm` if PyTorch is not installed)
4. Results land in `results/` (`results_table.md` fills slides 13-14, plus `comparison.png`, `confusion_matrix.png`).
5. Demo: `python demo.py --model rf` (or `--model lstm`, or `--video clip.mp4`). Note the printed FPS for the slides.

## Smoke test (no dataset needed)
```bash
python make_synthetic.py --out features_synth
python train.py --features features_synth
```
**Synthetic numbers are for checking the code only. Never put them on the slides.**

## Evaluation protocol (what to say in the talk)
- Split **by subject** (train/val/test have no subject in common); frames of one video never straddle splits.
- Per-driver normalisation uses only unlabeled frames (a calibration step), so no label leakage.
- Decision threshold chosen on **validation** (max F1), **locked**, then the test set is evaluated once.
- Alerts use the moving average over `SMOOTH_K` windows. Reported: false alarms/hour, detection rate, detection latency.
- Metrics: accuracy, precision, recall, F1, confusion matrix, recall per condition, ms/window, end-to-end FPS (from `demo.py`).

## Files
`config.py` settings · `features.py` EAR/MAR/head pose · `extract_features.py` video→features · `dataset.py` windows, split, stats ·
`metrics.py` metrics + alert events · `models.py` LSTM · `train.py` experiment · `demo.py` live demo · `make_synthetic.py` smoke test
