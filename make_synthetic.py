"""Generate SYNTHETIC per-frame features to smoke-test the pipeline (NOT real data, never report these numbers).

  python make_synthetic.py --out features_synth
  python train.py --features features_synth
"""
import argparse, os
import numpy as np, pandas as pd
import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="features_synth"); ap.add_argument("--subjects", type=int, default=20)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.RandomState(0)
conds = ["bare", "glasses", "sunglasses", "night"]
rows, k = [], 0
for s in range(a.subjects):
    base_ear = rng.uniform(0.24, 0.34)
    for cond in conds:
        n = C.SAMPLE_FPS * 240
        ear = base_ear + rng.normal(0, 0.012, n); lab = np.zeros(n, np.int8)
        noise = {"bare": 1, "glasses": 1.6, "sunglasses": 2.4, "night": 2.0}[cond]
        for _ in range(rng.randint(2, 4)):                       # blinks everywhere
            for b in rng.randint(0, n - 10, 12):
                ear[b:b + rng.randint(1, 3)] = base_ear * 0.3
        for st in rng.randint(100, n - 400, 2):                  # drowsy episodes: long, slow closures
            lab[st:st + 300] = 1
            for b in range(st, st + 300, 25):
                ear[b:b + rng.randint(5, 10)] = base_ear * 0.3
        ear += rng.normal(0, 0.01 * noise, n)
        mar = np.abs(rng.normal(0.15, 0.05, n)); mar[lab == 1] += rng.binomial(1, 0.05, (lab == 1).sum()) * 0.6
        pose = rng.normal(0, 3, (n, 3)) * (1 + 0.5 * lab[:, None])
        f = np.stack([ear + rng.normal(0, .005, n), ear + rng.normal(0, .005, n), ear, mar,
                      pose[:, 0], pose[:, 1], pose[:, 2], np.ones(n)], 1).astype(np.float32)
        vid = f"v{k:04d}"; k += 1
        np.savez_compressed(os.path.join(a.out, vid + ".npz"), feats=f, labels=lab, fps=C.SAMPLE_FPS)
        rows.append(dict(video_id=vid, subject=f"S{s:02d}", condition=cond, n_frames=n))
pd.DataFrame(rows).to_csv(os.path.join(a.out, "index.csv"), index=False)
print("synthetic features written to", a.out)
