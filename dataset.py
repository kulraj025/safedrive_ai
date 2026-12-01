"""Loading, per-subject normalisation, windowing, subject-level split, window statistics."""
import os
import numpy as np
import config as C

I = C.F_IDX


def load_videos(feat_dir=C.FEATURE_DIR):
    import pandas as pd   # imported lazily: the live demo must not load pandas next to MediaPipe
    idx = pd.read_csv(os.path.join(feat_dir, "index.csv"), dtype={"subject": str})
    vids = []
    for _, r in idx.iterrows():
        z = np.load(os.path.join(feat_dir, r.video_id + ".npz"))
        vids.append(dict(id=r.video_id, subject=r.subject, condition=r.condition,
                         feats=z["feats"].astype(np.float32), labels=z["labels"].astype(np.int8)))
    return vids


def subject_baselines(vids):
    """Unsupervised per-subject baseline (median over all frames where a face was found).
    Uses NO labels, so it is legitimate to compute for test subjects too (a calibration step)."""
    base = {}
    for s in sorted({v["subject"] for v in vids}):
        f = np.concatenate([v["feats"] for v in vids if v["subject"] == s])
        f = f[f[:, I["face_found"]] > 0.5]
        if len(f) == 0:
            f = np.concatenate([v["feats"] for v in vids if v["subject"] == s])
        base[s] = dict(ear=float(np.median(f[:, I["ear_mean"]])) + 1e-6,
                       pose=np.median(f[:, [I["pitch"], I["yaw"], I["roll"]]], axis=0))
    return base


def normalise(feats, base):
    f = feats.copy()
    for n in ("ear_l", "ear_r", "ear_mean"):
        f[:, I[n]] /= base["ear"]
    f[:, [I["pitch"], I["yaw"], I["roll"]]] -= base["pose"]
    return f


def split_subjects(vids, seed=C.SEED):
    subs = sorted({v["subject"] for v in vids})
    rng = np.random.RandomState(seed)
    rng.shuffle(subs)
    n = len(subs)
    n_test = max(1, round(n * C.TEST_SUBJECT_FRACTION))
    n_val = max(1, round(n * C.VAL_SUBJECT_FRACTION))
    test, val, train = subs[:n_test], subs[n_test:n_test + n_val], subs[n_test + n_val:]
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    return dict(train=train, val=val, test=test)


def make_windows(v, base):
    """Slide a window of C.T frames with step C.STRIDE over one (normalised) video.
    Returns X (n,T,F), y (n,), t_start_sec (n,), last_frame_idx (n,)."""
    f = normalise(v["feats"], base[v["subject"]])
    lab = v["labels"]
    X, y, t, last = [], [], [], []
    for s in range(0, len(f) - C.T + 1, C.STRIDE):
        X.append(f[s:s + C.T])
        y.append(int(lab[s:s + C.T].mean() > C.WINDOW_LABEL_THRESHOLD))
        t.append(s / C.SAMPLE_FPS); last.append(s + C.T - 1)
    if not X:
        return (np.zeros((0, C.T, C.N_FEATURES), np.float32), np.zeros(0, int), np.zeros(0), np.zeros(0, int))
    return np.stack(X), np.array(y), np.array(t), np.array(last)


def build_split(vids, subjects, base):
    """Return dict with windows plus bookkeeping (video id, condition, time) for one split."""
    Xs, ys, vid_ids, conds, ts, F_last, F_lab = [], [], [], [], [], [], []
    for v in vids:
        if v["subject"] not in subjects:
            continue
        X, y, t, last = make_windows(v, base)
        if len(X) == 0:
            continue
        Xs.append(X); ys.append(y); ts.append(t)
        vid_ids += [v["id"]] * len(y); conds += [v["condition"]] * len(y)
        # frame-level samples (for the single-frame baseline)
        fn = normalise(v["feats"], base[v["subject"]])
        F_last.append(fn); F_lab.append(v["labels"])
    out = dict(X=np.concatenate(Xs), y=np.concatenate(ys), t=np.concatenate(ts),
               vid=np.array(vid_ids), cond=np.array(conds))
    out["frames"] = np.concatenate(F_last); out["frame_labels"] = np.concatenate(F_lab)
    return out


# ---------------- window statistics for the Random Forest -------------------
def _runs(mask):
    """Lengths of consecutive True runs."""
    lens, c = [], 0
    for m in mask:
        if m: c += 1
        elif c: lens.append(c); c = 0
    if c: lens.append(c)
    return lens


STAT_NAMES = ["ear_mean", "ear_std", "ear_min", "ear_max", "perclos", "n_closures",
              "longest_closure", "mean_closure", "n_long_closures", "ear_slope",
              "mar_mean", "mar_max", "yawn_frac", "pitch_mean", "pitch_std",
              "yaw_std", "roll_std", "face_missing_frac"]


def window_stats(X):
    """X: (n,T,F) -> (n, len(STAT_NAMES)) engineered temporal statistics."""
    out = []
    tt = np.arange(C.T)
    for w in X:
        ear = w[:, I["ear_mean"]]; mar = w[:, I["mar"]]
        closed = ear < C.EAR_CLOSED
        r = _runs(closed)
        out.append([
            ear.mean(), ear.std(), ear.min(), ear.max(), closed.mean(), len(r),
            max(r) if r else 0, np.mean(r) if r else 0,
            sum(1 for x in r if x >= C.LONG_CLOSURE_FRAMES), np.polyfit(tt, ear, 1)[0],
            mar.mean(), mar.max(), (mar > C.YAWN_MAR).mean(),
            w[:, I["pitch"]].mean(), w[:, I["pitch"]].std(),
            w[:, I["yaw"]].std(), w[:, I["roll"]].std(), 1 - w[:, I["face_found"]].mean()])
    return np.nan_to_num(np.array(out, dtype=np.float32))