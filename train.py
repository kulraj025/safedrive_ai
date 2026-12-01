"""Step 2: train + evaluate the three models with a strict protocol.

  * subject-level split (no subject appears in more than one of train/val/test)
  * decision threshold picked on VALIDATION data, then locked
  * test set evaluated exactly once

Usage:  python train.py [--features features] [--no-lstm]
Outputs in results/: results.json, results_table.md, confusion_matrix.png, comparison.png
"""
import argparse, json, os, time
import numpy as np
import joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import config as C
import dataset as D
import metrics as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=C.FEATURE_DIR)
    ap.add_argument("--no-lstm", action="store_true")
    a = ap.parse_args()
    os.makedirs(C.MODEL_DIR, exist_ok=True); os.makedirs(C.RESULT_DIR, exist_ok=True)
    np.random.seed(C.SEED)

    vids = D.load_videos(a.features)
    base = D.subject_baselines(vids)
    sp = D.split_subjects(vids)
    print("subjects  train/val/test =", len(sp["train"]), len(sp["val"]), len(sp["test"]))
    S = {k: D.build_split(vids, sp[k], base) for k in ("train", "val", "test")}
    for k, s in S.items():
        print(f"{k:5s} windows={len(s['y']):6d}  drowsy={s['y'].mean():.2%}")
    for k in S:
        S[k]["stats"] = D.window_stats(S[k]["X"])

    probs = {}   # name -> {"val": p, "test": p, "ms": inference ms per window}
    t0 = lambda: time.perf_counter()

    # ---- 1) frame-level baseline: one frame, no temporal context ----------
    fr = S["train"]["frames"]; fl = S["train"]["frame_labels"]
    ok = fr[:, C.F_IDX["face_found"]] > 0.5
    fr, fl = fr[ok], fl[ok]
    if len(fr) > 300_000:
        sel = np.random.choice(len(fr), 300_000, replace=False); fr, fl = fr[sel], fl[sel]
    frame_m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced"))
    frame_m.fit(fr, fl)
    last = lambda X: X[:, -1, :]
    s = t0(); pt = frame_m.predict_proba(last(S["test"]["X"]))[:, 1]; ms = (t0() - s) / len(pt) * 1000
    probs["Frame-level (single frame)"] = dict(val=frame_m.predict_proba(last(S["val"]["X"]))[:, 1], test=pt, ms=ms)
    joblib.dump(frame_m, os.path.join(C.MODEL_DIR, "frame.joblib"))

    # ---- 2) Random Forest on window statistics ----------------------------
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                n_jobs=-1, random_state=C.SEED)
    rf.fit(S["train"]["stats"], S["train"]["y"])
    s = t0(); pt = rf.predict_proba(S["test"]["stats"])[:, 1]; ms = (t0() - s) / len(pt) * 1000
    probs["Random Forest (window stats)"] = dict(val=rf.predict_proba(S["val"]["stats"])[:, 1], test=pt, ms=ms)
    joblib.dump(rf, os.path.join(C.MODEL_DIR, "rf.joblib"))
    imp = sorted(zip(D.STAT_NAMES, rf.feature_importances_), key=lambda x: -x[1])

    # ---- 3) LSTM on the ordered sequence ----------------------------------
    if not a.no_lstm:
        from models import LSTMModel
        print("training LSTM ...")
        lstm = LSTMModel().fit(S["train"]["X"], S["train"]["y"], S["val"]["X"], S["val"]["y"])
        s = t0(); pt = lstm.predict_proba(S["test"]["X"]); ms = (t0() - s) / len(pt) * 1000
        probs["LSTM (temporal, proposed)"] = dict(val=lstm.predict_proba(S["val"]["X"]), test=pt, ms=ms)
        lstm.save(os.path.join(C.MODEL_DIR, "lstm.pt"))

    # ---- evaluation: threshold from VAL, locked, applied once to TEST -----
    res, thresholds = {}, {}
    for name, p in probs.items():
        thr = M.pick_threshold(S["val"]["y"], p["val"]); thresholds[name] = thr
        r = M.window_metrics(S["test"]["y"], p["test"], thr)
        r.update(M.event_metrics(S["test"]["y"], p["test"], thr, S["test"]["vid"], S["test"]["t"]))
        r["inference_ms_per_window"] = p["ms"]
        r["by_condition"] = M.by_condition(S["test"]["y"], p["test"], thr, S["test"]["cond"])
        res[name] = r
    json.dump(dict(split=sp, thresholds=thresholds, results=res,
                   rf_feature_importance=imp, config=dict(T=C.T, STRIDE=C.STRIDE, SMOOTH_K=C.SMOOTH_K,
                                                          SAMPLE_FPS=C.SAMPLE_FPS)),
              open(os.path.join(C.RESULT_DIR, "results.json"), "w"), indent=2, default=float)
    json.dump(dict(rf_threshold=thresholds.get("Random Forest (window stats)"),
                   lstm_threshold=thresholds.get("LSTM (temporal, proposed)")),
              open(os.path.join(C.MODEL_DIR, "thresholds.json"), "w"))

    # ---- table for the slides (slide 13) ----------------------------------
    f = lambda v, p=3: "n/a" if v != v else f"{v:.{p}f}"
    L = ["| Model | Accuracy | Precision | Recall | F1 | False alarms/h | Latency (s) | Detect. rate | ms/window |",
         "|---|---|---|---|---|---|---|---|---|"]
    for n, r in res.items():
        L.append(f"| {n} | {f(r['accuracy'])} | {f(r['precision'])} | {f(r['recall'])} | {f(r['f1'])} | "
                 f"{f(r['false_alarms_per_hour'],1)} | {f(r['mean_latency_s'],1)} | {f(r['detection_rate'],2)} | "
                 f"{f(r['inference_ms_per_window'],3)} |")
    L += ["", "Recall by condition (slide 14):", "", "| Model | " + " | ".join(sorted({c for r in res.values() for c in r['by_condition']})) + " |"]
    conds = sorted({c for r in res.values() for c in r["by_condition"]})
    L.append("|---|" + "---|" * len(conds))
    for n, r in res.items():
        L.append(f"| {n} | " + " | ".join(f(r["by_condition"].get(c, {}).get("recall", float("nan")), 2) for c in conds) + " |")
    L += ["", "Top Random Forest features: " + ", ".join(f"{n} ({v:.2f})" for n, v in imp[:6])]
    open(os.path.join(C.RESULT_DIR, "results_table.md"), "w").write("\n".join(L))
    print("\n".join(L))

    # ---- plots ------------------------------------------------------------
    names = list(res)
    fig, ax = plt.subplots(figsize=(8, 4)); w = 0.25
    for j, m in enumerate(["precision", "recall", "f1"]):
        ax.bar(np.arange(len(names)) + j * w, [res[n][m] for n in names], w, label=m)
    ax.set_xticks(np.arange(len(names)) + w); ax.set_xticklabels([n.split(" (")[0] for n in names])
    ax.set_ylim(0, 1); ax.legend(); ax.set_title("Test-set comparison (unseen subjects)")
    fig.tight_layout(); fig.savefig(os.path.join(C.RESULT_DIR, "comparison.png"), dpi=150); plt.close(fig)
    best = max(res, key=lambda n: res[n]["f1"]); r = res[best]
    cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.5)); ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm): ax.text(j, i, int(v), ha="center", va="center")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["alert", "drowsy"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["alert", "drowsy"])
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(best.split(" (")[0])
    fig.tight_layout(); fig.savefig(os.path.join(C.RESULT_DIR, "confusion_matrix.png"), dpi=150); plt.close(fig)
    print("\nbest by F1:", best, "| files in", C.RESULT_DIR)


if __name__ == "__main__":
    main()
