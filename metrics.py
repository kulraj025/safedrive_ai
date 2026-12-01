"""Window-level metrics, threshold selection, and alert-event metrics (false alarms/hour, latency)."""
import numpy as np
import config as C


def pick_threshold(y_val, p_val):
    from sklearn.metrics import f1_score
    """Choose the decision threshold on VALIDATION data only (max F1). Lock it before testing."""
    best_t, best_f = 0.5, -1
    for t in np.linspace(0.05, 0.95, 91):
        f = f1_score(y_val, p_val >= t, zero_division=0)
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def window_metrics(y, p, thr):
    from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn), threshold=thr)


def moving_average(p, k):
    if k <= 1:
        return p.copy()
    c = np.cumsum(np.insert(p, 0, 0.0))
    out = np.empty_like(p, dtype=float)
    for i in range(len(p)):
        lo = max(0, i - k + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def event_metrics(y, p, thr, vid, t, k=C.SMOOTH_K):
    """Alert events from SMOOTHED probabilities, evaluated per video in time order.
    - false_alarms_per_hour: alert onsets that start while the true state is alert / hours of alert driving
    - detection_rate: share of true drowsy segments that trigger an alert inside the segment
    - mean_latency_s: seconds from segment start to first alert (detected segments only)
    """
    fa, alert_secs, seg_total, seg_det, lats = 0, 0.0, 0, 0, []
    for v in np.unique(vid):
        m = vid == v
        order = np.argsort(t[m])
        yy, pp, tt = y[m][order], p[m][order], t[m][order]
        alert = moving_average(pp, k) >= thr
        onset = alert & ~np.concatenate([[False], alert[:-1]])
        fa += int(np.sum(onset & (yy == 0)))
        alert_secs += float(np.sum(yy == 0)) * C.STRIDE_SEC
        i = 0
        while i < len(yy):                       # contiguous drowsy segments
            if yy[i] == 1:
                j = i
                while j < len(yy) and yy[j] == 1: j += 1
                seg_total += 1
                hit = np.where(alert[i:j])[0]
                if len(hit):
                    seg_det += 1; lats.append(float(tt[i + hit[0]] - tt[i]) + C.WINDOW_SEC)
                i = j
            else:
                i += 1
    hours = max(alert_secs / 3600.0, 1e-9)
    return dict(false_alarms_per_hour=fa / hours, detection_rate=(seg_det / seg_total) if seg_total else float("nan"),
                mean_latency_s=float(np.mean(lats)) if lats else float("nan"),
                n_drowsy_segments=seg_total, k=k)


def by_condition(y, p, thr, cond):
    from sklearn.metrics import recall_score
    out = {}
    for c in np.unique(cond):
        m = cond == c
        if m.sum() and y[m].sum():
            out[str(c)] = dict(recall=float(recall_score(y[m], p[m] >= thr, zero_division=0)),
                               n=int(m.sum()))
        else:
            out[str(c)] = dict(recall=float("nan"), n=int(m.sum()))
    return out