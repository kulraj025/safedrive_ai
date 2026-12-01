"""Step 3: live demo (webcam or video file): calibration -> sliding window -> smoothing -> alert overlay.

  python demo.py --model rule                # works immediately, no training needed
  python demo.py --model rf                  # Random Forest trained by train.py
  python demo.py --model lstm                # LSTM trained by train.py
  python demo.py --model rule --video clip.mp4
Keys: q = quit, m = mute.   First CALIB_SEC seconds: look at the camera with eyes naturally open.

Warning logic (same for rule / rf / lstm):
  ALERT    -> no warning
  DROWSY   -> warning sound + red banner. Entered when the model (or the rule) says drowsy on 2 consecutive predictions,
              or when the eyes stay closed >= SLEEPY_CLOSURE_S (backstop).
  RECOVERY -> entered as soon as the eyes are naturally open for RECOVER_START_S (the warning stops immediately,
              without waiting for the 3 s window / smoothing), ALERT after RECOVER_CONFIRM_S.
The window and smoothing are cleared when recovery starts, so stale predictions cannot keep or re-trigger the warning.

'rule' = transparent rule-based baseline (eyes closed for >= RULE_CLOSED_SEC seconds, or PERCLOS > 40%).
It is NOT a trained model; use rf / lstm (trained on real data) for the reported results.
At the end the demo prints the average end-to-end FPS (use it for the FPS column on the slides).
"""
# cv2 / mediapipe first: importing pandas or sklearn before them made the process exit silently on some Windows setups.
import cv2
import mediapipe as mp  # noqa: F401
import argparse, json, os, sys, time, collections, traceback
import numpy as np
import config as C
from features import make_face_mesh, frame_to_features
from demo_states import Alarm, OpenTracker, OPEN_FRAC, RECOVER_START_S, RECOVER_CONFIRM_S, SLEEPY_CLOSURE_S

CALIB_SEC = 8
RULE_CLOSED_SEC = 1.5
RULE_PERCLOS = 0.40
CONFIRM_N = 2            # model must say "drowsy" on this many consecutive predictions before the warning starts
EPISODE_CLOSURE_S = 1.0  # a closure this long is an "episode": once it is over and the eyes are open, its stale window evidence is dropped


def log(*a):
    print(*a, flush=True)


def load_predictor(kind):
    """Return predict(window[T,F]) -> P(drowsy), threshold. For 'rule' returns (None, None)."""
    if kind == "rule":
        return None, None
    import joblib
    import dataset as D
    path = os.path.join(C.MODEL_DIR, "thresholds.json")
    if not os.path.exists(path):
        raise SystemExit("No trained models found. Run train.py first (or use --model rule).")
    thr = json.load(open(path))[f"{kind}_threshold"]
    if kind == "rf":
        mdl = joblib.load(os.path.join(C.MODEL_DIR, "rf.joblib"))
        return (lambda X: float(mdl.predict_proba(D.window_stats(X[None]))[0, 1])), thr
    from models import LSTMModel
    mdl = LSTMModel.load(os.path.join(C.MODEL_DIR, "lstm.pt"))
    return (lambda X: float(mdl.predict_proba(X[None])[0])), thr


def open_capture(a):
    if a.video:
        cap = cv2.VideoCapture(a.video)
    else:
        cap = cv2.VideoCapture(a.cam, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(a.cam)
        if not cap.isOpened():
            cap = cv2.VideoCapture(a.cam)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera/video. Close other apps using the camera, or try --cam 1.")
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["rule", "rf", "lstm"], default="rule")
    ap.add_argument("--video", default=None); ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--no-window", action="store_true", help="headless (benchmark / testing)")
    ap.add_argument("--no-sound", action="store_true")
    ap.add_argument("--open-frac", type=float, default=OPEN_FRAC, help="EAR share of your baseline that counts as naturally open")
    a = ap.parse_args()

    log("loading model:", a.model)
    predict, thr = load_predictor(a.model)
    cap = open_capture(a)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fm = make_face_mesh()
    log("camera/video opened. Look at the camera, eyes open, for the %d-second calibration. Press q to quit." % CALIB_SEC)

    import dataset as D
    import metrics as M
    calib, base = [], None
    buf = collections.deque(maxlen=C.T); probs = collections.deque(maxlen=C.SMOOTH_K)
    next_sample, last, since_pred = 0.0, None, 0
    closed_run, p_s, face_ok = 0.0, 0.0, True
    state, prev_state, confirm, muted, ep_max = "ALERT", "ALERT", 0, False, 0.0
    ot = OpenTracker(1.0 / C.SAMPLE_FPS, a.open_frac)
    alarm = Alarm(enabled=not a.no_sound)
    n_frames, t_wall = 0, time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n_frames += 1
        if n_frames == 1:
            log("first camera frame received:", frame.shape)
        # clock: video time for files (so calibration works on clips), wall time for the webcam
        now = (n_frames / src_fps) if a.video else (time.perf_counter() - t_wall)
        if now + 1e-6 >= next_sample:
            next_sample = now + 1.0 / C.SAMPLE_FPS
            f = frame_to_features(fm, frame, last); last = f
            face_ok = f[C.F_IDX["face_found"]] > 0.5
            if len(calib) == 0 and base is None and now < 1.0:
                log("first face result: face found =", bool(face_ok))
            if base is None:
                if face_ok: calib.append(f)
                if now >= CALIB_SEC and len(calib) >= 10:
                    base = D.subject_baselines([dict(subject="me", feats=np.array(calib))])["me"]
                    log("calibrated: baseline EAR = %.3f" % base["ear"])
            else:
                fn = D.normalise(f[None], base)[0]
                buf.append(fn); since_pred += 1
                ear_r = fn[C.F_IDX["ear_mean"]]
                closed = ear_r < C.EAR_CLOSED
                closed_run = closed_run + 1.0 / C.SAMPLE_FPS if closed else 0.0
                open_s = ot.update(ear_r)                              # how long the eyes have been naturally open
                ep_max = max(ep_max, closed_run)
                if state == "ALERT" and ep_max >= EPISODE_CLOSURE_S and open_s >= RECOVER_START_S:
                    # a long closure ended without a warning: drop its stale window/smoothing so it cannot cause a LATE alert
                    buf.clear(); probs.clear(); confirm, since_pred, p_s, ep_max = 0, 0, 0.0, 0.0
                drowsy_now = None                                      # None = no new evidence this sample
                if a.model == "rule":
                    perclos = float(np.mean([w[C.F_IDX["ear_mean"]] < C.EAR_CLOSED for w in buf]))
                    p_s = min(1.0, closed_run / RULE_CLOSED_SEC)
                    drowsy_now = closed_run >= RULE_CLOSED_SEC or (len(buf) == C.T and perclos > RULE_PERCLOS)
                else:
                    if len(buf) == C.T and since_pred >= C.STRIDE:
                        since_pred = 0
                        probs.append(predict(np.array(buf)))
                        p_s = float(M.moving_average(np.array(probs), C.SMOOTH_K)[-1])
                        confirm = confirm + 1 if p_s >= thr else 0
                    drowsy_now = confirm >= CONFIRM_N or closed_run >= SLEEPY_CLOSURE_S   # backstop while the window refills
                # ---- state machine: ALERT -> DROWSY -> RECOVERY -> ALERT ----
                if state == "ALERT":
                    if drowsy_now:
                        state = "DROWSY"
                elif state == "DROWSY":
                    if open_s >= RECOVER_START_S:                      # eyes naturally open again: warning off NOW
                        state = "RECOVERY"
                        buf.clear(); probs.clear(); confirm, since_pred, p_s, ep_max = 0, 0, 0.0, 0.0
                else:                                                  # RECOVERY
                    if drowsy_now:
                        state = "DROWSY"
                    elif open_s >= RECOVER_CONFIRM_S:
                        state = "ALERT"
                if state != prev_state:
                    log("[%.1fs] %s -> %s" % (now, prev_state, state))
                    prev_state = state
                alarm.set(0 if muted else (2 if state == "DROWSY" else 0))
        if not a.no_window:
            h, w = frame.shape[:2]
            if base is None:
                txt, col = "CALIBRATING - keep eyes open (%ds)" % max(0, int(CALIB_SEC - now)), (0, 165, 255)
            elif state == "DROWSY":
                txt, col = "POSSIBLE DROWSINESS - TAKE A BREAK", (0, 0, 255)
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), col, 12)
            elif state == "RECOVERY":
                txt, col = "Recovering...", (255, 190, 0)
            else:
                txt, col = "Alert", (0, 200, 0)
            cv2.rectangle(frame, (0, 0), (w, 50), (20, 20, 20), -1)
            cv2.putText(frame, txt, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
            info = "EAR %.2f   score %.2f" % (last[C.F_IDX["ear_mean"]] if last is not None else 0, p_s)
            if not face_ok: info += "   (no face found)"
            cv2.putText(frame, info, (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("SafeDrive AI  (q to quit)", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("m"):
                muted = not muted; alarm.set(0); log("muted" if muted else "sound on")
    dt = time.perf_counter() - t_wall
    cap.release(); alarm.close()
    if not a.no_window:
        cv2.destroyAllWindows()
    log("processed %d frames in %.1fs -> %.1f FPS end-to-end" % (n_frames, dt, n_frames / max(dt, 1e-9)))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc(); sys.exit(1)
