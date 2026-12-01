"""Record a labelled pilot clip from the webcam (labels are written automatically, one per frame).

  python record_clip.py --subject A --condition normal --kind alert
  python record_clip.py --subject A --condition normal --kind drowsy

kind=alert  : act normally (look at the camera, blink normally, glance around sometimes)  -> label 0
kind=drowsy : ACT drowsy (slow heavy blinks, eyes closed 1-3 s, head nods)               -> label 1
Each run saves data/<subject>_<condition>_<kind>_NN.avi + .txt (labels) and appends a row to data/manifest.csv.
IMPORTANT: this is SIMULATED drowsiness by volunteers. State that clearly in the report/slides.
Press q during recording to cancel (nothing is saved).
"""
import cv2   # keep cv2 first (see demo.py note); this script uses no pandas / sklearn
import argparse, csv, os, sys, time, traceback

REC_FPS = 10.0
PROMPTS = {
    "alert": [(0, 99, "ALERT: look at the camera, blink normally, glance around now and then")],
    "drowsy": [(0, 4, "ACT DROWSY: slow, heavy blinks"),
               (4, 8, "Close your eyes ~2 seconds, open, repeat"),
               (8, 12, "Eyes half-closed, let your head nod down slightly")],
}


def prompt_for(kind, t):
    ph = PROMPTS[kind]
    if kind == "drowsy":
        t = t % 12
    for a, b, txt in ph:
        if a <= t < b:
            return txt
    return ph[-1][2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True); ap.add_argument("--condition", default="normal")
    ap.add_argument("--kind", choices=["alert", "drowsy"], required=True)
    ap.add_argument("--seconds", type=int, default=60); ap.add_argument("--countdown", type=int, default=5)
    ap.add_argument("--cam", type=int, default=0); ap.add_argument("--out", default="data")
    ap.add_argument("--video", default=None, help="testing only: read frames from a file instead of the webcam")
    ap.add_argument("--no-window", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.video:
        cap = cv2.VideoCapture(a.video)
    else:
        cap = cv2.VideoCapture(a.cam, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(a.cam)
        if not cap.isOpened():
            cap = cv2.VideoCapture(a.cam)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera/video. Close other apps using the camera, or try --cam 1.")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    label = 1 if a.kind == "drowsy" else 0

    k = 1
    while os.path.exists(os.path.join(a.out, f"{a.subject}_{a.condition}_{a.kind}_{k:02d}.avi")):
        k += 1
    stem = os.path.join(a.out, f"{a.subject}_{a.condition}_{a.kind}_{k:02d}")

    writer, labels, n_read = None, [], 0
    t0, last_write, rec_t0 = time.perf_counter(), -1.0, None
    print(f"Subject {a.subject}, {a.kind}. Recording starts after a {a.countdown}s countdown. Press q to cancel.", flush=True)
    cancelled = False
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n_read += 1
        now = (n_read / src_fps) if a.video else (time.perf_counter() - t0)
        rec_t = now - a.countdown
        view = frame.copy()
        if rec_t < 0:
            txt, col = f"GET READY... {int(-rec_t) + 1}", (0, 165, 255)
        else:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(stem + ".avi", cv2.VideoWriter_fourcc(*"MJPG"), REC_FPS, (w, h))
                print("RECORDING", flush=True)
            if rec_t - last_write >= 1.0 / REC_FPS - 1e-6:       # write at a fixed 10 FPS so timing is true
                writer.write(frame); labels.append(str(label)); last_write = rec_t
            txt, col = f"REC {int(rec_t)}/{a.seconds}s  " + prompt_for(a.kind, rec_t), (0, 0, 255)
            if rec_t >= a.seconds:
                break
        if not a.no_window:
            cv2.rectangle(view, (0, 0), (view.shape[1], 46), (20, 20, 20), -1)
            cv2.putText(view, txt, (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
            cv2.imshow("record_clip (q = cancel)", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                cancelled = True; break
    cap.release()
    if writer is not None:
        writer.release()
    if not a.no_window:
        cv2.destroyAllWindows()
    if cancelled or not labels:
        for ext in (".avi",):
            if os.path.exists(stem + ext): os.remove(stem + ext)
        raise SystemExit("Cancelled or nothing recorded; nothing saved.")
    open(stem + ".txt", "w").write("".join(labels))
    mpath = os.path.join(a.out, "manifest.csv")
    new = not os.path.exists(mpath)
    with open(mpath, "a", newline="") as fh:
        w = csv.writer(fh)
        if new: w.writerow(["video_path", "subject", "condition", "label_path"])
        w.writerow([stem + ".avi", a.subject, a.condition, stem + ".txt"])
    print(f"saved {stem}.avi  ({len(labels)} frames, label={label}); manifest updated: {mpath}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc(); sys.exit(1)
