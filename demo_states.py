"""SafeDrive AI - live multi-state driver monitor (webcam or video file).

  python -u demo_states.py                 # webcam
  python -u demo_states.py --video clip.mp4
Keys: q = quit   r = recalibrate   m = mute / unmute

States (from the driver's own calibrated baseline, using the pretrained MediaPipe face-landmark model):
  ALERT     active, normal blinking                                              -> no sound
  TIRED     'lazy': slow/heavy blinks, rising eye closure, repeated yawns        -> visual caution only, no sound
  DROWSY    eyes closed >= 1 s, or repeated long closures / head nods            -> WARNING SOUND
  SLEEPY    eyes closed >= 2 s (micro-sleep): escalation of DROWSY               -> LOUDER WARNING SOUND
  RECOVERY  eyes naturally open again after DROWSY/SLEEPY                        -> sound OFF, re-checking
Recovery is driven by the eyes themselves: eyes naturally open for RECOVER_START_S silences the warning, and
RECOVER_CONFIRM_S back to ALERT. The long look-back windows are cleared when recovery starts, so old evidence cannot
keep the warning on or re-trigger it.
These are transparent RULES on temporal facial cues, not a trained classifier, and the thresholds are
defaults that have not been validated on a dataset. Research prototype, NOT a safety system.
"""
# cv2 / mediapipe first (pandas/sklearn are never imported here: they made MediaPipe exit silently on some Windows PCs)
import cv2
import mediapipe as mp  # noqa: F401
import argparse, collections, csv, os, sys, threading, time, traceback
from datetime import datetime
import numpy as np
import config as C
from features import make_face_mesh, frame_to_features

I = C.F_IDX
RANK = {"ALERT": 0, "TIRED": 1, "DROWSY": 2, "SLEEPY": 3}                 # severity order (RECOVERY is handled separately)
STATE_ORDER = ["ALERT", "TIRED", "DROWSY", "SLEEPY", "RECOVERY"]
ALARM_LEVEL = {"ALERT": 0, "TIRED": 0, "RECOVERY": 0, "DROWSY": 2, "SLEEPY": 3}   # sound ONLY while drowsy


def alarm_level(state):
    """0 = silent, 2 = DROWSY double-beep, 3 = SLEEPY siren. The sound is a pure function of the current state."""
    return ALARM_LEVEL[state]
NAME = {"ALERT": "ACTIVE / ALERT", "TIRED": "LAZY / TIRED", "DROWSY": "DROWSY", "SLEEPY": "SLEEPY - WAKE UP!", "RECOVERY": "RECOVERING..."}
COLOR = {"ALERT": (0, 200, 0), "TIRED": (0, 215, 255), "DROWSY": (0, 140, 255), "SLEEPY": (0, 0, 255), "RECOVERY": (255, 190, 0)}  # BGR
ADVICE = {"ALERT": "Driver looks alert.",
          "TIRED": "Signs of tiredness. Plan a break soon.",
          "DROWSY": "DROWSINESS WARNING: find a safe place and rest.",
          "SLEEPY": "WAKE UP! Stop driving now.",
          "RECOVERY": "Eyes open again - confirming you are alert."}

# ---- thresholds (seconds / fractions); edit here or via command-line flags -------------------------
CLOSED_FRAC = 0.60        # eye counts as closed when EAR < 60% of the driver's own open-eye EAR
LONG_CLOSURE_S = 0.70     # a closure this long is a 'long closure' (not a normal blink)
SLEEPY_CLOSURE_S = 2.0
DROWSY_CLOSURE_S = 1.0
SLEEPY_PERCLOS10 = 0.50   # share of last 10 s with eyes closed
DROWSY_PERCLOS30 = 0.25   # share of last 30 s
TIRED_PERCLOS30 = 0.12
TIRED_BLINK_DUR_S = 0.40  # mean blink duration over last 60 s (needs >= 4 blinks)
DROWSY_LONGS_30 = 3       # long closures in last 30 s
DROWSY_NODS_30 = 2        # head nods in last 30 s
TIRED_YAWNS_60 = 2        # yawns in last 60 s
YAWN_MAR, YAWN_S = 0.50, 1.0
NOD_DEG, NOD_S = 15.0, 1.0
OPEN_FRAC = 0.70          # eye is "naturally open" at >= 70% of the driver's own open-eye EAR (closed is < CLOSED_FRAC = 60%)
BLINK_TOL_FRAMES = 2      # up to 2 non-open frames (0.2 s) are a normal blink and do not interrupt the open streak
RECOVER_START_S = 0.5     # eyes naturally open this long after DROWSY/SLEEPY -> warning OFF, state RECOVERY
RECOVER_CONFIRM_S = 1.5   # ... this long -> back to ALERT
TIRED_RELAX_S = 3.0       # TIRED (silent caution) -> ALERT hold
CALIB_S = 8


def log(*a):
    print(*a, flush=True)


def _wav(parts, rate=22050):
    """parts: list of (freq_hz, ms, volume) tones; freq 0 = silence. Returns WAV bytes (mono, 16-bit)."""
    import io, wave
    out = []
    for f, ms, vol in parts:
        n = int(rate * ms / 1000.0)
        if f == 0:
            out.append(np.zeros(n))
            continue
        t = np.arange(n) / rate
        y = vol * np.sin(2 * np.pi * f * t)
        k = min(n // 2, int(rate * 0.008))                      # 8 ms fade in/out, avoids clicks
        if k > 0:
            y[:k] *= np.linspace(0, 1, k); y[-k:] *= np.linspace(1, 0, k)
        out.append(y)
    data = (np.concatenate(out) * 32767).astype(np.int16).tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(data)
    return buf.getvalue()


class Alarm:
    """Warning sounds, played in a background thread so the video never stalls.
      DROWSY -> double beep every 2 seconds
      SLEEPY -> loud siren, repeated continuously
      every other state (ALERT, TIRED, RECOVERY) is SILENT. The chime is kept in the class but is no longer used.
    Uses winsound.PlaySound (in-memory WAV) first, which works on modern Windows; falls back to winsound.Beep, then the terminal bell."""
    CHIME = [(660, 180, 0.6), (0, 40, 0), (880, 260, 0.6)]
    DROWSY = [(1000, 250, 0.9), (0, 150, 0), (1000, 250, 0.9)]
    SIREN = [(1800, 180, 1.0), (2400, 180, 1.0)] * 2

    def __init__(self, enabled=True):
        self.enabled, self.level, self._stop, self.method = enabled, 0, False, None
        self.wav = {"chime": _wav(self.CHIME), "drowsy": _wav(self.DROWSY), "siren": _wav(self.SIREN)}
        self._chime_due = False
        threading.Thread(target=self._run, daemon=True).start()

    def set(self, level):
        if level < self.level:                      # warning must stop immediately when the state improves
            try:
                import winsound
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass
        self.level = level

    def chime(self):
        if self.enabled:
            self._chime_due = True

    def _play(self, name):
        """Play one sound (blocks until it ends, inside the alarm thread)."""
        try:
            import winsound
        except ImportError:
            print("", end="", flush=True); time.sleep(0.5); return
        try:
            winsound.PlaySound(self.wav[name], winsound.SND_MEMORY)
            if self.method is None:
                self.method = "PlaySound"; log("sound: using Windows PlaySound")
            return
        except Exception as e:
            if self.method != "Beep":
                log("sound: PlaySound failed (%s), trying Beep" % e)
        try:
            for f, ms, vol in {"chime": self.CHIME, "drowsy": self.DROWSY, "siren": self.SIREN}[name]:
                if f:
                    winsound.Beep(int(f), int(ms))
                else:
                    time.sleep(ms / 1000.0)
            if self.method is None:
                self.method = "Beep"; log("sound: using winsound.Beep")
        except Exception as e:
            if self.method != "bell":
                log("sound: Beep failed too (%s). Check Windows volume / output device." % e)
            self.method = "bell"
            print("", end="", flush=True); time.sleep(0.5)

    def _run(self):
        next_drowsy = 0.0
        while not self._stop:
            now = time.perf_counter()
            if self.enabled and self._chime_due:
                self._chime_due = False; self._play("chime")
            elif self.enabled and self.level >= 3:
                self._play("siren")
            elif self.enabled and self.level == 2 and now >= next_drowsy:
                self._play("drowsy"); next_drowsy = time.perf_counter() + 1.35   # ~2 s cycle incl. the 0.65 s sound
            else:
                time.sleep(0.05)

    def close(self):
        self._stop = True


def test_sound():
    log("Sound test - turn your volume up. You should hear two different warning sounds.")
    a = Alarm()
    for name, txt in (("drowsy", "1) DROWSY: double beep"), ("siren", "2) SLEEPY: loud siren")):
        log(txt); a._play(name); time.sleep(0.6)
    log("Sound method used:", a.method or "terminal bell only")
    a.close()


class OpenTracker:
    """How long the eyes have been 'naturally open' (EAR >= OPEN_FRAC of the driver's own baseline).
    A normal blink (up to BLINK_TOL_FRAMES non-open frames) does not interrupt the streak."""
    def __init__(self, dt, open_frac=None):
        self.dt, self.open, self.bad = dt, 0, 0
        self.open_frac = OPEN_FRAC if open_frac is None else open_frac

    def reset(self):
        self.open = self.bad = 0

    def update(self, ear_ratio):
        if ear_ratio >= self.open_frac:
            self.open += 1; self.bad = 0
        else:
            self.bad += 1
            if self.bad > BLINK_TOL_FRAMES:
                self.open = 0
        return self.open * self.dt


class Engine:
    """All the temporal logic. update() is called once per sampled frame (C.SAMPLE_FPS)."""
    def __init__(self, fps=C.SAMPLE_FPS, closed_frac=CLOSED_FRAC, open_frac=OPEN_FRAC):
        self.fps, self.dt, self.cf, self.open_frac = fps, 1.0 / fps, closed_frac, open_frac
        self.reset()

    def reset(self):
        n30, n10 = int(30 * self.fps), int(10 * self.fps)
        self.h30, self.h10 = collections.deque(maxlen=n30), collections.deque(maxlen=n10)
        self.run = 0
        self.blinks, self.longs, self.yawns, self.nods = (collections.deque() for _ in range(4))
        self.mouth_run = self.pose_run = 0
        self.mouth_on = self.pose_on = False
        self.state, self.lower_since = "ALERT", None
        self.no_face_run, self.t0 = 0, None
        self.base = None
        self.ot = OpenTracker(self.dt, self.open_frac)

    def calibrate(self, frames):
        f = np.array([x for x in frames if x[I["face_found"]] > 0.5])
        self.base = dict(ear=float(np.median(f[:, I["ear_mean"]])) + 1e-6,
                         pitch=float(np.median(f[:, I["pitch"]])))

    def _clear_episode(self):
        """Forget the evidence of the finished drowsy episode, so it can neither keep the warning on nor re-trigger it."""
        self.h30.clear(); self.h10.clear()
        self.blinks.clear(); self.longs.clear(); self.yawns.clear(); self.nods.clear()
        self.run = self.mouth_run = self.pose_run = 0
        self.mouth_on = self.pose_on = False

    @staticmethod
    def _purge(dq, t, horizon, key=lambda x: x):
        while dq and t - key(dq[0]) > horizon:
            dq.popleft()

    def update(self, f, t):
        if self.t0 is None:
            self.t0 = t
        if f[I["face_found"]] < 0.5:                        # no face: do not guess, just count how long
            self.no_face_run += 1
            return self.metrics(t)
        self.no_face_run = 0
        ear = f[I["ear_mean"]] / self.base["ear"]
        closed = bool(ear < self.cf)
        open_s = self.ot.update(ear)
        self.h30.append(closed); self.h10.append(closed)
        if closed:
            self.run += 1
        elif self.run:
            dur = self.run * self.dt
            self.blinks.append((t, dur))
            if dur >= LONG_CLOSURE_S:
                self.longs.append(t)
            self.run = 0
        # yawn: mouth open for >= YAWN_S
        if f[I["mar"]] > YAWN_MAR:
            self.mouth_run += 1
            if self.mouth_run * self.dt >= YAWN_S and not self.mouth_on:
                self.yawns.append(t); self.mouth_on = True
        else:
            self.mouth_run, self.mouth_on = 0, False
        # head nod / droop: pitch away from baseline for >= NOD_S
        if abs(f[I["pitch"]] - self.base["pitch"]) > NOD_DEG:
            self.pose_run += 1
            if self.pose_run * self.dt >= NOD_S and not self.pose_on:
                self.nods.append(t); self.pose_on = True
        else:
            self.pose_run, self.pose_on = 0, False
        self._purge(self.blinks, t, 60, key=lambda x: x[0])
        self._purge(self.longs, t, 30); self._purge(self.yawns, t, 60); self._purge(self.nods, t, 30)
        m = self.metrics(t)
        s = self.state
        if s in ("DROWSY", "SLEEPY"):
            if open_s >= RECOVER_START_S:                    # eyes naturally open again -> warning OFF right now
                self.state, self.lower_since = "RECOVERY", None
                self._clear_episode()
                m = self.metrics(t)
            else:                                            # (the only way out of DROWSY/SLEEPY is RECOVERY)
                tg = self.target(m)
                if RANK[tg] > RANK[s]:
                    self.state = tg                          # DROWSY -> SLEEPY
        elif s == "RECOVERY":
            tg = self.target(m)
            if RANK[tg] >= RANK["DROWSY"]:                   # fresh drowsy evidence while recovering
                self.state = tg
            elif open_s >= RECOVER_CONFIRM_S:
                self.state = "ALERT"
        else:                                                # ALERT / TIRED
            tg = self.target(m)
            if RANK[tg] > RANK[s]:                           # escalate immediately
                self.state, self.lower_since = tg, None
            elif RANK[tg] < RANK[s]:                         # TIRED -> ALERT after a short hold
                if self.lower_since is None:
                    self.lower_since = t
                elif t - self.lower_since >= TIRED_RELAX_S:
                    self.state, self.lower_since = tg, None
            else:
                self.lower_since = None
        m["state"] = self.state
        return m

    def metrics(self, t):
        elapsed = max(1e-6, t - (self.t0 if self.t0 is not None else t))
        have30 = len(self.h30) >= self.h30.maxlen * 0.5
        have10 = len(self.h10) >= self.h10.maxlen * 0.5
        perclos30 = float(np.mean(self.h30)) if have30 else 0.0
        perclos10 = float(np.mean(self.h10)) if have10 else 0.0
        durs = [d for _, d in self.blinks]
        durs30 = [d for tt, d in self.blinks if t - tt <= 30]
        window = min(60.0, elapsed)
        m = dict(perclos30=perclos30, perclos10=perclos10, closure=self.run * self.dt,
                 blink_rate=len(durs) * 60.0 / max(window, 10.0),
                 blink_dur=float(np.mean(durs30)) if len(durs30) >= 4 else None,
                 longs=len(self.longs), yawns=len(self.yawns), nods=len(self.nods),
                 no_face=self.no_face_run * self.dt, state=self.state, open_run=self.ot.open * self.dt)
        score = 0.5 * min(perclos30 / 0.30, 1) + 0.3 * min(m["longs"] / 3.0, 1) \
            + 0.1 * min(m["yawns"] / 2.0, 1) + 0.1 * min(m["nods"] / 2.0, 1)
        m["score"] = 100.0 * max(score, min(m["closure"] / SLEEPY_CLOSURE_S, 1.0))
        return m

    @staticmethod
    def target(m):
        if m["closure"] >= SLEEPY_CLOSURE_S or m["perclos10"] >= SLEEPY_PERCLOS10:
            return "SLEEPY"
        if (m["closure"] >= DROWSY_CLOSURE_S or (m["perclos30"] >= DROWSY_PERCLOS30 and m["longs"] >= 1)
                or m["longs"] >= DROWSY_LONGS_30 or m["nods"] >= DROWSY_NODS_30):
            return "DROWSY"
        if (m["perclos30"] >= TIRED_PERCLOS30 or (m["blink_dur"] is not None and m["blink_dur"] >= TIRED_BLINK_DUR_S)
                or m["yawns"] >= TIRED_YAWNS_60):
            return "TIRED"
        return "ALERT"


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


def draw(frame, m, state, calibrating, secs_left, muted, flash):
    h, w = frame.shape[:2]
    col = (0, 165, 255) if calibrating else COLOR[state]
    if state == "SLEEPY" and not calibrating and flash:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), col, 16)
    cv2.rectangle(frame, (0, 0), (w, 56), (20, 20, 20), -1)
    title = "CALIBRATING - eyes open, look at camera (%ds)" % secs_left if calibrating else NAME[state]
    cv2.putText(frame, title, (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 3)
    if calibrating:
        return
    lines = ["Eyes closed now : %.1f s" % m["closure"],
             "Eyes open for  : %.1f s" % m["open_run"],
             "Closure 30 s    : %d %%" % round(100 * m["perclos30"]),
             "Blinks / min    : %.0f" % m["blink_rate"],
             "Avg blink len   : %s" % ("%.2f s" % m["blink_dur"] if m["blink_dur"] else "-"),
             "Long closures   : %d (30 s)" % m["longs"],
             "Yawns / nods    : %d / %d" % (m["yawns"], m["nods"])]
    ov = frame.copy()
    cv2.rectangle(ov, (8, 66), (330, 66 + 26 * len(lines) + 8), (20, 20, 20), -1)
    cv2.addWeighted(ov, 0.6, frame, 0.4, 0, frame)
    for i, s in enumerate(lines):
        cv2.putText(frame, s, (16, 90 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    # fatigue gauge
    x0, y0, bw = 12, h - 62, w - 24
    cv2.rectangle(frame, (x0, y0), (x0 + bw, y0 + 16), (60, 60, 60), -1)
    cv2.rectangle(frame, (x0, y0), (x0 + int(bw * m["score"] / 100), y0 + 16), col, -1)
    cv2.putText(frame, "fatigue score %d" % round(m["score"]), (x0, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    msg = ADVICE[state] + ("   [muted]" if muted else "")
    if m["no_face"] >= 3.0:
        msg, col = "NO FACE DETECTED - driver not visible", (0, 0, 255)
    cv2.putText(frame, msg, (12, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None); ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--no-window", action="store_true"); ap.add_argument("--no-sound", action="store_true")
    ap.add_argument("--closed-frac", type=float, default=CLOSED_FRAC)
    ap.add_argument("--open-frac", type=float, default=OPEN_FRAC, help="EAR share of your baseline that counts as naturally open (lower it if recovery is slow)")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--test-sound", action="store_true", help="play the three warning sounds and exit")
    a = ap.parse_args()
    if a.test_sound:
        test_sound(); return

    cap = open_capture(a)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not (1.0 <= src_fps <= 240.0):
        src_fps = 30.0
    fm = make_face_mesh()
    eng, alarm = Engine(closed_frac=a.closed_frac, open_frac=a.open_frac), Alarm(enabled=not a.no_sound)
    os.makedirs(a.log_dir, exist_ok=True)
    logpath = os.path.join(a.log_dir, "session_%s.csv" % datetime.now().strftime("%Y%m%d_%H%M%S"))
    lf = open(logpath, "w", newline=""); lw = csv.writer(lf)
    lw.writerow(["time_s", "event", "state", "closure30_pct", "blinks_per_min", "closure_now_s"])
    log("Opened. Look at the camera with eyes open for %d s (calibration). Keys: q quit, r recalibrate, m mute." % CALIB_S)

    calib, last, next_sample, n_frames = [], None, 0.0, 0
    m, muted = eng.metrics(0.0), False
    in_state, state_time, prev_state, prev_t = {k: 0.0 for k in STATE_ORDER}, None, "ALERT", None
    wall0, calib_start = time.perf_counter(), None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n_frames += 1
        now = (n_frames / src_fps) if a.video else (time.perf_counter() - wall0)
        if now + 1e-6 >= next_sample:
            next_sample = now + 1.0 / C.SAMPLE_FPS
            f = frame_to_features(fm, frame, last); last = f
            if eng.base is None:
                if calib_start is None:
                    calib_start = now
                if f[I["face_found"]] > 0.5:
                    calib.append(f)
                if now - calib_start >= CALIB_S:
                    if len(calib) >= 10:
                        eng.calibrate(calib)
                        log("calibrated: open-eye EAR = %.3f" % eng.base["ear"]); prev_t = now
                    else:
                        calib, calib_start = [], now
                        log("no face found during calibration - restarting it")
            else:
                m = eng.update(f, now)
                if prev_t is not None:
                    in_state[prev_state] += now - prev_t
                prev_t = now
                if m["state"] != prev_state:
                    log("[%6.1fs] %s -> %s" % (now, prev_state, m["state"]))
                    lw.writerow(["%.1f" % now, "state_change", m["state"], round(100 * m["perclos30"]),
                                 round(m["blink_rate"]), round(m["closure"], 1)]); lf.flush()
                    prev_state = m["state"]
                alarm.set(0 if muted else alarm_level(m["state"]))
        if not a.no_window:
            calibrating = eng.base is None
            left = max(0, int(CALIB_S - (now - calib_start))) if calib_start is not None else CALIB_S
            draw(frame, m, eng.state, calibrating, left, muted, flash=int(now * 4) % 2 == 0)
            cv2.imshow("SafeDrive AI - driver monitor (q quit, r recalibrate, m mute)", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("r"):
                eng.reset(); calib, calib_start, prev_state, prev_t = [], None, "ALERT", None
                alarm.set(0); log("recalibrating ...")
            if k == ord("m"):
                muted = not muted; alarm.set(0); log("muted" if muted else "sound on")
    wall = time.perf_counter() - wall0
    cap.release(); alarm.close(); lf.close()
    if not a.no_window:
        cv2.destroyAllWindows()
    tot = max(sum(in_state.values()), 1e-9)
    log("\n--- session summary ---")
    for k in STATE_ORDER:
        log("  %-8s %6.1f s  (%4.1f %%)" % (k, in_state[k], 100 * in_state[k] / tot))
    log("  frames: %d, average speed: %.1f FPS end-to-end, log: %s" % (n_frames, n_frames / max(wall, 1e-9), logpath))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc(); sys.exit(1)