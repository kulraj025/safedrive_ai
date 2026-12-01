"""Camera diagnostic: runs the live pipeline one step at a time and prints each step.
Run:  python -X faulthandler -u diag_cam.py      (the LAST numbered line it prints shows where things stop)
"""
import sys, time
print("1 start", flush=True)
import cv2
print("2 cv2 imported, version", cv2.__version__, flush=True)
import numpy as np
import os
print("3 opening camera 0 (DirectShow)", flush=True)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
print("4 camera opened:", cap.isOpened(), flush=True)
if not cap.isOpened():
    print("4b trying the default backend", flush=True)
    cap = cv2.VideoCapture(0)
    print("4c camera opened:", cap.isOpened(), flush=True)
if not cap.isOpened():
    print("STOP: the camera cannot be opened. Close Teams/Zoom/Camera app, check Windows camera privacy settings, try camera 1.", flush=True)
    sys.exit(1)
ok, frame = False, None
for _ in range(30):                       # first frames are often empty/black while the camera warms up
    ok, frame = cap.read()
    time.sleep(0.03)
print("5 read frame:", ok, None if not ok else frame.shape, "mean brightness:", None if not ok else round(float(frame.mean()), 1), flush=True)
if ok:
    cv2.imwrite("cam_test.jpg", frame)
    print("6 saved cam_test.jpg  (open it: is it your face, not black?)", flush=True)
import mediapipe as mp
print("7 mediapipe imported", flush=True)
fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)
print("8 face mesh created", flush=True)
res = fm.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
print("9 processed the camera frame; face found:", bool(res.multi_face_landmarks), flush=True)
print("10 opening a preview window for 5 seconds ...", flush=True)
t0, n = time.time(), 0
while time.time() - t0 < 5:
    ok, f = cap.read()
    if not ok:
        print("   camera stopped delivering frames", flush=True); break
    cv2.imshow("camera test", f); cv2.waitKey(1); n += 1
print("11 window ok, frames shown:", n, flush=True)
cap.release(); cv2.destroyAllWindows()
print("12 ALL DONE", flush=True)
