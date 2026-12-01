import sys
print("1 start", flush=True)
import cv2, numpy as np
print("2 imports ok", flush=True)
cap = cv2.VideoCapture("my_test.mp4")
ok, frame = cap.read()
print("3 first frame read:", ok, None if not ok else frame.shape, flush=True)
import mediapipe as mp
print("4 mediapipe imported", flush=True)
fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                     refine_landmarks=True)
print("5 face mesh created", flush=True)
res = fm.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
print("6 processed, face found:", bool(res.multi_face_landmarks), flush=True)
import features
if res.multi_face_landmarks:
    h, w = frame.shape[:2]
    lm = np.array([[p.x, p.y, p.z] for p in res.multi_face_landmarks[0].landmark])
    print("7 features:", np.round(features.landmarks_to_features(lm, w, h), 2), flush=True)
print("8 done", flush=True)