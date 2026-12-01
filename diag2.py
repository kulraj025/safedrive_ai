import cv2, numpy as np
import mediapipe as mp
import features
cap = cv2.VideoCapture("my_test.mp4")
fm = features.make_face_mesh()
feats, last, i = [], None, 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    f = features.frame_to_features(fm, frame, last)
    last = f
    feats.append(f)
    i += 1
    if i % 25 == 0:
        print("frame", i, flush=True)
feats = np.array(feats)
print("EAR:", np.round(feats[:, 2], 2))
print("face found:", feats[:, 7].mean())
np.save("ear_test.npy", feats)