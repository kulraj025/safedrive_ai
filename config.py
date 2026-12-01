"""Central configuration for SafeDrive AI. Change values here, not in the code."""

# ---- sampling / windowing -------------------------------------------------
SAMPLE_FPS = 10          # frames are resampled to this rate before feature extraction
WINDOW_SEC = 3.0         # length of one temporal window
STRIDE_SEC = 0.5         # step between consecutive windows
T = int(WINDOW_SEC * SAMPLE_FPS)          # frames per window
STRIDE = max(1, int(STRIDE_SEC * SAMPLE_FPS))

# ---- per-frame feature layout --------------------------------------------
FEATURES = ["ear_l", "ear_r", "ear_mean", "mar", "pitch", "yaw", "roll", "face_found"]
F_IDX = {n: i for i, n in enumerate(FEATURES)}
N_FEATURES = len(FEATURES)

# ---- blink / closure definitions (on subject-normalised EAR, median = 1.0) -
EAR_CLOSED = 0.70        # EAR below 70% of the driver's own median counts as "eye closed"
LONG_CLOSURE_FRAMES = 5  # >= 0.5 s at 10 FPS counts as a long closure
YAWN_MAR = 0.60          # raw mouth aspect ratio above this counts as open mouth

# ---- labels ---------------------------------------------------------------
WINDOW_LABEL_THRESHOLD = 0.5   # window is "drowsy" if > 50% of its frames are drowsy

# ---- data split (by SUBJECT, never by frame) ------------------------------
SEED = 42
VAL_SUBJECT_FRACTION = 0.2
TEST_SUBJECT_FRACTION = 0.2

# ---- alert logic ----------------------------------------------------------
SMOOTH_K = 4             # number of consecutive windows averaged before alerting

# ---- LSTM -----------------------------------------------------------------
LSTM_HIDDEN = 64
LSTM_LAYERS = 1
LSTM_EPOCHS = 40
LSTM_LR = 1e-3
LSTM_BATCH = 128
LSTM_PATIENCE = 8

# ---- paths ----------------------------------------------------------------
FEATURE_DIR = "features"
MODEL_DIR = "models"
RESULT_DIR = "results"
