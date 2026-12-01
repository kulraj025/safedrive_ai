| Model | Accuracy | Precision | Recall | F1 | False alarms/h | Latency (s) | Detect. rate | ms/window |
|---|---|---|---|---|---|---|---|---|
| Frame-level (single frame) | 0.824 | 0.816 | 0.328 | 0.467 | 2.5 | 11.4 | 0.90 | 0.000 |
| Random Forest (window stats) | 0.993 | 0.987 | 0.983 | 0.985 | 0.0 | 3.6 | 1.00 | 0.018 |

Recall by condition (slide 14):

| Model | bare | glasses | night | sunglasses |
|---|---|---|---|---|
| Frame-level (single frame) | 0.34 | 0.30 | 0.36 | 0.30 |
| Random Forest (window stats) | 0.98 | 0.98 | 0.99 | 0.98 |

Top Random Forest features: longest_closure (0.27), perclos (0.15), mean_closure (0.15), n_long_closures (0.12), ear_mean (0.10), ear_std (0.05)