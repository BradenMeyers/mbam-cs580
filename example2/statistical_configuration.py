import numpy as np

# Each record is passed as `record` to predict_record. Here we pretend we ran
# two experiments that sampled time differently.
records = [
    {"t": np.linspace(0.0, 5.0, 20)},    # experiment 1: 20 samples over 5 s
    {"t": np.linspace(0.0, 10.0, 15)},   # experiment 2: 15 samples over 10 s
]

kwargs = dict(
    # Number of predictions predict_record returns for each record
    # (matches len(t) above: 20 and 15).
    prediction_layout=[20, 15],

    # Noise model is omitted, so relevon assumes identity covariance (equal
    # noise on every observation). To say measurements have std dev 0.05:
    # "sigma": [0.05] * 35,
)
