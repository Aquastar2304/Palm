"""Reproduce the held-out test result from the sample features.

    python run_sample.py

Loads test_split_features.npz (DINOv2 page vectors of the 68 held-out
manuscripts) and the saved model ../model/palm_dinov2_svc.pkl, predicts every
page, averages page probabilities per manuscript, and prints macro-F1.
Expected: accuracy 0.765 (52/68), macro-F1 0.762.
Needs numpy and scikit-learn (the version that saved the model, 1.9).
"""
import os
import pickle

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(HERE, "test_split_features.npz"))
with open(os.path.join(HERE, "..", "model", "palm_dinov2_svc.pkl"), "rb") as fh:
    model = pickle.load(fh)["pipeline"]

X = d["X"].astype(np.float64)
X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)   # page L2, as in training
prob = model.predict_proba(X)
classes = [str(c) for c in d["classes"]]

truth, pred = [], []
for m in np.unique(d["manuscript_id"]):
    rows = d["manuscript_id"] == m
    truth.append(int(d["y"][rows][0]))
    pred.append(int(prob[rows].mean(0).argmax()))           # mean probability per manuscript

print("pages %d, manuscripts %d" % (len(X), len(truth)))
print("accuracy %.3f   macro-F1 %.3f" % (accuracy_score(truth, pred), f1_score(truth, pred, average="macro")))
print("confusion (rows = true %s):" % classes)
print(confusion_matrix(truth, pred))
