#!/usr/bin/env python3
"""
Remove mask error from cloud linear score.

Cloud returns: score_enc = w^T (x + m) + b
Client computes: score_true = score_enc - w^T m
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load_weights(weights_path: str) -> tuple[np.ndarray, float]:
    path = Path(weights_path)
    if not path.suffix:
        path = path.with_suffix(".npz")
    if not path.exists() and not str(path).endswith(".npz"):
        path = Path(f"{weights_path}.npz")

    data = np.load(path)
    w = data["w"].astype(np.float64)
    b = float(data["b"][0])
    return w, b


def decrypt_prediction(
    encrypted_score: float,
    mask: list[float],
    weights_path: str,
) -> dict:
    w, b = load_weights(weights_path)
    m = np.asarray(mask, dtype=np.float64).ravel()

    if m.shape[0] != w.shape[0]:
        raise ValueError(f"Mask length {m.shape[0]} does not match weights dim {w.shape[0]}.")

    mask_error = float(np.dot(w, m))
    true_score = float(encrypted_score) - mask_error
    prediction = int(true_score >= 0)
    label = "Elevated Risk" if prediction == 1 else "Normal"

    return {
        "encrypted_score": float(encrypted_score),
        "mask_error": mask_error,
        "true_score": true_score,
        "prediction": prediction,
        "label": label,
        "bias": b,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Decrypt cloud SVM score.")
    parser.add_argument("--encrypted-score", type=float, required=True)
    parser.add_argument(
        "--mask-json",
        help="JSON array of mask values (preferred; avoids negative-number CLI issues).",
    )
    parser.add_argument(
        "--mask",
        help="Comma-separated mask values from encrypt step.",
    )
    parser.add_argument(
        "--weights",
        required=True,
        help="Path to svm_weights.npz",
    )
    args = parser.parse_args()

    if args.mask_json:
        mask = json.loads(args.mask_json)
    elif args.mask:
        if args.mask.strip().startswith("["):
            mask = json.loads(args.mask)
        else:
            mask = [float(v) for v in args.mask.split(",") if v.strip()]
    else:
        parser.error("Provide --mask-json or --mask.")

    result = decrypt_prediction(args.encrypted_score, mask, args.weights)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
