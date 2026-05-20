"""
Encrypted-space linear inference for the untrusted cloud.

The server never sees plaintext x — only x' = x + m. For a linear model,
  score' = w^T x' + b = w^T x + w^T m + b
The client removes w^T m locally.
"""

from pathlib import Path

import numpy as np

WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "weights" / "svm_weights.npz"


class SecureInferenceEngine:
    def __init__(self, weights_path: str | Path | None = None):
        self.weights_path = Path(weights_path or WEIGHTS_PATH)
        self.w: np.ndarray | None = None
        self.b: float = 0.0
        self._load_weights()

    def _load_weights(self) -> None:
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Weights not found: {self.weights_path}")
        data = np.load(self.weights_path)
        self.w = data["w"].astype(np.float64)
        self.b = float(data["b"][0])

    def predict_encrypted(self, encrypted_vector: list[float] | np.ndarray) -> dict:
        if self.w is None:
            raise RuntimeError("Model weights are not loaded.")

        x_enc = np.asarray(encrypted_vector, dtype=np.float64).ravel()
        if x_enc.shape[0] != self.w.shape[0]:
            raise ValueError(
                f"Expected {self.w.shape[0]} features, received {x_enc.shape[0]}."
            )

        encrypted_score = float(np.dot(self.w, x_enc) + self.b)
        return {
            "encrypted_score": encrypted_score,
            "n_features": int(self.w.shape[0]),
        }


_engine: SecureInferenceEngine | None = None


def get_engine() -> SecureInferenceEngine:
    global _engine
    if _engine is None:
        _engine = SecureInferenceEngine()
    return _engine


def predict_encrypted(encrypted_vector: list[float]) -> dict:
    return get_engine().predict_encrypted(encrypted_vector)
