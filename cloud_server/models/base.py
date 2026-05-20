"""
Abstract base class for ZeroInfer ML models.

All models use numpy only and support serializing trained parameters
to .npz files for deployment on the untrusted cloud server.
"""

from abc import ABC, abstractmethod

import numpy as np


class BaseModel(ABC):
    """Common interface for trainable, persistable models."""

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseModel":
        """Train the model on feature matrix X and labels y."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return class predictions for samples in X."""

    @abstractmethod
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Return raw scores (before thresholding) for samples in X."""

    @abstractmethod
    def save_weights(self, path: str) -> None:
        """Persist model parameters to a .npz file at path."""

    @abstractmethod
    def load_weights(self, path: str) -> "BaseModel":
        """Load model parameters from a .npz file at path."""

    def _validate_X(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X.shape}")
        return X

    def _validate_y(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y).ravel()
        if y.ndim != 1:
            raise ValueError(f"y must be 1-D, got shape {y.shape}")
        return y
