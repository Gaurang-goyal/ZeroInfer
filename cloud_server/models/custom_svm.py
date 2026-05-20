"""
Linear Support Vector Machine (numpy only).

Trained with batch gradient descent on hinge loss plus L2 regularization.
Labels must be in {-1, +1} for training; predictions are returned as {0, 1}.
"""

import numpy as np

from .base import BaseModel


class CustomSVM(BaseModel):
    """
    Linear SVM: f(x) = w^T x + b

    Loss per sample: max(0, 1 - y * f(x))
    Regularization: (lambda_reg / 2) * ||w||^2
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        lambda_reg: float = 0.01,
        n_epochs: int = 200,
        tolerance: float = 1e-5,
    ):
        self.learning_rate = learning_rate
        self.lambda_reg = lambda_reg
        self.n_epochs = n_epochs
        self.tolerance = tolerance
        self.w: np.ndarray | None = None
        self.b: float = 0.0
        self.n_features: int | None = None
        self.classes_ = np.array([-1, 1])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CustomSVM":
        X = self._validate_X(X)
        y = self._validate_y(y)

        unique = np.unique(y)
        if not np.all(np.isin(unique, [-1, 1])):
            raise ValueError("Labels must be -1 or +1 for hinge-loss SVM training.")

        n_samples, n_features = X.shape
        self.n_features = n_features
        self.w = np.zeros(n_features, dtype=np.float64)
        self.b = 0.0

        prev_loss = np.inf
        for _ in range(self.n_epochs):
            scores = X @ self.w + self.b
            margins = 1.0 - y * scores
            active = margins > 0

            grad_w = self.lambda_reg * self.w
            grad_b = 0.0
            if np.any(active):
                grad_w -= (y[active] @ X[active]) / n_samples
                grad_b -= np.mean(y[active])

            self.w -= self.learning_rate * grad_w
            self.b -= self.learning_rate * grad_b

            hinge = np.maximum(0.0, margins)
            loss = np.mean(hinge) + 0.5 * self.lambda_reg * np.dot(self.w, self.w)
            if abs(prev_loss - loss) < self.tolerance:
                break
            prev_loss = loss

        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("Model is not fitted or loaded. Call fit() or load_weights() first.")
        X = self._validate_X(X)
        if X.shape[1] != self.w.shape[0]:
            raise ValueError(
                f"Expected {self.w.shape[0]} features, got {X.shape[1]}."
            )
        return (X @ self.w + self.b).ravel()

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        return np.where(scores >= 0, 1, 0).astype(np.int64)

    def predict_signed(self, X: np.ndarray) -> np.ndarray:
        """Return labels in {-1, +1}."""
        scores = self.decision_function(X)
        return np.where(scores >= 0, 1, -1).astype(np.int64)

    def save_weights(self, path: str) -> None:
        if self.w is None:
            raise RuntimeError("Nothing to save: model has no trained weights.")
        if not path.endswith(".npz"):
            path = f"{path}.npz"
        np.savez(
            path,
            w=self.w,
            b=np.array([self.b]),
            n_features=np.array([self.n_features]),
            learning_rate=np.array([self.learning_rate]),
            lambda_reg=np.array([self.lambda_reg]),
        )

    def load_weights(self, path: str) -> "CustomSVM":
        if not path.endswith(".npz"):
            path = f"{path}.npz"
        data = np.load(path)
        self.w = data["w"].astype(np.float64)
        self.b = float(data["b"][0])
        self.n_features = int(data["n_features"][0])
        if "learning_rate" in data:
            self.learning_rate = float(data["learning_rate"][0])
        if "lambda_reg" in data:
            self.lambda_reg = float(data["lambda_reg"][0])
        return self
