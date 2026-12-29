import os
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest


class TransactionGuard:
    def __init__(self, model_path: str = "iforest_model.joblib"):
        self.model_path = model_path
        self.model = None

    def train_and_save(self, n_samples: int = 300) -> None:
        rng = np.random.default_rng(42)

        amounts = rng.lognormal(mean=3.6, sigma=0.55, size=n_samples).round(2)
        hours = rng.integers(8, 22, size=n_samples)
        is_new_recipient = rng.choice([0, 1], size=n_samples, p=[0.9, 0.1])
        daily_frequency = rng.integers(1, 6, size=n_samples)

        data = np.column_stack([amounts, hours, is_new_recipient, daily_frequency])

        model = IsolationForest(contamination=0.03, random_state=42)
        model.fit(data)

        joblib.dump(model, self.model_path)
        self.model = model
        print(f"Model trained on {n_samples} rows and saved to {self.model_path}")

    def _load_model(self) -> IsolationForest:
        if self.model is None:
            if not os.path.exists(self.model_path):
                raise RuntimeError("Model file not found. Run python ml_engine.py first.")
            self.model = joblib.load(self.model_path)
        return self.model

    def evaluate_transaction(self, features: list[float]) -> int:
        model = self._load_model()
        sample = np.array(features, dtype=float).reshape(1, -1)
        prediction = model.predict(sample)
        return int(prediction[0])


if __name__ == "__main__":
    guard = TransactionGuard()
    guard.train_and_save()
