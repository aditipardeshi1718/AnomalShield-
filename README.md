AnomalShield Middleware API

A Python anomaly-detection API built with FastAPI, Pydantic, NumPy, Joblib, and scikit-learn's IsolationForest to flag unusual transactions for simulated MFA verification.

Features Used by the Model

• amount: Positive transaction amount (gt=0).
• hour: Hour of day in 24-hour format (0 to 23).
• is_new_recipient: Binary flag (0 for known recipient, 1 for first-time recipient) instead of raw ID numbers.
• daily_frequency: Number of transactions made by the user that day (ge=1).

Key Design Choices

• Trains an unsupervised IsolationForest(contamination=0.03, random_state=42) model on 300 reproducible synthetic normal transactions (np.random.default_rng(42)).
• Caches the loaded Joblib model in memory (self.model) instead of reading from disk on every request.
• Validates incoming payloads with Pydantic and returns HTTP 402 (HOLD_PENDING_MFA) when predict() outputs -1, or APPROVED when it outputs 1.

How to Run

1. Install dependencies: pip install fastapi uvicorn pydantic numpy scikit-learn joblib
2. Train and save the model: python ml_engine.py
3. Start the API server: uvicorn main:app --reload
4. Send a POST request to /api/v1/transact.
