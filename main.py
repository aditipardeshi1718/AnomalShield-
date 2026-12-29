from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field
from ml_engine import TransactionGuard

app = FastAPI(title="AnomalShield Middleware API")
guard = TransactionGuard()


class Transaction(BaseModel):
    user_id: int
    amount: float = Field(..., gt=0)
    hour: int = Field(..., ge=0, le=23)
    is_new_recipient: int = Field(..., ge=0, le=1)
    daily_frequency: int = Field(..., ge=1)
    phone_number: str


@app.post("/api/v1/transact")
async def process_transaction(tx: Transaction):
    features = [
        tx.amount,
        tx.hour,
        tx.is_new_recipient,
        tx.daily_frequency,
    ]

    try:
        prediction = guard.evaluate_transaction(features)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )

    if prediction == -1:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail={
                "status": "HOLD_PENDING_MFA",
                "message": (
                    "ALERT: Suspicious transaction flagged. "
                    f"Simulated SMS MFA dispatched to {tx.phone_number}."
                ),
            },
        )

    return {
        "status": "APPROVED",
        "message": "Transaction cleared safety parameters successfully.",
    }
