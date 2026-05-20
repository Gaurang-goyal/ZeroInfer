"""
Untrusted cloud API — operates only on obfuscated feature vectors.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from secure_inference import predict_encrypted

app = FastAPI(title="ZeroInfer Cloud", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    encrypted_data: list[float] = Field(..., min_length=1)


class PredictResponse(BaseModel):
    encrypted_score: float
    n_features: int


@app.get("/health")
def health():
    return {"status": "ok", "service": "zeroinfer-cloud"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    try:
        result = predict_encrypted(request.encrypted_data)
        return PredictResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    port = int(__import__("os").environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
