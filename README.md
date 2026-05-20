# ZeroInfer

**Privacy-preserving machine learning inference** for sensitive data. ZeroInfer keeps raw inputs on a trusted client while an untrusted cloud server performs linear model scoring on obfuscated feature vectors only.

## Overview

ZeroInfer implements a client–server inference pipeline designed for scenarios where data must not be exposed in plaintext to the remote environment (for example, normalized medical vitals). A linear support vector machine runs in the cloud on masked inputs; the trusted environment recovers the final prediction locally.

| Component | Technology | Responsibility |
|-----------|------------|----------------|
| Trusted client | Node.js, Express | UI, encryption, decryption, orchestration |
| Local crypto | Python (`numpy`) | Additive masking and score recovery |
| Cloud server | Python (FastAPI) | Encrypted-space inference |
| Models | Python (`numpy`) | Custom linear SVM; weights in `.npz` format |

## Privacy model

For a feature vector **x**, the client samples a random mask **m** and transmits only the obfuscated vector:

```
x' = x + m
```

The cloud computes an encrypted decision score:

```
score' = wᵀx' + b = wᵀx + wᵀm + b
```

The client removes the mask contribution and obtains the true score without sending **x** in plaintext:

```
score = score' − wᵀm
```

This property holds for linear models and is suitable for demonstration and educational use. It does not constitute formal cryptographic privacy guarantees.

## Project structure

```
ZeroInfer/
├── client_app/          # Trusted environment (Express + static UI)
│   ├── py_crypto/       # encrypt_data.py, decrypt_data.py
│   └── public/          # Dashboard
├── cloud_server/        # Untrusted inference API
│   └── models/          # CustomSVM implementation
├── notebooks/           # Training notebook (Colab-compatible)
└── weights/             # Exported model parameters
```

## Prerequisites

- **Node.js** 18+ and npm
- **Python** 3.10+
- **Jupyter** (optional, for retraining)

## Installation and usage

### 1. Model weights

Pre-trained weights are provided at `weights/svm_weights.npz`. To retrain:

```bash
jupyter notebook notebooks/colab_training.ipynb
```

### 2. Cloud server (untrusted)

```bash
cd cloud_server
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

The API listens on **http://localhost:8000**. Interactive documentation is available at **http://localhost:8000/docs**.

Environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `8000` | Cloud server listen port |

### 3. Trusted client

```bash
cd client_app
npm install
npm start
```

Open **http://localhost:3000** to access the dashboard. Submit normalized vitals (0–1) to execute the full encrypt → infer → decrypt workflow.

Environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `3000` | Client server listen port |
| `CLOUD_URL` | `http://localhost:8000` | Cloud inference API base URL |
| `PYTHON` | `python3` | Python interpreter for local crypto scripts |

## API reference

### Cloud server

- `GET /health` — Service health check
- `POST /predict` — Accepts `{ "encrypted_data": [float, ...] }`, returns `{ "encrypted_score": float, "n_features": int }`

### Trusted client

- `GET /api/health` — Client health check
- `POST /api/predict` — Accepts `{ "vitals": [float, ...] }`, returns original, encrypted, cloud, and decrypted payloads for visualization

## License

This project is provided for research and educational purposes.
