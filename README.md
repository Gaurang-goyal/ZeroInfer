# ZeroInfer

Privacy-preserving ML inference: additive masking on the trusted client, linear scoring on the untrusted cloud.

## Quick start

### 1. Train & export weights (optional — `weights/svm_weights.npz` included)

```bash
jupyter notebook notebooks/colab_training.ipynb
```

### 2. Start cloud API (untrusted)

```bash
cd cloud_server
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py   # http://localhost:8000
```

> **macOS:** Port 5000 is often taken by AirPlay. The cloud server defaults to **8000**.

### 3. Start trusted client

```bash
cd client_app
npm install
npm start       # http://localhost:3000
```

Open http://localhost:3000 and submit vitals to run the full encrypt → cloud → decrypt pipeline.

## Architecture

| Layer | Role |
|-------|------|
| `client_app/py_crypto/` | Local mask generation & score decryption |
| `cloud_server/` | Inference on obfuscated vectors only |
| `weights/` | Shared `.npz` model parameters |

**Privacy model (linear SVM):** Client sends `x' = x + m`. Cloud returns `w^T x' + b`. Client subtracts `w^T m` to recover the true score.
