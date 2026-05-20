#!/usr/bin/env python3
"""
Additive secret-sharing mask for linear inference.

Given raw feature vector x, sample random mask m and output obfuscated x' = x + m.
The trusted client keeps m locally; only x' is sent to the untrusted cloud.
"""

import argparse
import json
import sys

import numpy as np


def encrypt_features(data: list[float], seed: int | None = None) -> dict:
    x = np.asarray(data, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError("Feature vector must not be empty.")

    rng = np.random.default_rng(seed)
    mask = rng.uniform(-1.0, 1.0, size=x.shape)
    encrypted = x + mask

    return {
        "encrypted_data": encrypted.tolist(),
        "mask": mask.tolist(),
        "original_data": x.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Obfuscate vitals with additive masking.")
    parser.add_argument(
        "features",
        nargs="*",
        type=float,
        help="Raw feature values (space-separated), e.g. 0.2 0.3 0.4 0.5 0.6",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for reproducible demos.",
    )
    args = parser.parse_args()

    data = args.features
    if not data and not sys.stdin.isatty():
        payload = json.load(sys.stdin)
        data = payload.get("data") or payload.get("features")
        if data is None:
            raise ValueError('JSON stdin must include "data" or "features".')

    if not data:
        parser.error("Provide feature values as CLI arguments or JSON on stdin.")

    result = encrypt_features(data, seed=args.seed)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
