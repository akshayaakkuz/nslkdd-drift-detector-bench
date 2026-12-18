"""Download NSL-KDD and turn it into a numeric, binary-labelled stream."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
FILES = {
    "KDDTrain+.txt": "1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95",
    "KDDTest+.txt": "fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84",
}

PROTOCOLS = ["icmp", "tcp", "udp"]
FLAGS = ["OTH", "REJ", "RSTO", "RSTOS0", "RSTR", "S0", "S1", "S2", "S3", "SF", "SH"]
# Heavy-tailed count/size columns (0-based positions) that get log1p.
LOG_COLUMNS = [0, 4, 5, 22, 23, 31, 32]
N_COLUMNS = 43  # 41 features + label + difficulty


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(data_dir: str | Path = "data") -> Path:
    """Fetch the two NSL-KDD files (about 22 MB) and verify their checksums."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        target = data_dir / name
        if not target.exists():
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(BASE_URL + name, target)
        actual = _sha256(target)
        if actual != expected:
            raise ValueError(f"{name}: checksum mismatch ({actual})")
    return data_dir


def encode(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Encode raw NSL-KDD rows as (X, y) with y = 1 for any attack.

    Numeric columns are kept (heavy-tailed ones log-scaled), protocol and TCP
    flag are one-hot encoded against fixed vocabularies, and the 70-value
    ``service`` column is dropped to keep the feature space small and fixed.
    """
    if frame.shape[1] != N_COLUMNS:
        raise ValueError(f"expected {N_COLUMNS} columns, got {frame.shape[1]}")
    numeric_idx = [i for i in range(41) if i not in (1, 2, 3)]
    numeric = frame.iloc[:, numeric_idx].to_numpy(dtype=float)
    for col in LOG_COLUMNS:
        pos = numeric_idx.index(col)
        numeric[:, pos] = np.log1p(numeric[:, pos])
    proto = frame.iloc[:, 1].to_numpy()
    flag = frame.iloc[:, 3].to_numpy()
    proto_hot = np.stack([(proto == p) for p in PROTOCOLS], axis=1).astype(float)
    flag_hot = np.stack([(flag == f) for f in FLAGS], axis=1).astype(float)
    features = np.hstack([numeric, proto_hot, flag_hot])
    labels = (frame.iloc[:, 41].to_numpy() != "normal").astype(int)
    return features, labels


def load_file(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    return encode(pd.read_csv(path, header=None))


def build_stream(
    data_dir: str | Path = "data",
    seed: int = 0,
    max_train: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (X, y, change_point).

    The stream is KDDTrain+ (shuffled) followed by KDDTest+ (shuffled). The
    test file contains attack types that never occur in the train file, so the
    boundary between the two is a known point of real distribution change.
    """
    data_dir = Path(data_dir)
    rng = np.random.default_rng(seed)
    x_a, y_a = load_file(data_dir / "KDDTrain+.txt")
    x_b, y_b = load_file(data_dir / "KDDTest+.txt")
    order_a = rng.permutation(len(y_a))
    if max_train is not None:
        order_a = order_a[:max_train]
    order_b = rng.permutation(len(y_b))
    features = np.vstack([x_a[order_a], x_b[order_b]])
    labels = np.concatenate([y_a[order_a], y_b[order_b]])
    return features, labels, len(order_a)
