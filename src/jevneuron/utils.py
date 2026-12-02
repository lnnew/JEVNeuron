"""Shared statistical metrics, serialization, and reproducibility utilities."""

from __future__ import annotations

import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def log(message: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {message}", flush=True)


def write_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> dict[str, Any]:
    if total <= 0:
        return {"value": None, "successes": 0, "n": 0, "ci95": [None, None]}
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    radius = (
        z * math.sqrt((p * (1.0 - p)) / total + (z * z) / (4.0 * total * total)) / denom
    )
    return {
        "value": float(p),
        "successes": int(successes),
        "n": int(total),
        "ci95": [float(max(0.0, center - radius)), float(min(1.0, center + radius))],
    }


def paired_bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "n": 0, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "n": int(arr.size),
        "ci95": [float(lo), float(hi)],
    }


def cluster_bootstrap_ci(
    cluster_values: Mapping[str, Sequence[float]],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap over scenario families/clusters to account for template correlation."""
    clusters = [np.asarray(v, dtype=np.float64) for v in cluster_values.values() if len(v) > 0]
    if not clusters:
        return {"mean": None, "n_clusters": 0, "ci95": [None, None]}
    cluster_means = np.array([c.mean() for c in clusters], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cluster_means), size=(n_boot, len(cluster_means)))
    boot = cluster_means[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "mean": float(cluster_means.mean()),
        "n_clusters": len(clusters),
        "ci95": [float(lo), float(hi)],
    }


def roc_auc(scores: Sequence[float], labels: Sequence[bool | int]) -> float | None:
    """Exact tie-aware Mann-Whitney U ROC-AUC without external dependency fragility."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = ranks[y].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def spearman_corr(x: Sequence[float], y: Sequence[float]) -> float | None:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 2 or xa.std() == 0 or ya.std() == 0:
        return None

    def _rank(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        sa = a[order]
        r = np.empty(a.size, dtype=np.float64)
        i = 0
        while i < a.size:
            j = i + 1
            while j < a.size and sa[j] == sa[i]:
                j += 1
            r[order[i:j]] = 0.5 * (i + 1 + j)
            i = j
        return r

    rx, ry = _rank(xa), _rank(ya)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def jaccard_sets(a: set, b: set) -> float:
    union = a | b
    return float(len(a & b) / len(union)) if union else 0.0
