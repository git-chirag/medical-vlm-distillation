"""Array-level helpers for scripts/diagnose.py: how much of the teacher did the student really copy, and is the
teacher's function an easy one? Everything here takes tensors or arrays, so it can be checked without the data."""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import mannwhitneyu, rankdata


def unit(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), dim=-1)


def embedding_fidelity(s: torch.Tensor, t: torch.Tensor, mu: torch.Tensor) -> dict[str, float]:
    """How close embeddings s are to the teacher's t (both (N,D)), judged against the mean teacher embedding mu.
    cosine: plain mean cosine. centered cosine: cosine after subtracting mu from both, so the part every chest
    X-ray shares no longer counts. variance explained: 1 - sum|t-s|^2 / sum|t-mu|^2 for unit vectors, i.e. the share
    of the teacher's spread around the mean that s reproduces without any refit (below 0 = worse than mu)."""
    s, t = unit(s), unit(t)
    return {
        "cosine": F.cosine_similarity(s, t, dim=-1).mean().item(),
        "centered cosine": F.cosine_similarity(s - mu, t - mu, dim=-1).mean().item(),
        "variance explained": 1 - ((t - s) ** 2).sum().item() / ((t - mu) ** 2).sum().item(),
    }


def spectrum(x: torch.Tensor) -> np.ndarray:
    """Eigenvalues (descending) of the covariance of the rows of x (N,D)."""
    x = x.float()
    x = x - x.mean(0)
    cov = (x.T @ x / (len(x) - 1)).double().numpy()
    return np.linalg.eigvalsh(cov)[::-1].clip(min=0)


def components_for(eig: np.ndarray, share: float) -> int:
    """Smallest number of principal components holding `share` of the total variance."""
    return int(np.searchsorted(np.cumsum(eig) / eig.sum(), share) + 1)


def participation_ratio(eig: np.ndarray) -> float:
    """(sum of eigenvalues)^2 / sum of squared eigenvalues: roughly how many directions carry the variance."""
    return float(eig.sum() ** 2 / (eig**2).sum())


def variance_in_span(x: torch.Tensor, vectors: torch.Tensor) -> float:
    """Share of the variance of the rows of x (N,D) that lies in the span of `vectors` (K,D)."""
    x = x.float()
    x = x - x.mean(0)
    q, _ = torch.linalg.qr(vectors.float().T)  # (D,K) orthonormal basis of the span
    return ((x @ q) ** 2).sum().item() / (x**2).sum().item()


def spearman_cols(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman correlation of each column of a with the same column of b, both (N,F)."""
    ra, rb = rankdata(a, axis=0), rankdata(b, axis=0)
    ra, rb = ra - ra.mean(0), rb - rb.mean(0)
    return (ra * rb).sum(0) / np.sqrt((ra**2).sum(0) * (rb**2).sum(0))


def topk_overlap(a: np.ndarray, b: np.ndarray, frac: float) -> np.ndarray:
    """Per column: of the top `frac` images by score a, the share that are also in the top `frac` by score b.
    Chance level is `frac`."""
    k = max(1, int(np.ceil(frac * len(a))))
    out = np.empty(a.shape[1])
    for f in range(a.shape[1]):
        ia = np.argpartition(-a[:, f], k - 1)[:k]
        ib = np.argpartition(-b[:, f], k - 1)[:k]
        out[f] = len(np.intersect1d(ia, ib)) / k
    return out


@torch.no_grad()
def knn_overlap(a: torch.Tensor, b: torch.Tensor, queries: np.ndarray, k: int = 10, chunk: int = 1000) -> np.ndarray:
    """For each query image: how many of its k nearest neighbours (cosine, among all rows, itself excluded) in
    embedding space a are also among its k nearest in space b, divided by k. a and b may live in different spaces
    (two different models); only the neighbour sets are compared. Chance level is k / (N - 1)."""
    a, b = unit(a), unit(b)
    out = []
    for i in range(0, len(queries), chunk):
        q = torch.as_tensor(queries[i : i + chunk], device=a.device)
        nn_ab = []
        for emb in (a, b):
            sims = emb[q] @ emb.T
            sims[torch.arange(len(q), device=a.device), q] = -torch.inf
            nn_ab.append(sims.topk(k, dim=-1).indices)
        same = (nn_ab[0][:, :, None] == nn_ab[1][:, None, :]).any(-1).sum(-1)
        out.append((same.float() / k).cpu().numpy())
    return np.concatenate(out)


def equivalent(diff: np.ndarray, margin: float, alpha: float = 0.05) -> bool:
    """TOST on bootstrap samples of a difference: equivalent within +-margin when the (1 - 2 alpha) interval
    (90% for alpha 0.05) lies strictly inside (-margin, margin)."""
    lo, hi = np.percentile(diff, [100 * alpha, 100 * (1 - alpha)])
    return bool(lo > -margin and hi < margin)


def metadata_features(meta: pd.DataFrame, with_followup: bool) -> pd.DataFrame:
    """Image-free predictors from the NIH table: age, sex, view position (and optionally follow-up number).
    Ages above 100 are data-entry errors in the NIH release and are clipped."""
    x = pd.DataFrame(
        {
            "age": meta["Patient Age"].clip(upper=100),
            "female": (meta["Patient Gender"] == "F").astype(int),
            "ap_view": (meta["View Position"] == "AP").astype(int),
        }
    )
    if with_followup:
        x["followup"] = meta["Follow-up #"]
    return x


def compare_groups(table: pd.DataFrame, in_group: np.ndarray) -> pd.DataFrame:
    """Per column of `table`: mean inside the group vs outside it, standardized difference (Cohen's d, pooled
    std) and a Mann-Whitney p-value. Sorted by |d|. Descriptive: many columns are tested, so p is not corrected."""
    rows = []
    for col in table.columns:
        x = table[col].to_numpy(dtype=float)
        a, b = x[in_group], x[~in_group]
        pooled = np.sqrt((a.var(ddof=1) * (len(a) - 1) + b.var(ddof=1) * (len(b) - 1)) / (len(a) + len(b) - 2))
        d = (a.mean() - b.mean()) / pooled if pooled > 0 else 0.0
        p = mannwhitneyu(a, b).pvalue if pooled > 0 else 1.0
        rows.append({"feature": col, "group mean": a.mean(), "rest mean": b.mean(), "d": d, "p": p})
    return pd.DataFrame(rows).sort_values("d", key=np.abs, ascending=False).reset_index(drop=True)
