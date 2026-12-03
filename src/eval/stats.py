"""Distances between embedding sets and song-level bootstrap."""
import numpy as np
import scipy.linalg


class Reference:
    """Mean / covariance of a reference embedding set, with the matrix square root needed by the Frechet distance."""

    def __init__(self, emb):
        emb = np.asarray(emb, dtype=np.float64).reshape(-1, emb.shape[-1])
        self.emb, self.mu, self.cov = emb, emb.mean(0), np.cov(emb, rowvar=False)
        self.cov_sqrt = np.real(scipy.linalg.sqrtm(self.cov))


def frechet(x, ref, weights=None):
    """Frechet distance between the Gaussian fit of `x` [n, d] (optionally with integer row weights) and `ref`.

    |mu_x - mu_r|^2 + tr(C_x) + tr(C_r) - 2 tr((C_x C_r)^1/2); the last trace is evaluated through the symmetric
    matrix C_r^1/2 C_x C_r^1/2, which has the same eigenvalues as C_x C_r.
    """
    x = np.asarray(x, dtype=np.float64)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=np.float64)
    n = w.sum()
    mu = (w[:, None] * x).sum(0) / n
    xc = x - mu
    cov = (xc * w[:, None]).T @ xc / (n - 1)
    eig = np.linalg.eigvalsh(ref.cov_sqrt @ cov @ ref.cov_sqrt)
    diff = mu - ref.mu
    return float(diff @ diff + np.trace(cov) + np.trace(ref.cov) - 2 * np.sqrt(np.clip(eig, 0, None)).sum())


def kernel_distance(x, ref_emb, weights=None):
    """Unbiased MMD^2 with the cubic polynomial kernel of KID, k(a, b) = (a.b / d + 1)^3  (x1000 for readability)."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(ref_emb, dtype=np.float64)
    d = x.shape[1]
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=np.float64)
    n, m = w.sum(), len(y)
    kxx = (x @ x.T / d + 1) ** 3
    kyy_sum = ((y @ y.T / d + 1) ** 3).sum() - (((y * y).sum(1) / d + 1) ** 3).sum()
    kxy = ((x @ y.T / d + 1) ** 3).sum(1)
    xx = (w @ kxx @ w - (w * np.diag(kxx)).sum()) / (n * (n - 1))
    return float(1000 * (xx + kyy_sum / (m * (m - 1)) - 2 * (w @ kxy) / (n * m)))


def bootstrap_weights(n_songs, n_boot=1000, seed=0):
    """[n_boot, n_songs] resampling counts; songs are the unit (all seeds of a song move together).
    The same matrix is used for every run of a benchmark, which makes all comparisons paired."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_songs, np.full(n_songs, 1 / n_songs), size=n_boot).astype(np.float64)


def interval(samples, level=95):
    lo, hi = np.percentile(samples, [(100 - level) / 2, 100 - (100 - level) / 2])
    return float(lo), float(hi)
