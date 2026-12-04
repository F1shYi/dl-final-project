"""Known-answer checks of the metric code (CPU only, no model, no data).

    python -I -m tests.test_metrics
"""
import numpy as np
import scipy.linalg

from eval import stats
from eval.metrics import FRAME_LAGS, LAGS, interior, lag_curves, lagged_accuracy


def check(name, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return bool(ok)


def main():
    rng = np.random.default_rng(0)
    out = []

    # Frechet distance and its bootstrap
    d = 16
    x = rng.normal(size=(4000, d)) @ rng.normal(size=(d, d)) + 1.0
    y = rng.normal(size=(6000, d)) @ rng.normal(size=(d, d))
    ref = stats.Reference(y)
    c1, c2 = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    textbook = ((x.mean(0) - y.mean(0)) ** 2).sum() + np.trace(c1) + np.trace(c2) - 2 * np.trace(scipy.linalg.sqrtm(c1 @ c2)).real
    out.append(check("Frechet distance equals |dmu|^2 + tr(C1 + C2 - 2 (C1 C2)^1/2)", abs(stats.frechet(x, ref) - textbook) < 1e-6))
    out.append(check("Frechet distance of a set to itself is zero", abs(stats.frechet(y, ref)) < 1e-6))
    w = rng.multinomial(len(x), np.full(len(x), 1 / len(x))).astype(float)
    out.append(check("bootstrap weights equal repeating the rows (Frechet)",
                     abs(stats.frechet(x, ref, w) - stats.frechet(np.repeat(x, w.astype(int), 0), ref)) < 1e-6))
    xs, ys, ws = x[:300] / 4, y[:500] / 4, w[:300] + 1
    out.append(check("bootstrap weights equal repeating the rows (kernel distance)",
                     abs(stats.kernel_distance(xs, ys, ws) - stats.kernel_distance(np.repeat(xs, ws.astype(int), 0), ys)) < 1e-6))

    # timing of the f0 track: sign and recovery of a known shift
    target = np.repeat(rng.integers(0, 12, size=(6, 40)), 25, axis=1).astype(np.int8)  # notes of 250 ms, 10 ms frames
    early = np.full_like(target, -1)
    early[:, :-15] = target[:, 15:]  # the same notes 150 ms early
    curve = lag_curves(early, target).mean(0)
    out.append(check("a track played 150 ms early reads -150 ms and is fully accurate at that lag",
                     10 * LAGS[curve.argmax()] == -150 and curve.max() == 1.0 and curve[len(LAGS) // 2] < 0.9))

    # chroma-level adherence with a constant offset removed
    chroma = np.repeat(rng.integers(0, 12, size=(8, 20)), 4, axis=1)[:, :79].astype(np.int8)  # notes of 4 frames
    voiced = np.ones_like(chroma, dtype=bool)
    shifted = np.roll(chroma, -1, axis=1)  # one frame early
    by_lag = lagged_accuracy(shifted, chroma, voiced)
    exact = by_lag[:, list(FRAME_LAGS).index(0)].mean()
    out.append(check("a melody one frame early: frame-exact < 1, offset-compensated = 1 at lag -1",
                     exact < 0.8 and np.allclose(by_lag.max(1), 1.0) and (FRAME_LAGS[by_lag.argmax(1)] == -1).all()))
    out.append(check("an on-time melody keeps lag 0 and scores 1",
                     np.allclose(lagged_accuracy(chroma, chroma, voiced).max(1), 1.0)
                     and (FRAME_LAGS[lagged_accuracy(chroma, chroma, voiced).argmax(1)] == 0).all()))
    inside = interior(chroma, voiced)
    out.append(check("frames away from note changes are unaffected by a one-frame shift",
                     inside.any() and (shifted == chroma)[inside].all() and not (shifted == chroma)[voiced & ~inside].all()))
    wrong = (chroma + 1) % 12
    out.append(check("a wrong melody scores 0 under every reading",
                     lagged_accuracy(wrong, chroma, voiced)[:, 0].max() == 0 and not (wrong == chroma)[inside].any()))

    print(f"\n{sum(out)}/{len(out)} checks passed")
    raise SystemExit(0 if all(out) else 1)


if __name__ == "__main__":
    main()
