"""Sensor shifts applied to raw magnetometer signals ("ShiftBench for touch").

Each shift stands in for something that really happens to a magnetic skin:
  gain      a new skin instance: magnet strength differs channel to channel
  offset    a reseated skin: constant field offset (taring should remove this)
  rotation  a skin seated a few degrees rotated: x/y axes mix
  drift     temperature drift during a grasp: slow ramp per channel
  noise     electrical noise (motor nearby, loose cable)
  dead_mag  one magnetometer fails and reads a constant
  wear      worn elastomer: weaker response, damped vibration, more noise
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from .data import MAG_COLS

SHIFTS = ["gain", "offset", "rotation", "drift", "noise", "dead_mag", "wear"]


def apply_shift(df: pd.DataFrame, kind: str, severity: float = 1.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = df.copy()
    X = out[MAG_COLS].to_numpy(dtype=float).copy()
    nch = len(MAG_COLS)
    scale = np.std(X, axis=0) + 1e-6
    if kind == "none":
        pass
    elif kind == "gain":
        X *= 1.0 + rng.normal(0, 0.15 * severity, nch)
    elif kind == "offset":
        X += rng.normal(0, 0.5 * severity, nch) * scale
    elif kind == "rotation":
        a = np.deg2rad(10.0 * severity)
        c, s = np.cos(a), np.sin(a)
        for m in range(nch // 3):
            xi, yi = 3 * m, 3 * m + 1
            x, y = X[:, xi].copy(), X[:, yi].copy()
            X[:, xi], X[:, yi] = c * x - s * y, s * x + c * y
    elif kind == "drift":
        slope = rng.normal(0, 0.15 * severity, nch) * scale  # per second
        t = out.groupby("trial", sort=False)["t"].transform(lambda s: s - s.iloc[0]).to_numpy()
        X += t[:, None] * slope[None, :]
    elif kind == "noise":
        X += rng.normal(0, 0.05 * severity, X.shape) * scale
    elif kind == "dead_mag":
        m = rng.integers(nch // 3)
        X[:, 3 * m:3 * m + 3] = np.median(X[:, 3 * m:3 * m + 3], axis=0)
    elif kind == "wear":
        X *= 1.0 - min(0.5, 0.15 * severity)  # weaker magnetic response
        alpha = min(0.6, 0.25 * severity)      # damped vibration: one-pole low-pass per trial
        for idx in out.groupby("trial", sort=False).indices.values():
            X[idx] = _lowpass(X[idx], alpha)
        X += rng.normal(0, 0.03 * severity, X.shape) * scale
    else:
        raise ValueError(f"unknown shift {kind}")
    out[MAG_COLS] = X
    return out


def _lowpass(seg: np.ndarray, alpha: float) -> np.ndarray:
    # y[i] = alpha*y[i-1] + (1-alpha)*x[i], starting at y[0] = x[0]
    zi = (alpha * seg[0])[None, :]
    y, _ = lfilter([1 - alpha], [1, -alpha], seg, axis=0, zi=zi)
    return y


class OnlineShift:
    """The same shifts, applied one sample at a time, for closed-loop simulation.

    Draws its parameters the way `apply_shift` does for the same `seed`, given the
    per-channel `scale` (apply_shift uses the std of the data it's applied to, which
    a streaming loop doesn't have; pass the std of a reference recording).
    gain, offset, rotation and drift match `apply_shift` exactly. noise and wear draw
    fresh noise per sample (same distribution). dead_mag freezes the dead sensor at
    its first reading of the episode instead of its median.

        sh = OnlineShift("wear", seed=1, scale=ref_std); sh.reset()
        for t, x in stream: x_shifted = sh(x, t)
    """

    def __init__(self, kind: str, severity: float = 1.0, seed: int = 0, scale: np.ndarray | None = None):
        if kind not in SHIFTS + ["none"]:
            raise ValueError(f"unknown shift {kind}")
        nch = len(MAG_COLS)
        self.kind, self.severity, self.nch = kind, severity, nch
        self.scale = np.ones(nch) if scale is None else np.asarray(scale, float) + 1e-6
        self.rng = np.random.default_rng(seed)
        r = self.rng
        if kind == "gain":
            self.g = 1.0 + r.normal(0, 0.15 * severity, nch)
        elif kind == "offset":
            self.off = r.normal(0, 0.5 * severity, nch) * self.scale
        elif kind == "drift":
            self.slope = r.normal(0, 0.15 * severity, nch) * self.scale
        elif kind == "dead_mag":
            self.m = int(r.integers(nch // 3))
        elif kind == "rotation":
            a = np.deg2rad(10.0 * severity)
            self.c, self.s = np.cos(a), np.sin(a)
        self.reset()

    def reset(self):
        """Call at the start of every episode (trial)."""
        self.t0 = None
        self.y = None
        self.dead = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.array(x, dtype=float)
        k, sev = self.kind, self.severity
        if self.t0 is None:
            self.t0 = t
        if k == "gain":
            x *= self.g
        elif k == "offset":
            x += self.off
        elif k == "rotation":
            for m in range(self.nch // 3):
                xi, yi = 3 * m, 3 * m + 1
                a, b = x[xi], x[yi]
                x[xi], x[yi] = self.c * a - self.s * b, self.s * a + self.c * b
        elif k == "drift":
            x += (t - self.t0) * self.slope
        elif k == "noise":
            x += self.rng.normal(0, 0.05 * sev, self.nch) * self.scale
        elif k == "dead_mag":
            sl = slice(3 * self.m, 3 * self.m + 3)
            if self.dead is None:
                self.dead = x[sl].copy()
            x[sl] = self.dead
        elif k == "wear":
            x *= 1.0 - min(0.5, 0.15 * sev)
            alpha = min(0.6, 0.25 * sev)
            self.y = x if self.y is None else alpha * self.y + (1 - alpha) * x
            x = self.y + self.rng.normal(0, 0.03 * sev, self.nch) * self.scale
        return x
