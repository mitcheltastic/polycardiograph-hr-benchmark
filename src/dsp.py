"""Small, shared signal-processing helpers (zero-phase Butterworth filters, envelopes)."""
from __future__ import annotations

import numpy as np
from scipy import signal as ss


def butter_sos(fs: float, low: float | None = None, high: float | None = None, order: int = 2):
    if low and high:
        return ss.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    if low:
        return ss.butter(order, low, btype="highpass", fs=fs, output="sos")
    if high:
        return ss.butter(order, high, btype="lowpass", fs=fs, output="sos")
    raise ValueError("need low and/or high")


def filt(x: np.ndarray, fs: float, low: float | None = None, high: float | None = None,
         order: int = 2) -> np.ndarray:
    """Zero-phase Butterworth (sosfiltfilt). `order` is per pass (effective order doubles)."""
    return ss.sosfiltfilt(butter_sos(fs, low, high, order), np.asarray(x, float))


def downsample(x: np.ndarray, factor: int) -> np.ndarray:
    """Anti-aliased integer downsampling (polyphase FIR)."""
    return ss.resample_poly(np.asarray(x, float), 1, factor)


def envelope(x: np.ndarray, fs: float, band: tuple[float, float], smooth_hz: float = 10.0) -> np.ndarray:
    """Band-pass -> |Hilbert| -> low-pass smoothing. Used for PCG/SCG beat envelopes."""
    xb = filt(x, fs, band[0], band[1], order=2)
    env = np.abs(ss.hilbert(xb))
    return filt(env, fs, high=smooth_hz, order=2)
