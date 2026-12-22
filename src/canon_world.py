"""Restore Canon v1 static streams and synthesize a local WORLD reference."""
import numpy as np

RATE = 48000
PERIOD = 5.0


def static_streams(scaler, normalized):
    if (normalized.ndim != 2 or normalized.shape[1] != 67 or not len(normalized)
            or normalized.dtype != "<f4"):
        raise ValueError("Expected Canon acoustic float32 [frames, 67]")
    return np.split(scaler.denormalize(normalized), [60, 61, 62], axis=1)


def synthesize(scaler, normalized):
    import pyworld

    mgc, lf0, vuv, bap = static_streams(scaler, normalized)
    fft = pyworld.get_cheaptrick_fft_size(RATE)
    spectrum = pyworld.decode_spectral_envelope(np.ascontiguousarray(mgc), RATE, fft)
    ap = pyworld.decode_aperiodicity(np.ascontiguousarray(bap), RATE, fft)
    unvoiced = vuv[:, 0] < 0.5
    ap[unvoiced, 0] = 1.0
    np.clip(ap, 0, 1, out=ap)
    f0 = np.zeros(len(lf0))
    voiced = ~unvoiced & (lf0[:, 0] != 0)
    f0[voiced] = np.exp(lf0[voiced, 0])
    if (not all(np.isfinite(x).all() for x in (spectrum, ap, f0))
            or np.any(spectrum < 0) or np.any(f0 >= RATE / 2)):
        raise ValueError("Invalid Canon WORLD parameters")
    wave = pyworld.synthesize(f0, spectrum, ap, RATE, PERIOD)
    if not np.isfinite(wave).all() or not np.any(wave):
        raise ValueError("Invalid Canon WORLD waveform")
    return f0, spectrum, ap, wave
