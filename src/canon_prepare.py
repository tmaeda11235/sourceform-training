"""Prepare aligned Canon inputs from synchronized MusicXML and dry mono WAV."""
import json
from pathlib import Path
import re

import numpy as np

if __package__:
    from .canon_timing import predict
    from .canon_weights import scalers
    from .canon_world import PERIOD, RATE
    from .etk_inputs import SHIFT, training_pair, transform
else:
    from canon_timing import predict
    from canon_weights import scalers
    from canon_world import PERIOD, RATE
    from etk_inputs import SHIFT, training_pair, transform


def _rows(labels):
    return [[text, int(start), int(end)] for start, end, text in labels]


def score_inputs(xml, source, stats):
    """Apply the same ETK questions, timing networks and scalers as synthesis."""
    import pysinsy
    from nnsvs.gen import hts, get_note_indices, postprocess_duration, _is_silence

    contexts = pysinsy.extract_fullcontext(str(xml))
    if not contexts:
        raise ValueError("Expected a Japanese singing score with lyrics")
    labels = hts.HTSLabelFile.create_from_contexts(contexts)
    labels.round_()
    hed = source / "jp_etk_002.hed"
    rows = _rows(labels)
    features = transform(hed, rows, None, stats)
    base = source / "nnsvs_premium_acoustic_base_v1"

    def estimate(stage):
        mu, sigma = predict(base / stage / "model.pth", stage, features[stage])
        return stats[stage].denormalize(mu), sigma

    lag, _ = estimate("timelag")
    limits = np.array([40 if _is_silence(labels.contexts[i]) else 20
                       for i in get_note_indices(labels)])[:, None]
    lag = np.clip(np.round(lag), -limits, limits) * SHIFT
    mu, sigma = estimate("duration")
    var = np.maximum(sigma ** 2 * stats["duration"].output_var, 1e-14)
    timed = postprocess_duration(labels, (mu, var), lag, frame_period=PERIOD)
    return transform(hed, rows, _rows(timed), stats)["acoustic"]


def world_targets(path, frames):
    """Static [60 WORLD envelope, continuous log-F0, VUV, 5 coded AP] at 5 ms."""
    import pyworld
    import soundfile as sf
    from scipy.signal import resample_poly

    info = sf.info(path)
    if info.format != "WAV" or info.channels != 1 or info.frames < 1:
        raise ValueError("Expected a non-empty mono WAV")
    audio, rate = sf.read(path)
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) > 1:
        raise ValueError("Expected finite audio within [-1, 1]")
    if rate != RATE:
        audio = resample_poly(audio, RATE, rate)
    if frames < 4 or len(audio) < frames * (RATE // 200):
        raise ValueError("Recording is shorter than the score")
    audio = np.ascontiguousarray(audio[:frames * (RATE // 200)])
    f0, t = pyworld.dio(audio, RATE, f0_floor=60, f0_ceil=1100, frame_period=PERIOD)
    f0 = pyworld.stonemask(audio, f0, t, RATE)
    voiced = f0 > 0
    if not voiced[:frames].any():
        raise ValueError("No voiced audio")
    spectrum = pyworld.cheaptrick(audio, f0, t, RATE)
    ap = pyworld.d4c(audio, f0, t, RATE)
    mgc = pyworld.code_spectral_envelope(spectrum, RATE, 60)
    lf0 = np.interp(t, t[voiced], np.log(f0[voiced]))
    bap = pyworld.code_aperiodicity(ap, RATE)
    # WORLD includes one extra time point at the end of an exact frame boundary.
    return np.column_stack((mgc, lf0, voiced, bap))[:frames].astype("<f4")


def prepare_canon(folder: Path, cfg: dict, source: Path) -> None:
    """Write only checked pairs. The worker owns the dataset status transition."""
    stats = scalers(source)
    report = []
    for item in cfg["items"]:
        key = item["id"]
        if not re.fullmatch(r"[\w-]+", key):
            raise ValueError("Invalid take ID")
        row = {"id": key, "split": item["split"]}
        report.append(row)
        x = score_inputs(folder / f"{key}.xml", source, stats)
        pad = round(item.get("padding", 0) * 200)
        if pad:
            x = x[pad:-pad]
        try:
            y = world_targets(folder / f"{key}.input.wav", len(x))
            training_pair(x, y, stats["acoustic"])
        except ValueError as exc:
            row["rejected"] = str(exc)
            continue
        np.savez(folder / f"{key}.features.npz", x=x, y=y)
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    if not any(row["split"] == "train" and "rejected" not in row for row in report):
        raise ValueError("No accepted training takes. See report.json.")
