"""ETK label references and static WORLD input pairs, without checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .export_voice import canon_profile, load_affine_scalers
else:
    from export_voice import canon_profile, load_affine_scalers


# Identifies the ETK v2.0.0 question table tested here, not a training-time claim.
ETK_SHA256 = canon_profile()["model_sha256"]["qst.hed"]
WIDTHS = {"timelag": (278, 1), "duration": (278, 1), "acoustic": (282, 67)}
SHIFT = 50000


def _check_labels(source, timed):
    if (not isinstance(source, list) or not isinstance(timed, list)
            or not source or len(source) != len(timed)):
        raise ValueError("Expected matching source and timed label counts")
    for notes, rows in [(True, source), (False, timed)]:
        previous = None
        for row in rows:
            if (not isinstance(row, list) or len(row) != 3 or not isinstance(row[0], str)
                    or not row[0] or any(type(t) is not int or t % SHIFT for t in row[1:])
                    or not 0 <= row[1] < row[2]):
                raise ValueError("Expected HTS labels with positive 5 ms aligned spans")
            # Multiple phones can belong to the same source note.
            if previous and row[1] != previous[2] and not (
                    notes and row[1:] == previous[1:]):
                raise ValueError("Expected contiguous note or phone boundaries")
            previous = row
    if any(a[0] != b[0] for a, b in zip(source, timed)):
        raise ValueError("Source and timed phonemes differ")


def reference(hed, trace, scalers):
    """Use fixed note and phone boundaries to isolate the input transform."""
    if hashlib.sha256(hed.read_bytes()).hexdigest() != ETK_SHA256:
        raise ValueError("Expected ETK v2.0.0 jp_etk_002.hed in its original order")
    source, timed = [json.loads((trace / f"{name}.json").read_text("utf8"))
                     for name in ("source", "timed")]
    return transform(hed, source, timed, scalers)


def transform(hed, source, timed, scalers):
    """Use only note and phone rows until durations have been predicted."""
    if hashlib.sha256(hed.read_bytes()).hexdigest() != ETK_SHA256:
        raise ValueError("Expected ETK v2.0.0 jp_etk_002.hed in its original order")
    if timed is not None:
        _check_labels(source, timed)
    from nnsvs.gen import fe, hts, get_note_indices, get_pitch_indices, _midi_to_hz, interp1d

    def labels(rows):
        result = hts.HTSLabelFile()
        result.frame_shift = SHIFT
        for text, start, end in rows:
            result.append((start, end, text), strict=False)
        return result

    binary, numeric = hts.load_question_set(hed)
    pitch = list(get_pitch_indices(binary, numeric))
    if (len(binary), len(numeric), pitch) != (263, 15, [263, 264, 265]):
        raise ValueError("Unexpected ETK pitch or question layout")
    phones = labels(source)
    result = {}
    stages = [("timelag", phones[get_note_indices(phones)]), ("duration", phones)]
    if timed is not None:
        stages.append(("acoustic", labels(timed)))
    for stage, units in stages:
        frames = stage == "acoustic"
        x = fe.linguistic_features(units, binary, numeric, add_frame_features=frames,
                                   subphone_features="coarse_coding" if frames else None,
                                   frame_shift=SHIFT)
        if not frames:
            x = x.astype(np.float32)
        for col in pitch:
            x[:, col] = interp1d(_midi_to_hz(x, col, True), kind="slinear")
        result[stage] = scalers[stage].normalize(x)
    return result


def training_pair(features, teacher, scaler):
    """Pair normalized ETK frames and aligned raw static WORLD targets for NNSVS.

    Pass the acoustic StageScalers loaded from the pinned Canon profile.
    Leave batching and reduction-factor trimming to collate_fn_default.
    """
    for name, rows, width in zip(("ETK input", "WORLD target"),
                                 (features, teacher), WIDTHS["acoustic"]):
        if (not isinstance(rows, np.ndarray) or rows.ndim != 2 or rows.shape[1] != width
                or rows.dtype != "<f4" or not np.isfinite(rows).all()):
            raise ValueError(f"Expected finite {name} float32 [frames, {width}]")
    if len(features) != len(teacher) or len(features) < 4:
        raise ValueError("Expected equal frame counts and at least 4 aligned frames")
    if not np.isin(teacher[:, 61], (0, 1)).all():
        raise ValueError("Expected raw WORLD VUV values of 0 or 1")
    if any(v.shape != (67,) for v in (scaler.output_mean, scaler.output_var, scaler.output_scale)):
        raise ValueError("Expected 67 acoustic output coefficients")

    from nnsvs.util import StandardScaler
    transform = StandardScaler(scaler.output_mean, scaler.output_var, scaler.output_scale)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        target = transform.transform(teacher).astype(np.float32, copy=False)
    if not np.isfinite(target).all():
        raise ValueError("Non-finite standardized WORLD target")
    return features, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("hed", "arrays", "pins", "trace", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    scalers = load_affine_scalers(args.arrays, widths=WIDTHS,
                                  pins=json.loads(args.pins.read_text("utf8")))
    result = reference(args.hed, args.trace, scalers)
    args.output.mkdir()
    for name, values in result.items():
        np.save(args.output / f"{name}.npy", values, allow_pickle=False)
        print(name, values.shape)


if __name__ == "__main__":
    main()
