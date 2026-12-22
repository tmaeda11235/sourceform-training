"""Local conversion experiment for a trusted NNSVS reference. No distribution."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

if __package__:
    from . import export_voice as reference
else:
    import export_voice as reference


def compare(expected, actual, *, song_frames=None):
    if (actual.shape != expected.shape or not expected.size
            or not np.isfinite(actual).all() or not np.isfinite(expected).all()):
        raise ValueError("Invalid output shape or non-finite prediction")
    error = np.abs(expected.astype(np.float64) - actual)
    failed = error > reference.FORMAT["atol"] + reference.FORMAT["rtol"] * np.abs(expected)
    report = dict(shape=list(expected.shape), max_abs=float(error.max()), failed=int(failed.sum()))
    if song_frames is not None:
        # Preserve the original comparison, including failures on replicated input rows.
        rows = np.flatnonzero(failed.any(axis=1))
        report["song_rows"] = rows[rows < song_frames].tolist()
        report["padding_rows"] = rows[rows >= song_frames].tolist()
    return report


def compare_static_vuv(expected, actual, scaler, *, song_frames):
    """Keep raw prediction diagnostics separate from the static WORLD decision."""
    if expected.ndim != 2 or expected.shape[1] != 1 or not 0 < song_frames <= len(expected):
        raise ValueError("Expected one VUV column and valid song frame count")
    raw = compare(expected, actual, song_frames=song_frames)

    def voiced(values):
        restored = values[:, 0].astype(np.float64) * scaler.output_scale[61] + scaler.output_mean[61]
        if not np.isfinite(restored).all():
            raise ValueError("Non-finite restored VUV")
        return restored >= 0.5

    raw["decision_rows"] = np.flatnonzero(voiced(expected) != voiced(actual)).tolist()
    return raw


def compare_static_world(expected, actual, scaler, *, same_input=None):
    """Check only the static 67-column WORLD synthesis path, never training losses."""
    if expected.ndim != 2 or expected.shape[1] != 67 or actual.shape != expected.shape:
        raise ValueError("Expected matching static WORLD matrices with 67 columns")
    frames = len(expected)
    reports = {}
    if same_input is not None:
        if len(same_input[0]) != frames + 4 - frames % 4:
            raise ValueError("Expected the complete padded VUV sequence")
        reports["same-input vuv"] = compare_static_vuv(*same_input, scaler, song_frames=frames)
    for name, columns in [("mgc", slice(60)), ("lf0", slice(60, 61)),
                          ("vuv", slice(61, 62)), ("bap", slice(62, 67))]:
        a, b = expected[:, columns], actual[:, columns]
        reports[name] = (compare_static_vuv(a, b, scaler, song_frames=frames)
                         if name == "vuv" else compare(a, b))
    synthesis = all(not r["decision_rows"] if "decision_rows" in r else not r["failed"]
                    for r in reports.values())
    return dict(synthesis_match=synthesis, strict_match=not any(r["failed"] for r in reports.values()),
                stages=reports)


def convert(model, path, report):
    import onnxruntime as ort
    import torch
    from nnsvs.model import MDN, VariancePredictor
    from torch.onnx.operators import shape_as_tensor

    predict = model.inference

    class Stage(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.network = model

        def forward(self, x):
            lengths = shape_as_tensor(x)[1:2]
            if isinstance(self.network, MDN) or (
                    isinstance(self.network, VariancePredictor) and self.network.use_mdn):
                # NNSVS's one-hot scatter captures the trace length. Select
                # the same most likely component directly along the mixture axis.
                weights, log_sigma, mu = self.network(x, lengths)
                index = weights.argmax(dim=2, keepdim=True)
                if index.ndim == 3:
                    index = index.unsqueeze(-1).expand_as(mu[:, :, :1, :])
                return mu.gather(2, index).squeeze(2), log_sigma.gather(2, index).squeeze(2).exp()
            return predict(x, lengths)

    def run(x, lengths):
        if x.shape[0] != 1 or list(lengths) != [x.shape[1]] or report:
            raise ValueError("Expected one unpadded sequence per stage")
        expected = predict(x, lengths)
        outputs = expected if isinstance(expected, tuple) else (expected,)
        names = ["mean", "sigma"] if len(outputs) == 2 else ["features"]
        if not path.exists():
            torch.onnx.export(Stage().eval(), x, str(path), opset_version=17,
                              input_names=["x"], output_names=names,
                              dynamic_axes={key: {1: "time"} for key in ["x", *names]})
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(path.read_bytes(), options, providers=["CPUExecutionProvider"])
        inputs = x.detach().numpy()
        actual = session.run(names, {"x": inputs})
        np.save(path.with_suffix(".x.npy"), inputs, allow_pickle=False)
        report["input_shape"] = list(inputs.shape)
        for key, target, value in zip(names, outputs, actual, strict=True):
            report[key] = compare(target.detach().numpy(), value)
            np.save(path.with_suffix(f".{key}.npy"), target.detach().numpy(), allow_pickle=False)
        tensors = tuple(map(torch.from_numpy, actual))
        return tensors if isinstance(expected, tuple) else tensors[0]

    model.inference = run


def synthesize(engine, timing, acoustic, root):
    import pyworld
    from nnmnkwii.io.hts import HTSLabelFile
    from nnsvs.gen import gen_world_params

    labels = HTSLabelFile()
    for context, start, end in timing:
        labels.append((start, end, context))
    streams = engine.postprocess_acoustic(labels, acoustic.copy())
    rate = int(engine.sample_rate)
    period = float(engine.config.frame_period)
    f0, spectrum, ap = gen_world_params(
        *streams, rate, vuv_threshold=0.5, use_world_codec=engine.config.get("use_world_codec", False))
    wave = pyworld.synthesize(f0, spectrum, ap, rate, period)
    if not np.isfinite(wave).all() or not wave.size or not np.any(wave):
        raise ValueError("Invalid WORLD waveform")
    lf0, vuv = streams[1:3]
    root.mkdir(exist_ok=True)
    np.save(root / "f0.npy", np.column_stack((lf0, vuv, f0)).astype("<f8", order="C"))
    np.save(root / "spectrum.npy", spectrum)
    np.save(root / "aperiodicity.npy", ap)
    return f0, wave


def world_metrics(expected, actual):
    base, audio = expected
    f0, wave = actual
    hz = compare(base, f0)
    samples = compare(audio, wave)
    rms = float(np.sqrt(np.mean(audio ** 2)))
    difference = float(np.sqrt(np.mean((audio - wave) ** 2)))
    if not rms:
        raise ValueError("Silent WORLD reference")
    return dict(f0_hz=hz, waveform=samples, voiced_frames=int(np.count_nonzero(base)),
                voicing_changes=int(np.count_nonzero((base > 0) != (f0 > 0))),
                rms_difference=difference, relative_rms_error=difference / rms)


def compare_world(engine, root, labels, expected, timing, acoustic):
    from scipy.io.wavfile import write

    baseline = synthesize(engine, labels, expected, root)
    replay = synthesize(engine, timing, acoustic, root / "onnx")
    metrics = world_metrics(baseline, replay)
    # WORLD may return samples on an int16-like scale. Keep a common gain
    # for listening and compare the original, unscaled float64 signals.
    gain = 0.8 / max(np.abs(baseline[1]).max(), np.abs(replay[1]).max())
    metrics.update(wav_gain=float(gain), sample_rate=int(engine.sample_rate))
    for path, (_, wave) in ((root, baseline), (root / "onnx", replay)):
        write(path / "world.wav", metrics["sample_rate"], (wave * gain).astype(np.float32))
    (root / "world.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")


def trace_scaler(scaler, method, prefix):
    """Capture both sides before clipping or in-place downstream changes."""
    original = getattr(scaler, method)

    def traced(x):
        result = original(x)
        for suffix, array in (("before", x), ("after", result)):
            if array.ndim != 2 or not np.isfinite(array).all():
                raise ValueError("Expected a finite [time, feature] matrix")
            path = prefix.parent / f"{prefix.name}.{suffix}.npy"
            with path.open("xb") as stream:
                np.save(stream, np.ascontiguousarray(array), allow_pickle=False)
        return result

    setattr(scaler, method, traced)


def trace_labels(engine, folder):
    """Trace the NNSVS 0.1.1 timing constraints and discrete pitch features."""
    from nnsvs.gen import fe, get_note_indices

    adjust = engine.postprocess_duration
    shift = int(engine.config.frame_period * 1e4)

    def save_labels(name, labels):
        rows = [[text, int(start), int(end)] for start, end, text in labels]
        (folder / name).write_text(json.dumps(rows), encoding="utf8")

    def traced(labels, durations, lag):
        save_labels("source.json", labels)
        indices = get_note_indices(labels)
        np.save(folder / "note_indices.npy", np.asarray(indices, dtype="<i8"))
        np.save(folder / "lag.npy", lag)
        if not isinstance(durations, tuple) or len(durations) != 2:
            raise ValueError("Expected MDN duration mean and variance")
        np.save(folder / "duration.variance.npy", durations[1])
        binary, numeric = engine.binary_dict, engine.numeric_dict
        phones = fe.linguistic_features(labels, binary, numeric, add_frame_features=False,
                                        subphone_features=None, frame_shift=shift)
        np.save(folder / "phone.npy", np.ascontiguousarray(phones, dtype="<f8"))
        timed = adjust(labels, durations, lag)
        save_labels("timed.json", timed)
        frames = fe.linguistic_features(
            timed, binary, numeric, add_frame_features=True, frame_shift=shift,
            subphone_features=engine.acoustic_config.get("subphone_features", "coarse_coding"))
        np.save(folder / "frame.npy", np.ascontiguousarray(frames, dtype="<f8"))
        return timed

    engine.postprocess_duration = traced


def world_profile(model):
    """Match the tested column order, processing and scalers before loading weights."""
    profile = json.loads(Path(__file__).with_name("world_profile.json").read_text("utf8"))
    for name in profile["model_sha256"]:
        reference.pinned_bytes(model, name, profile["model_sha256"])
    return profile


def probe(package, digest, output, *, reuse_graphs=None, world=False, trace=False):
    package, output = Path(package).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(package):
        raise ValueError("Choose a new output directory outside the reference")
    info, labels, expected = reference._inspect_reference(package, digest)
    report = dict(sha256=info["sha256"], opset=17, stages={},
                  configuration=world_profile(package / "model"))
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "graphs"
        root.mkdir()
        if reuse_graphs is not None:
            source = Path(reuse_graphs)
            previous = json.loads((source / "report.json").read_text("utf8"))
            if previous["reference_match"] is not True or previous["opset"] != report["opset"]:
                raise ValueError("Expected a successful probe with the same opset")
            for stage in reference.STAGES:
                graph = source / (stage + ".onnx")
                (root / graph.name).write_bytes(graph.read_bytes())

        predictor = None

        def prepare(engine):
            nonlocal predictor
            predictor = engine
            if trace:
                folder = root / "scalers"
                folder.mkdir()
                trace_labels(engine, folder)
                np.save(folder / "pitch_indices.npy", np.asarray(engine.pitch_indices, dtype="<i8"))
            for stage in reference.STAGES:
                if trace:
                    trace_scaler(getattr(engine, stage + "_in_scaler"), "transform",
                                 folder / f"{stage}.input")
                    trace_scaler(getattr(engine, stage + "_out_scaler"), "inverse_transform",
                                 folder / f"{stage}.output")
                details = report["stages"][stage] = {}
                convert(getattr(engine, stage + "_model"), root / (stage + ".onnx"), details)

        timing, acoustic, _ = reference._predict(
            package / "model", package / "dictionary", package / "phrase.xml", prepare_engine=prepare)
        if not all(report["stages"].values()):
            raise ValueError("Some stages were not evaluated")
        if trace:
            folder = root / "scalers"
            for stage in reference.STAGES:
                for side in ("input", "output"):
                    if not (folder / f"{stage}.{side}.after.npy").is_file():
                        raise ValueError(f"Missing scaler operation: {stage} {side}")
            np.save(folder / "acoustic.static.npy", acoustic)
        report["timing_match"] = timing == labels
        report["acoustic"] = compare(expected, acoustic)
        report["stage_failures"] = sum(
            value["failed"] for stage in report["stages"].values()
            for key, value in stage.items() if key != "input_shape")
        report["reference_match"] = (report["timing_match"] and not report["acoustic"]["failed"]
                                     and not report["stage_failures"])
        if world:
            compare_world(predictor, root, labels, expected, timing, acoustic)
        report["graph_sha256"] = {
            stage: hashlib.sha256((root / f"{stage}.onnx").read_bytes()).hexdigest()
            for stage in reference.STAGES
        }
        (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        root.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package")
    parser.add_argument("output")
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--reuse-graphs", help="Use a trusted prior probe's graphs without exporting")
    parser.add_argument("--world", action="store_true", help="Also compare WORLD synthesis")
    parser.add_argument("--trace", action="store_true", help="Record input and output scaler matrices")
    args = parser.parse_args()
    result = probe(args.package, args.sha256, args.output, reuse_graphs=args.reuse_graphs,
                   world=args.world, trace=args.trace)
    print(json.dumps(result))
    raise SystemExit(0 if result["reference_match"] else 1)
