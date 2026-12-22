"""Offline checks of the pinned Canon v1 reference."""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from canon_weights import acoustic, pinned, scalers, tensors
from export_voice import canon_profile


def compare_stages(model, values):
    import torch
    x = torch.from_numpy(values)[None]
    n = len(values)
    with torch.no_grad():
        torch.manual_seed(42)
        expected = model.inference(x, [n])[0]
        # NNSVS 0.1.1 pads a complete block even at a multiple of four.
        pad = 4 - n % 4
        features = torch.nn.functional.pad(x, (0, 0, 0, pad), mode="replicate")
        lengths = [n + pad]
        torch.manual_seed(42)
        lf0 = model.lf0_model.inference(features, lengths)
        cond = torch.cat([features, lf0], dim=-1)
        mgc = model.mgc_model.inference(cond, lengths)
        bap = model.bap_model.inference(cond, lengths)
        vuv = model.vuv_model.inference(torch.cat([features, mgc, lf0], dim=-1), lengths)
        actual = torch.cat([mgc, lf0, vuv, bap], dim=-1)[:, :n]
        assert actual.shape == (1, n, 67) and torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        print("matched", n, [tuple(s.shape) for s in (mgc, lf0, vuv, bap)], flush=True)
        return actual[0].numpy()


def test_reject_unverified_shape_table(tmp_path):
    import pytest
    (tmp_path / "static-weight-shapes.json").write_text("{}")
    with pytest.raises(ValueError, match="Unexpected SHA256: static-weight-shapes.json"):
        next(tensors(tmp_path))


def test_static_streams():
    import pytest
    from canon_world import static_streams
    from export_voice import StageScalers
    x = np.ones((1, 67), np.float32)
    scaler = StageScalers(None, None, np.arange(67), np.full(67, 2.), np.full(67, 4.))
    mgc, lf0, vuv, bap = static_streams(scaler, x)
    np.testing.assert_array_equal(mgc, np.arange(2, 62)[None])
    assert lf0.item() == 62 and vuv.item() == 63
    np.testing.assert_array_equal(bap, np.arange(64, 69)[None])
    for bad in (x[:0], x[:, :-1], x.astype(float), np.ones((1, 68), np.float32)):
        with pytest.raises(ValueError, match="frames, 67"):
            static_streams(scaler, bad)
    x[0, 66] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        static_streams(scaler, x)


def test_predicted_timing():
    import pytest
    from etk_inputs import SHIFT, _check_labels
    if not os.environ.get("CANON_TIMED_REFERENCE"):
        pytest.skip("Requires Canon ONNX timing traces and acoustic references")
    root = Path(os.environ["CANON_TIMED_REFERENCE"])
    for case, notes, phones, frames in [("short", 4, 4, 400), ("higher", 4, 4, 400),
                                       ("long", 7, 11, 800)]:
        source, timed = [json.loads((root / case / f"{name}.json").read_bytes())
                         for name in ("source", "timed")]
        _check_labels(source, timed)
        assert len(timed) == phones and timed[0][1] == 0 and timed[-1][2] == frames * SHIFT
        for stage, length in [("timelag", notes), ("duration", phones)]:
            for field in ("x", "mean", "sigma"):
                x = np.load(root / case / f"{stage}.{field}.npy", allow_pickle=False)
                assert x.shape == (1, length, 278 if field == "x" else 1)
                assert np.isfinite(x).all() and (field != "sigma" or (x > 0).all())
        for path, shape in [(root / case / "acoustic.npy", (frames, 282)),
                            (root / f"acoustic-reference-{case}.npy", (frames, 67)),
                            (root / f"world-reference/{case}.npy", (frames * 240,))]:
            values = np.load(path, allow_pickle=False)
            assert values.shape == shape and np.isfinite(values).all() and values.any()


def test_acoustic_reference():
    import pytest
    from canon_world import static_streams
    if not os.environ.get("CANON_ACOUSTIC_REFERENCE"):
        pytest.skip("Requires local Canon v1 fixed-seed acoustic references")
    root = Path(os.environ["CANON_ACOUSTIC_REFERENCE"])
    assert sum(1 for _ in tensors(root)) == 469
    scaler = scalers(root)["acoustic"]
    medians = {}
    for case, length in [("probe", 17), ("short", 392), ("higher", 392), ("long", 791)]:
        normalized = np.load(root / f"acoustic-reference-{case}.npy", allow_pickle=False)
        assert normalized.shape == (length, 67) and normalized.dtype == "<f4"
        mgc, lf0, vuv, bap = static_streams(scaler, normalized)
        assert np.ptp(mgc, axis=0).min() > 0 and np.ptp(bap, axis=0).min() > 0
        voiced = vuv >= 0.5
        assert voiced.any() and (case == "probe" or not voiced.all())
        hz = np.exp(lf0[voiced])
        assert np.isfinite(hz).all() and (hz > 0).all()
        medians[case] = np.median(hz)
    assert medians["higher"] > medians["short"]


def compare_world(root, timed=None):
    from canon_world import synthesize
    from nnsvs.gen import gen_world_params
    import pyworld
    from scipy.io import wavfile

    pinned(root / "nnsvs_premium_acoustic_base_v1/acoustic/config.yaml",
           canon_profile()["model_sha256"]["acoustic_config.yaml"])
    scaler = scalers(root)["acoustic"]
    waves = {}
    base = timed or root
    cases = ([("short", 400), ("higher", 400), ("long", 800)] if timed else
             [("probe", 17), ("short", 392), ("higher", 392), ("long", 791)])
    for case, n in cases:
        x = np.load(base / f"acoustic-reference-{case}.npy", allow_pickle=False)
        actual = synthesize(scaler, x)
        raw = x.astype(float) * scaler.output_scale + scaler.output_mean
        expected = gen_world_params(raw[:, :60], raw[:, 60:61], raw[:, 61:62], raw[:, 62:],
                                    48000, vuv_threshold=0.5, use_world_codec=True)
        for a, b in zip(actual[:3], expected):
            np.testing.assert_array_equal(a, b)
        wave = actual[3]
        np.testing.assert_array_equal(wave, pyworld.synthesize(*expected, 48000, 5.0))
        assert wave.shape == (n * 240,)
        print(case, len(wave), "matched")
        waves[case] = wave
    gain = 0.9 / max(abs(w).max() for w in waves.values())
    output = base / "world-reference"
    output.mkdir()
    for case, wave in waves.items():
        np.save(output / f"{case}.npy", wave, allow_pickle=False)
        wavfile.write(output / f"{case}.wav", 48000, np.rint(wave * gain * 32767).astype("<i2"))


def compare_timing(root, traces, output):
    import copy
    from types import SimpleNamespace
    import torch
    from nnsvs.gen import hts, predict_timing
    from nnsvs.model import VariancePredictor
    from nnsvs.util import MinMaxScaler, StandardScaler
    from etk_inputs import ETK_SHA256, SHIFT, reference
    from probe_onnx import convert

    hed = root / "jp_etk_002.hed"
    pinned(hed, ETK_SHA256)
    binary, numeric = hts.load_question_set(hed)
    stats = scalers(root)
    args = {}
    for stage, depth, kernel, drop in [("timelag", 2, 3, 0.6), ("duration", 5, 5, 0.5)]:
        model = VariancePredictor(in_dim=278, out_dim=1, num_layers=depth, hidden_dim=256,
                                  kernel_size=kernel, dropout=drop, use_mdn=True, num_gaussians=4)
        model.load_state_dict({k: torch.from_numpy(v) for k, v in tensors(root, stage)})
        s = stats[stage]
        args[stage + "_model"] = model.eval()
        args[stage + "_config"] = SimpleNamespace(has_dynamic_features=[False])
        args[stage + "_in_scaler"] = MinMaxScaler(s.input_min, s.input_scale)
        args[stage + "_out_scaler"] = StandardScaler(s.output_mean, s.output_var, s.output_scale)

    output.mkdir()
    for case in ("short", "higher", "long"):
        source = (traces / f"labels-{case}/scalers/source.json").read_bytes()

        def timing(models):
            labels = hts.HTSLabelFile()
            labels.frame_shift = SHIFT
            for text, start, end in json.loads(source):
                labels.append((start, end, text), strict=False)
            timed = predict_timing("cpu", labels, binary, numeric, **models,
                                   force_clip_input_features=False)
            return [[text, int(start), int(end)] for start, end, text in timed]

        expected = timing(args)
        runtime = copy.deepcopy(args)
        reports = {"timelag": {}, "duration": {}}
        for stage, report in reports.items():
            convert(runtime[stage + "_model"], output / f"{stage}.onnx", report)
        actual = timing(runtime)
        assert actual == expected
        dest = output / case
        dest.mkdir()
        for stage, report in reports.items():
            for field in ("mean", "sigma"):
                assert not report[field]["failed"], report
            for field in ("x", "mean", "sigma"):
                name = f"{stage}.{field}.npy"
                (output / name).rename(dest / name)
        (dest / "source.json").write_bytes(source)
        (dest / "timed.json").write_text(json.dumps(actual))
        values = reference(hed, dest, stats)["acoustic"]
        np.save(dest / "acoustic.npy", values, allow_pickle=False)
        print(case, actual[0][1], actual[-1][2], values.shape, reports, flush=True)


if __name__ == "__main__":
    if sys.argv[2:] == ["--world"]:
        compare_world(Path(sys.argv[1]))
        sys.exit(0)
    import torch
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    if sys.argv[2] == "--timing":
        compare_timing(root, Path(sys.argv[3]), Path(sys.argv[4]))
        sys.exit(0)
    model = acoustic(root)
    print("loaded", len(model.state_dict()), flush=True)
    timed = Path(sys.argv[3]) if sys.argv[2] == "--timed" else None
    for case in (sys.argv[4:] if timed else sys.argv[2:]):
        source = "short" if case == "probe" else case
        path = timed / source if timed else root / f"nnsvs-{source}"
        x = np.load(path / "acoustic.npy", allow_pickle=False)
        if case == "probe":
            x = x[100:117]
        assert x.ndim == 2 and x.shape[1] == 282 and x.dtype == "<f4" and np.isfinite(x).all()
        result = compare_stages(model, x)
        with ((timed or root) / f"acoustic-reference-{case}.npy").open("xb") as output:
            np.save(output, result, allow_pickle=False)
    if timed:
        compare_world(root, timed)
