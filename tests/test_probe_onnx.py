import json
import os
from pathlib import Path

import numpy as np
import pytest

import probe_onnx as probe


@pytest.mark.parametrize("value", [np.array([]), np.array([np.inf]), np.array([np.nan])])
def test_invalid_predictions(value):
    with pytest.raises(ValueError):
        probe.compare(np.ones(1), value)
    with pytest.raises(ValueError):
        probe.compare(value, np.ones(1))


@pytest.mark.parametrize("length,song,padding", [
    (8, [], []),
    (8, [0, 3], [4, 7]),
    (8, [], [4]),
    (4, [0, 3], []),
])
def test_vuv_failure_rows(length, song, padding):
    expected = np.zeros((length, 1))
    actual = np.full_like(expected, probe.reference.FORMAT["atol"])
    actual[song + padding, 0] = 1
    original = probe.compare(expected, actual)
    assert original["failed"] == len(song) + len(padding)
    report = probe.compare(expected, actual, song_frames=4)
    assert report == dict(original, song_rows=song, padding_rows=padding)


@pytest.fixture
def static_scaler():
    return probe.reference.StageScalers(None, None, np.full(67, 0.5), np.full(67, 2.), np.ones(67))


def test_static_world_keeps_raw_diagnostic(static_scaler):
    a = np.zeros((4, 67), np.float32)
    b = a.copy()
    b[-1, 61] = 0.1
    padded = np.zeros((8, 1), np.float32)
    same = padded.copy()
    same[4] = 0.2
    report = probe.compare_static_world(a, b, static_scaler, same_input=(padded, same))
    assert report["synthesis_match"] and not report["strict_match"]
    assert report["stages"]["vuv"]["song_rows"] == [3]
    assert report["stages"]["same-input vuv"]["padding_rows"] == [4]
    assert report["stages"]["vuv"]["decision_rows"] == []


@pytest.mark.parametrize("row", [0, 3, 4, 7])
def test_static_world_rejects_a_single_decision_flip_even_inside_tolerance(static_scaler, row):
    a = np.zeros((4, 67), np.float32)
    b = a.copy()
    padded = np.zeros((8, 1), np.float32)
    same = padded.copy()
    if row < 4:
        b[row, 61] = -1e-7
    else:
        same[row] = -1e-7
    report = probe.compare_static_world(a, b, static_scaler, same_input=(padded, same))
    assert not report["synthesis_match"] and report["strict_match"]
    assert report["stages"]["vuv" if row < 4 else "same-input vuv"]["decision_rows"] == [row]


def test_static_world_preserves_all_other_columns(static_scaler):
    a = np.zeros((4, 67), np.float32)
    for column in range(67):
        if column != 61:
            b = a.copy()
            b[0, column] = 1
            report = probe.compare_static_world(a, b, static_scaler)
            assert not report["synthesis_match"] and not report["strict_match"]
    with pytest.raises(ValueError, match="complete padded"):
        probe.compare_static_world(a, a, static_scaler, same_input=(a[:, 61:62], a[:, 61:62]))
    b[0, 61] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        probe.compare_static_world(a, b, static_scaler)


def test_saved_static_world_decisions():
    if not os.getenv("CANON_STATIC_REFERENCE"):
        pytest.skip("Requires the three local Canon acoustic references and ONNX outputs")
    from test_canon_acoustic import scalers
    root = Path(os.environ["CANON_STATIC_REFERENCE"])
    timed = root / "timed"
    scaler = scalers(root)["acoustic"]
    for case, count in [("short", 400), ("higher", 400), ("long", 800)]:
        expected = np.load(timed / f"acoustic-reference-{case}.npy", allow_pickle=False)
        actual = np.load(root / "steps3" / f"{case}.npy", allow_pickle=False)
        assert expected.shape == (count, 67)
        report = probe.compare_static_world(expected, actual, scaler)
        assert report["synthesis_match"], report
        assert report["stages"]["vuv"]["decision_rows"] == []


@pytest.mark.parametrize("name", ["qst.hed", "in_duration_scaler_min.npy", "acoustic_model.yaml"])
def test_profile_rejects_same_size_changes(tmp_path, monkeypatch, name):
    import hashlib
    names = ["qst.hed", "in_duration_scaler_min.npy", "acoustic_model.yaml"]
    pins = {}
    for key in names:
        (tmp_path / key).write_bytes(b"AB")
        pins[key] = hashlib.sha256(b"AB").hexdigest()
    profile = {"model_sha256": pins}
    monkeypatch.setattr(probe, "__file__", str(tmp_path / "probe_onnx.py"))
    (tmp_path / "world_profile.json").write_text(json.dumps(profile))
    assert probe.world_profile(tmp_path) == profile
    (tmp_path / name).write_bytes(b"BA")
    with pytest.raises(ValueError, match=name):
        probe.world_profile(tmp_path)


@pytest.mark.parametrize("failure", [None, "stage", "timing", "acoustic", "exception"])
def test_probe(tmp_path, monkeypatch, failure):
    package, output = tmp_path / "reference", tmp_path / "trial"
    package.mkdir()

    def inspect(source, digest):
        assert source == package and digest == "trusted"
        return {"sha256": digest}, [["a", 0, 1]], np.ones((1, 2), dtype="<f4")

    def convert(model, path, details):
        path.write_bytes(b"trial")
        details["features"] = {"failed": int(failure == "stage")}

    def predict(*args, prepare_engine):
        class Engine:
            timelag_model = duration_model = acoustic_model = None
        prepare_engine(Engine())
        if failure == "exception":
            raise RuntimeError("conversion failed")
        return [["a", 0, 2 if failure == "timing" else 1]], np.array(
            [[1.000015, 2 if failure == "acoustic" else 1]]), {}

    monkeypatch.setattr(probe, "world_profile", lambda _: {"version": 1})
    monkeypatch.setattr(probe.reference, "_inspect_reference", inspect)
    monkeypatch.setattr(probe.reference, "_predict", predict)
    monkeypatch.setattr(probe, "convert", convert)
    if failure == "exception":
        with pytest.raises(RuntimeError):
            probe.probe(package, "trusted", output)
        assert not output.exists()
        return
    result = probe.probe(package, "trusted", output)
    assert result["reference_match"] == (failure is None)
    assert result == json.loads((output / "report.json").read_text())
    for invalid in (output, package / "new"):
        with pytest.raises(ValueError):
            probe.probe(package, "trusted", invalid)

    if failure is None:
        for stage in probe.reference.STAGES:
            (output / f"{stage}.onnx").write_bytes(stage.encode())

        def reuse(model, path, details):
            assert path.read_bytes() == path.stem.encode()
            details["features"] = {"failed": 0}

        monkeypatch.setattr(probe, "convert", reuse)
        replay = tmp_path / "replay"
        reused = probe.probe(package, "trusted", replay, reuse_graphs=output)
        assert reused.pop("graph_sha256") != result.pop("graph_sha256")
        assert reused == result
    else:
        with pytest.raises(ValueError, match="successful probe"):
            probe.probe(package, "trusted", tmp_path / "replay", reuse_graphs=output)


@pytest.mark.skipif(not os.environ.get("NNSVS_RESEARCH_REFERENCE"),
                    reason="Requires a trusted yoko reference in the training environment")
def test_replay_different_length(tmp_path):
    package = Path(os.environ["NNSVS_RESEARCH_REFERENCE"])
    short = tmp_path / "short"
    base = probe.probe(package, os.environ["NNSVS_RESEARCH_SHA256"], short)
    assert base["reference_match"]
    long = tmp_path / "long"
    info = probe.reference.export_voice(
        package / "model", Path(probe.__file__).parents[1] / "fixtures/test_phrase_long.xml",
        package / "LICENSE", long)
    replay = tmp_path / "replay"
    result = probe.probe(long, info["sha256"], replay, reuse_graphs=short, world=True, trace=True)
    assert result["reference_match"]
    from scipy.io.wavfile import read

    metrics = json.loads((replay / "world.json").read_text())
    assert not metrics["voicing_changes"] and not metrics["f0_hz"]["failed"]
    assert metrics["relative_rms_error"] < 1e-4
    folder = replay / "scalers"
    source = json.loads((folder / "source.json").read_text())
    timed = json.loads((folder / "timed.json").read_text())
    assert timed == json.loads((long / "timing.json").read_text())
    assert [row[0] for row in source] == [row[0] for row in timed]
    indices = np.load(folder / "note_indices.npy")
    np.testing.assert_array_equal(indices, [0, 1, 3, 5, 7, 8, 10])
    lag = np.load(folder / "lag.npy")[:, 0]
    np.testing.assert_array_equal(lag, [timed[i][1] - source[i][1] for i in indices])
    variance = np.load(folder / "duration.variance.npy")
    assert variance.shape == (len(source), 1) and np.all(variance > 0)
    phone = np.load(folder / "phone.npy")
    frames = np.load(folder / "frame.npy")
    lengths = [(end - start) // 50000 for _, start, end in timed]
    np.testing.assert_array_equal(frames[:, :331], np.repeat(phone, lengths, axis=0))
    np.testing.assert_array_equal(frames[:, -1], np.repeat(lengths, lengths))
    np.testing.assert_array_equal(np.flatnonzero(frames[:, 286] > 0), np.arange(84, 692))
    bins = np.concatenate([np.floor((200.0 / n) * np.arange(n)) for n in lengths])
    z = (-1.5 + (bins[:, None] + [300, 200, 100]) * 3 / 599) / 0.4
    pdf = np.exp(-z * z / 2) / (0.4 * np.sqrt(2 * np.pi))
    np.testing.assert_allclose(frames[:, 331:334], pdf.astype("f4"), atol=1e-7)
    np.testing.assert_array_equal(np.load(folder / "pitch_indices.npy"), [285, 286, 287])
    for stage in probe.reference.STAGES:
        for side, prefix, offset in (("input", "in", "min"), ("output", "out", "mean")):
            before = np.load(folder / f"{stage}.{side}.before.npy")
            after = np.load(folder / f"{stage}.{side}.after.npy")
            base_path = long / "model"
            scale = np.load(base_path / f"{prefix}_{stage}_scaler_scale.npy")
            bias = np.load(base_path / f"{prefix}_{stage}_scaler_{offset}.npy")
            np.testing.assert_array_equal(before * scale + bias, after)
            if side == "input":
                # SPSVS uses nnsvs.util.MinMaxScaler, which bypasses the
                # sklearn-only clipping check in nnsvs.gen (0.1.1).
                np.testing.assert_array_equal(after.astype("f4"), np.load(replay / f"{stage}.x.npy")[0])
    assert not probe.compare(np.load(long / "acoustic.npy"),
                             np.load(folder / "acoustic.static.npy"))["failed"]
    for folder in (replay, replay / "onnx"):
        f0 = np.load(folder / "f0.npy")
        assert f0.shape == (info["acoustic_shape"][0], 3)
        assert f0.dtype == "<f8" and f0.flags.c_contiguous
        rate, audio = read(folder / "world.wav")
        assert rate == info["sample_rate"]
        assert audio.size == round(rate * f0.shape[0] * info["frame_period_ms"] / 1000)
        assert 0 < np.abs(audio).max() <= 0.81
    for stage in probe.reference.STAGES:
        assert base["stages"][stage]["input_shape"][1] != result["stages"][stage]["input_shape"][1]
        assert (short / f"{stage}.onnx").read_bytes() == (replay / f"{stage}.onnx").read_bytes()


def test_world_metrics():
    reference = (np.array([0., 100.]), np.array([3., -4.]))
    replay = (np.array([0., 0.]), np.array([3., -3.]))
    metrics = probe.world_metrics(reference, replay)
    assert metrics["voicing_changes"] == 1
    assert metrics["relative_rms_error"] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        probe.world_metrics(reference, (replay[0], np.array([3.])))


def test_trace_preserves_unclipped_scaler_values(tmp_path):
    from types import SimpleNamespace

    scaler = SimpleNamespace(transform=lambda x: x * 2)
    probe.trace_scaler(scaler, "transform", tmp_path / "timelag.input")
    source = np.array([[0., 1.]], dtype="f4")
    result = scaler.transform(source)
    np.clip(result, 0., 1., out=result)
    np.testing.assert_array_equal(np.load(tmp_path / "timelag.input.before.npy"), source)
    np.testing.assert_array_equal(np.load(tmp_path / "timelag.input.after.npy"), source * 2)
    with pytest.raises(ValueError):
        scaler.transform(np.array([[np.nan]]))
