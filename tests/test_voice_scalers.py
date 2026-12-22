"""Offline array conversion only. The values and digests are synthetic."""
import hashlib

import numpy as np
import pytest

import export_voice as voice


WIDTHS = {"timelag": (278, 1), "duration": (278, 1), "acoustic": (282, 67)}


@pytest.fixture
def arrays(tmp_path):
    pins = {}
    for index, (stage, (inputs, outputs)) in enumerate(WIDTHS.items()):
        for side, stat, values in [
            ("in", "min", np.arange(inputs, dtype="<f4") - index),
            ("in", "scale", np.full(inputs, 2., dtype="<f4")),
            ("out", "mean", np.arange(outputs, dtype="<f8") + index),
            ("out", "scale", np.full(outputs, 3., dtype="<f8")),
            ("out", "var", np.full(outputs, 9., dtype="<f8")),
        ]:
            name = f"{side}_{stage}_scaler_{stat}.npy"
            np.save(tmp_path / name, values, allow_pickle=False)
            pins[name] = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    assert set(pins) == {name for name in voice.MODEL_FILES if name.endswith(".npy")}
    return pins


@pytest.mark.parametrize("length", [1, 17])
def test_affine_conversion_without_clipping(tmp_path, arrays, length):
    scalers = voice.load_affine_scalers(tmp_path, widths=WIDTHS, pins=arrays)
    for i, (stage, (inputs, outputs)) in enumerate(WIDTHS.items()):
        s = scalers[stage]
        x = np.arange(length * inputs, dtype="<f4").reshape(length, inputs) - 10
        y = np.arange(length * outputs, dtype="<f4").reshape(length, outputs) - 10
        normalized = s.normalize(x)
        restored = s.denormalize(y)
        assert normalized.dtype == "<f4" and restored.dtype == "<f8"
        np.testing.assert_array_equal(normalized, 2 * x + np.arange(inputs) - i)
        np.testing.assert_array_equal(restored, 3 * y + np.arange(outputs) + i)
        for method, count in [(s.normalize, inputs), (s.denormalize, outputs)]:
            for bad in [np.zeros((0, count)), np.ones((1, count + 1)), np.ones(count)]:
                with pytest.raises(ValueError, match="columns"):
                    method(bad)
            for value in [np.inf, np.nan, np.finfo(float).max]:
                with pytest.raises(ValueError, match="Non-finite"):
                    method(np.full((1, count), value))


def test_same_width_permutation_missing_and_stale_pin(tmp_path, arrays):
    name = "in_timelag_scaler_min.npy"
    path = tmp_path / name
    data = path.read_bytes()
    for change in ["columns", "stage", "missing", "pin"]:
        if change == "columns":
            np.save(path, np.arange(278, dtype="<f4")[::-1], allow_pickle=False)
        elif change == "stage":
            path.write_bytes((tmp_path / "in_duration_scaler_min.npy").read_bytes())
        elif change == "missing":
            path.unlink()
        else:
            path.write_bytes(data)
            del arrays[name]
        with pytest.raises(ValueError, match=name):
            voice.load_affine_scalers(tmp_path, widths=WIDTHS, pins=arrays)


@pytest.mark.parametrize("stat, value", [
    ("scale", 0.), ("scale", -1.), ("var", -1.), ("mean", np.nan), ("min", np.inf),
])
def test_invalid_coefficients_even_when_pinned(tmp_path, arrays, stat, value):
    side, size = ("in", 282) if stat == "min" else ("out", 67)
    name = f"{side}_acoustic_scaler_{stat}.npy"
    np.save(tmp_path / name, np.full(size, value), allow_pickle=False)
    arrays[name] = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    with pytest.raises(ValueError, match=f"coefficient in {name}"):
        voice.load_affine_scalers(tmp_path, widths=WIDTHS, pins=arrays)


@pytest.mark.parametrize("case", ["short", "long", "rank", "integer", "big", "truncated", "extra", "header"])
def test_reject_array_format(tmp_path, arrays, case):
    name = "out_acoustic_scaler_var.npy"
    path = tmp_path / name
    values = {"short": np.zeros(66), "long": np.zeros(68), "rank": np.zeros((1, 67)),
              "integer": np.zeros(67, dtype="<i4"), "big": np.zeros(67, dtype=">f8")}
    if case in values:
        np.save(path, values[case], allow_pickle=False)
    else:
        data = path.read_bytes()
        path.write_bytes({"truncated": data[:-1], "extra": data + b"x", "header": b"bad"}[case])
    arrays[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match=name):
        voice.load_affine_scalers(tmp_path, widths=WIDTHS, pins=arrays)


def test_constant_column_and_precision(tmp_path, arrays):
    for name, values in [("out_acoustic_scaler_var.npy", np.zeros(67)),
                         ("out_acoustic_scaler_scale.npy", np.ones(67)),
                         ("in_acoustic_scaler_min.npy", np.full(282, -2., dtype="<f8"))]:
        np.save(tmp_path / name, values, allow_pickle=False)
        arrays[name] = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    s = voice.load_affine_scalers(tmp_path, widths=WIDTHS, pins=arrays)["acoustic"]
    assert s.output_var[0] == 0
    assert s.normalize(np.full((1, 282), 1. + 2.**-25))[0, 0] == 2.**-24


def test_reject_object_header_without_deserialization(tmp_path, arrays):
    name = "in_timelag_scaler_scale.npy"
    with (tmp_path / name).open("wb") as stream:
        np.lib.format.write_array_header_1_0(
            stream, {"descr": "|O", "fortran_order": False, "shape": (278,)})
        stream.write(bytes(278 * np.dtype("O").itemsize))
    arrays[name] = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    with pytest.raises(ValueError, match=name):
        voice.load_affine_scalers(tmp_path, widths=WIDTHS, pins=arrays)


@pytest.mark.parametrize("widths", [{}, dict(WIDTHS, acoustic=(282, 0)),
                                   dict(WIDTHS, duration=None), dict(WIDTHS, timelag=(True, 1))])
def test_incomplete_or_invalid_dimensions(tmp_path, arrays, widths):
    with pytest.raises(ValueError, match="scaler widths"):
        voice.load_affine_scalers(tmp_path, widths=widths, pins=arrays)
