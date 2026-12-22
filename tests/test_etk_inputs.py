"""Input comparison only. No model weights or deserialization required."""
import os
from pathlib import Path

import numpy as np
import pytest

from etk_inputs import _check_labels, reference, training_pair
from export_voice import StageScalers


def test_note_and_phone_boundaries():
    source = [["s", 0, 100000], ["a", 0, 100000]]
    timed = [["s", 50000, 100000], ["a", 100000, 150000]]
    _check_labels(source, timed)
    for bad, message in [
        (source, "contiguous"),
        (timed[:1], "counts"),
        ([timed[0], ["a", 100000, 150001]], "5 ms"),
        ([timed[0], ["a", 100000, 100000]], "5 ms"),
        ([timed[0], ["i", 100000, 150000]], "phonemes"),
    ]:
        with pytest.raises(ValueError, match=message):
            _check_labels(source, bad)


def test_question_table_checked_before_feature_extraction(tmp_path):
    table = tmp_path / "trial.hed"
    table.write_text('QS "C-VUV_Voiced" {*-a+*}\nQS "C-Phone_Rest" {*-pau+*}\n')
    with pytest.raises(ValueError, match="original order"):
        reference(table, tmp_path, {})


@pytest.mark.parametrize("case,counts", [
    ("short", (4, 4, 392)), ("higher", (4, 4, 392)), ("long", (7, 11, 791)),
])
def test_normalized_inputs_against_independent_reference(case, counts):
    if not os.getenv("ETK_INPUT_REFERENCE"):
        pytest.skip("Requires local ETK reference and independent inputs")
    root = Path(os.environ["ETK_INPUT_REFERENCE"])
    for stage, length in zip(("timelag", "duration", "acoustic"), counts):
        expected = np.load(root / f"nnsvs-{case}" / f"{stage}.npy", allow_pickle=False)
        actual = np.load(root / "etk-input" / case / f"{stage}.npy", allow_pickle=False)
        for matrix in (expected, actual):
            assert matrix.shape == (length, 282 if stage == "acoustic" else 278)
            assert matrix.dtype == "<f4" and np.isfinite(matrix).all()
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("frames", [4, 5])
def test_training_pair_keeps_all_aligned_frames(frames):
    pytest.importorskip("nnsvs")
    x = np.full((frames, 282), -2, np.float32)
    raw = np.zeros((frames, 67), np.float32)
    raw[:, 61] = np.arange(frames) % 2
    mean = np.arange(67, dtype=float)
    scaler = StageScalers(None, None, mean, np.full(67, 2.), np.full(67, 4.))
    inputs, targets = training_pair(x, raw, scaler)
    assert inputs is x and targets.dtype == np.float32
    np.testing.assert_array_equal(targets, (raw - mean) / 2)


def test_training_pair_nnsvs_collate():
    for name in ("nnsvs", "matplotlib", "mlflow"):
        pytest.importorskip(name)
    from nnsvs.train_util import collate_fn_default

    scaler = StageScalers(None, None, np.ones(67), np.full(67, 2.), np.full(67, 4.))
    pairs = []
    for frames in (4, 5):
        x = np.arange(frames * 282, dtype=np.float32).reshape(frames, 282) + frames
        y = np.arange(frames * 67, dtype=np.float32).reshape(frames, 67) + frames
        y[:, 61] %= 2
        pairs.append(training_pair(x, y, scaler))

    inputs, targets, lengths = collate_fn_default(pairs, reduction_factor=4)
    assert lengths.tolist() == [4, 4]
    for i, (x, y) in enumerate(pairs):
        np.testing.assert_array_equal(inputs[i].numpy(), x[:4])
        np.testing.assert_array_equal(targets[i].numpy(), y[:4])


def test_training_pair_rejects_misaligned_or_invalid_arrays():
    x = np.zeros((4, 282), np.float32)
    y = np.zeros((4, 67), np.float32)
    for a, b, message in [
        (x[:3], y[:3], "at least 4"),
        (x, y[:3], "equal frame counts"),
        (x[:, :278], y, "ETK input"),
        (x, np.zeros((4, 206), np.float32), "WORLD target"),
        (x.astype(float), y, "float32"),
        (x, y.astype(float), "float32"),
        (x, np.full_like(y, np.nan), "finite"),
        (np.full_like(x, np.inf), y, "finite"),
    ]:
        with pytest.raises(ValueError, match=message):
            training_pair(a, b, None)
    wrong = StageScalers(None, None, np.zeros(206), np.ones(206), np.ones(206))
    with pytest.raises(ValueError, match="67 acoustic"):
        training_pair(x, y, wrong)
    y[0, 61] = 0.5
    with pytest.raises(ValueError, match="raw WORLD VUV"):
        training_pair(x, y, None)
