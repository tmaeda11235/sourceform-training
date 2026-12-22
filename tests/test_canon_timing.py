"""Offline check for the pinned Canon/nnsvs-wavehax-base v1 timing models.

Set CANON_TIMING_REFERENCE to the local root containing the original
nnsvs_premium_acoustic_base_v1 and verify-timing/{timelag,duration}-{case}.npz.
Each NPZ stores the normalized (T,278) input x and NNSVS VariancePredictor
eval-mode outputs mu and sigma (T,1), before frame conversion. Use zeros for
probe1, float32 linspace(0,1,17*278) for probe17, and test_phrase_long.xml
with jp_etk_002.hed for label (7 note starts or 11 phonemes). No assets shipped.
"""
import os
from pathlib import Path

import numpy as np
import pytest

from canon_timing import MODELS, predict
from probe_onnx import compare


def test_unpinned_checkpoint_rejected_before_opening_zip(tmp_path):
    path = tmp_path / "model.pth"
    path.write_bytes(b"untrusted")
    with pytest.raises(ValueError, match="SHA256"):
        predict(path, "duration", None)


@pytest.mark.parametrize("stage", MODELS)
@pytest.mark.parametrize("case", ["probe1", "probe17", "label"])
def test_canon_timing_reference(stage, case):
    if not os.getenv("CANON_TIMING_REFERENCE"):
        pytest.skip("Needs local Canon v1 and NNSVS timing references")
    root = Path(os.environ["CANON_TIMING_REFERENCE"])
    path = root / "nnsvs_premium_acoustic_base_v1" / stage / "model.pth"
    with np.load(root / "verify-timing" / f"{stage}-{case}.npz", allow_pickle=False) as ref:
        x = ref["x"]
        length = {"probe1": 1, "probe17": 17, "label": 7 if stage == "timelag" else 11}[case]
        assert x.shape == (length, 278) and x.dtype == "<f4" and np.isfinite(x).all()
        mu, sigma = predict(path, stage, x)
        assert compare(ref["mu"], mu)["failed"] == 0
        assert compare(ref["sigma"], sigma)["failed"] == 0
