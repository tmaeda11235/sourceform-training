"""Offline input conversion only. No training, no recordings, no external access."""
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

from canon_prepare import world_targets


def test_reject_stereo_before_analysis(tmp_path):
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("pyworld")
    wav = tmp_path / "stereo.wav"
    sf.write(wav, np.zeros((1200, 2)), 48000)
    with pytest.raises(ValueError, match="mono"):
        world_targets(wav, 5)


def test_canon_preparation_with_local_synthesized_audio(tmp_path, monkeypatch):
    if not os.getenv("CANON_INPUT_ROOT") or not os.getenv("CANON_AUDIO"):
        pytest.skip("Requires local pinned Canon inputs and the three synthesized fixtures")
    import soundfile as sf
    source = Path(os.environ["CANON_INPUT_ROOT"])
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    items = []
    for key in ("short", "higher", "long"):
        suffix = "" if key == "short" else "_" + key
        shutil.copyfile(fixtures / f"test_phrase{suffix}.xml", tmp_path / f"{key}.xml")
        audio, rate = sf.read(Path(os.environ["CANON_AUDIO"]) / f"{key}.wav", always_2d=True)
        sf.write(tmp_path / f"{key}.input.wav", audio.mean(axis=1), rate, subtype="PCM_24")
        items.append({"id": key, "split": "test" if key == "higher" else "train", "padding": 0})
    import sys
    import training_worker
    # Keep the local source read-only and route the CLI to the existing fixture.
    monkeypatch.setattr(training_worker, "base_path", lambda cfg: source)
    (tmp_path / "dataset.json").write_text(json.dumps(dict(base=source.name, items=items)))
    monkeypatch.setattr(sys, "argv", ["worker", str(tmp_path), "prepare"])
    training_worker.main()
    assert json.loads((tmp_path / "status.json").read_text()) == dict(state="prepared", items=3)
    assert json.loads((tmp_path / "report.json").read_text()) == [
        {"id": row["id"], "split": row["split"]} for row in items]
    for row in items:
        key = row["id"]
        expected = np.load(source / "timed" / key / "acoustic.npy", allow_pickle=False)
        with np.load(tmp_path / f"{key}.features.npz", allow_pickle=False) as result:
            x, y = result["x"], result["y"]
        assert x.shape == (len(expected), 282) and y.shape == (len(expected), 67)
        assert x.dtype == y.dtype == np.dtype("<f4")
        np.testing.assert_allclose(x, expected, atol=1e-5, rtol=1e-5)
        assert np.isfinite(y).all() and set(np.unique(y[:, 61])) == {0., 1.}
        assert np.all(y[:, 60] > 0)
