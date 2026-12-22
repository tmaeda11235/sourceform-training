"""Candidate integrity checks and opt-in playback with a synthetic held-out pair."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import canon_evaluate


@pytest.mark.parametrize("bad", ["graphs/mgc-step.onnx", "graphs/report.json",
                                 "model/qst.hed", "graphs/extra.onnx"])
def test_candidate_integrity(tmp_path, monkeypatch, bad):
    expected = {Path(name): b"expected" for name in
                ("graphs/mgc-step.onnx", "graphs/report.json", "model/qst.hed")}
    monkeypatch.setattr(canon_evaluate, "candidate_files", lambda *_: expected.items())
    for name, data in expected.items():
        (tmp_path / name.parent).mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(data)
    (tmp_path / bad).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Unsupported WORLD configuration|Unexpected files"):
        canon_evaluate.checked_graphs(tmp_path, tmp_path, {})


@pytest.mark.skipif(not os.getenv("CANON_SYNTHETIC_DATASET"),
                    reason="Needs a local synthetic Canon training run with a completed candidate")
def test_play_synthetic_pair(tmp_path):
    import soundfile as sf

    source = Path(os.environ["CANON_SYNTHETIC_DATASET"])
    folder = tmp_path / "run"
    shutil.copytree(source, folder, ignore=shutil.ignore_patterns("*_base.wav", "*_trial.wav", "evaluation.json"))
    report = json.loads((folder / "report.json").read_text())
    ids = [r["id"] for r in report if r["split"] == "test" and "rejected" not in r]
    assert ids and any(row["split"] == "train" for row in report)
    shell = Path(__file__).resolve().parents[1] / "train_voice.sh"
    subprocess.run(["bash", shell, folder, "evaluate"], check=True,
                   env=dict(os.environ, DAW_NNSVS_ENV=sys.prefix))
    results = json.loads((folder / "evaluation.json").read_text())
    assert sorted(entry["before"]["id"] for entry in results) == sorted(ids)
    for result in results:
        for kind in ("base", "trial"):
            path = folder / result[kind]
            assert path.name == result["before"]["id"] + "_" + kind + ".wav"
            info = sf.info(path)
            assert info.samplerate == 48000 and info.channels == 1 and info.frames
    assert len(list(folder.glob("*_trial.wav"))) == len(ids)
