"""Opt-in training smoke test using synthetic, local-only research takes."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import Mock, patch
from types import SimpleNamespace

import numpy as np
import pytest

import export_voice


@pytest.mark.skipif(not os.getenv("NNSVS_RESEARCH_REFERENCE"),
                    reason="Needs a trusted yoko model in the WSL training environment")
def test_training_cli_without_legacy(tmp_path):
    from nnsvs.svs import SPSVS
    from reference_singing import sing

    package = Path(os.environ["NNSVS_RESEARCH_REFERENCE"]).resolve()
    export_voice.inspect_voice(package, os.environ["NNSVS_RESEARCH_SHA256"])
    training = Path(__file__).resolve().parents[1]
    models = tmp_path / "local" / "voices"
    models.mkdir(parents=True)
    shutil.copytree(package / "model", models / "base")
    folder = tmp_path / "training data"
    folder.mkdir()
    items = []
    engine = SPSVS(str(models / "base"), device="cpu")
    for key, xml in (("train", "test_phrase.xml"), ("test", "test_phrase_higher.xml")):
        shutil.copyfile(training / "fixtures" / xml, folder / f"{key}.xml")
        notes = [dict(at=t, length=0.5, vowel_ms=0, consonant_ms=0, cents=0, scoop=0, fall=0,
                      vibrato_start=0, vibrato=0, vibrato_hz=5, level=1) for t in (0.5, 1.)]
        item = dict(id=key, split=key, frames=88200, padding=0, notes=notes)
        sing(engine, folder, item)
        (folder / f"{key}.wav").rename(folder / f"{key}.input.wav")
        items.append(item)
    (folder / "dataset.json").write_text(json.dumps(dict(base="base", items=items)))
    env = dict(os.environ, DAW_NNSVS_ENV=sys.prefix, DAW_LOCAL_ROOT=str(models.parent))
    env.pop("PYTHONPATH", None)

    def run(*args):
        subprocess.run(["bash", training / "train_voice.sh", folder, *args],
                       cwd=tmp_path, env=env, check=True, capture_output=True, text=True)

    run("prepare")
    run("train", "1", "0.0001")
    run("train", "2", "0.0001")
    status = json.loads((folder / "status.json").read_text())
    assert status["state"] == "trained" and status["epoch"] == 2
    candidate = folder / "candidate"
    run("candidate")
    assert not (candidate / "resume.pt").exists()
    with pytest.raises(subprocess.CalledProcessError) as failure:
        run("candidate")
    assert "FileExistsError" in failure.value.stderr and "candidate" in failure.value.stderr
    assert json.loads((folder / "status.json").read_text()) == status
    run("evaluate")
    result = json.loads((folder / "evaluation.json").read_text())
    assert result[0]["before"]["id"] == "test" and result[0]["after"]["voiced_frames"] > 0
    packed = tmp_path / "packed"
    export_voice.export_voice(candidate, folder / "train.xml", package / "LICENSE", packed)
    assert not (packed / "model/resume.pt").exists()
    assert export_voice.verify_voice(packed)["phones"] == 4


@pytest.fixture
def worker(monkeypatch):
    # Exercise the real evaluation loop without loading voice models or recording audio.
    modules = ("pysptk", "pyworld", "soundfile", "torch", "scipy.signal",
               "scipy.spatial.distance", "nnsvs.svs", "reference_singing")
    with patch.dict(sys.modules, {name: Mock() for name in modules}):
        # Another test may have loaded the real worker before these mocks.
        sys.modules.pop("training_worker", None)
        import training_worker
    for name in ("features", "align", "metrics"):
        monkeypatch.setattr(training_worker, name, Mock(return_value={}))
    return training_worker


def test_diffusion_trial_never_loads_weights(worker, tmp_path, monkeypatch):
    monkeypatch.setenv("DAW_LOCAL_ROOT", str(tmp_path))
    source = tmp_path / "voices" / "any-name" / "model"
    source.mkdir(parents=True)
    (source / "acoustic_model.yaml").write_bytes(b"fixture")
    profile = json.loads(Path(worker.__file__).with_name("canon_profile.json").read_text())
    digest = profile["model_sha256"]["acoustic_model.yaml"]
    with patch.object(worker, "_digest", return_value=digest), patch.object(worker, "SPSVS") as load:
        with pytest.raises(ValueError, match="inference-only"):
            worker.training_head({"base": "any-name"})
        load.assert_not_called()
    with patch.object(worker, "SPSVS") as load:
        with pytest.raises(ValueError, match="Missing or linked"):
            worker.training_head({"base": "any-name"})
        load.assert_not_called()


def test_world_target_shape(worker, monkeypatch):
    config = json.loads(Path(worker.__file__).with_name("world_profile.json").read_text())
    monkeypatch.setattr(worker, "world_profile", lambda _: config)
    head = SimpleNamespace(out_features=206, in_features=3, bias=np.zeros(206),
                           weight=np.zeros((206, 3)))
    engine = SimpleNamespace(sample_rate=48000, config=SimpleNamespace(frame_period=5),
                             acoustic_model=SimpleNamespace(fc=head),
                             acoustic_config=SimpleNamespace(stream_sizes=[180, 3, 1, 15, 6, 1]))
    monkeypatch.setattr(worker, "SPSVS", Mock(return_value=engine))
    assert worker.training_head({"base": "other"})[1] is head
    for obj, name, bad in [(head, "bias", None), (head, "weight", np.zeros((205, 3))),
                           (engine, "sample_rate", 44100), (engine.config, "frame_period", 10),
                           (engine.acoustic_config, "stream_sizes", [180, 3, 15, 1, 6, 1]),
                           (engine.acoustic_model, "fc", None)]:
        with patch.object(obj, name, bad), pytest.raises(ValueError, match="206-output"):
            worker.training_head({"base": "other"})


def test_resume_input_identity(worker, tmp_path, monkeypatch):
    monkeypatch.setenv("DAW_LOCAL_ROOT", str(tmp_path))
    cfg = dict(base="base", items=[dict(id="a", split="train"), dict(id="b", split="test")])
    worker.write(tmp_path / "report.json", cfg["items"])
    base = worker.base_path(cfg)
    base.mkdir(parents=True)
    files = [base / name for name in worker.MODEL_FILES if name.endswith(".pth")]
    files.extend(tmp_path / name for name in ("a.input.wav", "a.xml", "a.features.npz"))
    for path in files:
        path.write_bytes(b"first")
    inputs = worker._training_inputs(tmp_path, cfg)
    state = dict(inputs=inputs, epoch=2)
    assert inputs["rows"] == [1, 60] and inputs["train"] == ["a"]
    cfg["items"].reverse()
    worker._check_resume(state, worker._training_inputs(tmp_path, cfg), 2)
    with pytest.raises(ValueError, match="cumulative epoch"):
        worker._check_resume(state, inputs, 1)
    with pytest.raises(ValueError, match="Missing or changed"):
        worker._check_resume(dict(epoch=2), inputs, 3)
    for path in files:
        path.write_bytes(b"second")
        with pytest.raises(ValueError, match="Missing or changed"):
            worker._check_resume(state, worker._training_inputs(tmp_path, cfg), 3)
        path.write_bytes(b"first")
    cfg["items"][1]["padding"] = 0.5
    with pytest.raises(ValueError, match="Missing or changed"):
        worker._check_resume(state, worker._training_inputs(tmp_path, cfg), 3)


def test_training_feature_boundary(worker, tmp_path, monkeypatch):
    monkeypatch.setattr(worker.torch, "tensor", np.asarray)
    path = tmp_path / "take.features.npz"
    x, y = np.ones((1, 4), "f4"), np.ones((1, 59), "f4")
    np.savez(path, x=x, y=y)
    a, b = worker._features(path, 4)
    assert a.shape == x.shape and b.shape == y.shape
    for features, target in [(x[:0], y[:0]), (x[:, :3], y), (x, y[:, :58]),
                             (x, y[:0]), (x, np.full_like(y, np.nan)), (x.astype(float), y)]:
        np.savez(path, x=features, y=target)
        with pytest.raises(ValueError, match="Invalid training features"):
            worker._features(path, 4)


def test_resume_mismatch_before_optimizer(worker, tmp_path, monkeypatch):
    monkeypatch.setenv("DAW_LOCAL_ROOT", str(tmp_path))
    checkpoint = tmp_path / "resume.pt"
    checkpoint.write_bytes(b"fixture")
    monkeypatch.setattr(worker, "training_head", lambda cfg: (None, None))
    monkeypatch.setattr(worker, "_training_inputs", lambda folder, cfg: {"train": ["a"]})
    torch = Mock()
    torch.load.return_value = dict(epoch=1, inputs={"train": ["other"]})
    monkeypatch.setattr(worker, "torch", torch)
    with pytest.raises(ValueError, match="Missing or changed"):
        worker.train(tmp_path, {"base": "base"}, 2, 0.0001)
    torch.load.assert_called_once_with(checkpoint, map_location="cpu", weights_only=True)
    torch.optim.Adam.assert_not_called()
    torch.save.assert_not_called()
    assert checkpoint.read_bytes() == b"fixture"


def test_only_mgc_rows_are_replaced(worker, monkeypatch):
    from contextlib import nullcontext

    class Tensor(np.ndarray):
        def copy_(self, values):
            self[:] = values

    monkeypatch.setattr(worker.torch, "no_grad", nullcontext)
    head = SimpleNamespace(weight=np.zeros((206, 3)).view(Tensor),
                           bias=np.zeros(206).view(Tensor))
    update = SimpleNamespace(weight=np.ones((59, 3)), bias=-np.ones(59))
    worker._apply_layer(head, update)
    for value, rows in [(head.weight, update.weight), (head.bias, update.bias)]:
        np.testing.assert_array_equal(value[1:60], rows)
        assert not value[0].any() and not value[60:].any()


@pytest.mark.parametrize("reverse", [False, True])
def test_evaluation_uses_take_id(worker, tmp_path, reverse):
    train = dict(id="train", split="train")
    test = dict(id="test", split="test")
    worker.write(tmp_path / "report.json", [train, test])
    for key in ("train", "test"):
        (tmp_path / f"{key}.xml").write_text(key)
    worker.evaluate(tmp_path, dict(items=[test, train] if reverse else [train, test]))
    results = json.loads((tmp_path / "evaluation.json").read_text())
    assert results == [dict(before=test, after={}, trial="test_trial.wav")]
    assert (tmp_path / "test_trial.xml").read_text() == "test"
    worker.features.assert_called_with(tmp_path / "test.input.wav")


@pytest.mark.parametrize("side", ["dataset", "report"])
@pytest.mark.parametrize("change", ["duplicate", "missing", "renamed", "split", "empty"])
def test_evaluation_rejects_inconsistent_takes_before_synthesis(worker, tmp_path, side, change):
    items = [dict(id="test", split="test"), dict(id="train", split="train")]
    rows = [item.copy() for item in items]
    target = items if side == "dataset" else rows
    if change == "missing":
        target.pop()
    elif change == "split":
        target[1]["split"] = "test"
    else:
        target[1]["id"] = {"duplicate": "test", "renamed": "other", "empty": ""}[change]
    worker.write(tmp_path / "report.json", rows)
    with pytest.raises(ValueError, match="run prepare again"):
        worker.evaluate(tmp_path, dict(items=items))
    worker.SPSVS.assert_not_called()
    assert not (tmp_path / "evaluation.json").exists()


def test_init_two_recordings_without_loading_a_model(tmp_path):
    """Generate local harmonic takes for the existing two-note MusicXML."""
    pytest.importorskip("pysinsy")
    sf = pytest.importorskip("soundfile")
    import numpy as np

    training = Path(__file__).resolve().parents[1]
    for key, rate, level in [("first", 44100, .20), ("second", 48000, .18)]:
        shutil.copyfile(training / "fixtures/test_phrase.xml", tmp_path / f"{key}.xml")
        t = np.arange(2 * rate) / rate
        wav = np.zeros_like(t)
        for at, midi in [(0.5, 60), (1., 62)]:
            local = t - at
            envelope = np.clip(np.minimum(local, .5 - local) * 15, 0, 1)
            phase = 2 * np.pi * 440 * 2**((midi - 69) / 12) * local
            wav += envelope * sum(np.sin(k * phase) * level / k for k in range(1, 10))
        sf.write(tmp_path / f"{key}.input.wav", wav, rate)
    command = ["bash", training / "train_voice.sh", tmp_path, "init", "base",
               "first", "second"]
    env = dict(os.environ, DAW_NNSVS_ENV=sys.prefix)
    recordings = {p: p.read_bytes() for p in tmp_path.glob("*.input.wav")}
    shutil.copyfile(training / "fixtures/test_phrase_long.xml", tmp_path / "second.xml")
    failed = subprocess.run(command, env=env, cwd=tmp_path, capture_output=True, text=True)
    assert failed.returncode != 0
    assert "second.input.wav (2.000s) is shorter than second.xml (4.000s)" in failed.stderr, failed.stderr
    assert not (tmp_path / "dataset.json").exists()
    assert all(p.read_bytes() == original for p, original in recordings.items())

    shutil.copyfile(training / "fixtures/test_phrase.xml", tmp_path / "second.xml")
    subprocess.run(command, env=env, cwd=tmp_path, check=True)
    assert all(p.read_bytes() == original for p, original in recordings.items())
    dataset = json.loads((tmp_path / "dataset.json").read_text(encoding="utf8"))
    assert dataset["base"] == "base"
    assert [(t["id"], t["split"]) for t in dataset["items"]] == [
        ("first", "train"), ("second", "test")]
    for take in dataset["items"]:
        assert take["frames"] == 88200
        assert [(note["at"], note["length"]) for note in take["notes"]] == [
            (.5, .5), (1., .5)]
