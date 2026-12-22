import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import export_voice as voice


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    model = tmp_path / "candidate"
    dictionary = tmp_path / "dic"
    for folder, names in [(model, voice.MODEL_FILES), (dictionary, voice.DICTIONARY)]:
        folder.mkdir()
        for name in names:
            (folder / name).write_bytes(b"data")
    (dictionary / "japanese.macron").write_bytes(b"")
    (model / "resume.pt").write_bytes(b"private")
    license_file = tmp_path / "LICENSE"
    license_file.write_text("test only")
    xml = tmp_path / "input.xml"
    xml.write_text("<score/>")
    monkeypatch.setitem(sys.modules, "pysinsy", SimpleNamespace(get_default_dic_dir=lambda: dictionary))

    def predict(source, dic, phrase):
        assert (source / "acoustic_model.pth").read_bytes() == b"data"
        assert (dic / "COPYING").exists()
        assert phrase.read_text() == "<score/>"
        return [["a", 0, 50000]], np.ones((1, 2), dtype="<f4"), dict(
            sample_rate=48000, frame_period_ms=5., acoustic_shape=[1, 2])

    monkeypatch.setattr(voice, "_predict", predict)
    package = tmp_path / "package"
    voice.main(["export", str(model), str(xml), str(license_file), str(package)])
    return package


def test_verify_compares_the_inspected_reference(bundle, monkeypatch):
    info = voice.inspect_voice(bundle)
    predict = voice._predict

    def run(*args):
        result = predict(*args)
        (bundle / "timing.json").unlink()
        (bundle / "acoustic.npy").unlink()
        return result

    monkeypatch.setattr(voice, "_predict", run)
    assert voice.verify_voice(bundle) == info


def test_relocated_reference(bundle, capsys):
    package = bundle.rename(bundle.with_name("relocated"))
    assert not (package / "model/resume.pt").exists()
    assert (package / "LICENSE").read_text() == "test only"
    assert str(bundle.parent) not in (package / "manifest.json").read_text()
    capsys.readouterr()
    voice.main(["verify", str(package)])
    assert json.loads(capsys.readouterr().out)["phones"] == 1
    with pytest.raises(FileExistsError):
        voice.export_voice("model", "input.xml", "license", package)


def test_repeatable_export_and_standalone_inspection(bundle, monkeypatch, capsys):
    parent = bundle.parent
    other = parent / "other"
    first = voice.inspect_voice(bundle)
    assert voice.export_voice(parent / "candidate", parent / "input.xml",
                              parent / "LICENSE", other) == first
    moved = other.rename(parent / "relocated")
    for name in ("candidate", "dic", "input.xml", "LICENSE"):
        (parent / name).rename(parent / ("unavailable-" + name))
    monkeypatch.setitem(sys.modules, "pysinsy", None)
    monkeypatch.setattr(voice, "_predict", lambda *_: pytest.fail("model must not run"))
    monkeypatch.chdir(moved)
    capsys.readouterr()
    voice.main(["inspect", ".", "--sha256", first["sha256"]])
    assert json.loads(capsys.readouterr().out) == first
    (moved / "model/acoustic_model.pth").write_bytes(b"other")
    with pytest.raises(ValueError, match="SHA256"):
        voice.inspect_voice(moved, first["sha256"])


@pytest.mark.parametrize("missing", [
    "LICENSE", "phrase.xml", "timing.json", "acoustic.npy", "manifest.json",
    "model/acoustic_model.pth", "dictionary/COPYING", "model/in_timelag_scaler_min.npy",
])
def test_missing_resource_precedes_inference(bundle, missing, monkeypatch):
    (bundle / missing).unlink()
    monkeypatch.setattr(voice, "_predict", lambda *_: pytest.fail("model must not run"))
    with pytest.raises(ValueError, match="Missing"):
        voice.verify_voice(bundle)


@pytest.mark.parametrize("path", ["/home/local/model", "C:/models/a", r"C:\models\a"])
def test_absolute_config_rejected(bundle, path):
    (bundle / "model/config.yaml").write_text(f"checkpoint: '{path}'")
    with pytest.raises(ValueError, match="Absolute"):
        voice.inspect_voice(bundle)


def test_unexpected_checkpoint_rejected(bundle):
    (bundle / "model/resume.pt").write_bytes(b"extra")
    with pytest.raises(ValueError, match="Unexpected"):
        voice.inspect_voice(bundle)


@pytest.mark.parametrize("file, error", [
    ("manifest.json", "Unsupported"),
    ("dictionary/japanese.utf_8.table", "Missing"),
    ("timing.json", "Timing"),
    ("acoustic.npy", "Acoustic"),
])
def test_reject_bad_package(bundle, file, error):
    target = bundle / file
    if file.endswith(".npy"):
        np.save(target, np.zeros((1, 2), dtype="<f4"))
    elif file.endswith(".json"):
        target.write_text('{"format_version": 99}')
    else:
        target.unlink()
    with pytest.raises(ValueError, match=error):
        voice.verify_voice(bundle)
