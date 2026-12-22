"""Check local WORLD packages and optionally reproduce the managed Canon build."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from pack_canon import _copy, _report, pack, pack_managed, pack_noise


@pytest.fixture
def cli_profile():
    return json.loads((Path(__file__).resolve().parents[1] / "src/canon_profile.json").read_bytes())


def test_report_matches_cli_without_model_downloads(cli_profile):
    expected = cli_profile["report_sha256"]
    data = _report(cli_profile)
    assert hashlib.sha256(data).hexdigest() == expected
    assert "report_sha256" not in json.loads(data)["configuration"]


def test_model_url_uses_cli_revision():
    from canon_managed import CANON
    revision = (Path(__file__).resolve().parents[1] / "src/canon_revision.txt").read_text().strip()
    assert CANON == f"https://huggingface.co/Canon/nnsvs-wavehax-base/resolve/{revision}/"


def test_managed_rejects_unpinned_inputs(tmp_path):
    from canon_managed import extract_scalers
    from canon_weights import checkpoint

    base = tmp_path / "nnsvs_premium_acoustic_base_v1"
    (base / "scalers").mkdir(parents=True)
    (base / "timelag").mkdir()
    (base / "scalers/in_timelag_scaler.joblib").write_bytes(b"untrusted")
    (base / "timelag/model.pth").write_bytes(b"untrusted")
    with pytest.raises(ValueError, match="Unexpected SHA256: in_timelag_scaler.joblib"):
        extract_scalers(tmp_path, tmp_path, {})
    with pytest.raises(ValueError, match="Unexpected SHA256: model.pth"):
        checkpoint(tmp_path, "timelag")
    (tmp_path / "jp_etk_002.hed").write_bytes(b"untrusted")
    output = tmp_path / "managed"
    with pytest.raises(ValueError, match="jp_etk_002.hed"):
        pack_managed(tmp_path, output)
    assert not output.exists()


def test_failed_fetch_rejects_unverified_input(tmp_path, monkeypatch):
    import io
    monkeypatch.setattr("canon_managed.urlopen", lambda url, timeout: io.BytesIO(b"changed"))
    root, output = tmp_path / "source", tmp_path / "managed"
    with pytest.raises(ValueError, match="Unexpected SHA256: jp_etk_002.hed"):
        pack_managed(root, output, fetch=True)
    assert not output.exists() and not list(root.iterdir())
    with pytest.raises(FileExistsError):
        pack_managed(root, output, fetch=True)


def test_official_training_base_matches_prepared_files():
    if not all(os.environ.get(n) for n in ("CANON_MANAGED_SOURCE", "CANON_PACKAGE_SOURCE")):
        pytest.skip("Requires the official and previously prepared Canon inputs")
    import torch
    from canon_weights import acoustic, scalers

    source = Path(os.environ["CANON_MANAGED_SOURCE"])
    legacy = Path(os.environ["CANON_PACKAGE_SOURCE"])
    assert not (source / "static-weight-shapes.json").exists()
    assert not (source / "static-scalers-15").exists()
    actual = scalers(source)
    for stage, expected in scalers(legacy).items():
        for a, b in zip(actual[stage], expected):
            np.testing.assert_array_equal(a, b)
    actual = acoustic(source).state_dict()
    expected = acoustic(legacy).state_dict()
    assert actual.keys() == expected.keys()
    assert all(torch.equal(actual[k], expected[k]) for k in actual)


def test_managed_from_upstream_only(tmp_path, monkeypatch, cli_profile):
    import canon_managed
    if not os.getenv("CANON_MANAGED_SOURCE"):
        pytest.skip("Requires the pinned Canon v1 and ETK inputs")
    source = Path(os.environ["CANON_MANAGED_SOURCE"])
    urls = set()

    def cached(url, timeout):
        assert url == canon_managed.ETK or url.startswith(canon_managed.CANON)
        urls.add(url)
        path = "jp_etk_002.hed" if url == canon_managed.ETK else url.removeprefix(canon_managed.CANON)
        return (source / path).open("rb")

    monkeypatch.setattr(canon_managed, "urlopen", cached)
    output = tmp_path / "managed"
    digest = pack_managed(tmp_path / "source", output, fetch=True)
    assert len(urls) == 11
    cfg = cli_profile
    assert digest == cfg.pop("report_sha256")
    assert json.loads((output / "graphs/report.json").read_bytes())["configuration"] == cfg
    expected = {"graphs/report.json": digest}
    for name, pin in cfg["model_sha256"].items():
        if not name.endswith(".yaml") and name not in ("out_acoustic_scaler_var.npy", "out_timelag_scaler_var.npy"):
            expected["model/" + name] = pin
    expected.update({f"graphs/{name}.onnx": pin for name, pin in cfg["graph_sha256"].items()})
    assert len(expected) == 23
    assert {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in output.rglob("*") if p.is_file()} == expected
    with pytest.raises(ValueError, match="new local output"):
        pack_managed(Path(os.environ["CANON_MANAGED_SOURCE"]), output)


def test_managed_with_alternate_cpu_math(tmp_path):
    # MKL chooses the implementation when the process starts.
    import subprocess
    import sys
    if not os.getenv("CANON_MANAGED_SOURCE"):
        pytest.skip("Requires the pinned Canon v1 and ETK inputs")
    script = Path(__file__).resolve().parents[1] / "src" / "pack_canon.py"
    output = tmp_path / "managed"
    subprocess.run([sys.executable, "-B", script, os.environ["CANON_MANAGED_SOURCE"],
                    output, "--managed"], env=dict(os.environ, MKL_ENABLE_INSTRUCTIONS="SSE4_2"),
                   check=True)

    # An unrelated graph change must still fail the pinned byte check.
    import onnx
    from canon_managed import _portable_constants
    from canon_weights import pinned
    path = output / "graphs/bap-step.onnx"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    graph = onnx.load(path)
    graph.doc_string = "unexpected"
    onnx.save(graph, path)
    _portable_constants(path, None)
    with pytest.raises(ValueError, match="Unexpected SHA256: bap-step.onnx"):
        pinned(path, digest)


def test_extra_noise_rejects_pinned_and_invalid_lengths(tmp_path):
    for frames in [[], [0], [8193], [480, 400], [800], [True]]:
        with pytest.raises(ValueError, match="additional frame counts"):
            pack_noise(tmp_path / "new", frames)
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="new local noise directory"):
        pack_noise(tmp_path, [480])


def test_extra_noise_inventory(tmp_path, monkeypatch):
    def write_noise(dest, n):
        dest.mkdir()
        for name in ("mask", "mgc", "bap"):
            (dest / f"{name}.npy").write_bytes(f"{n}-{name}".encode())

    monkeypatch.setattr("pack_canon.random_inputs", write_noise)
    dest = tmp_path / "noise"
    digest = pack_noise(dest, [8192, 1, 480, 480])
    data = (dest / "noise.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest
    pins = json.loads(data)
    assert list(pins) == ["1", "480", "8192"]
    for n, hashes in pins.items():
        assert set(hashes) == {"mask", "mgc", "bap"}
        for name, pin in hashes.items():
            assert pin == hashlib.sha256(f"{n}-{name}".encode()).hexdigest()


def test_pinned_copy(tmp_path):
    source, target = tmp_path / "qst.hed", tmp_path / "model.hed"
    digest = hashlib.sha256(b"QS a\nQS b").hexdigest()
    source.write_bytes(b"QS b\nQS a")
    with pytest.raises(ValueError, match=r"qst\.hed"):
        _copy(source, target, digest)
    assert not target.exists()
    source.write_bytes(b"QS a\nQS b")
    _copy(source, target, digest)
    assert target.read_bytes() == source.read_bytes()


def test_rollback_missing_assets(tmp_path):
    output = tmp_path / "trial"
    with pytest.raises(ValueError, match=r"acoustic[\\/]config.yaml: Missing or linked"):
        pack(tmp_path, output)
    assert not list(tmp_path.iterdir())
    output.mkdir()
    with pytest.raises(ValueError, match="new local output"):
        pack(tmp_path, output)
    assert output.is_dir()


def test_pinned_local_trial(tmp_path):
    if not os.getenv("CANON_PACKAGE_SOURCE"):
        pytest.skip("Requires pinned local Canon graphs and CPU draws")
    root = Path(os.environ["CANON_PACKAGE_SOURCE"])
    output = tmp_path / "trial"
    noise = root / "noise-input"
    if not noise.exists():
        noise = root / "windows-preview/noise"
    digest = pack(root, output, noise=noise)
    data = (output / "graphs/report.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest
    report = json.loads(data)
    assert report["reference_match"] is False and report["local_only"] is True
    assert "VUV" in report["mismatch"]
    cfg = report["configuration"]
    assert len(cfg["model_sha256"]) == 22
    assert set(cfg["graph_sha256"]) == {
        "timelag", "duration", "lf0", "mgc", "bap", "mgc-step", "bap-step", "vuv"}
    assert report["graph_sha256"] == cfg["graph_sha256"]
    assert report["noise_sha256"] == cfg["noise_sha256"]
    assert not list(output.rglob("*.pth")) and not list(output.rglob("*.joblib"))
    for frames in [400, 800]:
        padded = frames + 4
        for name, shape in [("mgc", (101, 60, padded)), ("bap", (101, 5, padded)),
                            ("mask", (padded // 4 + 1, 1))]:
            x = np.load(output / f"noise/{frames}/{name}.npy", allow_pickle=False)
            assert x.dtype == "<f4" and x.shape == shape and np.isfinite(x).all()
            if name == "mask":
                assert np.isin(x, [0, 2]).all()

    bad = tmp_path / "changed"
    first = bad / "400/bap.npy"
    first.parent.mkdir(parents=True)
    first.write_bytes(b"changed")
    with pytest.raises(ValueError, match=r"configuration: bap.npy"):
        pack(root, tmp_path / "invalid", noise=bad)
    assert not (tmp_path / "invalid").exists()
