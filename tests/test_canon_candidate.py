"""Package synthetic projection data without running an acoustic model."""
import hashlib
import json

import numpy as np
import pytest

import canon_candidate


PREFIX = "model.denoise_fn.output_projection."


def digest(data):
    return hashlib.sha256(data).hexdigest()


def test_candidate_changes_only_final_projection(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    onnx = pytest.importorskip("onnx")
    source = tmp_path / "windows-preview"
    graphs = source / "graphs"
    graphs.mkdir(parents=True)
    (source / "model").mkdir()
    (source / "model/qst.hed").write_bytes(b"questions")
    (graphs / "mgc.onnx").write_bytes(b"encoder")
    (source / "resume.pt").touch()
    (source / "noise").mkdir()
    layer = dict(weight=torch.ones(60, 256, 1), bias=torch.ones(60))
    graph = onnx.ModelProto()
    for key, tensor in layer.items():
        graph.graph.initializer.append(onnx.numpy_helper.from_array(np.zeros_like(tensor.numpy()), PREFIX + key))
    original = graph.SerializeToString()
    (graphs / "mgc-step.onnx").write_bytes(original)
    pins = {"mgc-step": digest(original), "mgc": digest(b"encoder")}
    model = {"qst.hed": digest(b"questions"), "duration_config.yaml": "",
             "out_timelag_scaler_var.npy": "", "out_acoustic_scaler_var.npy": ""}
    report = json.dumps(dict(configuration=dict(model_sha256=model, graph_sha256=pins),
                             graph_sha256=pins, local_only=True, reference_match=False)).encode()
    (graphs / "report.json").write_bytes(report)
    monkeypatch.setattr(canon_candidate, "REPORT_SHA256", digest(report))
    files = {path.as_posix(): data for path, data in canon_candidate.candidate_files(source, layer)}
    assert files.pop("model/qst.hed") == b"questions"
    assert files.pop("graphs/mgc.onnx") == b"encoder"
    step = files.pop("graphs/mgc-step.onnx")
    updated = json.loads(files.pop("graphs/report.json"))
    assert not files and updated["local_only"] and not updated["reference_match"]
    expected = pins | {"mgc-step": digest(step)}
    assert updated["configuration"]["graph_sha256"] == updated["graph_sha256"] == expected
    for tensor in onnx.load_model_from_string(step).graph.initializer:
        np.testing.assert_array_equal(onnx.numpy_helper.to_array(tensor), layer[tensor.name[len(PREFIX):]].numpy())
    assert (graphs / "mgc-step.onnx").read_bytes() == original
    assert (graphs / "report.json").read_bytes() == report
    for bias in (torch.zeros(59), torch.zeros(60, dtype=torch.float64), torch.full((60,), float("nan"))):
        with pytest.raises(ValueError, match="Invalid MGC projection bias"):
            canon_candidate.projection_graph(original, dict(layer, bias=bias))
    (graphs / "mgc-step.onnx").write_bytes(step)
    with pytest.raises(ValueError, match="mgc-step.onnx"):
        list(canon_candidate.candidate_files(source, layer))
