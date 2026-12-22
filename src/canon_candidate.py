"""Local Canon candidate derived from the fixed managed package, without CPU draws."""
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .export_voice import pinned_bytes
else:
    from export_voice import pinned_bytes


REPORT_SHA256 = "6e296326d7d9f570328296ef9e324fd74b0a6ada30280239e5199dd36163d6fc"


def projection_graph(data, layer):
    """Replace only the final Conv1d parameters, preserving the pinned graph."""
    import onnx

    if not isinstance(layer, dict) or set(layer) != {"weight", "bias"}:
        raise ValueError("Expected MGC projection weight and bias")
    graph = onnx.load_model_from_string(data)
    if graph.SerializeToString() != data:
        raise ValueError("ONNX serialization changed the base graph")
    tensors = {t.name: t for t in graph.graph.initializer}
    for name, shape in (("weight", (60, 256, 1)), ("bias", (60,))):
        tensor = tensors.get("model.denoise_fn.output_projection." + name)
        array = layer[name].detach().numpy()
        if (tensor is None or tensor.data_type != onnx.TensorProto.FLOAT or tuple(tensor.dims) != shape
                or array.dtype != "<f4" or array.shape != shape or not np.isfinite(array).all()
                or len(tensor.raw_data) != array.nbytes):
            raise ValueError(f"Invalid MGC projection {name}")
        tensor.raw_data = array.tobytes()
    return graph.SerializeToString()


def candidate_files(source, layer):
    """Yield the 23 files used by the managed renderer. Do not trust a supplied inventory."""
    graphs = source / "graphs"
    report = json.loads(pinned_bytes(graphs, "report.json", {"report.json": REPORT_SHA256}))
    profile = report["configuration"]
    for name in profile["model_sha256"]:
        if name.endswith(".yaml") or name in ("out_acoustic_scaler_var.npy", "out_timelag_scaler_var.npy"):
            continue
        yield Path("model", name), pinned_bytes(source / "model", name, profile["model_sha256"])
    for stage, digest in profile["graph_sha256"].items():
        name = stage + ".onnx"
        data = pinned_bytes(graphs, name, {name: digest})
        if stage == "mgc-step":
            data = projection_graph(data, layer)
            updated = hashlib.sha256(data).hexdigest()
            profile["graph_sha256"][stage] = report["graph_sha256"][stage] = updated
        yield Path("graphs", name), data
    yield Path("graphs/report.json"), json.dumps(report, indent=2).encode("utf8")
