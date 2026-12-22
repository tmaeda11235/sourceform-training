"""Offline Canon v1 reference. Only read numeric storage from the pinned archive."""
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import zipfile

import numpy as np


def pinned(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA256: {path.name}")
    return data


CHECKPOINTS = {
    "acoustic": "8736fba0acc61ea1db61ff4bbd009134b7edcc5bd9662a14af625a4deef7024e",
    "timelag": "81fe583d71aef81bb45ee8b27aca991c01754addecce0b8205d060d2ec8566a0",
    "duration": "a6a0c05544b8271d6dfa7ead842faa12ddbf99abcbd44c934481e059b07063d3",
}


def checkpoint(root, stage):
    return pinned(root / "nnsvs_premium_acoustic_base_v1" / stage / "model.pth", CHECKPOINTS[stage])


def load_network(root, model, stage):
    import torch
    data = checkpoint(root, stage)
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    model.load_state_dict(state["state_dict"], strict=True)
    return model.eval()


def tensors(root, stage="acoustic"):
    shapes = json.loads(pinned(root / "static-weight-shapes.json",
                               "f17e7cd073a55844cd6ac4a5a588385e3cd20d21085688ee3edc8fcf70bb4330"))
    with zipfile.ZipFile(io.BytesIO(checkpoint(root, stage))) as archive:
        for name, meta in shapes[stage].items():
            dtype = np.dtype(meta["dtype"])
            if dtype not in ("<f4", "<i8"):
                raise ValueError(f"Unexpected storage type: {name}")
            # Several LSTM parameter views share one contiguous storage.
            storage = archive.read("archive/data/" + meta["index"])
            array = np.frombuffer(storage, dtype=dtype, count=math.prod(meta["shape"]),
                                  offset=meta["offset"] * dtype.itemsize).reshape(meta["shape"])
            if not np.isfinite(array).all():
                raise ValueError(f"Non-finite parameter: {name}")
            yield name, array.copy()


def acoustic_network(root):
    import yaml
    from nnsvs.acoustic_models import BiLSTMResF0NonAttentiveDecoder, NPSSMDNMultistreamParametricModel
    from nnsvs.diffsinger import DiffNet, GaussianDiffusion
    from nnsvs.model import FFConvLSTM

    path = root / "nnsvs_premium_acoustic_base_v1/acoustic/model.yaml"
    params = yaml.safe_load(pinned(path, "278aff477424e0ddc4ddaef6cf3b85cbc123f0eba20914b11a88c2413e92c00b"))["netG"]
    # Fixed constructors. Never import a target selected by a model file.
    def build(cls, spec):
        return cls(**{k: v for k, v in spec.items() if k != "_target_"})

    params["lf0_model"] = build(BiLSTMResF0NonAttentiveDecoder, params["lf0_model"])
    for stage in ("mgc_model", "bap_model"):
        spec = params[stage]
        spec["encoder"] = build(FFConvLSTM, spec["encoder"])
        spec["denoise_fn"] = build(DiffNet, spec["denoise_fn"])
        params[stage] = build(GaussianDiffusion, spec)
    params["vuv_model"] = build(FFConvLSTM, params["vuv_model"])
    return build(NPSSMDNMultistreamParametricModel, params)


def acoustic(root):
    import torch
    model = acoustic_network(root)
    shapes = root / "static-weight-shapes.json"
    if not shapes.exists() and not shapes.is_symlink():
        return load_network(root, model, "acoustic")
    model.load_state_dict({k: torch.from_numpy(v) for k, v in tensors(root)}, strict=True)
    return model.eval()


def scalers(root):
    if __package__:
        from .etk_inputs import WIDTHS
        from .export_voice import load_affine_scalers
    else:
        from etk_inputs import WIDTHS
        from export_voice import load_affine_scalers
    stats = root / "static-scalers-15"
    if not stats.exists() and not stats.is_symlink():
        if __package__:
            from .canon_managed import extract_scalers
        else:
            from canon_managed import extract_scalers
        pins = json.loads(Path(__file__).with_name("canon_profile.json").read_text("utf8"))["model_sha256"]
        with tempfile.TemporaryDirectory() as tmp:
            extract_scalers(root, Path(tmp), pins, training=True)
            return load_affine_scalers(Path(tmp), widths=WIDTHS, pins=pins)
    pins = json.loads(pinned(stats / "pins.json",
                             "6043e0a3dbe4a1790987f63c859ef95c08a7d4bf39f4ad0b546b2ed089301c15"))
    return load_affine_scalers(stats, widths=WIDTHS, pins=pins)
