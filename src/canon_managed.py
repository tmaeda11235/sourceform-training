"""Recreate the managed Canon v1 inventory from pinned upstream inputs only."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np

if __package__:
    from .canon_timing import MODELS
    from .canon_weights import CHECKPOINTS, acoustic_network, load_network, pinned
else:
    from canon_timing import MODELS
    from canon_weights import CHECKPOINTS, acoustic_network, load_network, pinned


try:
    revision = Path(__file__).with_name("canon_revision.txt").read_text("ascii").strip()
except FileNotFoundError as exc:
    raise ValueError("Missing Canon revision. Run bash setup_profiles.sh") from exc
CANON = f"https://huggingface.co/Canon/nnsvs-wavehax-base/resolve/{revision}/"
ETK = "https://raw.githubusercontent.com/oatsu-gh/enunu_training_kit/v2.0.0/hed/jp_etk_002.hed"


# Canon LFS hashes. Read raw numeric runs, not joblib objects.
INPUT_TIMING = "62514cb6cb106b5bdb3603a171fec6595cb3471631aaacffc32e6d7ebfed284e"
SCALERS = {
    "timelag": (INPUT_TIMING, "9b434891b360b9a458aae93f5c144fcc744fd947067080788a4c686e01ae14a1"),
    "duration": (INPUT_TIMING, "489dfc7fe1948eab1a447930534fa0f84501d35fbbc9e87a72b35efdd7601f64"),
    "acoustic": ("327c417edb48286441d81c7dbff55ed6162da08d41c7374d3f5a11c4856c23cc",
                 "aa0ed05d3db93798eb18e7f69f79097b635f5510509bf2915fc8f81a5b332e6d"),
}


def fetch_inputs(root, pins):
    """Fetch only the 11 inputs for the release builder. Never update a previous folder."""
    folder = "nnsvs_premium_acoustic_base_v1"
    files = {"jp_etk_002.hed": pins["qst.hed"], f"{folder}/acoustic/model.yaml": pins["acoustic_model.yaml"]}
    for stage, digest in CHECKPOINTS.items():
        files[f"{folder}/{stage}/model.pth"] = digest
        for side, pin in zip(("in", "out"), SCALERS[stage], strict=True):
            files[f"{folder}/scalers/{side}_{stage}_scaler.joblib"] = pin
    root.mkdir()
    for name, digest in files.items():
        with urlopen(ETK if name == "jp_etk_002.hed" else CANON + name, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected SHA256: {name}")
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as output:
            output.write(data)


def extract_scalers(root, dest, pins, *, training=False):
    scaler_dir = root / "nnsvs_premium_acoustic_base_v1/scalers"
    for stage, (input_hash, output_hash) in SCALERS.items():
        acoustic = stage == "acoustic"
        for side, digest, dtype, count, offsets in [
            ("in", input_hash, "<f4", 282 if acoustic else 278, {"scale": 368, "min": 1552 if acoustic else 1536}),
            ("out", output_hash, "<f8", 67 if acoustic else 1, {"mean": 448, "scale": 1632 if acoustic else 576}),
        ]:
            stem = f"{side}_{stage}_scaler"
            data = pinned(scaler_dir / f"{stem}.joblib", digest)
            if side == "out" and (training or stage == "duration"):
                offsets["var"] = 1040 if acoustic else 512
            for stat, offset in offsets.items():
                name = f"{stem}_{stat}.npy"
                np.save(dest / name, np.frombuffer(data, dtype, count, offset), allow_pickle=False)
                pinned(dest / name, pins[name])


def _portable_constants(path, acoustic):
    """Reproduce the fixed export across CPU math libraries, before SHA verification."""
    import onnx

    graph = onnx.load(path)
    name = path.stem
    if name.endswith("-step"):
        # NNSVS SinusoidalPosEmb. MKL expf differs by one float32 ULP at
        # these frequencies from rounding exp(double) on the pinned exporter.
        width = {"bap-step": 64, "mgc-step": 128}[name]
        x = np.arange(width, dtype=np.float32) * np.float32(-np.log(10000.) / (width - 1))
        freq = np.exp(x.astype(np.float64)).astype(np.float32)
        if width == 64:
            freq[[29, 62]] = [0.014412198215723038, 0.0001157423248514533]
        else:
            freq[[20, 116]] = [0.23446537554264069, 0.00022205314598977566]
        for node in graph.graph.node:
            if node.name == "/denoise_fn/diffusion_embedding/Constant_1":
                node.attribute[0].t.CopyFrom(onnx.numpy_helper.from_array(freq[None]))
    else:
        # Replay the exporter's Conv1d + BatchNorm1d fold from the pinned
        # source parameters. Use separate float32 operations throughout.
        model = getattr(acoustic, name + "_model")
        layers = (model.encoder if name in ("mgc", "bap") else model).conv
        params = [t for t in graph.graph.initializer if t.name.startswith("onnx::Conv_")]
        for conv, bn, weight, bias in zip(layers[1::4], layers[2::4], params[::2], params[1::2], strict=True):
            scale = bn.weight.numpy() / np.sqrt(bn.running_var.numpy() + bn.eps)
            w = conv.weight.numpy() * scale[:, None, None]
            b = (conv.bias.numpy() - bn.running_mean.numpy()) * scale + bn.bias.numpy()
            weight.raw_data = w.tobytes()
            bias.raw_data = b.tobytes()
    onnx.save(graph, path)


def export_graphs(root, dest, pins):
    import torch
    from nnsvs.model import VariancePredictor
    if __package__:
        from . import canon_diffusion, canon_lf0, probe_onnx
    else:
        import canon_diffusion, canon_lf0, probe_onnx

    with torch.no_grad():
        for stage, (depth, kernel, drop) in MODELS.items():
            model = VariancePredictor(in_dim=278, out_dim=1, num_layers=depth, hidden_dim=256,
                                      kernel_size=kernel, dropout=drop, use_mdn=True, num_gaussians=4)
            probe_onnx.convert(load_network(root, model, stage), dest / f"{stage}.onnx", {})
            model.inference(torch.zeros(1, 17, 278), torch.tensor([17]))
        acoustic = load_network(root, acoustic_network(root), "acoustic")
        acoustic._set_lf0_params()
        canon_lf0.export(acoustic, dest / "lf0.onnx")
        canon_diffusion.export(acoustic, dest)
        for name in ("bap-step", "mgc-step", "bap", "mgc", "vuv", "lf0"):
            _portable_constants(dest / f"{name}.onnx", acoustic)
    for name, digest in pins.items():
        pinned(dest / f"{name}.onnx", digest)
