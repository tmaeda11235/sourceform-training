"""Local A/B playback of a completed Canon projection on held-out takes."""
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np

if __package__:
    from .canon_candidate import candidate_files
    from .canon_weights import scalers
    from .export_voice import pinned_bytes
else:
    from canon_candidate import candidate_files
    from canon_weights import scalers
    from export_voice import pinned_bytes


def checked_graphs(candidate, base, layer):
    """Rebuild the expected package and return only verified in-memory ONNX bytes."""
    if candidate.is_symlink() or not candidate.is_dir():
        raise ValueError("Expected a local candidate directory")
    names = set()
    graphs = {}
    for name, expected in candidate_files(base, layer):
        names.add(name)
        data = pinned_bytes(candidate / name.parent, name.name,
                            {name.name: hashlib.sha256(expected).hexdigest()})
        if name.suffix == ".onnx" and name.stem not in ("timelag", "duration"):
            graphs[name.stem] = data
    actual = {p.relative_to(candidate) for p in candidate.rglob("*")
              if p.is_symlink() or not p.is_dir()}
    if actual != names:
        raise ValueError("Unexpected files in candidate; keep only the generated package")
    pins = json.loads(Path(__file__).with_name("canon_profile.json").read_text("utf8"))
    graphs["original"] = pinned_bytes(base / "graphs", "mgc-step.onnx",
                                      {"mgc-step.onnx": pins["graph_sha256"]["mgc-step"]})
    return graphs


def compare(folder, source, layer, rows):
    import onnxruntime as ort
    import soundfile as sf
    import torch
    if __package__:
        from . import canon_diffusion, canon_lf0, canon_world
    else:
        import canon_diffusion, canon_lf0, canon_world

    keys = [k for k, r in rows.items() if r["split"] == "test" and "rejected" not in r]
    if not keys or not all(re.fullmatch(r"[\w-]+", key) for key in keys):
        raise ValueError("Evaluation requires a separate accepted test take with a valid ID")
    files = checked_graphs(folder / "candidate", source / "windows-preview", layer)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    graphs = {name: ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
              for name, data in files.items()}
    scaler = scalers(source)["acoustic"]
    results = []
    with tempfile.TemporaryDirectory(dir=folder) as stage:
        for key in keys:
            with np.load(folder / f"{key}.features.npz", allow_pickle=False) as pair:
                x = pair["x"]
            if x.ndim != 2 or x.shape[1] != 282 or not 4 <= len(x) <= 8192:
                raise ValueError("Expected 4..8192 prepared ETK frames of 282 columns")
            features = np.pad(x, ((0, 4 - len(x) % 4), (0, 0)), "edge")
            torch.manual_seed(42)
            mask = canon_lf0.dropout_mask(len(features))
            lf0 = canon_lf0.predict(graphs["lf0"], features, mask)
            state = torch.get_rng_state()
            result = dict(before=rows[key])
            for model, suffix in (("original", "base"), ("mgc-step", "trial")):
                torch.set_rng_state(state)
                current = {**graphs, "mgc-step": graphs[model]}
                frames = canon_diffusion.predict(current, features, lf0)[:len(x)]
                wave = canon_world.synthesize(scaler, frames)[-1]
                name = f"{key}_{suffix}.wav"
                sf.write(Path(stage) / name, wave, canon_world.RATE, subtype="FLOAT")
                result[suffix] = name
            results.append(result)
        for path in Path(stage).iterdir():
            path.replace(folder / path.name)
    return results
