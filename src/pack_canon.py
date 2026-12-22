"""Convert the pinned Canon v1 files into an inference package."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

if __package__:
    from .canon_lf0 import dropout_mask
    from .etk_inputs import WIDTHS
    from .export_voice import canon_profile, STAGES, load_affine_scalers, pinned_bytes
else:
    from canon_lf0 import dropout_mask
    from etk_inputs import WIDTHS
    from export_voice import canon_profile, STAGES, load_affine_scalers, pinned_bytes


def random_inputs(dest, frames):
    """Consume the exact CPU draws used by the pinned reference, including t=0."""
    import torch
    padded = frames + 4 - frames % 4
    dest.mkdir()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        np.save(dest / "mask.npy", dropout_mask(padded), allow_pickle=False)
        for name, channels in [("mgc", 60), ("bap", 5)]:
            values = np.empty((101, channels, padded), np.float32)
            for row in values:
                row[:] = torch.randn(1, 1, channels, padded)[0, 0].numpy()
            np.save(dest / f"{name}.npy", values, allow_pickle=False)


def pack_noise(output, frames):
    """Extend the trial with independent CPU draws, without replacing pinned inputs."""
    if not frames or any(type(n) is not int or not 1 <= n <= 8192 or n in (400, 800)
                         for n in frames):
        raise ValueError("Expected additional frame counts 1..8192 excluding 400 and 800")
    if output.exists() or output.is_symlink():
        raise ValueError("Choose a new local noise directory")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        draws = Path(tmp) / "noise"
        draws.mkdir()
        pins = {}
        for n in sorted(set(frames)):
            dest = draws / str(n)
            random_inputs(dest, n)
            pins[n] = {name: hashlib.sha256((dest / f"{name}.npy").read_bytes()).hexdigest()
                       for name in ("mask", "mgc", "bap")}
        data = json.dumps(pins).encode("utf8")
        (draws / "noise.json").write_bytes(data)
        draws.rename(output)
    return hashlib.sha256(data).hexdigest()


def _copy(source, target, digest):
    try:
        data = pinned_bytes(source.parent, source.name, {source.name: digest})
    except ValueError as exc:
        raise ValueError(f"Cannot pack {source}: {exc}") from exc
    target.write_bytes(data)


def _report(profile):
    # The report cannot contain its own checksum.
    configuration = {k: v for k, v in profile.items() if k != "report_sha256"}
    report = dict(configuration=configuration, graph_sha256=profile["graph_sha256"],
                  noise_sha256=profile["noise_sha256"], opset=17,
                  reference_match=False, local_only=True,
                  mismatch="VUV predictions exceed reference tolerance")
    return json.dumps(report, indent=2).encode("utf8")


def pack_managed(root, output, *, fetch=False):
    """Produce only the managed runtime files, with no training or reference draws."""
    if __package__:
        from .canon_managed import extract_scalers, export_graphs, fetch_inputs
    else:
        from canon_managed import extract_scalers, export_graphs, fetch_inputs
    profile = canon_profile()
    if output.exists() or output.is_symlink():
        raise ValueError("Choose a new local output directory")
    if fetch:
        fetch_inputs(root, profile["model_sha256"])
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        trial = Path(tmp) / "trial"
        model, graphs = trial / "model", trial / "graphs"
        model.mkdir(parents=True)
        graphs.mkdir()
        pins = profile["model_sha256"]
        _copy(root / "jp_etk_002.hed", model / "qst.hed", pins["qst.hed"])
        extract_scalers(root, model, pins)
        export_graphs(root, Path(tmp), profile["graph_sha256"])
        for stage in profile["graph_sha256"]:
            name = f"{stage}.onnx"
            (Path(tmp) / name).rename(graphs / name)
        data = _report(profile)
        if hashlib.sha256(data).hexdigest() != profile["report_sha256"]:
            raise ValueError("Unexpected Canon managed report")
        (graphs / "report.json").write_bytes(data)
        trial.rename(output)
    return hashlib.sha256(data).hexdigest()


def pack(root, output, *, noise=None):
    """Use compiled-in names and pins, never a manifest supplied with input files."""
    profile = canon_profile()
    if output.exists() or output.is_symlink():
        raise ValueError("Choose a new local output directory")
    sources = {"qst.hed": root / "jp_etk_002.hed"}
    for stage in STAGES:
        for item in ("model", "config"):
            sources[f"{stage}_{item}.yaml"] = (
                root / "nnsvs_premium_acoustic_base_v1" / stage / f"{item}.yaml")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        trial = Path(tmp) / "trial"
        model, graphs, draws = (trial / name for name in ("model", "graphs", "noise"))
        for folder in (model, graphs, draws):
            folder.mkdir(parents=True)
        pins = profile["model_sha256"]
        for name, digest in pins.items():
            source = sources.get(name, root / "static-scalers-15" / name)
            _copy(source, model / name, digest)
        load_affine_scalers(model, widths=WIDTHS, pins=pins)
        for stage, digest in profile["graph_sha256"].items():
            folder = "timed" if stage in ("timelag", "duration") else "steps3"
            name = f"{stage}.onnx"
            _copy(root / folder / name, graphs / name, digest)
        for frames in profile["acoustic"]["diffusion"]["frames"]:
            if noise is None:
                random_inputs(draws / str(frames), frames)
            else:
                (draws / str(frames)).mkdir()
        for name, digest in profile["noise_sha256"].items():
            target = draws / name
            if noise is None:
                pinned_bytes(target.parent, target.name, {target.name: digest})
            else:
                _copy(noise / name, target, digest)
        data = _report(profile)
        (graphs / "report.json").write_bytes(data)
        trial.rename(output)
    return hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", help="Local source for a full package")
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch", action="store_true", help="Download pinned inputs into a new ROOT for --managed")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--managed", action="store_true", help="Generate the 23 managed files from upstream inputs")
    group.add_argument("--noise", type=Path, help="Reuse pinned CPU draws instead of running PyTorch")
    group.add_argument("--frames", type=int, nargs="+", help="Pack additional CPU draws only")
    args = parser.parse_args()
    if args.fetch and not args.managed:
        parser.error("--fetch requires --managed")
    try:
        if args.managed and args.root:
            print("graphs/report.json SHA-256", pack_managed(args.root, args.output, fetch=args.fetch))
        elif args.frames and not args.root:
            print("noise.json SHA-256", pack_noise(args.output, args.frames))
        elif args.root and not args.frames:
            print("graphs/report.json SHA-256", pack(args.root, args.output, noise=args.noise))
        else:
            parser.error("Expected ROOT OUTPUT or OUTPUT --frames N [N ...]")
    except (ValueError, OSError, ImportError) as exc:
        parser.error(f"{exc}. Check the pinned local files and repack in a new directory")
