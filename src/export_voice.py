"""Export and replay trusted NNSVS training results. Never load untrusted .pth files."""
import argparse
import hashlib
import io
import json
import math
import re
import shutil
import tempfile
from pathlib import Path
from typing import NamedTuple

import numpy as np

STAGES = ("timelag", "duration", "acoustic")
SCALER_STATS = (("in", ("min", "scale")), ("out", ("mean", "scale", "var")))
MODEL_FILES = (
    "config.yaml", "qst.hed",
    *(f"{stage}_model.{ext}" for stage in STAGES for ext in ("pth", "yaml")),
    *(f"{side}_{stage}_scaler_{stat}.npy" for stage in STAGES
      for side, stats in SCALER_STATS
      for stat in stats),
)
DICTIONARY = ("COPYING", "japanese.macron", "japanese.utf_8.conf", "japanese.utf_8.table",
              "japanese.euc_jp.conf", "japanese.euc_jp.table", "japanese.shift_jis.conf",
              "japanese.shift_jis.table")
FORMAT = {
    "format_version": 1,
    "engine": "nnsvs-world-reference",
    "model": "model",
    "dictionary": "dictionary",
    "license": "LICENSE",
    "dictionary_license": "dictionary/COPYING",
    "preprocessing": "model/config.yaml",
    "questions": "model/qst.hed",
    "input": "phrase.xml",
    "input_format": "Japanese MusicXML",
    "timing": "timing.json",
    "timing_format": "HTS context, start and end in 100 ns ticks",
    "acoustic": "acoustic.npy",
    "acoustic_format": "float32 [frame, feature], before WORLD postprocessing",
    "seed": 42,
    "atol": 1e-5,
    "rtol": 1e-5,
}


def canon_profile():
    """Read the trusted CLI profile installed alongside the training scripts."""
    path = Path(__file__).with_name("canon_profile.json")
    profile = json.loads(path.read_text("utf8")) if path.is_file() else {}
    if "report_sha256" not in profile:
        raise ValueError("Missing or outdated Canon profile. Run bash setup_profiles.sh")
    return profile


def pinned_bytes(model, name, pins):
    """Check the exact bytes used for conversion against a separate trusted inventory."""
    path = Path(model) / name
    if Path(model).is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or linked {name}; check training files and repack")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pins.get(name):
        raise ValueError(f"Unsupported WORLD configuration: {name}; check training files and repack")
    return data


class StageScalers(NamedTuple):
    """Affine coefficients for local input references and synthetic trials."""

    input_min: np.ndarray
    input_scale: np.ndarray
    output_mean: np.ndarray
    output_scale: np.ndarray
    output_var: np.ndarray

    def normalize(self, features):
        """MinMax transform without clipping, then convert to model input precision."""
        return _affine(features, self.input_scale, self.input_min, np.float32)

    def denormalize(self, prediction):
        """Invert standard scaling on predictions, never on variance or MDN sigma."""
        return _affine(prediction, self.output_scale, self.output_mean, np.float64)


def _affine(rows, scale, offset, dtype):
    if (not isinstance(rows, np.ndarray) or rows.dtype not in ("<f4", "<f8")
            or rows.ndim != 2 or not len(rows) or rows.shape[1] != len(scale)):
        raise ValueError(f"Expected a nonempty float matrix with {len(scale)} columns")
    with np.errstate(over="ignore", invalid="ignore"):
        if dtype == np.float64:
            rows = rows.astype(dtype, copy=False)
        result = (rows * scale + offset).astype(dtype, copy=False)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite scaler result")
    return result


def load_affine_scalers(model, *, widths, pins):
    """Check MinMax/Standard arrays for local reference comparisons.

    widths maps each stage to (feature columns, prediction columns). A caller
    must separately establish the methods, column definitions and file pins.
    """
    if set(widths) != set(STAGES):
        raise ValueError("Expected timelag, duration and acoustic scaler widths")
    result = {}
    for stage in STAGES:
        sizes = widths[stage]
        if (not isinstance(sizes, (tuple, list)) or len(sizes) != 2
                or any(type(size) is not int or size <= 0 for size in sizes)):
            raise ValueError(f"Invalid {stage} scaler widths")
        arrays = []
        for (side, stats), count in zip(SCALER_STATS, sizes):
            for stat in stats:
                name = f"{side}_{stage}_scaler_{stat}.npy"
                stream = io.BytesIO(pinned_bytes(model, name, pins))
                try:
                    if np.lib.format.read_magic(stream) != (1, 0):
                        raise ValueError("Expected NPY v1")
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                except (ValueError, EOFError) as error:
                    raise ValueError(f"Invalid NPY header in {name}; repack") from error
                data = stream.read()
                if (shape != (count,) or fortran or dtype not in ("<f4", "<f8")
                        or len(data) != count * dtype.itemsize):
                    raise ValueError(f"Expected {count} little-endian floats in {name}; repack")
                values = np.frombuffer(data, dtype=dtype)
                if (not np.isfinite(values).all() or (stat == "scale" and (values <= 0).any())
                        or (stat == "var" and (values < 0).any())):
                    raise ValueError(f"Invalid coefficient in {name}; repack")
                arrays.append(values)
        result[stage] = StageScalers(*arrays)
    return result


def _predict(model, dictionary, phrase, *, prepare_engine=None):
    import pysinsy
    import torch
    from nnmnkwii.io import hts
    from nnsvs.svs import SPSVS

    np.random.seed(FORMAT["seed"])
    torch.manual_seed(FORMAT["seed"])
    engine = SPSVS(str(model), device="cpu")
    if prepare_engine is not None:
        prepare_engine(engine)
    singer = pysinsy.Sinsy()
    singer.setLanguages("j", str(dictionary))
    singer.loadScoreFromMusicXML(str(phrase))
    contexts = singer.createLabelData(False, 1, 1).getData()
    singer.clearScore()
    if not contexts:
        raise ValueError("No HTS labels for the test phrase")
    if any("-xx+" in c for c in contexts):
        raise ValueError("Unknown phoneme in test phrase. Check lyrics and XML encoding.")
    np.random.seed(FORMAT["seed"])
    torch.manual_seed(FORMAT["seed"])
    timed = engine.predict_timing(hts.HTSLabelFile.create_from_contexts(contexts))
    timing = [[c, int(a), int(b)] for c, a, b in
              zip(timed.contexts, timed.start_times, timed.end_times, strict=True)]
    if not timing or any(a >= b for _, a, b in timing):
        raise ValueError("Invalid predicted phone duration")
    acoustic = np.asarray(engine.predict_acoustic(timed), dtype="<f4")
    if acoustic.ndim != 2 or not acoustic.size or not np.isfinite(acoustic).all():
        raise ValueError("Invalid acoustic prediction")
    return timing, acoustic, dict(sample_rate=int(engine.sample_rate),
                                  frame_period_ms=float(engine.config.frame_period),
                                  acoustic_shape=list(acoustic.shape))


def _copy_files(source, target, names):
    target.mkdir()
    for name in names:
        path = source / name
        if not path.is_file() or (path.name != "japanese.macron" and path.stat().st_size == 0):
            raise ValueError(f"Missing or empty resource: {path}")
        shutil.copyfile(path, target / name)


def inspect_voice(package, expected_sha256=None):
    """Validate a handoff without loading PyTorch or executing the model."""
    return _inspect_reference(package, expected_sha256)[0]


def _inspect_reference(package, expected_sha256=None):
    """Keep the validated reference values for comparison after prediction."""
    package = Path(package)
    inventory = {
        "": ("manifest.json", "LICENSE", "phrase.xml", "timing.json", "acoustic.npy"),
        "dictionary": DICTIONARY,
        "model": MODEL_FILES,
    }
    digest = hashlib.sha256()
    for folder, files in inventory.items():
        directory = package / folder
        if not directory.is_dir() or directory.is_symlink() or directory.resolve() != package.resolve() / folder:
            raise ValueError(f"Missing or linked directory: {folder}")
        allowed = set(files) if folder else set(files) | {"model", "dictionary"}
        if any(path.name not in allowed for path in directory.iterdir()):
            raise ValueError(f"Unexpected package entry in {folder or '.'}")
        for name in sorted(files):
            path = directory / name
            relative = path.relative_to(package).as_posix()
            if path.is_symlink() or not path.is_file() or (name != "japanese.macron" and not path.stat().st_size):
                raise ValueError(f"Missing, linked or empty resource: {relative}")
            digest.update(relative.encode("utf8") + b"\0")
            with path.open("rb") as stream:
                content = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    content.update(chunk)
                digest.update(content.digest())
    if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
        raise ValueError("Package SHA256 mismatch")
    if not (package / "LICENSE").read_text(encoding="utf8").strip():
        raise ValueError("Empty model license")
    for config in (package / "model").glob("*.yaml"):
        for line in config.read_text(encoding="utf8").splitlines():
            if re.search(r"""(?:^|[\s'"\[,])(?:[A-Za-z]:[\\/]|/|\\\\)""", line.split("#", 1)[0]):
                raise ValueError(f"Absolute path in {config.name}")
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf8"))
    if (not isinstance(manifest, dict) or type(manifest.get("format_version")) is not int
            or any(manifest.get(k) != v for k, v in FORMAT.items())):
        raise ValueError("Unsupported voice format or verification settings")
    rate, period = manifest.get("sample_rate"), manifest.get("frame_period_ms")
    if (set(manifest) != set(FORMAT) | {"sample_rate", "frame_period_ms", "acoustic_shape"}
            or type(rate) is not int or rate <= 0 or type(period) not in (float, int)
            or not math.isfinite(period) or period <= 0):
        raise ValueError("Invalid model configuration")
    timing = json.loads((package / "timing.json").read_text(encoding="utf8"))
    if not isinstance(timing, list) or not timing:
        raise ValueError("Timing must contain phone boundaries")
    end = 0
    for row in timing:
        if (not isinstance(row, list) or len(row) != 3 or not isinstance(row[0], str)
                or not row[0] or type(row[1]) is not int or type(row[2]) is not int
                or not end <= row[1] < row[2]):
            raise ValueError("Timing has invalid phone boundaries")
        end = row[2]
    expected = np.load(package / "acoustic.npy", allow_pickle=False)
    if (not isinstance(expected, np.ndarray) or expected.dtype != "<f4" or expected.ndim != 2
            or not expected.size or list(expected.shape) != manifest["acoustic_shape"]
            or not np.isfinite(expected).all()):
        raise ValueError("Acoustic data has invalid format or shape")
    info = dict(sha256=digest.hexdigest(), phones=len(timing), sample_rate=rate,
                frame_period_ms=period, acoustic_shape=list(expected.shape))
    return info, timing, expected


def verify_voice(package):
    """Replay the test phrase on a trusted local export."""
    package = Path(package)
    result, labels, expected = _inspect_reference(package)
    timing, acoustic, info = _predict(package / "model", package / "dictionary", package / "phrase.xml")
    if any(result[k] != value for k, value in info.items()):
        raise ValueError("Model configuration mismatch")
    if timing != labels:
        raise ValueError("Timing prediction mismatch")
    if (expected.shape != acoustic.shape
            or not np.allclose(acoustic, expected, atol=FORMAT["atol"], rtol=FORMAT["rtol"])):
        raise ValueError("Acoustic prediction mismatch")
    return result


def export_voice(model, phrase, license_file, output):
    """Export a packed WORLD model or training candidate without optimizer state."""
    import pysinsy

    model, phrase, license_file, output = map(Path, (model, phrase, license_file, output))
    if output.exists():
        raise FileExistsError(output)
    if not license_file.read_text(encoding="utf8").strip():
        raise ValueError("Provide the model license")
    dictionary = Path(pysinsy.get_default_dic_dir())
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        root = Path(staging) / "voice"
        root.mkdir()
        _copy_files(model, root / "model", MODEL_FILES)
        _copy_files(dictionary, root / "dictionary", DICTIONARY)
        shutil.copyfile(license_file, root / "LICENSE")
        shutil.copyfile(phrase, root / "phrase.xml")
        timing, acoustic, info = _predict(model, dictionary, phrase)
        np.save(root / "acoustic.npy", acoustic, allow_pickle=False)
        (root / "timing.json").write_text(json.dumps(timing), encoding="utf8")
        (root / "manifest.json").write_bytes(json.dumps(FORMAT | info, indent=2).encode("utf8"))
        result = verify_voice(root)
        root.rename(output)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    export = commands.add_parser("export")
    for name in ("model", "phrase", "license_file", "output"):
        export.add_argument(name)
    commands.add_parser("verify").add_argument("package")
    inspect = commands.add_parser("inspect")
    inspect.add_argument("package")
    inspect.add_argument("--sha256")
    args = parser.parse_args(argv)
    try:
        if args.action == "export":
            result = export_voice(args.model, args.phrase, args.license_file, args.output)
        elif args.action == "inspect":
            result = inspect_voice(args.package, args.sha256)
        else:
            result = verify_voice(args.package)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
