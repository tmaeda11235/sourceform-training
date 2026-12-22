"""CPU adaptation of the static MGC head of a packed NNSVS WORLD model."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import tempfile
import re
import os

import numpy as np
import pysptk
import pyworld
import soundfile as sf
import torch
from scipy.signal import resample_poly
from scipy.spatial.distance import cdist

from nnsvs.svs import SPSVS
if __package__:
    from .export_voice import MODEL_FILES
    from .probe_onnx import world_profile
    from .reference_singing import sing
else:
    from export_voice import MODEL_FILES
    from probe_onnx import world_profile
    from reference_singing import sing


def base_path(cfg):
    root = Path(os.environ.get("DAW_LOCAL_ROOT", Path(__file__).resolve().parents[1] / ".local"))
    if not root.is_absolute():
        raise ValueError("DAW_LOCAL_ROOT must be absolute")
    name = cfg["base"]
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Expected a single base model name")
    return root / "voices" / name


MGC = slice(1, 60)


def training_head(cfg):
    """Match the trusted WORLD layout before loading any training checkpoint."""
    source = base_path(cfg)
    profile = json.loads(Path(__file__).with_name("canon_profile.json").read_text("utf8"))
    diffusion = profile["model_sha256"]["acoustic_model.yaml"]
    for path in (source / "acoustic_model.yaml", source / "model/acoustic_model.yaml",
                 source / "acoustic/model.yaml"):
        if path.is_file() and _digest(path) == diffusion:
            raise ValueError("Static WORLD diffusion is inference-only here. "
                             "Select a supported trainable WORLD base and run prepare again.")
    config = world_profile(source)
    engine = SPSVS(str(source), device="cpu")
    head = getattr(engine.acoustic_model, "fc", None)
    acoustic = config["acoustic"]
    if (engine.sample_rate != config["sample_rate"]
            or engine.config.frame_period != config["frame_period_ms"]
            or list(engine.acoustic_config.stream_sizes) != acoustic["widths"]
            or head is None or head.out_features != acoustic["output"]
            or head.bias is None or tuple(head.bias.shape) != (head.out_features,)
            or tuple(head.weight.shape) != (head.out_features, head.in_features)):
        raise ValueError("Expected a compatible dynamic WORLD model with a 206-output linear head")
    return engine, head


def candidate(folder, cfg):
    """Assemble only inference files after training. Never include resume.pt."""
    if json.loads((folder / "status.json").read_text(encoding="utf8"))["state"] != "trained":
        raise ValueError("Finish training first")
    output = folder / "candidate"
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    source = base_path(cfg)
    with tempfile.TemporaryDirectory(dir=folder) as stage:
        model = Path(stage) / "model"
        model.mkdir()
        if (source / "nnsvs_premium_acoustic_base_v1").is_dir():
            if __package__:
                from .canon_candidate import candidate_files
            else:
                from canon_candidate import candidate_files
            layer = _candidate_layer(folder, cfg, source)
            for name, data in candidate_files(source / "windows-preview", layer):
                (model / name).parent.mkdir(exist_ok=True)
                (model / name).write_bytes(data)
        else:
            for name in MODEL_FILES:
                parent = folder if name == "acoustic_model.pth" else source
                shutil.copyfile(parent / name, model / name)
        model.rename(output)


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False),encoding="utf8")
    temp.replace(path)


def features(path):
    data, rate = sf.read(path)
    audio = np.ascontiguousarray(resample_poly(data,48000,rate))
    f0,t = pyworld.dio(audio,48000,f0_floor=60,f0_ceil=1100,frame_period=5)
    f0 = pyworld.stonemask(audio,f0,t,48000)
    sp = pyworld.cheaptrick(audio,f0,t,48000)
    mgc = pysptk.sp2mc(sp,order=59,alpha=pysptk.util.mcepalpha(48000))
    return f0,mgc


def align(ref, target):
    # Align timbre, voicing and pitch at 20 ms, then interpolate at 5 ms.
    def descriptors(data):
        pitch,mgc = data
        x = mgc[::4,:14]
        z = (x-x.mean(0))/np.maximum(.1,x.std(0))
        voiced = pitch[::4]>0
        return np.c_[z,voiced*3,np.where(voiced,np.log2(np.maximum(1,pitch[::4])/220)*3,0)]
    cost = cdist(descriptors(ref),descriptors(target))
    n,m = cost.shape
    total = np.full((n+1,m+1),np.inf)
    total[0,0] = 0
    for i in range(1,n+1):
        center = round(i*m/n)
        for j in range(max(1,center-45),min(m,center+45)+1):
            total[i,j] = cost[i-1,j-1]+min(total[i-1,j-1],total[i-1,j]+1,total[i,j-1]+1)
    i,j = n,m
    mapping = np.zeros(n)
    while i and j:
        mapping[i-1] = (j-1)*4
        move = np.argmin([total[i-1,j-1],total[i-1,j]+1,total[i,j-1]+1])
        i -= int(move!=2)
        j -= int(move!=1)
    return np.interp(np.arange(len(ref[0])),np.arange(n)*4,mapping).round().astype(int)


def metrics(ref, target, mapping):
    f, a = ref
    g,b = target
    mask = (f>0) & (g[mapping]>0)
    if mask.sum()<20:
        raise ValueError("Too little aligned voiced audio")
    cents = 1200*np.log2(f[mask]/g[mapping][mask])
    mcd = np.linalg.norm(a[mask,1:25]-b[mapping[mask],1:25],axis=1)*10*np.sqrt(2)/np.log(10)
    return dict(mcd_db=round(float(mcd.mean()),4),pitch_mae_cents=round(float(abs(cents).mean()),2),
                voiced_frames=int(mask.sum()),voiced_overlap=round(float(mask.sum()/max(1,(f>0).sum())),3))


def prepare(folder, cfg):
    source = base_path(cfg)
    if (source / "nnsvs_premium_acoustic_base_v1").is_dir():
        if __package__:
            from .canon_prepare import prepare_canon
        else:
            from canon_prepare import prepare_canon
        prepare_canon(folder, cfg, source)
        write(folder / "status.json", dict(state="prepared", items=len(cfg["items"])))
        return
    engine, head = training_head(cfg)
    report = []
    for number, item in enumerate(cfg["items"]):
        write(folder/"status.json",dict(state="preparing",item=number,total=len(cfg["items"])))
        key = item["id"]
        hidden = []
        hook = head.register_forward_pre_hook(lambda layer,args:hidden.append(args[0].detach().cpu().numpy()))
        try:
            timed = sing(engine,folder,item)
        finally:
            hook.remove()
        a = features(folder/(key+".wav"))
        b = features(folder/(key+".input.wav"))
        mapping = align(a,b)
        row = dict(id=key,split=item["split"])
        try:
            row.update(metrics(a,b,mapping))
        except ValueError as exc:
            row["rejected"] = str(exc)
        if "rejected" not in row and (row["pitch_mae_cents"]>350 or row["voiced_overlap"]<.35):
            row["rejected"] = "Pitch or voiced overlap mismatch"
        if "rejected" not in row:
            first = round(item["padding"]*200)
            x = hidden[0].reshape(-1,head.in_features)[first:first+len(mapping)]
            scaler = engine.acoustic_out_scaler
            y = (b[1][mapping,MGC]-scaler.mean_[MGC])/scaler.scale_[MGC]
            valid = ((a[0]>0)&(b[0][mapping]>0))[:len(x)]
            np.savez(folder/(key+".features.npz"),x=x[valid],y=y[:len(x)][valid].clip(-5,5).astype("f4"))
        def seconds(ticks):
            k = round(ticks/50000)-round(item["padding"]*200)
            return float(mapping[np.clip(k,0,len(mapping)-1)]*.005)
        phones = [dict(phone=re.search(r"-(.*?)\+",label).group(1),start=seconds(l),end=seconds(r))
                  for label,l,r in zip(timed.contexts,timed.start_times,timed.end_times) if seconds(r)>seconds(l)]
        track = np.where(b[0]>0,69+12*np.log2(np.maximum(b[0],1)/440),0)
        write(folder/(key+".alignment.json"),dict(phones=phones,frames_ms=5,f0_hz=b[0].round(2).tolist(),
               midi=track.round(2).tolist(),reference_to_recording_frame=mapping.tolist()))
        report.append(row)
    write(folder/"report.json",report)
    if not any(r["split"]=="train" and "rejected" not in r for r in report):
        raise ValueError("No accepted training takes. See voice_status.")
    write(folder/"status.json",dict(state="prepared",items=len(report)))


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _training_inputs(folder, cfg):
    items, rows = _matched_takes(folder, cfg)
    keys = [key for key, row in rows.items() if "rejected" not in row and row["split"] == "train"]
    if not keys:
        raise ValueError("No training data")
    sources = base_path(cfg)
    inputs = {name: _digest(sources / name) for name in MODEL_FILES if name.endswith(".pth")}
    inputs["rows"] = [MGC.start, MGC.stop]
    inputs["train"] = keys
    for key in keys:
        if Path(key).name != key or key in (".", ".."):
            raise ValueError("Invalid training take ID")
        item = json.dumps(items[key], sort_keys=True, allow_nan=False).encode("utf8")
        inputs[key + ".item"] = hashlib.sha256(item).hexdigest()
        for ext in (".input.wav", ".xml", ".features.npz"):
            inputs[key + ext] = _digest(folder / (key + ext))
    return inputs


def _check_resume(state, inputs, epochs):
    if not isinstance(state, dict) or state.get("inputs") != inputs:
        raise ValueError("Missing or changed resume inputs. Keep this folder and run prepare "
                         "in a new folder with the intended base and training takes.")
    if type(state.get("epoch")) is not int or not 1 <= state["epoch"] <= epochs:
        raise ValueError("Expected a cumulative epoch count at least as large as the saved epoch")


def _apply_layer(head, layer):
    with torch.no_grad():
        head.weight[MGC].copy_(layer.weight)
        head.bias[MGC].copy_(layer.bias)


def _features(path, width):
    with np.load(path, allow_pickle=False) as data:
        x, y = data["x"], data["y"]
    if (x.ndim != 2 or not len(x) or x.shape[1] != width
            or y.shape != (len(x), MGC.stop - MGC.start)
            or any(a.dtype != np.float32 or not np.isfinite(a).all() for a in (x, y))):
        raise ValueError(f"Invalid training features in {path.name}. Run prepare again.")
    return torch.tensor(x), torch.tensor(y)


def _projection_setup(folder, cfg, source, lr):
    if __package__:
        from . import canon_weights
        from .etk_inputs import training_pair
    else:
        import canon_weights
        from etk_inputs import training_pair

    _, rows = _matched_takes(folder, cfg)
    keys = [key for key, row in rows.items() if row["split"] == "train" and "rejected" not in row]
    if len(keys) != 1 or not re.fullmatch(r"[\w-]+", keys[0]):
        raise ValueError("Expected one accepted static WORLD training take")
    scaler = canon_weights.scalers(source)["acoustic"]
    with np.load(folder / (keys[0] + ".features.npz"), allow_pickle=False) as data:
        pair = training_pair(data["x"], data["y"], scaler)
    model = canon_weights.acoustic(source)
    head = model.mgc_model.denoise_fn.output_projection
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    return model, pair, optimizer


def _candidate_layer(folder, cfg, source):
    if __package__:
        from .canon_projection import projection_inputs
    else:
        from canon_projection import projection_inputs
    status = json.loads((folder / "status.json").read_text(encoding="utf8"))
    epochs = status["epochs"]
    if status["state"] != "trained" or type(epochs) is not int or status["epoch"] != epochs:
        raise ValueError("Finish training first")
    model, pair, optimizer = _projection_setup(folder, cfg, source, status["learning_rate"])
    state = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)
    _check_resume(state, projection_inputs(model, pair, optimizer), epochs)
    if state["epoch"] != epochs:
        raise ValueError("Checkpoint does not match the completed epoch")
    return state["layer"]


def _train_projection(folder, cfg, source, epochs, lr):
    """Fit one aligned ETK / raw WORLD pair from a trusted prepared folder."""
    if __package__:
        from .canon_projection import update_projection
    else:
        from canon_projection import update_projection
    model, pair, optimizer = _projection_setup(folder, cfg, source, lr)
    completed = update_projection(folder, model, pair, optimizer, epochs)
    state = "paused" if completed < epochs else "trained"
    write(folder / "status.json", dict(state=state, epoch=completed, epochs=epochs,
                                      learning_rate=optimizer.param_groups[0]["lr"]))


def train(folder,cfg,epochs,lr):
    torch.manual_seed(12)
    source = base_path(cfg)
    if (source / "nnsvs_premium_acoustic_base_v1").is_dir():
        return _train_projection(folder, cfg, source, epochs, lr)
    ckpt = folder/"resume.pt"
    engine, head = training_head(cfg)
    inputs = _training_inputs(folder, cfg)
    state = None
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu",weights_only=True)
        _check_resume(state, inputs, epochs)
    original = head.weight[MGC].detach().clone()
    layer = torch.nn.Linear(head.in_features, len(original))
    layer.load_state_dict(dict(weight=original,bias=head.bias[MGC].detach()))
    optimizer = torch.optim.Adam(layer.parameters(),lr=lr)
    completed = 0
    if state is not None:
        layer.load_state_dict(state["layer"])
        optimizer.load_state_dict(state["optimizer"])
        completed = state["epoch"]
    status = dict(state="training",epoch=completed,epochs=epochs,learning_rate=optimizer.param_groups[0]["lr"])
    for epoch in range(completed,epochs):
        write(folder/"status.json",status)
        losses = []
        for key in inputs["train"]:
            x, y = _features(folder / (key + ".features.npz"), head.in_features)
            for a,b in zip(x.split(512),y.split(512)):
                optimizer.zero_grad()
                loss = torch.nn.functional.smooth_l1_loss(layer(a),b)+.02*(layer.weight-original).square().sum()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(layer.parameters(),1.)
                optimizer.step()
                losses.append(loss.item())
        status.update(epoch=epoch+1,loss=round(float(np.mean(losses)),7))
        torch.save(dict(epoch=epoch+1,layer=layer.state_dict(),optimizer=optimizer.state_dict(),
                        inputs=inputs),folder/"resume.tmp")
        (folder/"resume.tmp").replace(ckpt)
        if (folder/"pause").exists() and epoch+1<epochs:
            write(folder/"status.json",status | dict(state="paused"))
            return
    _apply_layer(head, layer)
    torch.save({"state_dict":engine.acoustic_model.state_dict()},folder/"acoustic.tmp")
    (folder/"acoustic.tmp").replace(folder/"acoustic_model.pth")
    write(folder/"status.json",status | dict(state="trained"))


def _by_take_id(records):
    takes = {}
    for record in records:
        key = record.get("id")
        if not isinstance(key, str) or not key.strip() or key in takes:
            raise ValueError("Expected unique non-empty take IDs. Check dataset.json and run prepare again.")
        takes[key] = record
    return takes


def _matched_takes(folder, cfg):
    items = _by_take_id(cfg["items"])
    rows = _by_take_id(json.loads((folder/"report.json").read_text(encoding="utf8")))
    if items.keys() != rows.keys() or any(
        item.get("split") not in ("train", "test") or item["split"] != rows[key].get("split")
        for key, item in items.items()
    ):
        raise ValueError("Take IDs or splits differ from report.json. Check dataset.json and run prepare again.")
    return items, rows


def evaluate(folder,cfg):
    items, rows = _matched_takes(folder, cfg)
    if "base" in cfg and (base_path(cfg) / "nnsvs_premium_acoustic_base_v1").is_dir():
        if __package__:
            from .canon_evaluate import compare
        else:
            from canon_evaluate import compare
        source = base_path(cfg)
        layer = _candidate_layer(folder, cfg, source)
        result = compare(folder, source, layer, rows)
        return write(folder / "evaluation.json", result)
    if (folder / "candidate" / "graphs").exists():
        raise ValueError("Restore the original Canon training base before evaluating this candidate")
    engine = SPSVS(str(folder/"candidate"),device="cpu")
    output = []
    for key, item in items.items():
        row = rows[key]
        if "rejected" in row or row["split"]!="test":
            continue
        candidate = key+"_trial"
        (folder/(candidate+".xml")).write_bytes((folder/(key+".xml")).read_bytes())
        sing(engine,folder,item | dict(id=candidate))
        a,b = features(folder/(candidate+".wav")),features(folder/(key+".input.wav"))
        result = metrics(a,b,align(a,b))
        output.append(dict(before=row,after=result,trial=candidate+".wav"))
    if not output:
        raise ValueError("Evaluation requires a separate accepted test take")
    write(folder/"evaluation.json",output)


def init_dataset(folder, base, train_id, test_id):
    """Make the two-take starter manifest without opening a model."""
    import xml.etree.ElementTree as ET
    import pysinsy
    from nnmnkwii.io import hts
    from nnsvs.io.hts import get_note_indices

    base_path({"base": base})
    cfg = dict(base=base, items=[])
    seen = set()
    for key, split in ((train_id, "train"), (test_id, "test")):
        if not re.fullmatch(r"[\w-]+", key) or key.endswith("_trial"):
            raise ValueError(f"Invalid take ID: {key}")
        wav = folder / f"{key}.input.wav"
        xml = folder / f"{key}.xml"
        info = sf.info(wav)
        if info.format != "WAV" or info.channels != 1 or not info.frames:
            raise ValueError(f"Expected a non-empty mono WAV: {wav}")
        digest = hashlib.sha256(wav.read_bytes()).digest()
        if digest in seen:
            raise ValueError("Record a separate take for evaluation")
        seen.add(digest)
        parts = ET.parse(xml).findall("part")
        if len(parts) != 1 or any(not (n.findtext("lyric/text") or "").strip()
                                  for n in parts[0].findall("measure/note[pitch]")):
            raise ValueError(f"Expected one vocal part with lyrics on each note: {xml}")
        contexts = pysinsy.extract_fullcontext(str(xml))
        if not contexts:
            raise ValueError(f"Could not label {xml}")
        labels = hts.HTSLabelFile.create_from_contexts(contexts)
        notes = []
        for i in get_note_indices(labels):
            if re.search(r"-(sil|pau|br)\+", labels.contexts[i]):
                continue
            start, end = labels.start_times[i], labels.end_times[i]
            notes.append(dict(at=start / 1e7, length=(end-start) / 1e7,
                              vowel_ms=0, consonant_ms=0, cents=0, scoop=0, fall=0,
                              vibrato_start=0, vibrato=0, vibrato_hz=5, level=1))
        frames = round(info.frames * 44100 / info.samplerate)
        if not notes:
            raise ValueError(f"No sung notes in {xml.name}")
        score_seconds = labels.end_times[-1] / 1e7
        if frames < round(score_seconds * 44100):
            raise ValueError(
                f"{wav.name} ({info.duration:.3f}s) is shorter than {xml.name} "
                f"({score_seconds:.3f}s). Check the file pairing or record through the final rest."
            )
        cfg["items"].append(dict(id=key, split=split, frames=frames, padding=0, notes=notes))
    with (folder / "dataset.json").open("x", encoding="utf8") as stream:
        json.dump(cfg, stream, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "candidate", "evaluate"):
        commands.add_parser(name)
    init = commands.add_parser("init", help="pair two mono recordings with lyric MusicXML")
    init.add_argument("base")
    init.add_argument("train_id")
    init.add_argument("test_id")
    fit = commands.add_parser("train")
    fit.add_argument("epochs", type=int)
    fit.add_argument("learning_rate", type=float)
    args = parser.parse_args()
    folder, action = args.folder, args.action
    if action == "init":
        init_dataset(folder, args.base, args.train_id, args.test_id)
        return
    try:
        cfg = json.loads((folder/"dataset.json").read_text(encoding="utf8"))
        if action=="prepare":
            prepare(folder,cfg)
        elif action=="train":
            if not 1 <= args.epochs <= 500 or not 1e-6 <= args.learning_rate <= 0.005:
                parser.error("Expected 1..500 epochs and learning rate 0.000001..0.005")
            train(folder,cfg,args.epochs,args.learning_rate)
        elif action=="candidate":
            candidate(folder,cfg)
        elif action=="evaluate":
            evaluate(folder,cfg)
        else:
            raise ValueError("Invalid action")
    except Exception as exc:
        if action in ("prepare", "train"):
            write(folder/"status.json",dict(state="error",error=str(exc)))
        raise


if __name__ == "__main__":
    main()
