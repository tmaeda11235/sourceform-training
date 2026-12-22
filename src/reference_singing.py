"""Reference take synthesis for training alignment and held-out evaluation."""
import re

import numpy as np
import pysinsy
import soundfile as sf
import torch
from nnmnkwii.io import hts
from scipy.signal import resample_poly


def adjust_timing(labels, notes):
    # Move predicted boundaries on the model's 5 ms grid. Preserve a minimum
    # frame per phone and leave leading/trailing silence endpoints intact.
    grid = 50000
    times = list(labels.start_times) + [labels.end_times[-1]]
    phones = [re.search(r"-(.*?)\+", c).group(1) for c in labels.contexts]
    for i, phone in enumerate(phones):
        if not i or phone in ("sil", "pau", "br"):
            continue
        t = times[i]/1e7
        note = min(notes, key=lambda n: abs(t-n["at"]))
        if abs(t-note["at"]) > .32:
            continue
        vowel = phone.lower() in ("a","i","u","e","o","n","cl")
        shift = note["vowel_ms"] if vowel else note["consonant_ms"]
        times[i] = min(times[i+1]-grid, max(times[i-1]+grid, times[i]+round(shift/5)*grid))
    labels.start_times[:] = times[:-1]
    labels.end_times[:] = times[1:]


def sing(engine, folder, job):
    np.random.seed(42)
    torch.manual_seed(42)
    base = folder / job["id"]
    contexts = pysinsy.extract_fullcontext(str(base.with_suffix(".xml")))
    if not contexts:
        raise ValueError("pysinsy could not label the score")
    labels = hts.HTSLabelFile.create_from_contexts(contexts)
    timed = engine.predict_timing(labels)
    notes = job["notes"]
    adjust_timing(timed, notes)
    acoustic = engine.predict_acoustic(timed)
    streams = engine.postprocess_acoustic(timed, acoustic)
    lf0 = streams[1].reshape(-1)
    t = np.arange(len(lf0))*engine.config.frame_period/1000
    for note in notes:
        local = t-note["at"]
        active = (local>=0) & (local<note["length"])
        u = local[active]
        left = note["length"]-u
        cents = note["cents"]-note["scoop"]*np.maximum(0,1-u/.13)**2
        cents -= note["fall"]*np.maximum(0,1-left/.16)**2
        elapsed = np.maximum(0,u-note["vibrato_start"])
        cents += note["vibrato"]*np.minimum(1,elapsed/.08)*np.sin(2*np.pi*elapsed*note["vibrato_hz"])
        lf0[active] += cents*np.log(2)/1200
    wav = engine.predict_waveform(streams, vocoder_type="world")
    wav = np.asarray(wav,dtype=float).reshape(-1)
    if not np.isfinite(wav).all() or not len(wav) or np.max(abs(wav)) < 1e-10:
        raise RuntimeError("NNSVS produced no usable signal")
    wav = resample_poly(wav,44100,engine.sample_rate)
    start = round(job["padding"]*44100)
    n = job["frames"]
    wav = wav[start:start+n]
    if not len(wav) or np.max(abs(wav)) < 1e-10:
        raise ValueError("No voice in requested region")
    wav = np.pad(wav,(0,n-len(wav)))
    wav *= .72/np.max(abs(wav))
    points = [0.]
    values = [notes[0]["level"]]
    for note in notes:
        at = note["at"]-job["padding"]
        points.extend([max(points[-1],at-.02),at])
        values.extend([values[-1],note["level"]])
    wav *= np.interp(np.arange(n)/44100,points,values)
    fade = np.linspace(0,1,min(220,n//2))
    wav[:len(fade)] *= fade
    wav[-len(fade):] *= fade[::-1]
    sf.write(base.with_suffix(".wav"),wav,44100,subtype="FLOAT")
    return timed
