"""Evaluate only the pinned Canon timing networks, without loading pickles."""
import hashlib
import io
import zipfile

import numpy as np


MODELS = {
    "timelag": (2, 3, "81fe583d71aef81bb45ee8b27aca991c01754addecce0b8205d060d2ec8566a0"),
    "duration": (5, 5, "a6a0c05544b8271d6dfa7ead842faa12ddbf99abcbd44c934481e059b07063d3"),
}


def predict(path, stage, x):
    depth, width, digest = MODELS[stage]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected {stage} checkpoint SHA256")
    # Only these pinned archives store contiguous f32 tensors in layer order.
    # Read numeric members only, never the pickled state or its constructors.
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        def tensor(index, *shape):
            return np.frombuffer(archive.read(f"archive/data/{index}"), "<f4").reshape(shape)

        for i in range(0, depth * 4, 4):
            padded = np.pad(x, ((width // 2, width // 2), (0, 0)))
            windows = np.lib.stride_tricks.sliding_window_view(padded, width, axis=0)
            weight = tensor(i, 256, x.shape[1], width)
            conv = np.einsum("tik,oik->to", windows, weight, optimize=True)
            y = np.maximum(0, conv + tensor(i + 1, 256))
            norm = (y - y.mean(1, keepdims=True)) / np.sqrt(y.var(1, keepdims=True) + 1e-12)
            x = norm * tensor(i + 2, 256) + tensor(i + 3, 256)

        def head(index):
            return x @ tensor(index, 4, 256).T + tensor(index + 1, 4)

        start = depth * 4
        best = (np.arange(len(x)), head(start).argmax(1))
        return head(start + 4)[best][:, None], np.exp(head(start + 2)[best][:, None])
