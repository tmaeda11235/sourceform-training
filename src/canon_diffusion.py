"""Compare pinned Canon v1 conditioning and a reusable ONNX diffusion step."""
import numpy as np
import onnxruntime as ort
import torch
from torch.onnx.operators import shape_as_tensor


class Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x, shape_as_tensor(x)[1:2])


class Step(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, time, conditioning, noise):
        return self.model.p_sample(x, time, conditioning, noise_fn=lambda *a, **k: noise)


def session(module, inputs, axes, path):
    torch.onnx.export(module.eval(), tuple(inputs.values()), str(path), opset_version=17,
                      input_names=list(inputs), output_names=["y"],
                      dynamic_axes={name: {axis: "time"} for name, axis in axes.items()})
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(path.read_bytes(), options, providers=["CPUExecutionProvider"])


def export(model, output):
    graphs = {}
    for name in ("mgc", "bap", "vuv"):
        sub = getattr(model, name + "_model")
        enc = Encoder(sub if name == "vuv" else sub.encoder)
        x = torch.zeros(1, 17, 343 if name == "vuv" else 283)
        graphs[name] = session(enc, {"x": x}, {"x": 1, "y": 1}, output / f"{name}.onnx")
        if name != "vuv":
            if sub.K_step != 100 or sub.norm_scale != 10 or sub.pndm_speedup:
                raise ValueError(f"Unsupported Canon diffusion settings for {name}")
            state = torch.zeros(1, 1, sub.out_dim, 17)
            inputs = dict(x=state, time=torch.tensor([99]), conditioning=enc(x).transpose(1, 2),
                          noise=torch.ones_like(state))
            graphs[name + "-step"] = session(
                Step(sub), inputs, {"x": 3, "noise": 3, "conditioning": 2, "y": 3},
                output / f"{name}-step.onnx")
    return graphs


def predict(graphs, features, lf0):
    """Run after LF0 without resetting the CPU generator. Time includes outer padding."""
    if (features.ndim != 2 or not len(features) or features.shape[1] != 282
            or lf0.shape != (len(features), 1) or len(features) % 4
            or not all(x.dtype == np.float32 and np.isfinite(x).all() for x in (features, lf0))):
        raise ValueError("Invalid padded Canon features or LF0")
    condition = np.concatenate((features, lf0), axis=1)[None]

    def diffuse(name, channels):
        encoded, = graphs[name].run(None, {"x": condition})
        context = np.ascontiguousarray(encoded.transpose(0, 2, 1))
        shape = (1, 1, channels, len(features))
        state = torch.randn(shape).numpy()
        for t in reversed(range(100)):
            # NNSVS also consumes the masked noise at t=0 before starting BAP.
            state, = graphs[name + "-step"].run(None, dict(
                x=state, time=np.array([t], dtype=np.int64),
                conditioning=context, noise=torch.randn(shape).numpy()))
        return state[0, 0].T * 10

    mgc = diffuse("mgc", 60)
    bap = diffuse("bap", 5)
    x = np.concatenate((features, mgc, lf0), axis=1)[None]
    vuv, = graphs["vuv"].run(None, {"x": x})
    result = np.concatenate((mgc, lf0, vuv[0], bap), axis=1)
    if result.shape != (len(features), 67) or result.dtype != np.float32 or not np.isfinite(result).all():
        raise ValueError("Invalid Canon acoustic frame output")
    return result
