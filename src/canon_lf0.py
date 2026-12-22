"""Variable-length residual LF0 for the fixed BiLSTM decoder configuration."""
import math

import numpy as np


def _steps(frames):
    if frames <= 0 or frames % 4:
        raise ValueError("expected positive outer-padded frame count divisible by 4")
    # NNSVS pads a second time inside the LF0 model, even at a full block.
    return frames // 4 + 1


def dropout_mask(frames):
    """Consume one CPU dropout draw per step, preserving the diffusion RNG state."""
    import torch
    unit = torch.ones(1, 1)
    return torch.cat([torch.nn.functional.dropout(unit, p=0.5, training=True)
                      for _ in range(_steps(frames))]).numpy()


def predict(session, features, mask):
    """Inputs and result retain the outer padding required for subsequent stages."""
    if (features.ndim != 2 or features.shape[1] != 282 or features.dtype != np.float32
            or not np.isfinite(features).all()):
        raise ValueError("expected finite float32 [T,282] LF0 features")
    if (mask.shape != (_steps(len(features)), 1) or mask.dtype != np.float32
            or not np.isin(mask, [0, 2]).all()):
        raise ValueError("expected [T/4+1,1] float32 dropout multipliers 0 or 2")
    result, = session.run(["lf0"], {"features": features, "mask": mask})
    if (result.shape != (len(features), 1) or result.dtype != np.float32
            or not np.isfinite(result).all()):
        raise ValueError("invalid LF0 output")
    return result


def export(model, path):
    """Export a local trusted model. No checkpoint loading or dynamic constructors."""
    import torch
    from torch import nn

    model._set_lf0_params()
    source = model.lf0_model
    source._set_lf0_params()
    decoder = source.decoder
    if (source.training or source.embed_dim is not None or source.in_lf0_idx != 264
            or decoder.reduction_factor != 4 or decoder.prenet is not None
            or decoder.prenet_dropout != 0.5 or decoder.in_lf0_idx != -1
            or decoder.out_lf0_idx != 0 or not decoder.scaled_tanh
            or len(decoder.lstm) != 1 or decoder.conv_downsample is None):
        raise ValueError("unsupported residual LF0 decoder")

    class Decode(nn.Module):
        def __init__(self):
            super().__init__()
            self.cell = decoder.lstm[0].cell
            self.fc = decoder.feat_out
            self.center = float(decoder.out_lf0_mean)
            self.scale = float(decoder.out_lf0_scale)
            self.limit = math.log(2) / 2

        def forward(self, x, score, mask):
            h = x.new_zeros((1, 256))
            c = x.new_zeros((1, 256))
            prev = x.new_zeros((1, 1))
            frames = []
            for i in range(x.shape[1]):
                block = x[:, i]
                z = torch.cat((block, prev * mask[i]), dim=1)
                h, c = self.cell(z, (h, c))
                delta = self.fc(torch.cat((h, block), dim=1)).tanh() * self.limit
                value = (score[:, i] + delta - self.center) / self.scale
                prev = value[:, -1:]
                frames.append(value)
            return torch.cat(frames, dim=1).reshape(-1, 1)[:-4]

    class Graph(nn.Module):
        def __init__(self):
            super().__init__()
            self.ff, self.conv, self.lstm = source.ff, source.conv, source.lstm
            self.down = decoder.conv_downsample
            self.decode = Decode()
            self.span = float(decoder.in_lf0_max - decoder.in_lf0_min)
            self.low = float(decoder.in_lf0_min)

        def forward(self, features, mask):
            x = torch.cat((features, features[-1:].expand(4, -1)), dim=0)[None]
            pitch = x[:, :, 264:265]
            encoded = torch.cat((self.ff(x), pitch), dim=2)
            # One sequence, all rows valid: there is no batch padding to pack.
            hidden, _ = self.lstm(self.conv(encoded.transpose(1, 2)).transpose(1, 2))
            reduced = self.down(torch.cat((hidden, pitch), dim=2).transpose(1, 2))
            score = pitch * self.span + self.low
            return self.decode(reduced.transpose(1, 2), score.reshape(1, -1, 4), mask)

    graph = Graph().eval()
    graph = torch.jit.script(graph)
    torch.onnx.export(graph, (torch.zeros(8, 282), torch.ones(3, 1)), str(path),
                      input_names=["features", "mask"], output_names=["lf0"],
                      dynamic_axes={"features": {0: "frames"}, "mask": {0: "steps"},
                                    "lf0": {0: "frames"}}, opset_version=17)
