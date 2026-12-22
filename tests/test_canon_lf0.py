"""Run as a script inside the trusted NNSVS training environment for actual weights."""
from pathlib import Path

import numpy as np


def test_lf0_contract():
    import pytest
    from canon_lf0 import predict

    class Fake:
        def run(self, names, inputs):
            assert names == ["lf0"]
            assert set(inputs) == {"features", "mask"}
            return [inputs["features"][:, :1]]

    x = np.zeros((8, 282), np.float32)
    mask = np.array([[0], [2], [2]], np.float32)
    assert predict(Fake(), x, mask).shape == (8, 1)
    for invalid in (mask[:-1], mask + 1, mask.astype(np.float64)):
        with pytest.raises(ValueError, match="multipliers"):
            predict(Fake(), x, invalid)
    with pytest.raises(ValueError, match="divisible"):
        predict(Fake(), x[:-1], mask)
    with pytest.raises(ValueError, match="features"):
        predict(Fake(), x[:, :-1], mask)


def replay(root, output):
    import onnx
    import onnxruntime as ort
    import torch
    from canon_lf0 import dropout_mask, export, predict
    from test_canon_acoustic import acoustic

    if output.exists():
        raise FileExistsError(output)
    model = acoustic(root)
    export(model, output)
    onnx.checker.check_model(str(output))
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    timed = root / "timed"
    for case in ("short", "higher", "long"):
        x = np.load(timed / case / "acoustic.npy", allow_pickle=False)
        expected = np.load(timed / f"acoustic-reference-{case}.npy", allow_pickle=False)
        padded = np.pad(x, ((0, 4 - len(x) % 4), (0, 0)), mode="edge")
        torch.manual_seed(42)
        mask = dropout_mask(len(padded))
        actual = predict(session, padded, mask)
        state = torch.get_rng_state()
        torch.manual_seed(42)
        with torch.no_grad():
            ref = model.lf0_model.inference(torch.from_numpy(padded)[None], [len(padded)])
        assert torch.equal(torch.get_rng_state(), state), "different downstream RNG state"
        np.testing.assert_allclose(actual, ref[0].numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(actual[:len(x)], expected[:, 60:61], rtol=1e-5, atol=1e-5)
        print("LF0 accepted", case)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    replay(Path(sys.argv[1]), Path(sys.argv[2]))
