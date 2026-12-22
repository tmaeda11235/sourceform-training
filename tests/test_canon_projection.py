"""Synthetic teacher-forced update only. No voice assets or inference."""

import numpy as np
import pytest

from canon_projection import mgc_projection_only, update_projection
from etk_inputs import training_pair
from export_voice import StageScalers


def synthetic_model_and_pair():
    for name in ("nnsvs", "matplotlib", "mlflow"):
        pytest.importorskip(name)
    from nnsvs.acoustic_models import BiLSTMResF0NonAttentiveDecoder, NPSSMDNMultistreamParametricModel
    from nnsvs.diffsinger import DiffNet, GaussianDiffusion
    from nnsvs.model import FFConvLSTM

    def diffusion(width, channels):
        encoder = FFConvLSTM(283, 16, 8, 8, out_dim=channels)
        net = DiffNet(width, channels, residual_layers=2, residual_channels=channels)
        return GaussianDiffusion(283, width, net, encoder)

    # Keep the real input/output and MGC projection widths, shrink hidden layers.
    model = NPSSMDNMultistreamParametricModel(
        282, 67, [60, 1, 1, 5], 4,
        lf0_model=BiLSTMResF0NonAttentiveDecoder(
            in_dim=282, out_dim=1, ff_hidden_dim=16, conv_hidden_dim=8,
            lstm_hidden_dim=8, decoder_hidden_dim=8, prenet_layers=0,
            reduction_factor=4, in_lf0_idx=264, out_lf0_idx=0, zoneout=0.0),
        mgc_model=diffusion(60, 256), bap_model=diffusion(5, 16),
        vuv_model=FFConvLSTM(343, 16, 8, 8, out_dim=1), in_lf0_idx=264,
        vuv_model_bap_conditioning=False, vuv_model_mgc_conditioning=True)
    scaler = StageScalers(None, None, np.zeros(67), np.ones(67), np.ones(67))
    x = np.zeros((5, 282), np.float32)
    y = np.full((5, 67), 0.25, np.float32)
    y[:, 60] = 0.75
    y[:, 61] = 1
    return model, training_pair(x, y, scaler)


def test_synthetic_mgc_projection(tmp_path):
    torch = pytest.importorskip("torch")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model, pair = synthetic_model_and_pair()
        with pytest.raises(ValueError, match="MGC diffusion"):
            with mgc_projection_only(torch.nn.Linear(8, 206)):
                pytest.fail("legacy projection accepted")
        denoiser = model.mgc_model.denoise_fn
        projection = denoiser.output_projection
        denoiser.output_projection = torch.nn.Conv1d(256, 59, 1)
        with pytest.raises(ValueError, match="MGC projection"):
            with mgc_projection_only(model):
                pytest.fail("incompatible head accepted")
        assert all(p.requires_grad for p in model.parameters())
        denoiser.output_projection = projection

        inputs, targets = (torch.from_numpy(rows[:4])[None] for rows in pair)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        observed = []

        def check_teacher(module, args, output):
            cond, _, teacher = args
            assert torch.equal(cond, torch.cat([inputs, targets[:, :, 60:61]], -1))
            assert torch.equal(teacher, targets[:, :, :60])
            noise, predicted = output
            assert noise.shape == predicted.shape == teacher.shape
            assert predicted.requires_grad and not noise.requires_grad
            predicted.retain_grad()
            observed.append((noise, predicted))

        model.mgc_model.register_forward_hook(check_teacher)
        params = list(projection.parameters())
        update_projection(tmp_path, model, pair, torch.optim.SGD(params, lr=0.001), 1)
        [(noise, predicted)] = observed
        assert torch.equal(predicted.grad.sign(), (predicted.detach() - noise).sign())
        prefix = "mgc_model.denoise_fn.output_projection."
        allowed = {prefix + "weight", prefix + "bias"}
        assert {k for k, p in model.named_parameters() if p.grad is not None} == allowed
        assert all(torch.isfinite(p.grad).all() and p.grad.any() for p in params)
        assert all(any(k.endswith(field) for k in before)
                   for field in ("running_mean", "running_var", "num_batches_tracked"))
        assert {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])} == allowed
        assert all(m.training for m in model.modules())
        assert all(p.requires_grad for p in model.parameters())


def test_synthetic_mgc_projection_resume(tmp_path):
    torch = pytest.importorskip("torch")
    checkpoint = tmp_path / "resume.pt"

    def run(folder, stop, change=None):
        torch.manual_seed(42)
        model, pair = synthetic_model_and_pair()
        if change == "base":
            model.vuv_model.fc.bias.detach().add_(1)
        if change == "input":
            pair[0][0, 0] += 1
        if change == "teacher":
            pair[1][-1, 0] += 1  # Even a row discarded by collation must match.
        params = list(model.mgc_model.denoise_fn.output_projection.parameters())
        if change == "order":
            params.reverse()
        if change == "target":
            params[1] = model.vuv_model.fc.bias
        method = torch.optim.SGD if change == "optimizer" else torch.optim.Adam
        resume = (folder / "resume.pt").exists()
        optimizer = method(params, lr=0.01 if resume else 0.001)
        if resume:
            torch.manual_seed(123)  # The checkpoint must restore diffusion noise.
        update_projection(folder, model, pair, optimizer, stop)
        assert optimizer.param_groups[0]["lr"] == 0.001
        assert all(s["step"] == stop for s in optimizer.state.values())
        assert not (folder / "resume.tmp").exists()
        assert torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)["epoch"] == stop
        return model.state_dict(), optimizer.state_dict(), torch.get_rng_state()

    with torch.random.fork_rng(devices=[]):
        other = tmp_path / "continuous"
        other.mkdir()
        uninterrupted = run(other, 3)
        run(tmp_path, 1)
        saved = checkpoint.read_bytes()
        with pytest.raises(ValueError, match="only MGC projection"):
            run(tmp_path, 2, "target")
        assert checkpoint.read_bytes() == saved
        for change in ("input", "teacher", "base", "order", "optimizer"):
            with pytest.raises(ValueError, match="Missing or changed resume inputs"):
                run(tmp_path, 2, change)
            assert checkpoint.read_bytes() == saved
        run(tmp_path, 2)
        resumed = run(tmp_path, 3)
        torch.testing.assert_close(resumed, uninterrupted, rtol=0, atol=0)


def test_synthetic_mgc_projection_cli(tmp_path, monkeypatch):
    import json
    import sys
    torch = pytest.importorskip("torch")
    import canon_weights
    import training_worker as worker

    monkeypatch.setenv("DAW_LOCAL_ROOT", str(tmp_path))
    source = tmp_path / "voices" / "base" / "nnsvs_premium_acoustic_base_v1"
    source.mkdir(parents=True)
    scaler = StageScalers(None, None, np.zeros(67), np.ones(67), np.ones(67))
    monkeypatch.setattr(canon_weights, "scalers", lambda root: {"acoustic": scaler})
    loaded = []

    def load(root):
        assert root == source.parent
        torch.manual_seed(12)
        model, _ = synthetic_model_and_pair()
        loaded.append((model, {k: v.clone() for k, v in model.state_dict().items()}))
        return model

    monkeypatch.setattr(canon_weights, "acoustic", load)

    def run(folder, epochs):
        monkeypatch.setattr(sys, "argv", ["worker", str(folder), "train", str(epochs), "0.001"])
        worker.main()
        model, initial = loaded.pop()
        changed = {k for k, v in model.state_dict().items() if not torch.equal(initial[k], v)}
        assert changed == {"mgc_model.denoise_fn.output_projection." + k for k in ("weight", "bias")}
        return model.state_dict()

    items = [{"id": "one", "split": "train"}, {"id": "two", "split": "test"}]
    continuous, resumed = tmp_path / "continuous", tmp_path / "resumed"
    x, y = np.zeros((5, 282), "f"), np.zeros((5, 67), "f")
    for folder in (continuous, resumed):
        folder.mkdir()
        (folder / "dataset.json").write_text(json.dumps(dict(base="base", items=items)))
        (folder / "report.json").write_text(json.dumps(items[::-1]))
        np.savez(folder / "one.features.npz", x=x, y=y)
    with torch.random.fork_rng(devices=[]):
        expected = run(continuous, 2)
        pause = resumed / "pause"
        pause.touch()
        run(resumed, 2)
        assert json.loads((resumed / "status.json").read_text())["state"] == "paused"
        pause.unlink()
        saved = (resumed / "resume.pt").read_bytes()
        np.savez(resumed / "one.features.npz", x=x + 1, y=y)
        with pytest.raises(ValueError, match="changed resume inputs"):
            run(resumed, 2)
        loaded.clear()
        assert (resumed / "resume.pt").read_bytes() == saved
        np.savez(resumed / "one.features.npz", x=x, y=y)
        torch.testing.assert_close(run(resumed, 2), expected, rtol=0, atol=0)
        assert json.loads((resumed / "status.json").read_text())["state"] == "trained"
        monkeypatch.setattr(sys, "argv", ["worker", str(resumed), "candidate"])
        np.savez(resumed / "one.features.npz", x=x + 1, y=y)
        with pytest.raises(ValueError, match="changed resume inputs"):
            worker.main()
        np.savez(resumed / "one.features.npz", x=x, y=y)
        with pytest.raises(ValueError, match="Missing or linked report.json"):
            worker.main()
        assert not (resumed / "candidate").exists()
        state = torch.load(resumed / "resume.pt", map_location="cpu", weights_only=True)
        state["epoch"] = 1
        torch.save(state, resumed / "resume.pt")
        with pytest.raises(ValueError, match="completed epoch"):
            worker.main()
        assert not (resumed / "candidate").exists()
