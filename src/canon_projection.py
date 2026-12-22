"""Scope a synthetic NNSVS training step to the static WORLD MGC projection."""
from contextlib import contextmanager
from types import SimpleNamespace
import hashlib


@contextmanager
def mgc_projection_only(model):
    """Yield parameters for a fresh optimizer. No checkpoint loading or authorization."""
    from nnsvs.acoustic_models import NPSSMDNMultistreamParametricModel
    from nnsvs.diffsinger import DiffNet, GaussianDiffusion
    from torch import nn

    if (not isinstance(model, NPSSMDNMultistreamParametricModel)
            or (model.in_dim, model.out_dim, model.reduction_factor) != (282, 67, 4)
            or list(model.stream_sizes) != [60, 1, 1, 5]
            or not isinstance(model.mgc_model, GaussianDiffusion)
            or (model.mgc_model.in_dim, model.mgc_model.out_dim) != (283, 60)
            or not isinstance(model.mgc_model.denoise_fn, DiffNet)):
        raise ValueError("Expected static WORLD with MGC diffusion")
    head = getattr(model.mgc_model.denoise_fn, "output_projection", None)
    if (not isinstance(head, nn.Conv1d) or head.weight.shape != (60, 256, 1)
            or head.bias is None or head.bias.shape != (60,) or head.groups != 1
            or head.stride != (1,) or head.padding != (0,)):
        raise ValueError("Expected 256 to 60 MGC projection with bias")
    flags = [(p, p.requires_grad) for p in model.parameters()]
    modes = [(m, m.training) for m in model.modules()]
    if any(p.grad is not None for p, _ in flags):
        raise ValueError("Clear previous gradients before selecting the projection")

    def freeze_state(network, _args):
        # NNSVS train_step calls train() on the entire network before forward.
        network.eval()
        head.train()

    handle = model.register_forward_pre_hook(freeze_state)
    try:
        model.requires_grad_(False)
        head.requires_grad_(True)
        yield head.weight, head.bias
    finally:
        handle.remove()
        for p, flag in flags:
            p.requires_grad_(flag)
        for m, mode in modes:
            m.training = mode


def projection_inputs(model, pair, optimizer):
    """Identify the CPU base before any update, the untrimmed pair and optimizer order."""
    def digest(rows):
        h = hashlib.sha256()
        for name, array in rows:
            h.update(repr((name, array.shape, array.dtype.str)).encode())
            h.update(array.tobytes())
        return h.hexdigest()

    names = {id(p): name for name, p in model.named_parameters()}
    return {
        "base": digest((k, v.numpy()) for k, v in model.state_dict().items()),
        "pair": digest(enumerate(pair)),
        "optimizer": (type(optimizer).__module__, type(optimizer).__qualname__),
        "target": [[names[id(p)] for p in group["params"]] for group in optimizer.param_groups],
    }


def update_projection(folder, model, pair, optimizer, epochs):
    """Update one prepared CPU pair to a cumulative count in a trusted trial folder.

    Start every invocation with the original base and a fresh projection optimizer.
    """
    import torch
    from nnsvs.bin.train_acoustic import train_step
    from nnsvs.train_util import collate_fn_default
    if __package__:
        from .training_worker import _check_resume
    else:
        from training_worker import _check_resume

    if type(epochs) is not int or epochs < 1:
        raise ValueError("Expected a positive cumulative epoch count")
    checkpoint = folder / "resume.pt"
    temporary = folder / "resume.tmp"
    with mgc_projection_only(model) as params:
        selected = [p for group in optimizer.param_groups for p in group["params"]]
        if len(selected) != len(params) or set(selected) != set(params):
            raise ValueError("Expected only MGC projection weight and bias")
        head = model.mgc_model.denoise_fn.output_projection
        # Keep the original base identity even when saving again after a restore.
        inputs = projection_inputs(model, pair, optimizer)
        batch = collate_fn_default([pair], reduction_factor=4)
        start = 0
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            _check_resume(state, inputs, epochs)
            head.load_state_dict(state["layer"])
            optimizer.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["rng"])
            start = state["epoch"]
        for epoch in range(start, epochs):
            train_step(None, model, model, SimpleNamespace(clip_norm=3.0),
                       optimizer, None, True, *batch, None,
                       feats_criterion="l1", pitch_reg_weight=0)
            torch.save(dict(epoch=epoch + 1, inputs=inputs, optimizer=optimizer.state_dict(),
                            layer=head.state_dict(), rng=torch.get_rng_state()), temporary)
            temporary.replace(checkpoint)
            if (folder / "pause").exists() and epoch + 1 < epochs:
                return epoch + 1
        return epochs
