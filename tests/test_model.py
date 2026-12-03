import torch
import pytest

from tumorguard.config import HISTORICAL_CHECKPOINT_SHA256, MODEL_INPUT_SIZE
from tumorguard.mc_dropout import deterministic_predict, enable_dropout, run_mc_dropout
from tumorguard.model import CheckpointError, TumorGuardUNet, load_checkpoint, sha256_file

from conftest import CKPT, needs_ckpt


@pytest.fixture(scope="module")
def loaded():
    if not CKPT.is_file():
        pytest.skip(f"BLOCKER: checkpoint missing at {CKPT}")
    return load_checkpoint(CKPT, HISTORICAL_CHECKPOINT_SHA256)


@pytest.fixture
def x():
    g = torch.Generator().manual_seed(0)
    return torch.randn(1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, generator=g)


def test_architecture_instantiation_and_shapes(x):
    m = TumorGuardUNet().eval()
    assert sum(p.numel() for p in m.parameters()) == 467169
    with torch.no_grad():
        assert m(x).shape == (1, 1, 128, 128)
    with pytest.raises(RuntimeError):  # wrong channel count is rejected by the network
        m(torch.randn(1, 2, 128, 128))


@needs_ckpt
def test_checkpoint_hash_matches_audit():
    assert sha256_file(CKPT) == HISTORICAL_CHECKPOINT_SHA256


@needs_ckpt
def test_strict_checkpoint_load(loaded):
    assert loaded.sha256_verified and loaded.parameter_count == 467169
    assert loaded.metadata["epoch"] == 20  # recorded in the checkpoint itself


def test_missing_and_wrong_hash(tmp_path):
    with pytest.raises(CheckpointError, match="not found"):
        load_checkpoint(tmp_path / "nope.pt")
    if CKPT.is_file():
        with pytest.raises(CheckpointError, match="mismatch"):
            load_checkpoint(CKPT, "0" * 64)


def test_strict_load_rejects_incompatible_checkpoint(tmp_path):
    bad = tmp_path / "bad.pt"
    torch.save({"model_state_dict": {"enc1.block.0.weight": torch.zeros(1)}}, bad)
    with pytest.raises(CheckpointError, match="incompatible"):
        load_checkpoint(bad)


def test_checkpoint_load_does_not_modify_file():
    if not CKPT.is_file():
        pytest.skip("checkpoint missing")
    before = sha256_file(CKPT)
    load_checkpoint(CKPT)
    assert sha256_file(CKPT) == before


@needs_ckpt
def test_standard_inference_deterministic(loaded, x):
    a, b = deterministic_predict(loaded.model, x), deterministic_predict(loaded.model, x)
    assert torch.equal(a, b)
    assert a.shape == (1, 1, 128, 128) and a.min() >= 0 and a.max() <= 1


@needs_ckpt
def test_mc_dropout_is_stochastic(loaded, x):
    r = run_mc_dropout(loaded.model, x, num_passes=6)
    assert r.max_pass_range > 0 and r.variance.max() > 0
    # two separate unseeded runs differ
    r2 = run_mc_dropout(loaded.model, x, num_passes=6)
    assert not torch.equal(r.mean_prob, r2.mean_prob)


@needs_ckpt
def test_mc_dropout_seed_reproducible_and_global_rng_untouched(loaded, x):
    r1, r2 = run_mc_dropout(loaded.model, x, 4, seed=1), run_mc_dropout(loaded.model, x, 4, seed=1)
    assert torch.equal(r1.mean_prob, r2.mean_prob)
    torch.manual_seed(123); expect = torch.rand(1)
    torch.manual_seed(123); run_mc_dropout(loaded.model, x, 3, seed=9)
    assert torch.equal(torch.rand(1), expect)


@needs_ckpt
def test_mc_math_matches_manual_computation(loaded, x):
    r = run_mc_dropout(loaded.model, x, num_passes=5, seed=3)
    enable_dropout(loaded.model)
    torch.manual_seed(3)
    with torch.no_grad():
        probs = torch.stack([torch.sigmoid(loaded.model(x)) for _ in range(5)])
    loaded.model.eval()
    assert torch.allclose(r.mean_prob, probs.mean(0), atol=1e-6)
    assert torch.allclose(r.variance, probs.var(0, unbiased=True), atol=1e-6)
    p = r.mean_prob.clamp(1e-7, 1 - 1e-7)
    assert torch.allclose(r.entropy, -(p * p.log() + (1 - p) * (1 - p).log()), atol=1e-6)
    assert float(r.entropy.max()) <= 0.6931472 + 1e-6 and float(r.variance.min()) >= 0


@needs_ckpt
def test_batchnorm_stays_eval_and_stats_unchanged(loaded, x):
    bns = [m for m in loaded.model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    seen = []
    hooks = [m.register_forward_hook(lambda mod, i, o: seen.append(mod.training)) for m in bns]
    before = [(m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone()) for m in bns]
    try:
        run_mc_dropout(loaded.model, x, num_passes=3)
    finally:
        for h in hooks:
            h.remove()
    assert seen and not any(seen)
    for m, (rm, rv, nb) in zip(bns, before):
        assert torch.equal(m.running_mean, rm) and torch.equal(m.running_var, rv)
        assert torch.equal(m.num_batches_tracked, nb)
    drops = [m for m in loaded.model.modules() if isinstance(m, torch.nn.Dropout)]
    assert drops and not any(d.training for d in drops)  # restored to eval afterwards


@needs_ckpt
def test_dropout_layers_active_during_mc(loaded):
    enable_dropout(loaded.model)
    drops = [m for m in loaded.model.modules() if isinstance(m, torch.nn.Dropout)]
    assert len(drops) == 6 and all(d.training for d in drops)
    loaded.model.eval()
