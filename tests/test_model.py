import pytest
import torch

from src.model import LEGACY_META, DeepfakeDetector, load_checkpoint, save_checkpoint


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return DeepfakeDetector(freeze_backbone=True, pretrained=False)


def test_forward_output_shape(model):
    model.eval()
    assert model(torch.randn(2, 3, 64, 64)).shape == (2, 1)


def test_predict_proba_range(model):
    model.eval()
    probs = model.predict_proba(torch.randn(4, 3, 64, 64))
    assert probs.min() >= 0 and probs.max() <= 1


def test_freeze_and_unfreeze():
    m = DeepfakeDetector(freeze_backbone=True, pretrained=False)
    total, trainable = m.count_parameters()
    head = sum(p.numel() for p in m.classifier.parameters())
    assert trainable == head < total
    m.unfreeze_last_blocks(2)
    _, after = m.count_parameters()
    assert after > trainable
    assert not any(p.requires_grad for p in m.features[6].parameters())
    assert all(p.requires_grad for p in m.features[7].parameters())
    with pytest.raises(ValueError):
        m.unfreeze_last_blocks(0)


def test_split_reproduces_forward(model):
    model.eval()
    x = torch.randn(2, 3, 64, 64)
    stem, tail = model.split(2)
    tail.eval()
    assert torch.allclose(tail(stem(x)), model(x), atol=1e-5)


def test_split_shares_parameters(model):
    _, tail = model.split(2)
    assert tail.classifier is model.classifier
    assert tail.blocks[0] is model.features[7]


def test_frozen_blocks_stay_in_eval_mode():
    m = DeepfakeDetector(freeze_backbone=True, pretrained=False)
    m.unfreeze_last_blocks(2)
    m.train()
    assert not m.features[0].training and not m.features[6].training
    assert m.features[7].training and m.classifier.training

    _, tail = m.split(2)
    m.freeze_backbone()
    tail.train()
    assert not tail.blocks[0].training     # frozen in phase 1 → BN stats untouched
    assert tail.classifier.training


def test_frozen_batchnorm_stats_unchanged_by_training_step():
    m = DeepfakeDetector(freeze_backbone=True, pretrained=False)
    bn = m.features[1][0].block[0][1]       # a BatchNorm in a frozen block
    before = bn.running_mean.clone()
    m.train()
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.1)
    loss = m(torch.randn(4, 3, 64, 64) * 5 + 3).mean()
    loss.backward()
    opt.step()
    assert torch.equal(bn.running_mean, before)


def test_checkpoint_roundtrip(tmp_path, model):
    path = tmp_path / "m.pth"
    meta = {**LEGACY_META, "input_size": 64, "source_size": 32, "dataset": {"name": "x"}}
    save_checkpoint(model, path, meta)
    loaded, loaded_meta = load_checkpoint(path, torch.device("cpu"))
    assert loaded_meta["input_size"] == 64 and loaded_meta["dataset"] == {"name": "x"}
    assert isinstance(loaded_meta["torch_version"], str) and "saved_at" in loaded_meta
    assert not loaded.training
    x = torch.randn(1, 3, 64, 64)
    model.eval()
    assert torch.allclose(loaded(x), model(x))
    assert not (tmp_path / "m.pth.tmp").exists()


def test_legacy_state_dict_checkpoint_loads_with_defaults(tmp_path, model):
    path = tmp_path / "legacy.pth"
    torch.save(model.state_dict(), path)
    _, meta = load_checkpoint(path, torch.device("cpu"))
    assert meta["input_size"] == 224 and meta["threshold"] == 0.5


def test_missing_checkpoint_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="python main.py train"):
        load_checkpoint(tmp_path / "nope.pth")


def test_unknown_checkpoint_version_rejected(tmp_path, model):
    path = tmp_path / "future.pth"
    torch.save({"format_version": 99, "state_dict": model.state_dict(), "meta": {}}, path)
    with pytest.raises(ValueError, match="format version"):
        load_checkpoint(path)
