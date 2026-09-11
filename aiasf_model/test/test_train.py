"""Trainer plumbing — RELIABILITY_MODEL_DESIGN.md §4.3, §2.5."""

import json

import torch
from torch.utils.data import DataLoader, TensorDataset

from aiasf_model.config import TrainConfig
from aiasf_model.loss import masked_huber
from aiasf_model.model import ReliabilityMLP
from aiasf_model.train import cosine_warmup, train
from test_data import write_dataset


def test_overfits_ten_batches():
    """The canonical smoke test: a model that cannot memorize 10 batches has a
    dead trunk, a detached graph or a broken optimizer step."""
    torch.manual_seed(0)
    x = torch.randn(10 * 16, 12)
    y = torch.randn(10 * 16, 2)
    mask = torch.ones_like(y)
    loader = DataLoader(TensorDataset(x, y, mask), batch_size=16)

    model = ReliabilityMLP(in_dim=12, heads=['wheel', 'imu'], dropout=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    first = None
    for _ in range(400):
        for xb, yb, mb in loader:
            opt.zero_grad()
            loss = masked_huber(model(xb), yb, mb)
            loss.backward()
            opt.step()
            if first is None:
                first = loss.item()

    model.eval()
    with torch.no_grad():
        final = masked_huber(model(x), y, mask).item()
    assert final < 0.05 * first, f'{first:.4f} -> {final:.4f}: did not overfit'


def test_cosine_warmup_ramps_then_decays():
    """§4.3: cosine decay with 10 % warmup."""
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = cosine_warmup(opt, total_steps=100, warmup_frac=0.1)
    seen = []
    for _ in range(100):
        seen.append(sched.get_last_lr()[0])
        opt.step()
        sched.step()
    assert seen[0] < seen[9], 'no warmup ramp'
    assert seen[9] == max(seen), 'peak is not at the end of warmup'
    assert seen[-1] < 0.01, 'did not decay toward zero'


def test_train_writes_a_self_contained_checkpoint(tmp_path):
    """§2.5: an EKF at inference must be able to apply the identical
    transform, so the mu/sigma and column lists travel with the weights."""
    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    write_dataset(data_dir, n=40)
    out_dir = tmp_path / 'out'

    config = TrainConfig(max_epochs=3, patience=10, batch_size=8)
    train(str(data_dir), str(out_dir), config=config, quiet=True)

    for name in ('checkpoint.pt', 'train_config.json',
                 'standardization.json', 'columns.json'):
        assert (out_dir / name).exists(), f'{name} missing from the checkpoint dir'

    ckpt = torch.load(out_dir / 'checkpoint.pt', weights_only=False)
    assert ckpt['sensors'] == ['wheel', 'imu']
    assert ckpt['in_dim'] == 6
    assert len(ckpt['feature_columns']) == 6

    # The persisted transform must be the dataset's, byte for byte.
    assert json.loads((out_dir / 'standardization.json').read_text()) == \
        json.loads((data_dir / 'standardization.json').read_text())


def test_training_is_reproducible_at_a_fixed_seed(tmp_path):
    """§4.3 requires a fixed, reported seed."""
    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    write_dataset(data_dir, n=40)

    losses = []
    for i in range(2):
        config = TrainConfig(max_epochs=3, patience=10, batch_size=8, seed=7)
        _, _, history = train(str(data_dir), str(tmp_path / f'out{i}'),
                              config=config, quiet=True)
        losses.append([h['val_loss'] for h in history])
    assert losses[0] == losses[1]
