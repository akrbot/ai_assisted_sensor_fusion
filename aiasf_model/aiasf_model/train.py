"""Train the reliability MLP — RELIABILITY_MODEL_DESIGN.md §4.3.

AdamW lr 1e-3 / wd 1e-4, batch 256, cosine decay with 10 % warmup, early stop
on val loss with patience 20, fixed and reported seed.

The split is NOT made here. §4.3 requires splitting by whole run/scenario —
consecutive ticks share ~95 % of their 4.0 s window at a 0.2 s stride, so a
row-wise split leaks almost perfectly — and `aiasf_dataset/splits.py` already
did that at the run level, holding out unseen fault magnitudes. This script
consumes `train.csv`/`val.csv`/`test.csv` as given and never re-partitions.

THE CHECKPOINT CARRIES ITS OWN PREPROCESSING. §2.5 requires an EKF running this
model at inference to apply the identical mu/sigma transform, so
`standardization.json` and the resolved column lists are copied next to the
weights. A checkpoint without them is not deployable, only re-trainable.
"""

import argparse
import json
import math
import os
import random
import shutil
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import check_environment
from .config import TrainConfig
from .data import load_all
from .loss import masked_huber, masked_huber_per_head
from .model import ReliabilityMLP


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_warmup(optimizer, total_steps, warmup_frac=0.1):
    """Linear warmup over the first 10 % of steps, then cosine decay to zero."""
    warmup_steps = max(1, int(round(warmup_frac * total_steps)))

    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def evaluate_split(model, split, delta):
    """Pooled and per-head masked Huber over a whole split, in eval mode."""
    model.eval()
    with torch.no_grad():
        pred = model(split.x)
        pooled = masked_huber(pred, split.y, split.mask, delta=delta).item()
        per_head = masked_huber_per_head(
            pred, split.y, split.mask, delta=delta).tolist()
    return pooled, per_head


def train(dataset_dir, out_dir, config=None, fmt='csv', quiet=False):
    config = config or TrainConfig()
    contract, splits = load_all(dataset_dir, fmt=fmt)

    config.in_dim = contract.input_dim
    config.sensors = list(contract.sensors)
    set_seed(config.seed)

    model = ReliabilityMLP.from_config(config)
    train_split, val_split = splits['train'], splits['val']

    def log(msg):
        if not quiet:
            print(msg, flush=True)

    log(f'dataset   {dataset_dir}')
    log(f'  config  {contract.ekf_config}/{contract.variant}  '
        f'in_dim={contract.input_dim}  heads={contract.sensors}')
    for name in ('train', 'val', 'test'):
        s = splits[name]
        coverage = ', '.join(f'{n}={c:.3f}' for n, c
                             in zip(contract.sensors, s.label_coverage()))
        log(f'  {name:<6} {len(s):>6} rows   label coverage: {coverage}')
    log(f'model     {model.num_parameters():,} parameters '
        f'({config.hidden}x{config.depth}, dropout {config.dropout})')

    loader = DataLoader(train_split.dataset(), batch_size=config.batch_size,
                        shuffle=True, drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr,
                                  weight_decay=config.weight_decay)
    scheduler = cosine_warmup(optimizer, config.max_epochs * max(1, len(loader)),
                              config.warmup_frac)

    best = {'val_loss': float('inf'), 'epoch': -1, 'state': None}
    history, since_improved = [], 0
    started = time.time()

    for epoch in range(config.max_epochs):
        model.train()
        total, batches = 0.0, 0
        for x, y, mask in loader:
            optimizer.zero_grad()
            loss = masked_huber(model(x), y, mask, delta=config.huber_delta)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()
            batches += 1

        train_loss = total / max(1, batches)
        val_loss, val_per_head = evaluate_split(model, val_split,
                                                config.huber_delta)
        history.append({'epoch': epoch, 'train_loss': train_loss,
                        'val_loss': val_loss, 'val_per_head': val_per_head,
                        'lr': scheduler.get_last_lr()[0]})

        if val_loss < best['val_loss'] - 1e-9:
            best = {
                'val_loss': val_loss, 'epoch': epoch,
                # Detached CPU copy: keeping references to live parameters
                # would make "best" track the current weights.
                'state': {k: v.detach().clone()
                          for k, v in model.state_dict().items()},
            }
            since_improved = 0
        else:
            since_improved += 1

        if epoch % 10 == 0 or since_improved >= config.patience:
            log(f'  epoch {epoch:>4}  train {train_loss:.5f}  '
                f'val {val_loss:.5f}  best {best["val_loss"]:.5f} '
                f'@{best["epoch"]}')
        if since_improved >= config.patience:
            log(f'early stop at epoch {epoch} — no val improvement in '
                f'{config.patience} epochs (§4.3)')
            break

    if best['state'] is not None:
        model.load_state_dict(best['state'])
    elapsed = time.time() - started

    os.makedirs(out_dir, exist_ok=True)
    torch.save({
        'state_dict': model.state_dict(),
        'in_dim': config.in_dim,
        'sensors': config.sensors,
        'config': config.to_dict(),
        'feature_columns': contract.feature_columns,
        'label_columns': contract.label_columns,
        'mask_columns': contract.mask_columns,
        'best_epoch': best['epoch'],
        'best_val_loss': best['val_loss'],
    }, os.path.join(out_dir, 'checkpoint.pt'))

    with open(os.path.join(out_dir, 'train_config.json'), 'w') as f:
        json.dump({
            'config': config.to_dict(),
            'dataset_dir': os.path.abspath(dataset_dir),
            'ekf_config': contract.ekf_config,
            'variant': contract.variant,
            'run_config': contract.run_config,
            'split_rows': {k: len(v) for k, v in splits.items()},
            'best_epoch': best['epoch'],
            'best_val_loss': best['val_loss'],
            'epochs_run': len(history),
            'elapsed_sec': elapsed,
            'history': history,
        }, f, indent=2)

    # §2.5 — the transform must travel with the weights.
    shutil.copy(os.path.join(dataset_dir, 'standardization.json'),
                os.path.join(out_dir, 'standardization.json'))
    with open(os.path.join(out_dir, 'columns.json'), 'w') as f:
        json.dump({
            'feature_columns': contract.feature_columns,
            'label_columns': contract.label_columns,
            'mask_columns': contract.mask_columns,
            'sensors': contract.sensors,
            'input_dim': contract.input_dim,
        }, f, indent=2)

    log(f'best val loss {best["val_loss"]:.5f} at epoch {best["epoch"]} '
        f'({elapsed:.1f}s, {len(history)} epochs)')
    log(f'wrote {out_dir}/: checkpoint.pt, train_config.json, '
        f'standardization.json, columns.json')
    return model, contract, history


def build_parser():
    p = argparse.ArgumentParser(
        description='Train the reliability MLP baseline (T8).')
    p.add_argument('--dataset', required=True,
                   help='assembled dataset dir from `assemble_dataset`')
    p.add_argument('--out', required=True, help='output dir for the checkpoint')
    p.add_argument('--format', default='csv', choices=('csv', 'parquet'))
    defaults = TrainConfig()
    p.add_argument('--hidden', type=int, default=defaults.hidden)
    p.add_argument('--depth', type=int, default=defaults.depth)
    p.add_argument('--dropout', type=float, default=defaults.dropout)
    p.add_argument('--lr', type=float, default=defaults.lr)
    p.add_argument('--weight-decay', type=float, default=defaults.weight_decay)
    p.add_argument('--batch-size', type=int, default=defaults.batch_size)
    p.add_argument('--max-epochs', type=int, default=defaults.max_epochs)
    p.add_argument('--patience', type=int, default=defaults.patience)
    p.add_argument('--huber-delta', type=float, default=defaults.huber_delta)
    p.add_argument('--seed', type=int, default=defaults.seed)
    return p


def main(argv=None):
    check_environment()
    args = build_parser().parse_args(argv)
    config = TrainConfig(
        hidden=args.hidden, depth=args.depth, dropout=args.dropout,
        lr=args.lr, weight_decay=args.weight_decay,
        batch_size=args.batch_size, max_epochs=args.max_epochs,
        patience=args.patience, huber_delta=args.huber_delta, seed=args.seed)
    train(args.dataset, args.out, config=config, fmt=args.format)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
