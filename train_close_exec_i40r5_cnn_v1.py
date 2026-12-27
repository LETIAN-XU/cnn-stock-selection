#!/usr/bin/env python3
"""Train the point-in-time HS300 I40 CNN on next-close execution labels.

This script intentionally has no legacy output paths or date guards.  Its input
manifest, image root, split names and output folder are supplied explicitly.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
import numpy as np

def image_tensor(image):
    return torch.from_numpy(np.array(image, dtype=np.float32)).permute(2,0,1) / 127.5 - 1


class ChartSet(Dataset):
    def __init__(self, frame: pd.DataFrame, images_root: Path, label_column: str, image_suffix: str):
        self.frame = frame.reset_index(drop=True)
        self.images_root, self.label_column, self.image_suffix = images_root, label_column, image_suffix
        self.transform = image_tensor

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        day = pd.Timestamp(row.signal_date)
        path = self.images_root / row.ts_code / f'{day:%Y}' / f'{row.ts_code.replace(".", "_")}_{day:%Y%m%d}_{self.image_suffix}.png'
        with Image.open(path) as image:
            return self.transform(image.convert('RGB')), int(row[self.label_column])


class RankChartSet(ChartSet):
    def __getitem__(self, index):
        row = self.frame.iloc[index]
        day = pd.Timestamp(row.signal_date)
        path = self.images_root / row.ts_code / f'{day:%Y}' / f'{row.ts_code.replace(".", "_")}_{day:%Y%m%d}_{self.image_suffix}.png'
        with Image.open(path) as image:
            return self.transform(image.convert('RGB')), torch.tensor(float(row['rank_target']), dtype=torch.float32)


class MPSCompatibleAdaptiveAvgPool2d(nn.AdaptiveAvgPool2d):
    """Match PyTorch adaptive bins using differentiable on-device means on MPS."""
    def forward(self, x):
        oh, ow = self.output_size
        h, w = x.shape[-2:]
        if x.device.type != 'mps' or (h % oh == 0 and w % ow == 0):
            return super().forward(x)
        rows = []
        for i in range(oh):
            top, bottom = i*h//oh, ((i+1)*h+oh-1)//oh
            cells = []
            for j in range(ow):
                left, right = j*w//ow, ((j+1)*w+ow-1)//ow
                cells.append(x[..., top:bottom, left:right].mean(dim=(-2,-1), keepdim=True))
            rows.append(torch.cat(cells, dim=-1))
        return torch.cat(rows, dim=-2)


class I40CNN(nn.Module):
    def __init__(self, classes: int, batchnorm: bool, dropout1: float, dropout2: float, pool_size: int = 10):
        super().__init__()
        def block(ch_in, ch_out):
            layers = [nn.Conv2d(ch_in, ch_out, 3, padding=1)]
            if batchnorm:
                layers.append(nn.BatchNorm2d(ch_out))
            return nn.Sequential(*layers, nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(
            block(3, 64), block(64, 128), block(128, 256), block(256, 512),
            MPSCompatibleAdaptiveAvgPool2d((pool_size, pool_size)),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout1), nn.Linear(512 * pool_size * pool_size, 512), nn.ReLU(inplace=True),
            nn.Dropout(dropout2), nn.Linear(512, classes),
        )
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.head(self.features(x))


def evaluate(model, loader, loss_fn, device):
    model.eval(); total = correct = 0; total_loss = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total_loss += float(loss_fn(logits, y).detach()) * len(y)
            correct += int((logits.argmax(1) == y).sum())
            total += len(y)
    return {'validation_loss': total_loss / total, 'validation_accuracy': correct / total}


def evaluate_rank(model, loader, loss_fn, device):
    model.eval(); total = 0; total_loss = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            total_loss += float(loss_fn(model(x).squeeze(1), y).detach()) * len(y)
            total += len(y)
    return {'validation_loss': total_loss / total}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--images-root', type=Path, required=True)
    ap.add_argument('--image-suffix', default='I40R5', help='image filename suffix, e.g. I40R5 or I20R5')
    ap.add_argument('--lookback-window', type=int, default=40, help='chart lookback window recorded in experiment metadata')
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--label-column', default='label_variant')
    ap.add_argument('--target-mode', choices=['classification', 'rank_percentile'], default='classification')
    ap.add_argument('--train-split', default='train')
    ap.add_argument('--validation-split', default='confirmation')
    ap.add_argument('--classes', type=int, default=3)
    ap.add_argument('--class-weights', type=float, nargs='+', default=None)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--scheduler', choices=['plateau', 'warmup_cosine', 'warmup_cosine_step'], default='plateau')
    ap.add_argument('--warmup-epochs', type=int, default=2, help='warmup epochs for warmup_cosine')
    ap.add_argument('--warmup-steps', type=int, default=0, help='warmup optimizer steps for warmup_cosine_step')
    ap.add_argument('--warmup-start-lr', type=float, default=1e-4)
    ap.add_argument('--min-lr', type=float, default=1e-5, help='final LR for warmup_cosine')
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--label-smoothing', type=float, default=.03)
    ap.add_argument('--batchnorm', action='store_true')
    ap.add_argument('--pool-size', type=int, choices=[2,3,5,10], default=10)
    ap.add_argument('--optimizer', choices=['adam', 'adamw'], default='adam')
    ap.add_argument('--dropout1', type=float, default=.5)
    ap.add_argument('--dropout2', type=float, default=.25)
    ap.add_argument('--seed', type=int, default=20260921)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--resume', action='store_true', help='resume from output-dir/checkpoint_last.pt')
    args = ap.parse_args()
    if args.output_dir.exists() and not args.resume:
        raise FileExistsError(f'output directory already exists: {args.output_dir}')
    if args.class_weights is not None and len(args.class_weights) != args.classes:
        raise ValueError('--class-weights must have one value per class')
    torch.manual_seed(args.seed)
    frame = pd.read_csv(args.manifest, compression='gzip')
    regression = args.target_mode == 'rank_percentile'
    if regression:
        if args.classes != 1 or args.class_weights is not None:
            raise ValueError('rank_percentile requires --classes 1 and no class weights')
        if frame[['ts_code', 'signal_date']].duplicated().any() or not frame.target_return.map(math.isfinite).all():
            raise ValueError('rank targets require unique ticker/date and finite target returns')
        counts = frame.groupby('signal_date').target_return.transform('count')
        # A singleton date has no cross-sectional ordering information; its only rank is 0.5.
        # Keep it to preserve the exact baseline image/date sample.
        ranks = frame.groupby('signal_date').target_return.rank(method='average')
        frame['rank_target'] = (ranks - .5) / counts
    else:
        if args.label_column not in frame:
            raise ValueError(f'missing label column: {args.label_column}')
        labels = set(frame[args.label_column].dropna().astype(int).unique())
        if labels - set(range(args.classes)):
            raise ValueError(f'label values {sorted(labels)} incompatible with {args.classes} classes')
    train = frame.loc[frame.split.eq(args.train_split)].copy()
    valid = frame.loc[frame.split.eq(args.validation_split)].copy()
    if train.empty or valid.empty:
        raise ValueError('train or validation split is empty')
    missing = sum(not (args.images_root / r.ts_code / f'{pd.Timestamp(r.signal_date):%Y}' / f'{r.ts_code.replace(".", "_")}_{pd.Timestamp(r.signal_date):%Y%m%d}_{args.image_suffix}.png').exists() for r in frame.iloc[:min(1000, len(frame))].itertuples())
    if missing:
        raise FileNotFoundError(f'{missing} sampled image paths are missing beneath {args.images_root}')
    plan = {
        'task': f'HS300 I{args.lookback_window} CNN / next-close execution v1', 'manifest': str(args.manifest),
        'images_root': str(args.images_root), 'label_column': args.label_column,
        'target_mode': args.target_mode,
        'rank_target_definition': '(average_rank_within_signal_date - 0.5) / candidate_count' if regression else None,
        'singleton_dates_with_neutral_target': int((counts == 1).groupby(frame.signal_date).any().sum()) if regression else None,
        'image_suffix': args.image_suffix, 'lookback_window': args.lookback_window,
        'train_split': args.train_split, 'validation_split': args.validation_split,
        'train_rows': len(train), 'validation_rows': len(valid), 'classes': args.classes,
        'class_weights': args.class_weights, 'execution_label': 'close(t+6)/close(t+1)-1',
        'architecture': f'Conv(64,128,256,512)+ReLU+MaxPool+AdaptiveAvgPool({args.pool_size},{args.pool_size})+FC(512)+FC(classes)',
        'network_configuration': {'batchnorm': args.batchnorm, 'dropout1': args.dropout1, 'dropout2': args.dropout2, 'pool_size': args.pool_size},
        'optimization': {
            'optimizer': args.optimizer, 'lr': args.lr, 'weight_decay': args.weight_decay,
            'label_smoothing': args.label_smoothing, 'scheduler': args.scheduler,
            'warmup_epochs': args.warmup_epochs, 'warmup_steps': args.warmup_steps,
            'warmup_start_lr': args.warmup_start_lr,
            'min_lr': args.min_lr,
        },
    }
    print(json.dumps(plan, ensure_ascii=False), flush=True)
    if args.dry_run: return
    if not args.resume: args.output_dir.mkdir(parents=True)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    weights = None if args.class_weights is None else torch.tensor(args.class_weights, dtype=torch.float32, device=device)
    loss_fn = nn.MSELoss() if regression else nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
    # Always report ordinary, unweighted CE so regularization trials remain comparable.
    validation_loss_fn = nn.MSELoss() if regression else nn.CrossEntropyLoss()
    dataset_class = RankChartSet if regression else ChartSet
    train_loader = DataLoader(dataset_class(train, args.images_root, args.label_column, args.image_suffix), batch_size=args.batch_size, shuffle=True, num_workers=args.workers, persistent_workers=args.workers > 0)
    valid_loader = DataLoader(dataset_class(valid, args.images_root, args.label_column, args.image_suffix), batch_size=args.batch_size, shuffle=False, num_workers=args.workers, persistent_workers=args.workers > 0)
    model = I40CNN(args.classes, args.batchnorm, args.dropout1, args.dropout2, args.pool_size).to(device)
    optimizer_type = torch.optim.AdamW if args.optimizer == 'adamw' else torch.optim.Adam
    optimizer = optimizer_type(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = None
    if args.scheduler == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=.5, patience=2)

    def set_warmup_cosine_epoch_lr(epoch: int):
        if epoch <= args.warmup_epochs:
            if args.warmup_epochs == 1:
                lr = args.lr
            else:
                progress = (epoch - 1) / (args.warmup_epochs - 1)
                lr = args.warmup_start_lr + (args.lr - args.warmup_start_lr) * progress
        else:
            progress = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
            lr = args.min_lr + (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress)) / 2
        for group in optimizer.param_groups:
            group['lr'] = lr

    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    if args.scheduler == 'warmup_cosine_step' and not 0 < args.warmup_steps < total_steps:
        raise ValueError('--warmup-steps must be positive and smaller than total training steps')

    def set_warmup_cosine_step_lr(step: int):
        if step < args.warmup_steps:
            progress = (step + 1) / args.warmup_steps
            lr = args.warmup_start_lr + (args.lr - args.warmup_start_lr) * progress
        else:
            progress = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps - 1)
            lr = args.min_lr + (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress)) / 2
        for group in optimizer.param_groups:
            group['lr'] = lr

    best_loss, best_acc, stale, history = math.inf, -1.0, 0, []
    global_step = 0; start_epoch = 1
    if args.resume:
        previous = torch.load(args.output_dir / 'checkpoint_last.pt', map_location='cpu', weights_only=False)
        if previous['plan'] != plan: raise ValueError('resume configuration differs from checkpoint plan')
        model.load_state_dict(previous['model'])
        optimizer.load_state_dict(previous['optimizer'])
        best_loss, best_acc, stale = previous['best_loss'], previous['best_acc'], previous['stale']
        history, global_step = previous['history'], previous['global_step']
        start_epoch = previous['epoch'] + 1
        torch.set_rng_state(previous['torch_rng_state'])
        if scheduler is not None: scheduler.load_state_dict(previous['scheduler'])
    for epoch in range(start_epoch, args.epochs + 1):
        if args.scheduler == 'warmup_cosine':
            set_warmup_cosine_epoch_lr(epoch)
        model.train(); seen = 0; train_loss = 0.0
        for x, y in train_loader:
            if args.scheduler == 'warmup_cosine_step':
                set_warmup_cosine_step_lr(global_step)
            x, y = x.to(device), y.to(device); optimizer.zero_grad()
            prediction = model(x)
            loss = loss_fn(prediction.squeeze(1), y) if regression else loss_fn(prediction, y)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            global_step += 1
            seen += len(y); train_loss += float(loss.detach()) * len(y)
        metrics = {'epoch': epoch, 'global_step': global_step, 'train_loss': train_loss / seen, 'learning_rate': optimizer.param_groups[0]['lr']}
        metrics.update((evaluate_rank if regression else evaluate)(model, valid_loader, validation_loss_fn, device)); history.append(metrics)
        if scheduler is not None:
            scheduler.step(metrics['validation_loss'])
        state = {'epoch': epoch, 'model': model.state_dict(), 'metrics': metrics, 'plan': plan}
        if metrics['validation_loss'] < best_loss:
            best_loss, stale = metrics['validation_loss'], 0; torch.save(state, args.output_dir / 'checkpoint_best_val_loss.pt')
        else: stale += 1
        if not regression and metrics['validation_accuracy'] > best_acc:
            best_acc = metrics['validation_accuracy']; torch.save(state, args.output_dir / 'checkpoint_best_val_accuracy.pt')
        torch.save({'epoch':epoch,'plan':plan,'model':model.state_dict(),
            'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict() if scheduler is not None else None,
            'best_loss':best_loss,'best_acc':best_acc,'stale':stale,'history':history,
            'global_step':global_step,'torch_rng_state':torch.get_rng_state()},
            args.output_dir / 'checkpoint_last.pt')
        # Persist after every completed epoch so an interrupted long run still
        # leaves its learning curve available for inspection.
        pd.DataFrame(history).to_csv(args.output_dir / 'history.csv', index=False)
        (args.output_dir / 'run_manifest.json').write_text(json.dumps({
            **plan, 'device': str(device), 'status': 'running',
            'epochs_completed': len(history), 'best_validation_loss': best_loss,
            'best_validation_accuracy': None if regression else best_acc,
        }, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(metrics), flush=True)
        if stale >= args.patience: break
    pd.DataFrame(history).to_csv(args.output_dir / 'history.csv', index=False)
    (args.output_dir / 'run_manifest.json').write_text(json.dumps({
        **plan, 'device': str(device), 'status': 'completed',
        'epochs_completed': len(history), 'best_validation_loss': best_loss,
        'best_validation_accuracy': None if regression else best_acc,
    }, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
