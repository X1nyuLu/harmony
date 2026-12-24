"""
regression.py — Trainer for GNN regression tasks (specgnn).

Key differences from base.py:
  - Uses RegressionEngine (no contrastive learning / retrieval logic)
  - Monitor saves checkpoint at maximum evaluation-aligned cosine
  - Logs/monitors loss / MAE / RMSE instead of recall
"""

import logging
import torch
from tqdm import tqdm

from timm.scheduler import create_scheduler_v2

from utils.engine import BaseEngine, Monitor
from trainers.base import Trainer, train_model
from trainers import register_function


class RegressionEngine(BaseEngine):
    """Engine for GNN regression tasks.

    Tracks validation loss and a model-independent spectral cosine metric.
    """

    @staticmethod
    def _select_spectrum_target(data):
        """Select the experimental target for each mixed-modality sample."""
        has_ir = 'exp_ir' in data
        has_raman = 'exp_raman' in data
        if has_ir and has_raman:
            modality = data['modality'].reshape(-1).long()
            return torch.where(
                (modality == 0).view(-1, 1), data['exp_ir'], data['exp_raman'])
        if has_ir:
            return data['exp_ir']
        if has_raman:
            return data['exp_raman']
        return None

    @classmethod
    def _validation_cosine(cls, output, data, eps=1e-12):
        """Return evaluation-aligned mean cosine and valid sample count.

        This mirrors ``regression_eval.py``: negative intensities are clamped,
        spectra are normalized to unit height after subtracting their valid
        minimum, and empty/constant samples are excluded.
        """
        prediction = output.get('hidden_states')
        target = cls._select_spectrum_target(data)
        if prediction is None or target is None or prediction.shape != target.shape:
            return None

        mask = data.get('mask')
        valid = torch.isfinite(prediction) & torch.isfinite(target)
        if mask is not None:
            valid &= mask.reshape_as(target).bool()

        prediction = torch.where(
            valid, prediction.clamp(min=0), torch.zeros_like(prediction))
        target = torch.where(
            valid, target.clamp(min=0), torch.zeros_like(target))

        positive_inf = torch.full_like(prediction, float('inf'))
        pred_min = torch.where(valid, prediction, positive_inf).amin(
            dim=-1, keepdim=True)
        target_min = torch.where(valid, target, positive_inf).amin(
            dim=-1, keepdim=True)
        pred_max = prediction.amax(dim=-1, keepdim=True)
        target_max = target.amax(dim=-1, keepdim=True)
        pred_range = pred_max - pred_min
        target_range = target_max - target_min

        sample_valid = (
            valid.sum(dim=-1) >= 2
        ) & (prediction.sum(dim=-1) > eps) & (
            target.sum(dim=-1) > eps
        ) & (pred_range.squeeze(-1) > eps) & (
            target_range.squeeze(-1) > eps)
        if not sample_valid.any():
            return None

        pred_shape = torch.where(
            valid,
            (prediction - pred_min) / pred_range.clamp(min=eps),
            torch.zeros_like(prediction),
        )
        target_shape = torch.where(
            valid,
            (target - target_min) / target_range.clamp(min=eps),
            torch.zeros_like(target),
        )
        similarity = (pred_shape * target_shape).sum(dim=-1) / (
            pred_shape.square().sum(dim=-1).sqrt()
            * target_shape.square().sum(dim=-1).sqrt()
        ).clamp(min=eps)
        similarity = similarity[sample_valid]
        return similarity.mean(), int(similarity.numel())

    @torch.no_grad()
    def eval_epoch(self, epoch):
        torch.cuda.empty_cache()
        meters = {}
        # Keep the metric key present on every rank even when a model emits an
        # entirely non-positive/constant spectrum early in training.  Such
        # samples are deliberately excluded from the evaluation-aligned
        # cosine, but the checkpoint monitor still needs a defined value.  A
        # zero-count meter is synchronized normally and resolves to 0 only if
        # no rank produced a valid spectrum.
        self._update_meter(meters, 'val_cosine', 0.0, 0)
        self.model.eval()

        bar = tqdm(self.eval_loader) if self.device_rank == 0 else self.eval_loader

        for data in bar:
            data = data.to(self.device)
            with self._autocast_context():
                output = self.model(data)

            batch_size = data.batch.max().item() + 1
            self._update_meter(meters, 'val_loss',
                               output['loss'].detach().item(), batch_size)
            cosine = self._validation_cosine(output, data)
            if cosine is not None:
                val_cosine, valid_samples = cosine
                self._update_meter(
                    meters, 'val_cosine', val_cosine.detach(), valid_samples)

            if self.device_rank == 0:
                current_avg = meters['val_loss'][0] / meters['val_loss'][1]
                bar.set_description(f"Epoch{epoch:4d} [valid] loss:{current_avg:.6f}")

        return self._sync_meters(meters)


class RegressionTrainer(Trainer):
    """Trainer for regression tasks.

    Inherits Trainer.train() for resume, latest.pth, and checkpoint management.
    Only overrides init_engine() to use RegressionEngine + Adam optimizer.
    """

    def init_engine(self, Engine=None, **kwargs):
        lr = float(self.config['lr'])
        model = self.model.module if hasattr(self.model, 'module') else self.model
        optimizer_name = getattr(model, 'regression_optimizer', 'adam').lower()
        weight_decay = float(getattr(
            model, 'regression_weight_decay', self.config.get('weight_decay', 0)))
        if optimizer_name == 'adamw':
            optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name == 'adam':
            optimizer = torch.optim.Adam(
                self.model.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unsupported regression optimizer: {optimizer_name}")

        sched = getattr(model, 'regression_lr_sched',
                        self.config.get('lr_sched', 'constant'))
        if sched == 'cosine':
            scheduler, _ = create_scheduler_v2(
                optimizer,
                sched='cosine',
                num_epochs=self.config['epoch'],
                warmup_epochs=self.config.get('warmup_epochs', 0),
                min_lr=float(self.config.get('min_lr', 1e-5)),
                warmup_lr=float(self.config.get('warmup_lr', 1e-5)),
            )
        elif sched == 'multistep':
            # Step decay: full LR up to the milestone, then a fixed multiplicative
            # drop for the remainder. Conservative alternative to cosine when you
            # know roughly when the model converges and want a stable tail.
            # Note: timm's multistep fires the drop at epoch (milestone-1), so to
            # drop AT epoch 20, pass `decay_milestones=[21]`.
            scheduler, _ = create_scheduler_v2(
                optimizer,
                sched='multistep',
                num_epochs=self.config['epoch'],
                decay_milestones=list(self.config.get('decay_milestones', [21])),
                decay_rate=float(self.config.get('decay_rate', 0.1)),
                min_lr=float(self.config.get('min_lr', 1e-6)),
                warmup_lr=float(self.config.get('warmup_lr', 1e-6)),
                warmup_epochs=self.config.get('warmup_epochs', 0),
            )
        elif sched == 'polynomial':
            # Graphormer-IR uses Fairseq's update-wise polynomial_decay:
            # 56,250 linear warmup updates, then power-1 decay through update
            # 375,000.  Model attributes retain those exact published values.
            warmup_updates = int(getattr(
                model, 'regression_warmup_updates', 56_250))
            total_updates = int(getattr(
                model, 'regression_total_updates', 375_000))
            if not 0 < warmup_updates < total_updates:
                raise ValueError(
                    "Polynomial schedule requires 0 < warmup < total updates")

            def polynomial_factor(update):
                if update <= warmup_updates:
                    return max(1, update) / warmup_updates
                if update >= total_updates:
                    return 0.0
                return ((total_updates - update)
                        / (total_updates - warmup_updates))

            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lr_lambda=polynomial_factor)
        elif sched == 'noam':
            # Chemprop's original schedule is update-wise: linearly warm from
            # init_lr to max_lr, then exponentially decay to final_lr.
            init_lr = float(getattr(
                model, 'regression_initial_lr', lr))
            max_lr = float(getattr(
                model, 'regression_max_lr', init_lr))
            final_lr = float(getattr(
                model, 'regression_final_lr', init_lr))
            warmup_epochs = float(getattr(
                model, 'regression_warmup_epochs', 2.0))
            steps_per_epoch = max(1, len(self.train_loader))
            warmup_steps = max(1, int(warmup_epochs * steps_per_epoch))
            total_steps = max(
                warmup_steps + 1,
                int(self.config['epoch'] * steps_per_epoch))
            decay_steps = total_steps - warmup_steps
            gamma = (final_lr / max_lr) ** (1.0 / decay_steps)
            for group in optimizer.param_groups:
                group['lr'] = init_lr
                group['initial_lr'] = init_lr

            def noam_factor(update):
                if update <= warmup_steps:
                    scheduled = init_lr + (
                        max_lr - init_lr) * update / warmup_steps
                elif update <= total_steps:
                    scheduled = max_lr * gamma ** (update - warmup_steps)
                else:
                    scheduled = final_lr
                return scheduled / init_lr

            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lr_lambda=noam_factor)
        else:
            scheduler = None

        self.monitor_metric = 'val_cosine'
        self.monitor = Monitor(mode='max', metric_name='val_cosine')
        self.early_stopping_patience = int(getattr(model, 'regression_early_stopping_patience', 0))
        if self.early_stopping_patience:
            self.monitor_metric = 'val_loss'
            self.monitor = Monitor(mode='min', metric_name='val_loss', keep_n=1)

        self.engine = RegressionEngine(
            train_loader=self.train_loader,
            eval_loader=self.eval_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            model=self.model,
            device=self.device,
            device_rank=self.rank,
            ddp=self.ddp,
            task=self.task,
            grad_props=self.grad_props,
            grad_clip=self.grad_clip,
            accumulation_steps=self.accumulation_steps,
            scheduler_step_per_update=bool(getattr(
                model, 'regression_scheduler_per_update', False)),
            **kwargs,
        )


@register_function('regression')
def train_regression(*args, **kwargs):
    return train_model(RegressionTrainer, RegressionEngine, *args, **kwargs)
