'''
basic functions
'''


import os
import random
import logging

from tqdm import tqdm
import numpy as np
import torch
import torch.nn.functional as F

import torch.distributed as dist

from contextlib import nullcontext
from e3nn.io import CartesianTensor

from utils.dataloader import l2convert, l3convert


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

class Monitor:
    def __init__(
            self, mode='max', delta=0.0, keep_n=3,
            metric_name=None):

        self.mode = mode
        self.best_score = None
        self.delta = delta
        self.val_score = None
        self.keep_n = keep_n
        self.metric_name = metric_name
        self.recent_checkpoints = []

    def __call__(self, epoch_score, model, model_path, optimizer=None, scheduler=None, epoch=None):
        score = float(epoch_score) if self.mode == 'max' else -float(epoch_score)

        if self.best_score is None or score > self.best_score + self.delta:
            self.best_score = score
            self._save_and_cleanup(model, model_path, optimizer, scheduler, epoch)
            return True
        return False

    def _save_and_cleanup(self, model, model_path, optimizer=None, scheduler=None, epoch=None):
        if model_path is None:
            return

        state_dict = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()

        checkpoint = {
            'epoch': epoch,
            'model': state_dict,
            'best_score': self.best_score,
            'monitor_metric': self.metric_name,
            'monitor_mode': self.mode,
        }
        if optimizer is not None:
            checkpoint['optimizer'] = optimizer.state_dict()
        if scheduler is not None:
            checkpoint['scheduler'] = scheduler.state_dict()

        torch.save(checkpoint, model_path)

        self.recent_checkpoints.append(model_path)
        if len(self.recent_checkpoints) > self.keep_n:
            oldest_path = self.recent_checkpoints.pop(0)
            if os.path.exists(oldest_path):
                os.remove(oldest_path)

class BaseEngine:
    def __init__(self, train_loader=None, eval_loader=None, test_loader=None,
                 optimizer=None, scheduler=None,
                 model=None, device='cpu', device_rank=0, ddp=False, task=None, grad_props=[], grad_clip=0, accumulation_steps=1, **kwargs):

        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self.test_loader = test_loader

        self.optimizer = optimizer
        self.scheduler = scheduler

        self.model = model
        self.device = device
        self.device_rank = device_rank
        self.ddp = ddp
        self.task_list = task.split('-') if task else []
        self.grad_props = grad_props
        self.grad_clip = grad_clip
        self.accumulation_steps = accumulation_steps
        self.scheduler_step_per_update = bool(
            kwargs.get('scheduler_step_per_update', False))
        base_model = model.module if hasattr(model, 'module') else model
        requested_amp = bool(getattr(base_model, 'regression_amp', False))
        device_type = torch.device(device).type
        self.use_amp = requested_amp and device_type == 'cuda'
        self.amp_device_type = device_type
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)

    def _autocast_context(self):
        if not self.use_amp:
            return nullcontext()
        return torch.autocast(
            device_type=self.amp_device_type, dtype=torch.float16)

    def train_epoch(self, epoch):
        self.model.train()

        if self.ddp and hasattr(self.train_loader.sampler, 'set_epoch'):
            self.train_loader.sampler.set_epoch(epoch)

        meters = {}
        bar = tqdm(self.train_loader) if self.device_rank == 0 else self.train_loader

        self.optimizer.zero_grad()
        for step, data in enumerate(bar):
            is_accumulating = (step + 1) % self.accumulation_steps != 0

            # Skip DDP gradient sync on intermediate accumulation steps
            sync_context = self.model.no_sync() if (self.ddp and is_accumulating) else nullcontext()
            with sync_context:
                with self._autocast_context():
                    output = self.model(data.to(self.device))
                    raw_loss = output['loss']
                    loss = raw_loss / self.accumulation_steps
                self.scaler.scale(loss).backward()

            batch_size = data.batch.max().item()+1

            is_last_step = (step + 1 == len(self.train_loader))
            if not is_accumulating or is_last_step:
                if self.grad_clip:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if self.scheduler and self.scheduler_step_per_update:
                    self.scheduler.step()
                self.optimizer.zero_grad()

            self._update_meter(meters, 'train_loss', raw_loss.detach().item(), batch_size)
            for task in self.task_list:
                self._update_meter(meters, f'train_{task}_loss', output[f'{task}_loss'].detach().item(), batch_size)

            if self.device_rank == 0:
                cur_loss = meters['train_loss'][0] / meters['train_loss'][1]
                bar.set_description(f"Epoch{epoch:4d} [Train] loss:{cur_loss:.6f}")

        if self.scheduler and not self.scheduler_step_per_update:
            self.scheduler.step(epoch)

        return self._sync_meters(meters)


    def eval_epoch(self, epoch):
        torch.cuda.empty_cache()
        meters = {}
        self.model.eval()

        bar = tqdm(self.eval_loader) if self.device_rank == 0 else self.eval_loader
        fwd_ctx = torch.enable_grad() if self.grad_props else torch.no_grad()

        for data in bar:
            data = data.to(self.device)

            with fwd_ctx, self._autocast_context():
                output = self.model(data)

            with torch.no_grad():
                batch_size = data.batch.max().item() + 1

                self._update_meter(meters, 'val_loss',
                                output['loss'].detach().item(), batch_size)

                for task in self.task_list:
                    target = data[task]
                    pred = output[task].detach()

                    # Prefer irreps target when shapes already match (direct irreps loss)
                    if f'{task}_irreps' in data:
                        if pred.shape == data[f'{task}_irreps'].shape:
                            target = data[f'{task}_irreps']

                    # Align packed Cartesian labels to model output layout.
                    # e.g. polar: LMDB (B, 6) vs head (B, 3, 3); depolar: (N, 3, 6) vs (N, 3, 3, 3).
                    # Without this, the first validation step raises a shape mismatch in F.l1_loss.
                    if pred.shape != target.shape and target.shape[-1] == 6:
                        if target.dim() == 2 and pred.shape[-2:] == (3, 3):
                            target = l2convert(target)
                        elif target.dim() == 3 and pred.shape[-3:] == (3, 3, 3):
                            target = l3convert(target)

                    mae = F.l1_loss(pred, target).item()
                    self._update_meter(meters, f'val_{task}_mae', mae, batch_size)
                    self._update_meter(meters, f'val_{task}_loss',
                                    output[f'{task}_loss'].detach().item(), batch_size)

                if self.device_rank == 0:
                    current_avg = meters['val_loss'][0] / meters['val_loss'][1]
                    bar.set_description(f"Epoch{epoch:4d} [valid] loss:{current_avg:.6f}")

            del output, data

        return self._sync_meters(meters)

    def _update_meter(self, meters, key, value, n):
        if key not in meters:
            meters[key] = [torch.tensor(0.0, device=self.device), torch.tensor(0.0, device=self.device)]
        meters[key][0] += value * n
        meters[key][1] += n

    def _sync_meters(self, meters):
        results = {}
        for key, (val_sum, count) in meters.items():
            if self.ddp:
                dist.all_reduce(val_sum, op=dist.ReduceOp.SUM)
                dist.all_reduce(count, op=dist.ReduceOp.SUM)

            # Some evaluation metrics intentionally reject degenerate samples
            # (for example an all-zero spectrum).  Preserve a deterministic
            # monitor value instead of returning NaN or omitting the key when
            # every rank has zero valid samples.
            avg = (val_sum / count).item() if count.item() > 0 else 0.0
            results[key] = avg

        if self.device_rank == 0:
            # Logging
            log_str = ", ".join([f"{k}: {v:.6f}" for k, v in results.items()])
            logging.info(f"Summary: {log_str}")

        return results


class NoopSummaryWriter:
    def __init__(self, *args, **kwargs):
        pass
    def add_scalar(self, *args, **kwargs):
        pass
    def close(self):
        pass
