import os
import logging
import tempfile

import torch
import numpy as np
from tqdm import tqdm

from torch.utils.tensorboard import SummaryWriter
from timm.scheduler import create_scheduler_v2

from utils.engine import Monitor, BaseEngine, NoopSummaryWriter
from utils.dataloader import Dataloader
from trainers import register_function
from trainers.base import Trainer, train_model


class DiffusionEngine(BaseEngine):
    def eval_epoch(self, epoch):
        torch.cuda.empty_cache()
        meters = {}
        self.model.eval()

        bar = tqdm(self.eval_loader) if self.device_rank == 0 else self.eval_loader

        for data in bar:
            data = data.to(self.device)
            with torch.no_grad():
                output = self.model(data)
                batch_size = 1
                self._update_meter(meters, 'val_loss',
                                   output['loss'].detach().item(), batch_size)

                if self.device_rank == 0:
                    current_avg = meters['val_loss'][0] / meters['val_loss'][1]
                    bar.set_description(f"Epoch{epoch:4d} [valid] loss:{current_avg:.6f}")

            del output, data

        return self._sync_meters(meters)


class DiffusionTrainer(Trainer):

    def __init__(self,
                 model, model_save_path=None, device='cpu', ddp=False, rank=-1, config=None,
                 ds=None, task=None, data_dir=None, grad_clip=0.0, grad_props=[], resume_path=None,
                 accumulation_steps=1, **kwargs):

        self.model = model
        self.model_save_path = model_save_path
        self.device = device
        self.ddp = ddp
        self.rank = rank
        self.config = config
        self.ds = ds
        self.task = task
        self.data_dir = data_dir
        self.grad_clip = grad_clip
        self.grad_props = grad_props
        self.resume_path = resume_path
        self.accumulation_steps = accumulation_steps

    def init_engine(self, Engine, **kwargs):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=float(self.config['lr']))

        scheduler, _ = create_scheduler_v2(
            optimizer,
            sched=self.config['lr_sched'],
            num_epochs=self.config['epoch'],
            warmup_epochs=self.config['warmup_epochs'],
            min_lr=float(self.config['min_lr']),
            warmup_lr=float(self.config['warmup_lr'])
        )

        self.monitor = Monitor(mode='min')

        self.engine = Engine(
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
            **kwargs
        )


@register_function('diffusion')
def train_diffusion(*args, **kwargs):
    return train_model(DiffusionTrainer, DiffusionEngine, *args, **kwargs)
