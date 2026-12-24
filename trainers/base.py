import os
import logging
import tempfile
import torch

from torch.utils.tensorboard import SummaryWriter
from timm.scheduler import create_scheduler_v2
from utils.engine import Monitor, BaseEngine, NoopSummaryWriter
from utils.dataloader import Dataloader
from trainers import register_function


def safe_save(ckpt, path):
    """Atomic write: write to temp file, then rename (crash-safe on POSIX)."""
    dir_name = os.path.dirname(path)
    fd, tmp_path = tempfile.mkstemp(dir=dir_name, suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as f:
            torch.save(ckpt, f)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _find_best_checkpoint(model_save_path):
    """Find the latest Monitor-saved checkpoint (highest epoch*.pth) in the checkpoint directory."""
    import glob, re
    if not model_save_path or not os.path.isdir(model_save_path):
        return None
    candidates = glob.glob(os.path.join(model_save_path, 'epoch*.pth'))
    if not candidates:
        return None
    # Sort by epoch number, return the latest
    def _epoch_num(p):
        m = re.search(r'epoch(\d+)\.pth$', p)
        return int(m.group(1)) if m else -1
    candidates.sort(key=_epoch_num)
    return candidates[-1]


def _load_resume_checkpoint(resume_path, model_save_path, model, optimizer, scheduler, monitor, device):
    """
    Load a resume checkpoint with integrity validation and automatic fallback.

    Returns (start_epoch, actual_path), or (0, None) if no resume is needed.
    """
    import logging

    def _validate_and_load(path):
        """Validate checkpoint integrity; returns the checkpoint dict or raises."""
        ckpt = torch.load(path, map_location=device)
        for key in ('model', 'optimizer', 'epoch'):
            if key not in ckpt:
                raise KeyError(f"Checkpoint {path} missing key '{key}'")
        return ckpt

    ckpt = None
    actual_path = None

    # 1) Try loading the specified resume_path
    if resume_path:
        if not os.path.exists(resume_path):
            logging.warning(f"[resume] resume_path not found: {resume_path}")
        else:
            try:
                ckpt = _validate_and_load(resume_path)
                actual_path = resume_path
            except Exception as e:
                logging.warning(f"[resume] Failed to load {resume_path}: {e}")
                ckpt = None

    # 2) Fallback: try latest.pth
    if ckpt is None:
        latest = os.path.join(model_save_path, 'latest.pth') if model_save_path else None
        if latest and os.path.exists(latest):
            try:
                ckpt = _validate_and_load(latest)
                actual_path = latest
                logging.info(f"[resume] Fallback to {latest}")
            except Exception as e:
                logging.warning(f"[resume] latest.pth corrupted: {e}")
                ckpt = None

    # 3) Fallback: best Monitor checkpoint (latest epoch*.pth)
    if ckpt is None:
        best_ckpt = _find_best_checkpoint(model_save_path)
        if best_ckpt:
            try:
                ckpt = _validate_and_load(best_ckpt)
                actual_path = best_ckpt
                logging.info(f"[resume] Fallback to best checkpoint: {best_ckpt}")
            except Exception as e:
                logging.warning(f"[resume] Best checkpoint also failed: {e}")
                ckpt = None

    if ckpt is None:
        logging.warning("[resume] No valid checkpoint found, training from scratch")
        return 0, None

    # Restore model, optimizer, scheduler, and best score
    model_to_load = model.module if hasattr(model, 'module') else model
    model_to_load.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    if scheduler is not None and 'scheduler' in ckpt:
        scheduler.load_state_dict(ckpt['scheduler'])
    monitor.best_score = ckpt.get('best_score', monitor.best_score)

    start_epoch = ckpt['epoch'] + 1
    logging.info(f"[resume] Loaded {actual_path} (epoch={ckpt['epoch']}), start_epoch={start_epoch}")
    return start_epoch, actual_path


def _try_load_ckpt(resume_path, model_save_path, device):
    """Try to load checkpoint from resume_path, fallback to latest.pth, then best.pth."""
    import logging

    def _validate_and_load(path):
        """Validate checkpoint integrity; returns the checkpoint dict or raises."""
        ckpt = torch.load(path, map_location=device)
        for key in ('model', 'optimizer', 'epoch'):
            if key not in ckpt:
                raise KeyError(f"Checkpoint {path} missing key '{key}'")
        return ckpt

    # 1) Try loading the specified resume_path
    if resume_path and os.path.exists(resume_path):
        try:
            ckpt = _validate_and_load(resume_path)
            logging.info(f"[resume] Loaded checkpoint: {resume_path}")
            return ckpt
        except Exception as e:
            logging.warning(f"[resume] Failed to load {resume_path}: {e}")

    # 2) Fallback: try latest.pth
    if model_save_path:
        latest = os.path.join(model_save_path, 'latest.pth')
        if os.path.exists(latest):
            try:
                ckpt = _validate_and_load(latest)
                logging.info(f"[resume] Fallback to latest checkpoint: {latest}")
                return ckpt
            except Exception as e:
                logging.warning(f"[resume] Latest checkpoint failed: {e}")

        # 3) Fallback: try best.pth
        best = os.path.join(model_save_path, 'best.pth')
        if os.path.exists(best):
            try:
                ckpt = _validate_and_load(best)
                logging.info(f"[resume] Fallback to best checkpoint: {best}")
                return ckpt
            except Exception as e:
                logging.warning(f"[resume] Best checkpoint also failed: {e}")

    logging.warning("[resume] No valid checkpoint found")
    return None


class BaseTrainer:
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
        self.monitor_metric = 'val_loss'

    def init_dataset(self):
        if self.model_save_path is not None:
            if self.rank == 0:
                self.writer = SummaryWriter(self.model_save_path.replace('checkpoints', 'runs'))
        else:
            self.writer = NoopSummaryWriter()

        target_keys = self.task.split('-')
        dataloader = Dataloader(
            ds=self.ds,
            data_dir=self.data_dir,
            target_keys=target_keys,
            device=self.device,
            )

        # --batch_size = global total batch size across all GPUs.
        # In DDP, split per GPU: global_bs // world_size.
        # With accumulation, micro-batch = per_gpu_bs // accumulation_steps.
        # Eval uses the same micro-batch to avoid OOM.
        global_bs = self.config["batch_size"]
        if self.ddp:
            import torch.distributed as dist
            world_size = dist.get_world_size()
            per_gpu_bs = max(1, global_bs // world_size)
        else:
            per_gpu_bs = global_bs
        train_micro_bs = max(1, per_gpu_bs // self.accumulation_steps)

        if self.ddp:
            self.train_loader, self.train_sampler = dataloader.generate_dataloader(
                mode='train',
                batch_size=train_micro_bs,
                num_workers=8,
                ddp=self.ddp)
        else:
            self.train_loader = dataloader.generate_dataloader(
                mode='train',
                batch_size=train_micro_bs,
                num_workers=8)

        # Eval uses the same micro-batch as train to avoid OOM
        self.eval_loader = dataloader.generate_dataloader(mode='val', batch_size=train_micro_bs, num_workers=8)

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


        self.monitor = Monitor(mode='min', metric_name='val_loss')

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
            **kwargs
            )

    def train(self):
        '''
        rewrite this method to train model
        '''
        pass


def train_model(Trainer, Engine,
                model=None, ds=None, task=None, data_dir=None,
                model_save_path=None, device='cpu', ddp=False, rank=-1, config=None,
                grad_props=[], grad_clip=0.0, accumulation_steps=1, **kwargs):

    trainer = Trainer(
        model=model,
        model_save_path=model_save_path,
        device=device,
        ddp=ddp,
        rank=rank,
        config=config,
        ds=ds,
        task=task,
        data_dir=data_dir,
        grad_props=grad_props,
        grad_clip=grad_clip,
        accumulation_steps=accumulation_steps,
        **kwargs,
    )

    trainer.init_dataset()
    trainer.init_engine(Engine, **kwargs)
    trainer.train()


class Trainer(BaseTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def train(self):
        is_master = self.engine.device_rank == 0
        total_epochs = self.config['epoch']
        from utils.early_stopping import LossEarlyStopping
        patience = getattr(self, 'early_stopping_patience', 0)
        early_stopping = LossEarlyStopping(patience) if patience else None
        if early_stopping and is_master:
            logging.info('Early stopping: val_loss/min, patience=%d, min_delta=0', patience)

        start_epoch = 0
        if self.resume_path:
            ckpt = _try_load_ckpt(self.resume_path, self.model_save_path, self.device)
            if ckpt is not None:
                model_to_load = self.model.module if hasattr(self.model, 'module') else self.model
                model_to_load.load_state_dict(ckpt['model'])
                self.engine.optimizer.load_state_dict(ckpt['optimizer'])
                if self.engine.scheduler is not None and 'scheduler' in ckpt:
                    self.engine.scheduler.load_state_dict(ckpt['scheduler'])
                if 'scaler' in ckpt:
                    self.engine.scaler.load_state_dict(ckpt['scaler'])
                checkpoint_metric = ckpt.get('monitor_metric', 'val_loss')
                checkpoint_mode = ckpt.get(
                    'monitor_mode', 'min' if checkpoint_metric == 'val_loss' else 'max')
                if (checkpoint_metric == self.monitor_metric
                        and checkpoint_mode == self.monitor.mode):
                    self.monitor.best_score = ckpt.get(
                        'best_score', self.monitor.best_score)
                else:
                    logging.warning(
                        "[resume] Resetting best score because checkpoint "
                        "monitored %s/%s but this run monitors %s/%s",
                        checkpoint_metric, checkpoint_mode,
                        self.monitor_metric, self.monitor.mode)
                start_epoch = ckpt['epoch'] + 1
                if early_stopping and checkpoint_metric == 'val_loss' and checkpoint_mode == 'min':
                    if 'early_stopping' in ckpt:
                        early_stopping.load_state_dict(ckpt['early_stopping'])
                    elif self.monitor.best_score is not None:
                        early_stopping.best = -self.monitor.best_score
                        logging.warning('[resume] No early-stopping state; resetting patience counter')

        last_epoch = start_epoch - 1
        display_best = float('nan')
        if early_stopping and early_stopping.bad_epochs >= patience:
            logging.info('Checkpoint already reached early-stopping patience; no further epochs')
            start_epoch = total_epochs
        for epoch in range(start_epoch, total_epochs):
            last_epoch = epoch
            should_stop = False

            logger_dict = {}
            train_output = self.engine.train_epoch(epoch)
            eval_output = self.engine.eval_epoch(epoch)

            peak_mem = torch.cuda.max_memory_allocated(self.device) / 1024**3
            peak_reserved = torch.cuda.max_memory_reserved(self.device) / 1024**3

            if epoch == 0 and is_master:
                print(f"[Epoch {epoch}] Peak allocated: {peak_mem:.2f} GB | "
                    f"Peak reserved: {peak_reserved:.2f} GB")

            if is_master:
                logger_dict = {**train_output, **eval_output}

                current_lr = self.engine.optimizer.param_groups[0]['lr']
                self.writer.add_scalar('lr', current_lr, epoch)

                for metric, value in logger_dict.items():
                    self.writer.add_scalar(metric, value, epoch)

                save_dir = f"{self.model_save_path}/epoch{epoch}.pth" if self.model_save_path is not None else None
                monitor_value = eval_output[self.monitor_metric]
                is_best = self.monitor(
                    epoch_score=monitor_value,
                    model=self.model,
                    model_path=save_dir,
                    optimizer=self.engine.optimizer,
                    scheduler=self.engine.scheduler,
                    epoch=epoch,
                    )

                best_score = self.monitor.best_score
                display_best = best_score if self.monitor.mode == 'max' else -best_score

                msg = (
                    f"Epoch {epoch:4d} | Val Loss: "
                    f"{eval_output['val_loss']:.6f}")
                if self.monitor_metric != 'val_loss':
                    msg += (
                        f" | {self.monitor_metric}: {monitor_value:.6f}")
                msg += f" | Best {self.monitor_metric}: {display_best:.6f}"
                if is_best:
                    msg += " (Saved Best!)"
                logging.info(msg)
                if early_stopping:
                    should_stop = early_stopping.update(eval_output['val_loss'])
                    logging.info('Early stopping: %d/%d checks without improvement',
                                 early_stopping.bad_epochs, patience)

                latest_ckpt = {
                    'epoch': epoch,
                    'model': (self.model.module if hasattr(self.model, 'module') else self.model).state_dict(),
                    'optimizer': self.engine.optimizer.state_dict(),
                    'best_score': self.monitor.best_score,
                    'monitor_metric': self.monitor_metric,
                    'monitor_mode': self.monitor.mode,
                }
                if self.engine.scheduler is not None:
                    latest_ckpt['scheduler'] = self.engine.scheduler.state_dict()
                if early_stopping:
                    latest_ckpt['early_stopping'] = early_stopping.state_dict()
                if self.engine.use_amp:
                    latest_ckpt['scaler'] = self.engine.scaler.state_dict()

                if self.model_save_path is not None:
                    safe_save(latest_ckpt, f'{self.model_save_path}/latest.pth')

            if self.engine.ddp:
                if early_stopping:
                    stop_flag = torch.tensor(int(should_stop), device=self.device)
                    torch.distributed.broadcast(stop_flag, src=0)
                    should_stop = bool(stop_flag.item())
                torch.distributed.barrier()
            if should_stop:
                if is_master:
                    logging.info('Early stopping at epoch %d; use the best epoch checkpoint for evaluation', epoch)
                break

        if is_master:
            if self.model_save_path is not None:
                final_path = f'{self.model_save_path}/final_epoch_{last_epoch}.pth'
                save_model = self.model.module if hasattr(self.model, 'module') else self.model
                torch.save(save_model.state_dict(), final_path)

            logging.info(f"Training Complete. Best Score: {display_best:.6f}")
            self.writer.close()


@register_function('base')
def train_base_model(*args, **kwargs):
    return train_model(Trainer, BaseEngine, *args, **kwargs)
