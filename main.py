#!/usr/bin/env python3
"""HARMONY training and evaluation entry point."""

import uuid
import os
import time
import json
import torch
import logging
import argparse
import yaml

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from utils.engine import seed_everything
from utils.engine import NoopSummaryWriter

import models
import trainers
import warnings


warnings.simplefilter("ignore", FutureWarning)

def get_args_parser():
    parser = argparse.ArgumentParser('Harmony', add_help=True)

    # ==================== Basic Parameters ====================
    parser.add_argument('--model', default='harmonet_graph_crossattn_all_heavy_nodes',
                        help="Name of the network architecture")
    parser.add_argument('--launch', default='regression',
                        help="Training launch config (selects loss combination and training strategy)")
    parser.add_argument('--ds', default='harmospec-v2',
                        help="Dataset name")
    parser.add_argument('--task', default='exp_ir-exp_raman',
                        help="Prediction task on the selected dataset")
    parser.add_argument('--grad-props', default=None, nargs='?', const=None,
                        help="Properties to be predicted via gradient computation")
    # ==================== Run Mode ====================
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument('--train', action='store_true',
                            help="start train")
    mode_group.add_argument('--test', action='store_true',
                            help="start test")
    mode_group.add_argument('--debug', action='store_true',
                            help="start debug")

    # ==================== Device & Distributed Training ====================
    parser.add_argument('--device', default='cuda:0',
                        help="GPU device to run on")
    parser.add_argument('--base-model-path',
                        default='',
                        help="Path to the pretrained base model (for fine-tuning)")
    parser.add_argument('--base-model-strict', action='store_true',
                        help="Require all pretrained model weights to match")
    parser.add_argument('--seed', default=624, type=int,
                        help="Random seed for reproducibility")
    parser.add_argument('-ddp', '--ddp', action='store_true', default=False,
                        help="Enable DistributedDataParallel (DDP) training")

    # ==================== Training Strategy ====================
    parser.add_argument('--batch-size', type=int,
                        help="Batch size for training")
    parser.add_argument('--epoch', type=int,
                        help="Total number of training epochs")
    parser.add_argument('--lr', type=float,
                        help="Initial learning rate")
    parser.add_argument('--config', default=None, type=str,
                        help="Path to the hyper-parameter config file")
    parser.add_argument('--grad-clip', type=float, default=1.0,
                        help="Maximum norm for gradient clipping")
    parser.add_argument('--lossfn', type=str, default='smoothl1',
                        help="Loss function used for training")
    parser.add_argument('--accumulation-steps', type=int, default=1,
                        help="Number of steps for gradient accumulation")

    # ==================== Checkpoint & Loss ====================
    parser.add_argument('--resume', action='store_true', default=False,
                        help="Resume training from latest.pth (auto-detected or via --resume-path)")
    parser.add_argument('--resume-path', default='', type=str,
                        help="Explicit checkpoint path for resuming (implies --resume)")
    parser.add_argument('--loss-weights', type=json.loads, default='{"energy": 1.0, "forces": 100.0}',
                        help='Per-term loss weights as a JSON string, e.g. \'{"energy":1.0, "forces":15.0}\'')
    parser.add_argument('--find-unused-parameters', action='store_true', default=False,
                        help="Set find_unused_parameters=True in DDP (useful when some params receive no gradient)")

    args = parser.parse_args()
    return args


def init_logs(args, local_rank, ts, random_id):
    if args.debug:
        return

    os.makedirs(f'logs/{args.ds}/{args.task}/{args.model}', exist_ok=True)

    if local_rank == 0:
        logging.basicConfig(
            filename=f'logs/{args.ds}/{args.task}/{args.model}/{ts}-{random_id}.log',
            format='%(levelname)s:%(message)s',
            level=logging.INFO
            )

        logging.info({k: v for k, v in args.__dict__.items() if v})
        print(f'logging save path: ./logs/{args.ds}/{args.task}/{args.model}/{ts}-{random_id}.log')


def init_device(args):
    if args.ddp:
        local_rank = int(os.environ["LOCAL_RANK"])
        return torch.device("cuda", local_rank)
    return args.device


def init_model(args, device, local_rank, ts, random_id):

    if args.train and not args.debug:
        if local_rank == 0:
            os.makedirs(f"checkpoints/{args.ds}/{args.task}/{args.model}/{ts}-{random_id}", exist_ok=True)

    with open('config.yaml', "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    defaults = config.pop('defaults')
    task_config = config[args.launch] if args.config is None else config[args.config]
    params = defaults.copy()
    params.update(task_config)

    if args.batch_size:
        params['batch_size'] = args.batch_size
    if args.epoch:
        params['epoch'] = args.epoch
    if args.lr:
        params["lr"] = args.lr
    if args.debug:
        params['epoch'] = 1

    model = models.build_model(
        args.model,
        task=args.task,
        loss_weights=args.loss_weights,
        grad_props=args.grad_props,
        lossfn=args.lossfn,
    )

    if 'cuda' in args.device and not args.ddp:
        model = model.to(device)

    base_model_path = args.base_model_path
    if base_model_path:
        from utils.checkpoints import load_weights
        ckpt = load_weights(base_model_path, device="cpu")
        if not isinstance(ckpt, dict):
            raise TypeError(f'No model state dict in {base_model_path}')
        ckpt = {k.removeprefix('module.'): v for k, v in ckpt.items()}
        if args.model == 'harmonet_graph_crossattn_all_heavy_nodes_no_metadata_seam':
            # Keep the target variant ID so evaluation reconstructs the ablated model.
            if int(ckpt.get('harmonet_variant_code', -1)) == 31:
                excluded = ('metadata_encoder.categorical.', 'metadata_encoder.continuous.')
                ckpt = {k: v for k, v in ckpt.items() if not k.startswith(excluded)}
                ckpt['harmonet_variant_code'] = model.harmonet_variant_code.detach().cpu()
        matched = set(ckpt) & set(model.state_dict())
        if not matched:
            raise ValueError(f'No pretrained model weights matched {args.model}')
        result = model.load_state_dict(ckpt, strict=args.base_model_strict)
        if local_rank == 0:
            print(
                f'[base model] loaded {len(matched)} tensors from {base_model_path}; '
                f'missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)}'
            )

    if args.ddp:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(rank % torch.cuda.device_count())
        dist.init_process_group(backend="nccl")
        ddp_device = torch.device("cuda", local_rank)

        print(f"[init] == local rank: {local_rank}, global rank: {rank} ==")
        if torch.multiprocessing.get_start_method(allow_none=True) is None:
            torch.multiprocessing.set_start_method('spawn')
        model = model.to(ddp_device)
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=args.find_unused_parameters)

    return model, params


if __name__ == "__main__":

    args = get_args_parser()
    device = init_device(args)
    local_rank = 0 if not args.ddp else int(os.environ["LOCAL_RANK"])

    seed_everything(args.seed)

    if args.grad_props:
        task_set = set(args.task.split('-'))
        for gp in args.grad_props.split('-'):
            assert gp in task_set, (
                f"grad-props element '{gp}' must also be present in --task '{args.task}'. "
                f"Available tasks: {sorted(task_set)}"
            )

    ts = time.strftime('%Y-%m-%d-%H-%M', time.localtime())
    random_id = uuid.uuid4().hex[:6]

    model_save_path = f"checkpoints/{args.ds}/{args.task}/{args.model}/{ts}-{random_id}"

    if args.debug:
        model_save_path = None

    # ── Resume: find latest.pth  ──────────────────────────
    do_resume = args.resume or bool(args.resume_path)

    if do_resume and not args.debug:
        if not args.resume_path:
            # Auto-detect: find the most recent latest.pth (rank 0 only)
            if local_rank == 0:
                ckpt_base = f"checkpoints/{args.ds}/{args.task}/{args.model}"
                if os.path.isdir(ckpt_base):
                    candidates = []
                    for entry in os.listdir(ckpt_base):
                        lp = os.path.join(ckpt_base, entry, "latest.pth")
                        if os.path.isfile(lp):
                            candidates.append((os.path.getmtime(lp), lp))
                    if candidates:
                        args.resume_path = max(candidates, key=lambda x: x[0])[1]

        if args.resume_path and os.path.isfile(args.resume_path):
            # Extract old ts-random_id from path: .../model/{ts}-{id}/latest.pth
            old_dirname = os.path.basename(os.path.dirname(args.resume_path))
            ts, random_id = old_dirname.rsplit('-', 1)
            model_save_path = os.path.dirname(args.resume_path)

            if local_rank == 0:
                print(f"[resume] checkpoint: {args.resume_path}")
                print(f"[resume] save path:  {model_save_path}")
        else:
            if local_rank == 0:
                print(f"[resume] No checkpoint found, training from scratch")

    model, params = init_model(args, device, local_rank, ts, random_id)
    init_logs(args, local_rank, ts, random_id)
    logging.info({k: v for k, v in params.items()})

    if args.train or args.debug:
        trainers.launch_training(
            args.launch,
            model=model,
            ds=args.ds,
            task=args.task,
            data_dir='datasets',
            model_save_path=model_save_path,
            device=device,
            ddp=args.ddp,
            rank=local_rank,
            config=params,
            grad_clip=args.grad_clip,
            grad_props=args.grad_props,
            resume_path=args.resume_path,
            accumulation_steps=args.accumulation_steps,
        )
