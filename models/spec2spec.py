"""Spec2Spec conditional U-Net adapter (IR only).

Architecture reference: taoshijie111/Spec2SpecAug, commit af5c5bdf.
Independent implementation; see scripts/harmospec/README_spec2spec.md for
input provenance and deliberate HarmoSpec protocol adaptations.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import to_dense_batch

from . import register_model


class GroupNorm1D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(min(32, channels), channels)

    def forward(self, x):
        return self.norm(x)


class ResidualBlock1D_FiLM(nn.Module):
    def __init__(self, in_channels, out_channels, context_dim):
        super().__init__()
        self.norm1 = GroupNorm1D(in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, padding=1)
        self.norm2 = GroupNorm1D(out_channels)
        self.act2 = nn.SiLU()
        self.dropout = nn.Dropout1d(0.0)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, padding=1)
        self.shortcut = (nn.Identity() if in_channels == out_channels else
                         nn.Conv1d(in_channels, out_channels, 1))
        self.emb_proj = nn.Linear(context_dim, 2 * out_channels)

    def forward(self, x, context, atom_mask):
        weights = atom_mask.unsqueeze(-1)
        pooled = (context * weights).sum(1) / weights.sum(1).clamp_min(1)
        scale, shift = self.emb_proj(pooled).chunk(2, dim=-1)
        h = self.conv1(self.act1(self.norm1(x)))
        h = self.norm2(h) * (1 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        return self.shortcut(x) + self.conv2(self.dropout(self.act2(h)))


class CrossAttention1D(nn.Module):
    def __init__(self, channels, context_dim):
        super().__init__()
        self.norm = GroupNorm1D(channels)
        self.to_q = nn.Conv1d(channels, channels, 1)
        self.to_k = nn.Linear(context_dim, channels, bias=False)
        self.to_v = nn.Linear(context_dim, channels, bias=False)
        self.proj = nn.Conv1d(channels, channels, 1)

    def forward(self, x, context, atom_mask):
        q = self.to_q(self.norm(x)).transpose(1, 2)
        scores = q @ self.to_k(context).transpose(1, 2) * x.shape[1] ** -0.5
        scores = scores.masked_fill(~atom_mask[:, None, :], -1e9)
        h = scores.softmax(-1) @ self.to_v(context)
        return x + self.proj(h.transpose(1, 2))


class Downsample1D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.op = nn.Conv1d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Upsample1D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode='nearest'))


class SpectralUNet(nn.Module):
    """Published train.yaml topology, with configurable context width for tests."""
    def __init__(self, base_channels=64, context_dim=1536):
        super().__init__()
        channels = [base_channels * m for m in (1, 1, 2, 2, 4, 4)]
        attention_levels = {0, 1, 3, 5}
        self.input_conv = nn.Conv1d(1, channels[0], 3, padding=1)
        self.enc_blocks = nn.ModuleList()
        current = channels[0]
        for level, width in enumerate(channels):
            blocks = [ResidualBlock1D_FiLM(current, width, context_dim),
                      ResidualBlock1D_FiLM(width, width, context_dim)]
            if level in attention_levels:
                blocks.append(CrossAttention1D(width, context_dim))
            if level < 5:
                blocks.append(Downsample1D(width))
            self.enc_blocks.append(nn.ModuleList(blocks))
            current = width
        self.mid_block = nn.Sequential(
            ResidualBlock1D_FiLM(current, current, context_dim),
            CrossAttention1D(current, context_dim),
            ResidualBlock1D_FiLM(current, current, context_dim))
        self.dec_blocks = nn.ModuleList()
        for level in reversed(range(6)):
            width = channels[level]
            blocks = [Upsample1D(current)] if level < 5 else []
            blocks.extend([ResidualBlock1D_FiLM(current + width, width, context_dim),
                           ResidualBlock1D_FiLM(width, width, context_dim)])
            if level in attention_levels:
                blocks.append(CrossAttention1D(width, context_dim))
            self.dec_blocks.append(nn.ModuleList(blocks))
            current = width
        self.out_norm = GroupNorm1D(current)
        self.out_act = nn.SiLU()
        self.out_convs = nn.ModuleList([
            nn.Conv1d(current, current // 2, 3, padding=1),
            nn.Conv1d(current // 2, 1, 3, padding=1)])

    def forward(self, spectrum, context, atom_mask):
        h = self.input_conv(spectrum.unsqueeze(1))
        skips = []
        for blocks in self.enc_blocks:
            for block in blocks:
                if isinstance(block, Downsample1D):
                    skips.append(h)
                    h = block(h)
                else:
                    h = block(h, context, atom_mask)
            if not isinstance(blocks[-1], Downsample1D):
                skips.append(h)
        for block in self.mid_block:
            h = block(h, context, atom_mask)
        for blocks in self.dec_blocks:
            offset = int(isinstance(blocks[0], Upsample1D))
            if offset:
                h = blocks[0](h)
            skip = skips.pop()
            h = torch.cat([F.pad(h, (0, skip.shape[-1] - h.shape[-1])), skip], dim=1)
            for block in blocks[offset:]:
                h = block(h, context, atom_mask)
        h = self.out_act(self.out_norm(h))
        return self.out_convs[1](F.silu(self.out_convs[0](h))).squeeze(1)


def masked_sid(prediction, target, mask):
    """Native trapezoidal-area SID, restricted to observed HarmoSpec bins."""
    valid = mask.bool() & torch.isfinite(target)
    active = (valid.sum(-1) >= 2) & (torch.where(valid, target, 0).sum(-1) > 0)
    if not active.any():
        return prediction.sum() * 0
    p = torch.where(valid, prediction.clamp_min(1e-8), 0)
    q = torch.where(valid, target.nan_to_num().clamp_min(1e-8), 0)
    p = p / (torch.trapezoid(p, dim=-1)[:, None] + 1e-7)
    q = q / (torch.trapezoid(q, dim=-1)[:, None] + 1e-7)
    loss = (p - q) * (p.clamp_min(1e-30).log() - q.clamp_min(1e-30).log())
    return loss.sum(-1)[active].mean()


class Spec2Spec(nn.Module):
    def __init__(self, task='exp_ir', base_channels=64, context_dim=1536, **kwargs):
        super().__init__()
        tasks = task.split('-') if isinstance(task, str) else list(task)
        if tasks != ['exp_ir']:
            raise ValueError('Spec2Spec is IR-only; use --task exp_ir')
        self.register_buffer('spec2spec_version', torch.tensor(1))
        self.register_buffer('spec2spec_config', torch.tensor([base_channels, context_dim]))
        self.network = SpectralUNet(base_channels, context_dim)
        self.regression_optimizer = 'adamw'
        self.regression_weight_decay = 1e-6
        self.regression_early_stopping_patience = 15

    def forward(self, data, return_loss=True):
        if 'spec2spec_embedding' not in data:
            raise ValueError('Missing atomic embeddings: run prepare_spec2spec.py first')
        counts = data['spec2spec_num_atoms'].reshape(-1).long()
        embedding = data['spec2spec_embedding']
        atom_batch = torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts)
        context, atom_mask = to_dense_batch(embedding, atom_batch, batch_size=len(counts))
        spectrum = data['ir'].reshape(len(counts), -1).nan_to_num()
        spectrum = spectrum / spectrum.abs().sum(-1, keepdim=True).clamp_min(1e-12)
        raw = self.network(spectrum, context, atom_mask)
        active = data['modality'].reshape(-1) == 0
        prediction = raw.clamp_min(0).masked_fill(~active[:, None], float('nan'))
        output = {'hidden_states': prediction, 'exp_ir': prediction}
        if return_loss and 'exp_ir' in data:
            target = data['exp_ir'].reshape_as(raw)
            mask = data.get('mask', torch.ones_like(target, dtype=torch.bool)).reshape_as(raw).bool()
            target = target / torch.where(mask & torch.isfinite(target), target.abs(), 0).sum(-1, keepdim=True).clamp_min(1e-12)
            loss = masked_sid(raw, target, mask & active[:, None])
            output.update(loss=loss, exp_ir_loss=loss)
        return output


@register_model
def spec2spec(**kwargs):
    return Spec2Spec(**kwargs)
