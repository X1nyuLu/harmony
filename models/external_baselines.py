"""Native adapters for public molecular-spectrum baselines.

These are clean-room PyTorch/PyG implementations of the published model
contracts.  They share HarmoSpec splits and 1024-point targets, but retain each
baseline's implicit-H graph features and native objective.  Published IR-only
factories remain intact; explicitly named joint variants add only a
zero-initialized IR/Raman modality condition.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GINEConv, NNConv, global_add_pool
from torch_geometric.utils import softmax as pyg_softmax
from torch_geometric.utils import to_dense_batch
from torch_scatter import scatter

from . import register_model


def _require(data, fields, model_name):
    missing = [field for field in fields if not hasattr(data, field)]
    if missing:
        raise KeyError(
            f"{model_name} requires offline external-baseline features; "
            f"missing {missing}. Build the derived dataset with "
            "scripts/harmospec/build_external_baselines.py")


def _ir_target(data):
    target = data.exp_ir.reshape(-1, data.exp_ir.shape[-1])
    mask = data.mask.reshape_as(target).bool() & torch.isfinite(target)
    sample_mask = data.modality.reshape(-1).eq(0)
    return target, mask, sample_mask


def _joint_target(data):
    """Select the per-record IR/Raman target using HarmoSpec modality ids."""
    modality = data.modality.reshape(-1).long()
    if not hasattr(data, "exp_ir") or not hasattr(data, "exp_raman"):
        raise KeyError("Joint external baselines require exp_ir and exp_raman")
    target = torch.where(
        modality.eq(0).view(-1, 1), data.exp_ir, data.exp_raman)
    target = target.reshape(-1, target.shape[-1])
    mask = data.mask.reshape_as(target).bool() & torch.isfinite(target)
    sample_mask = torch.ones_like(modality, dtype=torch.bool)
    return target, mask, sample_mask


def _mask_raman_predictions(prediction, data):
    # RegressionEngine sees mixed IR/Raman loaders.  NaNs exclude Raman rows
    # from IR-only validation without changing the per-IR model prediction.
    return prediction.masked_fill(data.modality.reshape(-1, 1).ne(0), float("nan"))


def _cosine_loss(prediction, target, mask, sample_mask, eps=1e-8):
    valid = sample_mask & mask.any(dim=-1)
    if not valid.any():
        return prediction.sum() * 0.0
    prediction = torch.where(mask, prediction.clamp(min=0), torch.zeros_like(prediction))
    target = torch.where(mask, target.clamp(min=0), torch.zeros_like(target))
    prediction = prediction / prediction.sum(dim=-1, keepdim=True).clamp(min=eps)
    target = target / target.sum(dim=-1, keepdim=True).clamp(min=eps)
    cosine = F.cosine_similarity(prediction, target, dim=-1, eps=eps)
    return (1.0 - cosine[valid]).mean()


def _sid_loss(prediction, target, mask, sample_mask, eps=1e-6):
    """Graphormer-IR's symmetric SID, adapted only for masked coverage.

    Its source CSV loader first clips and L1-normalizes each target, whereas
    its criterion clips the model output and normalizes only the prediction.
    HarmoSpec stores peak-normalized spectra, so the target-loader step is
    reproduced here before applying the published ``1000 * SID`` objective.
    """
    valid = sample_mask & mask.any(dim=-1)
    if not valid.any():
        return prediction.sum() * 0.0

    criterion_floor = 1e-7
    prediction = prediction.clamp(min=criterion_floor, max=500.0)
    prediction = torch.where(
        prediction <= eps, torch.full_like(prediction, eps), prediction)
    prediction = prediction / prediction.sum(
        dim=-1, keepdim=True).clamp(min=eps)

    target = torch.where(
        mask, target.clamp(min=criterion_floor, max=500.0),
        torch.zeros_like(target))
    target = target / target.sum(dim=-1, keepdim=True).clamp(min=eps)
    target = torch.where(
        mask & (target <= eps), torch.full_like(target, eps), target)

    sid = torch.where(
        mask,
        prediction * torch.log(prediction / target.clamp(min=eps))
        + target * torch.log(target.clamp(min=eps) / prediction),
        0.0,
    )
    return 1000.0 * sid.sum(dim=-1)[valid].mean()


def _chemprop_sid_loss(prediction, target, mask, sample_mask, eps=1e-8):
    """Chemprop-IR's symmetric SID with its NaN-aware normalization.

    Unlike Graphormer-IR, Chemprop excludes target-NaN bins from the predicted
    normalization sum and does not multiply the final objective by 1000.
    HarmoSpec masks reproduce those NaN bins without mutating model outputs or
    targets in place as the public implementation does.
    """
    valid = sample_mask & mask.any(dim=-1)
    if not valid.any():
        return prediction.sum() * 0.0
    prediction = prediction.clamp(min=eps)
    prediction = torch.where(mask, prediction, torch.zeros_like(prediction))
    prediction = prediction / prediction.sum(
        dim=-1, keepdim=True).clamp(min=eps)
    target = torch.where(
        mask, target.clamp(min=eps), torch.zeros_like(target))
    target = target / target.sum(dim=-1, keepdim=True).clamp(min=eps)
    # Do not evaluate ``0 * log(0)`` outside the coverage mask. Although
    # torch.where hides that branch in the forward pass, its backward can
    # still produce NaN gradients. Unit placeholders leave every selected SID
    # term unchanged and keep the complete autograd graph finite.
    prediction_for_log = torch.where(
        mask, prediction.clamp(min=eps), torch.ones_like(prediction))
    target_for_log = torch.where(
        mask, target.clamp(min=eps), torch.ones_like(target))
    sid = (
        prediction_for_log * torch.log(
            prediction_for_log / target_for_log)
        + target_for_log * torch.log(
            target_for_log / prediction_for_log)
    ) * mask.to(prediction.dtype)
    return sid.sum(dim=-1)[valid].mean()


def _pasgen_loss(prediction, target, mask, sample_mask, eps=1e-10):
    """PASGeN's MSE-minus-Pearson objective with HarmoSpec coverage masks."""
    valid = sample_mask & (mask.sum(dim=-1) >= 2)
    if not valid.any():
        return prediction.sum() * 0.0
    mask_f = mask.to(prediction.dtype)
    count = mask_f.sum(dim=-1).clamp(min=1)
    clean_prediction = torch.where(mask, prediction, torch.zeros_like(prediction))
    clean_target = torch.where(mask, target, torch.zeros_like(target))
    mse = ((clean_prediction - clean_target).square() * mask_f).sum(
        dim=-1) / count
    prediction_mean = clean_prediction.sum(dim=-1, keepdim=True) / count[:, None]
    target_mean = clean_target.sum(dim=-1, keepdim=True) / count[:, None]
    prediction_centered = (clean_prediction - prediction_mean) * mask_f
    target_centered = (clean_target - target_mean) * mask_f
    numerator = (prediction_centered * target_centered).sum(dim=-1)
    denominator = (
        prediction_centered.square().sum(dim=-1).sqrt()
        * target_centered.square().sum(dim=-1).sqrt()
    ).clamp(min=eps)
    pearson = numerator / denominator
    return (mse - pearson)[valid].mean()


def _offset_edges(edges, num_nodes, num_edges):
    parts, node_offset, edge_offset = [], 0, 0
    for nodes, count in zip(num_nodes.tolist(), num_edges.tolist()):
        current = edges[edge_offset:edge_offset + count]
        parts.append(current + node_offset)
        node_offset += nodes
        edge_offset += count
    if not parts or sum(num_edges.tolist()) == 0:
        return edges.new_empty((2, 0))
    return torch.cat(parts, dim=0).t().contiguous()


def _flat_square_to_dense(values, counts, fill=0):
    maximum = int(counts.max().item())
    output = values.new_full((len(counts), maximum, maximum), fill)
    offset = 0
    for batch_index, count in enumerate(counts.tolist()):
        size = count * count
        output[batch_index, :count, :count] = values[offset:offset + size].reshape(count, count)
        offset += size
    return output


class _BiasedSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout):
        super().__init__()
        self.num_heads = num_heads
        self.attention = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True)

    def forward(self, x, pair_bias, padding_mask):
        batch, length, _ = x.shape
        mask = pair_bias.reshape(batch * self.num_heads, length, length)
        key_mask = x.new_zeros(padding_mask.shape).masked_fill(
            padding_mask, float("-inf"))
        return self.attention(
            x, x, x, attn_mask=mask, key_padding_mask=key_mask,
            need_weights=False)[0]


class _MolSpectraLayer(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.2, attention_dropout=0.5):
        super().__init__()
        local_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(),
                                  nn.Linear(d_model, d_model))
        self.local = GINEConv(local_mlp, edge_dim=d_model)
        self.global_attention = _BiasedSelfAttention(d_model, num_heads, attention_dropout)
        # The reference gives every Transformer layer its own projection from
        # the shared d_model-dimensional HDSE/SPD embedding to attention heads.
        self.structure_map_query = nn.Linear(d_model, num_heads)
        self.local_dropout = nn.Dropout(dropout)
        self.attention_dropout = nn.Dropout(dropout)
        self.local_norm = _SafeBatchNorm1d(d_model)
        self.attention_norm = _SafeBatchNorm1d(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model), nn.Dropout(dropout))
        self.ffn_norm = _SafeBatchNorm1d(d_model)

    def forward(self, x, edge_index, edge_attr, batch_index, pair_embedding):
        local = self.local_norm(x + self.local_dropout(
            self.local(x, edge_index, edge_attr)))
        dense, valid_mask = to_dense_batch(x, batch_index)
        pair_bias = self.structure_map_query(pair_embedding).permute(0, 3, 1, 2)
        global_dense = self.global_attention(dense, pair_bias, ~valid_mask)
        global_flat = global_dense[valid_mask]
        global_flat = self.attention_norm(x + self.attention_dropout(global_flat))
        x = local + global_flat
        return self.ffn_norm(x + self.ffn(x))


class _NeimsBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        bottleneck = int(round(width * 0.5))
        self.block = nn.Sequential(
            _SafeBatchNorm1d(width), nn.LeakyReLU(), nn.Dropout(dropout),
            nn.Linear(width, bottleneck), _SafeBatchNorm1d(bottleneck),
            nn.LeakyReLU(), nn.Linear(bottleneck, width))

    def forward(self, x):
        return self.block(x)


class _SafeBatchNorm1d(nn.BatchNorm1d):
    """Use running statistics for a singleton terminal training batch."""

    def forward(self, value):
        if self.training and value.ndim == 2 and value.shape[0] == 1:
            return F.batch_norm(
                value, self.running_mean, self.running_var, self.weight,
                self.bias, False, self.momentum, self.eps)
        return super().forward(value)


class _MolSpectraPairEmbedding(nn.Module):
    """Exact categorical HDSE/SPD embedding contract from MolSpectra."""

    def __init__(self, d_model):
        super().__init__()
        # HDSE has 11 values [0, 10], SPD has 31 values [0, 30].  The
        # reference offsets both fields into one 42-row embedding table.
        self.embedding = nn.Embedding(42, d_model)
        self.projection = nn.Linear(2 * d_model, d_model)

    def forward(self, hdse, spd):
        if torch.any((hdse < 0) | (hdse >= 11)):
            raise ValueError("MolSpectra HDSE values must be in [0, 10]")
        if torch.any((spd < 0) | (spd >= 31)):
            raise ValueError("MolSpectra SPD values must be in [0, 30]")
        pair = torch.stack((hdse, spd + 11), dim=-1)
        embedded = self.embedding(pair).flatten(start_dim=-2)
        return self.projection(embedded)


class MolSpectraIR(nn.Module):
    """MolSpectra IR with late one-hot experimental-condition fusion.

    HarmoSpec's phase, preparation, high-frequency matrix, and low-frequency
    matrix are one-hot encoded independently, concatenated, then appended to
    the pooled molecular representation before the official NEIMS predictor.
    """

    METADATA_FIELDS = {
        # Indices follow MetadataCollater's frozen categorical-field order.
        "sample_phase": (1, 4),
        "preparation": (2, 10),
        "matrix_high": (3, 12),
        "matrix_low": (4, 12),
    }

    def __init__(self, output_size=1024, d_model=320, num_layers=10,
                 num_heads=8, ff_width=1000, dropout=0.4,
                 joint_modalities=False):
        super().__init__()
        if d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        self.node_projection = nn.Linear(62, d_model - 72)
        self.rwse_norm = _SafeBatchNorm1d(20)
        self.rwse_projection = nn.Linear(20, 72)
        self.edge_projection = nn.Linear(21, d_model)
        self.pair_embedding = _MolSpectraPairEmbedding(d_model)
        self.layers = nn.ModuleList([
            _MolSpectraLayer(d_model, num_heads) for _ in range(num_layers)])
        self.joint_modalities = bool(joint_modalities)
        self.modality_embedding = (
            nn.Embedding(2, d_model) if self.joint_modalities else None)
        self.metadata_dim = sum(size for _, size in self.METADATA_FIELDS.values())
        self.predictor_in = nn.Linear(d_model + self.metadata_dim, ff_width)
        self.predictor_blocks = nn.ModuleList([
            _NeimsBlock(ff_width, dropout) for _ in range(4)])
        self.output_layer = nn.Linear(ff_width, output_size)
        self.output_gate = nn.Sequential(nn.Linear(ff_width, output_size), nn.Sigmoid())
        self.num_heads = num_heads
        self.regression_optimizer = "adamw"
        self.regression_weight_decay = 1e-3
        self.regression_lr_sched = "constant"
        version_name = (
            "molspectra_joint_version" if self.joint_modalities
            else "molspectra_ir_version")
        version = 1 if self.joint_modalities else 3
        self.register_buffer(version_name, torch.tensor(version, dtype=torch.long))
        self.register_buffer("molspectra_config", torch.tensor(
            [d_model, num_layers, num_heads, ff_width, output_size], dtype=torch.long))
        if self.modality_embedding is not None:
            nn.init.zeros_(self.modality_embedding.weight)

    def _metadata_one_hot(self, data, reference):
        if not hasattr(data, "metadata_categorical"):
            raise KeyError(
                "MolSpectra-IR requires HarmoSpec metadata_categorical; use "
                "the derived dataset with copied metadata-v2 schema files")
        categorical = data.metadata_categorical.long()
        encoded = []
        for name, (index, size) in self.METADATA_FIELDS.items():
            value = categorical[:, index]
            if torch.any((value < 0) | (value >= size)):
                raise ValueError(
                    f"MolSpectra metadata field {name} exceeds frozen vocab "
                    f"size {size}: max={int(value.max())}")
            encoded.append(F.one_hot(value, num_classes=size).to(reference.dtype))
        return torch.cat(encoded, dim=-1)

    def forward(self, data, return_loss=True):
        fields = (
            "molspectra_x", "molspectra_edges", "molspectra_edge_attr",
            "molspectra_rwse", "molspectra_spd_flat", "molspectra_hdse_flat",
            "molspectra_num_nodes", "molspectra_num_edges",
        )
        _require(data, fields, "MolSpectra-IR")
        counts = data.molspectra_num_nodes.reshape(-1).long()
        edge_counts = data.molspectra_num_edges.reshape(-1).long()
        batch_index = torch.repeat_interleave(
            torch.arange(len(counts), device=counts.device), counts)
        edge_index = _offset_edges(data.molspectra_edges.long(), counts, edge_counts)
        x = torch.cat((
            self.node_projection(data.molspectra_x),
            self.rwse_projection(self.rwse_norm(data.molspectra_rwse)),
        ), dim=-1)
        edge_attr = self.edge_projection(data.molspectra_edge_attr)
        spd = _flat_square_to_dense(data.molspectra_spd_flat.long(), counts, fill=30)
        hdse = _flat_square_to_dense(data.molspectra_hdse_flat.long(), counts, fill=10)
        pair = self.pair_embedding(hdse, spd)
        for layer in self.layers:
            x = layer(x, edge_index, edge_attr, batch_index, pair)
        graph = scatter(x, batch_index, dim=0, dim_size=len(counts), reduce="mean")
        if self.modality_embedding is not None:
            modality = data.modality.reshape(-1).long()
            graph = graph + self.modality_embedding(modality)
        graph = torch.cat((graph, self._metadata_one_hot(data, graph)), dim=-1)
        hidden = self.predictor_in(graph)
        for block in self.predictor_blocks:
            hidden = hidden + block(hidden)
        prediction = F.relu(self.output_layer(hidden) * self.output_gate(hidden))
        prediction = prediction / prediction.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        if self.joint_modalities:
            output = {
                "exp_ir": prediction,
                "exp_raman": prediction,
                "hidden_states": prediction,
            }
        else:
            output = {
                "exp_ir": prediction,
                "hidden_states": _mask_raman_predictions(prediction, data),
            }
        if return_loss:
            target, mask, sample_mask = (
                _joint_target(data) if self.joint_modalities
                else _ir_target(data))
            loss = _cosine_loss(prediction, target, mask, sample_mask)
            output["loss"] = loss
            output["exp_ir_loss"] = loss
            if self.joint_modalities:
                output["exp_raman_loss"] = loss
        return output


class _PASGeNMPNN(nn.Module):
    """The two-layer NNConv molecular encoder released with PASGeN."""

    def __init__(self, node_dim=217, edge_dim=55, hidden_dim=128,
                 output_dim=128):
        super().__init__()
        self.node_projection = nn.Linear(node_dim, hidden_dim)
        edge_network_1 = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim * hidden_dim))
        edge_network_2 = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim * hidden_dim))
        self.conv1 = NNConv(hidden_dim, hidden_dim, edge_network_1)
        self.conv2 = NNConv(hidden_dim, hidden_dim, edge_network_2)
        self.output = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, edge_index, edge_attr, batch_index):
        hidden = self.dropout(F.leaky_relu(self.node_projection(x)))
        hidden = self.dropout(F.leaky_relu(
            self.conv1(hidden, edge_index, edge_attr)))
        atom_embeddings = self.dropout(F.leaky_relu(
            self.conv2(hidden, edge_index, edge_attr)))
        pooled = F.normalize(
            global_add_pool(atom_embeddings, batch_index), p=2, dim=1)
        return self.output(pooled), atom_embeddings


class _PASGeNMultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim=24, head_dim=32, num_heads=4):
        super().__init__()
        self.head_dim = head_dim
        self.num_heads = num_heads
        model_dim = head_dim * num_heads
        self.query = nn.Linear(embedding_dim, model_dim)
        self.key = nn.Linear(embedding_dim, model_dim)
        self.value = nn.Linear(embedding_dim, model_dim)
        self.output = nn.Linear(model_dim, embedding_dim)

    def forward(self, value):
        batch = value.shape[0]
        query = self.query(value).view(
            batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        key = self.key(value).view(
            batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        projected_value = self.value(value).view(
            batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        attention = torch.matmul(query, key.transpose(2, 3)) / math.sqrt(
            self.head_dim)
        attention = F.softmax(attention, dim=3)
        hidden = torch.matmul(attention, projected_value).transpose(
            1, 2).contiguous().view(batch, -1, self.head_dim * self.num_heads)
        return self.output(hidden)


class _PASGeNTransformerBlock(nn.Module):
    def __init__(self, embedding_dim, maximum_length):
        super().__init__()
        position = torch.arange(maximum_length).float().unsqueeze(1)
        divisor = torch.exp(
            torch.arange(0, embedding_dim, 2)
            * -(math.log(10000.0) / embedding_dim))
        encoding = torch.zeros(maximum_length, embedding_dim)
        encoding[:, 0::2] = torch.sin(position * divisor)
        encoding[:, 1::2] = torch.cos(position * divisor)
        self.register_buffer("position_encoding", encoding.unsqueeze(0))
        self.attention = _PASGeNMultiHeadAttention(
            embedding_dim=embedding_dim, head_dim=32, num_heads=4)
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim), nn.LeakyReLU(),
            nn.Linear(embedding_dim, embedding_dim))
        self.dropout = nn.Dropout(0.1)

    def forward(self, value):
        hidden = self.dropout(
            value + self.position_encoding[:, :value.shape[1]])
        hidden = self.dropout(hidden + self.attention(hidden))
        return self.feed_forward(hidden)


class _PASGeNSpectrumDecoder(nn.Module):
    """PASGeN's local-window Transformer decoder on an arbitrary grid."""

    def __init__(self, embedding_dim, output_size, window_size=24):
        super().__init__()
        self.output_size = output_size
        self.window_size = window_size
        # Official code pads six points on each edge, unfolds by one point,
        # then takes every 24th local window.
        unfolded = output_size + 12 - window_size + 1
        self.window_count = (unfolded + window_size - 1) // window_size
        self.energy_embedding = nn.Embedding(output_size, embedding_dim)
        self.transformer = _PASGeNTransformerBlock(
            window_size, self.window_count)
        self.local_predictor = nn.Sequential(
            nn.Linear(window_size + embedding_dim, 512), nn.LeakyReLU(),
            nn.Linear(512, output_size))
        self.local_projection = nn.Linear(self.window_count, 32)
        self.output = nn.Linear(embedding_dim + 32, 1)

    def forward(self, molecular_embedding):
        frequency_ids = torch.arange(
            self.output_size, device=molecular_embedding.device)
        frequency_embedding = self.energy_embedding(frequency_ids).unsqueeze(
            0).expand(len(molecular_embedding), -1, -1)
        repeated = molecular_embedding.unsqueeze(1).expand(
            -1, self.output_size, -1)
        activation = F.leaky_relu(
            (repeated * frequency_embedding).sum(dim=2))
        activation = F.pad(activation, (6, 6))
        windows = activation.unfold(
            dimension=1, size=self.window_size, step=1)
        windows = windows[:, ::self.window_size]
        local = self.transformer(windows)
        local_global = torch.cat((
            local,
            molecular_embedding.unsqueeze(1).expand(-1, local.shape[1], -1),
        ), dim=2)
        pointwise = self.local_predictor(local_global).swapaxes(1, 2)
        pointwise = F.leaky_relu(self.local_projection(
            F.leaky_relu(pointwise)))
        prediction = self.output(torch.cat(
            (pointwise, frequency_embedding), dim=2)).squeeze(2)
        return prediction


class PASGeN(nn.Module):
    """Phase-aware spectrum generator adapted only to HarmoSpec's grid/mask.

    Published PASGeN is IR-only and drops samples without a known phase.  The
    HarmoSpec adapter reserves state 0 for unknown so scaffold splits remain
    unchanged.  The optional joint factory adds a zero-initialized modality
    condition to the published state embedding.
    """

    def __init__(self, output_size=1024, node_dim=217, bond_dim=23,
                 embedding_dim=128, state_dim=32, window_size=24,
                 joint_modalities=False):
        super().__init__()
        self.state_encoder = nn.Embedding(4, state_dim)
        self.joint_modalities = bool(joint_modalities)
        self.modality_embedding = (
            nn.Embedding(2, state_dim) if self.joint_modalities else None)
        self.molecule_encoder = _PASGeNMPNN(
            node_dim=node_dim, edge_dim=bond_dim + state_dim,
            hidden_dim=128, output_dim=embedding_dim)
        self.state_attention = nn.Sequential(
            nn.Linear(128 + state_dim, 32), nn.LeakyReLU(), nn.Linear(32, 1))
        self.spectrum_decoder = _PASGeNSpectrumDecoder(
            2 * embedding_dim, output_size, window_size=window_size)
        self.regression_optimizer = "adamw"
        self.regression_weight_decay = 5e-6
        self.regression_lr_sched = "constant"
        version_name = (
            "pasgen_joint_version" if self.joint_modalities
            else "pasgen_ir_version")
        self.register_buffer(version_name, torch.tensor(1, dtype=torch.long))
        self.register_buffer("pasgen_config", torch.tensor([
            output_size, node_dim, bond_dim, embedding_dim, state_dim,
            window_size], dtype=torch.long))
        if self.modality_embedding is not None:
            nn.init.zeros_(self.modality_embedding.weight)

    @staticmethod
    def _state_ids(data):
        # Metadata-v2: unknown/gas/liquid/solid = 0/1/2/3.  PASGeN uses
        # unknown/solid/liquid/gas = 0/1/2/3.  Preparation recovers the
        # reference parser's film->solid and solution->liquid rules.
        if hasattr(data, "metadata_categorical"):
            phase = data.metadata_categorical[:, 1].long()
            preparation = data.metadata_categorical[:, 2].long()
            state = torch.zeros_like(phase)
            state[phase.eq(1)] = 3
            state[phase.eq(2)] = 2
            state[phase.eq(3)] = 1
            unknown = state.eq(0)
            state[unknown & preparation.eq(2)] = 3  # gas_cell
            state[unknown & preparation.eq(9)] = 2  # solution_cell
            solid_preparation = torch.zeros_like(preparation, dtype=torch.bool)
            for code in (3, 4, 5, 6, 7, 8):
                solid_preparation |= preparation.eq(code)
            state[unknown & solid_preparation] = 1
            return state
        if not hasattr(data, "physical_state"):
            raise KeyError("PASGeN requires phase/state metadata")
        legacy = data.physical_state.reshape(-1).long()
        state = torch.zeros_like(legacy)
        state[legacy.eq(1)] = 3
        state[legacy.eq(2) | legacy.eq(3)] = 2
        state[legacy.eq(4) | legacy.eq(5) | legacy.eq(6)] = 1
        return state

    def forward(self, data, return_loss=True):
        fields = (
            "pasgen_x", "pasgen_edges", "pasgen_edge_attr",
            "pasgen_num_nodes", "pasgen_num_edges",
            "pasgen_feature_version",
        )
        _require(data, fields, "PASGeN")
        if not torch.all(data.pasgen_feature_version.reshape(-1).eq(1)):
            raise RuntimeError(
                "PASGeN requires v1 graph features. Rebuild the derived "
                "dataset with scripts/harmospec/build_external_baselines.py")
        node_counts = data.pasgen_num_nodes.reshape(-1).long()
        edge_counts = data.pasgen_num_edges.reshape(-1).long()
        batch_index = torch.repeat_interleave(
            torch.arange(len(node_counts), device=node_counts.device),
            node_counts)
        edge_index = _offset_edges(
            data.pasgen_edges.long(), node_counts, edge_counts)
        state = self.state_encoder(self._state_ids(data))
        if self.modality_embedding is not None:
            modality = data.modality.reshape(-1).long()
            state = state + self.modality_embedding(modality)
        edge_state = state[batch_index[edge_index[0]]]
        edge_attr = torch.cat((data.pasgen_edge_attr, edge_state), dim=1)
        molecule, atoms = self.molecule_encoder(
            data.pasgen_x, edge_index, edge_attr, batch_index)
        attention = self.state_attention(torch.cat(
            (atoms, state[batch_index]), dim=1))
        attention = pyg_softmax(attention, batch_index)
        phase_conditioned = global_add_pool(
            attention * atoms, batch_index, size=len(node_counts))
        prediction = self.spectrum_decoder(torch.cat(
            (molecule, phase_conditioned), dim=1))
        if self.joint_modalities:
            output = {
                "exp_ir": prediction,
                "exp_raman": prediction,
                "hidden_states": prediction,
            }
        else:
            output = {
                "exp_ir": prediction,
                "hidden_states": _mask_raman_predictions(prediction, data),
            }
        if return_loss:
            target, mask, sample_mask = (
                _joint_target(data) if self.joint_modalities
                else _ir_target(data))
            loss = _pasgen_loss(
                prediction, target, mask, sample_mask)
            output["loss"] = loss
            output["exp_ir_loss"] = loss
            if self.joint_modalities:
                output["exp_raman_loss"] = loss
        return output


class ChempropIR(nn.Module):
    """Chemprop-IR's explicit-H directed message-passing network.

    This is a clean implementation of the public Chemprop-IR graph contract:
    non-backtracking directed-bond messages, mean molecular readout, late
    concatenation of standardized phase/solvent indicators, a molecular FFN,
    and symmetric SID training.  Quantum-spectrum pretraining and model
    ensembling are separate paper-level strategies and are intentionally not
    hidden inside this single-model architecture baseline.
    """

    def __init__(self, output_size=1024, atom_dim=133, bond_dim=14,
                 hidden_size=300, depth=3, dropout=0.0,
                 ffn_hidden_size=None, ffn_num_layers=2,
                 joint_modalities=False):
        super().__init__()
        if depth < 1:
            raise ValueError("Chemprop message-passing depth must be positive")
        if ffn_num_layers < 1:
            raise ValueError("Chemprop FFN must contain at least one layer")
        self.atom_dim = int(atom_dim)
        self.bond_dim = int(bond_dim)
        self.hidden_size = int(hidden_size)
        self.depth = int(depth)
        self.joint_modalities = bool(joint_modalities)
        ffn_hidden_size = int(ffn_hidden_size or hidden_size)

        self.input_projection = nn.Linear(
            self.atom_dim + self.bond_dim, self.hidden_size, bias=False)
        self.message_projection = nn.Linear(
            self.hidden_size, self.hidden_size, bias=False)
        self.atom_projection = nn.Linear(
            self.atom_dim + self.hidden_size, self.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        self.modality_embedding = (
            nn.Embedding(2, self.hidden_size)
            if self.joint_modalities else None)

        first_dim = self.hidden_size + 5
        ffn = [nn.Dropout(dropout)]
        if ffn_num_layers == 1:
            ffn.append(nn.Linear(first_dim, output_size))
        else:
            ffn.append(nn.Linear(first_dim, ffn_hidden_size))
            for _ in range(ffn_num_layers - 2):
                ffn.extend((
                    nn.ReLU(), nn.Dropout(dropout),
                    nn.Linear(ffn_hidden_size, ffn_hidden_size),
                ))
            ffn.extend((
                nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(ffn_hidden_size, output_size),
            ))
        self.ffn = nn.Sequential(*ffn)

        # Native Chemprop optimizer/scheduler defaults.
        self.regression_optimizer = "adam"
        self.regression_weight_decay = 0.0
        self.regression_lr_sched = "noam"
        self.regression_scheduler_per_update = True
        self.regression_initial_lr = 1e-4
        self.regression_max_lr = 1e-3
        self.regression_final_lr = 1e-4
        self.regression_warmup_epochs = 2.0
        version_name = (
            "chemprop_joint_version" if self.joint_modalities
            else "chemprop_ir_version")
        self.register_buffer(version_name, torch.tensor(1, dtype=torch.long))
        self.register_buffer("chemprop_ir_config", torch.tensor([
            output_size, self.atom_dim, self.bond_dim, self.hidden_size,
            self.depth, ffn_hidden_size, ffn_num_layers,
        ], dtype=torch.long))
        self._reset_parameters()
        if self.modality_embedding is not None:
            nn.init.zeros_(self.modality_embedding.weight)

    def _reset_parameters(self):
        # Public Chemprop initializes every matrix with Xavier normal and every
        # vector (including biases) to zero.
        for parameter in self.parameters():
            if parameter.dim() == 1:
                nn.init.zeros_(parameter)
            else:
                nn.init.xavier_normal_(parameter)

    def _encode(self, data):
        fields = (
            "chemprop_x", "chemprop_bond_x", "chemprop_edges",
            "chemprop_reverse", "chemprop_num_nodes", "chemprop_num_edges",
            "chemprop_phase_features", "chemprop_feature_version",
        )
        _require(data, fields, "Chemprop-IR")
        if not torch.all(data.chemprop_feature_version.reshape(-1).eq(1)):
            raise RuntimeError(
                "Chemprop-IR requires v1 directed-bond features. Rebuild the "
                "derived dataset with scripts/harmospec/"
                "build_external_baselines.py")
        node_counts = data.chemprop_num_nodes.reshape(-1).long()
        edge_counts = data.chemprop_num_edges.reshape(-1).long()
        batch_index = torch.repeat_interleave(
            torch.arange(len(node_counts), device=node_counts.device),
            node_counts)
        edge_index = _offset_edges(
            data.chemprop_edges.long(), node_counts, edge_counts)

        # Reverse indices are local to each molecule in the offline contract.
        reverse_parts, edge_offset = [], 0
        for count in edge_counts.tolist():
            reverse_parts.append(
                data.chemprop_reverse[edge_offset:edge_offset + count].long()
                + edge_offset)
            edge_offset += count
        reverse = (torch.cat(reverse_parts) if reverse_parts
                   else data.chemprop_reverse.new_empty((0,), dtype=torch.long))

        directed_input = self.input_projection(data.chemprop_bond_x)
        message = self.activation(directed_input)
        for _ in range(self.depth - 1):
            incoming = scatter(
                message, edge_index[1], dim=0,
                dim_size=data.chemprop_x.shape[0], reduce="sum")
            update = incoming[edge_index[0]] - message[reverse]
            message = self.activation(
                directed_input + self.message_projection(update))
            message = self.dropout(message)

        incoming = scatter(
            message, edge_index[1], dim=0,
            dim_size=data.chemprop_x.shape[0], reduce="sum")
        atom_hidden = self.dropout(self.activation(self.atom_projection(
            torch.cat((data.chemprop_x, incoming), dim=-1))))
        graph = scatter(
            atom_hidden, batch_index, dim=0, dim_size=len(node_counts),
            reduce="mean")
        if self.modality_embedding is not None:
            graph = graph + self.modality_embedding(
                data.modality.reshape(-1).long())
        phase = data.chemprop_phase_features.reshape(len(node_counts), 5)
        return torch.cat((graph, phase.to(graph.dtype)), dim=-1)

    def forward(self, data, return_loss=True):
        prediction = self.ffn(self._encode(data))
        if self.joint_modalities:
            output = {
                "exp_ir": prediction,
                "exp_raman": prediction,
                "hidden_states": prediction,
            }
        else:
            output = {
                "exp_ir": prediction,
                "hidden_states": _mask_raman_predictions(prediction, data),
            }
        if return_loss:
            target, mask, sample_mask = (
                _joint_target(data) if self.joint_modalities
                else _ir_target(data))
            loss = _chemprop_sid_loss(
                prediction, target, mask, sample_mask)
            output["loss"] = loss
            output["exp_ir_loss"] = loss
            if self.joint_modalities:
                output["exp_raman_loss"] = loss
        return output


class _GraphormerLayer(nn.Module):
    def __init__(self, d_model, num_heads, ffn_dim, dropout, attention_dropout,
                 activation_dropout):
        super().__init__()
        self.num_heads = num_heads
        self.attention = nn.MultiheadAttention(
            d_model, num_heads, dropout=attention_dropout, batch_first=True)
        self.attention_norm = nn.LayerNorm(d_model)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation_dropout = nn.Dropout(activation_dropout)
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, d_model)

    def forward(self, x, attention_bias, padding_mask):
        batch, length, _ = x.shape
        bias = attention_bias.reshape(batch * self.num_heads, length, length)
        key_mask = x.new_zeros(padding_mask.shape).masked_fill(
            padding_mask, float("-inf"))
        attended = self.attention(
            x, x, x, attn_mask=bias, key_padding_mask=key_mask,
            need_weights=False)[0]
        x = self.attention_norm(x + self.dropout(attended))
        ffn = self.fc2(self.activation_dropout(F.gelu(self.fc1(x))))
        return self.ffn_norm(x + self.dropout(ffn))


class GraphormerIR(nn.Module):
    """Faithful Graphormer-IR architecture on HarmoSpec's 1024-point grid.

    The only protocol adaptations are the output grid, scaffold split, masked
    spectral coverage, and retaining unknown-phase records.  Feature indexing,
    phase-node edges, Graphormer initialization, model dimensions, SID loss,
    and update-wise optimizer schedule follow the public implementation.
    """

    def __init__(self, output_size=1024, d_model=2100, num_layers=4,
                 num_heads=210, ffn_dim=2100, mlp_layers=3,
                 dropout=0.1, attention_dropout=0.1,
                 activation_dropout=0.1, max_hops=5,
                 joint_modalities=False):
        super().__init__()
        if d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        self.node_projection = nn.Sequential(
            nn.Linear(45, d_model // 2), nn.Dropout(0.05), nn.ReLU(),
            nn.Linear(d_model // 2, d_model), nn.Dropout(0.05), nn.ReLU())
        self.in_degree_embedding = nn.Embedding(512, d_model, padding_idx=0)
        self.out_degree_embedding = nn.Embedding(512, d_model, padding_idx=0)
        self.graph_token = nn.Embedding(1, d_model)
        self.joint_modalities = bool(joint_modalities)
        self.modality_embedding = (
            nn.Embedding(2, d_model) if self.joint_modalities else None)
        self.spatial_embedding = nn.Embedding(512, num_heads, padding_idx=0)
        self.edge_embedding = nn.Embedding(1537, num_heads, padding_idx=0)
        # The official GraphAttnBias allocates 128 hop-specific HxH matrices
        # and slices the first ``multi_hop_max_dist`` at runtime.
        self.edge_hop_mixing = nn.Parameter(torch.empty(128, num_heads, num_heads))
        self.graph_token_distance = nn.Embedding(1, num_heads)
        self.input_layer_norm = nn.LayerNorm(d_model)
        self.input_dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            _GraphormerLayer(
                d_model, num_heads, ffn_dim, dropout,
                attention_dropout, activation_dropout)
            for _ in range(num_layers)])
        self.output_layers = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(mlp_layers - 1)])
        self.output_layer = nn.Linear(d_model, output_size)
        self.num_heads = num_heads
        self.max_hops = max_hops
        self.regression_optimizer = "adam"
        self.regression_weight_decay = 1e-2
        self.regression_lr_sched = "polynomial"
        self.regression_scheduler_per_update = True
        self.regression_warmup_updates = 56_250
        self.regression_total_updates = 375_000
        self.regression_amp = True
        version_name = (
            "graphormer_joint_version" if self.joint_modalities
            else "graphormer_ir_version")
        version = 1 if self.joint_modalities else 2
        self.register_buffer(version_name, torch.tensor(version, dtype=torch.long))
        self.register_buffer("graphormer_ir_config", torch.tensor(
            [d_model, num_layers, num_heads, ffn_dim, mlp_layers,
             output_size, max_hops], dtype=torch.long))
        self.reset_parameters()
        if self.modality_embedding is not None:
            nn.init.zeros_(self.modality_embedding.weight)

    def reset_parameters(self):
        """Match ``graphormer_base`` with Graphormer initialization enabled."""
        nn.init.normal_(self.edge_hop_mixing, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()
            elif isinstance(module, nn.MultiheadAttention):
                nn.init.normal_(module.in_proj_weight, std=0.02)
                if module.in_proj_bias is not None:
                    nn.init.zeros_(module.in_proj_bias)
        # The reference resets the task output layer after applying the
        # Graphormer-wide initialization.
        self.output_layer.reset_parameters()

    def _dense_inputs(self, data):
        counts = data.graphormer_num_nodes.reshape(-1).long()
        maximum = int(counts.max().item())
        batch = len(counts)
        x = data.graphormer_x.new_zeros((batch, maximum, 45))
        in_degree = counts.new_zeros((batch, maximum))
        out_degree = counts.new_zeros((batch, maximum))
        padding = torch.ones((batch, maximum), dtype=torch.bool, device=counts.device)
        node_offset = 0
        for index, count in enumerate(counts.tolist()):
            # Official pad_2d/pad_1d collators add one to every real value so
            # zero remains exclusively the padding id.
            x[index, :count] = (
                data.graphormer_x[node_offset:node_offset + count] + 1)
            in_degree[index, :count] = (
                data.graphormer_in_degree[node_offset:node_offset + count] + 1)
            out_degree[index, :count] = (
                data.graphormer_out_degree[node_offset:node_offset + count] + 1)
            padding[index, :count] = False
            node_offset += count
        spatial = _flat_square_to_dense(
            data.graphormer_spatial_flat.long(), counts, fill=-1) + 1
        paths = data.graphormer_edge_path_flat.long()
        path_dense = paths.new_zeros((batch, maximum, maximum, self.max_hops))
        offset = 0
        for index, count in enumerate(counts.tolist()):
            size = count * count * self.max_hops
            # gen_edge_input uses -1 for absent hops; pad_3d adds one, mapping
            # those entries to the edge embedding's padding index zero.
            path_dense[index, :count, :count] = (
                paths[offset:offset + size].reshape(
                    count, count, self.max_hops) + 1)
            offset += size
        return x, in_degree, out_degree, spatial, path_dense, padding

    def _attention_bias(self, spatial, paths, padding):
        batch, length, _ = spatial.shape
        spatial_bias = self.spatial_embedding(spatial.clamp(max=511)).permute(0, 3, 1, 2)
        embedded = self.edge_embedding(paths.clamp(max=1536))
        mixed = torch.einsum(
            "bijqh,qhk->bijqk", embedded,
            self.edge_hop_mixing[:self.max_hops])
        path_length = torch.where(
            spatial > 1, spatial - 1, spatial).clamp(
                min=1, max=self.max_hops).unsqueeze(-1).float()
        edge_bias = mixed.sum(dim=3) / path_length
        node_bias = spatial_bias + edge_bias.permute(0, 3, 1, 2)
        bias = node_bias.new_zeros((batch, self.num_heads, length + 1, length + 1))
        bias[:, :, 1:, 1:] = node_bias
        token_distance = self.graph_token_distance.weight.view(1, -1, 1)
        bias[:, :, 0, :] += token_distance
        bias[:, :, 1:, 0] += token_distance
        invalid = torch.cat((torch.zeros((batch, 1), dtype=torch.bool,
                                         device=padding.device), padding), dim=1)
        bias = bias.masked_fill(invalid[:, None, None, :], float("-inf"))
        return bias, invalid

    def forward(self, data, return_loss=True):
        fields = (
            "graphormer_x", "graphormer_in_degree", "graphormer_out_degree",
            "graphormer_spatial_flat", "graphormer_edge_path_flat",
            "graphormer_num_nodes", "graphormer_feature_version",
        )
        _require(data, fields, "Graphormer-IR")
        if not torch.all(data.graphormer_feature_version.reshape(-1).eq(2)):
            raise RuntimeError(
                "Graphormer-IR requires v2 graph features. Rebuild the derived "
                "dataset with scripts/harmospec/build_external_baselines.py")
        x, in_degree, out_degree, spatial, paths, padding = self._dense_inputs(data)
        x = (self.node_projection(x)
             + self.in_degree_embedding(in_degree.clamp(max=511))
             + self.out_degree_embedding(out_degree.clamp(max=511)))
        graph_token = self.graph_token.weight.unsqueeze(0).expand(len(x), -1, -1)
        if self.modality_embedding is not None:
            modality = data.modality.reshape(-1).long()
            graph_token = graph_token + self.modality_embedding(
                modality).unsqueeze(1)
        x = torch.cat((graph_token, x), dim=1)
        x = self.input_dropout(self.input_layer_norm(x))
        attention_bias, padding = self._attention_bias(spatial, paths, padding)
        for layer in self.layers:
            x = layer(x, attention_bias, padding)
        graph = x[:, 0]
        for layer in self.output_layers:
            graph = F.relu(layer(graph))
        prediction = self.output_layer(graph)
        if self.joint_modalities:
            output = {
                "exp_ir": prediction,
                "exp_raman": prediction,
                "hidden_states": prediction,
            }
        else:
            output = {
                "exp_ir": prediction,
                "hidden_states": _mask_raman_predictions(prediction, data),
            }
        if return_loss:
            target, mask, sample_mask = (
                _joint_target(data) if self.joint_modalities
                else _ir_target(data))
            loss = _sid_loss(prediction, target, mask, sample_mask)
            output["loss"] = loss
            output["exp_ir_loss"] = loss
            if self.joint_modalities:
                output["exp_raman_loss"] = loss
        return output


@register_model
def molspectra_ir(**kwargs):
    """MolSpectra's published IR configuration adapted to 1024 points."""
    supported = {
        key: kwargs[key] for key in (
            "output_size", "d_model", "num_layers", "num_heads", "ff_width",
            "dropout") if key in kwargs
    }
    return MolSpectraIR(**supported)


@register_model
def molspectra_ir_raman(**kwargs):
    """Minimal joint IR/Raman extension of MolSpectra."""
    supported = {
        key: kwargs[key] for key in (
            "output_size", "d_model", "num_layers", "num_heads", "ff_width",
            "dropout") if key in kwargs
    }
    return MolSpectraIR(joint_modalities=True, **supported)


@register_model
def graphormer_ir(**kwargs):
    """Graphormer-IR's published architecture adapted to 1024 points."""
    supported = {
        key: kwargs[key] for key in (
            "output_size", "d_model", "num_layers", "num_heads", "ffn_dim",
            "mlp_layers", "dropout", "attention_dropout",
            "activation_dropout", "max_hops") if key in kwargs
    }
    return GraphormerIR(**supported)


@register_model
def graphormer_ir_raman(**kwargs):
    """Minimal joint IR/Raman extension of Graphormer-IR."""
    supported = {
        key: kwargs[key] for key in (
            "output_size", "d_model", "num_layers", "num_heads", "ffn_dim",
            "mlp_layers", "dropout", "attention_dropout",
            "activation_dropout", "max_hops") if key in kwargs
    }
    return GraphormerIR(joint_modalities=True, **supported)


@register_model
def chemprop_ir(**kwargs):
    """Chemprop-IR's published single-model D-MPNN architecture."""
    supported = {
        key: kwargs[key] for key in (
            "output_size", "atom_dim", "bond_dim", "hidden_size", "depth",
            "dropout", "ffn_hidden_size", "ffn_num_layers")
        if key in kwargs
    }
    return ChempropIR(**supported)


@register_model
def chemprop_ir_raman(**kwargs):
    """Minimal joint IR/Raman extension of Chemprop-IR."""
    supported = {
        key: kwargs[key] for key in (
            "output_size", "atom_dim", "bond_dim", "hidden_size", "depth",
            "dropout", "ffn_hidden_size", "ffn_num_layers")
        if key in kwargs
    }
    return ChempropIR(joint_modalities=True, **supported)


@register_model
def pasgen_ir(**kwargs):
    """PASGeN's published phase-conditioned IR architecture."""
    supported = {
        key: kwargs[key] for key in (
            "output_size", "node_dim", "bond_dim", "embedding_dim",
            "state_dim", "window_size") if key in kwargs
    }
    return PASGeN(**supported)


@register_model
def pasgen_ir_raman(**kwargs):
    """Minimal joint IR/Raman extension of PASGeN."""
    supported = {
        key: kwargs[key] for key in (
            "output_size", "node_dim", "bond_dim", "embedding_dim",
            "state_dim", "window_size") if key in kwargs
    }
    return PASGeN(joint_modalities=True, **supported)
