"""
spec_gnn.py — GNN molecular feature extractor / spectrum predictor.

Single class SpecGNN with two modes controlled by return_loss:
  return_loss=False : pure feature extractor → {'feature': (B, D)}
  return_loss=True  : spectrum predictor → {task: output, 'loss': ..., ...}

Factory functions control output_size:
  specgnn           : output_size=1024, standalone spectrum predictor
  specgnn_backbone  : output_size=128,  feature extractor for HarmoNet plugin
"""

import math
import torch
from . import register_model
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn.conv import GINEConv
from torch_scatter import scatter

from .metadata_condition import MAIN_METADATA, ScientificMetadataEncoder


class Linear(nn.Linear):
    def __init__(self, d_in, d_out, bias=True, init="default"):
        super().__init__(d_in, d_out, bias=bias)
        self.use_bias = bias
        if self.use_bias:
            with torch.no_grad():
                self.bias.fill_(0)
        if init == "default":
            self._trunc_normal_init(1.0)
        elif init == "relu":
            self._trunc_normal_init(2.0)
        elif init == "glorot":
            self._glorot_uniform_init()
        elif init == "gating":
            self._zero_init(self.use_bias)
        elif init == "normal":
            self._normal_init()
        elif init == "jax":
            self._jax_init()
        else:
            raise ValueError("Invalid init method.")

    def _trunc_normal_init(self, scale=1.0):
        FACTOR = 0.87962566103423978
        _, fan_in = self.weight.shape
        scale = scale / max(1, fan_in)
        std = (scale ** 0.5) / FACTOR
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std)

    def _glorot_uniform_init(self):
        nn.init.xavier_uniform_(self.weight, gain=1)

    def _zero_init(self, use_bias=True):
        with torch.no_grad():
            self.weight.fill_(0.0)
            if use_bias:
                self.bias.fill_(1.0)

    def _normal_init(self):
        torch.nn.init.kaiming_normal_(self.weight, nonlinearity="linear")

    def _jax_init(self):
        std = math.sqrt(1 / self.weight.shape[-1])
        nn.init.trunc_normal_(self.weight, std=std, a=-2.0 * std, b=2.0 * std)


class MLP(nn.Module):
    def __init__(self, size, act, bias=True, last_act=False, dropout=0.0, init='glorot'):
        super().__init__()
        assert len(size) > 1, 'MLP must have more than one layer'
        self.in_channels = size[0]
        self.out_channels = size[-1]
        mlp = []
        for si in range(len(size) - 1):
            mlp.append(Linear(size[si], size[si + 1], bias=bias, init=init))
            if si != len(size) - 2:
                mlp.append(act)
                mlp.append(nn.Dropout(p=dropout))
            elif last_act:
                mlp.append(act)
                mlp.append(nn.Dropout(p=dropout))
        self.mlp = nn.Sequential(*mlp)

    def forward(self, x):
        return self.mlp(x)


class GNNBlock(nn.Module):
    def __init__(self, num_features, act, normal=False, last_act=True, dropout=0.0, reduce='mean'):
        super().__init__()
        self.normal = normal
        if normal:
            self.norm = nn.LayerNorm(normalized_shape=num_features)
        self.mlp = MLP(size=(num_features, num_features, num_features), act=act, last_act=False)
        self.conv = GINEConv(nn=self.mlp, edge_dim=num_features, aggr=reduce)
        self.last_act = last_act
        self.act = act
        self.drop = nn.Dropout(p=dropout)

    def forward(self, node_feature, edge_index, edge_feature):
        out = self.conv(x=node_feature, edge_index=edge_index, edge_attr=edge_feature)
        if self.normal:
            out = self.norm(out)
        if self.last_act:
            out = self.act(out)
        return node_feature + self.drop(out)


# ═══════════════════════════════════════════════════════════════════
#  SpecGNN — unified GNN (feature extractor + optional loss)
# ═══════════════════════════════════════════════════════════════════

class SpecGNN(nn.Module):
    """GINEConv message passing → global readout → graph feature / spectrum.

    Two modes controlled by return_loss in forward():
      return_loss=False : {'feature': (B, output_size)}   — for HarmoNet plugin
      return_loss=True  : {task: output, 'loss': ..., ...} — standalone predictor

    Parameters
    ----------
    output_size : int
        Output dimension.  1024 for standalone spectrum prediction,
        128 for HarmoNet graph feature injection.
    """

    def __init__(
        self,
        num_atom_features,
        num_bond_features,
        num_hidden_features,
        num_layers,
        output_size,
        act=None,
        readout='mean',
        normal=True,
        dropout=0.0,
        num_modalities=2,
        grid_min=400.0,
        grid_max=4000.0,
        sid_weight=0.001,
        loss_normalization='area',
        nonnegative_output='clamp',
        loss_metric='rmse',
        metadata_fields=(),
    ):
        super().__init__()
        if act is None:
            act = nn.SiLU()
        self.output_size = output_size
        self.readout = readout
        self.num_layer = num_layers
        self.sid_weight = float(sid_weight)
        if loss_normalization not in ('none', 'area'):
            raise ValueError("loss_normalization must be 'none' or 'area'")
        if nonnegative_output not in ('clamp', 'softplus'):
            raise ValueError("nonnegative_output must be 'clamp' or 'softplus'")
        self.loss_normalization = loss_normalization
        self.nonnegative_output = nonnegative_output
        if loss_metric not in ('mse', 'rmse'):
            raise ValueError("loss_metric must be 'mse' or 'rmse'")
        self.loss_metric = loss_metric
        self.metadata_fields = tuple(metadata_fields)
        self.register_buffer(
            'specgnn_version', torch.tensor(3, dtype=torch.int64))
        self.register_buffer(
            'loss_normalization_code', torch.tensor(
                1 if loss_normalization == 'area' else 0, dtype=torch.int8))
        self.register_buffer(
            'nonnegative_output_code', torch.tensor(
                1 if nonnegative_output == 'softplus' else 0, dtype=torch.int8))
        self.register_buffer(
            'grid_step', torch.tensor(
                (grid_max - grid_min) / max(output_size - 1, 1),
                dtype=torch.float32,
            ),
        )

        self.init_atom_emb = MLP(
            size=(num_atom_features, num_hidden_features, num_hidden_features),
            act=act, bias=False, last_act=True,
        )
        self.bond_emb_list = nn.ModuleList()
        self.atom_bond_block_list = nn.ModuleList()

        for _ in range(num_layers):
            self.bond_emb_list.append(MLP(
                size=(num_bond_features + num_atom_features * 2,
                      num_hidden_features, num_hidden_features),
                act=act, bias=False, last_act=True,
            ))
            self.atom_bond_block_list.append(GNNBlock(
                num_features=num_hidden_features, act=act,
                normal=normal, dropout=dropout, reduce=readout,
            ))

        self.output_mlp = MLP(
            size=(num_hidden_features, 2 * num_hidden_features, output_size),
            act=act, bias=True, last_act=False,
        )

        # Modality embedding (0=IR, 1=Raman). Zero-init so the predictor
        # starts modality-agnostic and gradually learns to specialize.
        # Applied as a residual on the readout (before output_mlp).
        self.modality_embedding = nn.Embedding(num_modalities, num_hidden_features)
        nn.init.zeros_(self.modality_embedding.weight)

        # Experimental conditions act only after molecular message passing:
        # they condition graph-to-spectrum decoding without changing the 2D
        # molecular representation itself.  A zero-initialized residual makes
        # this model exactly SpecGNN Original at initialization.
        self.metadata_encoder = (
            ScientificMetadataEncoder(self.metadata_fields, num_hidden_features)
            if self.metadata_fields else None)
        self.metadata_projection = (
            nn.Linear(num_hidden_features, num_hidden_features)
            if self.metadata_fields else None)
        if self.metadata_projection is not None:
            nn.init.zeros_(self.metadata_projection.weight)
            nn.init.zeros_(self.metadata_projection.bias)
            self.register_buffer(
                'specgnn_metadata_version', torch.tensor(1, dtype=torch.int64))
            self.register_buffer(
                'specgnn_metadata_config', torch.tensor([
                    output_size, num_atom_features, num_bond_features,
                    num_hidden_features, num_layers,
                ], dtype=torch.int64))

    @property
    def num_channels(self):
        """Width of node embeddings exposed to conditioning consumers."""
        return self.init_atom_emb.out_channels

    def encode_nodes(self, data):
        """Return pre-readout molecular node embeddings.

        Modality is injected after message passing by the standalone spectrum
        head, so this helper only computes molecular graph features.
        """
        node_attr = data['x']
        edge_attr = data['edge_attr']
        edge_index = data['edge_index']
        atom_hidden = self.init_atom_emb(node_attr)
        i, j = edge_index
        edge_attr_2 = torch.cat(
            tensors=(node_attr[i], edge_attr, node_attr[j]), dim=1)
        for layer_id in range(self.num_layer):
            bond_hidden = self.bond_emb_list[layer_id](edge_attr_2)
            atom_hidden = self.atom_bond_block_list[layer_id](
                node_feature=atom_hidden,
                edge_index=edge_index,
                edge_feature=bond_hidden,
            )
        return atom_hidden

    def _encode(self, data, modality=None):
        """GINEConv message passing → global readout → (B, output_size).

        If `modality` is provided (B,) long, injects a per-sample modality
        bias into the readout before `output_mlp`.
        """
        node_attr = data['x']
        edge_attr = data['edge_attr']
        edge_index = data['edge_index']
        batch = data.get('batch', None)
        if batch is None:
            batch = torch.zeros(
                node_attr.shape[0], dtype=torch.long, device=node_attr.device)

        atom_hidden = self.encode_nodes(data)

        if modality is not None and atom_hidden.dim() == 2:
            # Inject task/experimental conditions into each graph only after
            # graph message passing and before the shared spectrum head.
            condition = self.modality_embedding(modality)
            if self.metadata_encoder is not None:
                metadata = self.metadata_encoder(data, atom_hidden)
                condition = condition + self.metadata_projection(metadata)
            atom_hidden = atom_hidden + condition[batch]

        atom_output = self.output_mlp(atom_hidden)

        feature = scatter(atom_output, index=batch, dim=0, reduce=self.readout)

        return feature  # (B, output_size)

    @staticmethod
    def _resolve_modality(inputs):
        """Pull `modality` (B,) long from inputs, falling back to data keys."""
        if 'modality' in inputs:
            return inputs['modality']
        if 'exp_raman' in inputs:
            return torch.ones(
                inputs['exp_raman'].shape[0], dtype=torch.long,
                device=inputs['exp_raman'].device,
            )
        return torch.zeros(
            inputs['exp_ir'].shape[0], dtype=torch.long,
            device=inputs['exp_ir'].device,
        )

    def forward(self, inputs, return_loss=True):
        """
        return_loss=False : {'hidden_states': (B, D), task_key: output}  — feature extractor / inference
        return_loss=True  : {task_key: output, 'loss': ..., task_key+'_loss': ...}  — training
        """
        modality = self._resolve_modality(inputs).reshape(-1).long()
        raw_feature = self._encode(inputs, modality=modality)
        # The clamp variant preserves the historical signed inference output;
        # metrics and loss clamp it to the physical nonnegative domain.  The
        # softplus variant makes positivity differentiable and returns the same
        # positive tensor used by the loss.
        feature = (F.softplus(raw_feature)
                   if self.nonnegative_output == 'softplus' else raw_feature)

        if not return_loss:
            out = {'hidden_states': feature}
            # Echo the prediction under each task key the dataset supplies so
            # downstream consumers can pick the one matching each sample's modality.
            if 'exp_ir' in inputs:
                out['exp_ir'] = feature
            if 'exp_raman' in inputs:
                out['exp_raman'] = feature
            return out

        # Training path: per-sample target selected by modality.
        is_ir = (modality == 0).view(-1, 1)
        has_both = ('exp_ir' in inputs) and ('exp_raman' in inputs)
        if has_both:
            target = torch.where(is_ir, inputs['exp_ir'], inputs['exp_raman'])
        elif 'exp_ir' in inputs:
            target = inputs['exp_ir']
        elif 'exp_raman' in inputs:
            target = inputs['exp_raman']
        else:
            raise KeyError("Input must contain 'exp_ir' or 'exp_raman'.")

        finite_target = torch.isfinite(target)
        label_mask = inputs.get('mask')
        if label_mask is None:
            mask = finite_target
        else:
            mask = label_mask.reshape_as(target).bool() & finite_target
        clean_target = torch.where(
            finite_target, target, torch.zeros_like(target))
        loss = self._compute_loss(feature, clean_target, mask)

        ret = {'hidden_states': feature, 'loss': loss}
        if 'exp_ir' in inputs:
            ret['exp_ir'] = feature
            ret['exp_ir_loss'] = loss
        if 'exp_raman' in inputs:
            ret['exp_raman'] = feature
            ret['exp_raman_loss'] = loss
        return ret

    def _area_normalize(self, spectrum, mask):
        masked = spectrum.clamp(min=0) * mask.to(spectrum.dtype)
        area = masked.sum(dim=-1, keepdim=True) * self.grid_step
        return masked / area.clamp(min=1e-8)

    def _compute_loss(self, output, target, mask):
        prediction = output.clamp(min=0) * mask.to(output.dtype)
        target = target.clamp(min=0) * mask.to(target.dtype)
        if self.loss_normalization == 'area':
            pred_n = self._area_normalize(prediction, mask)
            target_n = self._area_normalize(target, mask)
        else:
            # ExpSpec targets are already peak-normalized during collection.
            # This reproduces the original SpecGNN loss scale while retaining
            # finite-value masking and avoiding in-place tensor mutation.
            pred_n, target_n = prediction, target
        mask_f = mask.to(pred_n.dtype)
        mse = (((pred_n - target_n).square() * mask_f).sum(dim=-1)
               / mask_f.sum(dim=-1).clamp(min=1)).mean()
        data_loss = torch.sqrt(mse) if self.loss_metric == 'rmse' else mse
        sid = self._sid(pred_n, target_n, mask)
        return data_loss + self.sid_weight * sid

    @staticmethod
    def _sid(prediction, target, mask, threshold=1e-8):
        p = prediction.clamp(min=threshold)
        t = target.clamp(min=threshold)
        divergence = p * torch.log(p / t) + t * torch.log(t / p)
        return (divergence * mask).sum(dim=-1).mean()


def _build_specgnn(
    num_atom_features=99,
    num_bond_features=24,
    num_hidden_features=256,
    num_layers=3,
    output_size=1024,
    readout='mean',
    normal=True,
    dropout=0.0,
    grid_min=400.0,
    grid_max=4000.0,
    sid_weight=0.001,
    loss_normalization='area',
    nonnegative_output='clamp',
    loss_metric='rmse',
    metadata_fields=(),
    **kwargs,
):
    """Standalone GNN: molecule graph → experimental spectrum (output_size=1024)."""
    return SpecGNN(
        num_atom_features=num_atom_features,
        num_bond_features=num_bond_features,
        num_hidden_features=num_hidden_features,
        num_layers=num_layers,
        output_size=output_size,
        readout=readout,
        normal=normal,
        dropout=dropout,
        grid_min=grid_min,
        grid_max=grid_max,
        sid_weight=sid_weight,
        loss_normalization=loss_normalization,
        nonnegative_output=nonnegative_output,
        loss_metric=loss_metric,
        metadata_fields=metadata_fields,
    )


@register_model
def specgnn_original(**kwargs):
    """Debugged original SpecGNN: raw masked MSE, clamp, and no SID."""
    return _build_specgnn(
        loss_normalization='none', nonnegative_output='clamp',
        loss_metric='mse', sid_weight=0.0, **kwargs)


@register_model
def specgnn_metadata(**kwargs):
    """SpecGNN Original + phase/preparation/matrix late conditioning."""
    return _build_specgnn(
        loss_normalization='none', nonnegative_output='clamp',
        loss_metric='mse', sid_weight=0.0,
        metadata_fields=MAIN_METADATA, **kwargs)
