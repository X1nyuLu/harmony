"""Final HarmoNet Stage-B model and paper ablations.

Every factory uses the same six-layer, frequency-aligned Transformer.  The
active search space is intentionally limited to useful input information and
graph--spectrum interaction.  Retired architectures and loss searches live
under ``archive/models``.
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.utils import to_dense_batch
from torch_scatter import scatter

from . import register_model
from .metadata_condition import (
    MAIN_METADATA,
    PHASE,
    PHASE_PREPARATION,
    ScientificMetadataEncoder,
)
from .spec_gnn import GNNBlock, MLP


def _external_heavy_alignment(data, graph_batch):
    """Align MolSpectra implicit-H rows to HarmoNet heavy-atom rows.

    The two graph contracts originate from the same RDKit molecule, but
    HarmoNet subsequently calls ``Chem.AddHs``.  Validate atomic identities
    per molecule rather than assuming that every input SMILES is implicit-H.
    Returned tuples contain the standard-graph indices, external-graph
    indices, external local heavy indices, node count, and flattened pair
    offset for each molecule.
    """
    required = (
        "graph_atomic_numbers", "molspectra_atomic_numbers",
        "molspectra_num_nodes",
    )
    missing = [field for field in required if data.get(field) is None]
    if missing:
        raise KeyError(
            "MolSpectra-derived HarmoNet graph ablations require offline "
            f"features; missing {missing}. Rebuild the derived dataset with "
            "scripts/harmospec/build_external_baselines.py "
            "--baselines harmonet_graph")

    standard_atomic_numbers = data["graph_atomic_numbers"].reshape(-1).long()
    external_atomic_numbers = data["molspectra_atomic_numbers"].reshape(-1).long()
    counts = data["molspectra_num_nodes"].reshape(-1).long()
    num_graphs = int(graph_batch.max().item()) + 1 if graph_batch.numel() else 0
    if len(counts) != num_graphs:
        raise ValueError(
            "MolSpectra node-count batch does not match HarmoNet graph batch: "
            f"{len(counts)} != {num_graphs}")
    if int(counts.sum().item()) != len(external_atomic_numbers):
        raise ValueError(
            "MolSpectra atomic-number rows do not match molspectra_num_nodes")

    alignment = []
    node_offset = 0
    pair_offset = 0
    for graph_id, count in enumerate(counts.tolist()):
        standard_indices = torch.nonzero(
            graph_batch.eq(graph_id) & standard_atomic_numbers.gt(1),
            as_tuple=False).flatten()
        local_atomic_numbers = external_atomic_numbers[
            node_offset:node_offset + count]
        local_heavy = torch.nonzero(
            local_atomic_numbers.gt(1), as_tuple=False).flatten()
        external_indices = local_heavy + node_offset
        if not torch.equal(
                standard_atomic_numbers[standard_indices],
                external_atomic_numbers[external_indices]):
            raise ValueError(
                "MolSpectra and HarmoNet heavy-atom orders differ for graph "
                f"{graph_id}; rebuild features from the same canonical SMILES")
        alignment.append((
            standard_indices, external_indices, local_heavy,
            count, pair_offset))
        node_offset += count
        pair_offset += count * count
    return alignment


class MolecularGraphEncoder(nn.Module):
    """Protocol-controlled GINE encoder shared by graph ablations."""

    def __init__(
        self,
        d_model,
        atom_features=99,
        bond_features=24,
        layers=3,
        rich_features=False,
        rich_feature_dim=62,
    ):
        super().__init__()
        self.rich_features = bool(rich_features)
        activation = nn.SiLU()
        self.atom_embedding = MLP(
            (atom_features, d_model, d_model), activation,
            bias=False, last_act=True)
        self.bond_embeddings = nn.ModuleList([
            MLP(
                (bond_features + 2 * atom_features, d_model, d_model),
                activation, bias=False, last_act=True)
            for _ in range(layers)
        ])
        self.blocks = nn.ModuleList([
            GNNBlock(d_model, activation, normal=True, reduce="mean")
            for _ in range(layers)
        ])
        self.rich_norm = (
            nn.LayerNorm(rich_feature_dim) if self.rich_features else None)
        self.rich_fusion = (
            nn.Sequential(
                nn.Linear(atom_features + rich_feature_dim, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            ) if self.rich_features else None)
        if self.rich_fusion is not None:
            # Start exactly from the selected 99-D graph encoder.  The rich
            # joint feature residual enters only when gradients support it.
            nn.init.zeros_(self.rich_fusion[-1].weight)
            nn.init.zeros_(self.rich_fusion[-1].bias)

    def forward(self, data):
        atom_features = data["x"]
        edge_index = data["edge_index"]
        batch = data.get("batch")
        if batch is None:
            batch = torch.zeros(
                atom_features.shape[0], dtype=torch.long,
                device=atom_features.device)

        source, target = edge_index
        edge_features = torch.cat((
            atom_features[source], data["edge_attr"], atom_features[target]
        ), dim=-1)
        nodes = self.atom_embedding(atom_features)
        if self.rich_fusion is not None:
            if data.get("molspectra_x") is None:
                raise KeyError(
                    "rich graph features require molspectra_x; rebuild the "
                    "derived dataset with --baselines harmonet_graph")
            alignment = _external_heavy_alignment(data, batch)
            standard_indices = torch.cat(
                [item[0] for item in alignment], dim=0)
            external_indices = torch.cat(
                [item[1] for item in alignment], dim=0)
            rich = data["molspectra_x"][external_indices]
            fused_features = torch.cat((
                atom_features[standard_indices],
                self.rich_norm(rich),
            ), dim=-1)
            nodes = nodes.index_add(
                0, standard_indices,
                self.rich_fusion(fused_features))
        for bond_embedding, block in zip(
                self.bond_embeddings, self.blocks):
            nodes = block(nodes, edge_index, bond_embedding(edge_features))
        pooled = scatter(nodes, batch, dim=0, reduce="mean")
        return nodes, pooled, batch


class TopologyGraphBlock(nn.Module):
    """One global heavy-atom attention block with shortest-path bias."""

    def __init__(
        self,
        d_model,
        num_heads,
        ffn_dim,
        dropout,
        max_distance=30,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.max_distance = int(max_distance)
        self.attention_norm = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True)
        self.distance_bias = nn.Embedding(max_distance + 1, num_heads)
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_gate = nn.Parameter(torch.zeros(()))
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )
        self.ffn_gate = nn.Parameter(torch.zeros(()))

    def forward(self, nodes, valid, shortest_path):
        batch, length, _ = nodes.shape
        distances = shortest_path.clamp(0, self.max_distance)
        pair_bias = self.distance_bias(distances).permute(0, 3, 1, 2)
        attention_mask = pair_bias.reshape(
            batch * self.num_heads, length, length)
        padding_mask = nodes.new_zeros(valid.shape).masked_fill(
            ~valid, float("-inf"))
        normalized = self.attention_norm(nodes)
        attended = self.attention(
            normalized,
            normalized,
            normalized,
            attn_mask=attention_mask,
            key_padding_mask=padding_mask,
            need_weights=False,
        )[0]
        nodes = (
            nodes
            + torch.tanh(self.attention_gate)
            * self.attention_dropout(attended))
        nodes = (
            nodes
            + torch.tanh(self.ffn_gate)
            * self.ffn(self.ffn_norm(nodes)))
        return nodes


class AdaptiveLayerNorm(nn.Module):
    """LayerNorm with a zero-initialized condition-dependent affine term."""

    def __init__(self, d_model):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.modulation = nn.Linear(d_model, 2 * d_model)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, tokens, condition):
        scale, shift = self.modulation(condition).chunk(2, dim=-1)
        return (
            self.norm(tokens) * (1 + scale.unsqueeze(1))
            + shift.unsqueeze(1))


class HarmoNetBlock(nn.Module):
    """Spectral self-attention, optional graph cross-attention, then FFN."""

    def __init__(self, d_model, num_heads, ffn_dim, dropout, cross_attention):
        super().__init__()
        self.self_norm = AdaptiveLayerNorm(d_model)
        self.self_attention = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True)
        self.self_dropout = nn.Dropout(dropout)

        # Optional graph modules must not change the initialization of the
        # shared spectral path under the fixed-seed ablation protocol.
        shared_rng_state = torch.random.get_rng_state()
        self.cross_attention = (
            nn.MultiheadAttention(
                d_model, num_heads, dropout=dropout, batch_first=True)
            if cross_attention else None)
        self.cross_norm = (
            AdaptiveLayerNorm(d_model) if cross_attention else None)
        self.memory_norm = nn.LayerNorm(d_model) if cross_attention else None
        self.cross_dropout = nn.Dropout(dropout) if cross_attention else None
        self.cross_gate = (
            nn.Parameter(torch.zeros(())) if cross_attention else None)
        torch.random.set_rng_state(shared_rng_state)

        self.ffn_norm = AdaptiveLayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, tokens, condition, memory=None, memory_mask=None):
        normalized = self.self_norm(tokens, condition)
        attended = self.self_attention(
            normalized, normalized, normalized, need_weights=False)[0]
        tokens = tokens + self.self_dropout(attended)

        if self.cross_attention is not None:
            normalized_memory = self.memory_norm(memory)
            attended = self.cross_attention(
                self.cross_norm(tokens, condition),
                normalized_memory,
                normalized_memory,
                key_padding_mask=memory_mask,
                need_weights=False,
            )[0]
            tokens = (
                tokens
                + torch.tanh(self.cross_gate) * self.cross_dropout(attended))

        return tokens + self.ffn(self.ffn_norm(tokens, condition))


class HarmoNet(nn.Module):
    """Frequency-aligned harmonic-to-experimental spectrum Transformer."""

    def __init__(
        self,
        metadata_fields=(),
        graph_mode="none",
        seq_len=1024,
        patch_size=16,
        d_model=128,
        num_layers=6,
        num_heads=4,
        ffn_dim=256,
        dropout=0.1,
        grid_min=400.0,
        grid_max=4000.0,
        variant_code=0,
        graph_token_count=4,
        graph_heavy_only=False,
        graph_layers=3,
        graph_rich_features=False,
        graph_topology=False,
        graph_rwse_dim=20,
        graph_spd_max=30,
        use_harmonic_input=True,
        seam_loss_weight=0.0,
        slope_loss_weight=0.0,
        **kwargs,
    ):
        super().__init__()
        if seq_len % patch_size:
            raise ValueError("seq_len must be divisible by patch_size")
        if graph_mode not in {"none", "global_residual", "crossattn"}:
            raise ValueError(f"Unsupported graph mode: {graph_mode}")
        if graph_mode == "crossattn" and graph_token_count < 0:
            raise ValueError("graph_token_count must be non-negative")
        if graph_layers < 1:
            raise ValueError("graph_layers must be positive")
        if (graph_rich_features or graph_topology) and not (
                graph_mode == "crossattn" and graph_heavy_only):
            raise ValueError(
                "rich/topological graph ablations require all-heavy-node "
                "cross-attention")
        self.seq_len = seq_len
        self.patch_size = patch_size
        self.seam_loss_weight = float(seam_loss_weight)
        if not 0 <= self.seam_loss_weight < float("inf"):
            raise ValueError("seam_loss_weight must be finite and non-negative")
        self.slope_loss_weight = float(slope_loss_weight)
        if not 0 <= self.slope_loss_weight < float("inf"):
            raise ValueError("slope_loss_weight must be finite and non-negative")
        self.num_patches = seq_len // patch_size
        self.d_model = d_model
        self.metadata_fields = tuple(metadata_fields)
        self.graph_mode = graph_mode
        # Zero means all padded atom nodes; positive values use K learned
        # queries to summarize the molecular graph.
        self.graph_token_count = int(graph_token_count)
        self.graph_heavy_only = bool(graph_heavy_only)
        self.graph_topology = bool(graph_topology)
        self.use_harmonic_input = bool(use_harmonic_input)
        self.patch_projection = nn.Linear(patch_size, d_model)
        self.position_embedding = nn.Parameter(
            torch.empty(1, self.num_patches, d_model))
        self.modality_embedding = nn.Embedding(2, d_model)

        shared_rng_state = torch.random.get_rng_state()
        self.metadata_encoder = ScientificMetadataEncoder(
            metadata_fields, d_model)
        self.graph_encoder = (
            MolecularGraphEncoder(
                d_model,
                layers=graph_layers,
                rich_features=graph_rich_features,
            ) if graph_mode != "none" else None)
        self.graph_residual = (
            nn.Linear(d_model, d_model)
            if graph_mode == "global_residual" else None)
        self.graph_residual_gate = (
            nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, 1),
                nn.Sigmoid(),
            ) if graph_mode == "global_residual" else None)

        if graph_mode == "crossattn":
            self.graph_queries = (
                nn.Parameter(torch.empty(1, graph_token_count, d_model))
                if graph_token_count > 0 else None)
            self.graph_pool = (
                nn.MultiheadAttention(
                    d_model, num_heads, dropout=dropout, batch_first=True)
                if graph_token_count > 0 else None)
            self.graph_query_norm = nn.LayerNorm(d_model)
            self.graph_memory_norm = nn.LayerNorm(d_model)
        else:
            self.graph_queries = None
            self.graph_pool = None
            self.graph_query_norm = None
            self.graph_memory_norm = None

        if self.graph_topology:
            self.graph_rwse_norm = nn.LayerNorm(graph_rwse_dim)
            self.graph_rwse_projection = nn.Linear(graph_rwse_dim, d_model)
            self.graph_topology_block = TopologyGraphBlock(
                d_model=d_model,
                num_heads=num_heads,
                ffn_dim=ffn_dim,
                dropout=dropout,
                max_distance=graph_spd_max,
            )
            nn.init.zeros_(self.graph_rwse_projection.weight)
            nn.init.zeros_(self.graph_rwse_projection.bias)
        else:
            self.graph_rwse_norm = None
            self.graph_rwse_projection = None
            self.graph_topology_block = None

        torch.random.set_rng_state(shared_rng_state)
        self.blocks = nn.ModuleList([
            HarmoNetBlock(
                d_model, num_heads, ffn_dim, dropout,
                cross_attention=graph_mode == "crossattn")
            for _ in range(num_layers)
        ])
        self.final_norm = AdaptiveLayerNorm(d_model)
        self.output_head = nn.Linear(d_model, patch_size)

        # Int64 and int8 buffers remain NCCL-compatible, unlike int16/Short.
        self.register_buffer(
            "harmonet_ablation_version", torch.tensor(1, dtype=torch.int64))
        self.register_buffer(
            "harmonet_variant_code", torch.tensor(
                variant_code, dtype=torch.int64))
        self.register_buffer(
            "num_heads_config", torch.tensor(num_heads, dtype=torch.int64))
        self.register_buffer(
            "grid_step", torch.tensor(
                (grid_max - grid_min) / max(seq_len - 1, 1),
                dtype=torch.float32))
        # Kept as fixed zero-valued buffers so selected raw/clamp checkpoints
        # from the final sweep continue to load strictly.
        self.register_buffer(
            "output_activation_code", torch.tensor(0, dtype=torch.int8))
        self.register_buffer(
            "loss_normalization_code", torch.tensor(0, dtype=torch.int8))

        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        nn.init.zeros_(self.modality_embedding.weight)
        nn.init.normal_(self.output_head.weight, std=1e-3)
        nn.init.zeros_(self.output_head.bias)
        if self.graph_residual is not None:
            nn.init.zeros_(self.graph_residual.weight)
            nn.init.zeros_(self.graph_residual.bias)
        if self.graph_queries is not None:
            nn.init.trunc_normal_(self.graph_queries, std=0.02)

    def _select_spectra(self, data):
        modality = data["modality"].reshape(-1).long()
        is_ir = modality.eq(0).view(-1, 1)
        target = None
        if "exp_ir" in data and "exp_raman" in data:
            target = torch.where(is_ir, data["exp_ir"], data["exp_raman"])
        elif "exp_ir" in data:
            target = data["exp_ir"]
        elif "exp_raman" in data:
            target = data["exp_raman"]

        if self.use_harmonic_input:
            harmonic = torch.where(is_ir, data["ir"], data["raman"])
            harmonic = torch.nan_to_num(
                harmonic.reshape(-1, self.seq_len)).clamp(min=0)
        else:
            # Strict matched graph-only control: do not even read the rendered
            # harmonic spectra.  The zero-valued patches preserve the complete
            # spectral-token parameterization without exposing frequencies,
            # mode intensities, or any other molecule-specific theory field.
            harmonic = self.position_embedding.new_zeros(
                modality.shape[0], self.seq_len)
        peak = harmonic.amax(dim=-1, keepdim=True).clamp(min=1e-8)
        return modality, harmonic / peak, target

    def _graph_memory(self, data):
        nodes, pooled, batch = self.graph_encoder(data)
        if self.graph_mode != "crossattn":
            return pooled, None, None

        full_batch = batch
        alignment = None
        if self.graph_topology:
            missing = [
                field for field in ("molspectra_rwse", "molspectra_spd_flat")
                if data.get(field) is None
            ]
            if missing:
                raise KeyError(
                    "topological graph attention requires offline MolSpectra "
                    f"features; missing {missing}")
            alignment = _external_heavy_alignment(data, full_batch)

        if self.graph_heavy_only:
            atomic_numbers = data.get("graph_atomic_numbers")
            if atomic_numbers is None:
                raise KeyError(
                    "heavy-node memory requires graph_atomic_numbers")
            heavy = atomic_numbers.reshape(-1).to(nodes.device).gt(1)
            nodes = nodes[heavy]
            batch = batch[heavy]

        dense_nodes, valid = to_dense_batch(nodes, batch)
        if self.graph_token_count == 0:
            if self.graph_topology:
                external_indices = torch.cat(
                    [item[1] for item in alignment], dim=0)
                rwse = data["molspectra_rwse"][external_indices]
                nodes = (
                    nodes
                    + self.graph_rwse_projection(
                        self.graph_rwse_norm(rwse)))
                dense_nodes, valid = to_dense_batch(nodes, batch)

                batch_size, max_nodes = valid.shape
                shortest_path = torch.full(
                    (batch_size, max_nodes, max_nodes),
                    self.graph_topology_block.max_distance,
                    dtype=torch.long,
                    device=nodes.device,
                )
                for graph_id, item in enumerate(alignment):
                    _, _, local_heavy, count, pair_offset = item
                    pair_count = count * count
                    full_spd = data["molspectra_spd_flat"][
                        pair_offset:pair_offset + pair_count].reshape(
                            count, count)
                    heavy_spd = full_spd.index_select(
                        0, local_heavy).index_select(1, local_heavy)
                    heavy_count = len(local_heavy)
                    shortest_path[
                        graph_id, :heavy_count, :heavy_count] = heavy_spd
                dense_nodes = self.graph_topology_block(
                    dense_nodes, valid, shortest_path)
            memory = self.graph_memory_norm(dense_nodes)
            return pooled, memory, ~valid

        queries = self.graph_queries.expand(dense_nodes.shape[0], -1, -1)
        normalized_nodes = self.graph_memory_norm(dense_nodes)
        memory = self.graph_pool(
            self.graph_query_norm(queries),
            normalized_nodes,
            normalized_nodes,
            key_padding_mask=~valid,
            need_weights=False,
        )[0] + queries
        memory_mask = torch.zeros(
            memory.shape[:2], dtype=torch.bool, device=memory.device)
        return pooled, memory, memory_mask

    def _loss(self, prediction, target, mask):
        prediction = prediction.clamp(min=0) * mask
        target = target.clamp(min=0) * mask
        mask_float = mask.to(prediction.dtype)
        mse = (((prediction - target).square() * mask_float).sum(dim=-1)
                / mask_float.sum(dim=-1).clamp(min=1)).mean()
        if self.slope_loss_weight:
            # Match first differences per pixel over the entire spectrum.
            # Never bridge missing regions; normalize within each sample.
            valid = mask[..., 1:].bool() & mask[..., :-1].bool()
            residual = ((prediction[..., 1:] - prediction[..., :-1])
                        - (target[..., 1:] - target[..., :-1]))
            slope = (residual.square() * valid).sum(dim=-1)
            slope = (slope / valid.sum(dim=-1).clamp(min=1)).mean()
            mse = mse + self.slope_loss_weight * slope
        if self.seam_loss_weight == 0:
            return mse
        # Right-hand pixel indices of the 63 patch seams. Do not penalize
        # genuine slopes: match target differences instead of forcing zero.
        right = torch.arange(self.patch_size, self.seq_len,
                             self.patch_size, device=prediction.device)
        valid = mask[..., right].bool() & mask[..., right - 1].bool()
        residual = ((prediction[..., right] - prediction[..., right - 1])
                    - (target[..., right] - target[..., right - 1]))
        seam = (residual.square() * valid).sum(dim=-1)
        seam = (seam / valid.sum(dim=-1).clamp(min=1)).mean()
        return mse + self.seam_loss_weight * seam

    def forward(self, data, return_loss=True, **kwargs):
        modality, harmonic, target = self._select_spectra(data)
        patches = harmonic.unfold(-1, self.patch_size, self.patch_size)
        tokens = self.patch_projection(patches) + self.position_embedding
        condition = (
            self.modality_embedding(modality)
            + self.metadata_encoder(data, tokens))

        memory = None
        memory_mask = None
        if self.graph_encoder is not None:
            pooled, memory, memory_mask = self._graph_memory(data)
            if self.graph_mode == "global_residual":
                expanded = pooled.unsqueeze(1).expand(
                    -1, self.num_patches, -1)
                gate = self.graph_residual_gate(
                    torch.cat((tokens, expanded), dim=-1))
                tokens = (
                    tokens
                    + gate * self.graph_residual(pooled).unsqueeze(1))

        for block in self.blocks:
            tokens = block(tokens, condition, memory, memory_mask)
        logits = self.output_head(
            self.final_norm(tokens, condition)).reshape(-1, self.seq_len)
        prediction = logits.clamp(min=0)

        result = {"hidden_states": prediction}
        for task in ("exp_ir", "exp_raman"):
            if task in data:
                result[task] = prediction
        if not return_loss or target is None:
            return result

        finite = torch.isfinite(target)
        mask = finite
        if "mask" in data:
            mask = mask & data["mask"].reshape_as(target).bool()
        target = torch.where(finite, target, torch.zeros_like(target))
        loss = self._loss(prediction, target, mask)
        result["loss"] = loss
        for task in ("exp_ir", "exp_raman"):
            if task in data:
                result[f"{task}_loss"] = loss
        return result


def _build(variant_code, metadata_fields=(), graph_mode="none", **kwargs):
    """Build one protocol-controlled six-layer, patch-16 HarmoNet."""
    kwargs.pop("num_layers", None)
    kwargs.pop("patch_size", None)
    return HarmoNet(
        metadata_fields=metadata_fields,
        graph_mode=graph_mode,
        num_layers=6,
        patch_size=16,
        variant_code=variant_code,
        **kwargs,
    )


# Data representation ablation.
@register_model
def harmonet_theory(**kwargs):
    return _build(1, (), **kwargs)


@register_model
def harmonet_phase(**kwargs):
    return _build(2, PHASE, **kwargs)


@register_model
def harmonet_phase_preparation(**kwargs):
    return _build(3, PHASE_PREPARATION, **kwargs)


@register_model
def harmonet_phase_preparation_matrix(**kwargs):
    return _build(4, MAIN_METADATA, **kwargs)


@register_model
def harmonet_graph(**kwargs):
    """Inject a gated pooled-graph residual before the Transformer."""
    return _build(
        8, MAIN_METADATA, graph_mode="global_residual", **kwargs)


# Graph--spectrum interaction and graph-memory granularity.
@register_model
def harmonet_graph_crossattn_tokens4(**kwargs):
    """Cross-attend to four learned-query pooled graph tokens per layer."""
    return _build(
        10, MAIN_METADATA, graph_mode="crossattn",
        graph_token_count=4, **kwargs)


def _register_graph_token_factory(name, variant_code, token_count):
    def factory(**kwargs):
        return _build(
            variant_code, MAIN_METADATA, graph_mode="crossattn",
            graph_token_count=token_count, **kwargs)

    factory.__name__ = name
    factory.__qualname__ = name
    globals()[name] = register_model(factory)


_register_graph_token_factory("harmonet_graph_crossattn_tokens1", 17, 1)
_register_graph_token_factory("harmonet_graph_crossattn_tokens2", 18, 2)
_register_graph_token_factory("harmonet_graph_crossattn_tokens8", 20, 8)
_register_graph_token_factory("harmonet_graph_crossattn_tokens16", 21, 16)
_register_graph_token_factory("harmonet_graph_crossattn_all_nodes", 22, 0)


@register_model
def harmonet_graph_crossattn_all_heavy_nodes(**kwargs):
    """Cross-attend to every non-hydrogen atom; the selected final model."""
    return _build(
        23, MAIN_METADATA, graph_mode="crossattn",
        graph_token_count=0, graph_heavy_only=True, **kwargs)


@register_model
def harmonet_graph_crossattn_all_heavy_nodes_seam(**kwargs):
    """Selected architecture with MSE + 0.1 * masked seam-difference MSE.

    Fixed weight is part of this factory's reproducible training protocol.
    No smoothing or extra parameters are introduced at inference time.
    """
    kwargs.pop("seam_loss_weight", None)
    kwargs.pop("slope_loss_weight", None)
    return _build(
        31, MAIN_METADATA, graph_mode="crossattn",
        graph_token_count=0, graph_heavy_only=True,
        seam_loss_weight=0.1, **kwargs)


@register_model
def harmonet_graph_crossattn_all_heavy_nodes_no_metadata_seam(**kwargs):
    """SEAM fine-tuning control with harmonic, graph and modality inputs only."""
    kwargs.pop("seam_loss_weight", None)
    kwargs.pop("slope_loss_weight", None)
    return _build(
        33, (), graph_mode="crossattn",
        graph_token_count=0, graph_heavy_only=True,
        seam_loss_weight=0.1, **kwargs)


@register_model
def harmonet_graph_crossattn_all_heavy_nodes_slope(**kwargs):
    """MSE + 0.1 * full-spectrum first-difference MSE, without seam weighting.

    Differences use the fixed spectral grid in pixel units. This matches
    target slopes rather than penalizing real peaks; inference is unchanged.
    """
    kwargs.pop("seam_loss_weight", None)
    kwargs.pop("slope_loss_weight", None)
    return _build(
        32, MAIN_METADATA, graph_mode="crossattn",
        graph_token_count=0, graph_heavy_only=True,
        seam_loss_weight=0.0, slope_loss_weight=0.1, **kwargs)


@register_model
def harmonet_graph_crossattn_all_heavy_nodes_no_metadata(**kwargs):
    """Harmonic + heavy-atom graph input without scientific metadata.

    This is the input-complementarity control for the selected final model:
    architecture, harmonic spectrum, graph encoder, all-heavy-node memory,
    layer-wise cross-attention, modality conditioning, and loss are unchanged.
    Only phase/preparation/matrix conditioning is removed.
    """
    return _build(
        24, (), graph_mode="crossattn",
        graph_token_count=0, graph_heavy_only=True, **kwargs)


@register_model
def harmonet_graph_crossattn_all_heavy_nodes_no_theory(**kwargs):
    """Matched graph + metadata control without a harmonic-spectrum input.

    The selected final architecture, all-heavy-node memory, layer-wise
    cross-attention, scientific metadata, modality condition, positional
    spectral queries, output head, and loss are unchanged.  Only the
    molecule-specific harmonic intensities are replaced by zeros.
    """
    return _build(
        29, MAIN_METADATA, graph_mode="crossattn",
        graph_token_count=0, graph_heavy_only=True,
        use_harmonic_input=False, **kwargs)


@register_model
def harmonet_graph_crossattn_all_heavy_nodes_no_theory_no_metadata(**kwargs):
    """Matched graph-only control for the selected HarmoNet architecture.

    Heavy-atom graph memory, layer-wise cross-attention, modality condition,
    positional spectral queries, output head, and loss remain unchanged.  The
    model neither reads the molecule-specific harmonic spectrum nor injects
    phase/preparation/matrix metadata.
    """
    return _build(
        30, (), graph_mode="crossattn",
        graph_token_count=0, graph_heavy_only=True,
        use_harmonic_input=False, **kwargs)


# Graph-representation ablations.  Each changes exactly one component of the
# selected all-heavy-node model while preserving spectral depth, metadata,
# graph--spectrum cross-attention, output head, and raw masked-MSE objective.
@register_model
def harmonet_graph_crossattn_all_heavy_nodes_topology(**kwargs):
    """Add 20-step RWSE and one SPD-biased global graph-attention block."""
    return _build(
        25, MAIN_METADATA, graph_mode="crossattn",
        graph_token_count=0, graph_heavy_only=True,
        graph_topology=True, **kwargs)


@register_model
def harmonet_graph_crossattn_all_heavy_nodes_rich_features(**kwargs):
    """Fuse SpecGNN's 99-D and MolSpectra's 62-D atom descriptors."""
    return _build(
        26, MAIN_METADATA, graph_mode="crossattn",
        graph_token_count=0, graph_heavy_only=True,
        graph_rich_features=True, **kwargs)


@register_model
def harmonet_graph_crossattn_all_heavy_nodes_gine6(**kwargs):
    """Increase the molecular encoder from three to six GINE layers."""
    return _build(
        27, MAIN_METADATA, graph_mode="crossattn",
        graph_token_count=0, graph_heavy_only=True,
        graph_layers=6, **kwargs)


@register_model
def harmonet_graph_crossattn_all_heavy_nodes_topology_rich_gine6(**kwargs):
    """Combine all three graph-representation improvements."""
    return _build(
        28, MAIN_METADATA, graph_mode="crossattn",
        graph_token_count=0, graph_heavy_only=True,
        graph_layers=6, graph_rich_features=True,
        graph_topology=True, **kwargs)
