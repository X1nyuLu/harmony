import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_add_pool
from e3nn import o3
from e3nn.io import CartesianTensor


from .equiformerV3_modules.edge_rot_mat import init_edge_rot_mat
from .equiformerV3_modules.envelope import PolynomialEnvelope
from .equiformerV3_modules.so3 import (
    SO3Rotation,
    SO3Linear
)
from .equiformerV3_modules.radial_function import (
    GaussianSmearing,
    RadialFunction
)
from .equiformerV3_modules.layer_norm import (
    EquivariantLayerNorm,
    EquivariantSeparableLayerNorm,
    EquivariantMergeLayerNorm,
    RMSNorm,
    get_normalization_layer
)
from .equiformerV3_modules.transformer_block import (
    EquivariantGraphAttention,
    FeedForwardNetwork,
    TransBlockV3,
)
from .equiformerV3_modules.input_block import EdgeDegreeEmbedding
from .equiformerV3_modules.output_block import (
    ScalarFeedForwardNetwork,
    FeedForwardNetworkStressHead,
    EquivariantGraphAttentionStressHead
)

from .equiformerV3_modules.modules import BaseModel
from . import register_model

from utils.dataloader import l3convert

_LOSS_FNS = {'mse': nn.MSELoss, 'smoothl1': nn.SmoothL1Loss, 'l1': nn.L1Loss}

# l: tensor rank (0=scalar … 3=rank-3)
# scatter: global_add_pool for graph-level output
# symmetric: whether the tensor is symmetric
# grad_src: if set, this task is derived via autograd from grad_src
TASK_META = {
    # direct prediction
    'energy':       {'l': 0, 'scatter': True,  'symmetric': True},
    'dipole':       {'l': 1, 'scatter': True,  'symmetric': True},
    'polar':        {'l': 2, 'scatter': True,  'symmetric': True},
    'quadrupole':   {'l': 2, 'scatter': True,  'symmetric': True},
    'octapole':     {'l': 3, 'scatter': True,  'symmetric': True},
    'hyperpolar':   {'l': 3, 'scatter': True,  'symmetric': True},

    # auto-grad prediction
    'forces':       {'l': 1, 'scatter': False, 'symmetric': True,  'grad_src': 'energy'},
    'Hi':           {'l': 2, 'scatter': False, 'symmetric': True,  'grad_src': 'energy'},
    'Hij':          {'l': 2, 'scatter': False, 'symmetric': False, 'grad_src': 'energy'},
    'dedipole':     {'l': 2, 'scatter': False, 'symmetric': False, 'grad_src': 'dipole'},
    'depolar':      {'l': 3, 'scatter': False, 'symmetric': False, 'grad_src': 'polar'},
}


class Irreps2Cartesian(nn.Module):
    """SO(3) irreps → Cartesian tensor converter (rank ≤ 3).

    Channel layout on dim=1:  0e[0]  1o[1:4]  2e[4:9]  3o[9:16]  …
    Only the change-of-basis matrices are kept as registered buffers;
    ``CartesianTensor`` / ``ReducedTensorProducts`` are discarded after init.
    """

    def __init__(self):
        super().__init__()
        for key, formula in [
            ("l2",  "ij"),              # 1×0e+1×1o+1×2e → 3×3
            ("l2s", "ij=ji"),           # 1×0e+1×2e       → 3×3  sym
            ("l3",  "ijk=ikj"),         # 2×1o+1×2e+1×3o → 3×3×3  j↔k
            ("l3s", "ijk=jik=ikj"),     # 1×1o+1×2e+1×3o → 3×3×3  fully sym
        ]:
            ct = CartesianTensor(formula)
            self.register_buffer(f"cob_{key}", ct.reduced_tensor_products().change_of_basis)

    # ------------------------------------------------------------------
    def forward(self, irreps, l, symmetric=True):
        if l <= 1:
            return irreps

        if l == 2:
            cob = self.cob_l2s if symmetric else self.cob_l2
            if symmetric:
                irreps = torch.cat([irreps.narrow(1, 0, 1), irreps.narrow(1, 4, 5)], dim=1) # 1x0e+1x1o+1x2e -> 1x0e+1x2e
            return torch.einsum("ni,ijk->njk", irreps, cob)

        if l == 3:
            cob = self.cob_l3s if symmetric else self.cob_l3
            if symmetric:
                irreps = torch.cat([irreps.narrow(1, 0, 3), irreps.narrow(1, 11, 7)], dim=1)  # 2x1o+1x2e+1x3e -> 1x1o+1x3o
            return torch.einsum("ni,ijkl->njkl", irreps, cob)

        raise ValueError(f"Unsupported l={l}")


class EquiformerV3(BaseModel):
    """
    Args:
        use_pbc (bool):         Use periodic boundary conditions
        use_pbc_single (bool, optional):    Process batch PBC graphs one at a time.
                                            This argument is set to True when training on MPTraj.
        otf_graph (bool):       Compute graph On The Fly (OTF)

        regress_forces (bool):  (vestigial in V3 — force prediction is controlled by ``grad_props``)
        regress_stress (bool):  (vestigial in V3 — stress prediction is controlled by ``grad_props``)
        direct_prediction (bool):   Whether to use direct methods to predict forces and stress

        max_neighbors (int):    Maximum number of neighbors per atom
        max_radius (float):     Maximum distance between nieghboring atoms in Angstroms
        num_radial_basis (int): Number of radial basis functions
        max_num_elements (int): Maximum atomic number

        num_layers (int):           Number of layers in the GNN
        num_channels (int):         Number of channels in node embeddings
        attn_hidden_channels (int): Number of hidden channels in equivariant graph attention
        num_heads (int):            Number of attention heads
        attn_alpha_channels (int):  Number of channels for alpha vector in each attention head
        attn_value_channels (int):  Number of channels for value vector in each attention head
        ffn_hidden_channels (int):  Number of hidden channels in feedforward network
        norm_type (str):            Type of normalization layer
                                    (['sep_layer_norm', 'merge_layer_norm',
                                    'merge_layer_norm_attn_rms_norm', 'merge_rms_norm'])

        lmax (int):                 Maximum degrees (l)
        mmax (int):                 Maximum order (m)
        attn_grid_resolution_list (list:int):
                                    Grid resolution list in class `SO3Grid` in attention
        ffn_grid_resolution_list (list:int):
                                    Grid resolution list in class `SO3Grid` in feedforward network

        edge_channels (int):                Number of channels for edge-wise invariant features
        use_atom_edge_embedding (bool):     Whether to use atomic embedding along with relative distance for edge scalar features
        use_envelope (bool):        Whether to apply an envelope function to attention

        attn_activation (str):      Type of activation function in equivariant graph attention
        use_attn_renorm (bool):     Whether to re-normalize attention weights
        use_add_merge (bool):       Default: False
                                    If True, use addition to merge the source/target node features instead of concat,
                                    which can save 2x compute when rotating with Wigner-D matrices.
        use_rad_l_parametrization (bool):
                                    Default: True
                                    If True, all the m components within the same type-L vector will share the same
                                    weight from the radial function.
        softcap (float):            Default: None
                                    If not None, use soft capping to limit the range of attention logits to
                                    [- `softcap`, + `softcap`].
        attn_eps (float):           Default: 1e-16
                                    Epsilon value used in the softmax operation of attention
        ffn_activation (str):       Type of activation function for feedforward network
        use_grid_mlp (bool):        If `True`, use projecting to grids and performing MLPs for FFNs.

        use_gate_force_head (bool): If `True`, use `GateActivation` in the equivariant attention of the force prediction head.

        alpha_drop (float):         Dropout rate for the hidden features in non-linear MLP attention
        attn_mask_rate (float):     Mask rate for neighbors considered in attention
        attn_weights_drop (float):  Dropout rate for attention weights
        value_drop (float):         Dropout rate for the hidden features in non-linear value vectors
        drop_path_rate (float):     Drop path rate
        proj_drop (float):          Dropout rate for outputs of attention and FFN in Transformer blocks
        ffn_drop (float):           Dropout rate for the hidden features in FFN
        use_head_reg (bool):        Whether to apply regularization to output head (dummy argument for backend compatibility)

        gradient_checkpointing_block_list (list):
                                    A list indicating which block we apply gradient/activation checkpointing to save memory.

        avg_num_nodes (float):   Normalization factor for sum aggregation over nodes
        avg_degree (float):      Normalization factor for sum aggregation over edges

        enforce_max_neighbors_strictly (bool):      When edges are subselected based on the `max_neighbors` arg, arbitrarily select amongst equidistant / degenerate edges to have exactly the correct number.
    """
    def __init__(
        self,

        use_pbc=False,
        use_pbc_single=False,
        otf_graph=True,

        regress_forces=False,
        regress_stress=False,
        direct_prediction=True,

        max_neighbors=300,
        max_radius=6.0,
        num_radial_basis=64,
        max_num_elements=128,

        num_layers=7,
        num_channels=128,
        attn_hidden_channels=32,
        num_heads=8,
        attn_alpha_channels=64,
        attn_value_channels=16,
        ffn_hidden_channels=512,
        norm_type='merge_layer_norm',

        lmax=4,
        mmax=2,
        attn_grid_resolution_list=[14, 8],
        ffn_grid_resolution_list=[14, 14],

        edge_channels=128,
        use_atom_edge_embedding=True,
        use_envelope=True,

        attn_activation='sep-merge_gates2_swiglu_mem',
        use_attn_renorm=True,
        use_add_merge=False,
        use_rad_l_parametrization=True,
        softcap=None,
        attn_eps=1e-16,
        ffn_activation='sep-merge_gates2_swiglu',
        use_grid_mlp=True,

        use_gate_force_head=True,

        alpha_drop=0.0,
        attn_mask_rate=0.0,
        attn_weights_drop=0.1,
        value_drop=0.0,
        drop_path_rate=0.05,
        proj_drop=0.0,
        ffn_drop=0.0,
        use_head_reg=False,

        gradient_checkpointing_block_list=None,

        avg_num_nodes=1,
        avg_degree=1,

        enforce_max_neighbors_strictly=True,

        task=None,
        s2_multi_body=False,
        loss_weights=None,
        lossfn='mse',
        cartesian=False, # whether calculating loss within cartesian zone
        grad_props=None,
        **kwargs
    ):
        super().__init__()

        self.use_pbc = use_pbc
        self.use_pbc_single = use_pbc_single
        self.otf_graph = otf_graph

        self.regress_forces = regress_forces
        self.regress_stress = regress_stress
        self.direct_prediction = False if grad_props is not None else True

        self.max_neighbors = max_neighbors
        self.max_radius = max_radius
        self.cutoff = max_radius
        self.num_radial_basis = num_radial_basis
        self.max_num_elements = max_num_elements

        self.num_layers = num_layers
        self.num_channels = num_channels
        self.attn_hidden_channels = attn_hidden_channels
        self.num_heads = num_heads
        self.attn_alpha_channels = attn_alpha_channels
        self.attn_value_channels = attn_value_channels
        self.ffn_hidden_channels = ffn_hidden_channels
        self.norm_type = norm_type

        self.lmax = lmax
        self.mmax = mmax
        self.attn_grid_resolution_list = attn_grid_resolution_list
        self.ffn_grid_resolution_list = ffn_grid_resolution_list

        self.edge_channels = edge_channels
        self.use_atom_edge_embedding = use_atom_edge_embedding
        self.use_envelope = use_envelope

        self.attn_activation = attn_activation
        self.use_attn_renorm = use_attn_renorm
        self.use_add_merge = use_add_merge
        self.use_rad_l_parametrization = use_rad_l_parametrization
        self.softcap = softcap
        self.attn_eps = attn_eps
        self.ffn_activation = ffn_activation
        self.use_grid_mlp = use_grid_mlp

        self.use_gate_force_head = use_gate_force_head

        self.alpha_drop = alpha_drop
        self.attn_mask_rate = attn_mask_rate
        self.attn_weights_drop = attn_weights_drop
        self.value_drop = value_drop
        self.drop_path_rate = drop_path_rate
        self.proj_drop = proj_drop
        self.ffn_drop = ffn_drop
        self.use_head_reg = use_head_reg

        self.gradient_checkpointing_block_list = gradient_checkpointing_block_list
        if self.gradient_checkpointing_block_list is not None:
            assert len(self.gradient_checkpointing_block_list) == self.num_layers
        else:
            self.gradient_checkpointing_block_list = [0] * self.num_layers

        self.avg_num_nodes = avg_num_nodes
        self.avg_degree = avg_degree

        self.enforce_max_neighbors_strictly = enforce_max_neighbors_strictly

        self.task = task
        self.task_list = task.split('-')
        self.loss_weights = {} if loss_weights is None else loss_weights
        self.cartesian = cartesian
        self.s2_multi_body = s2_multi_body
        self.grad_props = grad_props.split('-') if grad_props is not None else grad_props

        self.irreps2cartesian = Irreps2Cartesian()

        if lossfn not in _LOSS_FNS:
            raise ValueError(f'Unknown lossfn: {lossfn}')
        self.lossfn = _LOSS_FNS[lossfn]()

        # Atom-type embedding
        self.sphere_embedding = torch.nn.Embedding(self.max_num_elements, self.num_channels)

        # Radial basis function
        self.distance_expansion = GaussianSmearing(
            0.0,
            self.cutoff,
            self.num_radial_basis,
            2.0,
        )
        edge_input_channels = int(self.distance_expansion.num_output)

        # The sizes of radial functions (input channels and 2 hidden channels)
        self.edge_channels_list = [edge_input_channels] + [self.edge_channels] * 2

        # Envelope function
        self.envelope_func = PolynomialEnvelope(
            cutoff=self.cutoff,
            exponent=5
        ) if self.use_envelope else None

        # Computing Wigner-D matrices
        self.so3_rotation = SO3Rotation(self.lmax, self.mmax, use_rotation_mask=(not self.direct_prediction))

        # Edge-degree embedding
        self.edge_degree_embedding = EdgeDegreeEmbedding(
            num_channels=self.num_channels,
            lmax=self.lmax,
            mmax=self.mmax,
            so3_rotation=self.so3_rotation,
            max_num_elements=self.max_num_elements,
            edge_channels_list=self.edge_channels_list,
            use_atom_edge_embedding=self.use_atom_edge_embedding,
            rescale_factor=self.avg_degree
        )

        # Transformer block
        self.blocks = torch.nn.ModuleList()
        for i in range(self.num_layers):
            if self.gradient_checkpointing_block_list[i] == 1:
                attn_activation = self.attn_activation.replace('_mem', '')
                ffn_activation  = self.ffn_activation.replace('_mem', '')
            else:
                attn_activation = self.attn_activation
                ffn_activation  = self.ffn_activation
            block_config_dict = dict(
                num_in_channels=self.num_channels,
                attn_hidden_channels=self.attn_hidden_channels,
                num_heads=self.num_heads,
                attn_alpha_channels=self.attn_alpha_channels,
                attn_value_channels=self.attn_value_channels,
                ffn_hidden_channels=self.ffn_hidden_channels,
                num_out_channels=self.num_channels,
                lmax=self.lmax,
                mmax=self.mmax,
                so3_rotation=self.so3_rotation,
                attn_grid_resolution_list=self.attn_grid_resolution_list,
                ffn_grid_resolution_list=self.ffn_grid_resolution_list,
                max_num_elements=self.max_num_elements,
                edge_channels_list=self.edge_channels_list,
                use_atom_edge_embedding=self.use_atom_edge_embedding,
                attn_activation=attn_activation,
                use_attn_renorm=self.use_attn_renorm,
                use_add_merge=self.use_add_merge,
                use_rad_l_parametrization=self.use_rad_l_parametrization,
                softcap=self.softcap,
                attn_eps=self.attn_eps,
                ffn_activation=ffn_activation,
                use_grid_mlp=self.use_grid_mlp,
                norm_type=self.norm_type,
                alpha_drop=self.alpha_drop,
                attn_mask_rate=self.attn_mask_rate,
                attn_weights_drop=attn_weights_drop,
                value_drop=self.value_drop,
                drop_path_rate=self.drop_path_rate,
                proj_drop=self.proj_drop,
                ffn_drop=self.ffn_drop,
                s2_multi_body=self.s2_multi_body,
            )
            block_class = TransBlockV3
            self.blocks.append(block_class(**block_config_dict))

        # Output blocks for energy and forces (and optionally stress)
        self.norm = get_normalization_layer(
            self.norm_type,
            lmax=self.lmax,
            num_channels=self.num_channels
        )

        self.output_head = nn.ModuleDict()
        if self.grad_props:
            for grad_prop in self.grad_props:
                grad_src = TASK_META[grad_prop]['grad_src']
                self.output_head[grad_src] = self._build_output_head(grad_src)
        else:
            for task_name in self.task_list:
                self.output_head[task_name] = self._build_output_head(task_name)

        self.apply(self._init_weights)


    def _forward_edge(
        self,
        edge_distance,
        edge_distance_vec
    ):
        # Compute 3x3 rotation matrix per edge
        edge_rot_mat = self._init_edge_rot_mat(edge_distance_vec)

        # Compute Wigner-D matrices
        self.so3_rotation.set_wigner(edge_rot_mat)

        # Envelope function
        edge_envelope_weight = self.envelope_func(edge_distance) if self.envelope_func is not None else None

        # Radial basis function
        edge_distance = self.distance_expansion(edge_distance)

        return edge_distance, edge_envelope_weight


    def _forward_embedding(
        self,
        atomic_numbers,
        edge_distance,
        edge_index,
        edge_envelope_weight
    ):
        num_atoms = len(atomic_numbers)

        # Initialize node embedding
        x = torch.zeros(
            (
                num_atoms,
                ((self.lmax + 1) ** 2),
                self.num_channels
            ),
            device=self.device,
            dtype=self.dtype
        )

        # Atom-type embedding
        atom_embedding = self.sphere_embedding(atomic_numbers)
        x[:, 0, :] = atom_embedding

        # Edge-degree embedding
        edge_degree = self.edge_degree_embedding(
            atomic_numbers,
            edge_distance,
            edge_index,
            edge_envelope_weight
        )
        x = x + edge_degree

        return x


    def _forward_blocks(
        self,
        x,
        source_atomic_numbers,
        target_atomic_numbers,
        edge_distance,
        edge_index,
        edge_envelope_weight,
        batch
    ):
        # Transformer blocks
        for i in range(self.num_layers):
            if self.gradient_checkpointing_block_list[i] == 0:
                x = self.blocks[i](
                    x,
                    source_atomic_numbers,
                    target_atomic_numbers,
                    edge_distance,
                    edge_index,
                    edge_envelope_weight,
                    batch,     # for GraphDropPath
                )
            elif self.gradient_checkpointing_block_list[i] == 1:
                x = torch.utils.checkpoint.checkpoint(
                    self.blocks[i],
                    x,
                    source_atomic_numbers,
                    target_atomic_numbers,
                    edge_distance,
                    edge_index,
                    edge_envelope_weight,
                    batch,     # for GraphDropPath
                    use_reentrant=False
                )
            else:
                raise ValueError

        # Final layer norm
        x = self.norm(x)
        x_scalar = x.narrow(1, 0, 1)
        x_scalar = x_scalar.view(x_scalar.shape[0], self.num_channels)
        return x_scalar, x


    def _forward_direct(self, data, return_loss):
        self.batch_size = len(data.natoms)
        self.dtype = data.pos.dtype
        self.device = data.pos.device

        (
            edge_index,
            edge_distance,
            edge_distance_vec,
            cell_offsets,
            _,  # cell offset distances
            neighbors,
        ) = self.generate_graph(data)

        atomic_numbers = data.x.long().squeeze()

        source_atomic_numbers = atomic_numbers[edge_index[0]]
        target_atomic_numbers = atomic_numbers[edge_index[1]]

        edge_distance, edge_envelope_weight = self._forward_edge(edge_distance, edge_distance_vec)
        x = self._forward_embedding(atomic_numbers, edge_distance, edge_index, edge_envelope_weight)
        x_scalar, x = self._forward_blocks(
            x,
            source_atomic_numbers,
            target_atomic_numbers,
            edge_distance,
            edge_index,
            edge_envelope_weight,
            data.batch
        )

        output_dict = {}
        total_loss = 0

        for task in self.task_list:
            outputs = self.direct_predict_task(
                task, x, source_atomic_numbers, target_atomic_numbers,
                edge_distance, edge_index, data.batch)

            output_dict[task] = outputs

            if return_loss:
                loss = self.compute_loss(task, outputs, data)
                weight = self.loss_weights.get(task, 1.0)
                output_dict[f"{task}_loss"] = loss
                total_loss += weight * loss

        if total_loss > 0:
            output_dict['loss'] = total_loss

        return output_dict

    def encode_nodes(self, data, return_equivariant=False):
        """Return backbone node embeddings without evaluating task heads.

        This public interface is used by downstream models such as the
        trainable HarmoNet mode encoder.  The scalar ``l=0`` channels are
        rotation invariant; the full SO(3) embedding can be requested for
        future equivariant adapters.
        """
        self.batch_size = len(data.natoms)
        self.dtype = data.pos.dtype
        self.device = data.pos.device
        edge_index, edge_distance, edge_distance_vec, _, _, _ = self.generate_graph(data)
        atomic_numbers = data.x.long().reshape(-1)
        source_atomic_numbers = atomic_numbers[edge_index[0]]
        target_atomic_numbers = atomic_numbers[edge_index[1]]
        edge_distance, edge_envelope_weight = self._forward_edge(
            edge_distance, edge_distance_vec)
        embedding = self._forward_embedding(
            atomic_numbers, edge_distance, edge_index, edge_envelope_weight)
        scalar, equivariant = self._forward_blocks(
            embedding,
            source_atomic_numbers,
            target_atomic_numbers,
            edge_distance,
            edge_index,
            edge_envelope_weight,
            data.batch,
        )
        return (scalar, equivariant) if return_equivariant else scalar


    def _forward_gradient(self, data, return_loss):
        """
            For gradient methods
        """
        self._grad_alive = 0
        self.batch_size = len(data.natoms)
        self.dtype = data.pos.dtype
        self.device = data.pos.device

        data.pos.requires_grad_(True)

        direct_tasks  = list(dict.fromkeys([TASK_META[t]['grad_src'] for t in self.grad_props]))
        derived_tasks = [t for t in self.grad_props]

        (
            edge_index,
            edge_distance,
            edge_distance_vec,
            cell_offsets,
            _,  # cell offset distances
            neighbors,
        ) = self.generate_graph(data)

        edge_src, edge_dst = edge_index

        # if 'Hi' in self.grad_props or 'Hij' in self.grad_props:
        pos_a = data.pos.clone()
        pos_b = data.pos.clone()
        pos_i = pos_a[edge_src]
        pos_j = pos_b[edge_dst]
        edge_distance_vec = pos_i - pos_j
        edge_distance = edge_distance_vec.norm(dim=-1)

        atomic_numbers = data.x.long().squeeze()
        source_atomic_numbers = atomic_numbers[edge_index[0]]
        target_atomic_numbers = atomic_numbers[edge_index[1]]

        edge_distance, edge_envelope_weight = self._forward_edge(edge_distance, edge_distance_vec)
        x = self._forward_embedding(atomic_numbers, edge_distance, edge_index, edge_envelope_weight)
        x_scalar, x = self._forward_blocks(
            x,
            source_atomic_numbers,
            target_atomic_numbers,
            edge_distance,
            edge_index,
            edge_envelope_weight,
            data.batch
        )

        output_dict = {}
        total_loss = 0

        # ---------- 1) direct prediction ----------
        for task in direct_tasks:
            outputs = self.direct_predict_task(
                task, x, source_atomic_numbers, target_atomic_numbers,
                edge_distance, edge_index, data.batch,
            )
            output_dict[task] = outputs

            # Keep intermediate output head alive for DDP when its loss is skipped
            if task not in self.task_list:
                self._grad_alive = self._grad_alive + (outputs * 0).sum()

            if return_loss and task in data and task in self.task_list:
                loss = self.compute_loss(task, outputs, data)
                weight = self.loss_weights.get(task, 1.0)
                output_dict[f"{task}_loss"] = loss
                total_loss = total_loss + weight * loss


        # ---------- 2) gradient ----------
        for task in derived_tasks:
            meta = TASK_META[task]

            src_tensor = output_dict[meta['grad_src']]
            if task == 'dedipole':
                outputs = self.grad_dipole(src_tensor, data.pos)
            elif task == 'depolar':
                # polar irreps → 3×3 Cartesian → gradient w.r.t. pos
                src_meta = TASK_META[meta['grad_src']]
                src_tensor = self.irreps2cartesian(src_tensor, src_meta['l'], src_meta['symmetric'])
                outputs = self.grad_polarizability(src_tensor, data.pos)
            elif task == 'Hi':
                outputs = self.grad_hess_ii(src_tensor, pos_a, pos_b)
            elif task == 'Hij':
                outputs = self.grad_hess_ij(src_tensor, pos_i, pos_j)
            elif task == 'forces':
                outputs = self.grad_force(src_tensor, data.pos)
            output_dict[task] = outputs

            if return_loss and task in data:
                loss = self.compute_loss(task, outputs, data)
                weight = self.loss_weights.get(task, 1.0)
                output_dict[f"{task}_loss"] = loss
                total_loss = total_loss + weight * loss

        if isinstance(total_loss, torch.Tensor):
            output_dict['loss'] = total_loss + self._grad_alive

        return output_dict


    def forward(self, data, return_loss=True):
        if not self.grad_props:
            outputs = self._forward_direct(data, return_loss=return_loss)
        else:
            outputs = self._forward_gradient(data, return_loss=return_loss)

        return outputs


    def _build_output_head(self, task):
        if task == "Hij":
            return EquivariantGraphAttention(
                    num_in_channels=self.num_channels,
                    num_hidden_channels=self.attn_hidden_channels,
                    num_heads=self.num_heads,
                    attn_alpha_channels=self.attn_alpha_channels,
                    attn_value_channels=self.attn_value_channels,
                    num_out_channels=1,
                    lmax=self.lmax,
                    mmax=self.mmax,
                    so3_rotation=self.so3_rotation,
                    grid_resolution_list=self.attn_grid_resolution_list,
                    max_num_elements=self.max_num_elements,
                    edge_channels_list=self.edge_channels_list,
                    use_atom_edge_embedding=self.use_atom_edge_embedding,
                    activation=('sep_s2' if not self.use_gate_force_head else 'gate'),
                    use_attn_renorm=self.use_attn_renorm,
                    use_add_merge=self.use_add_merge,
                    use_rad_l_parametrization=self.use_rad_l_parametrization,
                    softcap=self.softcap,
                    eps=self.attn_eps,
                    alpha_drop=0.0,
                    attn_mask_rate=0.0,
                    attn_weights_drop=0.0,
                    value_drop=0.0
                    )

        output_channels = 1 if TASK_META[task]['l'] <= 2 else 2
        return FeedForwardNetwork(
            self.num_channels,
            self.attn_hidden_channels,
            output_channels,
            lmax=self.lmax,
            mmax=self.mmax,
            grid_resolution_list=self.attn_grid_resolution_list,
            activation=self.ffn_activation,
            use_grid_mlp=self.use_grid_mlp,
            dropout=self.ffn_drop,
        )

    def direct_predict_task(
        self,
        task,
        x,
        source_atomic_numbers, target_atomic_numbers,
        edge_distance,
        edge_index,
        batch,
    ):
        meta = TASK_META[task]

        # edge-level tensor
        if task == "Hij":
            outputs = self.output_head[task](
                x,
                source_atomic_numbers, target_atomic_numbers,
                edge_distance, edge_index,
                return_edge_message=True)

            outputs = outputs.narrow(1, 0, 9).squeeze(-1)
            return outputs

        # node / graph level tensor
        outputs = self.output_head[task](x)
        outputs = self.rank_extractors[meta['l']](outputs)

        if meta['scatter']:
            outputs = global_add_pool(outputs, batch)

        return outputs

    def compute_loss(self, task, outputs, data):
        """Align output/target formats, then apply the loss function.

        Gradient tasks always emit Cartesian tensors (autograd of a scalar
        w.r.t. positions).  Direct tasks emit irreps; if ``self.cartesian``
        is set they are converted to Cartesian before comparison.

        Per-atom normalization: for ``energy`` (an extensive scalar), both
        prediction and target are divided by ``data.natoms`` before the loss
        is computed, yielding a per-atom energy loss.  This makes the loss
        scale-invariant to molecule size and brings the energy/force loss
        ratio into line with standard MLIP practice (e.g. NequIP, MACE,
        EquiformerV1 on MD17 use 1:80 weight ratios), so literary weight
        settings are directly applicable.  All other tasks are unaffected.
        """
        meta = TASK_META[task]
        is_grad = self.grad_props is not None

        # ── resolve target per mode ────────────────────────────────
        if is_grad:
            target = data[task]
        elif self.cartesian:
            outputs = self.irreps2cartesian(outputs, meta['l'], meta['symmetric'])
            target = l3convert(data[task]) if task == 'depolar' else data[task]
        else:
            target = data[f"{task}_irreps"] if meta['l'] >= 2 else data[task]

        # ── per-atom normalization for extensive energy ────────────
        if task == 'energy' and hasattr(data, 'natoms') and data.natoms is not None:
            natoms = data.natoms.to(outputs.device).to(outputs.dtype)
            if outputs.dim() > natoms.dim():
                natoms = natoms.unsqueeze(-1)
            outputs = outputs / natoms
            target = target / natoms

        return self.lossfn(outputs, target)


    # Initialize the edge rotation matrics
    def _init_edge_rot_mat(self, edge_distance_vec):
        return init_edge_rot_mat(edge_distance_vec, use_rotation_mask=(not self.direct_prediction))


    @property
    def num_params(self):
        return sum(p.numel() for p in self.parameters())


    def _init_weights(self, m):
        if (isinstance(m, torch.nn.Linear)
            or isinstance(m, SO3Linear)
        ):
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, torch.nn.LayerNorm):
            torch.nn.init.constant_(m.bias, 0)
            torch.nn.init.constant_(m.weight, 1.0)
        elif (isinstance(m, RadialFunction)):
            m.apply(self._uniform_init_linear_weights)


    def _uniform_init_linear_weights(self, m):
        if isinstance(m, torch.nn.Linear):
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
            std = 1 / math.sqrt(m.in_features)
            torch.nn.init.uniform_(m.weight, -std, std)


    @torch.jit.ignore
    def no_weight_decay(self):
        no_wd_list = []
        named_parameters_list = [name for name, _ in self.named_parameters()]
        for module_name, module in self.named_modules():
            if (isinstance(module, torch.nn.Embedding)
                or isinstance(module, torch.nn.Linear)
                or isinstance(module, SO3Linear)
                or isinstance(module, torch.nn.LayerNorm)
                or isinstance(module, RMSNorm)
                or isinstance(module, EquivariantLayerNorm)
                or isinstance(module, EquivariantSeparableLayerNorm)
                or isinstance(module, EquivariantMergeLayerNorm)
            ):
                for parameter_name, _ in module.named_parameters():
                    if (isinstance(module, torch.nn.Linear)
                        or isinstance(module, SO3Linear)
                    ):
                        if 'weight' in parameter_name:
                            continue
                    global_parameter_name = module_name + '.' + parameter_name
                    assert global_parameter_name in named_parameters_list
                    no_wd_list.append(global_parameter_name)
        return set(no_wd_list)


# ============================================================================
#  Model configuration
# ============================================================================

# ── Production: direct-only (no grad variants) ────────────────────────────

_FLASH = dict(
    lmax=3, num_layers=3,
    num_channels=32, attn_hidden_channels=32, ffn_hidden_channels=32, edge_channels=32,
    num_heads=4, attn_alpha_channels=16, attn_value_channels=8,
    num_radial_basis=24, max_neighbors=50,
    use_add_merge=True, use_envelope=False, use_atom_edge_embedding=False,
    use_grid_mlp=True, use_attn_renorm=False,
    attn_weights_drop=0.0, drop_path_rate=0.0, proj_drop=0.0, ffn_drop=0.0,
)

_BASE = dict(
    lmax=4, mmax=2, num_layers=4,
    num_channels=128, attn_hidden_channels=64, ffn_hidden_channels=128, edge_channels=128,
    num_heads=4, attn_alpha_channels=64, attn_value_channels=16,
    num_radial_basis=512, max_neighbors=20, max_radius=12.0, max_num_elements=90,
    use_atom_edge_embedding=True, use_envelope=True, use_grid_mlp=True,
    use_add_merge=False, use_attn_renorm=True, use_rad_l_parametrization=True,
    attn_activation='sep-merge_gates2_swiglu_mem',
    ffn_activation='sep-merge_gates2_swiglu',
    attn_grid_resolution_list=[18, 14], ffn_grid_resolution_list=[18, 14],
    norm_type='merge_layer_norm', alpha_drop=0.1, attn_weights_drop=0.1,
    drop_path_rate=0.1, direct_prediction=True, use_gate_force_head=True,
)

# ── Ablation: both direct + grad variants ─────────────────────────────────
#
#   channel scaling ratios (relative to num_channels C):
#   attn_hidden = C/4,  attn_alpha = C/2,  attn_value = C/8,
#   ffn_hidden = C×4,   edge = C,          heads = 8
#
# 3 ablation axes:
#   Path A: fixed lmax=3, scale C,     depth=3
#   Path B: fixed C=128, scale depth,  lmax=3
#   Path C: fixed C=128, depth=6,      scale lmax
#
_ABLATION_CONFIGS = {
    # ── Path A: scale C (lmax=3, depth=3) ──────────────────────────────
    'equiformer_v3_l3_c32_d3':  {'num_layers': 3, 'lmax': 3,
        'num_channels': 32,  'attn_hidden_channels': 8,   'attn_alpha_channels': 16,
        'attn_value_channels': 4,  'ffn_hidden_channels': 128, 'edge_channels': 32},
    'equiformer_v3_l3_c48_d3':  {'num_layers': 3, 'lmax': 3,
        'num_channels': 48,  'attn_hidden_channels': 12,  'attn_alpha_channels': 24,
        'attn_value_channels': 6,  'ffn_hidden_channels': 192, 'edge_channels': 48},
    'equiformer_v3_l3_c64_d3':  {'num_layers': 3, 'lmax': 3,
        'num_channels': 64,  'attn_hidden_channels': 16,  'attn_alpha_channels': 32,
        'attn_value_channels': 8,  'ffn_hidden_channels': 256, 'edge_channels': 64},
    'equiformer_v3_l3_c96_d3':  {'num_layers': 3, 'lmax': 3,
        'num_channels': 96,  'attn_hidden_channels': 24,  'attn_alpha_channels': 48,
        'attn_value_channels': 12, 'ffn_hidden_channels': 384, 'edge_channels': 96},
    'equiformer_v3_l3_c128_d3': {'num_layers': 3, 'lmax': 3,
        'num_channels': 128, 'attn_hidden_channels': 32,  'attn_alpha_channels': 64,
        'attn_value_channels': 16, 'ffn_hidden_channels': 512, 'edge_channels': 128},

    # ── Path B: scale depth (C=128, lmax=3) ────────────────────────────
    'equiformer_v3_l3_c128_d4': {'num_layers': 4, 'lmax': 3,
        'num_channels': 128, 'attn_hidden_channels': 32, 'attn_alpha_channels': 64,
        'attn_value_channels': 16, 'ffn_hidden_channels': 512, 'edge_channels': 128},
    'equiformer_v3_l3_c128_d5': {'num_layers': 5, 'lmax': 3,
        'num_channels': 128, 'attn_hidden_channels': 32, 'attn_alpha_channels': 64,
        'attn_value_channels': 16, 'ffn_hidden_channels': 512, 'edge_channels': 128},
    'equiformer_v3_l3_c128_d6': {'num_layers': 6, 'lmax': 3,
        'num_channels': 128, 'attn_hidden_channels': 32, 'attn_alpha_channels': 64,
        'attn_value_channels': 16, 'ffn_hidden_channels': 512, 'edge_channels': 128},

    # ── Path C: scale lmax (C=128, depth=6) ────────────────────────────
    'equiformer_v3_l4_c128_d6': {'num_layers': 6, 'lmax': 4,
       'num_channels': 128, 'attn_hidden_channels': 32,  'attn_alpha_channels': 64,
        'attn_value_channels': 16, 'ffn_hidden_channels': 512, 'edge_channels': 128},
    'equiformer_v3_l5_c128_d6': {'num_layers': 6, 'lmax': 5,
        'num_channels': 128, 'attn_hidden_channels': 32,  'attn_alpha_channels': 64,
        'attn_value_channels': 16, 'ffn_hidden_channels': 512, 'edge_channels': 128},
    'equiformer_v3_l6_c128_d6': {'num_layers': 6, 'lmax': 6,
        'num_channels': 128, 'attn_hidden_channels': 32,  'attn_alpha_channels': 64,
        'attn_value_channels': 16, 'ffn_hidden_channels': 512, 'edge_channels': 128},

    # ── S2 multi-body variants ───────────────────────────────────────────
    'equiformer_v3_l6_c128_d6_s2': {'num_layers': 6, 'lmax': 6,
        'num_channels': 128, 'attn_hidden_channels': 32,  'attn_alpha_channels': 64,
        'attn_value_channels': 16, 'ffn_hidden_channels': 512, 'edge_channels': 128,
        's2_multi_body': True},
}


def _build_equiformer(variant=None, task=None, loss_weights=None,
                      lossfn="smoothl1", **kwargs):
    """Unified factory for all EquiformerV3 variants.

    ``variant`` selects an architecture preset.
    All remaining kwargs (including ``grad_props``, ``s2_multi_body``,
    ``cartesian``, ``max_radius``) are forwarded to ``EquiformerV3``.
    """
    _ALL_PRESETS = {'equiformer_v3_flash': _FLASH, 'equiformer_v3_base': _BASE,
                    **_ABLATION_CONFIGS}

    if variant is not None:
        if variant not in _ALL_PRESETS:
            raise ValueError(
                f"Unknown variant '{variant}'. "
                f"Available: {sorted(_ALL_PRESETS.keys())}"
            )
        arch = _ALL_PRESETS[variant]
        # preset provides defaults; explicit kwargs take precedence
        arch = {**arch, **kwargs}
    else:
        arch = kwargs

    return EquiformerV3(
        task=task,
        loss_weights=loss_weights,
        lossfn=lossfn,
        **arch,
    )


# ============================================================================
#  Model registration
# ============================================================================

def _make_factory(_n):
    def _factory(**kwargs):
        return _build_equiformer(variant=_n, **kwargs)
    _factory.__name__ = _n
    _factory.__doc__ = f"EqV3 preset: {_n}."
    return _factory

def _make_grad_factory(_base_name, _gname):
    def _factory(**kwargs):
        return _build_equiformer(
            variant=_base_name, cartesian=True, **kwargs)
    _factory.__name__ = _gname
    _factory.__doc__ = f"EqV3 grad preset: {_base_name} (cartesian=True)."
    return _factory

# Production models: direct-only
for _name in ['equiformer_v3_flash', 'equiformer_v3_base']:
    register_model(_make_factory(_name))

# Ablation models: direct + grad variants
for _name in _ABLATION_CONFIGS:
    register_model(_make_factory(_name))
    register_model(_make_grad_factory(_name, f"{_name}_grad"))
