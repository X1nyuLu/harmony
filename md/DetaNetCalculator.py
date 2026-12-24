"""SchNetPack calculator adapted from DetaNet-MD ``md/DetaNetCalculator.py``.

Loads this repo's energy / force / dipole / polar checkpoints instead of
upstream ``detanet_model`` factories.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Union

import torch
from schnetpack.md import System
from schnetpack.md.calculators import SchNetPackCalculator
from schnetpack.md.neighborlist_md import NeighborListMD

from .model_wrappers import (
    load_dipole_model_spk,
    load_energy_model_spk,
    load_force_model_spk,
    load_joint_ef_spk,
    load_polar_model_spk,
    load_single_checkpoint_ef_spk,
)
from .upstream_detanet import (
    load_upstream_qme14s_dipole,
    load_upstream_qme14s_energy_force,
)
from .mace_wrappers import load_mace_off23_ef

log = logging.getLogger(__name__)


class DetaNetCalculator(SchNetPackCalculator):
    """Multi-model calculator for classical / RPMD simulations.

    Parameters
    ----------
    model_files :
        Checkpoint paths in the order expected by ``required_properties``:

        * ``separate_energy_force=False`` (default upstream style):
          ``[ef_or_energy_force_pair..., dipole?, polar?]``
          When using this repo's **independent** energy+force weights, pass
          ``[energy_ckpt, force_ckpt, ...]`` and set
          ``separate_energy_force=True`` **or** pass a 2-path joint mode via
          ``joint_ef_files=(energy, force)`` (see below).

        * ``separate_energy_force=True`` (recommended for qme14s-sp):
          ``[energy_ckpt, force_ckpt, dipole_ckpt?, polar_ckpt?]``

    joint_ef_as_two_files :
        If True and ``separate_energy_force=False``, interpret the first **two**
        files as (energy_ckpt, force_ckpt) and wrap them as a joint ``(E, F)``
        model (matches DetaNet-MD ``model_to_props`` energy→0, forces→1).
    """

    def __init__(
        self,
        model_files: List[str],
        force_key: str,
        energy_unit: Union[str, float],
        position_unit: Union[str, float],
        neighbor_list: NeighborListMD,
        energy_key: str = None,
        stress_key: str = None,
        required_properties: List = None,
        property_conversion: Dict[str, Union[str, float]] = None,
        script_model: bool = False,
        separate_energy_force: bool = False,
        joint_ef_as_two_files: bool = True,
        joint_ef_single_file: bool = False,
        checkpoint_family: str = "harmony",
        mace_model: str = "medium",
        mace_default_dtype: str = "float32",
        device: Union[str, torch.device] = "cuda",
    ):
        if required_properties is None:
            required_properties = []
        if property_conversion is None:
            property_conversion = {}

        self.device = torch.device(device)
        self.separate_energy_force = separate_energy_force
        self.joint_ef_as_two_files = joint_ef_as_two_files
        self.joint_ef_single_file = joint_ef_single_file
        if checkpoint_family not in {
            "harmony", "detanet-md-qme14s", "mace-off23-qme14s-dipole",
        }:
            raise ValueError(f"unknown checkpoint_family={checkpoint_family!r}")
        self.checkpoint_family = checkpoint_family
        self.mace_model = str(mace_model)
        self.mace_default_dtype = mace_default_dtype
        self.model_to_props: List[List[tuple]] = []
        self.required_properties = list(required_properties)

        super().__init__(
            model_file=model_files,
            required_properties=required_properties,
            neighbor_list=neighbor_list,
            force_key=force_key,
            energy_unit=energy_unit,
            position_unit=position_unit,
            energy_key=energy_key,
            stress_key=stress_key,
            property_conversion=property_conversion,
            script_model=script_model,
        )
        # parent sets self.model from _prepare_model
        if not isinstance(self.model, torch.nn.ModuleList):
            self.models = torch.nn.ModuleList(
                self.model if isinstance(self.model, (list, tuple)) else [self.model]
            )
        else:
            self.models = self.model
        self.neighbor_list = neighbor_list

    def _prepare_model(self, model_files: List[str]):
        if isinstance(model_files, str):
            model_files = [model_files]

        if self.checkpoint_family == "detanet-md-qme14s":
            return self._prepare_upstream_qme14s(model_files)
        if self.checkpoint_family == "mace-off23-qme14s-dipole":
            return self._prepare_mace_off23(model_files)

        load_models = []
        file_idx = 0
        props = self.required_properties

        need_e = "energy" in props
        need_f = "forces" in props

        if need_e or need_f:
            if not self.separate_energy_force:
                if self.joint_ef_single_file and need_e and need_f:
                    m = load_single_checkpoint_ef_spk(
                        model_files[file_idx], self.device
                    )
                    load_models.append(m)
                    self.model_to_props.append(
                        [("energy", 0), ("forces", 1)]
                    )
                    file_idx += 1
                elif self.joint_ef_as_two_files and need_e and need_f:
                    # this-repo style: two independent ckpts as one joint model
                    e_ckpt = model_files[file_idx]
                    f_ckpt = model_files[file_idx + 1]
                    m = load_joint_ef_spk(e_ckpt, f_ckpt, self.device)
                    load_models.append(m)
                    pair = []
                    if need_e:
                        pair.append(("energy", 0))
                    if need_f:
                        pair.append(("forces", 1))
                    self.model_to_props.append(pair)
                    file_idx += 2
                else:
                    # single file that returns (E, F) or only forces — treat as joint loader
                    # using energy+force from same path only if one file given for both
                    if need_e and need_f and file_idx + 1 < len(model_files):
                        m = load_joint_ef_spk(
                            model_files[file_idx],
                            model_files[file_idx + 1],
                            self.device,
                        )
                        load_models.append(m)
                        self.model_to_props.append([("energy", 0), ("forces", 1)])
                        file_idx += 2
                    elif need_f:
                        m = load_force_model_spk(model_files[file_idx], self.device)
                        load_models.append(m)
                        self.model_to_props.append([("forces", 0)])
                        file_idx += 1
                    elif need_e:
                        m = load_energy_model_spk(model_files[file_idx], self.device)
                        load_models.append(m)
                        self.model_to_props.append([("energy", 0)])
                        file_idx += 1
            else:
                if need_e:
                    m = load_energy_model_spk(model_files[file_idx], self.device)
                    load_models.append(m)
                    self.model_to_props.append([("energy", 0)])
                    file_idx += 1
                if need_f:
                    m = load_force_model_spk(model_files[file_idx], self.device)
                    load_models.append(m)
                    self.model_to_props.append([("forces", 0)])
                    file_idx += 1

        if "dipole_moment" in props:
            m = load_dipole_model_spk(model_files[file_idx], self.device)
            load_models.append(m)
            self.model_to_props.append([("dipole_moment", 0)])
            file_idx += 1

        if "polarizability" in props:
            m = load_polar_model_spk(model_files[file_idx], self.device)
            load_models.append(m)
            self.model_to_props.append([("polarizability", 0)])
            file_idx += 1

        if file_idx > len(model_files):
            raise ValueError(
                f"Not enough model_files ({len(model_files)}) for "
                f"required_properties={props} (needed ≥ {file_idx})"
            )

        log.info(
            "DetaNetCalculator loaded %d model(s); map=%s",
            len(load_models),
            self.model_to_props,
        )
        return torch.nn.ModuleList(load_models)

    def _prepare_upstream_qme14s(self, model_files: List[str]):
        """Load the official QMe14S E/F and dipole checkpoints strictly."""
        props = self.required_properties
        unsupported = set(props).difference(
            {"energy", "forces", "dipole_moment"}
        )
        if unsupported:
            raise ValueError(
                "the active upstream QMe14S path supports gas-phase IR only; "
                f"unsupported properties={sorted(unsupported)}"
            )
        if ("energy" in props) != ("forces" in props):
            raise ValueError(
                "official ef7.pth must supply energy and forces together"
            )

        expected = int("energy" in props) + int("dipole_moment" in props)
        if len(model_files) != expected:
            raise ValueError(
                f"checkpoint_family='detanet-md-qme14s' expects {expected} "
                f"checkpoint(s) for properties={props}, got {len(model_files)}"
            )

        loaded = []
        file_idx = 0
        if "energy" in props:
            loaded.append(
                load_upstream_qme14s_energy_force(
                    model_files[file_idx], self.device
                )
            )
            self.model_to_props.append([("energy", 0), ("forces", 1)])
            file_idx += 1
        if "dipole_moment" in props:
            loaded.append(
                load_upstream_qme14s_dipole(
                    model_files[file_idx], self.device
                )
            )
            self.model_to_props.append([("dipole_moment", 0)])

        log.info(
            "Loaded official DetaNet-MD QMe14S models; map=%s",
            self.model_to_props,
        )
        return torch.nn.ModuleList(loaded)

    def _prepare_mace_off23(self, model_files: List[str]):
        """MACE-OFF23 E/F plus the fixed official QMe14S dipole head."""
        props = self.required_properties
        unsupported = set(props).difference(
            {"energy", "forces", "dipole_moment"}
        )
        if unsupported:
            raise ValueError(
                "MACE-OFF23 gas-IR path does not support properties "
                f"{sorted(unsupported)}"
            )
        if not {"energy", "forces"}.issubset(props):
            raise ValueError("MACE-OFF23 backend requires both energy and forces")
        expected = int("dipole_moment" in props)
        if len(model_files) != expected:
            raise ValueError(
                "MACE-OFF23 model is selected by --mace-model; model_files "
                f"must contain only the optional dipole checkpoint ({expected}), "
                f"received {len(model_files)}"
            )

        loaded = [load_mace_off23_ef(
            self.mace_model, self.device, self.mace_default_dtype
        )]
        self.model_to_props.append([("energy", 0), ("forces", 1)])
        if "dipole_moment" in props:
            loaded.append(
                load_upstream_qme14s_dipole(model_files[0], self.device)
            )
            self.model_to_props.append([("dipole_moment", 0)])
        log.info(
            "Loaded MACE-OFF23 %s (%s) + QMe14S dipole; map=%s",
            self.mace_model, self.mace_default_dtype, self.model_to_props,
        )
        return torch.nn.ModuleList(loaded)

    def calculate(self, system: System):
        inputs = self._generate_input(system)
        numbers = inputs["_atomic_numbers"]
        positions = inputs["_positions"]
        idx_m = inputs["_idx_m"]
        box = inputs.get("_cell", None)
        pbc = inputs.get("_pbc", None)

        use_cell = (
            pbc is not None
            and torch.any(pbc == True)  # noqa: E712
            and box is not None
        )

        prediction = []
        for model in self.models:
            if use_cell:
                prediction.append(
                    model(z=numbers, pos=positions, cell=box, batch=idx_m)
                )
            else:
                prediction.append(
                    model(z=numbers, pos=positions, cell=None, batch=idx_m)
                )

        self.results = {}
        for pred, prop_info in zip(prediction, self.model_to_props):
            for prop_name, pred_idx in prop_info:
                if isinstance(pred, (tuple, list)):
                    val = pred[pred_idx]
                else:
                    val = pred
                self.results[prop_name] = val

        if "forces" in self.results:
            self.results["forces"] = self.results["forces"].reshape(-1, 3)
        if "energy" in self.results:
            self.results["energy"] = self.results["energy"].reshape(-1)
        if "dipole_moment" in self.results:
            self.results["dipole_moment"] = self.results["dipole_moment"].reshape(-1)
        if "polarizability" in self.results:
            # full 3x3 kept; SPK may expect flat — reshape carefully
            pol = self.results["polarizability"]
            if pol.dim() == 3 and pol.shape[-2:] == (3, 3):
                self.results["polarizability"] = pol.reshape(-1, 3, 3)
            else:
                self.results["polarizability"] = pol.reshape(-1, 3)

        self._update_system(system)

    def _generate_input(self, system: System) -> Dict[str, torch.Tensor]:
        inputs = {}
        inputs_list = self._get_system_molecules(system)
        for key, value in inputs_list.items():
            inputs[key] = value.to(self.device)
        neighbors = self.neighbor_list.get_neighbors(inputs)
        inputs.update(neighbors)
        return inputs
