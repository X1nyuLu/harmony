"""Classical MD / RPMD drivers ported from DetaNet-MD ``md/DetaNetMD.py``.

Uses SchNetPack Simulator + NHC thermostat + HDF5 logging.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Union

import torch
from schnetpack.md import MaxwellBoltzmannInit, Simulator, System
from schnetpack.md.integrators import RingPolymer, VelocityVerlet
from schnetpack.md.neighborlist_md import NeighborListMD
from schnetpack.md.simulation_hooks import NHCRingPolymerThermostat, NHCThermostat
from schnetpack.md.simulation_hooks import callback_hooks
from schnetpack.transform import ASENeighborList

from .DetaNetCalculator import DetaNetCalculator


def _backup_if_exists(path: str) -> None:
    """Rename existing file to ``*.bakN`` so FileLogger can create a fresh HDF5."""
    if not os.path.isfile(path):
        return
    bak = path + ".bak"
    n = 1
    while os.path.exists(bak):
        bak = f"{path}.bak{n}"
        n += 1
    os.rename(path, bak)
    print(f"[md] existing file moved aside → {bak}")


def default_md_params(
    n_steps: int = 50000,
    system_temperature: float = 300.0,
    time_step: float = 0.5,
    bath_temperature: float = 300.0,
    time_constant: float = 100.0,
    chain_length: int = 3,
    n_replicas: int = 1,
    required_properties: Optional[List[str]] = None,
    energy_key: str = "energy",
    separate_energy_force: bool = True,
    cutoff: float = 5.0,
    cutoff_shell: float = 2.0,
) -> Dict[str, Any]:
    """Parameters aligned with DetaNet-MD ``run_md.ipynb`` demo."""
    if required_properties is None:
        required_properties = ["energy", "forces", "dipole_moment"]
    return {
        "system_temperature": system_temperature,
        "time_step": time_step,
        "bath_temperature": bath_temperature,
        "time_constant": time_constant,
        "n_steps": n_steps,
        "n_replicas": n_replicas,
        "chain_length": chain_length,
        "required_properties": required_properties,
        "energy_key": energy_key,
        "separate_energy_force": separate_energy_force,
        "cutoff": cutoff,
        "cutoff_shell": cutoff_shell,
    }


def default_rpmd_params(
    n_steps: int = 50000,
    system_temperature: float = 300.0,
    rpmd_time_step: float = 0.2,
    n_replicas: int = 8,
    **kwargs,
) -> Dict[str, Any]:
    p = default_md_params(n_steps=n_steps, system_temperature=system_temperature, **kwargs)
    p["rpmd_time_step"] = rpmd_time_step
    p["n_replicas"] = n_replicas
    return p


class MolecularDynamics:
    """SchNetPack classical MD (VelocityVerlet + NHC), DetaNet-MD compatible API."""

    def __init__(
        self,
        molecule,
        model_files: List[str],
        md_params: Dict[str, Any],
        md_workdir: str,
        md_device: str = "cuda",
        joint_ef_as_two_files: bool = True,
        joint_ef_single_file: bool = False,
        checkpoint_family: str = "harmony",
        mace_model: str = "medium",
        mace_default_dtype: str = "float32",
    ):
        self.molecule = molecule
        self.md_params = md_params
        self.md_device = md_device
        self.model_files = model_files
        self.md_workdir = md_workdir

        self.md_system = System()
        self.md_system.load_molecules(
            molecule,
            self.md_params["n_replicas"],
            position_unit_input="Angstrom",
        )

        md_initializer = MaxwellBoltzmannInit(
            self.md_params["system_temperature"],
            remove_translation=True,
            remove_rotation=True,
        )
        md_initializer.initialize_system(self.md_system)

        self.md_integrator = VelocityVerlet(self.md_params["time_step"])

        cutoff = float(self.md_params.get("cutoff", 5.0))
        cutoff_shell = float(self.md_params.get("cutoff_shell", 2.0))
        md_neighborlist = NeighborListMD(cutoff, cutoff_shell, ASENeighborList)

        self.md_calculator = DetaNetCalculator(
            model_files=self.model_files,
            force_key="forces",
            energy_unit="eV",
            position_unit="Angstrom",
            neighbor_list=md_neighborlist,
            energy_key=self.md_params.get("energy_key", "energy"),
            required_properties=self.md_params["required_properties"],
            separate_energy_force=self.md_params.get("separate_energy_force", True),
            joint_ef_as_two_files=joint_ef_as_two_files,
            joint_ef_single_file=joint_ef_single_file,
            checkpoint_family=checkpoint_family,
            mace_model=mace_model,
            mace_default_dtype=mace_default_dtype,
            device=torch.device(self.md_device),
        )

        nose = NHCThermostat(
            self.md_params["bath_temperature"],
            self.md_params["time_constant"],
            self.md_params.get("chain_length", 3),
        )
        self.simulation_hooks = [nose]

    def run(self, MDRestart: bool = False):
        os.makedirs(self.md_workdir, exist_ok=True)
        log_file = os.path.join(self.md_workdir, "simulation.hdf5")
        chk_file = os.path.join(self.md_workdir, "simulation.chk")
        buffer_size = 100

        # SchNetPack FileLogger refuses to open an existing HDF5 unless this is
        # a restarted run (FileLoggerError). Back up old outputs when starting fresh.
        if not MDRestart:
            _backup_if_exists(log_file)
            _backup_if_exists(chk_file)

        data_streams = [
            callback_hooks.MoleculeStream(store_velocities=True),
            callback_hooks.PropertyStream(
                target_properties=self.md_params["required_properties"]
            ),
        ]
        file_logger = callback_hooks.FileLogger(
            log_file,
            buffer_size,
            data_streams=data_streams,
            every_n_steps=1,
            precision=32,
        )
        self.simulation_hooks.append(file_logger)

        self.simulation_hooks.append(
            callback_hooks.Checkpoint(chk_file, every_n_steps=100)
        )

        md_precision = torch.float32
        md_simulator = Simulator(
            self.md_system,
            self.md_integrator,
            self.md_calculator,
            simulator_hooks=self.simulation_hooks,
        )
        md_simulator.to(md_precision)
        md_simulator.to(self.md_device)

        if MDRestart and os.path.isfile(chk_file):
            checkpoint = torch.load(chk_file, map_location=self.md_device)
            md_simulator.restart_simulation(checkpoint)
            md_simulator.to(md_precision)
            md_simulator.to(self.md_device)

        return md_simulator.simulate(self.md_params["n_steps"])


class RPMolecularDynamics:
    """Ring-polymer MD (SchNetPack), DetaNet-MD compatible API.

    Fixed upstream bug: uses ``rpmd_params`` (not ``md_params``) for calculator.
    """

    def __init__(
        self,
        molecule,
        model_files: List[str],
        rpmd_params: Dict[str, Any],
        rpmd_workdir: str,
        rpmd_device: str = "cuda",
        joint_ef_as_two_files: bool = True,
        joint_ef_single_file: bool = False,
        checkpoint_family: str = "harmony",
    ):
        self.model_files = model_files
        self.rpmd_params = rpmd_params
        self.molecule = molecule
        self.rpmd_device = rpmd_device
        self.rpmd_workdir = rpmd_workdir

        self.rpmd_system = System()
        self.rpmd_system.load_molecules(
            molecule,
            self.rpmd_params["n_replicas"],
            position_unit_input="Angstrom",
        )

        rpmd_initializer = MaxwellBoltzmannInit(
            self.rpmd_params["system_temperature"],
            remove_translation=True,
            remove_rotation=True,
        )
        rpmd_initializer.initialize_system(self.rpmd_system)

        self.rpmd_integrator = RingPolymer(
            self.rpmd_params["rpmd_time_step"],
            self.rpmd_params["n_replicas"],
            self.rpmd_params["system_temperature"],
        )

        cutoff = float(self.rpmd_params.get("cutoff", 5.0))
        cutoff_shell = float(self.rpmd_params.get("cutoff_shell", 2.0))
        md_neighborlist = NeighborListMD(cutoff, cutoff_shell, ASENeighborList)

        self.rpmd_calculator = DetaNetCalculator(
            model_files=self.model_files,
            force_key="forces",
            energy_unit="eV",
            position_unit="Angstrom",
            neighbor_list=md_neighborlist,
            energy_key=self.rpmd_params.get("energy_key", "energy"),
            required_properties=self.rpmd_params["required_properties"],
            separate_energy_force=self.rpmd_params.get("separate_energy_force", True),
            joint_ef_as_two_files=joint_ef_as_two_files,
            joint_ef_single_file=joint_ef_single_file,
            checkpoint_family=checkpoint_family,
            device=torch.device(self.rpmd_device),
        )

        nose = NHCRingPolymerThermostat(
            self.rpmd_params["bath_temperature"],
            self.rpmd_params["time_constant"],
            self.rpmd_params.get("chain_length", 3),
        )
        self.RPsimulation_hooks = [nose]

    def run(self, MDRestart: bool = False):
        os.makedirs(self.rpmd_workdir, exist_ok=True)
        log_file = os.path.join(self.rpmd_workdir, "simulation.hdf5")
        chk_file = os.path.join(self.rpmd_workdir, "simulation.chk")
        buffer_size = 100

        if not MDRestart:
            _backup_if_exists(log_file)
            _backup_if_exists(chk_file)

        data_streams = [
            callback_hooks.MoleculeStream(store_velocities=True),
            callback_hooks.PropertyStream(
                target_properties=self.rpmd_params["required_properties"]
            ),
        ]
        file_logger = callback_hooks.FileLogger(
            log_file,
            buffer_size,
            data_streams=data_streams,
            every_n_steps=1,
            precision=32,
        )
        self.RPsimulation_hooks.append(file_logger)

        self.RPsimulation_hooks.append(
            callback_hooks.Checkpoint(chk_file, every_n_steps=100)
        )

        rpmd_precision = torch.float32
        rpmd_simulator = Simulator(
            self.rpmd_system,
            self.rpmd_integrator,
            self.rpmd_calculator,
            simulator_hooks=self.RPsimulation_hooks,
        )
        rpmd_simulator.to(rpmd_precision)
        rpmd_simulator.to(self.rpmd_device)

        if MDRestart and os.path.isfile(chk_file):
            checkpoint = torch.load(chk_file, map_location=self.rpmd_device)
            rpmd_simulator.restart_simulation(checkpoint)
            rpmd_simulator.to(self.rpmd_device)
            rpmd_simulator.to(rpmd_precision)

        return rpmd_simulator.simulate(self.rpmd_params["n_steps"])
