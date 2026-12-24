"""SchNetPack MD stack (DetaNet-MD port) for HARMONY.

Integrates SchNetPack VelocityVerlet + NHC + HDF5 logging with this repo's
``models.build_model`` checkpoints (DetaNet / EquiformerV3).

Requires: ``schnetpack``, ``ase``, ``h5py``.

Typical usage::

    from ase.io import read
    from md import MolecularDynamics, default_md_params

    atoms = read("mol.xyz")
    md = MolecularDynamics(
        molecule=atoms,
        model_files=[energy_ckpt, force_ckpt, dipole_ckpt],
        md_params=default_md_params(
            n_steps=50000,
            separate_energy_force=True,
            required_properties=["energy", "forces", "dipole_moment"],
        ),
        md_workdir="md_runs/demo",
        md_device="cuda:0",
    )
    md.run()
"""

from .DetaNetMD import MolecularDynamics, RPMolecularDynamics, default_md_params, default_rpmd_params
from .DetaNetCalculator import DetaNetCalculator
from .hdf5_property import Property
from .Spectrum import IR_Spectrum, Raman_Spectrum
from .export_traj import export_hdf5_trajectory, load_frames_from_hdf5

__all__ = [
    "MolecularDynamics",
    "RPMolecularDynamics",
    "DetaNetCalculator",
    "Property",
    "IR_Spectrum",
    "Raman_Spectrum",
    "default_md_params",
    "default_rpmd_params",
    "export_hdf5_trajectory",
    "load_frames_from_hdf5",
]
