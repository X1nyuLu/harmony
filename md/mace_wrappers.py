"""MACE-OFF23 energy/force adapter for the SchNetPack MD driver.

MACE-OFF23 does not predict molecular dipoles.  The gas-IR benchmark therefore
uses this adapter only for trajectory propagation and evaluates the same fixed
QMe14S DetaNet dipole model at every frame.  Keeping that distinction explicit
prevents the hybrid benchmark from being mislabeled as a native MACE-IR model.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class MACEOff23EFWrapper(nn.Module):
    """Expose an ASE MACE-OFF23 calculator as ``(energy, forces)`` tensors.

    The current benchmark propagates one gas-phase molecule per process.  ASE
    is deliberately used here because it is MACE's maintained inference API;
    timings consequently include its ordinary per-step ASE calculator cost.
    """

    def __init__(
        self,
        model: str = "medium",
        device: str | torch.device = "cuda:0",
        default_dtype: str = "float32",
    ) -> None:
        super().__init__()
        try:
            import e3nn
            from mace.calculators import mace_off
        except ImportError as error:
            raise ImportError(
                "MACE-OFF23 backend requires mace-torch. Install it with "
                "`python -m pip install mace-torch`."
            ) from error

        # MACE-OFF23 checkpoints contain pickled e3nn codegen state. They may
        # import under newer e3nn versions but fail only during torch.load with
        # a cryptic ``too many values to unpack`` error. Enforce the package's
        # declared runtime contract up front and keep HARMONY's e3nn==0.5.7 in
        # the main environment untouched.
        if e3nn.__version__ != "0.4.4":
            raise RuntimeError(
                "MACE-OFF23 0.3.16 checkpoints require e3nn==0.4.4, but this "
                f"interpreter has e3nn=={e3nn.__version__}. Run the benchmark "
                "with the isolated .venv-mace interpreter documented in "
                "md/README.md; do not downgrade the HARMONY environment."
            )

        if default_dtype not in {"float32", "float64"}:
            raise ValueError("MACE default dtype must be float32 or float64")
        self.model_spec = str(model)
        self.device_spec = str(device)
        self.default_dtype = default_dtype
        self.calculator = mace_off(
            model=self.model_spec,
            device=self.device_spec,
            default_dtype=self.default_dtype,
        )

    def forward(
        self, z=None, pos=None, cell=None, batch=None, edge_index=None, **kwargs,
    ):
        from ase import Atoms

        numbers = z.detach().reshape(-1).cpu().numpy().astype(np.int64)
        positions = pos.detach().reshape(-1, 3).cpu().numpy().astype(np.float64)
        if batch is not None:
            graph_ids = torch.unique(batch.detach().reshape(-1)).cpu().tolist()
            if len(graph_ids) != 1:
                raise ValueError(
                    "MACE-OFF23 SchNetPack adapter supports one molecule per "
                    f"MD process, received graph ids {graph_ids}"
                )

        atoms = Atoms(numbers=numbers, positions=positions, pbc=False)
        atoms.calc = self.calculator
        # Calling energy first lets the ASE calculator cache forces from the
        # same MACE forward, so propagation uses one potential evaluation.
        energy = atoms.get_potential_energy()
        forces = atoms.get_forces()
        output_dtype = pos.dtype
        output_device = pos.device
        return (
            torch.as_tensor([energy], dtype=output_dtype, device=output_device),
            torch.as_tensor(forces, dtype=output_dtype, device=output_device),
        )


def load_mace_off23_ef(
    model: str,
    device: str | torch.device,
    default_dtype: str = "float32",
) -> MACEOff23EFWrapper:
    return MACEOff23EFWrapper(
        model=model,
        device=device,
        default_dtype=default_dtype,
    )
