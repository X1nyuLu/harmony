"""Physical validation scripts for HARMONY Stage A tensor predictions.

HARMONY-native (uses this repo's checkpoints & dataloader):
    - ``physics_diag`` — Hessian symmetry, rigid-projected stability,
      DetaNet-convention frequency error/vDOS, and translational sum-rule.
    - ``run_tensor_equivariance`` — SO(3) equivariance of Hi, Hij, dedipole,
      and depolar heads.

Adapted for HARMONY (replaces former fairchem / OCP dependencies):
    - ``run_force_conservativity_jacobian`` — force conservativity via Jacobian
      asymmetry (λ metric).
    - ``run_force_equivariance_mad`` — force SO(3) equivariance (MAD under
      random rotations).
    - ``run_nve_md`` — NVE energy drift (ASE VelocityVerlet).
    - ``run_relaxation`` — geometry relaxation stability (L-BFGS + perturbation).
    - ``run_vibration_analysis`` — vibrational frequency analysis (ASE Vibrations).

Shared utilities:
    - ``utils`` — checkpoint resolution, LMDB → ASE structure sampling, model
      loading helpers.
    - ``hessian_utils`` — Cartesian assembly and mass-weighted rigid projection.
    - ``harmony_calculator`` — ``HarmonyCalculator``, an ``ase.Calculator``
      wrapping HARMONY EquiformerV3 / DetaNet checkpoints.

Energy/force MD diagnostics require an energy/force calculator. Hessian and
tensor-equivariance diagnostics support both Direct and gradient-derived
checkpoints.
"""
