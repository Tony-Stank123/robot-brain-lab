"""Check that playing and training use the same physics."""

import hashlib

import mujoco
import numpy as np

# Everything that changes how the robot moves. Looks (colours, meshes) are left out on purpose.
_OPTIONS = [
    "timestep",
    "integrator",
    "cone",
    "jacobian",
    "solver",
    "iterations",
    "ls_iterations",
    "tolerance",
    "ls_tolerance",
    "ccd_iterations",
    "impratio",
    "gravity",
    "wind",
    "density",
    "viscosity",
    "disableflags",
    "enableflags",
]
_ARRAYS = [
    "qpos0",
    "qpos_spring",
    "body_parentid",
    "body_pos",
    "body_quat",
    "body_ipos",
    "body_iquat",
    "body_mass",
    "body_inertia",
    "body_gravcomp",
    "jnt_type",
    "jnt_bodyid",
    "jnt_pos",
    "jnt_axis",
    "jnt_range",
    "jnt_limited",
    "jnt_stiffness",
    "jnt_solref",
    "jnt_solimp",
    "jnt_margin",
    "dof_armature",
    "dof_damping",
    "dof_frictionloss",
    "dof_solref",
    "dof_solimp",
    "geom_type",
    "geom_bodyid",
    "geom_size",
    "geom_pos",
    "geom_quat",
    "geom_contype",
    "geom_conaffinity",
    "geom_condim",
    "geom_priority",
    "geom_friction",
    "geom_solref",
    "geom_solimp",
    "geom_solmix",
    "geom_margin",
    "geom_gap",
    "actuator_trntype",
    "actuator_trnid",
    "actuator_dyntype",
    "actuator_gaintype",
    "actuator_biastype",
    "actuator_gainprm",
    "actuator_biasprm",
    "actuator_gear",
    "actuator_forcerange",
    "actuator_forcelimited",
    "actuator_ctrlrange",
    "actuator_ctrllimited",
]


def _fields(model: mujoco.MjModel):
    for name in _OPTIONS:
        yield f"opt.{name}", np.atleast_1d(np.asarray(getattr(model.opt, name)))
    for name in _ARRAYS:
        yield name, np.asarray(getattr(model, name))


def physics_hash(model: mujoco.MjModel) -> str:
    """A short fingerprint of the physics. Saved with every run."""
    digest = hashlib.sha256()
    for name, value in _fields(model):
        digest.update(f"{name}{value.shape}{value.dtype}".encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()[:16]


def differences(
    a: mujoco.MjModel, b: mujoco.MjModel, rtol: float = 1e-9, atol: float = 1e-12
) -> list[str]:
    """List every physics setting that differs. An empty list means the same physics."""
    found = []
    for (name, x), (_, y) in zip(_fields(a), _fields(b), strict=True):
        if x.shape != y.shape:
            found.append(f"{name}: shape {x.shape} != {y.shape}")
        elif not np.allclose(x, y, rtol=rtol, atol=atol):
            where = tuple(int(i) for i in np.argwhere(~np.isclose(x, y, rtol=rtol, atol=atol))[0])
            found.append(f"{name}{list(where)}: {x[where]} != {y[where]}")
    return found
