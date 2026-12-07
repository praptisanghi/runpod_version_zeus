"""Left-right mirror symmetry for PPO (rsl_rl `symmetry_cfg`, data augmentation).

Every training batch is doubled with its mirror image: the robot seen in a mirror (left and right
legs swapped, sideways and turning motions reversed, gait clock shifted by half a period). The
policy then learns one gait for both sides, so it walks symmetrically and does not drift.

Needs robot_settings.MIRROR = {"perm": [...], "sign": [...]}: mirrored joint i takes the value of
joint perm[i] times sign[i] (policy order). Without MIRROR, symmetry is off.
Observation layout (zeus_env.py): [lin_vel(3)] ang_vel(3) gravity(3) command(3) q-q0(N) 0.05*dq(N)
last_action(N) sin(phase) cos(phase).
"""
from __future__ import annotations

import torch

from . import robot_settings as R

N = len(R.JOINT_NAMES)
LIN = bool(getattr(R, "OBS_BASE_LIN_VEL", True))
MIRROR = getattr(R, "MIRROR", None)
OBS_DIM = (14 if LIN else 11) + 3 * N

if MIRROR is not None:
    assert sorted(MIRROR["perm"]) == list(range(N)), f"MIRROR perm must be a permutation of 0..{N - 1}"
    assert len(MIRROR["sign"]) == N, "MIRROR sign needs one entry per joint"


def enabled() -> bool:
    return MIRROR is not None


def _ps(device):
    return (torch.tensor(MIRROR["perm"], dtype=torch.long, device=device),
            torch.tensor(MIRROR["sign"], dtype=torch.float, device=device))


def mirror_actions(a: torch.Tensor) -> torch.Tensor:
    perm, sign = _ps(a.device)
    return a[..., perm] * sign


def mirror_obs(o: torch.Tensor) -> torch.Tensor:
    if o.shape[-1] != OBS_DIM:
        raise ValueError(f"[symmetry] observation has {o.shape[-1]} values, expected {OBS_DIM}")
    perm, sign = _ps(o.device)
    out = o.clone()
    i = 0
    if LIN:                                   # base linear velocity: vy flips
        out[..., 1] = -o[..., 1]
        i = 3
    out[..., i + 0] = -o[..., i + 0]          # angular velocity: roll rate flips
    out[..., i + 2] = -o[..., i + 2]          #                   yaw rate flips
    out[..., i + 4] = -o[..., i + 4]          # gravity: y flips
    out[..., i + 7] = -o[..., i + 7]          # command vy flips
    out[..., i + 8] = -o[..., i + 8]          # command wz flips
    j = i + 9
    for k in range(3):                        # joint pos, joint vel, last action
        s = slice(j + k * N, j + (k + 1) * N)
        out[..., s] = o[..., s][..., perm] * sign
    c = j + 3 * N                             # gait clock: half a period later
    out[..., c] = -o[..., c]
    out[..., c + 1] = -o[..., c + 1]
    return out


@torch.no_grad()
def augment(env=None, obs=None, actions=None, obs_type="policy", **kwargs):
    """rsl_rl data_augmentation_func: returns (obs, actions) with the mirrored copies appended.
    Works with rsl_rl 2.x (obs is a tensor) and 3.x (obs is a TensorDict)."""
    obs_aug = None
    if obs is not None:
        if hasattr(obs, "keys"):              # TensorDict
            b = obs.batch_size[0]
            obs_aug = obs.__class__({k: torch.cat([obs[k], mirror_obs(obs[k])]) for k in obs.keys()},
                                    batch_size=[2 * b], device=obs.device)
        else:
            obs_aug = torch.cat([obs, mirror_obs(obs)])
    act_aug = None if actions is None else torch.cat([actions, mirror_actions(actions)])
    return obs_aug, act_aug
