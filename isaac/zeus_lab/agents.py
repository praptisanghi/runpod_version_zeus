"""PPO settings for rsl_rl.

Inherits Isaac Lab's own flat-ground biped (H1) runner config so the field names always
match the installed Isaac Lab / rsl_rl version, and changes only what is needed here.
Logs go to isaac/logs/<urdf name>_walk/ (Zeus: isaac/logs/zeus_walk/).
"""
import os

from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.config.h1.agents.rsl_rl_ppo_cfg import H1FlatPPORunnerCfg

from . import robot_settings as R

ROBOT_NAME = os.path.splitext(os.path.basename(R.URDF))[0]


@configclass
class ZeusPPORunnerCfg(H1FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = f"{ROBOT_NAME}_walk"
        self.max_iterations = 1500          # x 24 steps x 4096 envs ~ 150 M steps
        self.save_interval = 100
        self.policy.actor_hidden_dims = [256, 128, 128]
        self.policy.critic_hidden_dims = [256, 128, 128]
        # left-right mirror symmetry (data augmentation), if robot_settings.MIRROR is set.
        # ZEUS_SYMMETRY=0 switches it off (fallback if the installed rsl_rl rejects it).
        from . import symmetry
        if symmetry.enabled() and os.environ.get("ZEUS_SYMMETRY", "1") != "0":
            try:
                from isaaclab_rl.rsl_rl import RslRlSymmetryCfg
                self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
                    use_data_augmentation=True, use_mirror_loss=False,
                    data_augmentation_func=symmetry.augment)
                print("[zeus] symmetry: mirror data augmentation ON")
            except ImportError:
                print("[zeus] symmetry: this Isaac Lab has no RslRlSymmetryCfg, symmetry OFF")
        else:
            print("[zeus] symmetry: OFF")
