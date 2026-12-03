"""PPO settings for rsl_rl.

Inherits Isaac Lab's own flat-ground biped (H1) runner config so the field names always
match the installed Isaac Lab / rsl_rl version, and changes only what Zeus needs.
"""
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.config.h1.agents.rsl_rl_ppo_cfg import H1FlatPPORunnerCfg


@configclass
class ZeusPPORunnerCfg(H1FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "zeus_walk"
        self.max_iterations = 1500          # x 24 steps x 4096 envs ~ 150 M steps
        self.save_interval = 100
        self.policy.actor_hidden_dims = [256, 128, 128]
        self.policy.critic_hidden_dims = [256, 128, 128]
