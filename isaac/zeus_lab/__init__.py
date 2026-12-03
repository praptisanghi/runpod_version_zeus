"""Zeus walking task for Isaac Lab 2.3 (Isaac Sim 5.1). See isaac/README.md.

Importing this package only registers the gym id; the Isaac Lab modules are imported
lazily, so it is safe to import before or after the simulator app is launched.
"""
import gymnasium as gym

TASK_ID = "Zeus-Walk-v0"

gym.register(
    id=TASK_ID,
    entry_point=f"{__name__}.zeus_env:ZeusWalkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.zeus_env_cfg:ZeusWalkEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:ZeusPPORunnerCfg",
    },
)
