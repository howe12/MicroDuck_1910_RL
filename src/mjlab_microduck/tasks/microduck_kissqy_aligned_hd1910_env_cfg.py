"""方案 A：在 kissqy 的世界里、用 kissqy 的奖励、只加一个相机项。

这次训练的目标不是"更好的策略"，而是**尽量不改 kissqy 的行为，只让相机更稳**。
上一次微调（hd1910_kissqybase）用 1000 轮 + 我们的五个新增项，把 R_hipP 从 37° 拉到
54°，实机起身从 6/6 掉成"有时能起"。教训：PPO 会朝你给的奖励重新优化，加得越多漂得越远。

所以这里：
  * 世界   HD-1910 + ±1° 齿轮间隙（kissqy 训练时的世界，此前我们的 HD1910 一直没有）
  * 奖励   kissqy 的权重表，去掉我们自己的进度项，**只加 camera_ang_vel**
  * 轮数   400（上次 1000 轮漂 46%，这次按比例应控制在 15° 内）
  * 起点   kissqy 的 actor 权重与归一化
"""
from __future__ import annotations

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_ALLCOLLISIONS_BACKLASH_HD1910_ROBOT_CFG,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.backlash import make_backlash_variant
from mjlab_microduck.tasks.microduck_harsh_hd1910_env_cfg import (
    make_microduck_gimbal_hd1910_env_cfg,
)

# kissqy 的权重表（取自出厂 training-config.json 的 28 项，能对上的部分）。
# 对不上的四项（servo_impact / head_impact / trunk_impact / servo_acc_spike）
# 需要接触传感器名，本场景没有，且权重都在 1e-3 量级，略去不影响结论。
KISSQY_WEIGHTS = {
    "track_linear_velocity": 2.0,
    "track_angular_velocity": 2.0,
    "upright": 2.0,
    "pose": 1.0,
    "body_ang_vel": -0.05,
    "angular_momentum": -0.02,
    "dof_pos_limits": -1.0,
    "action_rate_l2": -1.0,
    "air_time": 3.0,
    "foot_clearance": -2.0,
    "foot_swing_height": -0.25,
    "foot_slip": -0.1,
    "self_collisions": -1.0,
    "head_pose_tracking": 2.0,
    "body_pose_tracking": 0.0,
    "head_pose_bias": 3.0,
    "upright_progress": 5.0,
    "height_progress": 30.0,
    "com_upward_velocity": 0.0,
    "joint_torque_rate_l2": -0.002,
    "servo_stall": -0.0125,
    "gentle_rise": 0.00125,
    "fallen_tax": 0.0,
    "recovery_success": 0.0,
}
# 我们自己加的、会推它改身体动作的项 —— 本次全部移除。
DROP_FROM_OURS = ("no_progress", "no_turn_progress", "action_over_limit")


def make_microduck_kissqy_aligned_hd1910_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_gimbal_hd1910_env_cfg(play=play)

    # 1. 世界换成带齿轮间隙的 HD-1910
    cfg = make_backlash_variant(cfg, MICRODUCK_ALLCOLLISIONS_BACKLASH_HD1910_ROBOT_CFG)

    # 2. 去掉会把身体动作拉走的项
    for name in DROP_FROM_OURS:
        cfg.rewards.pop(name, None)

    # 3. 权重对齐 kissqy
    for name, weight in KISSQY_WEIGHTS.items():
        if name in cfg.rewards:
            cfg.rewards[name].weight = weight

    # 4. 补上 kissqy 有、我们缺的 gentle_rise（权重极小，仅对齐）
    if "gentle_rise" not in cfg.rewards:
        cfg.rewards["gentle_rise"] = RewardTermCfg(
            func=microduck_mdp.trunk_vertical_accel_penalty, weight=0.00125, params={}
        )

    # 5. 唯一新增项：相机稳定（这是本次训练的全部目的）
    #    先摘掉 gimbal 那套爬坡课程 —— 它是按全局 step 计的，续训时会瞬间跳到 −0.03，
    #    比这里想要的 −0.01 大三倍，会把行为拉得更远。
    cfg.curriculum.pop("camera_ang_vel_weight", None)
    cfg.rewards["camera_ang_vel"] = RewardTermCfg(
        func=microduck_mdp.camera_ang_vel_upright_penalty,
        weight=-0.01,
        params={"site_name": "head_camera", "upright_deg": 30.0},
    )

    # 6. 倒地姿态分布沿用实机实测（88% 仰面）——让它在会出现的姿态上练
    cfg.events["random_fallen_init"] = type(cfg.events["head_plant_init"])(
        func=microduck_mdp.maybe_reset_from_fallen_distribution,
        mode="reset",
        params={"fallen_prob": 0.20},
    )
    return cfg
