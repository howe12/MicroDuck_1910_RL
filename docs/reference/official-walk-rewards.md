# 官方 walk 模型（a06ffda2）训练奖励权重

来源：`official-walk-training-config.json` -> `full.env.rewards`

| 奖励项 | 权重 | 函数 |
|---|---:|---|
| `track_linear_velocity` | 2.0 | track_linear_velocity |
| `track_angular_velocity` | 2.0 | track_angular_velocity |
| `upright` | 2.0 | upright |
| `pose` | 1.0 | variable_posture |
| `body_ang_vel` | -0.05 | body_angular_velocity_penalty |
| `angular_momentum` | -0.02 | angular_momentum_penalty |
| `dof_pos_limits` | -1.0 | joint_pos_limits |
| `action_rate_l2` | -1.0 | action_rate_l2_fallen_scaled |
| `air_time` | 3.0 | feet_air_time_upright |
| `foot_clearance` | -2.0 | feet_clearance |
| `foot_swing_height` | -0.25 | feet_swing_height |
| `foot_slip` | -0.1 | feet_slip |
| `self_collisions` | -1.0 | self_collision_cost |
| `head_pose_tracking` | 2.0 | head_pose_tracking |
| `body_pose_tracking` | 0.0 | body_pose_tracking_6d |
| `head_pose_bias` | 3.0 | head_pose_bias_penalty |
| `upright_progress` | 5.0 | upright_progress |
| `height_progress` | 30.0 | height_progress |
| `com_upward_velocity` | 0.0 | com_upward_velocity |
| `joint_torque_rate_l2` | -0.002 | joint_torque_rate_l2_fallen_scaled |
| `servo_impact` | -0.005 | body_impact_cost |
| `head_impact` | -0.0025 | body_impact_cost |
| `trunk_impact` | -0.0025 | body_impact_cost |
| `servo_acc_spike` | -0.00025 | servo_acc_spike_penalty |
| `servo_stall` | -0.0125 | servo_stall_penalty |
| `gentle_rise` | 0.00125 | trunk_vertical_accel_penalty |
| `fallen_tax` | 0.0 | fallen_state_penalty |
| `recovery_success` | 0.0 | recovery_success |

## 关键项对照

| 项 | 官方权重 |
|---|---:|
| `action_rate_l2` | -1.0 |
| `gentle_rise` | 0.00125 |
| `head_impact` | -0.0025 |
| `joint_torque_rate_l2` | -0.002 |
| `dof_pos_limits` | -1.0 |
| `recovery_success` | 0.0 |
| `fallen_tax` | 0.0 |
| `upright_progress` | 5.0 |
| `height_progress` | 30.0 |
