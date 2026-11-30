# 官方 walk 模型（a06ffda2）参考数据

从机器人板端 `/opt/robot/feetech-ft5-r5/models/a06ffda2b1fe55df58f244959ebe35e0/` 直接取出，未做任何加工。

## 文件

| 文件 | 内容 |
|---|---|
| `official-walk-training-config.json` | 完整训练配置（224 KB），含 `full.env.rewards` 28 项奖励 |
| `official-walk-deployment-contract.json` | 部署契约（411 KB）：观测项定义、关节范围、commands、模型质量属性 |
| `official-walk-manifest.json` | 清单：task、kind、onnx_sha256、required_policy_settings |
| `official-walk-rewards.md` | 28 项奖励权重表（从上面 JSON 提取，便于阅读） |

## 关键数值

### 奖励权重（`full.env.rewards`）

| 项 | 权重 |
|---|---:|
| `height_progress` | **+30.0** |
| `upright_progress` | +5.0 |
| `air_time` | +3.0 |
| `track_linear_velocity` / `track_angular_velocity` / `upright` / `head_pose_tracking` | +2.0 |
| `pose` | +1.0 |
| `dof_pos_limits` | **−1.0** |
| `action_rate_l2` | **−1.0** |
| `self_collisions` | −1.0 |
| `joint_torque_rate_l2` | −0.002 |
| `head_impact` / `trunk_impact` | −0.0025 |
| `gentle_rise` | **+0.00125** |
| `recovery_success` | **0.0（未使用）** |
| `fallen_tax` | 0.0 |

> 注意：`action_rate_l2` 是 **−1.0**（不是 −0.1），`gentle_rise` 和 `head_impact` 都是
> 1e-3 量级的可忽略项。所以「官方模型被奖励成温柔动作」这个推断不成立——
> 它的动作平滑惩罚反而比常见的 −0.1 大 10 倍。

### 观测项定义（契约 `observations.terms`）

```
base_ang_vel       mjlab_microduck.tasks.mdp.base_ang_vel_imu_misaligned      noise ±0.03
projected_gravity  mjlab_microduck.tasks.mdp.projected_gravity_imu_misaligned noise ±0.01
joint_pos          mjlab_microduck.tasks.mdp.joint_pos_rel  (biased: true)    noise ±0.001
joint_vel                                                                     noise ±0.25
actions / command / head_command / body_command
```
总维度 61，输出 14。`joint_names` 正则是 `^(?!passive_).*` —— **排除被动关节（下颌）**，
所以策略侧是 14 维，而遥测输出是 15 维。

### 关节范围（契约 `model.joints[].range`）

```text
hip_yaw    L[-25°,+30°]  R[-30°,+25°]
hip_roll   ±22°
hip_pitch  ±90°
knee       ±90°
ankle      ±90°
neck_pitch [-90°,+60°]
head_pitch ±90°
head_yaw   ±170°
head_roll  ±25°
```

### 动作

```json
{"joint_pos": {"scale": 1.0, "offset": 0.0, "use_default_offset": true, "clip": null}}
```

`clip: null` —— **机器人端不做裁剪**；实测 `robot.busStatus.native.command_clamps_total = 0`。

## 实机实测关节行程（2026-11-28/30 遥测，20,862 帧）

| 关节 | 契约 | 实测范围 | 结论 |
|---|---|---|---|
| L_hip_yaw | [−25°,+30°] | −40° … +71° | 实测**更宽** |
| R_hip_yaw | [−30°,+25°] | −82° … +26° | 实测**更宽** |
| L/R_hip_roll | ±22° | −29° … +28° | 接近 |
| L_hip_pitch | ±90° | −169° … +62° | 实测**更宽** |
| R_hip_pitch | ±90° | −53° … +159° | 实测**更宽** |
| **L_ankle** | ±90° | **−76° … +71°** | 实测**更窄**（≈±75°） |
| **R_ankle** | ±90° | **−68° … +61°** | 实测**更窄**（≈±70°） |
| head_yaw | ±170° | −174° … **+446°** | 可多圈绕转 |

> 实测范围是「这些会话里实际到过的范围」，是机械行程的**下界**，不是精确限位。
> 但可以确定：**踝的实际行程明显小于契约的 ±90°（约 ±70°）**，
> 而 hip_yaw / hip_pitch 的实际行程明显大于契约值。

## 每颗舵机的电流/负载/温度（可用）

`robot.busStatus` 的 `native.joints[]` 每颗都带：

```json
{"id":20, "name":"left_hip_yaw", "position_rad":..., "position_raw":2450,
 "current_ma":null, "current_raw":4, "load_raw":0, "speed_raw":0,
 "temperature":..., "sample_age_ms":5, "consecutive_missing":0}
```

`current_ma` 为 null（未换算），但 `current_raw` / `load_raw` / `speed_raw` / `temperature` 都有。
`current_available: false` 表示不提供校准后的 mA 值。

CPU 侧：`robotctl health` 报 `cpu 85 °C · throttled to 408 of 1800 MHz (level 6 of 6)` ——
**控制系统运行在严重降频状态**，这是实机与仿真差异的一个不可忽视项。
