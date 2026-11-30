# 原始遥测数据索引（Microduck 摔倒恢复问题）

数据来源：手机 App（`com.microduck.vpad`）的 TelemetryLogger，录制于 `files/telemetry/ring` 与 `episodes`。
导出方式：`adb shell run-as com.microduck.vpad cat files/telemetry/<dir>/<file>`，按 `t_wall` 去重后落盘。

## 文件

| 文件 | 时间窗 | 帧数 | 说明 |
|---|---|---|---|
| `11-09_11-11.jsonl.gz` | 11-28 11:09–11:11 | 768 | 第一次观察到 `limp_fall → limp_pose → walk` 完整链条 |
| `11-58_12-04.jsonl.gz` | 11-28 11:58–12:04 | 3101 | 含多次人工扶正（倾角速率 40–70°/s 单调下降） |
| `14-04_14-09.jsonl.gz` | 11-28 14:04–14:09 | 2186 | 拍照窗口；`sit`/`rise` 在 tilt 117°/81° 被执行 |
| `14-18_14-28.jsonl.gz` | 11-28 14:18–14:28 | 4694 | roulade 后 walk 在 82–89° 挣扎 |
| `16-51_17-21.jsonl.gz` / `.txt` | 11-28 16:51–17:21 | 5457 | **walk 4 次自主恢复成功**（81/73/103/106° → 0°，耗时 5.6–22.6 s） |
| `11-28_17h.jsonl.gz` / `.txt` | 11-28 16:59–17:20 | 2941 | 同上窗口的精简块 |
| `11-30_09h.jsonl.gz` / `.txt` | 11-30 09:43–09:46 | 1715 | 切换回自训模型后；含 1 次 3.3 s 自主起身 + 2 次人工搬动 |

## 字段

`.jsonl.gz` 是**原始帧**，一行一个完整 JSON，字段未做任何加工：

```json
{"t_wall","policy","phase","mode","homed","policy_enabled","build",
 "loop_hz","loop_missed",
 "safety":{"fallen","limp","gain","gravity":[gx,gy,gz]},
 "imu":{"gyro":[3],"quat":[4]},
 "move":{"requested":[3],"applied":[3]},
 "bus":{"ok","read_recovery","missing_reads","incomplete_timeouts","classification","session"},
 "guard":{"ready","reason","tilt_deg"},
 "current_available","joints":[15],"targets":[15],"velocities":[15]}
```

`.txt` 是同一份数据的制表符表格，方便 grep/awk/Excel：

```
t_wall  time  policy  limp  fallen  tilt_deg  gz  loop_hz  bus_timeouts  max_joint_err_deg  move_req  move_app
```

## 重要口径（踩过的坑）

1. **`guard.tilt_deg` 不是逐帧值** —— 它是 pad 桥每 3 秒轮询 `robotBusStatus` 拿到的快照，动态过程中会滞后 90° 以上。
   **真实倾角必须用 `safety.gravity` 算：`tilt = acos(-gz)`**。`.txt` 里的 `tilt_deg` 列已按此计算，并保留原始 `gz` 供复核。
2. **同一遥测样本会被重复附带** —— 桥缓存一份 telemetry 样本附加到每个回复，所以相邻多帧的 `gravity` 可能完全相同。做速率分析前要按 `gravity` 变化或按样本时间去重。
3. **`move.requested` 全为 0 表示摇杆居中**，此时 walk 处于"站立模式"。
4. `policy` 标签即当前运行的网络：`walk` / `stand` / `sit` / `rise`（sitstand）/ `roulade` / `kick_left` / `limp_fall` / `limp_pose` / `homing` / `held`。

## 判别方法（区分人工与自主）

| 现象 | 倾角速率特征 |
|---|---|
| 人工扶正 | >150°/s，或 `policy=held` 时倾角突变 |
| 前滚翻 | 100–370°/s，1 秒内整周 0→170→0 |
| 自主起身 | 20–40°/s，**轨迹连续平滑**，耗时 3–23 秒 |
| 躺姿挣扎 | 100–350°/s 反复横跳，倾角在 27–115° 区间震荡 |

## 复现命令

```bash
zcat docs/telemetry-raw/11-30_09h.jsonl.gz | head -1 | python3 -m json.tool
zcat docs/telemetry-raw/11-30_09h.jsonl.gz | jq -c 'select(.policy=="walk" and .safety.gravity[2] > -0.5)'
awk -F'\t' '$3=="roulade"' docs/telemetry-raw/16-51_17-21.txt
```
