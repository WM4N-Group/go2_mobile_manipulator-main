# Go2＋PiPER Climb：冻结 WBC、有界地形修正与登顶恢复 V4

在独立 Climb 中从指定 WBC 迁移并专项训练，直接输出12维腿动作；机械臂六轴位置目标恒为零，保留真实惯量、伺服与碰撞。目标是每级10～30cm的上楼梯并恢复稳定站立。旧V3的9999轮已有楼梯通过能力、平地姿态和滑脚退化；本V4为修复候选，尚无训练后能力结论。

## 观测与网络

- Actor：原300维本体观测（60维×5帧）＋当前231点地形扫描＝531维。
- Critic：原333维（保留33维特权状态）＋同一地形扫描＝564维。
- 另以 `climb_context` 提供4维阶段one-hot（接近/攀爬/恢复/保持）和1维连续修正门控；实际Actor总输入536、Critic569维，原WBC的300/333维及排列保持。`wbc_teacher_weight`仅用于训练损失，不输入Actor/Critic。阶段来自路线、足落台和支撑判定；部署需提供匹配的定位/地形/接触状态，不是已经实现的无感知实机接口。
- 扫描在机身偏航坐标系覆盖前后 `x=[-0.5,1.5] m`、左右 `y=[-0.5,0.5] m`，间距0.1m，21×11点；xy顺序，即每一行x先变化。输入为 `clip(root_z - 原机身高度参考 - hit_z, -1, 1)`，无效射线填+1。
- 保留原局部高度扫描供原特权状态、地形俯仰与终止检查使用；前向扫描为单独传感器。Actor地形扫描只用当前帧，没有假设它是原WBC观测。
- Actor/Critic各保留原128/128/128本体MLP，新增 `231→128→64→32` 地形编码，再结合本体输入和4维阶段，经128隐藏层生成动作/价值修正。修正输出层零初始化。
- 从WBC迁移全部原网络张量及探索标准差；初始动作和价值与原网络一致。**原Actor冻结，原Critic和地形分支可训练**。原Actor同时作在线教师；PPO加入当前同状态动作均值MSE，系数1.0，平地及登顶恢复按权重生效。
- Actor修正为 `limit × tanh(raw_correction)`；limit在平地0.1、攀爬最大2.0动作单位之间变化（动作缩放0.5后分别最大0.05/1rad）。门控按地形扫描高度跨度3～15cm平滑变化，每秒最多变化1；登顶后2秒渐退，不清空动作滤波或电机延迟。Critic价值修正不做此动作限幅。
- 新优化器、初始学习率1e-4，保留KL自适应并限制1e-5～3e-4，防止冻结Actor后低KL导致Critic学习率过大；迭代从0开始。仅冻结Actor不等于保证平地质量，教师损失、修正门控和新完成条件均需训练后验证。参数见[config/stability.json](config/stability.json)。

这是**仿真地形真值观测**，不是深度视觉策略。实机必须有匹配的地形估计/高度图输入；当前未实现视觉学生蒸馏、深度相机部署或速度估计器。速度仍沿用原WBC观测。

## 上楼梯课程

默认配置：[config/stairs.json](config/stairs.json)。全部台阶是向上连续楼梯，最后一级延伸为落地平台。

| 等级 | 每级高度 | 连续级数 | 平台总高 |
|---|---|---|---|
| 0 | 10cm | 1 | 10cm |
| 1 | 15cm | 2 | 30cm |
| 2 | 20cm | 3 | 60cm |
| 3 | 25cm | 4 | 100cm |
| 4 | 30cm | 4 | 120cm |

踏面深度30cm，楼梯宽4m，起点距首阶2m，回合45s，最大前进速度0.25m/s。80%地形列为楼梯、20%为在线平地采样；这不是旧WBC轨迹回放，少量并行环境时比例会离散化。

每个楼梯环境分别累计32个完整回合：成功率≥80%升级，≤30%降级，中间保持；最低/最高等级截断，不绕回、不按训练轮数或reward升级。高度与连续级数一起变化。平地回放不参与课程统计。续训保存等级、回合和成功计数，重开物理回合。

路线阶段为接近→攀爬→登顶恢复→保持。四足越过最后一级并当前真实支撑后进入恢复，平滑将运动指令归零；若滑回阶沿则重新进入攀爬。恢复不进行物理reset。

成功必须四足全部位于最终平台、当前各足垂向力>5N，并连续满足以下条件**3秒**：速度<0.08m/s、角速度<0.20rad/s、横滚<0.10rad、俯仰<0.12rad、相对平台名义30cm站高误差<3cm、最大足水平速度<0.05m/s、腿相对默认角RMS<0.25rad、运动指令范数<0.02。支撑/站稳条件中断则计时清零。门槛是待验证候选，不代表原WBC已经达到该联合条件。

评估默认在首次严格完成后继续原物理回合保持**5秒**，其间任何稳定条件失效均计失败；分别报告首次完成、保持失败和最终成功，不把自动重置后的站立计入。保留原跌倒、机身/臂碰撞、臂跟踪异常、侧边/后退边界终止。

路线指令源按剩余距离减速停步并修正朝向，仍通过原5维速度/姿态指令接口输入；俯仰和高度偏移为0。部署需要定位或目标估计提供等效路线信息。

## 奖励与参考来源

借鉴以下项目的设计思想，并针对带臂Go2、50Hz控制与本项目成功定义重配；没有原封复制其电机、网络、终止或奖励系数：

- [Robot Parkour Learning：Go2观测](https://github.com/ZiwenZhuang/parkour/blob/5e1f4136f7fec9dac2741add63ca58d32090666f/legged_gym/legged_gym/envs/go2/go2_config.py)：本体状态＋前方高度扫描、地形编码。
- [Go2楼梯配置](https://github.com/ZiwenZhuang/parkour/blob/5e1f4136f7fec9dac2741add63ca58d32090666f/legged_gym/legged_gym/envs/go2/go2_field_config.py)：10～30cm上楼梯、级数课程与行走权重初始化。
- [Extreme Parkour奖励](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27ba59a3229fad22a9fc94c38010bb1f519/legged_gym/legged_gym/envs/base/legged_robot.py)：目标方向速度、朝向、踢障碍及支撑边缘惩罚。

固定上游版本、原始配置和校验见[references.json](reports/parkour-v2/references.json)。本项目没有移植整个Parkour训练框架，也不包含GRU。

连续奖励系数在[climb/rewards.py](climb/rewards.py)，全部乘控制周期0.02s：

| 项目 | 系数/规则 |
|---|---|
| 目标方向速度 | +1.5；向目标的速度投影，上限为指令速度；停步时奖励低速 |
| 朝向目标 | +0.5 × exp(-航向误差绝对值) |
| 有前进指令但停滞/倒退 | -1，回合首1s除外 |
| 垂直速度平方 | -2，上阶区降低为原权重的10% |
| 横滚/俯仰误差平方 | 平地/恢复-5/-10；攀爬-2/-0.5，攀爬俯仰仍相对地形 |
| 机身高度跟踪 | 平地/恢复+1.5，攀爬+0.1；恢复采用平台真实高度+30cm参考 |
| 横滚/俯仰角速度平方 | 平地/恢复-1，攀爬-0.25 |
| 力矩平方/关节加速度平方/能耗 | -2.5e-6/-2.5e-7/-1e-4 |
| 动作一阶/二阶变化平方 | 平地/恢复-0.03/-0.003；攀爬-0.01/-0.001 |
| 不期望机身接触/踢阶/支撑滑动 | -1/-1；滑动平地/恢复-1，攀爬-0.1 |
| 危险边缘支撑 | -0.2；20cm起启用，只有有效楼梯边缘且真实支撑、足高匹配踏面时计入，不惩罚摆腿跨沿 |
| 关节软限位超出/超过90%力矩上限 | -2/-0.1；后者按限矩归一化 |
| 腿偏离默认姿态 | 平地/恢复-0.5，攀爬-0.02 |
| 机械臂零位误差平方 | -0.5 |
| 恢复质量 | +2×exp(-归一化姿态/站高/线角速度误差平方和)，恢复阶段生效 |
| 严格稳定支撑 | +1，满足全部稳定门槛时 |

另加 `5×有符号前向位移`（单步限幅±0.5×dt，仅接近/攀爬阶段），完整成功+20、失败-5。保留Extreme朝目标方向速度和朝向奖励。超时不当作成功，计入课程失败；课程按“登顶并严格保持”晋级。

原固定6cm周期抬脚、强制周期接触、足髋距离奖励不再启用，由地形输入、前进任务与接触代价学习跨阶动作；未要求每一步都抬30cm。所有系数仍是待训练验证的候选。

## 保持的控制与来源合同

腿部仍为原 `PaceDCMotor`：名义PD20/1.5、逐关节摩擦/惯量/饱和、1物理步延迟、髋/大腿速度30.1rad/s、小腿15.7rad/s；动作关节顺序、滤波、缩放、50Hz控制/200Hz物理不变。机械臂仍为标准PiPER原Implicit位置伺服，目标全零。8项随机化、原观测/动作加性噪声及偏置模型保留；新增高度观测也接受同一Actor观测噪声，Critic保持干净。

冻结参考通过 `WBC_REGISTRY.json` 自动选择：v2 在 `wbc_reference/`，v4/v5 在 `wbc_versions/`。训练会读取 checkpoint 旁的 `params/policy_contract.json`，逐项匹配来源合同，同版本任意轮次均可使用。原WBC与旧v2冻结副本保持原样。

机械臂目标均为零，但观测参考按源模型保留：v2为 `q_arm-[0,1,-1.2,0,.2,0]`，v4/v5为实际关节角（参考零）。PD、电机、延迟、观测历史、刚体设置及命令/相位时序也跟随选中的冻结源。路线目标在生成下一帧观测前设置；Climb的回合从0开始，防止继承WBC随机初始年龄而截断楼梯任务。

其他同接口来源可设置 `CLIMB_WBC_REFERENCE=/absolute/path/to/matching/source`，该目录须具有与内置冻结参考相同的完整包/资产布局及 `policy_contract.py`。仅当该源码生成的完整合同与权重合同一致才允许迁移，实际采用源码逐文件存入运行快照。目前Climb接口为Actor本体300、Critic本体333、腿动作12；不同机器人、观测维度或动作定义需要相应适配器，不能靠跳过校验使用。缺失来源合同的裸权重会明确报错。

当前合同为 `go2-piper-climb-frozen-wbc-stability-v4`。修改前V3源码备份在[before-source.tar.gz](reports/stability-v4-20261113-205649/before-source.tar.gz)，旧模型/日志/报告保留。**V3的9999不能用新版 `--resume` 冒充同合同续训**；旧模型评估使用其归档源码。V4从原WBC建立新run，后续V4 checkpoint可按相同配置续训。实施与工程检查见[VERIFICATION_CN.md](reports/stability-v4-20261113-205649/VERIFICATION_CN.md)。

## 训练与tmux

复用已有Isaac环境，不安装系统依赖。默认从`../third_party/locomotion_policy/env_train.sh`载入，可通过`CLIMB_WBC_ROOT`指定；资产与策略源使用本目录冻结副本。没有修改原WBC、其日志或zyh的Climb。

选择明确的WBC checkpoint，旁边保留`params/policy_contract.json`；下面是本次v5最终权重：

```bash
tmux new -s lxy_climb_stability
cd /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill
export WBC_CHECKPOINT=/mnt/miaojigui/lxy/go2_mobile_manipulator-main/third_party/locomotion_policy/logs/rsl_rl/go2_piper_standard_rough/2026-11-12_23-13-46_height_v5_from_v4_4700/model_14999.pt
bash train.sh --init-from "$WBC_CHECKPOINT" \
  --num-envs 1024 --iterations 10000 --run-name frozen_wbc_stability_v4 \
  --headless --device cuda:0
```

`Ctrl+B`后按`D`脱离，`tmux attach -t lxy_climb_stability`查看。长训练由用户启动。

输出在`outputs/时间戳/`，每100轮保存权重，附合同、源权重SHA、迁移记录、配置与候选源码快照。两轮小检查可用`--num-envs 8 --iterations 2`。`--smoke`仅检查随机网络，不能替代真实WBC迁移。

续训只接受当前V4 Climb合同及匹配的源WBC合同、相同环境数和楼梯/稳定配置；保存时逐张量检查原Actor未变化：

```bash
bash train.sh --resume /absolute/path/to/climb_run/model_N.pt \
  --num-envs 1024 --iterations 5000 --headless --device cuda:0
```

## 验证与评估

```bash
python3 verify.py
source env.sh
python -B -m unittest discover -s tests -v
python check_env.py --headless --device cuda:0 \
  --report reports/new-physics-check.json
```

固定20cm、连续3级：

```bash
bash evaluate.sh --checkpoint /absolute/path/to/climb_run/model_N.pt \
  --stage 2 --episodes 32 --seed 10001 \
  --post-success-seconds 5 \
  --report reports/eval-20cm-seed10001.json --headless --device cuda:0
```

`--stage 4`为30cm连续4级，总高1.2m。另用`--seed 20001`和新报告路径作独立第二组。`--video`录完整回合。只统计每个环境第一个完整楼梯回合，使用确定性动作，关闭观测/动作噪声，保留物理随机化，不用平地或后续成功替换失败。

当前多版本迁移验证记录在[VERIFICATION_CN.md](reports/multi-wbc-20261113-132632/VERIFICATION_CN.md)，此前V1/V2报告保留原结论。工程检查不证明学会10～30cm楼梯；MuJoCo任务级评估、视觉部署与技能切换尚未实现。正式验收仍要求同版在Isaac和MuJoCo各两组独立32回合、每组≥30/32，之后才讨论分级实机验证。
