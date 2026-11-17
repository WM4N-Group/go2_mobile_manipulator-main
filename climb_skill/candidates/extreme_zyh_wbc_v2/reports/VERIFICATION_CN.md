# 无AMP、原WBC平地约束候选验证

日期：2026-11-14。候选：`extreme_zyh_wbc_v2`。V2指本适配器版本，用户项目参考仍为zyh Climb V1。

本轮按用户要求移除运行时AMP、判别器、运动回放、外部步态数据依赖及共享运动参考成本。Climb由原WBC初始化，同时保留原WBC Actor和动作标准差作为冻结教师。平地PPO附加损失为 `1.0 * mean(mask * sum_actions(KL(原WBC || Climb)))`；教师接收学生同一时刻实际300维WBC观测，包含相同指令、历史和噪声。机身名义四角和四足XY地形查询处于同一平面才启用；跨阶混合高度时关闭，顶台重新启用。标签仅随rollout存储，不加入Actor/Critic输入；推理无需教师。

这个KL、几何掩码和初始系数是本项目明确适配的方法，不是Extreme Parkour或zyh V1原公式。它是软约束，不能保证微调后的平地步态始终与原WBC相同。保留归档上游源码中的原AMP内容仅用于来源追踪。

原PaceDCMotor、腿PD20/1.5、单物理步延迟、关节排列、小腿15.7rad/s、控制与物理频率均保留；臂六轴目标为零。任务观测、环境奖励、物理终止、楼梯几何与课程相对上一候选未改。来源、完整配置和命令见[README](../README.md)、[method.json](../config/method.json)、[SOURCE.json](../SOURCE.json)。

## 验证结果

- [单元测试](unit-tests.log)：12项通过。覆盖初始动作/价值与源WBC一致、原奖励数值、几何标签、KL及梯度、教师冻结、真实PPO更新；所有标签为零时，更新结果与原RSL PPO数值一致。
- [Isaac物理检查](physics-check.json)：8环境、100控制步通过。核对原控制契约、实际地形标签、超时重置及课程路径，无AMP转移数据。
- [真实短训日志](train-smoke.log)：8环境、2轮完成，损失有限；平地KL分别为0.0185和0.0178。产物明确标记[工程验证](../outputs/2026-11-14_17-28-16_925098_engineering_noamp/completed.json)。
- [Checkpoint审计](checkpoint-audit.json)：初始化复制17个策略张量，初始动作和价值差异均为0；短训后学生Actor/Critic与地形投影发生更新，教师Actor及标准差仍与原WBC逐张量完全一致，且未进入优化器。重新加载后的动作、价值、KL和优化器状态一致，课程状态存在。该检查不声称完整PhysX/RNG轨迹确定性恢复。
- 源码及WBC引用共381个文件校验通过；实际短训归档也与该清单匹配。

## 产物与校验和

原WBC：[model_14999.pt](/mnt/miaojigui/lxy/go2_mobile_manipulator-main/third_party/locomotion_policy/logs/rsl_rl/go2_piper_standard_rough/2026-11-12_23-13-46_height_v5_from_v4_4700/model_14999.pt)。SHA256：`eaf224d18249cd4919dc21d4b92105f7d4bf27e65ca10566c1ff6352241d9801`。

工程短训：[model_1.pt](../outputs/2026-11-14_17-28-16_925098_engineering_noamp/model_1.pt)。SHA256：`a0bdd600a90240408db5886685cf681eaa47e768fe4968d89c7b2b5a8dfb5549`。

最终[SHA256.json](../SHA256.json)的SHA256：`4f256ecdefe7cbb75755a7192a406bab04f2bb87cc7ebb5b16feab56628d06a6`。报告、日志、输出与缓存不纳入源码清单。

上一AMP候选清单SHA256仍为`323d75c3a227caf54242f377c7bd1efcf55007247f1821c1053d9654e723c6e5`。原项目、zyh参考项目、旧checkpoint及用户已有Git改动保留。RSL PPO原源码及许可保存在[upstream/rsl_rl_ppo.py](../upstream/rsl_rl_ppo.py)；Extreme和zyh V1来源见README与SOURCE。

## 当前边界

本轮未启动新版长训练；检查时旧`lxy_climb_stability`训练PID3550241仍在运行。这里的通过仅证明工程链路和教师约束正确接入，不是步态、稳定性或30cm爬楼效果改善的证据。尚未进行新版MuJoCo验证，也未满足Isaac与MuJoCo各两组独立32回合、每组至少30/32的正式验收。
