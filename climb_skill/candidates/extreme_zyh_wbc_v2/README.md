# Extreme Parkour + zyh Climb V1 / 原WBC平地约束 V2

本版按用户要求**去掉AMP和共享运动参考成本**。Climb从指定原WBC初始化；训练时保留一份冻结原WBC，平地用它的动作分布约束Climb，跨阶关闭约束。机械臂保持零位，原电机、PD、延迟、观测/动作顺序不变。

本目录是独立候选 `extreme_zyh_wbc_v2`，V2指本适配器第二版；自有方法参考仍是用户zyh **V1**。上一版AMP候选和旧训练产物保留。没有启动新的长训练，工程检查不代表爬楼效果已改善。

## 平地如何参考你的WBC

1. 同一个源checkpoint完整初始化Climb的Actor/Critic，并复制其Actor与动作标准差作为冻结教师。教师不在优化器中，也不接收梯度。
2. 教师接收Climb当时实际使用的Actor观测前300维，包括同一份历史、指令和训练噪声，不使用另一份运动示范或无负载Go2数据。
3. 机身名义四角与四足的XY地形查询都落在同一高度平面时，标记为平地。不同高度的跨阶状态关闭约束。地面和顶台都可启用；失去接触或速度低不会单独关闭约束。
4. PPO每个minibatch增加 `1.0 * mean(mask * sum_actions(KL(原WBC || Climb)))`，与PPO主损失一起反向传播和裁剪梯度。该系数是本项目明确适配的初值，未经效果调参；不是Extreme或V1原系数。不修改环境回报，不替换实际动作。
5. `wbc_flat_mask`只是跟随观测存入rollout的训练标签，不拼入Actor/Critic。推理仅运行Climb Actor，不需要教师、标签或AMP数据。

这是一项软约束，不能保证训练后平地动作与原WBC始终相同；应通过配对评估确认保留效果。原WBC作为教师固定，Climb的Actor/Critic/地形网络继续训练。

## 保留的方法和来源

- **Extreme Parkour**：[chengxuxin/extreme-parkour](https://github.com/chengxuxin/extreme-parkour)，固定提交 `d2ffe27ba59a3229fad22a9fc94c38010bb1f519`；13个原奖励函数保留，逐数值核对。包括目标方向运动、朝向、动作/关节加速度/力矩平滑、腿碰撞和绊碰。feet_edge适配有限阶沿5cm邻域，保留接触过滤和level>3。[原源码](upstream/extreme_legged_robot.py)。
- **用户 zyh V1**：以 `outputs/V1/train-20261019-110256-00f00wtw/source` 和匹配配置为准。保留平地支撑姿态/角速度/滑动、超速、目标二阶差分、全程承重滑动、腾空、朝向/路径、臂误差、腿软限位、PPO参数和3成功/3失败课程。[V1配置](upstream/zyh_v1/config.json)、[来源清单](upstream/zyh-references.json)。V1是恢复后基线；本候选不使用其策略权重。
- **原WBC**：model_14999的17个策略张量完整复制，原Actor300/Critic333和特权信息、5帧历史、MLP128/128/128、12腿动作及排列、PaceDCMotor、腿PD20/1.5、1物理步延迟、小腿15.7rad/s、动作缩放0.5/滤波0.8、物理200Hz/控制50Hz、原噪声/随机化均保留。臂六轴目标零。
- **PPO实现**：基于当前安装的RSL-RL3.3.0 `PPO.update` 增加上述一项KL损失与日志，源代码保存在 [rsl_rl_ppo.py](upstream/rsl_rl_ppo.py)。不支持额外RND/对称增强/循环策略，防止标签与样本错位。

WBC平地KL是刚刚确认的适配方案，不声称是Extreme/V1原样实现。V1的AMP/共享相位参考、后腿目标裁剪、起步动作缩放、不同动作缩放/延迟和臂重力前馈不移植；V3跨沿质量奖励/课程和V22探索保护不启用。

## 观测、奖励和任务

保留已有231点实时地形射线适配器（231→128→64→32 CELU），Actor531/Critic564，地形首层投影零初始化，使初始动作/价值与原WBC精确一致。这不是Extreme/V1的923维网络，没有移植其速度估计器或历史潜变量训练。

完整系数见 [method.json](config/method.json)。本轮环境奖励、物理失败和任务完成条件与上一候选一致；移除的是PPO内AMP风格回报与共享运动参考成本，并添加原WBC平地KL辅助损失。平地姿态/平地滑动仅在同平面且真实承重时启用，跨阶释放必要俯仰。登顶停步用源WBC零速/转向/高度奖励，参考真实平台高度。原四足支撑+连续3秒稳定完成保留；评估保留5秒观察、2秒恢复期限、1秒稳定确认。

失败仍为Extreme式横滚/俯仰绝对值>1.5rad、根高度相对地块原点<−0.25m及非有限值；45秒或出界超时。保留负回报、零终态奖金；没有机身/臂5N接触硬终止，也不复制V1的2N终止。

楼梯10/15/20/25/30cm，1/2/3/4/4级，踏面30cm、宽4m；从最低级开始，连续3成功升级/3失败降级。PPO仍按V1：Adam、初始lr0.0002、KL自适应1e−5～1e−2、entropy0.01、24步/环境、5epoch×4mini-batch、gamma0.99、lambda0.95，不加V22标准差截断。

## 检查与训练命令

```bash
cd /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/candidates/extreme_zyh_wbc_v2
python3 verify.py
source env.sh
python -B -m unittest discover -s tests -v
```

新训练必须从原WBC初始化，或从本版来源一致的checkpoint恢复。AMP版和旧Climb权重不能直接resume到本版；checkpoint保存冻结教师权重/标准差/源哈希、学生、优化器和课程。本版不读取外部步态数据，也没有判别器/运动回放状态。

```bash
tmux new -s lxy_climb_noamp
cd /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/candidates/extreme_zyh_wbc_v2
bash train.sh \
  --init-from /mnt/miaojigui/lxy/go2_mobile_manipulator-main/third_party/locomotion_policy/logs/rsl_rl/go2_piper_standard_rough/2026-11-12_23-13-46_height_v5_from_v4_4700/model_14999.pt \
  --num-envs 4096 --iterations 20000 --headless --device cuda:0
```

旧训练当前仍占用同一GPU，长训由用户启动前协调资源。本轮仅运行8环境工程检查。正式能力验收仍须Isaac和MuJoCo各两组独立32回合、每组至少30/32；本版尚无MuJoCo或实机结论。共享资产通过CLIMB_ROBOT_USD配置，Isaac和MuJoCo环境保持隔离。
