# Extreme Parkour + zyh Climb / 原 WBC 适配 V1

独立候选：参考 Extreme Parkour 的目标方向奖励、动作/力矩平滑和足端接触处理，并按用户指定以 `zyh/climb_skill` 的 **V1** 为主要自有参考，采用其平地 AMP、共享相位参考、平面稳定、运动质量成本和 PPO 配置。保留原 WBC 控制合同。当前仅工程验证，尚未训练出新的爬楼能力。

这不是完整 Extreme Parkour 复现，也不是 zyh 的原权重直接移植。模型和程序通过 [SOURCE.json](SOURCE.json)、[method.json](config/method.json) 及固定源码快照追溯。原 lxy Climb、Go2 Field 候选、zyh 项目、旧权重和旧训练保持原样；本候选没有启动长训练。

## 为什么改

原 Go2 Field 候选没有直接的动作变化、关节加速度、力矩变化惩罚，也没有 zyh 的 AMP/共享相位参考。它与仍在运行的冻结 WBC V4 是两套不同代码；此前只运行了2轮工程检查，不能把旧V4的录像当作该候选成绩。本版本补充上述源方法，不把未经训练的新代码称为效果改善。

## 来源与实际移植范围

1. **Extreme Parkour**：[chengxuxin/extreme-parkour](https://github.com/chengxuxin/extreme-parkour)，固定提交 `d2ffe27ba59a3229fad22a9fc94c38010bb1f519`。原奖励函数和配置分别保存在 [extreme_legged_robot.py](upstream/extreme_legged_robot.py) 与 [extreme_legged_robot_config.py](upstream/extreme_legged_robot_config.py)。13个不依赖其网格的奖励函数直接提取并逐数值对照；feet_edge单独适配有限楼梯几何。
2. **用户 zyh Climb V1**：以 `outputs/V1/train-20261019-110256-00f00wtw/source` 和匹配config为准，该运行源码与当前V1相关模块逐文件核对。复制其 [AMP](upstream/zyh_v1/learning/amp.py)、[共享相位参考](upstream/zyh_v1/learning/motion_reference.py)、[平地稳定](upstream/zyh_v1/tasks/direct/climb_skill/mdp/flat_stability.py)，运动质量来自 [gait_quality.py](upstream/zyh_v1/tasks/direct/climb_skill/mdp/gait_quality.py) / [flat_walking.py](upstream/zyh_v1/tasks/direct/climb_skill/mdp/flat_walking.py)。系数见 [V1配置](upstream/zyh_v1/config.json)。没有加载zyh策略权重。V3/V22快照仅保留为差异对照，不采用V3跨沿质量奖励/课程或V22探索保护。来源路径与哈希逐文件记录在 [zyh-references.json](upstream/zyh-references.json)。V1为用户重建后的基线，并非原始截图权重。
3. **用户原 WBC**：model_14999的17个策略张量完整初始化，原Actor/Critic均继续训练。登顶停步使用源WBC原线速度、转向和高度跟踪公式/系数，解决行走参考不适合静止目标的问题。

## 控制与观测

保留 WBC 的 Actor300 / Critic333、5帧历史和特权信息、关节排列、12腿动作、PaceDCMotor、PD20/1.5、1物理步延迟、小腿15.7rad/s、动作缩放0.5/滤波0.8、原噪声和随机化。物理200Hz，控制50Hz。机械臂6轴目标零。

为了原权重初始化，仍用用户MLP128/128/128及已有231点射线输入适配器；Actor531 / Critic564。新增地形首层投影零初始化，使初始动作和价值与原WBC精确一致。地形编码231→128→64→32 CELU来自前一适配器，不能称为Extreme原观测或网络；没有移植其923维观测、估计器/历史编码训练。无永久冻结教师、动作残差或动作门控。

没有复制zyh的0.25动作缩放、额外后腿目标裁剪、起步动作缩放、不同PD/延迟、机械臂重力前馈。它们会改变WBC控制合同。

## 奖励与终止

Extreme原系数：目标方向速度1.5、目标朝向0.5、垂直速度−1、横滚俯仰角速度−0.05、平地姿态−1、关节加速度−2.5e−7、腿碰撞−10、动作变化L2范数−0.1、力矩变化−1e−7、力矩平方−1e−5、髋姿态−0.5、全腿姿态−0.04、足端绊碰−1、足端边缘−1。碰撞以大腿/小腿刚体合力>0.1N计数；没有机身/机械臂碰撞硬终止。

明确的几何适配：Extreme `env_class==17` 改为zyh真实同平面且至少两足承重的判定，因而地面和顶台均可恢复水平，跨高度上阶时释放。feet_edge保留接触过滤与level>3条件，把原网格边缘mask换为真实有限阶沿5cm邻域。这不是原网格逐像素复现；在本5级课程中该项仅第4级（30cm）启用。

附加V1项：平地姿态超差−4、平地角速度超差−0.3、平地承重脚滑动−0.5、超速−2.5、臂零位误差−5、腿软限位−2；另有全程腾空−1、固定前进朝向−2、实际关节目标二阶差分−0.09、全程真实承重脚滑动−0.3、路径偏差−0.3。原V1平地滑动与全程接触滑动是两项，此处也分别记录。超速使用V1机身名义覆盖面的几何mask，在平地腾空或拖脚时仍生效；姿态与平地滑动仍需真实支撑。目标二阶差分用实际WBC滤波后的腿目标，不改目标本身。

保留负回报，与V1一致，与Extreme总奖励截零不同；不复制V1的进度奖励2、成功+20/失败−10或起步动作渐放，避免把单箱任务的终态/起步控制直接套用到现有WBC楼梯任务。姿态容差0.08rad、角速度容差0.4rad/s、脚滑动容差0.08m/s、软速度界0.45m/s。所有系数完整记录在method.json。

登顶指令归零后，停用行走目标比值与移动AMP，启用WBC原零速奖励2（sigma0.10）、零转向奖励0.5（sigma0.25）、平台相对高度奖励1（sigma0.01）。高度查询使用真实顶台平面，不用跨楼梯扫描平均地面。此处是为用户登顶停稳任务做的显式WBC适配，不声称Extreme自带该阶段。

物理失败：横滚或俯仰绝对值>1.5rad，或根高度相对地块原点<−0.25m（对应Extreme掉出世界），另有非有限数值检查。45秒/地块出界为超时。没有5N身体接触、局部平均地面8cm终止，也没有复制zyh的2N机身/臂硬终止。登顶仍要求四足真实支撑并连续3秒满足原稳定指标，评估仍使用5秒观察、2秒恢复期限、1秒稳定确认。

## AMP与课程的数据

AMP是用户zyh实现：30维状态=q12、体线速度3、体角速度3、qdot12，20ms连续转换60维；仅风格特征重排为FL/FR/RL/RR各hip/thigh/calf，WBC观测和动作排列不变。固定数据来自zyh的 `data/amp_pairs.json`，原始来源是 [公开Go2 0.4m/s运动参考](https://github.com/haozhang04/wmp_go1/blob/65cf1afd13e4792bce7b9def6f44372ecbb3cdf0/datasets/go2_motion/go2_forward_0.4mps.txt)。这是未携带Piper的参考，不能称为当前WBC录像或30cm楼梯示范。

判别器512/256、风格系数2、共享参考成本1、梯度惩罚10、batch1024、4次判别器更新/轮、回放65536、左右镜像均按zyh配置。四腿聚合误差后选同一参考相位，不能各腿独立挑姿态。机身四角投影落在同一高度平面才启用移动风格，避免跨台阶时强迫平地步态；停步指令下关闭。跨reset/终止/超时的转换不进入回放。AMP判别器、归一化、优化器、回放和数据哈希都随checkpoint保存并严格续训恢复。

PPO按V1：Adam、初始lr0.0002、KL自适应范围1e−5～1e−2、entropy0.01，不添加V22的std截断。初始化std和参数化保留原WBC，不复制V1的独立log_std网络。24步/环境、5epoch×4mini-batch，gamma0.99、lambda0.95。环境奖励和AMP两项分别记录；PPO实际优化两者之和。V1的923维观测、速度估计器/历史潜变量训练未移植，WBC原Critic特权契约保留。

楼梯保持10/15/20/25/30cm、1/2/3/4/4级、30cm踏面、宽4m。课程从最低级开始，按V1连续3成功升级/3失败降级。V1是5～20cm单箱7级，几何与高度范围按用户此前要求适配为楼梯，不宣称完全复刻V1。V1配置关闭跨沿质量奖励和接近质量课程，本候选同样不启用；仅保留每脚每阶沿跨越/低净空诊断（20ms插值代理），不影响奖励、终止或升级条件。

## 检查与训练命令

```bash
cd /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/candidates/extreme_zyh_wbc_v1
python3 verify.py
source env.sh
python -B -m unittest discover -s tests -v
```

新长训练由用户启动，旧V4/Go2Field权重不支持本候选resume；必须从原WBC初始化新run。当前同GPU已有训练，启动前应核对资源。

```bash
tmux new -s lxy_climb_extreme_zyh
cd /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/candidates/extreme_zyh_wbc_v1
bash train.sh \
  --init-from /mnt/miaojigui/lxy/go2_mobile_manipulator-main/third_party/locomotion_policy/logs/rsl_rl/go2_piper_standard_rough/2026-11-12_23-13-46_height_v5_from_v4_4700/model_14999.pt \
  --num-envs 4096 --iterations 20000 --headless --device cuda:0
```

本候选工程检查不等于姿态已改善。正式能力验收仍须Isaac与MuJoCo各两组独立32回合、每组至少30/32；尚无实机放行结论。移植时同时保留父项目冻结WBC参考，资产通过CLIMB_ROBOT_USD指定，Isaac/MuJoCo环境隔离。
