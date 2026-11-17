# Climb V3：修复停滞收益、探索约束和课程阻塞

本候选为 `extreme_zyh_wbc_v3_video`，来自修复版 `../extreme_zyh_wbc_v3`；只增加课程录像编排，奖励和学习规则不变。V3 是本适配器版本，用户项目参考仍为 **zyh V1**。不修改原 WBC、原 Climb、zyh/climb_skill 或旧训练产物。当前长训练已停止；诊断和检查见 [原修复报告](reports/parent_v3/REPAIR_CN.md)。

## 改动与来源

- 保留 [Extreme Parkour](https://github.com/chengxuxin/extreme-parkour/tree/d2ffe27ba59a3229fad22a9fc94c38010bb1f519) 的目标方向速度奖励和原 13 项函数；[固定源码](upstream/extreme_legged_robot.py)。朝向项组合改用 [zyh V1](upstream/zyh_v1/tasks/direct/climb_skill/mdp/geometry.py) 的实际前进比例门控，原地或后退不能赚取朝向奖励。
- 从 [V1 配置](upstream/zyh_v1/config.json) 恢复成功 +20、物理失败 −10，一次性计入，**不乘控制 dt**。成功仍要求原任务连续稳定 3 秒，课程升级不发成功奖金。不额外添加进度奖励或任意停滞惩罚。
- 停步奖励保持原速度/转向/高度三项与系数，但额外要求已登顶、当前在最终平台真实承重；零速度指令本身不够。这是本任务适配，未声称来自 Extreme。
- 原 WBC 平地辅助损失改为固定教师协方差的均值 KL：`sum((teacher_mean-student_mean)^2/(2*teacher_std^2))`，系数仍 1。保留名义平地动作，不再强迫学生探索标准差贴近教师。无标准差重置、截断或手写退火。此辅助损失是本项目适配，非 Extreme/V1 原算法。
- 课程按 V1 最近 0.75 秒四足实际承重证据、0.3 秒登顶几何持续确认，至少两足当前承重、姿态/航向/机械臂符合条件；有限楼梯的几何适配见 [traversal.py](climb/traversal.py)。连续 3 个合格回合升级、3 个不合格回合降级；本回合随后物理失败取消资格。原任务严格成功也算合格。**任务成功和评估的连续稳定 3 秒门槛未降低**。

完整配置见 [method.json](config/method.json)，固定来源见 [SOURCE.json](SOURCE.json)。保留负回报。物理失败仍为横滚/俯仰绝对值 >1.5 rad、根高度相对地块原点 <−0.25 m 或非有限状态；45 秒/出界按原超时处理。未添加旧版机身/臂 5N 碰撞硬终止。

## 保留的控制与训练合同

原 WBC Actor300/Critic333（含特权信息）、5 帧历史、128/128/128、12 腿关节动作及重排、PaceDCMotor、PD20/1.5、5ms 延迟、小腿15.7rad/s、动作缩放0.5/滤波0.8、物理200Hz/控制50Hz、源随机化和传感/动作噪声均保留，机械臂六轴目标零。Actor/Critic 叠加已有231点当前地形射线，得到531/564维；编码器231→128→64→32，CELU。平地教师只看相同采样观测中的原300维，地形标签只进学习器，不进Actor/Critic。

10/15/20/25/30cm，分别1/2/3/4/4级，踏面30cm、宽4m。PPO初始lr0.0002、KL自适应1e−5～1e−2、entropy0.01、24步/环境、5epoch×4mini-batch、gamma0.99、lambda0.95。无AMP、判别器或外部动作数据。WBC用于初始化和冻结平地教师，学生本体仍可学习；跨阶几何关闭平地教师约束。

## 检查与显式迁移

```bash
source env.sh
python verify.py
python -B -m unittest discover -s tests -v
```

`--init-from` 从来源匹配的原WBC新建；`--resume` 仅恢复同一V3完整合同。旧V2不能直接resume；新增 `--adapt-from` 仅接受已审计V2来源清单，逐项核对控制/观测/地形、冻结教师与原WBC权重。迁移保留学生Actor/Critic/标准差及冻结教师，**重置优化器、轮数、课程**，记录旧轮数与哈希。迁移不把 model5000 当作新的平地教师。

需要正式启动时使用以下命令；本次修改没有启动此长训练：

```bash
tmux new -s lxy_climb_v3
cd /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/candidates/extreme_zyh_wbc_v3_video
source env.sh
python -u curriculum_train.py \
  --adapt-from ../extreme_zyh_wbc_v2/outputs/2026-11-14_17-35-28_531337_noamp_wbc_flat_v2_4096_20k/model_5000.pt \
  --num-envs 4096 --iterations 20000 \
  --device cuda:0
```

部署资源用父项目环境变量配置；共用USD通过CLIMB_ROBOT_USD。环境保持隔离。工程检查不是训练效果验收；必须在Isaac和MuJoCo各两组独立32回合中每组至少30/32，才可进入分级实机验证。本候选尚无此结论。

## 每档课程的自动评估与录像

上面的 `curriculum_train.py` 是自动入口：首次有一个楼梯环境连续三回合达到已有课程合格条件时，在当前PPO更新结束后保存checkpoint并退出仿真。随后串行进行该高度32个独立回合评估和1个固定种子完整回合录像，再加载同版checkpoint恢复优化器、学习率和课程状态。暂停/恢复会重置当前未完成的物理回合，不声称逐物理步连续。总新训练更新数仍为 `--iterations`，录像不占训练轮数。

触发高度为10/15/20/25/30cm，对应1/2/3/4/4级。30cm达到同样的三回合条件也会录，哪怕级别已到上限。每档首次触发一次；已录档位随checkpoint保存，后续降级/再升级和正常续训不重复触发。首次升级不是“整档已经学会”，32回合结果与视频分别保存，失败视频也保留。若训练始终未达某档门槛，该档没有自动视频，不能写成已完成课程。评估/录像失败时自动流程停止并保留训练checkpoint，避免丢失待录任务。

录像使用确定性动作，关闭观测/动作附加噪声，保留物理随机化和推扰；25fps、960×540，侧面固定机位，包含完整上阶、连续3秒稳定完成及随后5秒恢复观察，失败/超时也录到终点。未进行成功片段筛选。训练本身的探索和噪声不变。单回合视频与32回合评估使用不同固定开发种子，这一组Isaac评估不代替两引擎正式验收。

产物在 `outputs/<时间>_stage_videos/`：

- `job.json`：总体进度、当前checkpoint和待录档位。
- `training/`：各训练段及完整来源/优化器/课程checkpoint。
- `stage_0_10cm/` 至 `stage_4_30cm/`：`evaluation.json`、`video.json`、`video_video/*.mp4`、`summary.json`。
- `segment_*.log`：各训练段日志；各档目录保留评估/编码日志。

若录制或评估中断，可以继续同一任务（不要重新 `--adapt-from`）：

```bash
source env.sh
python -u curriculum_train.py --resume-job /完整路径/outputs/时间_stage_videos
```

该命令读取任务内保存的环境数/总轮数/设备，先完成未完成的评估录像再续训。异常中断训练段若没有写出段结束标记，恢复会从该段起点checkpoint重跑该段；途中定期checkpoint仍保留，可人工检查后恢复，不把未确认结束的段计作已完成。重跑使用新的训练输出目录，不覆盖旧产物。工程验证结果见 [录像检查](reports/STAGE_VIDEO_CN.md)。
