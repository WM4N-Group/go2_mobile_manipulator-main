# Climb 15600轮分项终止复测与Parkour源码对照

记录时间：2026-11-14T15:12:00.732749+08:00。

## 核心结论

20～30 cm共95次失败中，87次触发机身/髋/大腿接触，另外8次仅角度超限。离地过低触发0次。30 cm全部32次都是base机身接触；没有倾角超限或低离地触发。

本次在独立评估进程中增加重置前逐项日志，不修改训练源文件、终止条件、动作或奖励。复用第15600轮同一权重、种子10001、176环境布局、物理随机化、确定性动作与恢复V1协议。176回合成败、超时、终止步数、登顶时间和阶段全部与上次一致，终态根位置最大差为0 m。因此这是对同一组原结果的分项复现，而非使用另一个模型解释历史失败。

## 触发计数

| 台阶 | 失败数 | 机身/髋/大腿接触 | 机械臂接触 | 横滚超限 | 俯仰超限 | 低离地 |
|---|---:|---:|---:|---:|---:|---:|
| 20cm | 31 | 26 | 7 | 0 | 6 | 0 |
| 25cm | 32 | 29 | 1 | 2 | 1 | 0 |
| 30cm | 32 | 32 | 0 | 0 | 0 | 0 |

同回合可同时触发多项，列不能直接相加。其他原终止项（机械臂跟踪超时、运动故障、非有限数、侧/后边界）在这95次失败中均未触发。

互斥分类：

- 20 cm：18次仅身体接触；7次机械臂与身体接触同时触发；5次仅俯仰超限；1次俯仰与身体接触同时触发。
- 25 cm：28次仅身体接触；1次机械臂与身体接触同时触发；1次仅俯仰超限；2次仅横滚超限。
- 30 cm：32次全部仅base机身接触。

30 cm的base接触峰值范围22.68～3131.72 N，中位数2213.30 N。25 cm有27回合base接触，中位数643.22 N；20 cm有12回合base接触，中位数1126.65 N。这些是传感器最近3次物理采样的合力模最大值，不是平均力或持续载荷，也不应直接解释成真实硬件冲击。结果表明不能把当前失败全部描述成“略超5 N的轻微擦碰”。

20 cm另有FR_thigh 8回合、FL_thigh 3回合、RL_thigh 2回合、RR_hip 3回合；同回合可能多个刚体接触。机械臂触发部位均为link1，且8次高台阶臂接触均同帧伴随FR_thigh接触、两者峰值数值相等，提示应排查臂腿自碰撞。但净接触力没有接触对和另一物体身份，不能据此确认自碰撞，更不能直接称为机械臂撞台阶。

所有高台阶失败都未进入登顶恢复；30 cm失败时根局部x=1.654～1.775 m，首阶前沿x=2.0 m。结合base接触，说明机身已发生接触，但日志仍不能给出接触对象与接触点。详见[逐回合分项日志](batch.json)、[统计](summary.json)。

## 当前规则的来源与问题

当前Climb在[climb/env.py](/mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/climb/env.py:123)直接调用父环境_get_dones，继承所选V5 WBC中的以下任务规则：身体/臂合力>5 N立即终止；绝对横滚/俯仰>0.8 rad立即终止；根部相对局部扫描平均地面低于8 cm立即终止。它们的作用是排除非足接触、严重倾斜与低趴状态；具体数值并非Parkour参考所要求，也没有对应爬楼验证证明其适用性。

保留冻结策略的观测、动作、关节重排、电机、PD与延迟合同，不要求保留原行走任务的全部终止条件。当前实现参考了观测与部分奖励，却未相应适配终止逻辑，这个遗漏不能归结为模型能力不足。

## 开源项目实际如何做

### Extreme Parkour（固定提交d2ffe27）

[实际check_termination](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27ba59a3229fad22a9fc94c38010bb1f519/legged_gym/legged_gym/envs/base/legged_robot.py#L290-L305)先将reset_buf清零，随后只合并超时/完成目标、绝对横滚或俯仰>1.5 rad（85.94°）、世界坐标root_z<−0.25 m。函数没有按接触力终止。即使配置中还有terminate_after_contacts_on=['base']，也不能据配置字段声称实际会接触即终止。

[奖励实现](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27ba59a3229fad22a9fc94c38010bb1f519/legged_gym/legged_gym/envs/base/legged_robot.py#L1226-L1276)包括目标方向速度、目标朝向、角速度、动作变化、力矩/关节加速度、髋/全腿偏离默认姿态、碰撞、踢阶和支撑边缘惩罚。[系数](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27ba59a3229fad22a9fc94c38010bb1f519/legged_gym/legged_gym/envs/base/legged_robot_config.py#L293-L310)中collision=-10，ang_vel_xy=-0.05，hip_pos=-0.5，dof_error=-0.04。

显式orientation是投影重力xy分量平方，但只在env_class==17启用，其余地形清零；[地形代码](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27ba59a3229fad22a9fc94c38010bb1f519/legged_gym/legged_gym/utils/terrain.py#L284-L294)确认17是flat=True的Parkour平地类别。它并不强制跨障碍全程保持水平，也没有本项目“相对局部扫描地面8 cm”这项终止逻辑。

### Robot Parkour Learning：Go2 Field（固定提交5e1f413）

[Go2Field配置](https://github.com/ZiwenZhuang/parkour/blob/5e1f4136f7fec9dac2741add63ca58d32090666f/legged_gym/legged_gym/envs/go2/go2_field_config.py#L151-L180)明确设置terminate_after_contacts_on=[]，将thigh/calf/base放入碰撞惩罚名单，collision=-0.05。横滚阈值1.4 rad（80.21°），俯仰1.6 rad（91.67°）。继承的termination_terms只有roll、pitch，未启用本项目局部地面8 cm的高度终止。注意其Go2Rough基础任务仍保留base接触终止；不能将Field结论泛化到所有配置。

Field通过线速度/角速度跟踪、具名髋关节与全腿默认角偏差、零指令时默认站姿偏差、能耗/力矩/限位、碰撞和[体积采样点穿透代价](https://github.com/ZiwenZhuang/parkour/blob/5e1f4136f7fec9dac2741add63ca58d32090666f/legged_gym/legged_gym/envs/base/legged_robot_field.py#L503-L508)塑造动作。Field奖励scales中未列显式orientation项。其[楼梯配置](https://github.com/ZiwenZhuang/parkour/blob/5e1f4136f7fec9dac2741add63ca58d32090666f/legged_gym/legged_gym/envs/go2/go2_field_config.py#L94-L105)是10～30 cm、踏面30～50 cm、3～19级且级数课程，与当前固定30 cm踏面和1/2/3/4/4级不同。

两者都是不带本项目PiPER臂的机器人任务，没有可直接照搬的机械臂碰撞处理。

## 如何理解并修正

现有证据支持将任务终止策略与冻结WBC控制合同分开设计：参考上游，将短暂髋/大腿接触作为软代价并给策略继续调整的机会；攀爬允许必要倾斜，以较宽姿态失效边界判断严重失败，平地/登顶恢复另有姿态、角速度、动作平滑与停步目标；不能把同一水平姿态硬门槛施加到整个攀爬过程。局部平均高度在阶沿附近是否适合作为立即终止信号需单独验证，本次95次失败没有由它触发。

但当前30 cm多数已出现较大机身接触峰值，解除5 N立即终止并不等于必然能恢复。需要在新候选中比较保持电机/冻结Actor等合同、只改变任务终止和相应软代价后的完整轨迹，评估能否实际跨越并恢复稳定，而不是仅延后结束时间。臂link1与FR_thigh的同帧成对接触也应先定位接触对。

本次没有更改或重启正在运行的训练；没有进行放宽终止条件的反事实测试。本报告是Isaac开发诊断，不是跨仿真正式验收。

## 复现与来源

- 策略SHA256：`4dba82423b9e45304e45e8f7d58d0189e57edff039629001ed71278ba6ea6ec3`。
- [命令与方法](method.json)、[run.sh](run.sh)、[probe.py](probe.py)、[日志](batch.log)、[退出码](exit-code.txt)。
- [源码一致性](source-check.json)：归档32个项目文件及67个所选V5参考文件逐字节匹配；根校验清单299项通过。归档wbc_reference路径对应所选V5，不应误比根默认V2参考。
- [开源源码下载、固定提交与哈希](upstream/references.json)、[结构化对照](upstream-comparison.json)。
- [上次原结果](../climb-progress-15600-20261114-140734/latest-all-stages.json)。
