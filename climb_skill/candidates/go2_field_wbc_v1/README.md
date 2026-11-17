# Go2 Field → GO2-PIPER / 原WBC适配候选 V1

从用户指定的原WBC初始化Climb，继续微调原Actor、Critic和新增地形编码。采用Robot Parkour Learning的Go2 Field任务方法；不是永久冻结WBC再叠动作残差。当前只完成工程检查，尚无爬楼成功率结论。

源项目：ZiwenZhuang/parkour，固定提交`5e1f4136f7fec9dac2741add63ca58d32090666f`。原始文件、许可证和下载哈希保存在[upstream](upstream/references.json)，新增来源见[extra-references](upstream/extra-references.json)。没有将Extreme Parkour与Go2 Field的奖励拼接。

## WBC的作用

WBC提供已经学会的关节控制、承重与行走网络参数。新策略的原网络从第一轮起可训练；不是单独运行一个永久冻结的底层WBC。原始WBC权重文件和冻结源码保持只读。

保留本体Actor300维、Critic333维及其排列/历史，保留12腿动作、原PaceDCMotor、PD20/1.5、原关节重排、动作滤波/缩放、1物理步延迟、小腿15.7rad/s和200Hz物理/50Hz控制。机械臂6轴目标全零，真实惯量、自碰撞和原伺服保留。原随机化和训练噪声保持。

Go2 Field原策略含GRU与速度估计器，不能直接装入用户的MLP权重。因此保留用户128/128/128 MLP主干，按上游编码方式增加`231→128→64→32` CELU地形编码，在MLP首层融合。新地形投影零初始化，初始动作/价值与WBC一致，之后所有参数可训练。首层融合用分开的两项线性乘积实现，与输入拼接等价；不是动作层残差。无教师损失、阶段输入、门控或地形相关动作限幅。Actor输入531、Critic564；Critic特权信息保留。

## 任务方法与适配边界

- Go2 Field终止：绝对横滚>1.4rad、俯仰>1.6rad；接触不直接终止，没有局部平均离地8cm终止。另保留数值有限性检查；有限楼梯地块出界归超时。臂碰撞/跟踪误差记录为诊断，不另设未经来源支持的立即重置门槛。
- Go2 Field奖励12项和系数见[config/field.json](config/field.json)。11项从固定源文件直接提取函数；站立项仅修复PyTorch不支持`abs(bool)`的兼容问题，保留源判定语义。第12项是身体采样点到楼梯阶沿5cm邻域的速度加权代价。没有额外姿态角、站高、动作平滑、位移或完成/失败奖金。总连续奖励乘实际0.02s，允许负奖励。
- 身体采样网格沿用上游base/thigh/calf，坐标见[body_measure_points.json](config/body_measure_points.json)。有限楼梯需要将阶沿映射到本项目真实位置与高度，避免不存在的额外阶沿。上游楼梯公式的1D拼接修复为逐点x-z距离；这属于张量形状适配。采样点速度权重保留原源码`omega_world × local_point`代理，不把它描述为完整物理点速度。
- 原关节能耗和限位项每个控制步采集全部4个物理子步的实际力矩、速度、位置。数据在`scene.update`更新后采集；命令与相位仍按原WBC时序生成下一帧观测。
- 课程按上游“每回合通过距离＋按通过障碍长度归一化的代价”升级/降级，阈值100/200，初始随机0～2级；取消原32回合80%窗口。归一化使用逐控制步原始代价之和除以通过长度，与上游将奖励累计除以含dt的奖励系数一致。BarrierTrack的多块赛道距离改为本有限楼梯全段通过位置；失败不升级。满级截断，平地回放不参与课程。这是有限地形适配，不声称原样复现BarrierTrack。
- 保留当前用户任务几何：10/15/20/25/30cm，1/2/3/4/4级、踏面30cm、宽4m，起点距首阶2m，45秒；速度上限0.25m/s保持在用户WBC域内。上游Go2 Field则是踏面30～50cm、3～19级、混合障碍，未擅自替换本项目场景。
- 目标命令使用Go2 Field的机身坐标目标、横向系数1.2、航向系数1、转向过大停前进和源cutoff，速度裁剪到用户WBC范围。保留原任务四足登顶后指令归零、连续3秒联合站稳的完成记录，作为用户登顶停稳要求；它不是上游奖励或姿态硬终止。
- 独立评估使用已有恢复V1：完成后观察5秒，扰动后固定2秒内需确认连续1秒稳定。训练没有这段额外评估窗口。严格站稳统计与真实物理失败分别记录。

上游Go2 Field依靠线/角速度跟踪、髋及全腿默认姿态、零指令站姿、碰撞和阶沿/限位代价塑造动作，没有在攀爬全程强制水平。其训练从行走模型继续微调，本候选也使用这一迁移方式。

PPO采用上游AdamW、初始学习率1e-4、熵系数0、每轮更新后动作标准差下限0.2；24步采样、5个epoch、4个mini-batch、KL自适应学习率、gamma0.99、lambda0.95。源WBC的动作标准差在初始化时原样复制，之后应用上游下限；不导入不兼容的GRU/速度估计器及其优化器状态。

## 命令

相对链接复用本机冻结参考；移动交接时须同时保留父项目的`wbc_reference/`、`wbc_versions/`及隔离环境路径，或用`CLIMB_WBC_REFERENCE`与`CLIMB_WBC_ROOT`配置。运行前校验：

```bash
cd /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/candidates/go2_field_wbc_v1
python3 verify.py
source env.sh
python -B -m unittest discover -s tests -v
```

另开训练，不对旧V4使用`--resume`；更改了任务和网络合同，必须从原WBC初始化新run：

```bash
tmux new -s lxy_climb_go2field
cd /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/candidates/go2_field_wbc_v1
bash train.sh \
  --init-from /mnt/miaojigui/lxy/go2_mobile_manipulator-main/third_party/locomotion_policy/logs/rsl_rl/go2_piper_standard_rough/2026-11-12_23-13-46_height_v5_from_v4_4700/model_14999.pt \
  --num-envs 4096 --iterations 20000 --headless --device cuda:0
```

该命令尚未启动长训练。旧V4进程和产物保留。候选通过工程检查也不等于学会20～30cm；正式验收仍须Isaac与MuJoCo各两组独立32回合且每组至少30/32。
