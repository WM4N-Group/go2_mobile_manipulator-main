# Climb 稳定性 V4 实施与验证

2026-11-13。根据用户确认实施此前[姿态诊断与方案](../climb-config-audit-20261113-204044/REPORT_CN.md)。仅修改 lxy/climb_skill；zyh/climb_skill、原WBC和旧9999产物不修改。新版本是未训练验收候选，工程测试不表示姿态已经改善。

## 实施内容

- 原始WBC Actor完整加载后冻结，同时作为当前同状态在线动作教师；原Critic继续学习。保存checkpoint前逐张量检查Actor未改变。没有回放旧WBC轨迹，也没有把已经退化的9999 Actor当成原教师。
- 新增有界Actor修正：`(.1 + 1.9 * gate) * tanh(correction)`，动作单位；经过原0.5缩放后平地最大0.05rad、攀爬最大1rad。扫描高度跨度3～15cm形成平滑目标门控，每秒最多变化1；攀爬阶段允许完整修正，登顶恢复2秒渐退。原滤波、PD与延迟历史连续保留。
- PPO增加在线动作均值MSE，系数1.0；教师与学生使用同一时刻、同一含噪本体输入。权重在平地和恢复时按地形平坦度、真实支撑与修正退让程度生成；不在上阶时强制模仿平地动作。原PPO clip、优势与value计算保留，KL自适应学习率范围改为1e-5～3e-4。短检查发现冻结Actor后低动作KL会很快推高LR，因此增加上限保护仍在学习的Critic。独立PPO子类限定当前单设备前馈配置，对未支持的RND/镜像/分布式显式拒绝。
- 路线分接近、攀爬、恢复、保持。四足当前落台支撑且进入终点区域后平滑归零运动指令，滑回阶沿则重新攀爬。没有新增技能间瞬时raw动作切换。
- 本体/扫描输入仍为531/564维，原WBC实际接收的300/333维和全部顺序保持。另加4维阶段one-hot及1维门控，实际Actor536、Critic569维；辅助`wbc_teacher_weight`仅用于训练损失。该阶段上下文依赖路线和落台/接触判定，实机需匹配定位和感知，不是已交付的无感知实机接口。
- 保留Extreme朝目标方向速度与朝向奖励。平地/恢复加强roll、pitch、站高、角速度、脚滑、腿姿态与动作平滑；攀爬允许必要俯仰，大部分姿态/平滑系数保持旧攀爬强度。新增恢复质量+2、严格稳定支撑+1，连续项仍乘dt。恢复阶段取消前进位移奖励，避免为前冲得分。
- 新成功条件：连续3秒四足当前垂向力各>5N、roll<.10rad、pitch<.12rad、相对平台30cm站高误差<3cm、总线速度<.08m/s、总角速度<.20rad/s、最大足水平速度<.05m/s、默认腿角误差RMS<.25rad、运动指令范数<.02。使用整数控制步计时，中断清零。
- 评估默认严格完成后原物理回合再保持5秒；发生任何稳定条件丢失即失败，并保留“曾完成/保持失败/最终成功”不同字段，不允许后续恢复或自动reset掩盖失稳。训练在严格3秒完成时终止。
- 保留10～30cm、1/2/3/4/4级课程和20%在线平地；按新完整任务成功晋级。机械臂仍全零目标，PaceDCMotor、逐关节电机参数、50/200Hz时序、物理随机化及原观测/动作噪声均保留。

完整阈值见[config/stability.json](../../config/stability.json)，奖励见[rewards.py](../../climb/rewards.py)，算法见[ppo.py](../../climb/ppo.py)。这些数值是待训练候选，需要后续按原WBC站立分布和同初态对照校准；当前不承诺所有联合条件均能学到。

## 来源与兼容

合同升级为 `go2-piper-climb-frozen-wbc-stability-v4`。从原WBC建立新run，原v2/v4/v5来源选择仍有效；旧V3 checkpoint不能直接套用V4结构续训。V4自身可恢复optimizer和课程；恢复学习率取自checkpoint，训练轮数从上一轮之后开始。

旧9999及母本14999的[哈希](baseline-hashes.json)保留。修改前代码包：[before-source.tar.gz](before-source.tar.gz)，其根校验清单：[before-SHA256.json](before-SHA256.json)。旧运行自身params源码包也原样保留。旧模型能力结果继续引用[最终效果报告](../climb-final-check-20261113-202505/REPORT_CN.md)，不换成新完成条件重解释历史成绩。

## 验证记录

- [unit-tests.log](unit-tests.log)：24项测试通过，包含真实PPO梯度更新、冻结教师逐张量不变、修正限幅、教师mask、低KL学习率封顶、精确3秒计时、5秒同回合保持和失稳不可抹除、保存加载、来源合同和原几何测试。
- [physics-check.json](physics-check.json)：4环境100控制步通过；原Pace、零臂、指令/奖励时序、局部重置隔离和五档射线几何匹配；最大扫描几何误差<1e−6m。模拟完成锁存后的空中失稳被拒绝，仅为工程注入测试，不是成功能力样本。
- [final-train-smoke.log](final-train-smoke.log)：指定14999母本、8环境2轮完成；新教师损失正常记录，无非有限训练结果，初始动作和值函数与母本完全一致。随后[final-resume-smoke.log](final-resume-smoke.log)恢复optimizer和课程，再跑1轮；optimizer步数20→40→60，学习率各checkpoint均为3e-4，没有超过新上限。
- 最终三个checkpoint的原Actor共8个张量与14999逐字节数值一致，最大差0；原Critic和修正分支可学习。权重/来源与optimizer比对见[model-integrity.json](model-integrity.json)。
- [最终评估工程回合](final-evaluation-engineering.json)：seed271828、10cm一级、首回合1/1。第538控制步登顶进入恢复，第825步达到连续3秒严格稳定，第1075步完成随后250步（5秒）保持，期间无reset、无稳定条件丢失。这证明新完成/延长保持流程可运行，不代表已取得稳定成功率或高阶能力。
- [最早两回合工程评估](evaluation-engineering.json)为0/2，均在攀爬阶段失败、无缺失终态、未进入严格完成。该模型仅做过几轮工程更新，且与最终单回合使用不同种子，不能把0/2→1/1解释成学习率修复带来的能力改善。学习率封顶后的检查另存新目录，早期结果保留。
- 汇总见[checks.json](checks.json)，修改diff见[changes.patch](changes.patch)，文件校验见[SHA256.json](SHA256.json)。

本次没有启动正式长训练。仍需训练后按平地步态、各档楼梯、登顶恢复及5秒保持分别对照旧9999和原WBC；之后做同版Isaac/MuJoCo各两组独立32回合、每组至少30成功的正式验收。尚未实现与其他技能的连续物理接管。

## 正式训练命令

在Climb根目录执行：

```bash
tmux new -s lxy_climb_stability \
  bash reports/stability-v4-20261113-205649/train-command.sh
```

[train-command.sh](train-command.sh)默认从原Rough v5的14999开始，1024环境、10000轮，新run名`frozen_wbc_stability_v4`。可通过`WBC_CHECKPOINT`、`CLIMB_NUM_ENVS`、`CLIMB_ITERATIONS`、`CLIMB_TRAIN_DEVICE`覆盖来源或资源；不覆盖旧run。`Ctrl+B`再`D`脱离，`tmux attach -t lxy_climb_stability`查看。
