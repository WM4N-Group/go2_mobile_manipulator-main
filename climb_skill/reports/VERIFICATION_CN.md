# Climb项目工程验证（2026-11-12）

工程创建完成，未启动Climb长训练。默认单级台阶课程5/10/15/20cm、机械臂六轴零位、Actor300/Critic333、12腿动作。源码与资产来源见../SOURCE.json和../WBC_REFERENCE_SHA256.json。

- 7项单元测试通过：[日志](unit-tests.log)。覆盖连续台阶几何、前脚上阶不算完成、连续停稳、带符号进度、防止同形状不同观测合同混用。
- 4环境100步Isaac物理检查通过：[结果](final-physics-smoke.json)、[日志](final-physics-smoke.log)。检查零位目标、真实Actor机械臂分量、Pace电机、观测维数、局部reset隔离、合成终态触发课程升级及20cm等级保持。合成终态不是策略成功样本。
- 使用原WBC第900轮权重执行8环境2轮迁移检查，17个策略张量严格加载，新优化器和第0轮起步：[日志](transfer-smoke.log)、[加载记录](smoke-runs/2026-11-12_17-05-09_935070_transfer_smoke/params/transfer_check.json)。只检查链路，不将900轮权重当作最终底层。
- 从Climb model_1续训两轮成功，恢复优化器和课程计数，保存model_2：[日志](resume-smoke.log)。没有物理逐步断点续跑承诺。
- 固定20cm、4个独立首回合的Isaac评估入口跑通，4例均失败、没有缺失终态：[报告](evaluation-interface-smoke.json)。这是只有两轮专项更新的工程测试模型，不是训练成果，也不是正式32回合验收。
- 67份冻结参考文件校验通过，源model_900.pt哈希未变。当前WBC长训练仍由原tmux进程运行。

当前只能确认项目能够初始化、更新、保存、续训和统计完整回合。未验证正式20cm能力、连续楼梯、下楼、视觉、MuJoCo任务级策略评估、自动技能切换或实机。详细机器结果见[verification.json](verification.json)。
