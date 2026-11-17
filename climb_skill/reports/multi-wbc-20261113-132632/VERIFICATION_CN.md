# Climb 多版本WBC迁移验证

更新：2026-11-13T13:32:25.113453（Asia/Shanghai）。用户要求Climb不再仅接受v2，并指定v5最终模型作为训练起点。

## 修改

- 按`--init-from`、`--resume`或评估`--checkpoint`旁的`params/policy_contract.json`自动选择冻结源。默认检查环境使用v5。
- 内置v2/v4/v5，支持这些版本的任意训练轮次；注册表在`WBC_REGISTRY.json`。v2冻结参考及其原哈希未改，v4/v5各自有独立源码、资产和哈希。
- 显式其他来源：设置`CLIMB_WBC_REFERENCE`为匹配的完整源码/资产目录，再按完整合同核对。不能只改schema，不能把无来源裸权重当兼容策略。
- 本Climb当前接口仍为本体Actor300/Critic333、动作12，再各加231地形扫描；网络隐藏层从源合同读取。不同机器人、观测维度或动作定义需要明确适配器。
- v2零臂实际观测仍减其原HOME_ARM；v4/v5使用六轴零观测参考。PD、电机、延迟、刚体与输入/相位时序来自选中的冻结源。
- 路线目标在下一帧观测前设置；Climb reset从0计回合，避免继承WBC的随机初始回合年龄。10～30cm课程、奖励及机械臂零位目标保留。
- 新Climb合同：`go2-piper-climb-parkour-stairs-multi-wbc-v3`；原入口源码备份见[before-source.tar.gz](before-source.tar.gz)。未修改原WBC、其日志/模型或zyh/climb_skill。

## 已完成验证

- [16项单元检查](tests.log)通过，包括多版本选择、未知合同拒绝、显式匹配源、课程、地形和网络迁移。
- 真实权重迁移：[v2](transfer-v2.json)、[v4](transfer-v4.json)、[v5](transfer-v5.json)，三版初始动作/价值差均为0，探索标准差完整保留。
- 物理检查：[v2](physics-v2.json)、[v5](physics-v5.json)，各4环境×100步，机械臂零位、PaceDCMotor、局部reset隔离及10～30cm扫描几何通过。v5还通过100次动作所见指令/相位与奖励一致检查。
- 从指定v5第14999轮完成8环境×2轮PPO迁移测试，输出：`reports/multi-wbc-20261113-132632/short-runs/2026-11-13_13-29-49_232899_v5-transfer-check`。17个原网络张量迁移，20个新增地形分支张量初始化，初始动作和价值差为0，Climb优化器/轮次重置。测试核心源码逐文件与当前核心源码相同。
- 正式长训练尚未启动。工程测试不代表已学会上楼梯，也不是跨仿真验收。

## 正式启动命令

```bash
tmux new -s lxy_climb_v5
cd /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill
bash train.sh --init-from /mnt/miaojigui/lxy/go2_mobile_manipulator-main/third_party/locomotion_policy/logs/rsl_rl/go2_piper_standard_rough/2026-11-12_23-13-46_height_v5_from_v4_4700/model_14999.pt --num-envs 1024 --iterations 10000 --seed 42 --headless --device cuda:0 --run-name v5_stairs
```

保存目录`outputs/时间戳_v5_stairs/`，每100轮保存；机械臂保持零位，从10cm单级开始按完整回合成功率升级，最终30cm连续4级。`Ctrl+B`再按`D`脱离；`tmux attach -t lxy_climb_v5`重新查看。

[启动脚本](train-command.sh)只保存命令，没有自动执行。初始权重：`/mnt/miaojigui/lxy/go2_mobile_manipulator-main/third_party/locomotion_policy/logs/rsl_rl/go2_piper_standard_rough/2026-11-12_23-13-46_height_v5_from_v4_4700/model_14999.pt`；SHA256：`eaf224d18249cd4919dc21d4b92105f7d4bf27e65ca10566c1ff6352241d9801`。
