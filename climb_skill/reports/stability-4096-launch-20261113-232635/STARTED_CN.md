# Climb 稳定性 V4：4096环境、20000轮

原WBC14999初始化，seed42，cuda:0，原Actor冻结，机械臂零位；训练更新与首个模型检查通过，尚未评估能力。

- 查看：`tmux attach -t lxy_climb_stability`。
- 输出：`/mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/outputs/2026-11-13_23-27-12_716562_frozen_wbc_stability_v4_4096_20k`。
- 日志：`/mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/reports/stability-4096-launch-20261113-232635/train.log`。
- 旧1024环境试训的输出与启动报告已按用户要求删除；其他历史产物保留。
- 原WBC来源、完整命令和哈希见launch.json，迁移检查见startup-integrity.json。
- SHA256.json仅涵盖静态启动记录，train.log持续写入。
