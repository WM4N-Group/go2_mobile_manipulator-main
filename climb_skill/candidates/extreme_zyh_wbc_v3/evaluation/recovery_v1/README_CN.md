# Climb 受扰恢复评估 V1

独立评估入口；不修改运行中的4096环境、20000轮训练，也不改写原任务、权重或已发布的严格评估报告。新结果使用独立协议 `go2-piper-climb-eval-recovery-v1`。

训练本身保留原周期推扰：10～15秒直接随机改写六维机身速度。训练需要登顶后连续站稳3秒，期间不稳定只重置计时；跌倒、危险接触等仍立即终止。训练的 `post_success_seconds=0`，所以没有额外5秒内瞬时不稳定即失败的要求。

原严格评估额外观察5秒，任何一个控制步失去稳定就失败。新评估仍要求原条件连续站稳3秒，之后观察5秒，但允许受扰调整：

- 实际 `push_robot` 事件，或自然稳定条件中断，启动固定2秒恢复期限。
- 必须在这2秒内完成连续1秒的原稳定条件确认；并非只要求某一帧速度变小。稳定阈值及四足平台支撑条件沿用源模型合同。
- 恢复期间再次受扰或反复晃动不延长期限。后来的推扰会重置连续稳定确认计时，原期限保持。
- 跌倒、危险接触、边界等原物理失败立即终止，不受恢复窗口保护。原45秒回合超时保留。
- 5秒观察结束时必须稳定，且没有待完成的恢复。末尾发生扰动可延长到当前恢复完成或2秒期限结束。
- 只统计各环境首个完整回合；失败不能被自动reset后的成功替换。记录实际推扰、恢复时长、恢复超时与硬失败。

实现只在独立评估进程中替换完成判定函数，透传原推扰函数并记录事件。物理、观测、策略网络、动作、机械臂目标、PD、电机、噪声/随机化来源均按 checkpoint 的合同验证。评估关闭观测与动作噪声，物理随机化及推扰保留。额外评估源码在本目录独立校验，不修改训练源码的SHA256清单，以保持当前训练及原合同可复现。

```bash
cd /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill
bash evaluation/recovery_v1/evaluate.sh \
  --checkpoint /absolute/path/to/run/model_N.pt \
  --stage 0 --episodes 32 --seed 10001 \
  --post-success-seconds 5 --recovery-seconds 2 --recovery-stable-seconds 1 \
  --report reports/new-recovery-eval.json --headless --device cuda:0
```

录像使用 `--episodes 1 --video` 和新报告路径；`--stage 2`为20cm三级、`--stage 4`为30cm四级。录像覆盖到恢复成功、原物理失败、恢复超时或原回合超时。

本次对照、完整命令、结果和录像见 [恢复复测报告](../../reports/climb-recovery-check-20261114-0041/REPORT_CN.md)。新的完成判定有意不同于原瞬时失败规则，结果分别报告。Isaac开发复测不代表MuJoCo或跨仿真验收。
