# DR02-Sparse-control

基于 [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking) 的 DR02 Pro 29 自由度定时姿态过渡研究原型。头颈固定，动作指令为起始关节角、终点关节角和过渡时长。

1. 按 [上游安装说明](UPSTREAM.md) 配置 Isaac Lab 和 RSL-RL。
2. 按 [DR02 训练说明](DR02/README.md) 设置模型文件、转换动作和构建磁盘数据集。训练脚本已经放入 scripts/rsl_rl，无需再次复制。
3. 依次训练多动作跟踪教师、CVAE + DAgger 学生和隐变量残差 PPO。执行入口使用 scripts/rsl_rl 下的版本。

包含 URDF、34 个网格和 CPU 测试。未附训练数据或预训练权重。Isaac Lab 物理训练与实机控制尚未验证。模型来源见 [DeepRoboticsLab](https://github.com/DeepRoboticsLab/deep_robotics_model/tree/main/DR02/urdf/pro)，上游代码许可见 [LICENCE](LICENCE)。
