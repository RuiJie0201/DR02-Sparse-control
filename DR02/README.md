# DR02 Pro 29 DOF 模型

[返回项目 README，查看安装、数据格式、三阶段命令和显存管理](../README.md)

- [固定头颈的 URDF](DR02-pro-29dof.urdf) 与 [STL 网格](meshes/) 须保持相对路径。
- [CSV 关节表](csv_joint_order.txt) 对应输入文件第 8 至 36 列。仿真推理按 checkpoint 的 names 排列。
- [PD_GAINS 与执行器设置](../scripts/rsl_rl/dr_task.py) 按关节名称映射，左右肢体共用参数。
- 训练使用 [scripts/rsl_rl](../scripts/rsl_rl/) 的脚本。此目录的同名脚本为早期分发副本，无需复制。

原始模型来自 [DeepRoboticsLab](https://github.com/DeepRoboticsLab/deep_robotics_model/tree/main/DR02/urdf/pro)。本项目将 neck_z_joint 和 neck_y_joint 固定在零位，保留头颈连杆与惯量。
