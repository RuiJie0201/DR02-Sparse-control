# DR02 Pro 29 DOF · BeyondMimic / PLAT

模型取自 https://github.com/DeepRoboticsLab/deep_robotics_model/tree/main/DR02/urdf/pro ，只固定 neck_z_joint、neck_y_joint 至零位，保留原 link 惯性与网格。固定关节导入时合并，跟踪 body 而非独立头部。模型和网格使用条件参照原仓库。训练脚本基于 https://github.com/HybridRobotics/whole_body_tracking 的 main 分支，包内 LICENCE 对应上游代码。未实测 Isaac Lab。

## 在已能训练 BeyondMimic 的 Linux 环境使用
解压到仓库根目录下 DR02/，把 DR02 下的 Python 文件复制到 scripts/rsl_rl/（保留原有 cli_args.py）。如已有同名研究脚本先备份。以下在仓库根目录执行。

~~~bash
export DR_URDF="$PWD/DR02/DR02-pro-29dof.urdf"
S=scripts/rsl_rl
python "$S/test_bank.py" "$DR_URDF"
python "$S/test_plat.py"
mkdir -p motions
# 对每个已重定向的 DR02 动作执行一次，输入帧率按实际修改
python "$S/dr_csv.py" --input_file a.csv --input_fps 30 --output_fps 50 --output_name motions/a.npz --headless
python "$S/dr_csv.py" --input_file b.csv --input_fps 30 --output_fps 50 --output_name motions/b.npz --headless
export PLAT_MOTION="$PWD/dr_bank_001"
python "$S/dr_bank.py" motions "$PLAT_MOTION"
export PLAT_H=64 DR_CACHE_MB=512
python "$S/train_dr02.py" --task Tracking-Flat-DR02-Pro-v0 --num_envs 32 --headless --max_iterations 2
# 烟测通过后按需增大 num_envs 和迭代数，从头训练教师
python "$S/train_dr02.py" --task Tracking-Flat-DR02-Pro-v0 --num_envs 1024 --headless --max_iterations 30000
export PLAT_TEACHER=/absolute/path/to/model_30000.pt
export PLAT_ITERS=1000
PLAT_STAGE=2 python "$S/train_plat.py" --task Tracking-Flat-DR02-Pro-v0 --num_envs 1024 --headless
PLAT_STAGE=3 python "$S/train_plat.py" --task Tracking-Flat-DR02-Pro-v0 --num_envs 1024 --headless
~~~

CSV 无表头，每行根位置 xyz（米）、四元数 xyzw、29 个关节角（弧度，见 csv_joint_order.txt）。CSV 转换只做插值和仿真前向运动学，不做跨机器人重定向。不能用 G1 轨迹或旧权重直接替代。已有 DR02 NPZ 可跳过转换，必须包含 joint_names、body_names 字符串数组、fps、joint_pos、joint_vel、body_pos_w、body_quat_w (wxyz)、body_lin_vel_w、body_ang_vel_w。每个文件一条连续轨迹，至少 4 帧。打包目录必须是新路径。按模型运行时名称重排。三个参数推理用 plat_core.Transition.begin(q_start,q_end,T)，关节按 plat.pt 的 names，T 为秒，先设置匹配的物理状态，step() 按控制周期读取实际状态。输出是原始环境动作。

## 资源与边界
每环境每次重置等概率选文件，再选连续窗口。第一阶段片段步数 min(H,帧数-2)，结束即终止重置。第二、三阶段在 2 到该上限随机抽取。替代原自适应失败采样，窗口以外不跨文件。第二阶段 replay 保留磁盘帧号，避免窗口复用造成标签错配。时长仍来自相邻帧间隔，未实现独立时间缩放。
CPU 逐文件离线解包到 float32 二进制，训练用 mmap，建议本地 SSD。参考缓存占用为 num_envs × (H+2) × 240 × 4 字节。DR_CACHE_MB 仅限制常驻参考张量，超预算直接报错，不包括临时块、仿真、PPO、回放、CUDA 上下文。显存紧张先降并行数。默认 H=64（50 Hz 下 1.28 s），更长任务要增大 H。控制频率必须匹配数据。阶段二、三 H 需相同。
训练前检查动作和参考帧同步、初始身高、接触、关节顺序与末帧奖励。PD 增益按 dr_task.py 的 PD_GAINS 逐关节设置，腰部按 Z/X/Y、踝部按 Y/X 排列。头颈固定且不创建执行器。动作比例仍按 0.25 × effort_limit / Kp 计算，力矩与速度上限从 URDF 读取。仅用于仿真研究。CPU 合成数据测试不能替代 Isaac Lab 实测。

