# DR02-Sparse-control

给定起始关节角 `q_start`、目标关节角 `q_end` 和时长 `T`，让 DR02 Pro 在指定时间内完成自然、稳定的全身姿态过渡。项目基于 [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking) 的 Isaac Lab 版本，参考 [PLAT](https://arxiv.org/abs/2609.25754) 实现三阶段训练。

**快速定位** · [29 DOF 模型](DR02/DR02-pro-29dof.urdf) · [PD 参数](scripts/rsl_rl/dr_task.py#L15-L33) · [CSV 关节顺序](DR02/csv_joint_order.txt) · [数据加载](scripts/rsl_rl/dr_bank.py) · [第一阶段](scripts/rsl_rl/train_dr02.py) · [第二、三阶段](scripts/rsl_rl/train_plat.py)

> [!IMPORTANT]
> 当前为非官方研究原型。仓库包含模型、网格、训练代码和测试，不含动作数据集或预训练权重。CPU 合成数据和网络测试已通过，尚未验证 Isaac Lab 端到端训练、收敛效果及真机部署。示例迭代数用于配置实验，不代表收敛所需步数。

## 1. 项目结构

```text
DR02-Sparse-control/
├── DR02/
│   ├── DR02-pro-29dof.urdf       # 固定头颈的浮动基座模型
│   ├── meshes/                   # 34 个 STL，须与 URDF 保持相对路径
│   └── csv_joint_order.txt       # CSV 最后 29 列的顺序
├── scripts/rsl_rl/
│   ├── dr_task.py                # DRFlat、DRPPO、PD_GAINS、任务注册
│   ├── dr_csv.py                 # 已重定向的 CSV → 单动作 NPZ
│   ├── dr_bank.py                # 离线打包、mmap、窗口缓存
│   ├── dr_command.py             # DRCommand，按环境重采样和推进帧
│   ├── train_dr02.py             # 阶段 1 的 PPO 入口
│   ├── train_plat.py             # 阶段 2 / 3 的 Isaac Lab 入口
│   ├── plat_train.py             # 在线采样、教师标签、终点奖励、存档
│   ├── plat_core.py              # Student、Residual、PPO 更新、Transition
│   ├── test_bank.py              # 多动作、短片段、重排、独立重置测试
│   └── test_plat.py              # 网络梯度、冻结检查、推理测试
├── source/whole_body_tracking/whole_body_tracking/tasks/tracking/
│   ├── tracking_env_cfg.py       # 基础环境、观测、奖励、终止条件
│   ├── mdp/                      # 继承的 MotionCommand、观测和奖励函数
│   └── config/g1/agents/         # DRPPO 继承的 PPO 超参数
├── UPSTREAM.md                   # 上游安装与背景资料
└── LICENCE
```

**修改训练逻辑时以 `scripts/rsl_rl/` 为准。** `DR02/` 内保留了早期分发的脚本副本。克隆本仓库后无需复制脚本。原始 `train.py`、`play.py` 以及上游 G1 示例不用于本文的 DR02 三阶段流程。

## 2. 机器人和 PD 参数

[DR02 Pro 原始模型](https://github.com/DeepRoboticsLab/deep_robotics_model/tree/main/DR02/urdf/pro) 的 `neck_z_joint`、`neck_y_joint` 在本仓库的 [URDF](DR02/DR02-pro-29dof.urdf) 中固定在零位。保留头颈质量、惯量和网格，导入时合并固定关节。可控关节共 **29 个**，包括腰部 3 个、双臂各 7 个和双腿各 6 个。根节点位姿单独存放。

修改 [dr_task.py](scripts/rsl_rl/dr_task.py) 顶部的 `PD_GAINS`。函数 `robot()` 按名称查表并创建 `ImplicitActuatorCfg`。表内轴顺序对应各列数值，左右肢体共用参数。

| 关节顺序 | Kp / stiffness | Kd / damping |
|---|---|---|
| 腰 Z、X、Y | 200、200、200 | 10、3、6 |
| 肩 Y、X、Z、肘 | 100、100、100、100 | 5、5、5、5 |
| 腕 Z、Y、X | 80、80、80 | 3、3、3 |
| 髋 Y、X、Z、膝 | 300、300、300、300 | 10、10、10、10 |
| 踝 Y、X | 80、30 | 3、1 |
| 颈 Z、Y | 0、0 | 0、0，固定关节跳过执行器创建 |

每个可动关节的力矩和速度上限读取 URDF 的 `limit.effort`、`limit.velocity`。动作缩放为 `0.25 × effort / Kp`。改 Kp 会同时改变相同策略输出对应的关节目标偏移。训练教师、蒸馏和残差优化时应保持模型与缩放一致。

## 3. 环境准备

以下 Bash 命令在同一个终端中顺序执行。上游参考环境为 Linux、Python 3.10、Isaac Sim 4.5.0、Isaac Lab 2.1.0。先按 [上游安装说明](UPSTREAM.md#installation) 配置 Isaac Lab 和 RSL-RL，再用该环境的 Python 安装扩展。DR02 模型随仓库提供，无需执行上游下载 G1 模型的步骤。

```bash
git clone https://github.com/RuiJie0201/DR02-Sparse-control.git
cd DR02-Sparse-control
python -m pip install -e source/whole_body_tracking
```

以后每次新开终端都从仓库根目录设置以下变量。已有打包数据时，将 `PLAT_MOTION` 指向现有目录。

```bash
S=scripts/rsl_rl
TASK=Tracking-Flat-DR02-Pro-v0
export DR_URDF="$PWD/DR02/DR02-pro-29dof.urdf"
export PLAT_MOTION="$PWD/dr_bank_001"
export PLAT_H=64
export DR_CACHE_MB=512
python "$S/test_bank.py" "$DR_URDF"
python "$S/test_plat.py"
```

这两个测试仅需 NumPy 和 PyTorch。它们使用合成输入，不能验证实际动作重定向质量或仿真中的关节驱动。

## 4. 数据集格式与转换

每条连续动作单独存为一个文件。已有符合下表的 DR02 NPZ 时，直接执行 **4.3**。G1 和本模型即使关节数量相同，关节轴、顺序和几何结构仍有差异，需要先将动作重定向到 DR02。

### 4.1 CSV 输入

[dr_csv.py](scripts/rsl_rl/dr_csv.py) 接收无表头、逗号分隔的数值文件。每帧一行，共 **36 列**，下表从 1 开始计数。

| 列号 | 内容 | 约定 |
|---|---|---|
| 1–3 | 根节点位置 | x、y、z，米 |
| 4–7 | 根节点旋转 | 单位四元数 **x、y、z、w** |
| 8–36 | 29 个关节角 | 弧度，严格按 [csv_joint_order.txt](DR02/csv_joint_order.txt)，不含头颈 |

关节分组依次为腰、左臂、右臂、左腿、右腿。转换器插值到目标帧率，并通过 Isaac Lab 计算刚体运动数据。它不执行跨机器人重定向。以下示例假设输入为 30 Hz，按实际采样率修改 `--input_fps`。

```bash
mkdir -p motions
python "$S/dr_csv.py" --input_file walk.csv --input_fps 30 --output_fps 50 --output_name motions/walk.npz --headless
python "$S/dr_csv.py" --input_file squat.csv --input_fps 30 --output_fps 50 --output_name motions/squat.npz --headless
```

### 4.2 NPZ 字段

设 F 为帧数（至少 4），B 为文件中刚体数。每个文件须包含以下字段。名称数组用 NumPy Unicode 字符串，避免 Python object 数组，读取时禁用了 pickle。

| 字段 | 形状 | 单位与约定 |
|---|---|---|
| `fps` | 标量或 [1] | 所有文件相同，当前为 50 Hz |
| `joint_names` | [29] | 无重复，对应关节张量列顺序 |
| `body_names` | [B] | 无重复，包含下列 14 个跟踪刚体 |
| `joint_pos` | [F, 29] | rad |
| `joint_vel` | [F, 29] | rad/s |
| `body_pos_w` | [F, B, 3] | 世界坐标，m |
| `body_quat_w` | [F, B, 4] | 世界旋转，单位四元数 **w、x、y、z** |
| `body_lin_vel_w` | [F, B, 3] | 世界线速度，m/s |
| `body_ang_vel_w` | [F, B, 3] | 世界角速度，rad/s |

[dr_bank.py](scripts/rsl_rl/dr_bank.py) 的 `BODIES` 定义了实际提取的 14 个刚体。额外刚体允许存在。打包时按名称重排，检查形状、有限值和四元数模长。模长检查无法识别 xyzw 与 wxyz 颠倒，外部生成 NPZ 时请单独核对。

```text
base_link
left_hip_x_link       left_knee_link       left_ankle_x_link
right_hip_x_link      right_knee_link      right_ankle_x_link
body
left_shoulder_x_link  left_elbow_link      left_wrist_x_link
right_shoulder_x_link right_elbow_link     right_wrist_x_link
```

### 4.3 离线打包

```bash
python "$S/dr_bank.py" motions "$PLAT_MOTION"
ls -lh "$PLAT_MOTION"/{data.bin,index.json}
```

脚本递归查找 `motions/**/*.npz`，逐文件读取。**目标目录必须尚不存在**。更换数据集时使用新目录名，例如 `dr_bank_002`。训练时传入包含下列两个文件的目录，不能直接传单个 NPZ。

- `data.bin` 按帧存储小端 float32，每帧 240 个值，占 960 字节。
- `index.json` 记录文件名、各动作帧数、名称和帧率。训练时用累计长度计算每条动作的磁盘起点。

## 5. 三阶段训练

| 阶段 | 入口与主要实现 | 输入 | 输出 |
|---|---|---|---|
| 1 · 稠密跟踪 PPO | [train_dr02.py](scripts/rsl_rl/train_dr02.py)、[dr_command.py](scripts/rsl_rl/dr_command.py) | 动作库 | `logs/rsl_rl/dr02_pro_multi/<运行目录>/model_*.pt` |
| 2 · CVAE + 在线 DAgger | [train_plat.py](scripts/rsl_rl/train_plat.py)、[plat_train.py](scripts/rsl_rl/plat_train.py)、[Student](scripts/rsl_rl/plat_core.py) | 动作库、教师 checkpoint | 当前工作目录的 `student.pt` |
| 3 · 隐变量残差 PPO | [train_plat.py](scripts/rsl_rl/train_plat.py)、[Residual 与 optimize](scripts/rsl_rl/plat_core.py) | 动作库、当前目录的 `student.pt` | 当前工作目录的 `plat.pt` |

### 5.1 第一阶段 · 多动作教师

先用 32 个环境运行两轮，检查 URDF、帧率、关节名称和环境重置。确认正常后再启动正式训练。

```bash
python "$S/train_dr02.py" --task "$TASK" --num_envs 32 --max_iterations 2 --headless
python "$S/train_dr02.py" --task "$TASK" --num_envs 1024 --max_iterations 30000 --headless
find logs/rsl_rl/dr02_pro_multi -name 'model_*.pt' | sort -V | tail
```

[DRFlat](scripts/rsl_rl/dr_task.py) 使用 DR02 模型，继承 [tracking_env_cfg.py](source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py) 的稠密参考观测、身体跟踪奖励与失败终止条件。[DRPPO 的基础超参数](source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/agents/rsl_rl_ppo_cfg.py) 包括每环境 24 步 rollout、默认每 500 轮保存一次。教师通过逐帧跟踪学习动作。阶段二选用跟踪稳定的正式训练权重，请勿误选两轮测试的存档。

### 5.2 第二阶段 · CVAE 和在线 DAgger

将下面的路径替换为上一步实际生成的 checkpoint。文件名中的迭代编号取决于保存时机。

```bash
export PLAT_TEACHER="$PWD/logs/rsl_rl/dr02_pro_multi/实际运行目录/model_实际编号.pt"
export PLAT_ITERS=1000
test -f "$PLAT_TEACHER" && PLAT_STAGE=2 python "$S/train_plat.py" --task "$TASK" --num_envs 1024 --headless
ls -lh student.pt
```

- 教师通过 RSL-RL 加载原始稠密观测和归一化配置。学生用稀疏输入和先验均值执行动作，教师针对学生实际访问的状态提供标签。
- 学生输入 154 维，包括当前关节状态、基座角速度、重力投影、上一步动作、起始姿态、目标误差及三个时间量。GRU 训练时读取每帧 58 维的参考关节角和速度。
- [Student.loss](scripts/rsl_rl/plat_core.py) 训练先验和后验两条路径，损失为两项动作 MSE 加 KL 散度。KL 系数在前 100 轮逐渐增至 0.001。
- 每轮收集 24 个向量环境步，更新时使用最近 24 步。回放保存磁盘帧号，环境切换动作后仍能还原旧样本的参考序列。

### 5.3 第三阶段 · Latent Residual PPO

在生成 `student.pt` 的同一目录运行。加载时会校验关节顺序、控制周期和 `PLAT_H`。本阶段不再加载教师。

```bash
export PLAT_ITERS=1000
test -f student.pt && PLAT_STAGE=3 python "$S/train_plat.py" --task "$TASK" --num_envs 1024 --headless
ls -lh plat.pt
```

冻结学生网络。Actor 接收 128 维观测特征和 32 维先验均值，输出 32 维残差。Critic 额外接收当前参考关节角和速度，共 218 维。PPO 保存残差及其对数概率，环境接收解码后的 29 维动作。

```text
z = prior_mean + 0.2 × delta_z
action = decoder(h, z)
```

保留原跟踪奖励，在截止步加入关节角到达奖励，并惩罚过大的残差。末步奖励在环境自动重置前计算，见 [arrival() 和 configure()](scripts/rsl_rl/plat_train.py)。

> [!WARNING]
> 阶段二和三每 50 轮及最后一轮写入固定文件名，重跑会覆盖同名文件。比较实验前请另存。存档包含权重、关节名、dt 和 H，阶段三另含 residual；不含完整优化器状态。

## 6. 多动作采样与显存预算

[Bank.refill()](scripts/rsl_rl/dr_bank.py) 和 [DRCommand](scripts/rsl_rl/dr_command.py) 共同处理每个环境的窗口。以 50 Hz、H = 64 为例，最长过渡为 1.28 秒。

1. **加载**。通过 NumPy memmap 只读映射 `data.bin`。磁盘文件可以大于显存，建议放在本地 SSD。CPU 仍需索引、系统页缓存和临时数组。
2. **重置**。仅对本次重置的环境 ID 重新抽样。每个环境独立、等概率抽取文件，允许重复选到同一动作。长动作与短动作每次被抽中的概率相同。
3. **选段**。长度 F 的动作最多使用 `cap = min(H, F - 2)` 步。阶段一使用 cap，阶段二和三从 2 到 cap 均匀抽取整数。片段起点在文件内随机选择。每个窗口保留起始帧和一帧额外空间，短片段剩余位置重复边界帧，不跨文件。
4. **写入**。每批最多处理 64 个重置环境，按仿真关节名称重排后写入各自的 GPU 槽位。父类 [MotionCommand](source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py) 根据片段开头设置根状态和关节状态，并应用配置中的初始化扰动。
5. **推进**。其他环境继续原动作。每步推进参考索引，达到片段时长或提前触发失败条件时结束该环境的 episode。此处使用均匀片段采样，替代上游根据失败率调整采样概率的实现。

**参考张量大小**为 `num_envs × (H + 2) × 240 × 4` 字节。每帧由 29 个关节角、29 个关节速度和 14 个刚体各 13 个数构成。

| 并行数 | H = 64 时常驻参考张量 |
|---:|---:|
| 1,024 | 61.9 MiB |
| 2,048 | 123.8 MiB |
| 4,096 | 247.5 MiB |
| 8,192 | 495.0 MiB |

`DR_CACHE_MB` 是分配前的预算检查，超限直接报错。它不限制 PhysX、GPU 临时张量、网络、回放、PPO rollout 或 CUDA 上下文。显存不足先降低 `--num_envs`。缩短 H 也会缩短可训练的最大时长。

## 7. 参数、推理与排查

| 配置 | 用途 |
|---|---|
| `DR_URDF` | 固定头颈的 URDF 绝对路径 |
| `PLAT_MOTION` | 已打包数据目录 |
| `PLAT_H` | 最大控制步数。阶段一默认 64，阶段二、三默认 50。示例显式统一为 64 |
| `DR_CACHE_MB` | 常驻参考张量上限，默认 512 MiB |
| `PLAT_STAGE` | 第一阶段入口自动设置 1。后两阶段入口默认 2，第三阶段务必设置 3 |
| `PLAT_TEACHER` | 阶段二所需的教师 checkpoint 文件 |
| `--max_iterations` / `PLAT_ITERS` | 前者控制阶段一，后者控制阶段二、三，后者默认 1000 |
| `--num_envs` | 并行仿真环境数，三阶段均可调整 |

### 三参数接口

[Transition](scripts/rsl_rl/plat_core.py) 是闭环控制接口。调用方需要提供 `read_state()`，按顺序返回当前关节角、关节速度、基座系角速度、基座系重力投影和上一帧原始动作。输入均为同设备批量张量。

```python
# 已加载 Student 和 Residual 权重，并提供仿真反馈 read_state
ctrl = Transition(student, residual, ckpt["dt"], ckpt["H"], read_state)
actual_T = ctrl.begin(q_start, q_end, T)
action, active = ctrl.step()  # 每个控制周期调用一次
```

`q_start`、`q_end` 形状为 [批量大小, 29]，单位 rad，列顺序以 `plat.pt` 的 `names` 为准。T 使用秒，量化到控制周期。调用前由外部环境准备初始物理状态。仅向 active 的环境发送原始策略动作，结束后需另接保持控制器。

**能力边界**。时长由训练片段间隔决定，当前未独立缩放同一对起终点的时长，也未专门训练静止保持或禁止提前到达。测试时建议分别记录末帧关节 RMSE、首次到达时间、末帧速度、跌倒率和足滑。

### 常见问题

| 现象 | 检查方法 |
|---|---|
| `FileExistsError` | 打包目标必须为新目录。使用现有库时直接跳过打包 |
| `fps/body mismatch` | 核对数据帧率与 `1 / (sim.dt × decimation)`。当前 0.005 s × 4 对应 50 Hz，并检查刚体列表 |
| `Wrong robot or joint names` | 对照 URDF 核对全部 29 个名称，去掉活动颈关节，检查数据是否已重定向 |
| 姿态翻转或足底穿地 | 优先检查四元数顺序、角度单位、初始根高度和 CSV 关节顺序 |
| 阶段三无法加载 | 检查当前工作目录的 `student.pt`、H、dt 及关节顺序是否与阶段二一致 |

上游代码许可见 [LICENCE](LICENCE)。模型和网格来自 [DeepRoboticsLab](https://github.com/DeepRoboticsLab/deep_robotics_model)，使用与分发请查阅其仓库说明。
