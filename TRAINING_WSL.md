# 在 WSL2 里复现 VOCA 训练

## 已安装时，从这里开始

在 Ubuntu 终端里执行下面三行。前两行在新终端里都要运行一次。第三行会用真实数据做一次参数更新和验证，检查临时权重能否保存和恢复。它不会继续训练，也不会写入正式训练目录。

```bash
cd /mnt/j/Project/voca
source scripts/activate_voca.sh
python run_training.py --smoke-test
```

如果还没有音频缓存，第一次运行会先计算 DeepSpeech 特征。出现 `PASS: real training batch` 代表测试通过。一次训练和验证只能说明程序能工作，判断收敛需要看多轮验证损失。

## 逐项复现

下列步骤都从项目根目录执行。已完成的安装和数据生成步骤可以跳过。

### 1. 创建 Linux Conda 环境

```bash
bash scripts/setup_conda.sh
source scripts/activate_voca.sh
which python
python -V
```

安装脚本核对 Linux x86_64 安装包的 SHA-256，在 `~/miniforge3` 安装 Miniforge 并创建 `voca`。已有环境会复用。解释器路径应以 `miniforge3/envs/voca/bin/python` 结尾，版本应为 3.10。激活脚本只影响当前终端。

### 2. 安装训练所需的库

```bash
python -m pip install -r requirements-training.txt
source scripts/activate_voca.sh
python -m pip check
```

这里使用 TensorFlow 2.15.1 的 Linux CUDA 依赖和兼容图模式。安装后重新激活，让当前进程能找到环境内的 CUDA 动态库。原仓库的 `requirements.txt` 指定 TensorFlow 1.15.2，不能混装到这个 Python 3.10 环境里。

### 3. 确认显卡真的参与计算

```bash
python scripts/check_gpu.py
```

这一步在 GPU 上运行与 VOCA 输入形状相近的卷积，再求卷积核的梯度。程序会检查设备和数值，禁止悄悄退回 CPU。音频窗口包含 16 帧，每帧有 29 个特征。

本机启动 TensorFlow 时会打印 CUDA 插件重复注册、未找到 TensorRT 和 NUMA 的提示。核对显卡名称和最后的 `PASS: GPU convolution`。只有 `nvidia-smi` 输出还不能证明卷积运算可用。

### 4. 核对路径和训练参数

```bash
grep -E 'deepspeech_graph_fname|batch_size|epoch_num|num_render_sequences' training_config.cfg
python config_parser.py --headless --epochs 50 --output /tmp/voca-example.cfg
diff -u training_config.cfg /tmp/voca-example.cfg
```

没有差异时 `diff` 不会打印内容。重复练习时给 `--output` 换一个空闲路径。已有训练配置请直接编辑。新项目首次生成可省略 `--output`，这会写入根目录的 `training_config.cfg`。

默认优先寻找 `ds_graph/output_graph.pb`，找不到时识别现有的 `deepspeech-0_1_0-b90017e8.pb`。训练配置使用 64 个样本、50 轮，关闭每 25 轮的视频预览。因此训练不依赖 psbody.mesh、OpenGL 或 FLAME 编辑工具。视频渲染和原版演示另需依赖。

### 5. 检查或重算 PCA 初始权重

```bash
python - <<'PY'
import numpy as np
b = np.load('training_data/init_expression_basis.npy', allow_pickle=False)
print(b.shape, 'max error:', np.abs(b.T @ b - np.eye(50)).max())
PY
```

每张脸有 5,023 个顶点，每个顶点有 3 个坐标。每帧减去对应说话人的静态模板，得到 15,069 维位移。脚本只使用训练集里有音频和网格的配对帧，经中心化和分块随机 PCA 计算 50 个方向。检查时应看到 `(15069, 50)`，正交误差接近 0。

从零生成用 `python prepare_expression_basis.py`。已有文件时脚本默认拒绝覆盖。想亲自复算时使用下面的命令，计算需要多次读取大文件。不同平台上的近似结果可能略有差异。

```bash
python prepare_expression_basis.py --seed 42 --output /tmp/voca-pca-example.npy
```

### 6. 提取音频特征和检查配对

```bash
python -u run_training.py --prepare-data
```

脚本先用 DeepSpeech 分析语音，将特征从每秒 50 帧插值为 60 帧，与面部网格对齐。完成后保存到 `training_data/processed_audio_deepspeech.pkl`。再次执行会读取缓存。如果更换语音数据、语音模型或窗口参数，请把配置中的 `processed_audio_path` 改成新的文件名，避免复用旧缓存。

本次用 475 条音频建好了缓存。现有 6 条训练序列和 1 条测试序列缺少音频或顶点对应项，程序会打印 `sequence data missing` 并跳过。核对配对结果时应看到下面这行。

```text
Frames: train 83701 | validation 9852 | test 8913
```

### 7. 跑一个真实批次

```bash
python run_training.py --smoke-test
```

观察卷积所在设备、训练损失和验证损失。训练时应能更新权重及批归一化统计量，验证时这些统计量应保持不变。脚本在新计算图中重新加载临时模型，逐个核对训练参数，退出时自动清理临时目录。固定随机种子便于重复观察，GPU 上的结果可能有小幅浮动。

**读懂一批数据。** 配置中的 64 是一次抽取的样本数。每个样本取连续两帧来比较运动速度，因此会看到 128 个音频窗口。编码器把这些特征和说话风格变成 50 维向量，解码器将它转换为每个顶点的三维位移。位移加上中性模板就得到预测的人脸。总损失包括顶点位置误差和相邻帧运动误差，后者在当前配置里乘以 10。

本机 RTX 4060 的一次实测如下。设备行中应出现 `GPU:0`，数值无需逐位相同。

```text
Audio windows (128, 16, 29) | target meshes (128, 5023, 3) | speaking styles 8
Step 1 | train 9.3347735e-05 | validation 9.0043912e-05
PASS: real training batch, validation, checkpoint save and restore
```

### 8. 正式训练和断点续训

如果训练已经在后台运行，先在 PowerShell 中查看进度。按 Ctrl+C 只会退出日志查看。

```powershell
Get-Content -LiteralPath J:\Project\voca\training.log -Tail 12 -Wait
```

首次启动时在 Ubuntu 中运行下列命令。脚本会自动激活环境，使用初始随机种子 42 把顶点按模型输入精度载入内存，向项目根目录的 `training.log` 追加日志。通过本脚本启动的进程互斥，不能同时启动第二个。

```bash
cd /mnt/j/Project/voca
bash scripts/train_wsl.sh
```

顶点缓存约占 6.92 GiB 内存，训练退出后释放。若可用内存有限，可激活环境后改用 `python -u run_training.py --seed 42`，程序会按需从磁盘读顶点。

每轮有 1,307 个完整批次，50 轮共 65,350 步。日志中的 `Saved epoch` 表示该轮已保存，紧随其后的训练损失为该轮各批次的平均值，验证损失为定期随机抽取的验证批次平均值。每轮保存到 `training/checkpoints/`，保留最近 10 份。这里的指标不能替代在完整测试集上的评估。

要在当前轮结束并保存后暂停，在 Ubuntu 里运行 `touch /mnt/j/Project/voca/training/STOP_AFTER_EPOCH`，等日志出现 `Stopped after checkpoint`。确认原进程已退出后，在此项目目录内执行以下命令继续。第一行仅在有暂停标记时需要。

```bash
rm -f -- training/STOP_AFTER_EPOCH
bash scripts/train_wsl.sh --resume
```

恢复时加载最新模型、优化器状态与步数，以配置中的总轮数为目标。中断时未保存的批次会重跑，恢复后的抽样顺序可能不同。程序优先复用 `training/config.pkl` 配置。要保留旧实验并尝试新配置，请先将 `training_config.cfg` 中的 `checkpoint_dir` 改为新目录。启动提示中的 `x` 会删除旧训练目录。

如果已启动 TensorBoard，直接在 Windows 打开 [实时面板](http://127.0.0.1:6006/)。重启后需要再次查看时，在另一个 Ubuntu 终端运行下面的命令。它只读取训练日志，不需要占用 GPU。

```bash
cd /mnt/j/Project/voca
source scripts/activate_voca.sh
CUDA_VISIBLE_DEVICES=-1 tensorboard --logdir ./training/summaries --host 127.0.0.1 --port 6006 --load_fast=false
```

在 Scalars 页面查看 `loss_training` 和 `loss_validation`。先看各自随训练步数变化的趋势。验证时，同一个输入会分别套用 8 位训练者的说话风格再计算平均误差。验证损失会随采样变化，单次最低值不能代表整个验证集的表现。

### 9. 保留候选权重，比较完整验证集

本次训练已经启用候选权重备份。自己从零复现时，在训练启动后另开一个终端，从项目根目录运行下列命令。脚本只需 Python 标准库，Windows 和 Ubuntu 二选一即可。它每 5 秒检查一次日志，按已完成轮次的平均抽样验证损失保留候选模型。请在前 10 轮内启动，以免早期权重已被清理。

```bash
python scripts/keep_best.py --watch
```

训练结束后，在 Ubuntu 中加载最终权重和抽样选出的候选权重。下列命令不更新权重。

```bash
cd /mnt/j/Project/voca
source scripts/activate_voca.sh
python -u evaluate_checkpoint.py --split validation --model compare
```

这里对 9,852 个验证帧逐一评估 8 种说话风格。总损失沿用训练时的公式，位置损失加 10 倍速度损失。`vertex RMSE` 是每个顶点的三维距离均方根误差，按项目的米制坐标转成毫米。每帧只计一次，同一帧在不同风格下的预测分别计入。这个全脸指标无法单独衡量唇形同步效果。

根据完整验证损失选定一个模型后再评估测试集。若输出为 `candidate`，使用下列命令。若为 `latest`，把最后一个参数换成 `latest`。本地数据有 8,913 个有效测试帧，不参与模型选择。

```bash
python -u evaluate_checkpoint.py --split test --model candidate
```

每条结果开头是模型前缀，加载模型时要保留相应的 `.meta`、`.index` 和 `.data-00000-of-00001` 三个文件。不能单独拿其中一个当完整模型。
