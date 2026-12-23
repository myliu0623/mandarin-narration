# Qwen3-TTS 声学预测器的轻量微调

这里保留了原实验的两种训练思路，改为读取自己的本地语料。原始录音、训练集、特征和已训练的参数都没有随代码发布。若只想处理断句，先试[不需要微调的示例](../README.md)。

## 从最小测试开始

推荐单独的 Python 3.11 环境。在仓库根目录执行，按平台准备 PyTorch 和匹配的音频依赖。

```sh
python3 -m venv .venv
.venv/bin/python3 -m pip install -r training/requirements.txt
.venv/bin/python3 training/smoke.py
```

测试在小尺寸的 Qwen 声学预测器上用随机张量核验初始输出、两种优化日程、保存与重载。测试特意复用相同张量检查损失能否下降，不用于评估泛化。实际训练与验证须使用不同录音。

## 准备本地输入

模型目录需包含未量化的 Qwen3-TTS-12Hz-1.7B-Base、文本分词器、配置及 speech_tokenizer 子目录。原始训练使用的基础模型修订为 `fd4b254389122332181a7c3db7f27e918eec64e3`。主推理用的 GGUF 不能代替这一目录。代码按 CPU 和 float32 运行，完整模型及缓存需要充足内存。

将有权使用的录音整理成 24 kHz 单声道，每条 0.5 到 30 秒。使用同一说话人，剔除口误、噪声及转写不确定的片段。先按原录音切分互不重叠的集合。程序能挡住完全重复的波形，无法自动识别重叠或重编码版本。

在本地创建 private/clips.json，录音文件相对这个文件定位。下例仅说明格式，请填入自己录音的准确原文。

```json
[
  {"split":"reference","wav":"ref.wav","text":"天还没亮，渡船已经到了。"},
  {"split":"train","wav":"one.wav","text":"我们站在岸边，等最后一盏灯熄灭。"},
  {"split":"valid","wav":"two.wav","text":"河面升起一层薄雾。"},
  {"split":"test","wav":"three.wav","text":"对岸有人朝我们挥手。"}
]
```

准备一条 reference，一组 train 和独立的 valid。test 可选。设置 QWEN_DIR 指向本地基础模型目录。训练中的适配器和导出文件包含声音特征，请留在自己的工作区。

```sh
.venv/bin/python3 training/lora.py "$QWEN_DIR" private/clips.json private/trial
.venv/bin/python3 training/lora.py "$QWEN_DIR" private/clips.json private/steady --steady
```

[prepare.py](prepare.py) 用参考音文构造中文提示，用真实编码作为前文，缓存末层输入。[lora.py](lora.py) 固定主模型和编解码器，在末层的 Q、V、输出投影、前馈下降投影和 15 个声学输出头加秩为 8 的适配器。只在验证集加权损失低于起点时保存 adapter.pt。metrics.json 中 selected_step 为 0 表示保留基准，没有适配器可导出。

| 设置 | trial | steady |
|---|---:|---:|
| 随机种子 | 261216 | 822 |
| 学习率 | 0.00055 | 0.00031 |
| 每批声学帧 | 72 | 64 |
| 验证 | 每轮 | 每 10 步及最后一步，评估指数移动平均参数 |

这两种设置的加权目标不同。比较时用相同留出集的未加权交叉熵和同句试读，测试结果不要反过来筛选训练轮次。

## 导出与试读

设置 QWEN_MMPROJ 指向与训练基础模型配套的未修改 F16 投影文件。仅适用于含第 5 层声学预测器和 15 组输出的匹配布局。导出时复制完整投影文件，目标文件需不存在，所在文件系统需支持硬链接。

```sh
.venv/bin/python3 training/export.py "$QWEN_MMPROJ" private/trial/adapter.pt private/trial.gguf
```

用生成工具将 projector 指向新文件，保持同一句的参考音频、参考文字、温度和种子不变。先听词组、重音和清晰度，再对照音色。

## 验证范围

公开版已用小模型测试过两套训练日程，用 1.7B 配置核对了 466,944 个可训练参数。另对匹配的 F16 投影文件测试了零更新逐字节不变及单处更新只影响目标行。没有用公开版重新跑完整 1.7B 训练。原实验数字来自先前独立完成的训练，详见[研究记录](../RESEARCH.md)。
