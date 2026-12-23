# 听见停顿 · 中文长篇朗读实验

**AI 读对了每个字，为什么听着像没读懂？**

[戴上耳机，试试三组盲听](https://myliu0623.github.io/mandarin-narration/)　·　[研究记录与数据](RESEARCH.md)　·　[微调代码](training/README.md)　·　[Codex Skill](skills/mandarin-narration/SKILL.md)

做完一本两个多小时的中文有声书，我最想讲的修改只有 **90 毫秒**。

一个四字专名，合成声音在正中间停了约 175 毫秒。我把它缩到 85 毫秒，把省下来的 90 毫秒放到同一句的转折处。字音、音高和整句时长都保留了。

换个日常例子，试着在竖线处停一下。

> 这一次我们在人民｜广场见。<br>
> 这一次｜我们在人民广场见。

两行的字一模一样。闭眼听，第一遍像是说到地名的一半，才想起后面两个字。这个项目研究怎样发现、重读和修正这些听起来生疏的地方。

## 先听，然后自己动手

下载仓库后可以直接打开 [docs/index.html](docs/index.html)，保留旁边的 audio 文件夹。三组示范由 Qwen3-TTS 基础模型根据新写的句子合成，未输入真人录音。网页会随机打乱顺序，选择只在当前页面显示。

想验证第一组到底改了什么？在仓库根目录运行以下命令，只需要 Python 3.9 或更新版本。

```sh
python3 tools/pauses.py docs/audio/1-source.wav
python3 tools/pauses.py docs/audio/1-source.wav --move 2360 90 1070 --out moved.wav
python3 -m unittest discover -s tests -v
```

第二条命令把从第 2360 毫秒开始的 90 毫秒安静片段移到原时间轴的第 1070 毫秒。可以把输出与 [1-moved.wav](docs/audio/1-moved.wav) 比较。测试会逐个采样核对三组结果。

## 从试读到有声书

| 想做什么 | 从哪里开始 |
|---|---|
| 标出专名、重心和引语 | [三句示例稿](examples/segments.json) |
| 用本机模型多读几遍，检查停顿、削波和转写 | [生成与检查程序](tools/narrate.py) |
| 决定哪一遍留下 | [选段记录示例](examples/selection.json) |
| 按段修停顿，保留总长度 | [停顿工具](tools/pauses.py) |
| 比较两种声线微调设置 | [训练、验证及 GGUF 导出](training/README.md) |
| 让 Codex 协助校音 | [朗读 Skill](skills/mandarin-narration/SKILL.md) |

### 不下载模型，先做一本 14.25 秒的小书

```sh
python3 tools/narrate.py check examples/segments.json
python3 tools/narrate.py book examples/segments.json out/demo examples/selection.json
```

打开 `out/demo/book.wav` 和 `out/demo/book.srt`。三句是独立的示范，音色不同。正式做书时需要另外检查章节间的声线与响度。输出目录须是新目录，避免覆盖已有成果。

### 换自己的文字和声音

准备本地 llama-tts、Qwen3-TTS 1.7B Base Q6_K 主模型及匹配的 F16 mmproj。示例沿用实验时的 llama.cpp b13361 参数。把实际可执行文件和模型路径分别设为三个环境变量，再运行下列命令。

```sh
python3 tools/narrate.py generate examples/segments.json out/takes \
  --engine "$LLAMA_TTS" --model "$QWEN_GGUF" --projector "$QWEN_MMPROJ" \
  --seeds 57 426 844
```

- 用自己的稿件时，把示例 JSON 复制到本地工作区。每段保留原文 `text`。可以另填 `spoken` 处理同音引读，字幕仍用原文。读法备注 `note` 和不可拆词 `keep` 用于复核，不会作为台词朗读。
- 可加 `--reference ref.wav --transcript ref.txt`，两者成对使用。只用有权用于该用途的录音。若要比微调效果，每次用相同的参考、文本、温度和种子。省略参考时，不同句子可能听起来像不同的人。
- 需要自动转写时，在当前 Python 环境安装 numpy 和 sherpa-onnx，追加 `--asr /path/to/sensevoice/model.int8.onnx`，其旁放对应的 tokens.txt。转写差异仅供排查。生成日志留在本地的 takes.jsonl，含实际朗读文字和失败记录。
- 听完候选后按示例填选段表，音频路径相对于选段表。新建输出目录，再运行 book。输入需为相同采样率的单声道 16 位 PCM WAV，建议 24 kHz。gap_ms 是额外加在段后的时间，已有首尾停顿也会保留。

模型文件、原书、原始录音、说话人特征和适配器均未随仓库分发。公开样例可以逐采样复算。原书实验的制作取舍和可比范围见[研究记录](RESEARCH.md)。
