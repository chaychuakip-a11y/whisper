# Whisper CTC Fork Architecture Lab

本仓库包含一个面向源码阅读的 Whisper 交互学习器，固定核对提交：
[`c5e19ad`](https://github.com/chaychuakip-a11y/whisper/tree/c5e19ad7656eccdd891d1f49cd283dd28b024008)。

> 重要：这个提交不是未修改的官方 Whisper。`DecodingTask.run()` 当前调用
> `_main_loop_ctc()`；自回归 TextDecoder、greedy/beam、KV cache 和 timestamp
> rules 仍保留在源码中，但不属于当前默认解码主路径。

## 交互学习

- [打开学习器](docs/index.html)
- [四轮无选项源码答辩题](docs/whisper-mastery-defense.md)

GitHub 的源码预览不会执行页面。克隆仓库后可直接打开 `docs/index.html`，或在仓库根目录运行：

```bash
python -m http.server 8000 --directory docs
```

然后访问 <http://localhost:8000>。

学习器包含 11 节课程和 9 个静态源码推演实验，覆盖：

- 16 kHz 音频、Log-Mel 与 Encoder shape；
- self/cross-attention、causal mask 与 KV cache；
- 保留的 AR greedy/beam/timestamp 机制；
- 当前实际执行的 46 类 CTC best-path；
- 长音频窗口、CTC/LM 分支及仓库可移植性问题。

课程完成与“精通”是两个门槛。完成 11 节小测后，还应独立完成四轮无选项源码答辩。

## 当前提交的运行注意事项

源码学习器不执行模型。直接运行该提交前，需要先处理以下已知问题：

- `whisper/assets/mel_filters.npz` 未包含在仓库中；
- tokenizer 目录缺少完整的 fast-tokenizer 资源；
- `DecodingTask` 读取 `/train33/.../phoneset.en.WithHead` 绝对路径；
- `Whisper` 固定使用 1280 hidden width，并新增 CTC 参数，官方 checkpoint 严格加载不兼容；
- `_main_loop_ctc()` 只读取 `logits[0]`，批量或 beam/group 解码不安全；
- `WhisperLM` 与 `LMTextDecoder` 的第二参数接口不一致。

## 来源与许可提醒

本仓代码明显派生自 [OpenAI Whisper](https://github.com/openai/whisper)。上游采用 MIT License；
当前 fork 尚未携带许可证文件，正式再分发前应由仓库所有者补齐授权与归属信息。
