# Whisper 架构四轮无选项源码答辩

固定依据：[`c5e19ad7656eccdd891d1f49cd283dd28b024008`](https://github.com/chaychuakip-a11y/whisper/tree/c5e19ad7656eccdd891d1f49cd283dd28b024008)。

请写出计算过程、源码符号和结论，不能只写最终数值。以下题目不附答案。

## 第 1 轮：音频、Mel 与 Encoder shape

设 `B=2`，输入 `436,960` 个 16 kHz 单声道采样点，不执行 `pad_or_trim`。

1. 推导音频时长。
2. 结合 `torch.stft` 和源码中的 `stft[..., :-1]`，计算 Log-Mel 帧数及形状。
3. 写出 `conv1`、`conv2`、`permute` 后的完整形状，使用本仓实际宽度。
4. 判断 `AudioEncoder.forward` 能否正常返回；若不能，指出触发的约束及原因。
5. 计算 Mel 帧与卷积后位置各自的时间分辨率。

## 第 2 轮：Attention、KV cache 与 Beam 重排

本轮只分析源码中保留的 AR 路径。设：

- 一个音频，`audio_features=[1,1500,1280]`；
- 初始 token 长度为 4；
- `beam_size=3`；
- 已完成首次完整 prefix 前向，随后又生成两个 token。

回答：

1. `repeat_interleave` 后 audio 和 token 的 batch 形状是什么？
2. 首次前向及后续两次前向，真正传给 `TextDecoder` 的 token 长度分别是多少？
3. 三次前向结束后，self-attention K/V cache 长度如何变化？cross-attention cache 为什么不增长？
4. 在第一次增量前向中，写出 self-attention 和 cross-attention 的 Q、K、V、score 符号形状。
5. 若 beam 更新给出 `source_indices=[2,0,2]`，解释每个新 beam 来自哪个旧 beam、为什么允许重复，以及哪些 cache 必须同步重排。
6. 指出完成“只输入最后一个 token”和“重排 cache”的源码符号。

## 第 3 轮：实际 CTC 控制流与长音频

设输入为 45 秒音频，`condition_on_previous_text=True`，先使用默认单组解码。

1. 从 `transcribe()` 开始，追踪到 `DecodingTask.run()`，写出实际执行的调用链。
2. 45 秒音频会经过几个窗口？每个窗口送入模型前和对应真实音频区间分别多长？
3. `transcribe()` 构造的 previous-text prompt 是否会改变当前 CTC 输出？必须从参数实际读取情况说明。
4. Greedy、beam、logit filters 和 timestamp rules 中，哪些代码虽然存在，却没有进入当前主解码循环？
5. 对逐帧序列 `2 2 0 2 3 3 0 0 3 3` 手工执行当前提交的 CTC 后处理，写出每一步中间序列。
6. 为什么这些 CTC ID 通常不会触发 timestamp 分段？45 秒音频的 `seek` 和 segment 时间区间将如何推进？
7. 再把配置改为 `beam_size=3`：说明为什么这不会真正执行 AR beam search，并分析 `_main_loop_ctc` 的返回形状与后续 group reshape 会产生什么问题。

## 第 4 轮：仓库故障诊断与修复设计

团队在一台新机器上运行该提交，依次遇到以下现象：

1. 加载官方 large checkpoint 时，`load_state_dict` 报告缺少 `ctc_loss.*` 参数。
2. 预处理时报找不到 `assets/mel_filters.npz`。
3. 创建 `DecodingTask` 时尝试读取 `/train33/.../phoneset.en.WithHead`。
4. batch size 为 2 时，只看到第一条音频参与 CTC best-path，随后出现数量断言或 reshape 错误。
5. 调用 `WhisperLM.logits(tokens, audio_features)` 后，`LMTextDecoder` 把第二个参数当作 `kv_cache` 使用。

对每个现象分别回答：

- 根因位于哪个源码符号？
- 属于模型结构、checkpoint ABI、资源打包、配置可移植性、批处理逻辑还是接口契约问题？
- 最小修复方案是什么？
- 应增加什么回归测试，防止问题再次出现？
- 最后给出一个合理的修复顺序，并说明为什么按这个顺序处理。

## 评分门槛

每轮按 0–3 分评分：

- `3`：推导完整、源码证据准确，并能解释边界条件；
- `2`：核心结论正确，存在少量遗漏；
- `1`：只记住结论，无法完成迁移推导；
- `0`：核心控制流或张量关系错误。

要求每轮至少 2 分、总分至少 10/12。某一轮的高分不能抵消另一轮的核心错误。
