[English](./README.md) | **简体中文**

<p align="center">
  <a href="https://github.com/SuperMarioYL/blastevict"><img src="https://img.shields.io/badge/blastevict-v0.4.0-a5e656?style=flat-square&logo=data:image/svg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIiPjxwYXRoIGQ9Ik0xMiAydjIwTTIgMTJoMjAiLz48L3N2Zz4=" alt="version"></a>
  <img src="https://img.shields.io/badge/python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="python">
  <img src="https://img.shields.io/badge/license-MIT-3da639?style=flat-square" alt="license">
  <img src="https://img.shields.io/github/actions/workflow/status/SuperMarioYL/blastevict/ci.yml?style=flat-square&label=ci" alt="ci">
  <img src="https://img.shields.io/badge/anthropic-replay%20ablation-D97757?style=flat-square" alt="replay">
</p>

<p align="center">
  <a href="https://github.com/SuperMarioYL/blastevict">
    <img src="https://readme-typing-svg.herokuapp.com?font=Space+Grotesk&weight=600&size=28&duration=3500&pause=800&color=a5e656&center=true&vCenter=true&width=560&lines=blastevict;replay-proven+eviction;for+agent+context" alt="blastevict typing" />
  </a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
  <img src="assets/hero-light.svg" alt="blastevict 品牌主图——工具输出爆炸半径的粒子汇聚" width="100%">
</picture>

> **blastevict 是一个上下文驱逐 CLI,通过回放证明 SRE 可以安全删除哪些工具输出。**
> 当你的编码 agent 在事故处理中途撑爆上下文时,blastevict 追踪哪些被持久化的工具输出
> 正在悄悄吃掉你的预算——并通过回放证明哪些可以安全驱逐,而不破坏下一个决策。

---

## <img src="assets/icons/bolt.svg" width="22" align="left"> 为什么需要

编码 agent(Claude Code、Cursor 一类工具)的会话又长又多轮。每一次工具调用——读文件、dump
日志、grep——的输出都会在后续每一轮的上下文中持续存在。更大的上下文窗口没有解决这个问题,反而
*让更长的会话成为可能*,于是持久化输出不断累积,直到任何预防策略都无法压平。跑到一半,agent
撞上下文上限,你要么中止(丢失思路与工具状态),要么盲目裁剪 agent 可能仍需要的上下文。

现有工具都漏掉了 blastevict 要做的那个判断:

| 方案 | 它衡量什么 | 缺口 |
|---|---|---|
| **输出压缩**(headroom) | 在 LLM 看到输出*之前*降低单次调用足迹 | 只能预防——上下文*已经*在运行中溢出时无能为力 |
| **调用封口成本分析**(envelcost) | 工具调用*发起时*的 token 成本 | 调用成本 ≠ 持久化成本:一个被每轮引用的便宜调用,累积起来贵得多 |
| **上下文编辑器**(excise) | 运行中裁剪上下文 | 盲裁——没有跨轮爆炸半径归因,也没有驱逐安全校验 |

blastevict 引入**一种新的流控原语——从可观测到可控**:先追踪某个输出在各轮的足迹传播了多远,
再通过在消融下重跑 agent 来*回放证明*这次裁剪是安全的。判定本身才是产品。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg">
  <img src="assets/architecture-light.svg" alt="blastevict 架构——ingest 到 trace 到 replay 到 report" width="100%">
</picture>

## <img src="assets/icons/activity.svg" width="22" align="left"> 工作原理

单进程,四个阶段:

1. **Ingest(摄取)**——把 Claude Code 会话 JSONL 解析成有序的轮次模型:事件、工具调用,以及哪些
   输出在后续上下文中持久存在。
2. **Trace(追踪)**——为每个持久化工具输出构建*爆炸半径足迹*:它传播了多少后续轮次、在那些轮次中
   的累计 token 成本。一次压缩(compact)事件会截断可见尾部——它之前的输出不再传播。
3. **Replay(回放)**——对足迹最大的候选项,在*去掉*该输出的上下文里重跑 agent 的下一个决策
   (`temperature=0`、`N=3` 采样,并声明会话用过的工具),把动作分布与原决策对比。
4. **Report(报告)**——按足迹给每个输出排名,并盖上回放证明的判定。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/process-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/process-light.svg">
  <img src="assets/process-light.svg" alt="blastevict 核心流程——追踪爆炸半径、消融回放、对比决策" width="100%">
</picture>

### 两个新结构

```
ToolOutputFootprint
  tool_call_id          # 哪个被持久化的工具输出
  origin_turn           # 产出它的轮次
  propagated_turns      # 它仍留在上下文中的轮次
  token_footprint       # 跨轮累计占用 token
  propagation_depth     # 最长持续轮数

EvictionVerdict
  tool_call_id
  footprint
  replay_samples        # N=3 次消融回放
  action_overlap        # 0.0–1.0,动作分布相似度
  verdict               # safe-to-evict | load-bearing | uncertain
  determinism_note      # temp=0、N=3、动作分布对比依据
```

### 确定性机制(说清,而非断言)

回放使用 `temperature=0`、每候选 `N=3` 个采样,并在请求里声明会话实际用过的工具(没有 `tools`
声明,messages API 不会返回 `tool_use` 块)。比较的是**动作分布相似度**(agent 是否仍调用同样的
工具 / 做出同样的决策),而非逐 token 精确匹配——因为即便 `temperature=0`,在前沿模型上仍有
残余非确定性。**跨样本高方差、有效样本少于两个、或原始决策本就没有工具动作导致空对空比较时,会强制
给出 `uncertain` 判定,绝不产生错误的 `safe-to-evict`。** 这沿用了留一法回放消融先例(固定种子、
动作分布对比)。

驱逐时把 `tool_use` + `tool_result` 成对移除:messages API 要求每个工具调用都要有对应结果,因此候选项
的调用与输出作为整体被消融。

## <img src="assets/icons/terminal.svg" width="22" align="left"> 快速开始

```bash
# 1. 安装(Python 3.12+)
uv tool install blastevict            # 或: pip install blastevict
# 源码安装:
git clone https://github.com/SuperMarioYL/blastevict && cd blastevict
uv pip install -e .

# 2.(可选)开启回放证明判定
export ANTHROPIC_API_KEY=sk-ant-...

# 3. 分析一个 Claude Code 会话
blastevict analyze examples/sample_session.jsonl
# 没有 API key 时会跳过回放——你仍能得到完整的足迹报告;
# 设置 ANTHROPIC_API_KEY 即可回放证明顶部候选项。
```

回放受成本约束:只有**足迹最高的 top-K**(默认 `--top-k 5`)候选项会被回放,其余记为
`not-replayed`。

## <img src="assets/icons/player-play.svg" width="22" align="left"> 演示

一次真实的 `blastevict analyze` 运行(无 API key、跳过回放——足迹报告无需密钥即可完全复现):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/demo-light.svg">
  <img src="assets/demo-light.svg" alt="blastevict analyze 输出——排名驱逐报告" width="100%">
</picture>

```text
$ blastevict analyze examples/sample_session.jsonl

 ─ blastevict v0.4.0 ─
 examples/sample_session.jsonl
 12 events · 6 persisted tool outputs

 Blast-radius eviction report
 #  tool    origin  depth  tok/turn  footprint  overlap  verdict
 1  Bash       6       3       224       672     —     pending
 2  Read       4       4        89       356     —     pending
 3  Read       2       5        49       245     —     pending
 4  Grep       2       5        33       165     —     pending
 5  Bash      10       1        39        39     —     pending
 6  Edit       8       2        17        34     —     pending

 Cumulative footprint: 1511 token-turns across 6 outputs.
 Verdicts: 6 pending.

 replay not run (ANTHROPIC_API_KEY not set): footprints are exact;
 verdicts are pending, not replay-proven.
```

设置 `ANTHROPIC_API_KEY` 后,顶部 K 行会带回放证明的 `safe-to-evict` / `load-bearing` /
`uncertain` 判定,以及显示动作分布相似度的 `overlap` 列。完整运行的 asciinema 录制见
[`assets/demo.cast`](./assets/demo.cast)。

## <img src="assets/icons/adjustments.svg" width="22" align="left"> 用法

```text
blastevict analyze SESSION.jsonl [OPTIONS]

  SESSION.jsonl              Claude Code 会话 JSONL 路径。

  --top-k INTEGER             仅回放足迹最高的 top-K 候选项。    [默认: 5]
  --n-samples INTEGER          每候选回放采样数(temp=0)。        [默认: 3]
  --no-replay                  跳过回放;仅输出足迹报告。
  --json                       输出机器可读 JSON。
  --model TEXT                 回放模型覆盖(默认从会话推断)。
  --help                       显示此帮助并退出。
```

判定参考:

| 判定 | 含义 |
|---|---|
| `safe-to-evict` | 消融下回放与原决策一致——移除该输出没有改变下一步。 |
| `load-bearing` | 回放发散——移除该输出改变了决策。保留它。 |
| `uncertain` | 采样彼此不一致(高方差)、有效样本少于两个、原始决策本就没有工具动作,或相似度落在阈值之间。绝不产生错误的 safe-to-evict。 |
| `pending` | 未回放(无 API key 或低于 top-K)。足迹精确;判定非回放证明。 |

机器可读输出(`--json`)与 [`docs/demo-results.json`](./docs/demo-results.json) 结构一致。

## <img src="assets/icons/blocks.svg" width="22" align="left"> 能力与集成

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/integrations-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/integrations-light.svg">
  <img src="assets/integrations-light.svg" alt="blastevict 能力——Claude Code JSONL 输入,回放判定输出" width="100%">
</picture>

- **输入:** Claude Code 会话 JSONL(`~/.claude/projects/<session>.jsonl`)。v0.1 仅支持 Claude Code
  转录——Cursor / Aider / 通用 agent 转录适配器在 v0.1 之后。
- **回放后端:** Anthropic messages API,使用产出原会话的模型。
- **输出:** 排名的 rich 文本报告到 stdout,或通过 `--json` 输出 JSON。
- **模式:** 只读事后分析。它告诉你该删什么;不会向运行中的会话自动应用驱逐。

## <img src="assets/icons/flag.svg" width="22" align="left"> 路线图

| 里程碑 | 状态 | 它证明了什么 |
|---|---|---|
| **m1——追踪 + 回放** | 完成 | 摄取会话、构建爆炸半径足迹、跑一次回放消融、打印决策 diff。确定性原型。 |
| **m2——驱逐报告** | 完成(本版本) | 完整 `blastevict analyze` 排名报告——每个输出带足迹、传播深度、回放证明判定。可发布的 MVP。 |
| **m3——发布 + Show HN** | 占位 | README + 双语配套 + 演示录制;Show HN 帖子。 |

v0.1 之后计划:Cursor / Aider 适配器;在安全主张于真实转录上成立后做运行中会话内驱逐;比工具名 Jaccard
更丰富的动作分布度量。

### 终止标准(预先说明)

- **确定性终止(发布前):** 若在 3+ 个真实 Claude Code 会话上,`temp=0` / `N=3` 的回放消融仍产生不出
  稳定决策 diff,核心安全主张(“驱逐是回放证明安全的”)即不可证明——无论其他信号如何,终止。
- **星标终止(发布后):** 上线 30 天、做了 3 项发布活动后,star 仍少于 50 且没有自然用户就驱逐决策
  提 issue → 终止。
- **需求终止:** 60 天内没有任何受访者或 issue 提交者自发描述驱逐决策 → 该原语解决了一个用户尚未表达的
  问题;终止或重新定位。

## <img src="assets/icons/license.svg" width="22" align="left"> 许可证

MIT — Copyright (c) 2026 SuperMarioYL。见 [`LICENSE`](./LICENSE)。
