---
name: daily-paper
description: 每日给用户挑一篇与 LLM 推理 / Agent 相关的工程博客或 Hacker News 文章，做 ~1500 字中文讲解并写入 Obsidian Vault。当用户说"今天的论文 / 文章"、"daily paper"、"/daily-paper"、"今天有什么新东西"、"给我推一篇推理/agent 的文章"等场景时使用。
allowed-tools: Bash, WebFetch, Read, Write, Skill
---

# Daily Paper Skill

每天为用户挑选并讲解一篇 LLM **推理（inference）** 或 **Agent** 主题的工程文章，写入 Obsidian。

## 用户当前学习画像（用于难度匹配）

> 这些信息会演化，每次执行前如果用户最近聊了新内容，可以更新 `~/.codebuddy/projects/Users-zijunwang-Desktop/memory/user_profile.md`

**已掌握**（应避免重复讲基础）：
- LLM 推理基础流程：tokenize → embedding → Transformer 层 → LM Head → logits → 采样 → token_id → detokenize
- Prefill vs Decode 两阶段，compute-bound vs memory-bound 区别
- KV Cache 概念、字节数计算、为什么必须 × 层数
- PagedAttention 思想、block_table、slot_mapping、prefix cache、chunked prefill
- Continuous Batching、调度器抢占
- Tensor Parallelism（Column/Row）、GQA
- CUDA Graph、FlashAttention 接口（不深入内部）
- 读过 nano-vllm 全部 1200 行源码

**还在初学**（讲的时候要展开背景）：
- FlashAttention 内部算法（online softmax、tile）
- Triton kernel 编程
- Speculative Decoding / Medusa / EAGLE
- MoE 推理
- Agent 框架（ReAct、function calling、多 agent 协作、planning）的具体实现细节
- RAG 工程化、长上下文优化（YaRN、Ring Attention 等）
- 量化（GPTQ/AWQ/FP8）、KV cache 量化
- 分布式推理（PD 分离、EP 并行、SP）

**学习偏好**：
- 中文讲解
- 由整体到模块
- 代码层面的"它怎么做的"比"它有多好"更重要
- 类比 OS / 系统底层概念会很受用

---

## 执行流程

### Step 1：抓取候选文章列表

并行调用以下 3 个源（**Bash 多个 curl 并发**），各取最近 24-48 小时内：

```bash
# 1. HN Algolia API: 按时间倒序 + 关键词
curl -s "https://hn.algolia.com/api/v1/search_by_date?query=LLM+inference&tags=story&numericFilters=points>20" --max-time 8

curl -s "https://hn.algolia.com/api/v1/search_by_date?query=agent&tags=story&numericFilters=points>30" --max-time 8

curl -s "https://hn.algolia.com/api/v1/search_by_date?query=vLLM+OR+SGLang+OR+TensorRT&tags=story" --max-time 8

# 2. HuggingFace blog（拉首页, 看新发的）
# 用 WebFetch: https://huggingface.co/blog?tag=community
#   prompt: "List today's and yesterday's blog posts about LLM inference, KV cache, attention, agents. Output as: title | url | one-line summary"

# 3. vLLM blog
# WebFetch: https://blog.vllm.ai/  prompt: "List recent posts with title, url, date, one-line summary"
```

**为什么用 Algolia 而不是官方 HN API**：官方只给 ID 列表，要再 N 次请求才能拿到标题和链接，慢。Algolia 一次返回结构化结果，含 `created_at_i`（unix timestamp）方便排时间。

### Step 2：筛选

把候选文章按以下 rubric 打分（心算即可，不用真写代码）：

| 维度 | 权重 | 说明 |
|---|---|---|
| 主题相关性 | ★★★ | LLM 推理 / Agent 工程 / 大模型 system 优化 = 高分；纯科普 / 商业新闻 / 前端 / 图像 = 低分 |
| 时新性 | ★★ | 最近 48 小时内最佳；超过一周大幅扣分 |
| 难度匹配 | ★★ | 比用户已掌握略高一点最好（学新东西）；已经懂的（再讲一遍 KV Cache 是什么）扣分 |
| 工程深度 | ★★ | 有代码 / 性能数据 / 架构图 = 加分；纯 hype = 扣分 |
| 可读性 | ★ | 长度适中、有图、作者可信 |

**只选 1 篇得分最高的**。如果当天没有任何合适的（候选都很水或都讲过的内容），告诉用户"今天没收获，建议跳过或推荐主题给你"，不要硬凑。

### Step 3：抓取全文做深度讲解

```
WebFetch url=<选中的链接>
prompt: "Extract the full main content of this article. Preserve code blocks, key numbers, diagrams as text descriptions. Output everything in plain text."
```

**注意**：
- 如果是 PDF 链接（arxiv.org/pdf/...），改用 abs 链接；或先 curl 下载到 /tmp 再 Read
- 如果是 GitHub README，可以 raw.githubusercontent.com 直接 curl
- 抓不到就告诉用户"链接抓不到，给你标题和链接你自己看"，不要瞎编

### Step 4：写讲解（中文，~1500 字）

**结构模板**：

```markdown
---
date: YYYY-MM-DD
source: <博客名 / HN>
url: <原文链接>
points: <HN 分数 if applicable>
tags: [LLM, daily-paper, <主题>]
---

# <中文标题>

> **一句话总结**：<30 字以内>
> **作者 / 来源**：xxx
> **难度**：⭐⭐⭐ / 5
> **与你已学的关系**：<例如 "在 nano-vllm 的 PagedAttention 基础上更进一步, 讲...">

## 背景：要解决什么问题

<200-300 字, 讲清楚 motivation。如果用户没学过相关背景, 这里要补>

## 核心思想

<300-400 字, 用类比 / 简化模型把核心 insight 讲清楚, 避免直接翻译原文术语>

## 关键技术点

### 1. <技术点 A>
<200 字 + 必要时贴关键代码片段或公式>

### 2. <技术点 B>
<同上>

## 性能 / 效果

<100-200 字, 列原文给的关键数据。没有数据就略过>

## 与已学知识的对比 / 延伸

<200 字, 必填。明确告诉用户:
- 这跟 nano-vllm 的 X 是什么关系？
- 是替代、补充、还是另一条思路？
- 学完这篇能解锁理解什么后续概念？>

## 一句话记住

<30 字以内 takeaway>

---
**原文链接**：<url>
**估算阅读时间**：xx 分钟
```

**字数控制**：1500 字左右（不含 frontmatter 和代码块）。讲解要"够用就停"，宁可少不要凑。

**风格要求**（从用户偏好笔记中拿）：
- 中文
- 由整体到模块
- 用 OS / 系统类比
- 关键代码贴出来 + 行号引用（如果是 GitHub 项目）
- 避免空话（"这是一项突破性技术"），只说"它做了什么 / 为什么有效"

### Step 5：写入 Obsidian

使用 `obsidian` skill 的标准流程（见 `~/.codebuddy/skills/obsidian/SKILL.md`）。

**文件命名**：`daily-papers/MMDD-<短主题>.md`

例：`daily-papers/0501-flash-decoding.md`

```bash
# 1. Write 到 /tmp
Write file_path=/tmp/daily-paper.md content=<完整 markdown>

# 2. 确保 daily-papers 目录存在
mkdir -p "/Users/zijunwang/Documents/Obsidian Vault/daily-papers"

# 3. 复制到 vault
cp /tmp/daily-paper.md "/Users/zijunwang/Documents/Obsidian Vault/daily-papers/0501-flash-decoding.md"

# 4. 用 obsidian-cli 打开（让用户立刻看到）
cd "/Users/zijunwang/Documents/Obsidian Vault" && obsidian tab:open path=daily-papers/0501-flash-decoding.md
```

### Step 6：在当日笔记追加索引（可选但推荐）

如果今天的日记 `MMDD.md` 已经存在，在末尾追加一条索引：

```bash
cd "/Users/zijunwang/Documents/Obsidian Vault" && obsidian append file=0501 content="\n## Daily Paper\n[[daily-papers/0501-flash-decoding|<标题>]]"
```

如果不存在，不强行创建，避免干扰用户的日记习惯。

### Step 7：向用户报告

在终端用极简格式告诉用户：

```
今日推荐已写入 Obsidian:

📄 <中文标题>
   来源: <vLLM blog / HuggingFace / HN xx points>
   主题: <Speculative Decoding / Agent Memory / ...>
   难度: ⭐⭐⭐
   原文: <url>
   笔记: daily-papers/0501-flash-decoding.md

一句话总结: <30 字>
```

不要把 1500 字的讲解全粘到终端 —— 用户在 Obsidian 看。

---

## 重要细则

### 去重
执行前先列 `daily-papers/` 目录看最近 7 天写过什么，避免推同一主题：

```bash
ls -lt "/Users/zijunwang/Documents/Obsidian Vault/daily-papers/" 2>/dev/null | head -10
```

### 没合适内容时
**绝不要硬凑**。如果当天确实没有合适的（候选都不相关、都太水、都讲过），输出：

```
今天没找到合适的文章。原因：<具体说>。
建议: ① 跳过, 明天再来  ② 推荐你看一篇旧但经典的: <推荐>  ③ 你想看哪个具体主题, 我去找
```

### 错误处理
- HN API 挂了 → 只用 HuggingFace + vLLM blog
- WebFetch 抓不到全文 → 退化为"标题+摘要+链接"格式（约 500 字）
- Obsidian app 没开 → 提示用户启动后重试，先把笔记保留在 `/tmp/daily-paper.md`

### 不要做的事
- ❌ 不要瞎编内容。抓不到就老实说抓不到
- ❌ 不要每天都推 KV Cache / PagedAttention（用户已经吃透了）
- ❌ 不要超过 2500 字的讲解（信息过载）
- ❌ 不要推中文垃圾文（"震惊! GPT-5 即将发布!"），优先英文一手来源
- ❌ 不要在 vault 根目录乱写，统一放 `daily-papers/` 子目录

---

## 一个完整执行示例（伪代码）

```
[Step 1] 抓候选
  → HN Algolia 拿到 12 条最近 24h LLM/Agent 故事
  → HF blog 看到 2 篇新文章
  → vLLM blog 没新东西

[Step 2] 筛选
  → 排除 5 条商业新闻
  → 排除 2 条用户已掌握的话题
  → 剩 7 条按 rubric 打分
  → 选中: "Flash-Decoding for Long-Context Inference" (HN, 142 points, 22h ago)

[Step 3] 抓全文
  → WebFetch crfm.stanford.edu/2024/.../flash-decoding
  → 拿到正文约 3000 词

[Step 4] 写讲解
  → 1480 字, 含 2 个代码片段, 1 个性能对比表
  → 重点对比 nano-vllm 的 flash_attn_with_kvcache, 引出 "为什么长 context 需要更激进的并行"

[Step 5] 写入
  → /tmp/daily-paper.md → vault/daily-papers/0501-flash-decoding.md

[Step 6] 追加索引到 0501.md (如果存在)

[Step 7] 终端报告
```

---

## 元信息

- **创建日期**：2026-04-30
- **维护**：根据用户学习进度演化"已掌握"清单。每次跑完如果用户提出反馈（"这个我已经会了" / "这个看不懂"），更新本文件的画像部分
- **依赖**：`obsidian` skill（`~/.codebuddy/skills/obsidian/SKILL.md`）
