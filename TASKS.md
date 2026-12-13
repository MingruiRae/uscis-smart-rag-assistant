# TASKS — 分工与任务顺序

具体怎么做见 [GUIDE.md](GUIDE.md)。

分工原则：每人负责一段完整的流程，同时承担三分之一的评估集，并撰写报告的一部分。
除了几个交接点，其余时间各自用 `data/sample/` 的假数据独立开发。

## 分工

### [A] 数据处理 + 演示界面（关键词基线 BM25 已移交 B）
- `src/data/clean.py`：URL 规范化，按 (URL, chunk_num) 去重并保留最新的一条，按文本哈希去重，删除导航栏样板文字，删除过短的块。
- `src/data/build_corpus.py`：
  - 核心集合：URL 或标题包含 i-485、i-765、adjustment-of-status、employment-authorization、green-card 的页面，加上政策手册里调整身份和工作许可相关的章节。
  - 候选集合：正文提到 I-485 或 I-765 的块。
  - 分别统计两个集合，再决定纳入范围（目标几千个块）。
  - 打印统计信息：原始行数、去重后行数、过滤后的页面数和块数、document_type 分布、前 30 个 URL 路径、10 个随机标题。
  - 保存 `metadata.json`，记录快照日期范围。
- `src/data/check_qa_alignment.py`
- ~~`src/retrieval/bm25.py`~~ 已移交 B
- `src/data/merge_eval.py`：已有可用版本，负责维护和最终合并。
- `app/streamlit_app.py`：问题输入框、检索方法下拉框、答案、来源链接、拒答提示、免责声明。
- 报告：引言、数据与预处理、系统概览。

### [B] BM25 + 稠密 / 混合检索 + 检索实验
- `src/retrieval/bm25.py`（从 A 移交）：BM25 关键词基线。
- `src/retrieval/dense.py`：sentence-transformers + FAISS。模型名作为参数，默认 `BAAI/bge-small-en-v1.5`。embedding 和索引缓存到磁盘。
- `src/retrieval/hybrid.py`：RRF（k=60）已实现，需要调参并验证。
- `src/retrieval/rerank.py`：`cross-encoder/ms-marco-MiniLM-L-6-v2`，对 top-20 重排。
- 嵌入模型对比：bge-small vs bge-base。
- `src/eval/eval_retrieval.py`：
  - 指标：Recall@5、MRR、延迟，分别统计整体和按 q_type 分组。
  - 命中判定：url ∈ gold_urls。
  - 输出 CSV 和图表。
- 报告：检索方法、检索结果。

### [C] 生成 + 验证 + 回答实验
- `src/rag/llm.py`、`src/rag/cache.py`：已有可用版本，负责用真实 key 测通，并在需要时调整默认模型。
- `src/data/make_eval_candidates.py`：
  - 从 chunks 抽样，用 LLM 生成问题草稿。
  - 题目中要有不带表格编号、换种说法的 paraphrase 题。
  - 输出 CSV 供人工审核，附 gold URL。
- `src/rag/generate.py`：取 top-5 chunks，只根据上下文回答，用 `[chunk_id]` 标注引用；证据不足时输出 `INSUFFICIENT_EVIDENCE`。
- `src/rag/verify.py`：
  - 基于检索分数阈值拒答，阈值在 dev 划分上调。
  - 逐句 NLI 校验，模型为 `cross-encoder/nli-deberta-v3-small`。
- `src/eval/eval_answers.py`：faithfulness、引用准确率、拒答率，对比有 / 无验证模块。
- 报告：RAG、验证模块、回答质量结果。

### 共同任务（平均分配）
- **评估集**：每人审核并标注约 25 题（覆盖 exact / paraphrase / cross_form），另外手写约 5 道 out_of_scope 题。
  - out_of_scope 题的例子：求法律建议、其他表格、费用金额、新闻时事。
  - 各自保存为 `data/eval/eval_part_<名字>.jsonl`，由 [A] 合并。
  - 抽样时用同一个 seed，但 offset 不同，避免三人抽到重复的块：每人 `--n 15`，A `--offset 0`，B `--offset 15`，C `--offset 30`（详见 [GUIDE.md](GUIDE.md) 第 5 节）。
  - 避免时效性问题，例如费用、处理时间、具体日期。
- **幻灯片**：每人做自己报告部分对应的页面。

---

## 先后顺序与依赖

不按天划分，只看**先后顺序**：一项任务的"前置"都完成了，就可以开始做。
没有前置的任务，随时都可以用 `data/sample/` 的假数据开始。

### 整体流程

```
阶段 0  全员准备（clone、环境、API key、分支）
   │
阶段 1  三人并行，用假数据开发，互不等待
   │    A: 清洗 → 构建语料 → 交出 chunks.jsonl ──────┐ ②
   │    C: 测通 llm.py → 出题脚本 ───────────────────┤ ①
   │    B: bm25、dense、eval_retrieval、rerank（全部可先用假数据）
   │    A: Streamlit 界面（可先用假数据）
   │    C: generate.py、verify.py 的代码（可先用假数据）
   │                                              ▼
阶段 2  ① + ② 都完成 → 全员出题、审核 → A 合并评估集 ③
   │
阶段 3  ③ 完成 → B 跑检索实验 ④ → C 调阈值、跑回答实验 → A 把验证模块接进演示
   │
阶段 4  分析结果 → 写报告 → 做幻灯片 → 排练
```

**关键路径**（最容易拖慢全组的一条线）：
A 交出 chunks.jsonl、C 交出出题脚本 → 全员出题 → 合并评估集 → B 的检索结果 → C 的回答实验 → 报告。
所以 **A 的数据处理和 C 的出题脚本要最先做**。

### 四个交接点

| # | 交付人 | 交付内容 | 完成后谁可以开始什么 |
|---|---|---|---|
| ① | [C] | `llm.py` 用真实 key 测通，`make_eval_candidates.py` 合并进 main | 和 ② 一起完成后，全员出题 |
| ② | [A] | 真实的 `data/processed/chunks.jsonl` 和 `metadata.json`（体积大，不进 git，用网盘共享，并在群里发出 `shasum` 的结果） | B、C 把 `--chunks` 或 `CHUNKS_PATH` 换成真实路径；B 重建 dense 索引；和 ① 一起完成后，全员出题 |
| ③ | 全员 → [A] | 每人的 `eval_part_<名字>.jsonl` 提交 PR，A 运行 `merge_eval merge`，得到 `eval_set.jsonl` | B 跑正式检索实验；C 调阈值、跑回答实验 |
| ④ | [B] | `results/retrieval_main_runs.jsonl`（含每题的 top1_score） | C 用它调拒答阈值 |

> ② 的注意事项：三人必须用同一份 `chunks.jsonl`，否则 chunk_id 和 dense 索引对不上。交付后原则上不再修改；如果非改不可，要通知全组。

### 每个人的任务顺序

编号表示建议顺序；"前置"列出必须先完成的事。前置写"无"的任务可以随时开始，并且可以和别的任务交替做。

**[A]**

| 步骤 | 任务 | 前置 |
|---|---|---|
| A1 | `clean.py`：URL 规范化、两步去重、删导航栏、删短块 | 无 |
| A2 | `build_corpus.py`：过滤、统计；和组员商量后确定纳入范围 | A1 |
| A3 | **交出 chunks.jsonl（交接点 ②）** | A2 |
| A4 | ~~`bm25.py`~~ 已移交 B | — |
| A5 | `check_qa_alignment.py`，在群里汇报结论 | A3 |
| A6 | 出题、审核自己那一份评估题 | ① ② |
| A7 | **合并评估集（交接点 ③）** | 三人的评估题都提交 |
| A8 | Streamlit 界面 | 无（先用假的 result 显示） |
| A9 | 把 verify 接进演示，准备演示问题 | C4、C6 |
| A10 | 报告：引言、数据与预处理、系统概览，以及对应的幻灯片 | A3、A7 |

**[B]**

| 步骤 | 任务 | 前置 |
|---|---|---|
| B1 | `dense.py`（含磁盘缓存） | 无 |
| B2 | 确认 hybrid（RRF）可用 | B1；跑真实的 BM25+dense 要等 B 的 bm25.py |
| B3 | `eval_retrieval.py`（评估、汇总、画图） | 无（假数据即可） |
| B4 | `rerank.py` | 无 |
| B5 | 用真实 chunks 重建 dense 索引；bge-base 的索引也可以提前建 | ② |
| B6 | 出题、审核自己那一份评估题 | ① ② |
| B7 | **正式检索实验**：bm25 / dense / hybrid / hybrid_rerank，交出 runs 文件（交接点 ④） | ③、bm25.py（B）、B1–B5 |
| B8 | 嵌入模型对比（bge-small vs bge-base） | B7 |
| B9 | 按 q_type 分析、出图、错误案例 | B7、B8 |
| B10 | 报告：检索方法与结果，以及对应的幻灯片 | B9 |

**[C]**

| 步骤 | 任务 | 前置 |
|---|---|---|
| C1 | 用真实 key 测通 `llm.py` / `cache.py` | 无 |
| C2 | **`make_eval_candidates.py`（交接点 ①）** | C1 |
| C3 | `generate.py` | 无（mock LLM 即可） |
| C4 | `verify.py` 的代码（阈值拒答 + 逐句 NLI） | 无 |
| C5 | 出题、审核自己那一份评估题 | ① ② |
| C6 | 在 dev 划分上调阈值，生成 `results/thresholds.json` | ③、④ |
| C7 | `eval_answers.py` 和完整的回答实验（有 / 无验证） | C3、C4、C6 |
| C8 | 按 q_type 分析，整理错误案例 | C7 |
| C9 | 报告：RAG、验证模块、回答质量结果，以及对应的幻灯片 | C8 |

### 全员收尾（所有实验完成后）
- [ ] 一起写结论与局限、摘要
- [ ] 合并幻灯片，统一格式
- [ ] 按时长排练演示

### 如果某个人暂时没时间
- 前置为"无"的任务不会卡住别人，可以往后放。
- **会卡住别人的只有四个交接点（① ② ③ ④）**。如果你负责的交接点要延后，提前在群里说，别人可以先做自己前置为"无"的任务。
- 等待期间还能做的事：给自己负责的模块补测试、在假数据上调 prompt 或参数、开始写报告里不依赖结果的部分（方法、数据处理流程）。

---

## 可直接复制给 Claude Code 的指令

每次开始前，先让 Claude Code 读 CLAUDE.md。不要让它修改数据格式约定。

### [A]

1. ```
   读 CLAUDE.md 和 src/data/clean.py。实现 dedup_by_page_chunk、strip_nav_boilerplate、dedup_by_text、drop_short。
   先用 datasets 只加载 content 子集的前 2000 行，打印 20 个 chunk_num==1 的开头 400 个字符，据此写删除导航栏的规则
   （对不以导航栏开头的文本必须原样返回）。created_at 要能处理缺失值和多种日期格式。
   完成后删除 tests/test_data.py 里对应的 @todo 标记，并确保 pytest 通过。
   ```
2. ```
   实现 src/data/build_corpus.py 中的 load_raw、filter_core、filter_candidates、print_stats、snapshot_range。
   先打印 URL 路径前缀（前两级）的频次前 50，帮我找出政策手册中调整身份（Volume 7）和工作许可相关章节的 URL 模式，
   填进 POLICY_MANUAL_PATTERNS。然后分别报告 core / candidate / union 的页面数和块数，不要自动替我选范围。
   ```
3. ```
   实现 src/data/check_qa_alignment.py：先打印 nshportun/usa-immigration-law-qa 的字段和 3 条样例，
   再统计相关题数和 URL 匹配数。删除对应的 @todo 并让 pytest 通过。
   ```
4. ```
   实现 app/streamlit_app.py 的 render_answer：显示 verified_answer（没有就显示 answer），
   abstained 为真时用 st.warning 显示 verify.ABSTAIN_MESSAGE，
   列出每个被引用的 chunk，格式为 [title](url)，并加一个 expander 显示原文；页面顶部始终显示免责声明。
   在侧边栏显示 retrieved 的 chunk_id 和分数。用 data/sample 和 mock 掉的 LLM 手动验证一遍。
   ```

### [B]

1. ```
   读 CLAUDE.md 和 src/retrieval/dense.py。实现 DenseRetriever：CPU 上加载 sentence-transformers 模型，
   normalize_embeddings=True，用 faiss.IndexFlatIP；bge 模型给查询加 BGE_QUERY_PREFIX；
   把 embeddings.npy、index.faiss、meta.json（fingerprint、model、dim）缓存到 cache_dir/<model_slug>/，
   fingerprint 不一致时自动重建。删除 test_dense_on_sample 的 @todo，运行 pytest -m slow 确认通过。
   ```
2. ```
   实现 src/retrieval/rerank.py 的 RerankRetriever：用 sentence_transformers.CrossEncoder 懒加载模型，
   对 base 的 top_n（默认 20）重新打分，返回 top-k。在 build_retriever("hybrid_rerank") 上用样本数据测试，
   并测量 20 个候选的重排序在 CPU 上的平均耗时。
   ```
3. ```
   实现 src/eval/eval_retrieval.py：evaluate_retriever（先跑一次预热查询，用 perf_counter 计时；
   answerable=False 的题不计入 recall/MRR，但要记录 top1_score）、aggregate（pandas，输出整体和按 q_type 分组的
   Recall@5、MRR、平均和 p95 延迟、n）、plot_results（matplotlib 分组柱状图），以及 main（输出文件见 docstring）。
   所有结果写到 results/，文件名带 --tag。删除对应的 @todo 并让 pytest 通过。
   ```
4. ```
   实现 src/retrieval/bm25.py（原 A4，已从 A 移交 B）：tokenize 要把 "I-485"、"I485"、"i 485" 都统一成 "i-485"，
   去掉英文停用词，不做词干化。BM25Retriever 对 title + section + text 建索引，search 遵守 CLAUDE.md 里的接口。
   删除 test_bm25_on_sample 和 test_tokenize_keeps_form_numbers 的 @todo 并让 pytest 通过。
   ```
5. ```
   用真实的 chunks.jsonl 和 eval_set.jsonl 跑 eval_retrieval：先跑 bm25、dense、hybrid、hybrid_rerank（tag=main），
   再用 --model BAAI/bge-base-en-v1.5 跑 dense 和 hybrid（tag=bge_base）。生成一个对比两种嵌入模型的表格，
   按 q_type 找出 hybrid 比 bm25 和 dense 都差的题，列出 qid 和检索结果，帮我写错误分析。
   ```

### [C]

1. ```
   读 CLAUDE.md 和 src/rag/llm.py、src/rag/cache.py。在 .env 配好 key 后运行 python -m src.rag.llm --prompt "hi"，
   分别测试 gemini 和 groq。如果默认模型名已经失效，查官方文档后更新 PROVIDERS。不要改 generate() 的签名，
   不要把 key 写进代码。确认第二次运行命中缓存（python -m src.rag.cache --stats）。
   ```
2. ```
   实现 src/data/make_eval_candidates.py 的 build_prompt 和 parse_response：要求 LLM 对一个 chunk 输出 JSON 数组，
   每种 q_type（exact、paraphrase、cross_form）各一题，并附简短 reference_answer。paraphrase 题不能出现表格编号
   和页面原文用词；禁止出费用、处理时间、日期类问题。parse_response 要能容忍代码块包裹和多余文字，解析失败时返回空列表并打印警告。
   删除对应的 @todo，用 mock_llm 让 pytest 通过，再用真实 API 对 3 个 chunk 试跑。
   ```
3. ```
   实现 src/rag/generate.py 的 build_prompt 和 parse_answer：每个上下文块标注 [chunk_id]，
   规定只能根据上下文回答，每句话后面标引用，证据不足时只输出 INSUFFICIENT_EVIDENCE，不提供法律建议。
   parse_answer 只保留 allowed_ids 中的引用，去重并保持顺序。删除 test_rag.py 中对应的 @todo，让 pytest 通过。
   ```
4. ```
   实现 src/rag/verify.py（should_abstain、split_sentences、entailment_scores、verify_answer、tune_threshold）
   和 src/eval/eval_answers.py。先确认 NLI 模型的标签顺序；阈值按检索器分别在 dev 划分
   （int(sha1(qid),16)%10<3）上调，保存到 results/thresholds.json；eval_answers 输出 no_verify 和 verify
   两种条件下按 q_type 分组的指标。先用 --limit 5 试跑，确认缓存生效后再跑全量。
   ```
