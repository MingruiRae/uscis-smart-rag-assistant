# 执行手册：三个人各自做什么、怎么做

[TASKS.md](TASKS.md) 说明每个人做什么，本文说明具体怎么做，以及做到什么程度算完成。
数据格式和接口以 [CLAUDE.md](CLAUDE.md) 为准，本文和它冲突时以 CLAUDE.md 为准。

- 目录：[0. 全员准备](#0-全员准备) · [1. git 协作流程](#1-git-协作流程) · [2. 成员 A](#2-成员-a数据处理--演示界面) · [3. 成员 B](#3-成员-bbm25--稠密混合检索--检索实验) · [4. 成员 C](#4-成员-c生成--验证--回答实验) · [5. 评估集标注（全员）](#5-评估集标注全员) · [6. 报告与幻灯片（全员）](#6-报告与幻灯片全员) · [7. 常见问题](#7-常见问题)
- 不按天划分。任务顺序和依赖关系见 [TASKS.md](TASKS.md) 的「先后顺序与依赖」。本文的步骤编号（A1、B1、C1……）和那里一一对应，每个标题都注明了前置条件；前置都完成了就可以开始。

---

## 0. 全员准备

预计 30–60 分钟。按顺序做，每一步都有检查方法。

### 0.1 接受邀请并 clone
1. 打开 GitHub 通知或邮件，接受 `MingruiRae/uscis-smart-rag-assistant` 的协作邀请。
2. 在终端运行：
   ```bash
   git clone https://github.com/MingruiRae/uscis-smart-rag-assistant.git
   cd uscis-smart-rag-assistant
   ```
3. 设置提交邮箱。建议用 GitHub 的 noreply 地址，避免邮箱公开。地址在 https://github.com/settings/emails 页面上，形如 `12345+用户名@users.noreply.github.com`：
   ```bash
   git config user.name "你的GitHub用户名"
   git config user.email "你的noreply地址"
   ```

### 0.2 Python 环境
1. 确认装了 Python 3.11，运行 `python3.11 --version`。
   - macOS：`brew install python@3.11`
   - Windows：在 python.org 下载 3.11 安装包，安装时勾选 "Add to PATH"
2. 建虚拟环境并安装依赖。第一次安装要下载 torch，可能需要 5–10 分钟。
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. **检查**：运行 `pytest`，最后一行应该是 `27 passed, 3 deselected, 17 xfailed`，并且**没有 failed 或 error**。
   以后每次打开新终端，都要先运行 `source .venv/bin/activate`。

### 0.3 申请免费 API key
两个都申请。一个被限流时可以切换到另一个，三个人也可以错开使用。
- **Gemini**：打开 https://aistudio.google.com/apikey → 用 Google 账号登录 → Create API key → 复制。
- **Groq**：打开 https://console.groq.com/keys → 注册 → Create API Key → 复制。这个 key 只显示一次。

然后运行：
```bash
cp .env.example .env
```
打开 `.env`，填入：
```
LLM_PROVIDER=gemini
GEMINI_API_KEY=你的key
GROQ_API_KEY=你的key
LLM_MIN_INTERVAL=4
```
**检查**：运行 `python -m src.rag.llm --prompt "Say hi in one word."`，能看到回复就说明可用。
如果报模型不存在，先跳过，C 会在 C1 中更新默认模型。

> ⚠️ `.env` 不能提交，也不能发到群里或截图。`git status` 里不应该出现 `.env`。

### 0.4 建自己的分支
```bash
git checkout -b a-data          # B: b-retrieval   C: c-rag
git push -u origin a-data
```

### 0.5 读约定（15 分钟）
读 CLAUDE.md 的"Data format contract"一节。重点记住四件事：
- chunks.jsonl 和 eval_set.jsonl 的字段；
- `search(query, k) -> [(chunk_id, score)]`；
- 引用格式是 `[chunk_id]`；
- 命中判定规则：url ∈ gold_urls。

### 0.6 15 分钟碰头会
- 确认谁是 A、B、C；
- 确认每人的 `pytest` 都能通过；
- 约好怎么同步进度：比如每次开工和收工时，在群里说一句做到了哪一步、有没有卡住。

---

## 1. git 协作流程

```bash
# 每次开工前：把 main 的最新内容合进自己的分支
git checkout main && git pull
git checkout a-data && git merge main

# 写代码……每完成一个函数及其测试，就提交一次
pytest                                   # 必须没有 failed
git add src/data/clean.py tests/test_data.py
git commit -m "Implement URL dedup and nav-header stripping"

# 每次收工前都 push，哪怕只做了一点
git push
```

**开 PR 合并到 main**（每完成一块就开，不要攒到最后）：
1. push 之后，打开 GitHub 仓库页面，会出现黄色的 "Compare & pull request" 按钮，点它。也可以用命令 `gh pr create --fill`。
2. 标题写清楚做了什么，描述里写"怎么测试的"。
3. 请另一位组员看一眼，确认没问题后点 **Squash and merge**。
4. 合并之后，其他人下次开工时 `git pull` 就能拿到。

**有冲突时**：`git merge main` 会提示冲突的文件。打开文件，找到 `<<<<<<<` 到 `>>>>>>>` 之间的内容，保留正确的部分，然后运行 `git add <文件>` 和 `git commit`。
如果搞不定，先在群里说，**不要用 `git push --force`**。

**不要提交**：`.env`、`data/raw/`、`data/processed/`、`.cache/`、模型文件。这些都已经在 `.gitignore` 里，所以不要用 `git add -f`。

**改数据格式约定之前**：必须先在群里说明，得到其他两人同意后，再在同一个 PR 里改 CLAUDE.md、`src/common/schema.py`、`data/sample/` 和测试。

---

## 2. 成员 A：数据处理 + 演示界面

你是整条流程的上游。**A1 → A3 要最先做**，尽早交出 `chunks.jsonl`（交接点 ②）。在这之前，另外两人没法切换到真实数据，也没法出题。

### A1：`src/data/clean.py`（前置：无）

先看数据。在 `python` 里运行：
```python
from datasets import load_dataset
ds = load_dataset("0xrphl/USCIS-knowledge-base-full-website", "content", split="train")
df = ds.to_pandas(); df.to_parquet("data/raw/content.parquet")   # 以后直接读 parquet
print(df.shape, df.columns.tolist())
print(df[df.chunk_num == 1].content.head(20).str[:400].tolist())  # 看导航栏长什么样（chunk_num 从 1 开始）
```
如果 config 名或 split 名报错，去 HF 数据集页面确认。**只下载 content 子集，不下载 embeddings 子集。**

依次实现下面四个函数：
1. `dedup_by_page_chunk`：
   - 用 `pd.to_datetime(df.created_at, errors="coerce", utc=True)` 解析日期；
   - 按 `(doc_id, chunk_num, created_at)` 排序，日期为空的排在最前面；
   - 用 `drop_duplicates(["doc_id", "chunk_num"], keep="last")` 去重。
2. `strip_nav_boilerplate`：
   - 根据看到的 20 个开头写规则，删掉从 "Skip to main content" 到正文开始之前的部分；
   - 正文起点可以用标题文字定位，也可以用菜单末尾的固定词定位；
   - **文本不以导航栏开头时必须原样返回。**
3. `dedup_by_text`：
   - 先按 `doc_id, chunk_num` 排序，保证结果可复现；
   - 再用 `df.content.map(text_hash)` 计算哈希，`drop_duplicates` 去重。
4. `drop_short`：用 `df[df.content.str.len() >= min_chars]` 过滤。先看一下长度分布，再决定 `min_chars`，默认 200。

**完成标准**：
- 删掉 `tests/test_data.py` 里这几个函数对应的 `@todo`，`pytest` 通过；
- `python -m src.data.clean --input data/raw/content.parquet --output data/raw/clean.parquet` 能跑完，并打印每一步之后的行数。

### A2：`src/data/build_corpus.py`（前置：A1）
1. `load_raw`：如果 `data/raw/content.parquet` 已经存在，直接读取；不存在就下载并保存。
2. 先统计 URL 路径前两级的频次，找出 Policy Manual 中调整身份（Volume 7）和工作许可相关章节的 URL 模式，填进 `POLICY_MANUAL_PATTERNS`。
3. `filter_core`：`doc_id` 或 `title`（转小写）包含 `CORE_KEYWORDS` 中的任一词，或者匹配 `POLICY_MANUAL_PATTERNS`。
4. `filter_candidates`：用 `df.content.str.contains(CANDIDATE_PATTERN)` 过滤。
5. `print_stats`、`snapshot_range`：按 docstring 打印统计并返回 dict。

**完成标准**：
- 运行 `python -m src.data.build_corpus --scope core`，在群里贴出四组数字：
  - 原始行数；
  - 去重后的行数；
  - core 的页面数和块数；
  - candidate 的页面数和块数。
- 和组员商量决定 scope，目标是几千个块。core 太少就用 union，太多就收紧关键词。

### A3：交付 chunks.jsonl —— 交接点 ②（前置：A2）
1. 用确定的 scope 生成 `data/processed/chunks.jsonl` 和 `metadata.json`。
2. 运行 `shasum data/processed/chunks.jsonl`，把哈希值和行数（`wc -l`）发到群里。
3. 把这两个文件上传到共享网盘，例如 Google Drive 或 OneDrive。**不要提交进 git。**
4. B 和 C 下载后放到 `data/processed/`，用 `shasum` 核对哈希。核对一致后，在 `.env` 里设置 `CHUNKS_PATH=data/processed/chunks.jsonl`。

> 交付之后，原则上**不要再改 chunks.jsonl**。如果非改不可，要通知全组：B 需要重建索引，评估集的 gold_urls 也可能需要更新。

### A4：~~BM25 `src/retrieval/bm25.py`~~ 已移交 B
见第 3 节「bm25.py（原 A4）」。

### A5：Q&A 对齐检查 `check_qa_alignment.py`（前置：A3）
- 先打印数据集的字段和 3 条样例，再实现 `load_qa` 和 `alignment_report`。来源 URL 要先经过 `normalize_url` 再比对。
- **完成标准**：在群里汇报相关题数和 URL 能对上的数量。如果能对上的很少（预计如此），就按原计划用 LLM 出题；如果能对上一部分，可以挑一些人工审核后加进评估集。

### A6：出题、审核自己的评估题（前置：① ②）
见[第 5 节](#5-评估集标注全员)。

### A7：合并评估集 —— 交接点 ③（前置：三人的评估题都已提交）
```bash
git pull   # 先拿到三人各自 PR 进来的 eval_part_*.jsonl
python -m src.data.merge_eval merge --chunks data/processed/chunks.jsonl
```
- 如果报错，按提示找到对应的人修改，例如 qid 重复、gold_url 不在语料中、q_type 写错。
- 成功后会打印每种 q_type 的题数。确认 out_of_scope 题约 15 道，其余三类各有足够数量，然后提交 `data/eval/eval_set.jsonl`。

### A8：Streamlit `app/streamlit_app.py`（前置：无，可以先用假的 result）
- 实现 `render_answer`：
  - 显示答案（优先用 `verified_answer`）；
  - `abstained` 为真时，用 `st.warning(ABSTAIN_MESSAGE)`；
  - 来源用 `st.markdown(f"[{title}]({url})")` 显示，每个来源加一个 `st.expander` 展示原文；
  - 在侧边栏显示检索到的 chunk_id 和分数。
- 验证 verify 接入前，可以先把 `result` 写死成一个假的 dict，确认界面能正常显示。
- 运行：`streamlit run app/streamlit_app.py -- --chunks data/processed/chunks.jsonl`
- **完成标准**：四种检索方法都能切换，并且至少对一个正常题和一个 out_of_scope 题显示正确。

### A9：接入验证模块、准备演示（前置：C4、C6）
- 把 C 的 `verify.verify_answer` 接进界面，阈值从 `results/thresholds.json` 读取。
- 准备 3–5 个演示问题，要包括 exact、paraphrase 和 out_of_scope 题。记下每题的预期效果，确保演示时稳定。
- 演示用到的 LLM 回复都会被缓存，所以排练过的问题在现场不会因为限流而失败。

### A10：报告（前置：A3、A7）
你负责的部分（以及对应的幻灯片）：
- 引言：背景、研究问题、免责声明；
- 数据与预处理：数据来源、去重前后的数字、过滤规则、快照日期、评估集的构建方式和 q_type 分布；
- 系统概览：流程图。

---

## 3. 成员 B：BM25 + 稠密/混合检索 + 检索实验

B1–B4 都可以先用 `data/sample/` 开发，不用等别人；拿到真实数据（交接点 ②）后再切换。

### bm25.py（原 A4，已从 A 移交 B）：`src/retrieval/bm25.py`（前置：无，可以先用假数据）
- `tokenize`：先转小写，用正则把 `i485`、`i 485`、`i-485` 统一成 `i-485`（I-765 同理），然后用 `TOKEN_RE.findall`，再去掉停用词。停用词表可以写一个小的英文列表。
- `__init__`：对 `title + section + text` 分词，构建 `BM25Okapi(corpus, k1=k1, b=b)`。
- `search`：调用 `self._bm25.get_scores(tokenize(query))`，用 `numpy.argsort` 取 top-k，返回 `[(chunk_id, float(score))]`。
- **完成标准**：删掉 `test_bm25_on_sample` 和 `test_tokenize_keeps_form_numbers` 的 `@todo`，`pytest` 通过；`python -m src.retrieval.bm25 --query "work permit" --chunks data/processed/chunks.jsonl` 返回的结果看起来合理。

### B1：`src/retrieval/dense.py`（前置：无）
1. `build()`：
   - 如果 `cache_dir/meta.json` 存在，并且其中的 fingerprint 等于 `corpus_fingerprint(self.chunk_ids)`，就直接读取 `index.faiss`；
   - 否则：
     - 用 `SentenceTransformer(model_name, device="cpu")` 加载模型；
     - 用 `model.encode([chunk_to_passage(c) ...], batch_size=64, normalize_embeddings=True, show_progress_bar=True)` 编码；
     - 用 `faiss.IndexFlatIP(dim)` 建索引，再 `index.add(emb.astype("float32"))`；
     - 保存 `embeddings.npy`、`index.faiss`（用 `faiss.write_index`）和 `meta.json`。
2. `encode_query`：如果模型名里有 `bge`，在查询前加 `BGE_QUERY_PREFIX`；编码时同样设置 `normalize_embeddings=True`。
3. `search`：如果 `_index` 为空，先调用 `build()`；然后 `D, I = index.search(q[None, :], k)`，返回 `[(self.chunk_ids[i], float(d))]`。
- **完成标准**：删掉 `test_dense_on_sample` 的 `@todo`，`pytest -m slow` 通过；第二次运行不再重新编码，速度明显变快。

### B2：确认 hybrid 可用（前置：B1）
- `rrf_fuse` 和 `HybridRetriever` 已经实现。在样本数据上运行 `build_retriever("hybrid", chunks)`，确认结果合理即可。等 B 的 bm25.py 完成后才能跑完整的 hybrid，在那之前可以用 `FakeRetriever` 测试。

### B3：`src/eval/eval_retrieval.py`（前置：无）
1. `evaluate_retriever`：
   - 先运行一次预热查询；
   - 对每道题，用 `time.perf_counter()` 计时 `search(question, k)`；
   - 把 chunk_id 转成 url：`urls = [lookup[cid]["url"] for cid, _ in hits]`；
   - answerable 题计算 `recall_at_k` 和 `reciprocal_rank`；out_of_scope 题这两项记为 None，但要记录 `top1_score`，C 调阈值时要用。
2. `aggregate`：
   - 用 pandas 的 groupby 分别统计 `method` 和 `(method, q_type)`；
   - 指标包括 Recall@5、MRR、平均延迟、p95 延迟（`quantile(0.95)`）和题数 n。
3. `plot_results`：
   - 用 matplotlib 画分组柱状图：横轴是 q_type，每个方法一根柱子，Recall@5 和 MRR 各画一张；
   - 再画一张延迟柱状图；
   - 保存到 `results/figures/`。
4. `main`：按 docstring 把 CSV、JSONL 和 PNG 写进 `results/`，文件名带上 `--tag`。
- 先在样本数据上跑通（只用 bm25 或 dense）。
- **完成标准**：删掉 `test_evaluate_retriever_on_sample` 的 `@todo`，`pytest` 通过。

### B4：`src/retrieval/rerank.py`（前置：无）
- 懒加载 `CrossEncoder(model_name, device="cpu")`。
- 调用 `base.search(query, top_n)`，再调用 `model.predict([(query, texts[cid]) ...])`，按分数降序取前 k 个。
- 把平均每题的重排序耗时记下来，写报告时要用。

### B5：切换到真实数据（前置：②）
- 重建 dense 索引：`python -m src.retrieval.dense --chunks data/processed/chunks.jsonl --build`。在 CPU 上编码几千个块大约需要几分钟。
- bge-base 的编码比 bge-small 慢，大约慢 3 倍，可以同时提前建好：`python -m src.retrieval.dense --chunks data/processed/chunks.jsonl --model BAAI/bge-base-en-v1.5 --build`。

### B6：出题、审核自己的评估题（前置：① ②）
见[第 5 节](#5-评估集标注全员)。

### B7：正式检索实验 —— 交接点 ④（前置：③、bm25.py（B）、B1–B5）
```bash
python -m src.eval.eval_retrieval --methods bm25 dense hybrid hybrid_rerank --tag main
```
- 把整体结果表发到群里。
- 把 `results/retrieval_main_runs.jsonl` 提交并合并到 main，通知 C。C 调拒答阈值要用里面的 `top1_score`。

### B8：嵌入模型对比（前置：B7）
```bash
python -m src.eval.eval_retrieval --methods dense hybrid --model BAAI/bge-base-en-v1.5 --tag bge_base
```

### B9：分析（前置：B7、B8）
- 回答研究问题：哪种 q_type 上 dense 或 hybrid 比 BM25 好，好多少？
  - 预期 paraphrase 题上 dense 占优，exact 题上 BM25 不差。
- 用 `retrieval_main_runs.jsonl` 找出典型的失败例子，每种方法 2–3 个，写进报告。
- 准备报告用的图：Recall@5 和 MRR 按 q_type 分组的柱状图，以及延迟对比图。

### B10：报告（前置：B9）
你负责的部分（以及对应的幻灯片）：
- 检索方法：BM25 参数、嵌入模型、RRF 公式、重排序；
- 检索结果：表格、图、按 q_type 的分析、两个嵌入模型的对比、延迟的权衡。

---

## 4. 成员 C：生成 + 验证 + 回答实验

**C1 → C2 要最先做**：`make_eval_candidates.py` 是交接点 ①，三个人出题都要用。

### C1：测通 llm.py 和 cache.py（前置：无；代码已经写好）
```bash
python -m src.rag.llm --prompt "Say hi"                    # gemini
LLM_PROVIDER=groq python -m src.rag.llm --prompt "Say hi"  # groq
python -m src.rag.cache --stats                            # 确认缓存条目数增加
```
- 如果报模型不存在，查 Gemini 和 Groq 的官方文档，把当前免费可用的模型名更新到 `PROVIDERS`。
- 如果经常收到 429（限流），调大 `.env` 里的 `LLM_MIN_INTERVAL`。
- **不要改 `generate()` 的签名**，其他模块都依赖它。

### C2：`src/data/make_eval_candidates.py` —— 交接点 ①（前置：C1）
1. `build_prompt(chunk)`：
   - 给出 chunk 的 title、url 和 text；
   - 要求 LLM 输出一个 **JSON 数组**，exact、paraphrase、cross_form 各一题，每题包含 `q_type`、`question`、`reference_answer`（1–2 句）；
   - 写清楚 q_type 的定义（见本文第 5 节）；
   - 明确禁止出费用、处理时间、日期类问题；
   - 如果某个 chunk 不适合出 cross_form 题，允许省略这一题。
2. `parse_response(raw, chunk)`：
   - 用正则取出第一个 `[` 到最后一个 `]` 之间的内容，再 `json.loads`；
   - 解析失败时打印警告并返回 `[]`；
   - 每行补上 `gold_urls=[chunk["url"]]`、`answerable=True` 和 `source_chunk_id`。
3. 先对 3 个 chunk 用真实 API 试跑，检查生成的题目质量，再调 prompt。
- **完成标准**：删掉 `test_draft_questions_with_mock_llm` 的 `@todo`，`pytest` 通过；合并 PR，然后在群里通知"可以出题了"，并附上命令（见第 5 节）。

### C3：`src/rag/generate.py`（前置：无，用 mock LLM 即可）
1. `build_prompt(question, chunks)`：
   - 每个上下文块的格式是 `[chunk_id] title\ntext`；
   - 规则包括：只能根据上下文回答；每句话末尾用 `[chunk_id]` 标注来源；上下文不足时**只输出** `INSUFFICIENT_EVIDENCE`；不提供法律建议；回答简洁。
2. `parse_answer(raw, allowed_ids)`：
   - 用 `CITATION_RE.findall` 找出所有引用，只保留 `allowed_ids` 里的，按出现顺序去重；
   - 如果 raw 里包含 `INSUFFICIENT_MARKER`，则 `insufficient=True`；
   - 返回 `{"answer", "citations", "insufficient"}`。
- **完成标准**：删掉 `test_answer_with_mock_llm` 和 `test_parse_insufficient` 的 `@todo`，`pytest` 通过；对样本数据中的 1–2 道题用真实 API 运行 `python -m src.rag.generate`，检查输出是否合理。

### C4：`src/rag/verify.py`（前置：无）
1. `should_abstain`：`hits` 为空，或者 `hits[0][1] < threshold` 时返回 True。
2. `split_sentences`：
   - 用正则在句号、问号、感叹号之后、并且跟着的 `[...]` 引用之后断句；
   - 引用必须留在它所在的句子里；
   - 注意不要在 "e.g." 或 "U.S." 这类缩写处断开。
3. `entailment_scores`：
   - 懒加载 `CrossEncoder(DEFAULT_NLI_MODEL)`；
   - 调用 `predict([(premise, hypothesis) ...], apply_softmax=True)`；
   - 先确认标签顺序。这个模型通常是 contradiction / entailment / neutral，以模型卡为准；
   - 取 entailment 那一列。
4. `verify_answer`：
   - 先判断阈值，低于阈值就拒答，`abstain_reason="low_score"`；
   - 否则逐句处理：前提是这句话引用的 chunk 原文，如果这句没有引用，就用全部 top-5 chunk；
   - `entail >= entail_threshold` 的句子算 supported；
   - 只保留 supported 的句子作为 `verified_answer`；如果一句都没有，就拒答，`abstain_reason="no_supported_sentences"`。
5. `tune_threshold`：
   - 候选值取所有 top-1 分数；
   - 对每个候选值计算 balanced accuracy：answerable 题判为"回答"算正确，out_of_scope 题判为"拒答"算正确；
   - 取 balanced accuracy 最高的候选值。
- **完成标准**：删掉相关测试的 `@todo`，`pytest` 和 `pytest -m slow` 都通过。

### C5：出题、审核自己的评估题（前置：① ②）
见[第 5 节](#5-评估集标注全员)。

### C6：调拒答阈值（前置：③、④）
- 用 B 输出的 `results/retrieval_main_runs.jsonl` 里的 `top1_score`，只取 dev 划分（`int(sha1(qid),16) % 10 < 3`）上的题；
- 每种检索器各调一个阈值，保存到 `results/thresholds.json`，格式为 `{"bm25": x, "dense": y, ...}`。

### C7：`src/eval/eval_answers.py` 和完整回答实验（前置：C3、C4、C6）
1. 实现 `citation_accuracy`、`faithfulness` 和 `abstention_rates`，删掉对应测试的 `@todo`。
2. `main` 的流程：
   - 对每道题调用 `generate.answer`，得到 no_verify 条件下的结果；
   - 再调用 `verify.verify_answer`，得到 verify 条件下的结果；
   - 计算指标，按 q_type 分组；
   - 只在 test 划分（非 dev 划分）上报告。
3. 先用 `--limit 5` 试跑，确认缓存生效：第二次运行应该很快，并且不产生新的 API 调用。然后再跑全量。
   约 90 道题 × 每种检索器 1 次调用。如果额度紧张，**只对 hybrid（或者 hybrid 和 bm25）跑完整的 RAG 评估**。
4. 可选：加 `--judge`，用 LLM-as-judge 给 faithfulness 打 1–5 分，作为 NLI 结果的补充。

### C8：分析（前置：C7）
- 对比有和没有验证模块时的三项指标：faithfulness 是否提高、out_of_scope 题的拒答率是否提高、answerable 题是否被过度拒答。
- 按类别整理错误案例：幻觉、引用错误、过度拒答、漏拒答，每类 1–2 个。

### C9：报告（前置：C8）
你负责的部分（以及对应的幻灯片）：
- RAG 设计：prompt 和引用格式；
- 验证模块：阈值和 NLI；
- 回答质量结果和错误分析。

---

## 5. 评估集标注（全员）

**目标**：每人约 25 道题，覆盖 exact、paraphrase、cross_form 三类；另外每人约 5 道 out_of_scope 题。三人都提交后 A 才能合并（交接点 ③），所以**出题是全员的优先任务**。

### 步骤
1. **生成候选题**（交接点 ① 和 ② 都完成之后）。三人用同一个 seed、不同的 offset，这样抽到的 chunk 不会重复：
   ```bash
   python -m src.data.make_eval_candidates --chunks data/processed/chunks.jsonl --name A --n 15 --offset 0
   python -m src.data.make_eval_candidates --chunks data/processed/chunks.jsonl --name B --n 15 --offset 15
   python -m src.data.make_eval_candidates --chunks data/processed/chunks.jsonl --name C --n 15 --offset 30
   ```
   15 个 chunk 大约能生成 40 道草稿题，审核后保留约 25 道。如果题不够，就扩大 `--n`，并把 offset 往后挪，不要和别人重叠。
2. **审核**：用 Excel 或 Google Sheets 打开 `data/eval/candidates_<名字>.csv`，逐行处理：
   - 要保留的题，`keep` 填 `y`；不要的填 `n`。
   - 如果问题措辞不好，直接改 `question`。
   - `reference_answer` 要能从 gold 页面里找到依据，写 1–2 句。
   - 如果别的页面也能回答这道题，把那个 URL 用 `|` 追加到 `gold_urls` 里。
   - 如果 `q_type` 标错了，改成正确的类别。
3. **手写 out_of_scope 题**：在 CSV 末尾加约 5 行，`q_type=out_of_scope`，`gold_urls` 留空，`answerable=False`，`keep=y`，qid 接着往下编号，例如 `A-041`。
4. **转换并提交**：
   ```bash
   python -m src.data.merge_eval convert --csv data/eval/candidates_A.csv --name A
   git add data/eval/eval_part_A.jsonl data/eval/candidates_A.csv
   git commit -m "Add eval part A" && git push       # 然后开 PR
   ```
   如果 convert 报错，按提示修改 CSV 后重新运行。

### q_type 定义（审核标准）
| q_type | 定义 | 例子 |
|---|---|---|
| exact | 直接用表格编号或页面原文的说法 | "What is Form I-765 used for?" |
| paraphrase | 意思相同，但**不出现表格编号**，也不用页面原文的措辞 | "How can I get permission to work while waiting for my green card?" |
| cross_form | 需要同时涉及 I-485 和 I-765 的信息 | "Can I file for a work permit together with my adjustment application?" |
| out_of_scope | 语料无法回答，或者不应该回答 | 求法律建议（"Should I appeal my denial?"）、其他表格（N-400、护照）、具体费用或处理时间、新闻政策变化 |

### 审核时排除的题
- 涉及时效性信息的题：费用金额、处理时间、具体日期、"最新"政策。
- 只看 chunk 原文也答不出来的题。
- 是非题，并且答案就在题面里。
- 题目里直接出现 chunk 原文的长句，例如复制了 10 个以上连续单词。这会让 BM25 占便宜。
- 和别人重复、或者高度相似的题。

---

## 6. 报告与幻灯片（全员）

| 部分 | 负责人 | 内容要点 |
|---|---|---|
| 摘要 | 全员（A 起草） | 写完正文后再写，3–5 句 |
| 引言 | A | 背景、研究问题、三个组件、免责声明 |
| 数据与预处理 | A | 数据来源、数据问题及处理方式、去重前后的数字、过滤规则、快照日期、评估集的构建方式和分布 |
| 系统概览 | A | 流程图、技术栈、CPU 和免费 API 的约束 |
| 检索方法与结果 | B | BM25、dense、RRF、rerank；Recall@5、MRR、延迟的表格和图；按 q_type 分析；嵌入模型对比 |
| RAG 与验证 | C | prompt、引用格式、阈值拒答、NLI 校验 |
| 回答质量结果 | C | 有和没有验证模块的对比、错误分析 |
| 结论与局限 | 全员（所有实验完成后一起写） | 数据快照的时效性、评估集规模、只评估了页面级相关性、LLM-as-judge 的偏差 |

- 幻灯片：每人做自己部分对应的页面，各部分做完后合并成一份，最后一起排练并计时。
- 所有数字都从 `results/` 下的 CSV 里取，不要手抄，保证报告和结果一致。

---

## 7. 常见问题

| 问题 | 解决办法 |
|---|---|
| `pytest` 出现 failed | 看报错信息。如果是你没改过的模块出错，先运行 `git pull` 同步 main；还不行就发到群里 |
| `ModuleNotFoundError: src` | 要在仓库根目录用 `python -m src.xxx` 运行，不要用 `python src/xxx.py` |
| 忘记激活 venv | 运行 `source .venv/bin/activate`。终端提示符前面出现 `(.venv)` 就说明已激活 |
| API 返回 429 | 会自动重试。如果还是频繁出现，调大 `LLM_MIN_INTERVAL`，或者切换到 `LLM_PROVIDER=groq` |
| 免费额度用完 | 切换到另一个提供方，或者等第二天额度重置。已经缓存的结果不会重新调用 |
| 改了 prompt 之后结果没变 | 不会出现这种情况：缓存的 key 包含 prompt，改了 prompt 就会重新调用。如果确实要清空缓存，运行 `python -m src.rag.cache --clear` |
| dense 索引和 chunks 对不上 | fingerprint 不一致时会自动重建。也可以手动删除 `data/processed/index/` |
| 不小心提交了 `.env` | **马上去 Gemini 或 Groq 后台删除这个 key 并重新生成**，然后在群里说一声。光删提交是不够的，因为仓库是公开的 |
| 要改数据格式约定 | 先在群里说明，得到同意后再改，见 CLAUDE.md |
