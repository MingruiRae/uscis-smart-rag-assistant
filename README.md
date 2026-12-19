# USCIS Smart RAG Assistant（I-485 / I-765）

Northeastern CS 5100 课程项目。系统针对 USCIS 表格 I-485 和 I-765 回答问题，并标注引用来源。我们要比较三种检索方式对检索准确率和回答可靠性的影响：BM25、稠密检索（dense）和混合检索（RRF）。

> ⚠️ 本系统只提供一般信息，**不提供法律建议**。数据快照约为 2025 年 5–6 月。

项目背景、约束和数据格式约定都写在 [CLAUDE.md](CLAUDE.md)，分工和任务顺序见 [TASKS.md](TASKS.md)，每一步具体怎么做见 [GUIDE.md](GUIDE.md)。

---

## 1. 环境配置

要求：Python **3.11**，只用 CPU。

```bash
git clone <仓库地址> && cd <仓库目录>

# macOS（Homebrew）: brew install python@3.11
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env                 # 然后填入自己的 API key（见第 3 节）
pytest                               # 应显示 "91 passed, 3 deselected"，没有 failed（macOS 上见下方已知问题）
```

- 测试只用 `data/sample/` 的假数据，所有 LLM 调用都被 mock 掉，不消耗 API 额度。
- 默认的 `pytest` 会跳过 3 个 slow 测试（`test_dense_on_sample`、`test_rerank_on_sample`、`test_nli_entailment`），它们需要下载 HF 模型（dense、rerank、NLI），要用 `pytest -m slow` 单独运行，第一次运行会下载几百 MB。
- 已知问题：`tests/test_app.py::test_streamlit_ui_fake_mode` 在部分 macOS 环境下会触发 Segmentation fault（崩在 streamlit 测试运行器内部），导致整个 pytest 进程退出、看不到汇总。遇到这种情况，可以先跳过它运行其余测试：
  ```bash
  pytest --deselect tests/test_app.py::test_streamlit_ui_fake_mode   # 应显示 "90 passed, 4 deselected"
  ```

## 2. Data

真实语料体积较大，不放进 git，存放在 Google Drive：

| 文件 | 下载链接 |
|---|---|
| `chunks.jsonl` | https://drive.google.com/file/d/1r1XdGKeJALSURp1C-ADxYkPGh5GilMfc/view?usp=drive_link |
| `metadata.json` | https://drive.google.com/file/d/1yTb2hz_x69xp_ecK8DP_Voh_9U8bvBQ6/view?usp=drive_link |
| `SHA256SUMS.txt` | https://drive.google.com/file/d/11GjK-DLZ6KdecykbpHh4CZw8Sc9h115T/view?usp=drive_link |

下载后把三个文件都放到 `data/processed/`，然后校验：

```bash
cd data/processed && shasum -a 256 -c SHA256SUMS.txt    # Linux: sha256sum -c SHA256SUMS.txt
# 应输出：chunks.jsonl: OK / metadata.json: OK
```

- `chunks.jsonl` 共 2,408 个 chunk，来自 325 个页面；`metadata.json` 记录了数据快照的日期范围（2025-05-22 至 2025-06-04）和各类统计。
- 也可以用 `python -m src.data.build_corpus --scope core` 从 HF 原始数据重新构建（见第 5 节）。
- 评估集 `data/eval/eval_set.jsonl` 已纳入 git，无需下载。
- 稠密检索的 FAISS 索引第一次运行时会自动构建，保存在 `data/processed/index/`。

## 3. 申请 API key

最终实验使用 Google Gemini（见第 4 节）。

| 提供方 | 申请地址 | `.env` 设置 |
|---|---|---|
| Google Gemini | https://aistudio.google.com/apikey（Google 账号登录 → Create API key） | `LLM_PROVIDER=gemini`，`GEMINI_API_KEY=...` |

- **最终实验使用的是 Gemini 付费层。** 免费层每天的请求数不够跑完全部实验：回答评估需要约 236 次生成调用（59 道测试题 × 4 个 retriever），加上 `--judge` 的评分调用。免费层只适合跑单题或 `--limit` 小规模测试。已缓存的调用不会重复计费。
- 默认模型见 [src/rag/llm.py](src/rag/llm.py) 里的 `PROVIDERS`。如果要换模型，设置 `LLM_MODEL`，但这样结果就不再和 `results/` 中的一致。模型名和限额可能变化，用之前先到官网确认。
- 遇到限流时会自动退避重试，次数由 `LLM_MAX_RETRIES` 控制。`LLM_MIN_INTERVAL` 设置两次调用之间至少间隔几秒，建议设为 4 左右。
- 所有回复都缓存在 `.cache/llm/`（已加入 gitignore），重复运行同一个 prompt 不会再调用 API。查看缓存：`python -m src.rag.cache --stats`。
- 验证 key 是否可用：`python -m src.rag.llm --prompt "Say hi in one word."`
- **永远不要把 `.env` 或 key 提交到 git**，也不要贴到聊天群里。

## 4. Final experiment configuration

`results/` 中最终实验（`answers_main_*`、`retrieval_main_*`）使用的配置如下：

| 组件 | 设置 |
|---|---|
| LLM（回答生成） | Google Gemini，模型 `gemini-3.8-flash`，`temperature=0`，`max_tokens=2048` |
| LLM-as-judge | 与回答生成使用同一模型和参数（`gemini-3.8-flash`，`temperature=0`，`max_tokens=2048`） |
| 稠密检索 embedding | `BAAI/bge-small-en-v1.5`（384 维，FAISS 内积 + 归一化向量） |
| 混合检索 | BM25 + dense，RRF 融合，`rrf_k=60` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2`，对 hybrid 的前 20 条重新排序 |
| NLI 验证 | `cross-encoder/nli-deberta-v3-small`，`P(entail) ≥ 0.5` 的句子保留 |
| 拒答阈值 | 每个 retriever 一个，在 dev split 上调出，读取自 `results/thresholds.json` |
| 其他 | top-k = 5，`--split test`（59 题），`--seed 42` |

复现时 `.env` 需要这样设置：

```bash
LLM_PROVIDER=gemini
GEMINI_API_KEY=<你的 key>        # 或者设置 LLM_API_KEY
# 不要设置 LLM_MODEL，这样会使用 src/rag/llm.py 中 PROVIDERS 的默认模型 gemini-3.8-flash
```

- 所有 LLM 调用都缓存在 `.cache/llm/`，缓存键包含 provider、model、temperature、max_tokens 和 prompt。换了模型或参数会重新调用 API，结果也会不同。
- 从这一版起，`eval_answers` 写出的 `answers_<tag>_<retriever>_config.json` 会额外记录 `llm_provider`、`llm_model`、`temperature`、`max_tokens`。`results/` 里已有的 config 文件是在这之前生成的，没有这些字段。

## 5. 各模块如何运行

所有命令都在仓库根目录执行。每个脚本都支持 `--help`。不加 `--chunks` / `--eval` 时默认读取 `data/sample/` 的假数据；下面复现最终实验的命令都显式指向 `data/processed/` 和 `data/eval/` 下的真实数据。

| 步骤 | 负责人 | 命令 |
|---|---|---|
| 构建语料 | A | `python -m src.data.build_corpus --scope core` → `data/processed/chunks.jsonl` + `metadata.json` |
| Q&A 对齐检查 | A | `python -m src.data.check_qa_alignment --chunks data/processed/chunks.jsonl` |
| 生成候选题 | C（三人都用） | `python -m src.data.make_eval_candidates --chunks data/processed/chunks.jsonl --name A --n 15 --offset 0` |
| 合并候选题 | 各自 | `python -m src.data.combine_candidates --chunks data/processed/chunks.jsonl --name A --external data/eval/candidates_A_external.csv --llm data/eval/candidates_A_llm.csv --oos data/eval/oos_A.tsv`（外部题 + LLM 题去重 + 手写 out_of_scope，生成 `candidates_A.csv` 和 `review_A.md`；LLM 题请用 `--out` 另存，避免覆盖） |
| CSV → 评估题 | 各自 | `python -m src.data.merge_eval convert --csv data/eval/candidates_A.csv --name A` |
| 合并评估集 | A | `python -m src.data.merge_eval merge --chunks data/processed/chunks.jsonl` |
| BM25 查询 | B | `python -m src.retrieval.bm25 --chunks data/processed/chunks.jsonl --query "work permit" --k 5` |
| 稠密索引 | B | `python -m src.retrieval.dense --chunks data/processed/chunks.jsonl --build` |
| 检索评估 | B | `python -m src.eval.eval_retrieval --methods bm25 dense hybrid hybrid_rerank --chunks data/processed/chunks.jsonl --eval data/eval/eval_set.jsonl --tag main` |
| 单题 RAG | C | `python -m src.rag.generate --chunks data/processed/chunks.jsonl --retriever hybrid --question "What is Form I-765?"` |
| 调拒答阈值 | C | `python -m src.rag.verify --tune --retrievers bm25 dense hybrid hybrid_rerank --chunks data/processed/chunks.jsonl --eval data/eval/eval_set.jsonl`（写入 `results/thresholds.json`；也可以用 `--runs results/retrieval_main_runs.jsonl` 复用检索评估的结果，不必重新检索） |
| 回答评估 | C | `python -m src.eval.eval_answers --retriever hybrid --chunks data/processed/chunks.jsonl --eval data/eval/eval_set.jsonl --split test --judge --tag main`（四个 retriever 各跑一次：`bm25`、`dense`、`hybrid`、`hybrid_rerank`） |
| 演示 | A | `streamlit run app/streamlit_app.py -- --chunks data/processed/chunks.jsonl` |

切换到真实数据有两种方法：
- 每条命令加 `--chunks data/processed/chunks.jsonl --eval data/eval/eval_set.jsonl`；
- 或者在 `.env` 里设置 `CHUNKS_PATH` 和 `EVAL_PATH`。

所有实验输出都保存在 `results/`，图表在 `results/figures/`。

## 6. Git 协作流程

1. **每人一个分支**：`a-data`、`b-retrieval`、`c-rag`，或者按功能命名，例如 `b/bm25`。
2. **每次开工前先同步 main**：
   ```bash
   git checkout main && git pull
   git checkout <我的分支> && git merge main     # 或 git rebase main
   ```
3. **小步提交**：每完成一个函数（连同它的测试）就提交一次，提交信息写清楚做了什么。
4. **每次收工前 push**：`git push -u origin <我的分支>`
5. **用 PR 合并到 main**：在 GitHub 上开 Pull Request，先确认 `pytest` 全部通过（没有 failed），再请另一位组员看一眼后合并。不要直接往 main 推送。
6. **改数据格式约定**（CLAUDE.md 里的那一节）之前，必须先在群里通知全组。约定、`src/common/schema.py`、`data/sample/` 和测试要在同一个 PR 里一起改。
7. **不要提交**：`.env`、`data/raw/`、`data/processed/`、`.cache/`、模型文件。这些已经在 `.gitignore` 中。

## 7. 目录结构

```
src/common/     共享工具：jsonl 读写、数据格式校验、URL 规范化、固定种子
src/data/       清洗、构建语料、评估集生成与合并
src/retrieval/  BM25 / dense / hybrid(RRF) / rerank，统一用 build_retriever() 构建
src/rag/        llm.py（唯一的 LLM 入口）、cache.py、generate.py、verify.py
src/eval/       检索评估、回答评估
app/            Streamlit 演示
data/sample/    5 行假数据（开发和测试用）
data/eval/      评估题（纳入版本控制）
results/        实验结果
tests/          pytest
```
