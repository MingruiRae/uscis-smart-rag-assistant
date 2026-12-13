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

cp .env.example .env                 # 然后填入自己的 API key（见第 2 节）
pytest                               # 应显示 "27 passed, 17 xfailed" 左右，没有 failed
```

- 测试只用 `data/sample/` 的假数据，所有 LLM 调用都被 mock 掉，不消耗 API 额度。
- `xfailed` 表示还没实现的占位函数。谁实现了哪个函数，就删掉对应测试上的 `@todo(...)`。
- `pytest -m slow` 会运行需要下载 HF 模型的测试（dense、rerank、NLI），第一次运行会下载几百 MB。

## 2. 申请免费 API key

至少申请一个，最好两个都申请，这样一个被限流时可以切换到另一个。

| 提供方 | 申请地址 | `.env` 设置 |
|---|---|---|
| Google Gemini | https://aistudio.google.com/apikey（Google 账号登录 → Create API key） | `LLM_PROVIDER=gemini`，`GEMINI_API_KEY=...` |
| Groq | https://console.groq.com/keys（注册 → Create API Key） | `LLM_PROVIDER=groq`，`GROQ_API_KEY=...` |

- 切换提供方只需改 `LLM_PROVIDER`。如果要换模型，设置 `LLM_MODEL`。默认模型见 [src/rag/llm.py](src/rag/llm.py) 里的 `PROVIDERS`。免费层的模型名和限额会变，用之前先到官网确认。
- 遇到限流时会自动退避重试，次数由 `LLM_MAX_RETRIES` 控制。`LLM_MIN_INTERVAL` 设置两次调用之间至少间隔几秒，建议设为 4 左右。
- 所有回复都缓存在 `.cache/llm/`（已加入 gitignore），重复运行同一个 prompt 不会再调用 API。查看缓存：`python -m src.rag.cache --stats`。
- 验证 key 是否可用：`python -m src.rag.llm --prompt "Say hi in one word."`
- **永远不要把 `.env` 或 key 提交到 git**，也不要贴到聊天群里。

## 3. 各模块如何运行

所有命令都在仓库根目录执行。每个脚本都支持 `--help`。在拿到真实数据（交接点 ②）之前，默认读取 `data/sample/`。

| 步骤 | 负责人 | 命令 |
|---|---|---|
| 构建语料 | A | `python -m src.data.build_corpus --scope core` → `data/processed/chunks.jsonl` + `metadata.json` |
| Q&A 对齐检查 | A | `python -m src.data.check_qa_alignment --chunks data/processed/chunks.jsonl` |
| 生成候选题 | C（三人都用） | `python -m src.data.make_eval_candidates --chunks data/processed/chunks.jsonl --name A --n 15 --offset 0` |
| 合并候选题 | 各自 | `python -m src.data.combine_candidates --chunks data/processed/chunks.jsonl --name A --external data/eval/candidates_A_external.csv --llm data/eval/candidates_A_llm.csv --oos data/eval/oos_A.tsv`（外部题 + LLM 题去重 + 手写 out_of_scope，生成 `candidates_A.csv` 和 `review_A.md`；LLM 题请用 `--out` 另存，避免覆盖） |
| CSV → 评估题 | 各自 | `python -m src.data.merge_eval convert --csv data/eval/candidates_A.csv --name A` |
| 合并评估集 | A | `python -m src.data.merge_eval merge --chunks data/processed/chunks.jsonl` |
| BM25 查询 | B | `python -m src.retrieval.bm25 --query "work permit" --k 5` |
| 稠密索引 | B | `python -m src.retrieval.dense --chunks data/processed/chunks.jsonl --build` |
| 检索评估 | B | `python -m src.eval.eval_retrieval --methods bm25 dense hybrid hybrid_rerank --tag main` |
| 单题 RAG | C | `python -m src.rag.generate --retriever hybrid --question "What is Form I-765?"` |
| 调拒答阈值 | C | `python -m src.rag.verify --tune --retriever hybrid` |
| 回答评估 | C | `python -m src.eval.eval_answers --retriever hybrid --tag main` |
| 演示 | A | `streamlit run app/streamlit_app.py -- --chunks data/processed/chunks.jsonl` |

切换到真实数据有两种方法：
- 每条命令加 `--chunks data/processed/chunks.jsonl --eval data/eval/eval_set.jsonl`；
- 或者在 `.env` 里设置 `CHUNKS_PATH` 和 `EVAL_PATH`。

所有实验输出都保存在 `results/`，图表在 `results/figures/`。

## 4. Git 协作流程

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

## 5. 目录结构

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
