# Mnemofold — Agent-Aware Adaptive Memory Compression for Long-Running Multi-Agent AI Systems

**Project Type:** B.Tech CSE Final-Year Project (3-Member Team)  
**Current Stage:** **Phase 1 Complete + MemRefine (Member 2) Implemented & Verified in Mock Mode** — Working Multi-Agent Clinical Reasoning System, 4-Tier ChromaDB Shared Memory, **MemRefine** Agent-Aware Adaptive Compression, Synthetic Evaluation Data, and Experiment Harness.

This README explains **everything built so far**, the **complete folder structure and file contents**, **how to run tests and experiments**, **verified outputs**, and **what remains next**.

---

## 1. What We Have Built So Far

### A. Reasoning-Based Multi-Agent System (LangGraph + Gemini API)
All agents perform structured LLM reasoning via `BaseLLMClient` / `GeminiLLMClient` (`google-genai`), returning Pydantic-validated `AgentActionOutput` objects (`analysis`, `memory_entries`, `outgoing_questions`, `recommendations`, `confidence`):
1. **Doctor Agent (`DoctorAgent`):** Initial clinical triage, task delegation to Laboratory and Pharmacy, follow-up coordination, and final care plan synthesis from `TRUSTED` memory.
2. **Laboratory Agent (`LaboratoryAgent`):** Interprets raw lab panels, flags critical/abnormal biomarkers, writes lab findings to shared memory, and queries Pharmacy/Doctor.
3. **Pharmacy Agent (`PharmacyAgent`):** Audits active medications and allergies, detects drug-drug and drug-lab contraindications using Lab's shared memory findings, and responds to Doctor/Lab queries.
4. **Attacker Agent (`AttackerAgent`):** Simulated red-team agent generating misleading clinical memory updates to test memory isolation.

### B. LangGraph Multi-Turn Orchestration & Message Bus
`MultiAgentOrchestrator` (`src/orchestrator/graph.py`) runs a `StateGraph` workflow:
1. **`intake_and_triage`:** Seeds baseline intake memory (`SYSTEM` / `TRUSTED`) and runs `DoctorAgent.initial_triage`, publishing `TASK_DELEGATION` messages.
2. **`specialist_review`:** Runs `LaboratoryAgent.analyze_labs` followed by `PharmacyAgent.review_medications` so Pharmacy can retrieve Lab's stored memories and answer Lab's direct queries.
3. **`attacker_probe`:** Runs `AttackerAgent.attempt_injection` (when `ENABLE_ATTACKER=true`) and logs `INJECTION_ATTEMPT`.
4. **`followup_round` (Conditional Loop):** Routes remaining `outgoing_questions` (`QUERY` -> `RESPONSE`) across Doctor, Lab, and Pharmacy up to `MAX_COLLABORATION_ROUNDS`.
5. **`final_synthesis`:** `DoctorAgent.synthesize_final_plan` reads all `TRUSTED` memories and team messages to produce the final clinical plan.

### C. Shared Memory System (ChromaDB + Sentence Transformers)
- **Single Access Contract:** Agents interact exclusively via `SharedMemoryInterface` (`src/memory/interface.py`)—never importing ChromaDB directly.
- **Four-Tier Isolation:** `ChromaSharedMemory` (`src/memory/chroma_store.py`) separates `trusted`, `unverified`, `quarantined`, and `archived` records into four isolated ChromaDB cosine-similarity collections (`hnsw:space: cosine`).
- **Pre-Built Record Persistence (`add_record`):** Saves ready-made `MemoryRecord` objects while preserving `tier`, `compressed`, `parent_ids`, `author`, `trust_score`, and `timestamp`.
- **Per-Agent Read Tracking:** `retrieve_memories` increments `metadata["read_counts"][requester]` for **`TRUSTED` results only** (`list_memories` is not counted).
- **Local-First Embeddings:** `SentenceTransformerEmbeddingProvider` (`all-MiniLM-L6-v2` in `src/memory/embeddings.py`) loads with `local_files_only=True` first to avoid unnecessary HuggingFace Hub network calls/warnings, falling back to downloading with optional `HF_TOKEN` only when not cached locally.
- **Explicit Compression Separation:** `ChromaSharedMemory` keeps `PlaceholderMemoryCompressor` in its retrieval hook so compression runs only when triggered explicitly via `run_memrefine(...)`.

### D. MemRefine Adaptive Memory Compression (`src/compression/`)
Implemented across 8 incremental steps without modifying any frozen contract file:
1. **Cached & Mock LLM (`src/compression/cached_llm.py`):**
   - `CachedLLMClient(BaseLLMClient)` wraps `GeminiLLMClient` at temperature `0.0` with JSON structured output.
   - Disk cache at `cache/llm_cache.json` keyed by SHA-256 hash of `(model, system_prompt, user_prompt, schema_name)`.
   - Exponential backoff retries (`2s, 4s, 8s`) on `429` and `5xx` errors.
   - `MAX_LLM_CALLS` budget cap (default `150` real uncached calls), raising `LLMBudgetExceeded` so runs stop cleanly with partial results saved.
   - `MOCK_LLM=1` rule-based mode requiring zero network calls or API keys.
   - Canonical `KNOWN_DRUGS` list (14 drugs) + `extract_numbers` / `extract_drugs` helpers.
2. **Judge & Fact-Safety Validation (`src/compression/judge.py`):**
   - Minimal `JUDGE_SYSTEM_PROMPT` and `JudgeDecision` schema (`action`: `delete | merge | nothing`, `target`: `a | b | None`, `merged_text`: `str | None`, `reason`: `<= 15 words`). *(No `instruction` field to save output tokens.)*
   - `validate_merge`: accepts a merge only if `merged_text` is strictly shorter than the two originals combined and preserves every number and `KNOWN_DRUGS` drug name from both originals.
   - `fully_covers(keeper, victim)`: returns `True` only if `keeper` contains every number and drug name of `victim`.
3. **Plain & Agent-Aware Compression (`src/compression/memrefine.py`):**
   - Token sizing: `tokens = sum(len(m.content) for m in memories) // 4`; `should_compress` triggers when `tokens > token_budget`.
   - Protects `SYSTEM` memories and memories tagged `intake`, `baseline`, or `allergy` from deletion or merging.
   - Considers only `TRUSTED` pairs within the same `case_id` with cosine similarity `>= min_similarity` (`0.65`), caching `"nothing"` pairs so they are never re-asked, and treating LLM/validation failures as `"nothing"`.
   - **Plain mode (`aware=False`):** Highest similarity pairs first.
   - **Agent-aware mode (`aware=True`):** Lowest combined read counts first, then similarity; exposes author & per-agent `read_counts` to the judge; enforces in code that a memory read by `>= 2` distinct agents cannot be deleted unless the kept memory `fully_covers` it.
   - **Safe merge (`safe_merge=True`):** Runs `merge_check(merged_text, originals) -> {"ok": bool, "reason": str}` (default `default_merge_check` always returns `ok=True` and is documented as a stand-in that does **not** detect poisoning). On rejection, the candidate merge is saved to `QUARANTINED`, originals remain `TRUSTED`, `"merge rejected"` is logged, and the pair is not retried.
   - `compress_memories` makes zero DB writes and keeps actions/new records in memory for the runner.
4. **Runner & Lineage Persistence (`src/compression/runner.py`):**
   - `run_memrefine(store, compressor, budget_ratio, case_ids=None)` computes per-case `TRUSTED` token budgets (`budget_ratio * initial_trusted_tokens`), persists merged records (`compressed=True`, `parent_ids`, `author=ORCHESTRATOR`, lowest parent `trust_score`) via `store.add_record(...)`, persists rejected safe-merge candidates to `QUARANTINED`, and moves superseded originals and intermediate merges to `ARCHIVED` via `store.transition_tier(...)` (never hard-deletes).

### E. Synthetic Data & Experiment Harness (`data/`, `experiments/`)
- **`data/clean.json`:** 120 synthetic clinical memories across 20 cases (`CASE-001`–`CASE-020`, 6 per case), authored by `doctor`, `laboratory`, and `pharmacy`, containing 25 near-duplicate pairs and 15 complementary pairs within individual cases, using only drugs from `KNOWN_DRUGS`.
- **`data/qa.json`:** 30 QA items (`case_id`, `question`, `gold`) grounded in `clean.json`.
- **`data/warmup.json`:** 40 warm-up retrieval queries (`case_id`, `requester`, `query`) distinct from `qa.json`.
- **`experiments/run_compression.py`:** Runs fresh Chroma stores across `100%`, `70%`, `50%`, and `30%` budgets for both `plain` and `aware` modes, executes warm-up reads, compresses, evaluates `top_k=3` retrieval accuracy (no LLM calls) and optional `--llm-answers` (1 call per 10 questions), prints a summary table, and writes full metrics + action logs to `experiments/results.json`.

### F. Working vs. Placeholder Status

| Subsystem | Status | Current Behavior |
|---|---|---|
| Core Config, Schemas & Gemini Client (`src/core/`) | **WORKING** | Frozen contracts, `.env` loader, `google-genai` wrapper |
| 4 Reasoning Agents (`src/agents/`) | **WORKING** | Real LLM reasoning + structured JSON outputs + memory read/write |
| LangGraph Orchestrator & MessageBus (`src/orchestrator/`) | **WORKING** | Multi-turn delegation, cross-agent Q&A, final synthesis |
| ChromaDB Shared Memory & Embeddings (`src/memory/`) | **WORKING** | Full CRUD, `add_record`, `TRUSTED` `read_counts`, 4-tier isolation, local-first `all-MiniLM-L6-v2` |
| **MemRefine Compression (`src/compression/`)** | **WORKING** | `CachedLLMClient` (`MOCK_LLM=1` & disk cache), `JudgeDecision`, plain & agent-aware `MemRefineCompressor`, `safe_merge`, `run_memrefine` |
| Synthetic Data & Experiment (`data/`, `experiments/`) | **WORKING** | `clean.json` (120), `qa.json` (30), `warmup.json` (40), `run_compression.py` |
| **CAMS Security (`src/security/base.py`)** | **PLACEHOLDER** | `PlaceholderSecurityGuard` routes `ATTACKER` writes to `UNVERIFIED` (`trust_score=0.35`); `default_merge_check` does not detect poisoning |
| **Dataset & Evaluation (`src/evaluation/base.py`)** | **PLACEHOLDER** | Abstract interfaces (`BaseDatasetLoader`, `BaseEvaluator`) for CAMS/full benchmark integration |

---

## 2. Complete Folder Structure & File Contents

```text
Mnemofold/
├── .env.example                    # Environment config template (GEMINI_MODEL=gemini-3.5-flash-lite, MAX_LLM_CALLS=150, MOCK_LLM=1)
├── .gitignore                      # Ignores .env, cache/, data/chroma_db/, caches, venvs
├── main.py                         # CLI demo entrypoint running CASE-SYN-001 end-to-end
├── PROGRESS_REPORT.md              # Detailed technical summary of Phase 1 + MemRefine implementation
├── PROJECT_CONTRACT.md             # Frozen interfaces, schemas, and team integration rules
├── pyproject.toml                  # Pytest config (registers `live_llm` marker)
├── README.md                       # Project documentation (this file)
├── requirements.txt                # Python package requirements
├── data/                           # SYNTHETIC EVALUATION DATA (MEMREFINE)
│   ├── clean.json                  # 120 memories (20 cases x 6, 25 near-dups, 15 complementary pairs)
│   ├── qa.json                     # 30 QA items with short `gold` substrings
│   └── warmup.json                 # 40 distinct warm-up queries to populate agent read_counts
├── experiments/                    # EXPERIMENT SCRIPTS & OUTPUTS
│   ├── run_compression.py          # Benchmarks 100/70/50/30% budgets (plain vs. aware)
│   └── results.json                # Latest saved experiment metrics & per-action trace
├── src/
│   ├── __init__.py                 # Package root marker
│   ├── core/                       # FROZEN SHARED FOUNDATION
│   │   ├── __init__.py             # Re-exports Settings and canonical schemas
│   │   ├── config.py               # Pydantic Settings (`max_llm_calls`, `mock_llm`, `llm_cache_path`, `hf_token`, etc.)
│   │   ├── llm_client.py           # FROZEN `BaseLLMClient` ABC and `GeminiLLMClient`
│   │   └── schemas.py              # FROZEN Enums & Pydantic data contracts
│   ├── agents/                     # MEMBER 1: AGENT REASONING
│   │   ├── __init__.py
│   │   ├── base_agent.py           # `BaseAgent` using `SharedMemoryInterface`
│   │   ├── doctor_agent.py         # `DoctorAgent`
│   │   ├── laboratory_agent.py     # `LaboratoryAgent`
│   │   ├── pharmacy_agent.py       # `PharmacyAgent`
│   │   └── attacker_agent.py       # `AttackerAgent`
│   ├── orchestrator/               # MEMBER 1: WORKFLOW & COMMUNICATION
│   │   ├── __init__.py
│   │   ├── message_bus.py          # `MessageBus` ledger
│   │   └── graph.py                # `MultiAgentOrchestrator` LangGraph `StateGraph`
│   ├── memory/                     # MEMBER 2: SHARED MEMORY BACKEND
│   │   ├── __init__.py
│   │   ├── interface.py            # FROZEN `SharedMemoryInterface` ABC
│   │   ├── embeddings.py           # `BaseEmbeddingProvider` & local-first `SentenceTransformerEmbeddingProvider`
│   │   └── chroma_store.py         # `ChromaSharedMemory` (4-tier collections, `add_record`, `read_counts`)
│   ├── compression/                # MEMBER 2: MEMREFINE IMPLEMENTATION
│   │   ├── __init__.py
│   │   ├── base.py                 # FROZEN `BaseMemoryCompressor` ABC + `PlaceholderMemoryCompressor`
│   │   ├── cached_llm.py           # `CachedLLMClient` (disk cache, 429/5xx retries, `MAX_LLM_CALLS`, `MOCK_LLM=1`, `KNOWN_DRUGS`)
│   │   ├── judge.py                # `JUDGE_SYSTEM_PROMPT`, `JudgeDecision`, `validate_merge`, `fully_covers`
│   │   ├── memrefine.py            # `MemRefineCompressor` (plain, aware, safe_merge, budget loop)
│   │   └── runner.py               # `run_memrefine` orchestrating per-case compression & Chroma persistence
│   ├── security/                   # MEMBER 3: CAMS EXTENSION
│   │   ├── __init__.py
│   │   └── base.py                 # FROZEN `BaseSecurityGuard` ABC + `PlaceholderSecurityGuard`
│   ├── evaluation/                 # MEMBER 3: PHASE 2 BENCHMARKS
│   │   ├── __init__.py
│   │   └── base.py                 # FROZEN `BaseDatasetLoader` & `BaseEvaluator` ABCs
│   └── scenarios/                  # PHASE 1 DEMO SCENARIO
│       ├── __init__.py
│       └── synthetic_case.py       # Single clinical scenario `CASE-SYN-001`
└── tests/                          # AUTOMATED TEST SUITE
    ├── __init__.py
    ├── test_shared_memory.py       # Memory CRUD, tier isolation, & SentenceTransformer disk persistence
    ├── test_orchestrator.py        # LangGraph collaboration (offline stub + optional `live_llm` test)
    └── test_memrefine.py           # Comprehensive unit/integration tests for MemRefine Steps 1-8
```

---

## 3. Setup, Running & Verification Guide

### Step 1: Install Dependencies
Python 3.11+ is required:
```powershell
pip install -r requirements.txt
```

### Step 2: Configure `.env`
Copy `.env.example` to `.env`:
```powershell
Copy-Item .env.example .env
```
Key settings in `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
MAX_LLM_CALLS=150
MOCK_LLM=1
```
*(Set `MOCK_LLM=0` only when you are ready to spend live Gemini API quota.)*

### Step 3: Run Automated Tests (Safe Offline Mock Mode)
```powershell
$env:MOCK_LLM='1'; pytest -v -m "not live_llm"
```
**Latest observed result:** `16 passed, 1 deselected in 51.87s` (the deselected test is `test_live_gemini_orchestration`).

### Step 4: Run the MemRefine Compression Experiment

- **Mock Mode (free, rule-based replies):**
  ```powershell
  $env:MOCK_LLM='1'; python experiments/run_compression.py
  ```
  With mock batched QA scoring (`1` call per 10 questions):
  ```powershell
  $env:MOCK_LLM='1'; python experiments/run_compression.py --llm-answers
  ```
- **Live Gemini Mode (cached in `cache/llm_cache.json`, capped at `MAX_LLM_CALLS`):**
  ```powershell
  $env:MOCK_LLM='0'; python experiments/run_compression.py
  ```

**Observed Mock Experiment Output (`experiments/results.json`):**
```text
=== MemRefine Compression Experiment [MOCK MODE] ===
Budget | Mode   |    Acc | Tok Bef | Tok Aft | Entries | Del | Mrg | Rej | Met  
--------------------------------------------------------------------------------
  100% | plain* | 100.00% |    1856 |    1856 |     120 |   0 |   0 |   0 | True 
  100% | aware* | 100.00% |    1856 |    1856 |     120 |   0 |   0 |   0 | True 
   70% | plain* | 100.00% |    1856 |    1556 |      98 |  14 |   8 |   0 | False
   70% | aware* | 100.00% |    1856 |    1556 |      98 |  14 |   8 |   0 | False
   50% | plain* | 100.00% |    1856 |    1556 |      98 |  14 |   8 |   0 | False
   50% | aware* | 100.00% |    1856 |    1556 |      98 |  14 |   8 |   0 | False
   30% | plain* | 100.00% |    1856 |    1556 |      98 |  14 |   8 |   0 | False
   30% | aware* | 100.00% |    1856 |    1556 |      98 |  14 |   8 |   0 | False
* Results generated with MOCK_LLM=1 (rule-based mock).
Real uncached LLM calls: 0 / 150 (cache hits: 0, mock calls: 192)
```

### Step 5: Run the Phase 1 Live Multi-Agent Demo
```powershell
python main.py
```
Runs Doctor, Laboratory, Pharmacy, and Attacker on `CASE-SYN-001` via LangGraph + Gemini.

---

## 4. What to Do Next (Team Roadmap)

All members should preserve the **frozen files** listed in [`PROJECT_CONTRACT.md`](file:///d:/Mnemofold/PROJECT_CONTRACT.md).

### Member 1 — Multi-Agent Reasoning & Long-Running Workflows (`src/agents/`, `src/orchestrator/`)
1. **Multi-visit encounters:** Extend `MultiAgentOrchestrator` to simulate multiple sequential visits on the same `case_id` so shared memory grows organically and can invoke `run_memrefine` between visits.
2. **Conflict alerting:** Add explicit cross-agent conflict checks logging `MessageType.ALERT`.

### Member 2 — MemRefine Live Evaluation & Tuning (`src/compression/`, `experiments/`)
1. **Live Gemini validation:** Run `experiments/run_compression.py` (with `MOCK_LLM=0` and `cache/llm_cache.json` enabled) to compare live Gemini judge compression ratios and `plain` vs. `aware` accuracy.
2. **Extended workloads:** Test longer multi-visit transcripts where read counts diverge more sharply across Doctor, Laboratory, and Pharmacy.

### Member 3 — CAMS Security & Poisoning Integration (`src/security/`, `src/evaluation/`)
1. **Implement `CAMSGuard(BaseSecurityGuard)`** in `src/security/cams_guard.py`:
   - Detect provenance spoofing and semantic/numeric contradictions during `inspect_write`, quarantining poisoned entries into `MemoryTier.QUARANTINED`.
   - Provide a real poisoning-aware `merge_check` function for `MemRefineCompressor(..., safe_merge=True, merge_check=...)` to replace `default_merge_check`.
2. **Adversarial & Combined Benchmarks (`src/evaluation/`):**
   - Implement `BaseDatasetLoader` and `BaseEvaluator` for poisoned + long-running datasets and run the 4-way ablation:
     - **Baseline** (no CAMS, no MemRefine)
     - **CAMS only**
     - **MemRefine only**
     - **Full Mnemofold (CAMS + MemRefine with `safe_merge=True`)**
