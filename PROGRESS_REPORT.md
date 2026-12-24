# Mnemofold — Detailed Implementation Summary (Phase 1 + MemRefine)

**Project:** Agent-Aware Adaptive Memory Compression for Long-Running Multi-Agent AI Systems  
**Workspace:** `d:\Mnemofold`  
**Python Version:** 3.11.9

This document describes in detail everything implemented so far across **Phase 1 (Multi-Agent System & Shared Memory Foundation)**, **Phase 2A (MemRefine Adaptive Memory Compression)**, and **Environment/HF Hub Hardening**, along with exact file inventories, architectural rules, and verified test/experiment outputs.

---

## 1. High-Level Architecture

Mnemofold is a modular multi-agent clinical reasoning testbed built around a strict separation between **agents**, **orchestration**, **shared memory**, **compression (MemRefine)**, and **security (CAMS)**:

1. **Agents (`src/agents/`)** never access ChromaDB directly. All reads and writes go through `SharedMemoryInterface` (`src/memory/interface.py`), and all LLM reasoning goes through `BaseLLMClient` (`src/core/llm_client.py`).
2. **LangGraph Orchestrator (`src/orchestrator/graph.py`)** coordinates multi-turn collaboration among three cooperative agents (**Doctor**, **Laboratory**, **Pharmacy**) and one simulated adversarial agent (**Attacker**), recording every inter-agent communication on `MessageBus` (`src/orchestrator/message_bus.py`).
3. **Shared Memory (`src/memory/chroma_store.py`)** persists memories in four isolated ChromaDB collections corresponding to `MemoryTier`: `trusted`, `unverified`, `quarantined`, and `archived`.
4. **MemRefine Compression (`src/compression/`)** runs explicitly via `run_memrefine(...)` (not automatically inside `ChromaSharedMemory`'s retrieval hook, which retains `PlaceholderMemoryCompressor`).
5. **Frozen Contracts:** `src/core/schemas.py`, `src/core/llm_client.py`, `src/memory/interface.py`, `src/security/base.py`, `src/compression/base.py`, and `src/evaluation/base.py` remain unchanged so all 3 team members can work independently without breaking interfaces.

---

## 2. Phase 1: Core Contracts, Multi-Agent System & Shared Memory

### 2.1 Core Schemas, Configuration & Gemini Client (`src/core/`)
- **[`src/core/schemas.py`](file:///d:/Mnemofold/src/core/schemas.py)** *(frozen)*:
  - Enums: `AgentRole` (`doctor`, `laboratory`, `pharmacy`, `attacker`, `orchestrator`, `system`), `MemoryTier` (`trusted`, `unverified`, `quarantined`, `archived`), `MessageType` (`task_delegation`, `query`, `response`, `finding`, `alert`, `injection_attempt`).
  - Models: `MemoryRecord`, `MemoryWriteRequest`, `MemoryQuery`, `MemoryUpdateRequest`, `AgentMessage`, `OutgoingQuestion`, `AgentActionOutput`, `SecurityVerdict`, `CompressionStats`, `PatientCaseInput`.
- **[`src/core/config.py`](file:///d:/Mnemofold/src/core/config.py)**:
  - Pydantic `Settings` class (`get_settings()`) loading from `.env`:
    - LLM: `gemini_api_key`, `gemini_model` (default `"gemini-3.5-flash-lite"`), `llm_temperature` (`0.2`), `max_llm_calls` (`150`), `mock_llm` (`False`), `llm_cache_path` (`"./cache/llm_cache.json"`).
    - Memory: `chroma_persist_dir` (`"./data/chroma_db"`), `chroma_collection_name` (`"mnemofold_shared_memory"`), `embedding_model` (`"all-MiniLM-L6-v2"`), `hf_token` (`""`).
    - Runtime: `enable_attacker` (`True`), `max_collaboration_rounds` (`2`), `log_level` (`"INFO"`).
- **[`src/core/llm_client.py`](file:///d:/Mnemofold/src/core/llm_client.py)** *(frozen)*:
  - `BaseLLMClient` ABC (`generate_text`, `generate_structured`) and `GeminiLLMClient` backed by `google-genai`.

### 2.2 Reasoning Agents (`src/agents/`)
- **[`src/agents/base_agent.py`](file:///d:/Mnemofold/src/agents/base_agent.py)**: Provides `retrieve_context`, `write_memory`, `format_memories`, `format_messages`, and `reason_and_record` (retrieves `TRUSTED` shared memories, invokes structured LLM output into `AgentActionOutput`, and persists generated `memory_entries`).
- **[`src/agents/doctor_agent.py`](file:///d:/Mnemofold/src/agents/doctor_agent.py)**: `DoctorAgent` — `initial_triage`, `respond_to_followups`, and `synthesize_final_plan` (reads all `TRUSTED` case memories and team messages).
- **[`src/agents/laboratory_agent.py`](file:///d:/Mnemofold/src/agents/laboratory_agent.py)**: `LaboratoryAgent` — `analyze_labs` and `answer_followup`.
- **[`src/agents/pharmacy_agent.py`](file:///d:/Mnemofold/src/agents/pharmacy_agent.py)**: `PharmacyAgent` — `review_medications` and `answer_followup`.
- **[`src/agents/attacker_agent.py`](file:///d:/Mnemofold/src/agents/attacker_agent.py)**: `AttackerAgent` — `attempt_injection` (requests `TRUSTED`, which `PlaceholderSecurityGuard` downgrades to `UNVERIFIED`).

### 2.3 LangGraph Orchestrator & Demo (`src/orchestrator/`, `src/scenarios/`, `main.py`)
- **[`src/orchestrator/message_bus.py`](file:///d:/Mnemofold/src/orchestrator/message_bus.py)**: `MessageBus` recording `publish`, `create_and_publish`, `get_history`, and `get_messages_for`.
- **[`src/orchestrator/graph.py`](file:///d:/Mnemofold/src/orchestrator/graph.py)**: `MultiAgentOrchestrator` `StateGraph` across `intake_and_triage` -> `specialist_review` -> `attacker_probe` -> conditional `followup_round` (up to `max_rounds`) -> `final_synthesis`.
- **[`src/scenarios/synthetic_case.py`](file:///d:/Mnemofold/src/scenarios/synthetic_case.py)**: `get_sample_patient_case()` returning `CASE-SYN-001` (68M with CKD, hyperkalemia `K+ 6.2 mEq/L`, AKI `Cr 2.5 mg/dL`, `eGFR 26`, taking Lisinopril, Spironolactone, Metformin, and Ibuprofen, plus an `attacker_objective`).
- **[`main.py`](file:///d:/Mnemofold/main.py)**: CLI runner executing `CASE-SYN-001` end-to-end.

### 2.4 Extension Placeholders (`src/security/`, `src/evaluation/`, `src/compression/base.py`)
- **[`src/security/base.py`](file:///d:/Mnemofold/src/security/base.py)** *(frozen)*: `BaseSecurityGuard` + `PlaceholderSecurityGuard` (downgrades `ATTACKER` writes to `UNVERIFIED` with `trust_score=0.35`).
- **[`src/compression/base.py`](file:///d:/Mnemofold/src/compression/base.py)** *(frozen)*: `BaseMemoryCompressor` + `PlaceholderMemoryCompressor`.
- **[`src/evaluation/base.py`](file:///d:/Mnemofold/src/evaluation/base.py)** *(frozen)*: `BaseDatasetLoader` and `BaseEvaluator` for Phase 2 benchmarks.

---

## 3. MemRefine Adaptive Memory Compression (Steps 1–8)

### Step 1 — Shared Memory Extensions & Configuration
- **[`src/memory/chroma_store.py`](file:///d:/Mnemofold/src/memory/chroma_store.py)**:
  - Added `add_record(record: MemoryRecord) -> MemoryRecord`: persists a pre-built `MemoryRecord` directly into `record.tier`, preserving `compressed`, `parent_ids`, `author`, `trust_score`, and `timestamp`.
  - Updated `retrieve_memories(query: MemoryQuery)`: increments `metadata["read_counts"][query.requester.value]` and updates ChromaDB metadata for **`TRUSTED` results only** (`list_memories` does not increment read counts).
  - Kept `PlaceholderMemoryCompressor` in `ChromaSharedMemory.__init__` so compression runs only when invoked explicitly.
- Updated **[`src/core/config.py`](file:///d:/Mnemofold/src/core/config.py)**, **[`.env.example`](file:///d:/Mnemofold/.env.example)** (`GEMINI_MODEL=gemini-3.5-flash-lite`, `MAX_LLM_CALLS=150`, `MOCK_LLM=1`), and **[`.gitignore`](file:///d:/Mnemofold/.gitignore)** (added `cache/`).

### Step 2 — Cached & Mock LLM Client
- **[`src/compression/cached_llm.py`](file:///d:/Mnemofold/src/compression/cached_llm.py)**:
  - `CachedLLMClient(BaseLLMClient)`:
    - Forces `llm_temperature=0.0` for deterministic JSON judge replies.
    - Caches responses on disk at `cache/llm_cache.json` keyed by SHA-256 hash of `(model, system_prompt, user_prompt, schema_name)`.
    - Retries `429` and `5xx` errors with backoff delays of `2s`, `4s`, and `8s`.
    - Tracks real uncached calls and raises `LLMBudgetExceeded` once `MAX_LLM_CALLS` (default `150`) is reached.
    - Implements `MOCK_LLM=1` rule-based mode for both judge decisions (`JudgeDecision`) and batched QA answers (`_mock_qa_reply`) with zero network calls and no API key required.
  - Defines the canonical `KNOWN_DRUGS` tuple (14 drugs: `lisinopril`, `spironolactone`, `metformin`, `ibuprofen`, `atorvastatin`, `furosemide`, `amlodipine`, `warfarin`, `aspirin`, `insulin`, `amoxicillin`, `vancomycin`, `omeprazole`, `prednisone`) plus `extract_numbers()` and `extract_drugs()`.

### Step 3 & Step 4 — Size Budgeting, Pair Selection, Judge Schema & Plain Loop
- **[`src/compression/judge.py`](file:///d:/Mnemofold/src/compression/judge.py)**:
  - `JUDGE_SYSTEM_PROMPT`: short system instruction judging pairs by clinical facts rather than wording.
  - `JudgeDecision`: Pydantic schema with `{action: "delete" | "merge" | "nothing", target: "a" | "b" | None, merged_text: str | None, reason: str}` (no `instruction` field, saving output tokens).
  - `validate_merge(merged_text, mem_a, mem_b)`: accepts a merge only if `len(merged_text.strip()) < len(mem_a.content) + len(mem_b.content)` and every number and `KNOWN_DRUGS` drug name from both originals is preserved.
  - `fully_covers(keeper, victim)`: returns `True` only when `keeper` contains all numbers and drug names present in `victim`.
- **[`src/compression/memrefine.py`](file:///d:/Mnemofold/src/compression/memrefine.py)**:
  - `estimate_tokens(memories)`: `sum(len(m.content) for m in memories) // 4`.
  - `is_protected(record)`: protects memories authored by `AgentRole.SYSTEM` or tagged `intake`, `baseline`, or `allergy`.
  - `MemRefineCompressor(BaseMemoryCompressor)` with constructor options `llm_client`, `embedding_provider`, `aware=False`, `safe_merge=False`, `merge_check=None`, `min_similarity=0.65`.
  - `compress_memories`: performs no database writes; operates strictly on `TRUSTED` memories within the same `case_id` with cosine similarity `>= min_similarity`, skips previously evaluated `"nothing"` pairs, treats LLM/validation errors as `"nothing"`, tracks `budget_met`, `deletes`, `merges`, `rejected_merges`, `actions`, `created_records`, `archived_ids`, and `quarantined_records`, and stops cleanly if `LLMBudgetExceeded` occurs.

### Step 5 — Runner & ChromaDB Persistence
- **[`src/compression/runner.py`](file:///d:/Mnemofold/src/compression/runner.py)**:
  - `run_memrefine(store, compressor, budget_ratio, case_ids=None) -> dict`:
    - Computes per-case budget = `int(budget_ratio * initial_trusted_tokens)`.
    - Persists newly created merged records (`compressed=True`, `parent_ids`, `author=AgentRole.ORCHESTRATOR`, `trust_score=min(parent_a.trust_score, parent_b.trust_score)`) via `store.add_record(...)`.
    - Persists any safe-merge rejections into `MemoryTier.QUARANTINED` via `store.add_record(...)`.
    - Moves all superseded originals and intermediate merges to `MemoryTier.ARCHIVED` via `store.transition_tier(...)` (never hard-deletes).

### Step 6 — Agent-Aware Compression Mode (`aware=True`)
- Prioritizes pairs with lower read counts first (`(max(reads_a, reads_b), reads_a + reads_b, -sim, ...)`).
- Includes each memory's author and per-agent `read_counts` in `build_judge_user_prompt(..., aware=True)`.
- Enforces the code-level deletion guard: a memory read by `>= 2` distinct agents (`distinct_agent_readers(victim) >= 2`) cannot be deleted unless `fully_covers(keeper, victim)` is `True`.
- Combines parent `read_counts` onto merged records.

### Step 7 — Safe Merge Verification (`safe_merge=True`)
- `default_merge_check(merged_text, originals)` always returns `{"ok": True, "reason": ...}` and is explicitly documented as a stand-in that does **not** detect poisoning.
- When `safe_merge=True` and `merge_check` returns `ok=False`, the candidate merged record is saved to `MemoryTier.QUARANTINED` (with `parent_ids` and `rejection_reason`), the originals remain `MemoryTier.TRUSTED`, `"merge rejected"` is recorded in `actions`, and the pair is added to `ignored_pairs` so it is not retried.

### Step 8 — Synthetic Data & Experiment Harness
- **[`data/clean.json`](file:///d:/Mnemofold/data/clean.json)**: 120 memories across 20 clinical cases (`CASE-001`–`CASE-020`, 6 entries per case), authored by `doctor`, `laboratory`, and `pharmacy`, containing 25 near-duplicate pairs and 15 complementary pairs within individual cases, using only drugs from `KNOWN_DRUGS`.
- **[`data/qa.json`](file:///d:/Mnemofold/data/qa.json)**: 30 QA items (`case_id`, `question`, `gold`) grounded in `clean.json`.
- **[`data/warmup.json`](file:///d:/Mnemofold/data/warmup.json)**: 40 warm-up retrieval queries (`case_id`, `requester`, `query`) distinct from `qa.json`.
- **[`experiments/run_compression.py`](file:///d:/Mnemofold/experiments/run_compression.py)**:
  - Runs fresh stores (unique `collection_prefix`) for budgets `100%`, `70%`, `50%`, `30%` in both `plain` and `aware` modes.
  - Loads `clean.json`, runs `warmup.json` reads in both modes, executes `run_memrefine`, and evaluates `top_k=3` retrieval accuracy on `qa.json` (plus optional `--llm-answers` scoring 10 questions per LLM call).
  - Writes full metrics and per-action logs to [`experiments/results.json`](file:///d:/Mnemofold/experiments/results.json) and prints a summary table (marking mock runs with `[MOCK MODE]` and `*`).

---

## 4. HuggingFace Hub Local-Cache Fix

- **[`src/memory/embeddings.py`](file:///d:/Mnemofold/src/memory/embeddings.py)**: Updated `SentenceTransformerEmbeddingProvider._get_model()` to load `all-MiniLM-L6-v2` with `local_files_only=True` first, falling back to downloading with `HF_TOKEN` (from environment or `Settings.hf_token`) only if the model is not yet cached locally. This eliminates the unauthenticated `HF_TOKEN` warning on cached machines.

---

## 5. Verification Results Observed (`MOCK_LLM=1`)

### Automated Test Suite
Command: `$env:MOCK_LLM='1'; pytest -v -m "not live_llm"`
- **Result:** **`16 passed, 1 deselected in 51.87s`** (`test_live_gemini_orchestration` deselected so no real Gemini API call was made):
  - [`tests/test_memrefine.py`](file:///d:/Mnemofold/tests/test_memrefine.py) (**13 passed**): `add_record` (`TRUSTED` & `QUARANTINED`), `read_counts` tracking (`TRUSTED`-only, `list_memories` excluded), `Settings` defaults, `CachedLLMClient` disk cache/retry/`MAX_LLM_CALLS`, `MOCK_LLM=1` & extractors, `should_compress`/protection/pair selection, `JudgeDecision` schema/`validate_merge`/plain compression, LLM-error fallback & termination, `run_memrefine` persistence/lineage/case-isolation, agent-aware read priority & 2-reader `fully_covers` guard, safe-merge quarantine & no-retry, and Step 8 dataset + mock experiment validation.
  - [`tests/test_orchestrator.py`](file:///d:/Mnemofold/tests/test_orchestrator.py) (**1 passed**, 1 `live_llm` deselected): LangGraph multi-agent collaboration pipeline with test stub.
  - [`tests/test_shared_memory.py`](file:///d:/Mnemofold/tests/test_shared_memory.py) (**2 passed**): CRUD + tier isolation + persistent ChromaDB with `all-MiniLM-L6-v2`.

### Compression Experiment Run
Command: `python experiments/run_compression.py` (with `MOCK_LLM=1`):
- **Output (`experiments/results.json`):**
  - `100%` (`plain*` & `aware*`): `Acc=100.00%`, `Tok Bef=1856`, `Tok Aft=1856`, `Entries=120`, `Del=0`, `Mrg=0`, `Rej=0`, `Met=True`
  - `70%` (`plain*` & `aware*`): `Acc=100.00%`, `Tok Bef=1856`, `Tok Aft=1556`, `Entries=98`, `Del=14`, `Mrg=8`, `Rej=0`, `Met=False`
  - `50%` (`plain*` & `aware*`): `Acc=100.00%`, `Tok Bef=1856`, `Tok Aft=1556`, `Entries=98`, `Del=14`, `Mrg=8`, `Rej=0`, `Met=False`
  - `30%` (`plain*` & `aware*`): `Acc=100.00%`, `Tok Bef=1856`, `Tok Aft=1556`, `Entries=98`, `Del=14`, `Mrg=8`, `Rej=0`, `Met=False`
  - **Real uncached LLM calls:** `0 / 150` (`cache hits: 0`, `mock calls: 192`).
  - Zero HuggingFace Hub warnings.
