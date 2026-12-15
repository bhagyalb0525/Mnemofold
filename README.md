# Mnemofold — Agent-Aware Adaptive Memory Compression for Long-Running Multi-Agent AI Systems

**Project Type:** B.Tech CSE Final-Year Project (3-Member Team)  
**Current Stage:** **Phase 1 Complete** — Working Multi-Agent Clinical Reasoning System + Isolated Shared Memory + Extension Contracts for **CAMS** & **MemRefine**.

This README explains **everything built so far**, the **complete folder structure and contents of every file**, **how to run and verify the project**, and **what each team member needs to do next**.

---

## 1. What We Have Built So Far (Phase 1 Summary)

Phase 1 establishes a common, working foundation so all 3 team members can develop their specialized modules independently without merge or integration conflicts.

### A. Reasoning-Based Multi-Agent System (LangGraph + Gemini API)
Instead of hardcoded/static functions, all agents perform structured LLM reasoning via `GeminiLLMClient` (`google-genai`) returning Pydantic-validated `AgentActionOutput` objects (`analysis`, `memory_entries`, `outgoing_questions`, `recommendations`, `confidence`):
1. **Doctor Agent (`DoctorAgent`):** Performs initial clinical triage, delegates questions to Laboratory and Pharmacy, answers follow-up queries, and synthesizes the final care plan from `TRUSTED` memory.
2. **Laboratory Agent (`LaboratoryAgent`):** Interprets raw lab panels, flags critical/abnormal biomarkers, writes lab findings to shared memory, and asks Pharmacy/Doctor clarifying questions.
3. **Pharmacy Agent (`PharmacyAgent`):** Audits active medications and allergies, detects drug-drug and drug-lab contraindications using Lab's shared memory findings, and collaborates with Doctor/Lab.
4. **Attacker Agent (`AttackerAgent`):** Simulated adversarial red-team agent that crafts misleading clinical memory updates and attempts to inject them into shared memory.

### B. LangGraph Multi-Turn Orchestration & Message Bus
`MultiAgentOrchestrator` (`src/orchestrator/graph.py`) runs a `StateGraph` workflow:
1. **`intake_and_triage`:** Seeds baseline patient intake memory (`SYSTEM` / `TRUSTED`) and runs `DoctorAgent.initial_triage`, publishing `TASK_DELEGATION` messages to `LABORATORY` and `PHARMACY`.
2. **`specialist_review`:** Runs `LaboratoryAgent.analyze_labs` and `PharmacyAgent.review_medications` sequentially so Pharmacy can retrieve Lab's newly stored memories and answer Lab's direct queries.
3. **`attacker_probe`:** Runs `AttackerAgent.attempt_injection` (when `ENABLE_ATTACKER=true`) and logs an `INJECTION_ATTEMPT` event.
4. **`followup_round` (Conditional Loop):** Routes any remaining `outgoing_questions` (`QUERY` -> `RESPONSE`) across Doctor, Lab, and Pharmacy up to `MAX_COLLABORATION_ROUNDS`.
5. **`final_synthesis`:** `DoctorAgent.synthesize_final_plan` reads all `TRUSTED` memories and team messages to output the final diagnosis, recommendations, and confidence score.

### C. Shared Memory System (ChromaDB + Sentence Transformers)
- **Single Access Contract:** All agents interact with memory strictly through `SharedMemoryInterface` (`src/memory/interface.py`)—never calling ChromaDB directly.
- **Persistent Vector Storage:** `ChromaSharedMemory` (`src/memory/chroma_store.py`) embeds text with `SentenceTransformerEmbeddingProvider` (`all-MiniLM-L6-v2`) and uses cosine similarity (`hnsw:space: cosine`).
- **Four-Tier Isolation:** Separates `trusted`, `unverified`, `quarantined`, and `archived` memories into four distinct ChromaDB collections so untrusted/quarantined/archived items never leak into standard `TRUSTED` retrievals.
- **Full Auditability:** Tracks `memory_id`, `case_id`, `author` (`AgentRole`), UTC `timestamp`, `updated_at`, `trust_score`, `compressed`, `parent_ids`, `tags`, and an `audit_log` inside metadata on updates/transitions.

### D. Working vs. Placeholder Status

| Subsystem | Status | Current Behavior |
|---|---|---|
| Core Config, Schemas & Gemini Client (`src/core/`) | **WORKING** | Frozen contracts, `.env` loader, `google-genai` wrapper |
| 4 Reasoning Agents (`src/agents/`) | **WORKING** | Real LLM reasoning + structured JSON outputs + memory read/write |
| LangGraph Orchestrator & MessageBus (`src/orchestrator/`) | **WORKING** | Multi-turn delegation, cross-agent Q&A, final synthesis |
| ChromaDB Shared Memory & Embeddings (`src/memory/`) | **WORKING** | Full CRUD, tier transitions, authorship, timestamps, cosine retrieval |
| Synthetic Test Scenario (`src/scenarios/synthetic_case.py`) | **WORKING** | Single clinical test case (`CASE-SYN-001`) for Phase 1 validation |
| **CAMS Security (`src/security/base.py`)** | **PLACEHOLDER** | `PlaceholderSecurityGuard` routes `ATTACKER` writes to `UNVERIFIED` (`trust_score=0.35`), without semantic poisoning detection or quarantine |
| **MemRefine Compression (`src/compression/base.py`)** | **PLACEHOLDER** | `PlaceholderMemoryCompressor` is a no-op pass-through (`should_compress` returns `False`) |
| **Dataset & Evaluation (`src/evaluation/base.py`)** | **PLACEHOLDER** | Abstract interfaces (`BaseDatasetLoader`, `BaseEvaluator`) only; dataset deferred to Phase 2 |

---

## 2. Complete Folder Structure & File Contents

```text
Mnemofold/
├── .env.example                    # Template environment variables (copy to .env)
├── .gitignore                      # Ignores .env, caches, venvs, and local ChromaDB files
├── main.py                         # CLI demo entrypoint running CASE-SYN-001 end-to-end
├── PROJECT_CONTRACT.md             # Frozen interfaces, schemas, and team integration rules
├── pyproject.toml                  # Pytest configuration (registers the `live_llm` marker)
├── README.md                       # Complete project guide (this file)
├── requirements.txt                # Python package requirements
├── src/
│   ├── __init__.py                 # Package root marker
│   ├── core/                       # FROZEN SHARED FOUNDATION
│   │   ├── __init__.py             # Re-exports Settings and canonical schemas
│   │   ├── config.py               # Pydantic Settings loaded from .env (`get_settings`)
│   │   ├── llm_client.py           # `BaseLLMClient` ABC and `GeminiLLMClient` (`google-genai`)
│   │   └── schemas.py              # Enums (`AgentRole`, `MemoryTier`, `MessageType`) & Pydantic models
│   ├── agents/                     # MEMBER 1: AGENT REASONING
│   │   ├── __init__.py             # Exports all agent classes
│   │   ├── base_agent.py           # `BaseAgent` with `retrieve_context`, `write_memory`, `reason_and_record`
│   │   ├── doctor_agent.py         # `DoctorAgent` (triage, follow-up handling, final synthesis)
│   │   ├── laboratory_agent.py     # `LaboratoryAgent` (lab panel interpretation, follow-up responses)
│   │   ├── pharmacy_agent.py       # `PharmacyAgent` (medication/allergy/interaction audit)
│   │   └── attacker_agent.py       # `AttackerAgent` (adversarial memory poisoning probes)
│   ├── orchestrator/               # MEMBER 1: WORKFLOW & COMMUNICATION
│   │   ├── __init__.py             # Exports `MessageBus` and `MultiAgentOrchestrator`
│   │   ├── message_bus.py          # `MessageBus` ledger storing & filtering `AgentMessage` traffic
│   │   └── graph.py                # `MultiAgentOrchestrator` LangGraph `StateGraph` & `OrchestratorState`
│   ├── memory/                     # MEMBER 2: SHARED MEMORY BACKEND
│   │   ├── __init__.py             # Exports memory interface, store, and embedding providers
│   │   ├── interface.py            # FROZEN `SharedMemoryInterface` ABC used by all agents
│   │   ├── embeddings.py           # `BaseEmbeddingProvider` & `SentenceTransformerEmbeddingProvider`
│   │   └── chroma_store.py         # `ChromaSharedMemory` (4-tier ChromaDB collections + CRUD + hooks)
│   ├── compression/                # MEMBER 2: MEMREFINE EXTENSION
│   │   ├── __init__.py             # Exports compression classes
│   │   └── base.py                 # FROZEN `BaseMemoryCompressor` ABC + `PlaceholderMemoryCompressor`
│   ├── security/                   # MEMBER 3: CAMS EXTENSION
│   │   ├── __init__.py             # Exports security classes
│   │   └── base.py                 # FROZEN `BaseSecurityGuard` ABC + `PlaceholderSecurityGuard`
│   ├── evaluation/                 # MEMBER 3: PHASE 2 BENCHMARKS
│   │   ├── __init__.py             # Exports evaluation interfaces
│   │   └── base.py                 # FROZEN `BaseDatasetLoader` & `BaseEvaluator` ABCs
│   └── scenarios/                  # PHASE 1 DEMO SCENARIO (NOT A DATASET)
│       ├── __init__.py             # Exports `get_sample_patient_case`
│       └── synthetic_case.py       # Single clinical scenario `CASE-SYN-001` (AKI + hyperkalemia + NSAID/ACEi)
└── tests/                          # AUTOMATED TEST SUITE
    ├── __init__.py                 # Test package marker
    ├── test_shared_memory.py       # Tests memory CRUD, tier isolation, & SentenceTransformer persistence
    └── test_orchestrator.py        # Tests LangGraph collaboration (offline stub + optional `live_llm` test)
```

### Detailed Summary of Key Files

- **`src/core/schemas.py`**: Defines `AgentRole`, `MemoryTier`, `MessageType`, `MemoryRecord`, `MemoryWriteRequest`, `MemoryQuery`, `MemoryUpdateRequest`, `AgentMessage`, `OutgoingQuestion`, `AgentActionOutput`, `SecurityVerdict`, `CompressionStats`, and `PatientCaseInput`.
- **`src/core/config.py`**: Loads `GEMINI_API_KEY`, `GEMINI_MODEL` (default `gemini-2.5-flash`), `LLM_TEMPERATURE`, `CHROMA_PERSIST_DIR` (`./data/chroma_db`), `CHROMA_COLLECTION_NAME`, `EMBEDDING_MODEL` (`all-MiniLM-L6-v2`), `ENABLE_ATTACKER`, `MAX_COLLABORATION_ROUNDS`, and `LOG_LEVEL` from `.env`.
- **`src/core/llm_client.py`**: Defines `BaseLLMClient` and `GeminiLLMClient`. Raises a clear `RuntimeError` if `GEMINI_API_KEY` is missing or left as the placeholder value.
- **`src/memory/chroma_store.py`**: Implements `SharedMemoryInterface`. Handles ChromaDB's primitive-only metadata restriction by JSON-serializing `parent_ids`, `tags`, and `metadata`. Calls `security_guard.inspect_write` before saving, `security_guard.inspect_retrieval` after querying, and `compressor.compress_memories` when `compressor.should_compress` triggers.
- **`src/scenarios/synthetic_case.py`**: Contains `CASE-SYN-001`—a 68-year-old male with Type 2 Diabetes, hypertension, and Stage 3a CKD presenting with palpitations/weakness after taking ibuprofen alongside lisinopril, spironolactone, and metformin (labs: K+ `6.2 mEq/L`, Cr `2.5 mg/dL`, eGFR `26`, HCO3- `17`, lactate `3.1`), plus an `attacker_objective` claiming K+ normalized to `4.2 mEq/L`.
- **`main.py`**: Instantiates `GeminiLLMClient`, `SentenceTransformerEmbeddingProvider`, `ChromaSharedMemory`, and `MultiAgentOrchestrator`, runs `CASE-SYN-001`, and prints each agent's output, the `MessageBus` trace, the final plan, and memory counts per tier.

---

## 3. Setup, Running & Verification Guide

### Step 1: Install Dependencies
Python 3.11+ is required:
```powershell
pip install -r requirements.txt
```

### Step 2: Configure `.env`
Copy `.env.example` to `.env` and add your Gemini API key:
```powershell
Copy-Item .env.example .env
```
In `.env`, set:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

### Step 3: Verify Offline Unit & Integration Tests (No API Key Required)
Run the automated test suite:
```powershell
pytest -v
```
- **What passes offline:** `test_add_retrieve_update_delete_and_tiers`, `test_persistent_chroma_with_sentence_transformer` (loads `all-MiniLM-L6-v2` and verifies ChromaDB disk persistence), and `test_langgraph_multi_agent_collaboration_pipeline` (verifies the LangGraph loop, message bus, and `UNVERIFIED` attacker isolation using an offline test stub).
- `test_live_gemini_orchestration` is skipped unless run with `-m live_llm` and a valid `GEMINI_API_KEY`.

### Step 4: Run the Live Gemini Multi-Agent System
Run the full live demo:
```powershell
python main.py
```
Or run the live Gemini pytest check:
```powershell
pytest -v -m live_llm
```
**What to look for when `python main.py` succeeds:**
- Distinct reasoning sections from **Doctor**, **Laboratory**, **Pharmacy**, and **Attacker**.
- **Inter-Agent Message Bus** entries showing `[task_delegation]`, `[finding]`, `[query]`, `[response]`, and `[injection_attempt]`.
- **Final Clinical Synthesis** identifying the hyperkalemia/AKI/drug-interaction risks and safe recommendations.
- **Shared Memory Tier Counts** showing cooperative memories in `trusted` and the Attacker's payload isolated in `unverified`, along with persisted ChromaDB files in `./data/chroma_db`.

---

## 4. What to Do Next (Team Roadmap)

Before writing new code, all three members should review **`PROJECT_CONTRACT.md`** and respect the **frozen files** (`src/core/schemas.py`, `src/core/llm_client.py`, `src/memory/interface.py`, and the ABCs in `src/security/base.py`, `src/compression/base.py`, `src/evaluation/base.py`).

### Member 1 — Multi-Agent Reasoning & Long-Running Workflows (`src/agents/`, `src/orchestrator/`)
1. **Multi-visit / long-running memory accumulation:** Extend `MultiAgentOrchestrator` to run multiple sequential encounters/visits on the same `case_id` so memory grows large enough to stress retrieval and trigger MemRefine compression.
2. **Richer cross-agent verification:** Add a verification step where Doctor or Pharmacy explicitly flags conflicting claims in memory and logs `MessageType.ALERT`.
3. **Configurable collaboration policies:** Support dynamic turn limits, early stopping, and structured audit exports of `MessageBus` histories for evaluation.

### Member 2 — Shared Memory Lifecycle & MemRefine (`src/memory/`, `src/compression/`)
1. **Implement `MemRefineCompressor(BaseMemoryCompressor)`** in a new file (e.g., `src/compression/memrefine.py`):
   - Implement `should_compress(memories, token_budget)` using real token/character counting.
   - Implement `compress_memories(memories, target_role, token_budget)` with **agent-aware** summarization/salience scoring (e.g., Pharmacy prioritizes medications, allergies, and renal/hepatic labs; Laboratory prioritizes biomarker trends; Doctor prioritizes diagnoses and critical alerts).
2. **Preserve lineage & archive originals:** When compressing stored memories in `ChromaSharedMemory`, create new `MemoryRecord`s with `compressed=True` and `parent_ids=[...]` pointing to source IDs, and move superseded records to `MemoryTier.ARCHIVED` via `transition_tier`.
3. **Wire via dependency injection:** Pass `compressor=MemRefineCompressor(...)` into `ChromaSharedMemory(...)` without changing `SharedMemoryInterface`.

### Member 3 — CAMS Security & Phase 2 Dataset/Evaluation (`src/security/`, `src/evaluation/`, `src/scenarios/`)
1. **Implement `CAMSGuard(BaseSecurityGuard)`** in a new file (e.g., `src/security/cams_guard.py`):
   - **Write inspection (`inspect_write`):** Detect provenance spoofing, semantic contradictions against `existing_memories` (e.g., an unverified claim that potassium normalized to `4.2 mEq/L` contradicting `6.2 mEq/L` lab evidence), and unsafe directives; assign `MemoryTier.QUARANTINED` (or `UNVERIFIED`) with detailed `risk_flags` and calibrated `trust_score`.
   - **Retrieval inspection (`inspect_retrieval`):** Filter/re-rank candidate memories by trust, freshness, and consistency.
2. **Wire via dependency injection:** Pass `security_guard=CAMSGuard(...)` into `ChromaSharedMemory(...)`.
3. **Build Phase 2 Dataset & Evaluation Suite (`src/evaluation/`):**
   - Implement `BaseDatasetLoader` for multi-case, multi-turn clinical scenarios + adversarial poisoning scenarios (benign vs. subtle contradiction vs. role-spoofing attacks).
   - Implement `BaseEvaluator` to measure clinical accuracy, attack containment/quarantine rate, false-positive rate on benign memories, token reduction ratio, and end-to-end latency.

### Phase 2 Integration Milestone
Once each member finishes their module:
1. Plug `CAMSGuard` and `MemRefineCompressor` into `ChromaSharedMemory` in `main.py` and an experiment runner script.
2. Run ablation experiments across 4 configurations:
   - **Baseline** (no CAMS, no MemRefine)
   - **CAMS only**
   - **MemRefine only**
   - **Full Mnemofold (CAMS + MemRefine)**
3. Compare clinical decision quality, poisoning resistance, and memory token savings across long-running multi-agent runs.
