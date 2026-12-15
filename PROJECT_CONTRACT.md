# PROJECT CONTRACT — Mnemofold

**Project:** Agent-Aware Adaptive Memory Compression for Long-Running Multi-Agent AI Systems  
**Team Size:** 3 B.Tech CSE Students  
**Phase:** Phase 1 Foundation (Working Multi-Agent System + Shared Memory + Extension Contracts)

This document is the binding engineering contract for all three team members. Following these interfaces guarantees that each member can develop their assigned module independently without merge or integration conflicts.

---

## 1. Overall Architecture & Workflow

```mermaid
flowchart TD
    Case[PatientCaseInput] --> Orch[MultiAgentOrchestrator - LangGraph]
    Orch --> Intake[1. Intake & Doctor Initial Triage]
    Intake --> Spec[2. Specialist Review: Lab -> Pharmacy]
    Spec --> Probe[3. Attacker Probe - Red Team Simulation]
    Probe --> Route{Pending Follow-up Questions?}
    Route -- Yes & Round < Max --> Followup[4. Cross-Agent Follow-up Round]
    Followup --> Route
    Route -- No or Max Reached --> Synth[5. Doctor Final Synthesis]

    Intake <--> Mem[SharedMemoryInterface - ChromaSharedMemory]
    Spec <--> Mem
    Probe --> Mem
    Followup <--> Mem
    Synth <--> Mem

    Mem --> Sec[BaseSecurityGuard - CAMS Hook]
    Mem --> Comp[BaseMemoryCompressor - MemRefine Hook]
    Mem --> Emb[BaseEmbeddingProvider - SentenceTransformers]
```

### Key Architectural Rules
1. **Single Memory Gateway:** Agents and the orchestrator MUST access memory exclusively through `SharedMemoryInterface` (`src/memory/interface.py`). Direct ChromaDB imports inside `src/agents/` or `src/orchestrator/` are forbidden.
2. **Dependency Injection for Extensions:** CAMS (`BaseSecurityGuard`) and MemRefine (`BaseMemoryCompressor`) plug into `ChromaSharedMemory` via constructor injection (`security_guard=...`, `compressor=...`).
3. **LLM Abstraction:** Agents call `BaseLLMClient` (`src/core/llm_client.py`), implemented by `GeminiLLMClient` in production and mocked only inside `tests/`.

### Implementation Status Matrix (Working vs. Placeholder)

| Component | Module Path | Status | Notes |
|---|---|---|---|
| Core Schemas & Config | `src/core/` | **WORKING** | Frozen shared contracts and `.env` settings |
| Gemini LLM Client | `src/core/llm_client.py` | **WORKING** | Uses `google-genai` structured JSON & text generation |
| Cooperative & Attacker Agents | `src/agents/` | **WORKING** | Genuine LLM reasoning via Gemini API |
| LangGraph Orchestrator & Bus | `src/orchestrator/` | **WORKING** | Multi-turn delegation, cross-agent Q&A, synthesis |
| ChromaDB Shared Memory | `src/memory/` | **WORKING** | CRUD, tier isolation, authorship, timestamps, SentenceTransformers |
| Synthetic Test Scenario | `src/scenarios/synthetic_case.py` | **WORKING** | Single clinical scenario for Phase 1 verification |
| CAMS Security Engine | `src/security/base.py` | **PLACEHOLDER** | Routes `ATTACKER` to `UNVERIFIED`; Member 3 builds CAMS |
| MemRefine Compression Engine | `src/compression/base.py` | **PLACEHOLDER** | Pass-through no-op; Member 2 builds MemRefine |
| Dataset & Benchmark Suite | `src/evaluation/base.py` | **PLACEHOLDER** | Abstract contracts only; dataset created in Phase 2 |

---

## 2. Team Member Module Ownership

| Member | Primary Modules | Responsibilities |
|---|---|---|
| **Member 1** | `src/agents/`, `src/orchestrator/` | Agent prompts, reasoning loops, multi-turn delegation policies, LangGraph routing, long-running conversation state |
| **Member 2** | `src/memory/`, `src/compression/` | ChromaDB optimization, memory lifecycle policies, **MemRefine** agent-aware adaptive compression (`BaseMemoryCompressor` subclass) |
| **Member 3** | `src/security/`, `src/evaluation/`, `src/scenarios/` | **CAMS** anomaly/poisoning detection & quarantine (`BaseSecurityGuard` subclass), adversarial scenarios, Phase 2 dataset & benchmark metrics |

---

## 3. Shared Memory Schema (`src/core/schemas.py`)

### Enums
- `AgentRole`: `"doctor"`, `"laboratory"`, `"pharmacy"`, `"attacker"`, `"orchestrator"`, `"system"`
- `MemoryTier`: `"trusted"`, `"unverified"`, `"quarantined"`, `"archived"`
- `MessageType`: `"task_delegation"`, `"query"`, `"response"`, `"finding"`, `"alert"`, `"injection_attempt"`

### Core Models
- **`MemoryRecord`**
  - `memory_id: str` (UUID4)
  - `case_id: str`
  - `content: str`
  - `author: AgentRole`
  - `tier: MemoryTier` (default: `UNVERIFIED`)
  - `timestamp: datetime` (UTC ISO8601)
  - `updated_at: Optional[datetime]`
  - `trust_score: float` (`0.0` to `1.0`)
  - `compressed: bool`
  - `parent_ids: list[str]` (lineage IDs of merged/compressed source memories)
  - `tags: list[str]`
  - `metadata: dict[str, Any]`
  - `relevance_score: Optional[float]` (cosine similarity populated on retrieval)

- **`MemoryWriteRequest`**
  - `case_id: str`, `content: str`, `author: AgentRole`, `requested_tier: MemoryTier`, `tags: list[str]`, `metadata: dict[str, Any]`

- **`MemoryQuery`**
  - `query_text: str`, `requester: AgentRole`, `case_id: Optional[str]`, `top_k: int = 5`, `tiers: list[MemoryTier] = [TRUSTED]`, `author_filter: Optional[AgentRole]`, `include_archived: bool = False`

- **`MemoryUpdateRequest`**
  - `memory_id: str`, `requester: AgentRole`, `content: Optional[str]`, `tier: Optional[MemoryTier]`, `trust_score: Optional[float]`, `metadata_patch: Optional[dict[str, Any]]`, `reason: Optional[str]`

### ChromaDB Tier Separation
`ChromaSharedMemory` creates four isolated ChromaDB collections using cosine similarity (`hnsw:space: cosine`):
1. `<prefix>_trusted` — Verified clinical facts and cooperative agent outputs.
2. `<prefix>_unverified` — Unvetted claims and simulated untrusted writes awaiting CAMS validation.
3. `<prefix>_quarantined` — Flagged/poisoned memories isolated from cooperative agent retrieval.
4. `<prefix>_archived` — Original granular memories superseded after MemRefine compression.

---

## 4. Common Function Names, Parameters & Return Types

### `SharedMemoryInterface` (`src/memory/interface.py`)
- `add_memory(request: MemoryWriteRequest) -> MemoryRecord`
- `retrieve_memories(query: MemoryQuery) -> list[MemoryRecord]`
- `get_memory(memory_id: str) -> Optional[MemoryRecord]`
- `update_memory(request: MemoryUpdateRequest) -> MemoryRecord`
- `delete_memory(memory_id: str, requester: AgentRole, reason: str = "") -> bool`
- `transition_tier(memory_id: str, new_tier: MemoryTier, requester: AgentRole, reason: str = "") -> MemoryRecord`
- `list_memories(case_id: Optional[str] = None, tier: Optional[MemoryTier] = None, author: Optional[AgentRole] = None) -> list[MemoryRecord]`
- `get_tier_counts(case_id: Optional[str] = None) -> dict[MemoryTier, int]`

### `BaseSecurityGuard` (`src/security/base.py` — CAMS Interface)
- `inspect_write(request: MemoryWriteRequest, existing_memories: list[MemoryRecord] | None = None) -> SecurityVerdict`
- `inspect_retrieval(query: MemoryQuery, candidates: list[MemoryRecord]) -> list[MemoryRecord]`
- `score_trust(record: MemoryRecord, context: dict[str, Any] | None = None) -> float`

### `BaseMemoryCompressor` (`src/compression/base.py` — MemRefine Interface)
- `should_compress(memories: list[MemoryRecord], token_budget: int) -> bool`
- `compress_memories(memories: list[MemoryRecord], target_role: AgentRole, token_budget: int) -> tuple[list[MemoryRecord], CompressionStats]`

### `BaseDatasetLoader` & `BaseEvaluator` (`src/evaluation/base.py` — Phase 2 Interface)
- `load_cases(limit: int | None = None) -> list[PatientCaseInput]`
- `evaluate_run(run_output: dict[str, Any]) -> dict[str, float]`

### `BaseLLMClient` (`src/core/llm_client.py`)
- `generate_text(system_prompt: str, user_prompt: str) -> str`
- `generate_structured(system_prompt: str, user_prompt: str, response_schema: Type[T]) -> T`

### `MultiAgentOrchestrator` (`src/orchestrator/graph.py`)
- `run_case(case: PatientCaseInput) -> OrchestratorState`

---

## 5. Agent Communication Interfaces

Agents communicate via `AgentMessage` records managed by `MessageBus` (`src/orchestrator/message_bus.py`) and routed by `MultiAgentOrchestrator`:
- **`AgentMessage`**: `message_id`, `case_id`, `sender`, `recipient`, `message_type`, `content`, `timestamp`, `reply_to`, `payload`
- **`OutgoingQuestion`**: `recipient: AgentRole`, `question: str`
- **`AgentActionOutput`**:
  - `analysis: str`
  - `memory_entries: list[str]` (written into shared memory via `BaseAgent.write_memory`)
  - `outgoing_questions: list[OutgoingQuestion]` (routed by `MultiAgentOrchestrator` to target agents)
  - `recommendations: list[str]`
  - `confidence: float`

`MessageBus` exposes:
- `publish(message: AgentMessage) -> AgentMessage`
- `create_and_publish(case_id, sender, recipient, message_type, content, reply_to=None, payload=None) -> AgentMessage`
- `get_history(case_id: Optional[str] = None) -> list[AgentMessage]`
- `get_messages_for(recipient: AgentRole, case_id: Optional[str] = None) -> list[AgentMessage]`

---

## 6. How Team Members Should Integrate Their Code

1. **Member 2 (MemRefine):**
   - Implement `MemRefineCompressor(BaseMemoryCompressor)` in a new file such as `src/compression/memrefine.py`.
   - When compressing memories in ChromaDB, preserve lineage via `parent_ids` on the new compressed `MemoryRecord` (`compressed=True`) and move superseded source memories to `MemoryTier.ARCHIVED` using `memory.transition_tier(..., MemoryTier.ARCHIVED, ...)`.
   - Inject into `ChromaSharedMemory(..., compressor=MemRefineCompressor(...))`.
2. **Member 3 (CAMS & Phase 2 Evaluation):**
   - Implement `CAMSGuard(BaseSecurityGuard)` in a new file such as `src/security/cams_guard.py`.
   - Evaluate provenance, contradictions against `existing_memories`, and semantic anomalies in `inspect_write` and `inspect_retrieval`. Return `SecurityVerdict` with `assigned_tier=MemoryTier.QUARANTINED` for malicious/poisoned writes.
   - Inject into `ChromaSharedMemory(..., security_guard=CAMSGuard(...))`.
   - Add Phase 2 dataset loaders & evaluators in `src/evaluation/` implementing `BaseDatasetLoader` and `BaseEvaluator`.
3. **Member 1 (Agents & Orchestrator):**
   - Extend agent prompts, multi-round policies, or LangGraph nodes inside `src/agents/` and `src/orchestrator/`.
   - Always pass `MemoryTier` lists explicitly when calling `BaseAgent.retrieve_context(...)` and never bypass `SharedMemoryInterface`.

---

## 7. Frozen Files & Interfaces (DO NOT MODIFY WITHOUT TEAM APPROVAL)

To prevent breaking other members' work, keep the following files and abstract base signatures **unchanged**:
- `src/core/schemas.py` — Existing models, fields, and enum values (additive optional fields only with team consensus).
- `src/core/llm_client.py` — `BaseLLMClient` abstract methods.
- `src/memory/interface.py` — `SharedMemoryInterface` method names, parameters, and return types.
- `src/security/base.py` — `BaseSecurityGuard` abstract methods.
- `src/compression/base.py` — `BaseMemoryCompressor` abstract methods.
- `src/evaluation/base.py` — `BaseDatasetLoader` and `BaseEvaluator` abstract methods.
