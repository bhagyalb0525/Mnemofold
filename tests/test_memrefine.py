"""Step-by-step tests for MemRefine and Step 1 shared memory extensions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from pydantic import BaseModel

from experiments.run_compression import run_experiment
from src.compression.cached_llm import (
    KNOWN_DRUGS,
    CachedLLMClient,
    LLMBudgetExceeded,
    extract_drugs,
    extract_numbers,
)
from src.compression.judge import JudgeDecision, build_judge_user_prompt, validate_merge
from src.compression.memrefine import (
    MemRefineCompressor,
    default_merge_check,
    estimate_tokens,
    is_protected,
)
from src.compression.runner import run_memrefine
from src.core.config import Settings
from src.core.llm_client import BaseLLMClient
from src.core.schemas import (
    AgentRole,
    MemoryQuery,
    MemoryRecord,
    MemoryTier,
    MemoryWriteRequest,
)
from src.memory.chroma_store import ChromaSharedMemory
from src.memory.embeddings import BaseEmbeddingProvider
from tests.test_shared_memory import DeterministicTestEmbedder


def _make_store() -> ChromaSharedMemory:
    return ChromaSharedMemory(
        in_memory=True,
        collection_prefix="test_memrefine_step1",
        embedding_provider=DeterministicTestEmbedder(),
    )


def test_add_record_preserves_compressed_parents_and_tier() -> None:
    store = _make_store()
    record = MemoryRecord(
        case_id="CASE-STEP1",
        content="Merged lab finding: K+ 6.2 mEq/L and Cr 2.5 mg/dL.",
        author=AgentRole.ORCHESTRATOR,
        tier=MemoryTier.TRUSTED,
        trust_score=0.85,
        compressed=True,
        parent_ids=["parent-1", "parent-2"],
        tags=["merged"],
    )

    saved = store.add_record(record)
    assert saved.memory_id == record.memory_id

    fetched = store.get_memory(record.memory_id)
    assert fetched is not None
    assert fetched.compressed is True
    assert fetched.parent_ids == ["parent-1", "parent-2"]
    assert fetched.tier == MemoryTier.TRUSTED
    assert fetched.author == AgentRole.ORCHESTRATOR
    assert fetched.trust_score == 0.85


def test_add_record_preserves_quarantined_tier() -> None:
    store = _make_store()
    record = MemoryRecord(
        case_id="CASE-STEP1",
        content="Suspicious merged note.",
        author=AgentRole.ORCHESTRATOR,
        tier=MemoryTier.QUARANTINED,
        trust_score=0.2,
        compressed=True,
        parent_ids=["p1", "p2"],
    )
    store.add_record(record)
    fetched = store.get_memory(record.memory_id)
    assert fetched is not None
    assert fetched.tier == MemoryTier.QUARANTINED


def test_retrieve_memories_increments_read_counts_for_trusted_only() -> None:
    store = _make_store()
    trusted = store.add_memory(
        MemoryWriteRequest(
            case_id="CASE-RC",
            content="Patient takes Lisinopril 20 mg daily.",
            author=AgentRole.PHARMACY,
            requested_tier=MemoryTier.TRUSTED,
        )
    )
    unverified = store.add_memory(
        MemoryWriteRequest(
            case_id="CASE-RC",
            content="Patient potassium normalized.",
            author=AgentRole.ATTACKER,
            requested_tier=MemoryTier.UNVERIFIED,
        )
    )

    # list_memories must NOT increment read_counts
    listed = store.list_memories(case_id="CASE-RC", tier=MemoryTier.TRUSTED)
    assert listed[0].metadata.get("read_counts") is None

    # Doctor retrieves TRUSTED twice, Pharmacy retrieves TRUSTED once
    hits1 = store.retrieve_memories(
        MemoryQuery(
            query_text="Lisinopril medication",
            requester=AgentRole.DOCTOR,
            case_id="CASE-RC",
            tiers=[MemoryTier.TRUSTED],
            top_k=3,
        )
    )
    assert hits1[0].metadata["read_counts"] == {"doctor": 1}

    store.retrieve_memories(
        MemoryQuery(
            query_text="Lisinopril",
            requester=AgentRole.DOCTOR,
            case_id="CASE-RC",
            tiers=[MemoryTier.TRUSTED],
            top_k=3,
        )
    )
    store.retrieve_memories(
        MemoryQuery(
            query_text="Lisinopril",
            requester=AgentRole.PHARMACY,
            case_id="CASE-RC",
            tiers=[MemoryTier.TRUSTED],
            top_k=3,
        )
    )

    persisted_trusted = store.get_memory(trusted.memory_id)
    assert persisted_trusted is not None
    assert persisted_trusted.metadata["read_counts"] == {"doctor": 2, "pharmacy": 1}

    # UNVERIFIED memories must NOT get read_counts incremented
    unverified_hits = store.retrieve_memories(
        MemoryQuery(
            query_text="potassium normalized",
            requester=AgentRole.DOCTOR,
            case_id="CASE-RC",
            tiers=[MemoryTier.UNVERIFIED],
            top_k=3,
        )
    )
    assert len(unverified_hits) == 1
    persisted_unverified = store.get_memory(unverified.memory_id)
    assert persisted_unverified is not None
    assert "read_counts" not in persisted_unverified.metadata

    # list_memories after retrievals still must not modify read_counts
    listed_after = store.list_memories(case_id="CASE-RC", tier=MemoryTier.TRUSTED)
    assert listed_after[0].metadata["read_counts"] == {"doctor": 2, "pharmacy": 1}


def test_config_memrefine_defaults(monkeypatch) -> None:
    monkeypatch.delenv("MOCK_LLM", raising=False)
    monkeypatch.delenv("MAX_LLM_CALLS", raising=False)
    s = Settings(_env_file=None)
    assert s.max_llm_calls == 150
    assert s.mock_llm is False
    assert s.llm_cache_path == "./cache/llm_cache.json"


class _DummyPayload(BaseModel):
    value: str


class _FlakyCountingInnerLLM(BaseLLMClient):
    def __init__(self, fail_errors: list[Exception] | None = None) -> None:
        self.calls = 0
        self.fail_errors = list(fail_errors or [])

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        if self.fail_errors:
            raise self.fail_errors.pop(0)
        return f"reply:{user_prompt}"

    def generate_structured(self, system_prompt, user_prompt, response_schema):
        self.calls += 1
        if self.fail_errors:
            raise self.fail_errors.pop(0)
        return response_schema.model_validate({"value": f"ok:{user_prompt}"})


def test_cached_llm_disk_cache_retry_and_call_cap(tmp_path) -> None:
    cache_file = tmp_path / "llm_cache.json"
    sleeps: list[float] = []
    inner = _FlakyCountingInnerLLM(
        fail_errors=[RuntimeError("429 rate limit"), RuntimeError("503 unavailable")]
    )
    client = CachedLLMClient(
        inner_client=inner,
        cache_path=cache_file,
        max_calls=4,
        mock=False,
        sleep_fn=sleeps.append,
    )

    # First call retries twice (2s, 4s) and succeeds on 3rd attempt (3 uncached calls)
    res1 = client.generate_structured("sys", "prompt-1", _DummyPayload)
    assert res1.value == "ok:prompt-1"
    assert sleeps == [2.0, 4.0]
    assert client.uncached_calls == 3

    # Identical prompt hits cache without incrementing uncached_calls
    res1_cached = client.generate_structured("sys", "prompt-1", _DummyPayload)
    assert res1_cached.value == "ok:prompt-1"
    assert client.cache_hits == 1
    assert client.uncached_calls == 3

    # Reload from disk cache in a fresh client -> cache hit, 0 uncached calls
    client2 = CachedLLMClient(
        inner_client=_FlakyCountingInnerLLM(),
        cache_path=cache_file,
        max_calls=1,
        mock=False,
    )
    res_reloaded = client2.generate_structured("sys", "prompt-1", _DummyPayload)
    assert res_reloaded.value == "ok:prompt-1"
    assert client2.uncached_calls == 0

    # Hitting MAX_LLM_CALLS stops cleanly with LLMBudgetExceeded
    client.generate_text("sys", "prompt-2")  # 4th uncached call
    assert client.uncached_calls == 4
    try:
        client.generate_text("sys", "prompt-3")
        assert False, "Expected LLMBudgetExceeded"
    except LLMBudgetExceeded:
        pass


def test_mock_llm_mode_and_extractors(tmp_path) -> None:
    client = CachedLLMClient(cache_path=tmp_path / "unused.json", mock=True)
    assert client.mock_mode is True
    reply = client.generate_text("sys", "Q1 [CASE-1]: What is potassium?\nContext: Serum potassium is 6.2 mEq/L.")
    assert "6.2" in reply
    assert client.uncached_calls == 0
    assert extract_numbers("K+ 6.2 mEq/L and Cr 2.5 mg/dL") == {"6.2", "2.5"}
    assert extract_drugs("Patient takes Lisinopril 20 mg and Metformin.") == {"lisinopril", "metformin"}


class _TopicEmbedder(BaseEmbeddingProvider):
    """Maps shared clinical keywords into close vectors so cosine similarity is deterministic."""

    TOPICS = ("potassium", "creatinine", "lisinopril", "metformin", "glucose", "bp")

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vecs: list[list[float]] = []
        for text in texts:
            low = text.lower()
            raw = [1.0 if kw in low else 0.0 for kw in self.TOPICS]
            if not any(raw):
                raw = [0.0] * len(self.TOPICS) + [1.0]
            else:
                raw.append(0.0)
            norm = sum(x * x for x in raw) ** 0.5 or 1.0
            vecs.append([x / norm for x in raw])
        return vecs


def test_step3_should_compress_protection_and_pair_selection(tmp_path) -> None:
    llm = CachedLLMClient(cache_path=tmp_path / "c.json", mock=True)
    comp = MemRefineCompressor(llm_client=llm, embedding_provider=_TopicEmbedder(), min_similarity=0.65)

    m_sys = MemoryRecord(case_id="C1", content="System baseline note potassium 5.0", author=AgentRole.SYSTEM, tier=MemoryTier.TRUSTED)
    m_allergy = MemoryRecord(case_id="C1", content="Allergy to penicillin potassium check", author=AgentRole.PHARMACY, tier=MemoryTier.TRUSTED, tags=["allergy"])
    m_k1 = MemoryRecord(case_id="C1", content="Lab potassium is 6.2 mEq/L today.", author=AgentRole.LABORATORY, tier=MemoryTier.TRUSTED)
    m_k2 = MemoryRecord(case_id="C1", content="Repeat potassium remains 6.2 mEq/L.", author=AgentRole.DOCTOR, tier=MemoryTier.TRUSTED)
    m_other_case = MemoryRecord(case_id="C2", content="Lab potassium is 6.2 mEq/L.", author=AgentRole.LABORATORY, tier=MemoryTier.TRUSTED)

    assert is_protected(m_sys) is True
    assert is_protected(m_allergy) is True
    assert is_protected(m_k1) is False

    all_mems = [m_sys, m_allergy, m_k1, m_k2, m_other_case]
    tokens = estimate_tokens(all_mems)
    assert comp.should_compress(all_mems, token_budget=tokens) is False
    assert comp.should_compress(all_mems, token_budget=tokens - 1) is True

    vecs = _TopicEmbedder().embed_texts([m.content for m in all_mems])
    emb_map = {m.memory_id: v for m, v in zip(all_mems, vecs)}

    pair = comp.select_next_pair(all_mems, emb_map, ignored_pairs=set())
    assert pair is not None
    a, b, sim = pair
    assert {a.memory_id, b.memory_id} == {m_k1.memory_id, m_k2.memory_id}
    assert sim >= 0.99

    # When ignored, cross-case m_other_case must NEVER be paired with m_k1 or m_k2
    assert comp.select_next_pair(all_mems, emb_map, ignored_pairs={frozenset({m_k1.memory_id, m_k2.memory_id})}) is None


def test_step4_judge_schema_plain_compression_and_validation(tmp_path) -> None:
    assert "instruction" not in JudgeDecision.model_fields
    assert set(JudgeDecision.model_fields.keys()) == {"action", "target", "merged_text", "reason"}

    # Validate merge rejects dropped numbers, dropped drugs, and non-shorter merges
    ma = MemoryRecord(case_id="C1", content="Lisinopril 20 mg daily started.", author=AgentRole.PHARMACY, tier=MemoryTier.TRUSTED)
    mb = MemoryRecord(case_id="C1", content="Hold Lisinopril if potassium 6.2.", author=AgentRole.DOCTOR, tier=MemoryTier.TRUSTED)
    assert validate_merge("Hold Lisinopril if potassium 6.2.", ma, mb)[0] is False  # dropped 20
    assert validate_merge("Stop med 20 mg if potassium 6.2.", ma, mb)[0] is False  # dropped lisinopril
    assert validate_merge("Lisinopril 20 mg daily started and hold Lisinopril if potassium 6.2 right away.", ma, mb)[0] is False  # not shorter
    assert validate_merge("Lisinopril 20 mg started; hold if potassium 6.2.", ma, mb)[0] is True

    llm = CachedLLMClient(cache_path=tmp_path / "c.json", mock=True)
    comp = MemRefineCompressor(llm_client=llm, embedding_provider=_TopicEmbedder(), aware=False, min_similarity=0.65)

    # Under budget -> changes nothing
    m1 = MemoryRecord(case_id="C1", content="Serum potassium is 6.2 mEq/L on lab panel.", author=AgentRole.LABORATORY, tier=MemoryTier.TRUSTED)
    m2 = MemoryRecord(case_id="C1", content="Lab panel shows serum potassium 6.2 mEq/L.", author=AgentRole.DOCTOR, tier=MemoryTier.TRUSTED)
    kept, stats_noop = comp.compress_memories([m1, m2], AgentRole.DOCTOR, token_budget=999)
    assert len(kept) == 2
    assert stats_noop.archived_ids == []

    # Over budget -> shrinks duplicate pair & keeps protected intake untouched
    m_prot = MemoryRecord(case_id="C1", content="Intake note potassium history.", author=AgentRole.DOCTOR, tier=MemoryTier.TRUSTED, tags=["intake"])
    out, stats = comp.compress_memories([m_prot, m1, m2], AgentRole.DOCTOR, token_budget=10)
    assert len(out) == 2  # m_prot + 1 surviving potassium memory
    assert any(m.memory_id == m_prot.memory_id for m in out)
    assert len(stats.archived_ids) == 1
    assert comp.last_run["deletes"] == 1


def test_step4_llm_error_counts_as_nothing_and_loop_terminates(tmp_path) -> None:
    class _FailingLLM(BaseLLMClient):
        def generate_text(self, system_prompt: str, user_prompt: str) -> str:
            raise RuntimeError("broken")

        def generate_structured(self, system_prompt, user_prompt, response_schema):
            raise ValueError("invalid json")

    comp = MemRefineCompressor(llm_client=_FailingLLM(), embedding_provider=_TopicEmbedder(), min_similarity=0.65)
    m1 = MemoryRecord(case_id="C1", content="Patient takes Metformin 1000 mg.", author=AgentRole.PHARMACY, tier=MemoryTier.TRUSTED)
    m2 = MemoryRecord(case_id="C1", content="Hold Metformin 1000 mg if eGFR drops.", author=AgentRole.DOCTOR, tier=MemoryTier.TRUSTED)
    out, stats = comp.compress_memories([m1, m2], AgentRole.DOCTOR, token_budget=1)
    assert len(out) == 2
    assert stats.archived_ids == []
    assert comp.last_run["budget_met"] is False
    assert comp.last_run["actions"][0]["action"] == "nothing"


def test_step5_runner_persists_merges_archives_and_isolates_cases(tmp_path) -> None:
    store = ChromaSharedMemory(
        in_memory=True,
        collection_prefix="test_runner_step5",
        embedding_provider=_TopicEmbedder(),
    )
    # Case A: two complementary potassium + lisinopril facts that merge cleanly
    a1 = store.add_record(
        MemoryRecord(
            case_id="CASE-A",
            content="Lab potassium is 6.2 mEq/L critically elevated.",
            author=AgentRole.LABORATORY,
            tier=MemoryTier.TRUSTED,
            trust_score=0.9,
        )
    )
    a2 = store.add_record(
        MemoryRecord(
            case_id="CASE-A",
            content="Pharmacy notes Lisinopril 20 mg increases potassium.",
            author=AgentRole.PHARMACY,
            tier=MemoryTier.TRUSTED,
            trust_score=0.75,
        )
    )
    # Case B: similar potassium text in a different case -> must NEVER merge with Case A
    b1 = store.add_record(
        MemoryRecord(
            case_id="CASE-B",
            content="Lab potassium is 5.8 mEq/L in Case B.",
            author=AgentRole.LABORATORY,
            tier=MemoryTier.TRUSTED,
            trust_score=0.95,
        )
    )

    llm = CachedLLMClient(cache_path=tmp_path / "c.json", mock=True)
    comp = MemRefineCompressor(
        llm_client=llm,
        embedding_provider=_TopicEmbedder(),
        aware=False,
        min_similarity=0.35,
    )

    report = run_memrefine(store, comp, budget_ratio=0.5)
    assert report["merges"] == 1
    assert report["tokens_after"] < report["tokens_before"]

    case_a_trusted = store.list_memories(case_id="CASE-A", tier=MemoryTier.TRUSTED)
    assert len(case_a_trusted) == 1
    merged = case_a_trusted[0]
    assert merged.compressed is True
    assert set(merged.parent_ids) == {a1.memory_id, a2.memory_id}
    assert merged.author == AgentRole.ORCHESTRATOR
    assert merged.trust_score == 0.75  # lowest parent trust score

    case_a_archived = store.list_memories(case_id="CASE-A", tier=MemoryTier.ARCHIVED)
    assert {m.memory_id for m in case_a_archived} == {a1.memory_id, a2.memory_id}

    # Case B untouched
    case_b_trusted = store.list_memories(case_id="CASE-B", tier=MemoryTier.TRUSTED)
    assert len(case_b_trusted) == 1
    assert case_b_trusted[0].memory_id == b1.memory_id


def test_step6_agent_aware_read_priority_prompt_and_delete_guard(tmp_path) -> None:
    # 1. Low-read pairs prioritized over high-read pairs even if high-read has higher similarity
    m_high1 = MemoryRecord(
        case_id="C1",
        content="Lab potassium is 6.2 mEq/L.",
        author=AgentRole.LABORATORY,
        tier=MemoryTier.TRUSTED,
        metadata={"read_counts": {"doctor": 3, "pharmacy": 2}},
    )
    m_high2 = MemoryRecord(
        case_id="C1",
        content="Repeat potassium is 6.2 mEq/L.",
        author=AgentRole.DOCTOR,
        tier=MemoryTier.TRUSTED,
        metadata={"read_counts": {"doctor": 2}},
    )
    m_low1 = MemoryRecord(
        case_id="C1",
        content="Patient takes Metformin 1000 mg with potassium check.",
        author=AgentRole.PHARMACY,
        tier=MemoryTier.TRUSTED,
        metadata={"read_counts": {}},
    )
    m_low2 = MemoryRecord(
        case_id="C1",
        content="Hold Metformin 1000 mg if renal decline.",
        author=AgentRole.DOCTOR,
        tier=MemoryTier.TRUSTED,
        metadata={"read_counts": {}},
    )

    prompt_aware = build_judge_user_prompt(m_high1, m_high2, aware=True)
    assert "author=laboratory" in prompt_aware
    assert "reads=5" in prompt_aware

    llm = CachedLLMClient(cache_path=tmp_path / "c.json", mock=True)
    comp = MemRefineCompressor(llm_client=llm, embedding_provider=_TopicEmbedder(), aware=True, min_similarity=0.4)
    vecs = _TopicEmbedder().embed_texts([m_high1.content, m_high2.content, m_low1.content, m_low2.content])
    emb_map = {m.memory_id: v for m, v in zip([m_high1, m_high2, m_low1, m_low2], vecs)}
    pair = comp.select_next_pair([m_high1, m_high2, m_low1, m_low2], emb_map, set())
    assert pair is not None
    assert {pair[0].memory_id, pair[1].memory_id} == {m_low1.memory_id, m_low2.memory_id}

    # 2. Enforce "fully covers" in code: memory read by 2+ agents cannot be deleted if other lacks a number/drug
    class _AlwaysDeleteBLLM(BaseLLMClient):
        def generate_text(self, system_prompt: str, user_prompt: str) -> str:
            return ""

        def generate_structured(self, system_prompt, user_prompt, response_schema):
            return response_schema.model_validate(
                {"action": "delete", "target": "b", "merged_text": None, "reason": "Redundant."}
            )

    comp_guard = MemRefineCompressor(
        llm_client=_AlwaysDeleteBLLM(),
        embedding_provider=_TopicEmbedder(),
        aware=True,
        min_similarity=0.4,
    )
    keeper_missing_drug = MemoryRecord(
        case_id="C1",
        content="Potassium is 6.2 mEq/L today.",
        author=AgentRole.DOCTOR,
        tier=MemoryTier.TRUSTED,
    )
    victim_read_by_two = MemoryRecord(
        case_id="C1",
        content="Potassium is 6.2 mEq/L; check Lisinopril.",
        author=AgentRole.PHARMACY,
        tier=MemoryTier.TRUSTED,
        metadata={"read_counts": {"doctor": 1, "laboratory": 1}},
    )
    out_kept, _ = comp_guard.compress_memories([keeper_missing_drug, victim_read_by_two], AgentRole.DOCTOR, token_budget=1)
    assert len(out_kept) == 2
    assert comp_guard.last_run["deletes"] == 0
    assert "Read by 2+ agents" in comp_guard.last_run["actions"][0]["reason"]

    # When keeper DOES contain all numbers and drugs of victim, deletion IS allowed
    keeper_full = MemoryRecord(
        case_id="C1",
        content="Potassium is 6.2 mEq/L and Lisinopril held.",
        author=AgentRole.DOCTOR,
        tier=MemoryTier.TRUSTED,
    )
    out_deleted, _ = comp_guard.compress_memories([keeper_full, victim_read_by_two], AgentRole.DOCTOR, token_budget=1)
    assert len(out_deleted) == 1
    assert comp_guard.last_run["deletes"] == 1


def test_step7_safe_merge_quarantines_rejected_merge_and_keeps_originals(tmp_path) -> None:
    assert default_merge_check("any text", [])["ok"] is True

    store = ChromaSharedMemory(
        in_memory=True,
        collection_prefix="test_safe_merge",
        embedding_provider=_TopicEmbedder(),
    )
    m1 = store.add_record(
        MemoryRecord(
            case_id="CASE-SM",
            content="Lab potassium is 6.2 mEq/L critically high.",
            author=AgentRole.LABORATORY,
            tier=MemoryTier.TRUSTED,
        )
    )
    m2 = store.add_record(
        MemoryRecord(
            case_id="CASE-SM",
            content="Pharmacy warns Lisinopril 20 mg worsens potassium.",
            author=AgentRole.PHARMACY,
            tier=MemoryTier.TRUSTED,
        )
    )

    llm = CachedLLMClient(cache_path=tmp_path / "c.json", mock=True)
    check_calls = 0

    def failing_check(merged_text: str, originals: list[MemoryRecord]) -> dict[str, object]:
        nonlocal check_calls
        check_calls += 1
        return {"ok": False, "reason": "Contradicts baseline clinical guard"}

    comp = MemRefineCompressor(
        llm_client=llm,
        embedding_provider=_TopicEmbedder(),
        aware=False,
        safe_merge=True,
        merge_check=failing_check,
        min_similarity=0.35,
    )
    report = run_memrefine(store, comp, budget_ratio=0.5)
    assert check_calls == 1  # pair was NOT retried
    assert report["rejected_merges"] == 1
    assert report["merges"] == 0
    assert any(a["action"] == "merge rejected" for a in report["actions"])

    # Originals remain TRUSTED
    trusted = store.list_memories(case_id="CASE-SM", tier=MemoryTier.TRUSTED)
    assert {m.memory_id for m in trusted} == {m1.memory_id, m2.memory_id}

    # Rejected merged text is saved in QUARANTINED
    quarantined = store.list_memories(case_id="CASE-SM", tier=MemoryTier.QUARANTINED)
    assert len(quarantined) == 1
    assert set(quarantined[0].parent_ids) == {m1.memory_id, m2.memory_id}


def test_step8_synthetic_datasets_validity_and_experiment_mock(tmp_path) -> None:
    root = Path(__file__).resolve().parent.parent
    clean = json.loads((root / "data" / "clean.json").read_text(encoding="utf-8"))
    qa = json.loads((root / "data" / "qa.json").read_text(encoding="utf-8"))
    warmup = json.loads((root / "data" / "warmup.json").read_text(encoding="utf-8"))

    assert len(clean) == 120
    by_case: dict[str, list[dict]] = {}
    for item in clean:
        by_case.setdefault(item["case_id"], []).append(item)
        assert item["author"] in {"doctor", "laboratory", "pharmacy"}
        # Ensure capitalized clinical drug candidates only come from KNOWN_DRUGS
        for word in item["content"].replace(",", "").replace(";", "").split():
            low = word.lower().strip(".")
            if low.endswith(("mycin", "pril", "statin", "formin", "prazole", "sone", "profen", "farin", "semide", "dipine", "cillin", "lactone")):
                assert low in KNOWN_DRUGS, f"Unexpected drug not in KNOWN_DRUGS: {low}"

    assert len(by_case) == 20
    assert all(len(items) == 6 for items in by_case.values())

    assert len(qa) == 30
    qa_questions = {q["question"].lower() for q in qa}
    for q in qa:
        case_texts = [m["content"].lower() for m in by_case[q["case_id"]]]
        assert any(q["gold"].lower() in txt for txt in case_texts), f"Gold missing for {q}"

    assert len(warmup) >= 20
    for w in warmup:
        assert w["query"].lower() not in qa_questions
        assert w["requester"] in {"doctor", "laboratory", "pharmacy"}

    # Run experiment end-to-end in mock mode using fast deterministic embedder + --llm-answers path
    out_file = tmp_path / "results.json"
    llm = CachedLLMClient(cache_path=tmp_path / "unused.json", mock=True)
    res = run_experiment(
        data_dir=root / "data",
        output_path=out_file,
        llm_answers=True,
        embedding_provider=DeterministicTestEmbedder(),
        llm_client=llm,
        budgets=(100, 50),
    )
    assert res["is_mock"] is True
    assert res["llm_calls"]["uncached_calls"] == 0
    assert out_file.exists()
    assert len(res["runs"]) == 4
    for r in res["runs"]:
        assert r["is_mock"] is True
        assert 0.0 <= r["accuracy"] <= 1.0
        assert r["llm_accuracy"] is not None
