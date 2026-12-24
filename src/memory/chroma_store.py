"""ChromaDB implementation of SharedMemoryInterface with tier isolation."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import chromadb

from src.compression.base import BaseMemoryCompressor, PlaceholderMemoryCompressor
from src.core.schemas import (
    AgentRole,
    MemoryQuery,
    MemoryRecord,
    MemoryTier,
    MemoryUpdateRequest,
    MemoryWriteRequest,
    new_id,
    utc_now,
)
from src.memory.embeddings import (
    BaseEmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
)
from src.memory.interface import SharedMemoryInterface
from src.security.base import BaseSecurityGuard, PlaceholderSecurityGuard

logger = logging.getLogger(__name__)


class ChromaSharedMemory(SharedMemoryInterface):
    """Shared memory backed by ChromaDB with separate collections per MemoryTier.

    Separating `trusted`, `unverified`, `quarantined`, and `archived` into distinct
    ChromaDB collections ensures strict isolation during vector retrieval and clean
    lifecycle transitions.
    """

    def __init__(
        self,
        persist_directory: Optional[str | Path] = "./data/chroma_db",
        collection_prefix: str = "mnemofold_shared_memory",
        embedding_provider: Optional[BaseEmbeddingProvider] = None,
        security_guard: Optional[BaseSecurityGuard] = None,
        compressor: Optional[BaseMemoryCompressor] = None,
        in_memory: bool = False,
    ) -> None:
        self.collection_prefix = collection_prefix
        self.embedding_provider = embedding_provider or SentenceTransformerEmbeddingProvider()
        self.security_guard = security_guard or PlaceholderSecurityGuard()
        self.compressor = compressor or PlaceholderMemoryCompressor()

        if in_memory or persist_directory is None:
            self._client = chromadb.EphemeralClient()
        else:
            path = Path(persist_directory)
            path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(path))

        self._collections = {
            tier: self._client.get_or_create_collection(
                name=f"{self.collection_prefix}_{tier.value}",
                metadata={"hnsw:space": "cosine", "tier": tier.value},
            )
            for tier in MemoryTier
        }

    # ------------------------------------------------------------------
    # Serialization helpers (Chroma metadata values must be primitives)
    # ------------------------------------------------------------------

    @staticmethod
    def _record_to_chroma_metadata(record: MemoryRecord) -> dict[str, Any]:
        return {
            "case_id": record.case_id,
            "author": record.author.value,
            "tier": record.tier.value,
            "timestamp": record.timestamp.isoformat(),
            "updated_at": record.updated_at.isoformat() if record.updated_at else "",
            "trust_score": float(record.trust_score),
            "compressed": bool(record.compressed),
            "parent_ids_json": json.dumps(record.parent_ids),
            "tags_json": json.dumps(record.tags),
            "extra_metadata_json": json.dumps(record.metadata),
        }

    @staticmethod
    def _chroma_to_record(
        memory_id: str,
        document: str,
        meta: dict[str, Any],
        relevance_score: Optional[float] = None,
    ) -> MemoryRecord:
        updated_raw = meta.get("updated_at") or ""
        return MemoryRecord(
            memory_id=memory_id,
            case_id=str(meta["case_id"]),
            content=document,
            author=AgentRole(str(meta["author"])),
            tier=MemoryTier(str(meta["tier"])),
            timestamp=datetime.fromisoformat(str(meta["timestamp"])),
            updated_at=datetime.fromisoformat(updated_raw) if updated_raw else None,
            trust_score=float(meta.get("trust_score", 0.5)),
            compressed=bool(meta.get("compressed", False)),
            parent_ids=json.loads(str(meta.get("parent_ids_json", "[]"))),
            tags=json.loads(str(meta.get("tags_json", "[]"))),
            metadata=json.loads(str(meta.get("extra_metadata_json", "{}"))),
            relevance_score=relevance_score,
        )

    @staticmethod
    def _build_where_filter(
        case_id: Optional[str] = None,
        author: Optional[AgentRole] = None,
    ) -> Optional[dict[str, Any]]:
        clauses: list[dict[str, Any]] = []
        if case_id is not None:
            clauses.append({"case_id": case_id})
        if author is not None:
            clauses.append({"author": author.value})

        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    def _locate_record(self, memory_id: str) -> tuple[MemoryTier, MemoryRecord] | tuple[None, None]:
        for tier, collection in self._collections.items():
            res = collection.get(ids=[memory_id], include=["documents", "metadatas"])
            ids = res.get("ids") or []
            if ids:
                doc = (res.get("documents") or [""])[0]
                meta = (res.get("metadatas") or [{}])[0]
                return tier, self._chroma_to_record(memory_id, doc, meta)
        return None, None

    # ------------------------------------------------------------------
    # SharedMemoryInterface implementation
    # ------------------------------------------------------------------

    def add_memory(self, request: MemoryWriteRequest) -> MemoryRecord:
        existing_for_case = self.list_memories(case_id=request.case_id)
        verdict = self.security_guard.inspect_write(request, existing_memories=existing_for_case)
        if not verdict.allowed:
            raise PermissionError(f"Memory write rejected by security guard: {verdict.reason}")

        enriched_metadata = dict(request.metadata)
        if verdict.risk_flags:
            enriched_metadata["security_risk_flags"] = verdict.risk_flags
            enriched_metadata["security_reason"] = verdict.reason

        record = MemoryRecord(
            memory_id=new_id(),
            case_id=request.case_id,
            content=request.content,
            author=request.author,
            tier=verdict.assigned_tier,
            timestamp=utc_now(),
            trust_score=verdict.trust_score,
            tags=list(request.tags),
            metadata=enriched_metadata,
        )

        embedding = self.embedding_provider.embed_text(record.content)
        collection = self._collections[record.tier]
        collection.add(
            ids=[record.memory_id],
            embeddings=[embedding],
            documents=[record.content],
            metadatas=[self._record_to_chroma_metadata(record)],
        )
        logger.debug(
            "Added memory %s by %s into tier=%s (case=%s)",
            record.memory_id,
            record.author.value,
            record.tier.value,
            record.case_id,
        )
        return record

    def add_record(self, record: MemoryRecord) -> MemoryRecord:
        """Persist a pre-built MemoryRecord directly, preserving tier, compressed, and parent_ids."""
        embedding = self.embedding_provider.embed_text(record.content)
        collection = self._collections[record.tier]
        collection.add(
            ids=[record.memory_id],
            embeddings=[embedding],
            documents=[record.content],
            metadatas=[self._record_to_chroma_metadata(record)],
        )
        logger.debug(
            "Added pre-built record %s into tier=%s (compressed=%s, parents=%d)",
            record.memory_id,
            record.tier.value,
            record.compressed,
            len(record.parent_ids),
        )
        return record

    def retrieve_memories(self, query: MemoryQuery) -> list[MemoryRecord]:
        target_tiers = list(dict.fromkeys(query.tiers))
        if not query.include_archived and MemoryTier.ARCHIVED in target_tiers:
            target_tiers = [t for t in target_tiers if t != MemoryTier.ARCHIVED]

        if not target_tiers:
            return []

        query_embedding = self.embedding_provider.embed_text(query.query_text)
        where_filter = self._build_where_filter(
            case_id=query.case_id,
            author=query.author_filter,
        )

        candidates: list[MemoryRecord] = []
        for tier in target_tiers:
            collection = self._collections[tier]
            count = collection.count()
            if count == 0:
                continue

            n_results = min(query.top_k, count)
            query_kwargs: dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": n_results,
                "include": ["documents", "metadatas", "distances"],
            }
            if where_filter is not None:
                query_kwargs["where"] = where_filter

            res = collection.query(**query_kwargs)
            ids_batch = (res.get("ids") or [[]])[0]
            docs_batch = (res.get("documents") or [[]])[0]
            metas_batch = (res.get("metadatas") or [[]])[0]
            dists_batch = (res.get("distances") or [[]])[0]

            for mem_id, doc, meta, dist in zip(ids_batch, docs_batch, metas_batch, dists_batch):
                # Chroma cosine distance is in [0, 2]; similarity = 1 - distance
                similarity = round(max(0.0, 1.0 - float(dist)), 4)
                candidates.append(
                    self._chroma_to_record(
                        memory_id=mem_id,
                        document=doc,
                        meta=meta,
                        relevance_score=similarity,
                    )
                )

        # Sort by relevance descending, then trust_score descending
        candidates.sort(
            key=lambda r: (r.relevance_score or 0.0, r.trust_score),
            reverse=True,
        )
        candidates = candidates[: query.top_k]

        # Security guard retrieval hook (CAMS extension point)
        safe_candidates = self.security_guard.inspect_retrieval(query, candidates)

        # Compression hook (MemRefine extension point; default budget is large placeholder)
        if self.compressor.should_compress(safe_candidates, token_budget=4096):
            safe_candidates, _ = self.compressor.compress_memories(
                safe_candidates,
                target_role=query.requester,
                token_budget=4096,
            )

        # Increment per-requester read counts for TRUSTED results only
        req_key = query.requester.value
        for rec in safe_candidates:
            if rec.tier == MemoryTier.TRUSTED:
                counts = dict(rec.metadata.get("read_counts", {}))
                counts[req_key] = int(counts.get(req_key, 0)) + 1
                rec.metadata["read_counts"] = counts
                self._collections[MemoryTier.TRUSTED].update(
                    ids=[rec.memory_id],
                    metadatas=[self._record_to_chroma_metadata(rec)],
                )

        return safe_candidates

    def get_memory(self, memory_id: str) -> Optional[MemoryRecord]:
        _, record = self._locate_record(memory_id)
        return record

    def update_memory(self, request: MemoryUpdateRequest) -> MemoryRecord:
        current_tier, existing = self._locate_record(request.memory_id)
        if existing is None or current_tier is None:
            raise KeyError(f"Memory record '{request.memory_id}' not found.")

        new_content = request.content if request.content is not None else existing.content
        new_tier = request.tier if request.tier is not None else existing.tier
        new_trust = request.trust_score if request.trust_score is not None else existing.trust_score

        new_metadata = dict(existing.metadata)
        if request.metadata_patch:
            new_metadata.update(request.metadata_patch)
        if request.reason:
            history = list(new_metadata.get("audit_log", []))
            history.append(
                {
                    "timestamp": utc_now().isoformat(),
                    "requester": request.requester.value,
                    "reason": request.reason,
                    "from_tier": current_tier.value,
                    "to_tier": new_tier.value,
                }
            )
            new_metadata["audit_log"] = history

        updated = existing.model_copy(
            update={
                "content": new_content,
                "tier": new_tier,
                "trust_score": new_trust,
                "updated_at": utc_now(),
                "metadata": new_metadata,
            }
        )

        embedding = self.embedding_provider.embed_text(updated.content)
        chroma_meta = self._record_to_chroma_metadata(updated)

        if new_tier != current_tier:
            self._collections[current_tier].delete(ids=[updated.memory_id])
            self._collections[new_tier].add(
                ids=[updated.memory_id],
                embeddings=[embedding],
                documents=[updated.content],
                metadatas=[chroma_meta],
            )
        else:
            self._collections[current_tier].update(
                ids=[updated.memory_id],
                embeddings=[embedding],
                documents=[updated.content],
                metadatas=[chroma_meta],
            )

        return updated

    def delete_memory(
        self,
        memory_id: str,
        requester: AgentRole,
        reason: str = "",
    ) -> bool:
        current_tier, existing = self._locate_record(memory_id)
        if existing is None or current_tier is None:
            return False

        self._collections[current_tier].delete(ids=[memory_id])
        logger.info(
            "Deleted memory %s from tier=%s by %s (reason=%s)",
            memory_id,
            current_tier.value,
            requester.value,
            reason or "unspecified",
        )
        return True

    def transition_tier(
        self,
        memory_id: str,
        new_tier: MemoryTier,
        requester: AgentRole,
        reason: str = "",
    ) -> MemoryRecord:
        return self.update_memory(
            MemoryUpdateRequest(
                memory_id=memory_id,
                requester=requester,
                tier=new_tier,
                reason=reason or f"Tier transition to {new_tier.value}",
            )
        )

    def list_memories(
        self,
        case_id: Optional[str] = None,
        tier: Optional[MemoryTier] = None,
        author: Optional[AgentRole] = None,
    ) -> list[MemoryRecord]:
        tiers_to_scan = [tier] if tier is not None else list(MemoryTier)
        where_filter = self._build_where_filter(case_id=case_id, author=author)
        records: list[MemoryRecord] = []

        for t in tiers_to_scan:
            collection = self._collections[t]
            if collection.count() == 0:
                continue
            get_kwargs: dict[str, Any] = {"include": ["documents", "metadatas"]}
            if where_filter is not None:
                get_kwargs["where"] = where_filter
            res = collection.get(**get_kwargs)
            ids = res.get("ids") or []
            docs = res.get("documents") or []
            metas = res.get("metadatas") or []
            for mem_id, doc, meta in zip(ids, docs, metas):
                records.append(self._chroma_to_record(mem_id, doc, meta))

        records.sort(key=lambda r: r.timestamp)
        return records

    def get_tier_counts(self, case_id: Optional[str] = None) -> dict[MemoryTier, int]:
        counts: dict[MemoryTier, int] = {}
        for tier in MemoryTier:
            if case_id is None:
                counts[tier] = self._collections[tier].count()
            else:
                counts[tier] = len(self.list_memories(case_id=case_id, tier=tier))
        return counts
