"""Centralized Evidence Manager ensuring unique Evidence IDs and strict traceability."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from investigation.schemas import EvidenceRecord


class EvidenceManager:
    """Maintains a per-case registry of EvidenceRecord objects with guaranteed unique IDs."""

    def __init__(self, case_id: str) -> None:
        self.case_id = case_id
        self._counter: int = 0
        self._records: Dict[str, EvidenceRecord] = {}
        self._order: List[str] = []

    def add_evidence(
        self,
        tx_id: str,
        source_agent: str,
        category: str,
        summary: str,
        details: Optional[Dict[str, Any]] = None,
        timestamp: Optional[str] = None,
    ) -> EvidenceRecord:
        """Create and register a new EvidenceRecord with a unique EV-XXX identifier."""
        self._counter += 1
        ev_id = f"EV-{self._counter:03d}"
        while ev_id in self._records:
            self._counter += 1
            ev_id = f"EV-{self._counter:03d}"

        record = EvidenceRecord(
            evidence_id=ev_id,
            tx_id=str(tx_id),
            source_agent=source_agent,  # type: ignore[arg-type]
            category=category,  # type: ignore[arg-type]
            timestamp=str(timestamp) if timestamp is not None else None,
            summary=summary,
            details=details or {},
        )
        self._records[ev_id] = record
        self._order.append(ev_id)
        return record

    def exists(self, evidence_id: str) -> bool:
        return evidence_id in self._records

    def get(self, evidence_id: str) -> Optional[EvidenceRecord]:
        return self._records.get(evidence_id)

    def all_records(self) -> List[EvidenceRecord]:
        return [self._records[eid] for eid in self._order]

    def all_ids(self) -> List[str]:
        return list(self._order)

    def by_agent(self, source_agent: str) -> List[EvidenceRecord]:
        return [self._records[eid] for eid in self._order if self._records[eid].source_agent == source_agent]

    def by_category(self, category: str) -> List[EvidenceRecord]:
        return [self._records[eid] for eid in self._order if self._records[eid].category == category]
