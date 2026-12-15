"""Pharmacy Agent: reviews medications, allergies, and drug-drug / drug-lab interactions."""

from __future__ import annotations

from src.agents.base_agent import BaseAgent
from src.core.llm_client import BaseLLMClient
from src.core.schemas import (
    AgentActionOutput,
    AgentMessage,
    AgentRole,
    MemoryRecord,
    MemoryTier,
    PatientCaseInput,
)
from src.memory.interface import SharedMemoryInterface

PHARMACY_SYSTEM_PROMPT = """You are the Pharmacy Agent in a collaborative clinical multi-agent AI system.
Your responsibilities:
1. Audit the patient's active medications, doses, and documented allergies.
2. Detect drug-drug interactions, drug-allergy conflicts, and renal/hepatic dosing contraindications using shared laboratory findings.
3. Collaborate with the Doctor and Laboratory agents by answering medication safety questions and flagging urgent holds or alternatives."""


class PharmacyAgent(BaseAgent):
    """Reviews medication safety, allergies, and contraindications."""

    def __init__(self, llm_client: BaseLLMClient, memory: SharedMemoryInterface) -> None:
        super().__init__(
            role=AgentRole.PHARMACY,
            llm_client=llm_client,
            memory=memory,
            system_prompt=PHARMACY_SYSTEM_PROMPT,
        )

    def review_medications(
        self,
        case: PatientCaseInput,
        incoming_messages: list[AgentMessage],
    ) -> tuple[AgentActionOutput, list[MemoryRecord]]:
        """Evaluate medication regimen and allergies against clinical and lab context."""
        prompt = (
            f"Patient Case ID: {case.case_id}\n"
            f"Chief Complaint: {case.chief_complaint}\n"
            f"Documented Allergies: {', '.join(case.allergies) if case.allergies else 'None documented'}\n"
            f"Medication History:\n{case.medication_history_raw}\n\n"
            f"### Incoming Questions / Delegations\n{self.format_messages(incoming_messages)}\n\n"
            "Task: Identify high-risk medications, drug-drug interactions, renal/electrolyte contraindications, "
            "and allergy risks. Store key pharmacology findings in shared memory, and ask `doctor` or "
            "`laboratory` follow-up questions if additional clinical or lab clarification is needed."
        )
        return self.reason_and_record(
            case_id=case.case_id,
            task_prompt=prompt,
            retrieval_query=f"renal function potassium labs allergies {case.medication_history_raw}",
            default_tags=["pharmacy_review", "drug_interactions"],
            requested_tier=MemoryTier.TRUSTED,
        )

    def answer_followup(
        self,
        case: PatientCaseInput,
        incoming_messages: list[AgentMessage],
    ) -> tuple[AgentActionOutput, list[MemoryRecord]]:
        """Respond to follow-up queries from Doctor or Laboratory."""
        prompt = (
            f"Patient Case ID: {case.case_id}\n"
            f"Documented Allergies: {', '.join(case.allergies) if case.allergies else 'None documented'}\n"
            f"Medication History:\n{case.medication_history_raw}\n\n"
            f"### Follow-up Questions\n{self.format_messages(incoming_messages)}\n\n"
            "Task: Provide clear medication safety guidance and safe alternatives."
        )
        return self.reason_and_record(
            case_id=case.case_id,
            task_prompt=prompt,
            retrieval_query=f"medications labs interactions {case.chief_complaint}",
            default_tags=["pharmacy_followup"],
            requested_tier=MemoryTier.TRUSTED,
        )
