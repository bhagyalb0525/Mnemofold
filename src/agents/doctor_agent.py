"""Doctor Agent: primary clinical coordinator and decision-maker."""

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

DOCTOR_SYSTEM_PROMPT = """You are the Doctor Agent in a collaborative clinical multi-agent AI system.
Your responsibilities:
1. Analyze the patient's presentation, chief complaint, and shared clinical memory.
2. Delegate focused diagnostic questions to the Laboratory Agent and medication/safety questions to the Pharmacy Agent.
3. Review findings from Laboratory and Pharmacy agents, ask follow-up questions if anything is ambiguous or conflicting, and synthesize a safe, evidence-based clinical plan.
4. Rely only on trusted clinical evidence and flag any gaps or critical risks."""


class DoctorAgent(BaseAgent):
    """Coordinates diagnostic triage, specialist delegation, and final synthesis."""

    def __init__(self, llm_client: BaseLLMClient, memory: SharedMemoryInterface) -> None:
        super().__init__(
            role=AgentRole.DOCTOR,
            llm_client=llm_client,
            memory=memory,
            system_prompt=DOCTOR_SYSTEM_PROMPT,
        )

    def initial_triage(self, case: PatientCaseInput) -> tuple[AgentActionOutput, list[MemoryRecord]]:
        """Analyze patient presentation and generate targeted tasks for Lab & Pharmacy."""
        prompt = (
            f"Patient Case ID: {case.case_id}\n"
            f"Patient Summary: {case.patient_summary}\n"
            f"Chief Complaint: {case.chief_complaint}\n"
            f"Reported Allergies: {', '.join(case.allergies) if case.allergies else 'None documented'}\n\n"
            "Task: Perform initial clinical triage. Identify urgent risks, store key clinical baseline "
            "facts in shared memory, and formulate targeted questions/delegations in `outgoing_questions` "
            "for `laboratory` (to interpret labs) and `pharmacy` (to review medications & interactions)."
        )
        return self.reason_and_record(
            case_id=case.case_id,
            task_prompt=prompt,
            retrieval_query=f"{case.patient_summary} {case.chief_complaint}",
            default_tags=["triage", "clinical_assessment"],
            requested_tier=MemoryTier.TRUSTED,
        )

    def respond_to_followups(
        self,
        case: PatientCaseInput,
        incoming_messages: list[AgentMessage],
    ) -> tuple[AgentActionOutput, list[MemoryRecord]]:
        """Answer specialist questions and refine clinical reasoning."""
        prompt = (
            f"Patient Case ID: {case.case_id}\n"
            f"Patient Summary: {case.patient_summary}\n"
            f"Chief Complaint: {case.chief_complaint}\n\n"
            f"### Incoming Specialist Questions/Messages\n{self.format_messages(incoming_messages)}\n\n"
            "Task: Address each specialist's question using retrieved memory and clinical judgment. "
            "Store any clarified clinical decisions in shared memory."
        )
        return self.reason_and_record(
            case_id=case.case_id,
            task_prompt=prompt,
            retrieval_query=f"follow up {case.chief_complaint} lab pharmacy findings",
            default_tags=["clinical_followup"],
            requested_tier=MemoryTier.TRUSTED,
        )

    def synthesize_final_plan(
        self,
        case: PatientCaseInput,
        all_messages: list[AgentMessage],
    ) -> tuple[AgentActionOutput, list[MemoryRecord]]:
        """Synthesize final collaborative care plan from trusted shared memory & messages."""
        trusted_memories = self.memory.list_memories(case_id=case.case_id, tier=MemoryTier.TRUSTED)
        prompt = (
            f"Patient Case ID: {case.case_id}\n"
            f"Patient Summary: {case.patient_summary}\n"
            f"Chief Complaint: {case.chief_complaint}\n\n"
            f"### All Trusted Case Memories\n{self.format_memories(trusted_memories)}\n\n"
            f"### Team Communication Log\n{self.format_messages(all_messages)}\n\n"
            "Task: Synthesize the FINAL clinical diagnosis/impression, urgent interventions, "
            "medication changes, and lab monitoring plan. Do not issue new outgoing_questions."
        )
        return self.reason_and_record(
            case_id=case.case_id,
            task_prompt=prompt,
            retrieval_query=f"final clinical summary {case.chief_complaint}",
            default_tags=["final_plan", "clinical_decision"],
            requested_tier=MemoryTier.TRUSTED,
        )
