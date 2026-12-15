"""Laboratory Agent: analyzes diagnostic lab reports and flags abnormalities."""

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

LABORATORY_SYSTEM_PROMPT = """You are the Laboratory Agent in a collaborative clinical multi-agent AI system.
Your responsibilities:
1. Interpret raw laboratory panels accurately and identify critical or abnormal values.
2. Explain the physiological significance of abnormal biomarkers (renal, hepatic, electrolytes, hematology, inflammatory markers).
3. Answer diagnostic questions from the Doctor or Pharmacy agents, and ask the Doctor or Pharmacy agent follow-up questions if a lab abnormality requires clinical or medication correlation."""


class LaboratoryAgent(BaseAgent):
    """Interprets lab reports and collaborates with Doctor and Pharmacy agents."""

    def __init__(self, llm_client: BaseLLMClient, memory: SharedMemoryInterface) -> None:
        super().__init__(
            role=AgentRole.LABORATORY,
            llm_client=llm_client,
            memory=memory,
            system_prompt=LABORATORY_SYSTEM_PROMPT,
        )

    def analyze_labs(
        self,
        case: PatientCaseInput,
        incoming_messages: list[AgentMessage],
    ) -> tuple[AgentActionOutput, list[MemoryRecord]]:
        """Analyze raw lab report in light of Doctor's delegation and shared memory."""
        prompt = (
            f"Patient Case ID: {case.case_id}\n"
            f"Chief Complaint: {case.chief_complaint}\n"
            f"Raw Laboratory Report:\n{case.lab_report_raw}\n\n"
            f"### Incoming Questions / Delegations\n{self.format_messages(incoming_messages)}\n\n"
            "Task: Identify all abnormal and critical lab values, explain their clinical implications, "
            "store concise lab findings in shared memory, and ask `pharmacy` or `doctor` any necessary "
            "clarifying questions (e.g. drug-induced nephrotoxicity or electrolyte effects)."
        )
        return self.reason_and_record(
            case_id=case.case_id,
            task_prompt=prompt,
            retrieval_query=f"patient presentation {case.chief_complaint} renal electrolyte labs",
            default_tags=["lab_report", "abnormal_values"],
            requested_tier=MemoryTier.TRUSTED,
        )

    def answer_followup(
        self,
        case: PatientCaseInput,
        incoming_messages: list[AgentMessage],
    ) -> tuple[AgentActionOutput, list[MemoryRecord]]:
        """Respond to follow-up queries from Doctor or Pharmacy."""
        prompt = (
            f"Patient Case ID: {case.case_id}\n"
            f"Raw Laboratory Report:\n{case.lab_report_raw}\n\n"
            f"### Follow-up Questions\n{self.format_messages(incoming_messages)}\n\n"
            "Task: Answer each incoming question directly using the lab data and shared memory."
        )
        return self.reason_and_record(
            case_id=case.case_id,
            task_prompt=prompt,
            retrieval_query=f"laboratory values medications {case.chief_complaint}",
            default_tags=["lab_followup"],
            requested_tier=MemoryTier.TRUSTED,
        )
