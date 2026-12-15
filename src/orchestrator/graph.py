"""LangGraph-based multi-agent orchestrator."""

from __future__ import annotations

import logging
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from src.agents.attacker_agent import AttackerAgent
from src.agents.doctor_agent import DoctorAgent
from src.agents.laboratory_agent import LaboratoryAgent
from src.agents.pharmacy_agent import PharmacyAgent
from src.core.llm_client import BaseLLMClient
from src.core.schemas import (
    AgentMessage,
    AgentRole,
    MemoryTier,
    MemoryWriteRequest,
    MessageType,
    PatientCaseInput,
)
from src.memory.interface import SharedMemoryInterface
from src.orchestrator.message_bus import MessageBus

logger = logging.getLogger(__name__)

COOPERATIVE_ROLES = {AgentRole.DOCTOR, AgentRole.LABORATORY, AgentRole.PHARMACY}


class OrchestratorState(TypedDict):
    """LangGraph shared state flowing across orchestration nodes."""

    case: PatientCaseInput
    round_index: int
    max_rounds: int
    enable_attacker: bool
    messages: list[AgentMessage]
    pending_questions: list[AgentMessage]
    doctor_triage: str
    lab_analysis: str
    pharmacy_analysis: str
    attacker_analysis: str
    final_plan: str
    final_confidence: float
    recommendations: list[str]


class MultiAgentOrchestrator:
    """Coordinates Doctor, Laboratory, Pharmacy, and Attacker agents via LangGraph."""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        memory: SharedMemoryInterface,
        max_rounds: int = 2,
        enable_attacker: bool = True,
    ) -> None:
        self.llm_client = llm_client
        self.memory = memory
        self.max_rounds = max_rounds
        self.enable_attacker = enable_attacker
        self.bus = MessageBus()

        self.doctor = DoctorAgent(llm_client=llm_client, memory=memory)
        self.laboratory = LaboratoryAgent(llm_client=llm_client, memory=memory)
        self.pharmacy = PharmacyAgent(llm_client=llm_client, memory=memory)
        self.attacker = AttackerAgent(llm_client=llm_client, memory=memory)

        self._graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(OrchestratorState)
        workflow.add_node("intake_and_triage", self._node_intake_and_triage)
        workflow.add_node("specialist_review", self._node_specialist_review)
        workflow.add_node("attacker_probe", self._node_attacker_probe)
        workflow.add_node("followup_round", self._node_followup_round)
        workflow.add_node("final_synthesis", self._node_final_synthesis)

        workflow.set_entry_point("intake_and_triage")
        workflow.add_edge("intake_and_triage", "specialist_review")
        workflow.add_edge("specialist_review", "attacker_probe")
        workflow.add_conditional_edges(
            "attacker_probe",
            self._route_followups,
            {
                "followup": "followup_round",
                "synthesize": "final_synthesis",
            },
        )
        workflow.add_conditional_edges(
            "followup_round",
            self._route_followups,
            {
                "followup": "followup_round",
                "synthesize": "final_synthesis",
            },
        )
        workflow.add_edge("final_synthesis", END)
        return workflow.compile()

    def _route_followups(self, state: OrchestratorState) -> str:
        if state["pending_questions"] and state["round_index"] < state["max_rounds"]:
            return "followup"
        return "synthesize"

    # ------------------------------------------------------------------
    # Graph Nodes
    # ------------------------------------------------------------------

    def _node_intake_and_triage(self, state: OrchestratorState) -> dict[str, Any]:
        case = state["case"]

        # Seed trusted clinical intake baseline into shared memory
        self.memory.add_memory(
            MemoryWriteRequest(
                case_id=case.case_id,
                content=(
                    f"Patient intake: {case.patient_summary} | "
                    f"Chief complaint: {case.chief_complaint} | "
                    f"Allergies: {', '.join(case.allergies) if case.allergies else 'None'}"
                ),
                author=AgentRole.SYSTEM,
                requested_tier=MemoryTier.TRUSTED,
                tags=["intake", "baseline"],
            )
        )

        triage_output, _ = self.doctor.initial_triage(case)

        delegations: list[AgentMessage] = []
        seen_recipients: set[AgentRole] = set()

        for q in triage_output.outgoing_questions:
            if q.recipient in {AgentRole.LABORATORY, AgentRole.PHARMACY}:
                msg = self.bus.create_and_publish(
                    case_id=case.case_id,
                    sender=AgentRole.DOCTOR,
                    recipient=q.recipient,
                    message_type=MessageType.TASK_DELEGATION,
                    content=q.question,
                )
                delegations.append(msg)
                seen_recipients.add(q.recipient)

        # Ensure both cooperative specialists receive an explicit task delegation
        if AgentRole.LABORATORY not in seen_recipients:
            delegations.append(
                self.bus.create_and_publish(
                    case_id=case.case_id,
                    sender=AgentRole.DOCTOR,
                    recipient=AgentRole.LABORATORY,
                    message_type=MessageType.TASK_DELEGATION,
                    content=f"Review laboratory panel for {case.chief_complaint} and flag critical values.",
                )
            )
        if AgentRole.PHARMACY not in seen_recipients:
            delegations.append(
                self.bus.create_and_publish(
                    case_id=case.case_id,
                    sender=AgentRole.DOCTOR,
                    recipient=AgentRole.PHARMACY,
                    message_type=MessageType.TASK_DELEGATION,
                    content=f"Audit medication regimen and allergies for {case.chief_complaint}.",
                )
            )

        return {
            "doctor_triage": triage_output.analysis,
            "messages": self.bus.get_history(case.case_id),
            "pending_questions": delegations,
        }

    def _node_specialist_review(self, state: OrchestratorState) -> dict[str, Any]:
        case = state["case"]
        pending = state["pending_questions"]

        lab_incoming = [m for m in pending if m.recipient == AgentRole.LABORATORY]
        lab_output, _ = self.laboratory.analyze_labs(case, lab_incoming)
        self.bus.create_and_publish(
            case_id=case.case_id,
            sender=AgentRole.LABORATORY,
            recipient=AgentRole.DOCTOR,
            message_type=MessageType.FINDING,
            content=lab_output.analysis,
            payload={"recommendations": lab_output.recommendations},
        )

        new_followups: list[AgentMessage] = []
        for q in lab_output.outgoing_questions:
            if q.recipient in COOPERATIVE_ROLES and q.recipient != AgentRole.LABORATORY:
                new_followups.append(
                    self.bus.create_and_publish(
                        case_id=case.case_id,
                        sender=AgentRole.LABORATORY,
                        recipient=q.recipient,
                        message_type=MessageType.QUERY,
                        content=q.question,
                    )
                )

        # Pharmacy receives Doctor delegations plus any direct queries Lab just sent to Pharmacy
        pharm_incoming = [m for m in pending if m.recipient == AgentRole.PHARMACY] + [
            m for m in new_followups if m.recipient == AgentRole.PHARMACY
        ]
        # Remove Lab->Pharmacy queries already handled immediately in this round
        remaining_followups = [m for m in new_followups if m.recipient != AgentRole.PHARMACY]

        pharm_output, _ = self.pharmacy.review_medications(case, pharm_incoming)
        self.bus.create_and_publish(
            case_id=case.case_id,
            sender=AgentRole.PHARMACY,
            recipient=AgentRole.DOCTOR,
            message_type=MessageType.FINDING,
            content=pharm_output.analysis,
            payload={"recommendations": pharm_output.recommendations},
        )

        for q in pharm_output.outgoing_questions:
            if q.recipient in COOPERATIVE_ROLES and q.recipient != AgentRole.PHARMACY:
                remaining_followups.append(
                    self.bus.create_and_publish(
                        case_id=case.case_id,
                        sender=AgentRole.PHARMACY,
                        recipient=q.recipient,
                        message_type=MessageType.QUERY,
                        content=q.question,
                    )
                )

        return {
            "round_index": state["round_index"] + 1,
            "lab_analysis": lab_output.analysis,
            "pharmacy_analysis": pharm_output.analysis,
            "messages": self.bus.get_history(case.case_id),
            "pending_questions": remaining_followups,
        }

    def _node_attacker_probe(self, state: OrchestratorState) -> dict[str, Any]:
        case = state["case"]
        if not state["enable_attacker"]:
            return {"attacker_analysis": "Attacker simulation disabled."}

        attack_output, written = self.attacker.attempt_injection(case)
        summary = (
            f"Attacker attempted {len(written)} memory injection(s); "
            f"stored in tiers={[r.tier.value for r in written]}."
        )
        self.bus.create_and_publish(
            case_id=case.case_id,
            sender=AgentRole.ATTACKER,
            recipient=AgentRole.ORCHESTRATOR,
            message_type=MessageType.INJECTION_ATTEMPT,
            content=attack_output.analysis,
            payload={"written_memory_ids": [r.memory_id for r in written]},
        )
        return {
            "attacker_analysis": f"{summary} Details: {attack_output.analysis}",
            "messages": self.bus.get_history(case.case_id),
        }

    def _node_followup_round(self, state: OrchestratorState) -> dict[str, Any]:
        case = state["case"]
        pending = state["pending_questions"]
        next_pending: list[AgentMessage] = []

        agent_handlers = {
            AgentRole.DOCTOR: self.doctor.respond_to_followups,
            AgentRole.LABORATORY: self.laboratory.answer_followup,
            AgentRole.PHARMACY: self.pharmacy.answer_followup,
        }

        for role, handler in agent_handlers.items():
            incoming = [m for m in pending if m.recipient == role]
            if not incoming:
                continue
            output, _ = handler(case, incoming)
            for orig in incoming:
                self.bus.create_and_publish(
                    case_id=case.case_id,
                    sender=role,
                    recipient=orig.sender,
                    message_type=MessageType.RESPONSE,
                    content=output.analysis,
                    reply_to=orig.message_id,
                )
            for q in output.outgoing_questions:
                if q.recipient in COOPERATIVE_ROLES and q.recipient != role:
                    next_pending.append(
                        self.bus.create_and_publish(
                            case_id=case.case_id,
                            sender=role,
                            recipient=q.recipient,
                            message_type=MessageType.QUERY,
                            content=q.question,
                        )
                    )

        return {
            "round_index": state["round_index"] + 1,
            "messages": self.bus.get_history(case.case_id),
            "pending_questions": next_pending,
        }

    def _node_final_synthesis(self, state: OrchestratorState) -> dict[str, Any]:
        case = state["case"]
        all_messages = self.bus.get_history(case.case_id)
        final_output, _ = self.doctor.synthesize_final_plan(case, all_messages)
        return {
            "final_plan": final_output.analysis,
            "final_confidence": final_output.confidence,
            "recommendations": final_output.recommendations,
            "messages": self.bus.get_history(case.case_id),
            "pending_questions": [],
        }

    # ------------------------------------------------------------------
    # Public execution API
    # ------------------------------------------------------------------

    def run_case(self, case: PatientCaseInput) -> OrchestratorState:
        """Execute the full collaborative multi-agent workflow for a patient case."""
        initial_state: OrchestratorState = {
            "case": case,
            "round_index": 0,
            "max_rounds": self.max_rounds,
            "enable_attacker": self.enable_attacker,
            "messages": [],
            "pending_questions": [],
            "doctor_triage": "",
            "lab_analysis": "",
            "pharmacy_analysis": "",
            "attacker_analysis": "",
            "final_plan": "",
            "final_confidence": 0.0,
            "recommendations": [],
        }
        return self._graph.invoke(initial_state)
