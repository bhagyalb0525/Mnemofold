"""Structured agent-to-agent message bus for tracking and routing communication."""

from __future__ import annotations

from typing import Optional

from src.core.schemas import AgentMessage, AgentRole, MessageType


class MessageBus:
    """In-memory message ledger used by the orchestrator during a case run."""

    def __init__(self) -> None:
        self._history: list[AgentMessage] = []

    def publish(self, message: AgentMessage) -> AgentMessage:
        """Record a message on the bus and return it."""
        self._history.append(message)
        return message

    def create_and_publish(
        self,
        case_id: str,
        sender: AgentRole,
        recipient: AgentRole,
        message_type: MessageType,
        content: str,
        reply_to: Optional[str] = None,
        payload: Optional[dict] = None,
    ) -> AgentMessage:
        """Construct, record, and return an AgentMessage."""
        msg = AgentMessage(
            case_id=case_id,
            sender=sender,
            recipient=recipient,
            message_type=message_type,
            content=content,
            reply_to=reply_to,
            payload=payload or {},
        )
        return self.publish(msg)

    def get_history(self, case_id: Optional[str] = None) -> list[AgentMessage]:
        """Return all recorded messages, optionally filtered by case_id."""
        if case_id is None:
            return list(self._history)
        return [m for m in self._history if m.case_id == case_id]

    def get_messages_for(
        self,
        recipient: AgentRole,
        case_id: Optional[str] = None,
    ) -> list[AgentMessage]:
        """Return messages addressed to a specific agent."""
        return [
            m
            for m in self.get_history(case_id=case_id)
            if m.recipient == recipient
        ]
