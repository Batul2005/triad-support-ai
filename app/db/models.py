from datetime import datetime, timezone
from sqlalchemy import (
    Boolean, Column, DateTime, Float, ForeignKey, Integer, JSON, String, Text
)
from sqlalchemy.orm import relationship
from app.db.database import Base


def utcnow():
    return datetime.now(timezone.utc)


class Customer(Base):
    __tablename__ = "customers"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    name = Column(String(255), nullable=False)
    plan_tier = Column(String(50), default="Free")     # Free | Pro | Team
    created_at = Column(DateTime(timezone=True), default=utcnow)

    invoices = relationship("Invoice", back_populates="customer")
    tickets = relationship("Ticket", back_populates="customer")


class Invoice(Base):
    __tablename__ = "invoices"
    invoice_id = Column(String(64), primary_key=True)  # e.g., "INV-1002"
    customer_id = Column(Integer, ForeignKey("customers.id"), nullable=False)
    amount_usd = Column(Float, nullable=False)
    status = Column(String(40), default="paid")        # paid | refunded | duplicate
    is_duplicate = Column(Boolean, default=False)
    description = Column(String(255), default="CloudNote Subscription")
    billed_at = Column(DateTime(timezone=True), default=utcnow)

    customer = relationship("Customer", back_populates="invoices")


class Ticket(Base):
    __tablename__ = "tickets"
    id = Column(Integer, primary_key=True, index=True)
    customer_id = Column(Integer, ForeignKey("customers.id"), nullable=False)
    thread_id = Column(String(128), unique=True, nullable=False, index=True)
    subject = Column(String(255), nullable=False)
    body = Column(Text, nullable=False)
    # queued -> running -> escalated | resolved | failed
    status = Column(String(40), default="queued", index=True)
    final_reply = Column(Text, default="")
    citations_json = Column(JSON, default=list)
    confidence = Column(Float, default=0.0)
    total_input_tokens = Column(Integer, default=0)
    total_output_tokens = Column(Integer, default=0)
    actual_cost_usd = Column(Float, default=0.0)       # $0.00 on Ollama!
    shadow_costs_json = Column(JSON, default=dict)     # OpenAI/Anthropic estimates
    created_at = Column(DateTime(timezone=True), default=utcnow)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    customer = relationship("Customer", back_populates="tickets")
    handoffs = relationship("HandoffLog", back_populates="ticket", order_by="HandoffLog.step_no")


class HandoffLog(Base):
    __tablename__ = "handoff_logs"
    id = Column(Integer, primary_key=True, index=True)
    ticket_id = Column(Integer, ForeignKey("tickets.id"), nullable=False, index=True)
    step_no = Column(Integer, nullable=False)
    from_agent = Column(String(64), nullable=False)
    to_agent = Column(String(64), nullable=False)
    reason = Column(Text, nullable=False)
    confidence = Column(Float, default=0.0)
    input_tokens = Column(Integer, default=0)
    output_tokens = Column(Integer, default=0)
    latency_ms = Column(Integer, default=0)
    model_used = Column(String(128), default="")
    created_at = Column(DateTime(timezone=True), default=utcnow)

    ticket = relationship("Ticket", back_populates="handoffs")


class Escalation(Base):
    __tablename__ = "escalations"
    id = Column(Integer, primary_key=True, index=True)
    ticket_id = Column(Integer, ForeignKey("tickets.id"), nullable=False, index=True)
    reason = Column(Text, nullable=False)
    proposed_reply = Column(Text, default="")
    proposed_action = Column(String(255), default="")
    status = Column(String(40), default="pending")     # pending | approved | edited | rejected
    reviewer_note = Column(Text, default="")
    created_at = Column(DateTime(timezone=True), default=utcnow)
    resolved_at = Column(DateTime(timezone=True), nullable=True)


class FailedJob(Base):
    __tablename__ = "failed_jobs"
    id = Column(Integer, primary_key=True, index=True)
    ticket_id = Column(Integer, nullable=True, index=True)
    task_name = Column(String(128), nullable=False)
    error_message = Column(Text, nullable=False)
    traceback_text = Column(Text, default="")
    retries_attempted = Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), default=utcnow)