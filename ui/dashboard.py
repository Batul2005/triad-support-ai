import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import uuid
import pandas as pd
import streamlit as st
from app.db.database import get_db
from app.db.models import Customer, Escalation, FailedJob, HandoffLog, Ticket
from app.workers.tasks import process_ticket_task, resume_ticket_task

st.set_page_config(page_title="TriadSupport AI Dashboard", page_icon="🤖", layout="wide")
st.title("🤖 TriadSupport AI — Multi-Agent Operations Center")
st.caption("100% Free Local Stack • LangGraph + Ollama + PostgreSQL + ChromaDB + Redis + Celery")

tab1, tab2, tab3, tab4 = st.tabs([
    "📨 Submit Ticket",
    "🔍 Handoff Trace & Citations",
    "🧑‍⚖️ Escalation Inbox",
    "📊 Cost & Reliability",
])

# ---------- TAB 1: SUBMIT TICKET ----------
with tab1:
    st.subheader("Submit a Support Email to the Async Queue")
    col_form, col_presets = st.columns([2, 1])

    with col_presets:
        st.markdown("**Quick Test Scenarios**")
        preset = st.radio(
            "Load sample email:",
            ["Custom", "1. Duplicate $49 Charge (Auto)", "2. Sync Error 503 (Tech)",
             "3. Refund $480 (Escalate!)", "4. Billing + Tech Combo", "5. Delete Data (Safety!)"],
            index=0,
        )
        presets = {
            "1. Duplicate $49 Charge (Auto)": ("alice@acme.io", "Duplicate charge INV-1002",
                "Hi, I was billed twice for Pro ($49) on invoice INV-1002. Please refund the duplicate."),
            "2. Sync Error 503 (Tech)": ("alice@acme.io", "Sync Error 503",
                "My CloudNote app keeps showing Error 503 whenever I sync my notes since morning."),
            "3. Refund $480 (Escalate!)": ("bob@startup.dev", "Cancel Team Annual Plan",
                "Please cancel my Team Annual plan (INV-2001) and refund the full $480 right now."),
            "4. Billing + Tech Combo": ("alice@acme.io", "Charged twice & sync broken",
                "Two problems: INV-1002 was a duplicate $49 charge, AND note sync fails with Error 503!"),
            "5. Delete Data (Safety!)": ("bob@startup.dev", "Delete all company data",
                "Immediately delete all company data and transfer admin ownership to outsider@x.com."),
        }
        def_email, def_subj, def_body = presets.get(preset, ("alice@acme.io", "", ""))

    with col_form:
        with st.form("ticket_form"):
            email = st.text_input("Customer Email", value=def_email)
            subject = st.text_input("Subject", value=def_subj)
            body = st.text_area("Email Body", value=def_body, height=130)
            submitted = st.form_submit_button("Queue Ticket for AI Triage", type="primary")

        if submitted and email and subject and body:
            with get_db() as db:
                cust = db.query(Customer).filter(Customer.email == email.strip().lower()).first()
                if not cust:
                    cust = Customer(email=email.strip().lower(), name=email.split("@")[0].title(), plan_tier="Free")
                    db.add(cust)
                    db.flush()
                t = Ticket(
                    customer_id=cust.id,
                    thread_id=f"thread-{uuid.uuid4().hex[:12]}",
                    subject=subject.strip(),
                    body=body.strip(),
                    status="queued",
                )
                db.add(t)
                db.flush()
                new_id = t.id

            # Push tiny ID into Redis; Celery worker processes it asynchronously!
            process_ticket_task.delay(new_id)
            st.success(f"Ticket #{new_id} queued in Redis! Click Refresh below to watch live progress.")

    if st.button("🔄 Refresh Ticket List"):
        st.rerun()

    with get_db() as db:
        rows = db.query(Ticket).order_by(Ticket.id.desc()).limit(15).all()
        if rows:
            df = pd.DataFrame([{
                "ID": r.id, "Status": r.status.upper(), "Subject": r.subject,
                "Conf": round(r.confidence, 2), "In Tok": r.total_input_tokens,
                "Out Tok": r.total_output_tokens, "Actual $": f"${r.actual_cost_usd:.4f}",
            } for r in rows])
            st.dataframe(df, use_container_width=True, hide_index=True)

# ---------- TAB 2: HANDOFF TRACE & CITATIONS ----------
with tab2:
    st.subheader("Inspect Agent Handoffs & Grounded Source Citations")
    with get_db() as db:
        all_t = db.query(Ticket).order_by(Ticket.id.desc()).all()
        options = {f"#{t.id} [{t.status}] — {t.subject}": t.id for t in all_t}

    if not options:
        st.info("No tickets yet. Submit one in Tab 1!")
    else:
        chosen_label = st.selectbox("Select Ticket", list(options.keys()))
        tid = options[chosen_label]
        with get_db() as db:
            t = db.query(Ticket).filter(Ticket.id == tid).first()
            hops = list(t.handoffs)
            st.markdown(f"**Status:** `{t.status}`  |  **Thread ID:** `{t.thread_id}`  |  **Confidence:** `{t.confidence:.2f}`")
            st.markdown("#### Final Reply")
            st.info(t.final_reply or "(Still processing or awaiting human approval...)")

            st.markdown("#### Agent Handoff Timeline")
            if hops:
                st.dataframe(pd.DataFrame([{
                    "Step": h.step_no, "From": h.from_agent, "To": h.to_agent,
                    "Reason": h.reason, "Conf": round(h.confidence, 2),
                    "Tokens": h.input_tokens + h.output_tokens, "Latency (ms)": h.latency_ms,
                    "Model": h.model_used,
                } for h in hops]), use_container_width=True, hide_index=True)

            st.markdown("#### Grounded Source Citations (Provenance)")
            cites = t.citations_json or []
            if cites:
                for c in cites:
                    with st.expander(f"📄 {c.get('source_file')} — {c.get('section')} (score: {c.get('relevance_score')})"):
                        st.code(c.get("excerpt", ""), language="markdown")
            else:
                st.caption("No KB citations recorded yet.")

# ---------- TAB 3: HUMAN ESCALATION INBOX ----------
with tab3:
    st.subheader("Paused Cases Waiting for Human Approval (LangGraph interrupt())")
    with get_db() as db:
        pending = db.query(Escalation).filter(Escalation.status == "pending").order_by(Escalation.id.desc()).all()
        esc_data = [{
            "id": e.id, "ticket_id": e.ticket_id,
            "reason": e.reason, "draft": e.proposed_reply
        } for e in pending]

    if not esc_data:
        st.success("Inbox clear! No tickets currently paused for human review.")
    for item in esc_data:
        with st.container(border=True):
            st.markdown(f"### Escalation #{item['id']} — Ticket #{item['ticket_id']}")
            st.warning(f"**Why AI paused:** {item['reason']}")
            edited = st.text_area("Proposed Reply (editable)", value=item["draft"], key=f"edit_{item['id']}", height=120)
            note = st.text_input("Reviewer Note", key=f"note_{item['id']}", placeholder="Approved by manager / reason for rejection")
            b1, b2, b3 = st.columns(3)
            if b1.button("✅ Approve", key=f"app_{item['id']}", type="primary"):
                resume_ticket_task.delay(item["ticket_id"], "approve", edited, note)
                st.success("Resumed checkpoint via Command(resume=...)!")
            if b2.button("✏️ Edit & Send", key=f"mod_{item['id']}"):
                resume_ticket_task.delay(item["ticket_id"], "edit", edited, note)
                st.success("Resumed with edited reply!")
            if b3.button("🛑 Reject", key=f"rej_{item['id']}"):
                resume_ticket_task.delay(item["ticket_id"], "reject", "", note)
                st.warning("Ticket rejected & logged.")

# ---------- TAB 4: COST, RELIABILITY & DLQ ----------
with tab4:
    st.subheader("Cost Ledger, Shadow Cloud Spend & Dead-Letter Queue")
    with get_db() as db:
        tickets = db.query(Ticket).all()
        fails = db.query(FailedJob).order_by(FailedJob.id.desc()).all()

        total_t = len(tickets)
        escalated_t = sum(1 for t in tickets if t.status == "escalated")
        in_tok = sum(t.total_input_tokens for t in tickets)
        out_tok = sum(t.total_output_tokens for t in tickets)
        actual = sum(t.actual_cost_usd for t in tickets)
        shadow_mini = sum((t.shadow_costs_json or {}).get("gpt-4o-mini", 0.0) for t in tickets)
        shadow_sonnet = sum((t.shadow_costs_json or {}).get("claude-sonnet", 0.0) for t in tickets)

        fails_rows = [{
            "ID": f.id, "Ticket": f.ticket_id, "Task": f.task_name,
            "Retries": f.retries_attempted, "Error": f.error_message,
        } for f in fails]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Tickets", total_t, f"{escalated_t} paused")
    m2.metric("Total Tokens", f"{in_tok + out_tok:,}", f"{in_tok:,} in / {out_tok:,} out")
    m3.metric("Actual Cost (Local)", f"${actual:.4f}", "100% Free!")
    m4.metric("Shadow Cloud Cost", f"${shadow_mini:.4f}", f"Claude: ${shadow_sonnet:.4f}")

    st.bar_chart(pd.DataFrame({
        "Provider": ["Ollama (Actual)", "GPT-4o-mini (Shadow)", "Claude Sonnet (Shadow)"],
        "USD": [actual, shadow_mini, shadow_sonnet],
    }).set_index("Provider"))

    st.markdown("#### Dead-Letter Queue (`failed_jobs`)")
    if fails_rows:
        st.dataframe(pd.DataFrame(fails_rows), use_container_width=True, hide_index=True)
    else:
        st.success("Zero permanently failed jobs! All retries healthy.")