"""DiagPilot web app: upload a JSONL log, click Diagnose, then ask follow-up questions.

Run locally:  streamlit run streamlit_app.py
"""
import tempfile
import hmac
import logging
from pathlib import Path
from types import SimpleNamespace

import streamlit as st

from diagpilot import agent_plan, agent_react, baseline, followup, llm
from diagpilot.evaluate import check_evidence
from diagpilot.parser import LogTooLargeError, load_log

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
SESSION_MODEL_CALL_LIMIT = 20
LOGGER = logging.getLogger(__name__)

METHODS = {
    "Plan-and-Execute agent": "plan",
    "ReAct agent": "react",
    "Rule baseline (no AI)": "baseline",
}


def read_uploaded_log(uploaded_file):
    """Save the upload to a temporary file and read it with the existing parser."""
    if uploaded_file.size > MAX_UPLOAD_BYTES:
        raise ValueError("Upload exceeds the 10 MB limit.")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / Path(uploaded_file.name).name
        path.write_bytes(uploaded_file.getvalue())
        return load_log(path)


def get_client():
    """Create the LLM client once per session. Returns None if no API key is set."""
    if "client" not in st.session_state:
        try:
            st.session_state.client = llm.make_client()
        except RuntimeError:
            st.session_state.client = None
        except Exception:
            st.session_state.client = None
            st.warning("Could not initialize the model client. The rule baseline remains available.")
    return st.session_state.client


class SessionCallLimitError(RuntimeError):
    """The current browser session has reached its model-call guardrail."""


def limit_client_for_session(client):
    """Wrap model requests with a per-session call guardrail, not a global quota."""
    class LimitedCompletions:
        def create(self, **kwargs):
            used = st.session_state.get("model_calls_used", 0)
            if used >= SESSION_MODEL_CALL_LIMIT:
                raise SessionCallLimitError("session model-call limit reached")
            st.session_state.model_calls_used = used + 1
            return client.chat.completions.create(**kwargs)

    return SimpleNamespace(chat=SimpleNamespace(completions=LimitedCompletions()))


def password_matches(configured, candidate):
    """Compare a supplied password without timing-sensitive string equality."""
    if not isinstance(configured, str) or not configured or not isinstance(candidate, str):
        return False
    return hmac.compare_digest(configured.encode("utf-8"), candidate.encode("utf-8"))


def configured_demo_password():
    """Read only the demo password from Streamlit Secrets; never echo it."""
    try:
        value = st.secrets.get("DIAGPILOT_DEMO_PASSWORD")
    except Exception:
        return None
    return value if isinstance(value, str) and value else None


def require_demo_authentication():
    password = configured_demo_password()
    if password is None:
        st.error("Demo access is disabled: configure DIAGPILOT_DEMO_PASSWORD in Streamlit Secrets.")
        return False
    if st.session_state.get("demo_authenticated"):
        return True
    with st.form("demo_authentication"):
        candidate = st.text_input("Demo password", type="password")
        submitted = st.form_submit_button("Unlock demo")
    if submitted:
        if password_matches(password, candidate):
            st.session_state.demo_authenticated = True
            st.rerun()
        else:
            st.warning("Incorrect password.")
    return False


def run_diagnosis(method, log, client):
    """Call the existing baseline or agent on the parsed log."""
    if method == "baseline":
        return baseline.diagnose(log)
    if method == "react":
        return agent_react.diagnose(log, client)
    return agent_plan.diagnose(log, client)


def run_diagnosis_safely(method, log, client):
    """Keep transient agent/provider failures inside the Streamlit page."""
    try:
        return run_diagnosis(method, log, client)
    except Exception as exc:
        LOGGER.error("DiagPilot diagnosis runtime failure (error_type=%s)", type(exc).__name__)
        st.error("Diagnosis failed. Check the model connection or try the rule baseline.")
        return None


def report_diagnosis_failure(result):
    """Log bounded failure metadata without logging prompts, telemetry, or exception text."""
    stats = result.get("stats") or {}
    api_error = stats.get("api_error") or {}
    stopped_reason = result.get("stopped_reason", "unknown")
    failure_type = stats.get("failure_type") or api_error.get("failure_type", "unknown")
    error_type = api_error.get("error_type", "none")
    status = api_error.get("http_status")
    code = api_error.get("error_code")
    invalid_submits = stats.get("invalid_submits", 0)
    LOGGER.warning(
        "DiagPilot agent incomplete (stopped_reason=%s failure_type=%s error_type=%s "
        "http_status=%s error_code=%s invalid_submits=%s)",
        stopped_reason, failure_type, error_type, status, code, invalid_submits,
    )
    if stopped_reason == "api_error":
        st.error("The model service request failed. No diagnosis was produced.")
    elif failure_type == "invalid_diagnosis_schema":
        st.error("The agent's diagnosis submissions failed local schema validation before its call limit.")
    elif stopped_reason == "model_call_limit":
        st.error("The model call limit was reached before a valid diagnosis was submitted.")
    else:
        st.error("The diagnosis did not complete. No valid diagnosis was produced.")


def start_new_log(uploaded_file):
    """A new file clears the old diagnosis and chat history."""
    try:
        log = read_uploaded_log(uploaded_file)
    except LogTooLargeError:
        st.error("This JSONL log exceeds the 100,000-line limit. Reduce the file and upload it again.")
        return False
    except ValueError as exc:
        st.error(str(exc))
        return False
    except Exception:
        st.error("Could not parse this upload. Check that it is valid UTF-8 JSONL and try again.")
        return False

    if not log.samples and not log.events:
        st.error("No valid telemetry records were found. This file cannot be diagnosed.")
        return False

    st.session_state.file_id = uploaded_file.file_id
    st.session_state.log = log
    st.session_state.result = None
    st.session_state.history = []
    return True


def show_fault(diagnosis):
    st.subheader("Fault")
    fault = diagnosis["category"]
    if diagnosis["subtype"]:
        fault = fault + " / " + diagnosis["subtype"]
    st.markdown(f"**{fault}**  (confidence: {diagnosis['confidence']})")
    st.write(diagnosis["summary"])


def show_evidence(log, diagnosis):
    st.subheader("Evidence")
    st.info("A record reference existing in the log does not verify that the diagnosis explanation is correct.")
    evidence = diagnosis["evidence"]
    if not evidence:
        st.write("No evidence items cited.")
        return
    st.table(evidence)
    # Check every cited record against the uploaded log
    check = check_evidence(log, evidence)
    if check["invalid"] == 0:
        st.caption(f"All {check['cited']} cited records exist in the log.")
    else:
        st.warning(f"{check['invalid']} of {check['cited']} cited records were not found in the log.")


def show_actions(diagnosis):
    st.subheader("Recommended Actions")
    if not diagnosis["next_checks"]:
        st.info("The agent returned no recommended actions. "
                "Ask \"What should I check next?\" below.")
        return
    for action in diagnosis["next_checks"]:
        st.markdown("- " + action)


def show_result(log, result):
    if result.get("stopped_reason") not in (None, "submitted"):
        st.error("The diagnosis did not complete. The fallback status is not a valid diagnosis.")
        return
    diagnosis = result["diagnosis"]
    show_fault(diagnosis)
    show_evidence(log, diagnosis)
    show_actions(diagnosis)
    with st.expander("Tool calls made during the diagnosis"):
        st.json(result["trace"])


def ask_followup(question, client):
    """Answer one question with the same log, diagnosis, tool results and chat history."""
    log = st.session_state.log
    result = st.session_state.result
    reply = followup.answer(log, result["diagnosis"], result["trace"],
                            st.session_state.history, question, client)
    if reply.get("stopped_reason") != "submitted" or not reply.get("answer"):
        return False
    # New tool results are kept so later questions can use them too
    result["trace"].extend(reply["trace"])
    st.session_state.history.append({"role": "user", "content": question})
    st.session_state.history.append({"role": "assistant", "content": reply["answer"]})
    return True


def ask_followup_safely(question, client):
    """Show a recoverable message when a follow-up request fails."""
    try:
        if not ask_followup(question, client):
            st.error("Follow-up did not complete. Your diagnosis and existing chat history are unchanged.")
    except Exception:
        st.error("Follow-up failed. Please try again.")


def show_chat(client):
    st.subheader("Follow-up questions")
    if client is None:
        st.info("Follow-up questions need an API key (OPENAI_API_KEY or GROQ_API_KEY).")
        return
    question = st.chat_input("e.g. What caused this issue?")
    if question:
        with st.spinner("Thinking..."):
            ask_followup_safely(question, client)
    for turn in st.session_state.history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])


def main():
    st.set_page_config(page_title="DiagPilot", page_icon="🛠️")
    st.title("DiagPilot")
    st.write("Upload an ESP32-S3 telemetry log (.jsonl) and let the agent find the fault.")

    if not require_demo_authentication():
        return

    client = get_client()
    if client is not None:
        client = limit_client_for_session(client)
    method_names = list(METHODS)
    if client is None:
        st.warning("No API key found, so only the rule baseline is available.")
        method_names = ["Rule baseline (no AI)"]

    uploaded_file = st.file_uploader("Telemetry log", type=["jsonl"])
    method_name = st.selectbox("Method", method_names)
    if uploaded_file is None:
        return
    if st.session_state.get("file_id") != uploaded_file.file_id:
        if not start_new_log(uploaded_file):
            return
    log = st.session_state.log
    st.caption(f"{len(log.samples)} samples, {len(log.events)} events, {len(log.skipped)} skipped lines.")

    if st.button("Diagnose", type="primary"):
        with st.spinner("Analyzing the log..."):
            candidate_result = run_diagnosis_safely(METHODS[method_name], log, client)
        if candidate_result is not None and candidate_result.get("stopped_reason") in (None, "submitted"):
            st.session_state.result = candidate_result
            st.session_state.history = []
        else:
            if candidate_result is not None:
                report_diagnosis_failure(candidate_result)
            if st.session_state.get("result") is not None:
                st.info("Showing the last successful diagnosis for this uploaded log.")

    if st.session_state.result is None:
        return
    show_result(log, st.session_state.result)
    show_chat(client)


if __name__ == "__main__":
    main()
