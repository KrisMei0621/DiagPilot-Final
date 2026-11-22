"""DiagPilot web app: upload a JSONL log, click Diagnose, then ask follow-up questions.

Run locally:  streamlit run streamlit_app.py
"""
import tempfile
from pathlib import Path

import streamlit as st

from diagpilot import agent_plan, agent_react, baseline, followup, llm
from diagpilot.evaluate import check_evidence
from diagpilot.parser import load_log

METHODS = {
    "Plan-and-Execute agent": "plan",
    "ReAct agent": "react",
    "Rule baseline (no AI)": "baseline",
}


def read_uploaded_log(uploaded_file):
    """Save the upload to a temporary file and read it with the existing parser."""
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
    except Exception:
        st.error("Diagnosis failed. Check the model connection or try the rule baseline.")
        return None


def start_new_log(uploaded_file):
    """A new file clears the old diagnosis and chat history."""
    try:
        log = read_uploaded_log(uploaded_file)
    except Exception:
        st.error("Could not read this upload. Check that it is a readable JSONL log and try again.")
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
        st.warning("The agent did not finish normally: " + result["stopped_reason"])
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
    # New tool results are kept so later questions can use them too
    result["trace"].extend(reply["trace"])
    st.session_state.history.append({"role": "user", "content": question})
    st.session_state.history.append({"role": "assistant", "content": reply["answer"]})


def ask_followup_safely(question, client):
    """Show a recoverable message when a follow-up request fails."""
    try:
        ask_followup(question, client)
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

    client = get_client()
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
        # Do not leave an older diagnosis visible if this attempt fails.
        st.session_state.result = None
        st.session_state.history = []
        with st.spinner("Analyzing the log..."):
            st.session_state.result = run_diagnosis_safely(
                METHODS[method_name], log, client
            )

    if st.session_state.result is None:
        return
    show_result(log, st.session_state.result)
    show_chat(client)


if __name__ == "__main__":
    main()
