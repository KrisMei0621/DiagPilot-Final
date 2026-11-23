"""ReAct agent (variant B): pick one tool, read the result, decide the next step.

The model never sees the raw log. It can only call the read-only tools,
and it finishes by calling submit_diagnosis with a JSON diagnosis.
"""
import json
import time

from diagpilot import llm
from diagpilot.parser import ParsedLog, redact_log_filename
from diagpilot.tools import run_tool

SYSTEM_PROMPT = f"""You are DiagPilot. You diagnose faults in a simulated ESP32-S3 device from its telemetry log.

You cannot read the log directly. Inspect it with the tools, one tool at a time.
After each result, decide whether another check is needed.

{llm.SHARED_RULES}

{llm.CATEGORY_GUIDE}"""


def diagnose(log: ParsedLog, client, model=llm.MODEL, question=None) -> dict:
    question = question or "Diagnose the device from its telemetry."
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{redact_log_filename(question, log)}\nLog id: {log.model_id}"},
    ]
    tools = llm.tool_specs()
    trace = []
    stats = llm.new_stats()
    start = time.time()

    def finish(diagnosis, stopped_reason):
        stats["latency_s"] = round(time.time() - start, 2)
        if stopped_reason == "api_error":
            stats["failure_type"] = stats["api_error"]["failure_type"]
        elif stopped_reason == "model_call_limit":
            stats["failure_type"] = ("invalid_diagnosis_schema" if stats["invalid_submits"]
                                      else "model_call_limit")
        return {"diagnosis": diagnosis, "trace": trace, "stats": stats, "stopped_reason": stopped_reason}

    # Hard cap on model calls so a confused model can never loop forever
    while stats["model_calls"] < llm.MAX_TOOL_CALLS + 4:
        out_of_budget = (stats["tool_calls"] >= llm.MAX_TOOL_CALLS
                         or time.time() - start > llm.TIMEOUT_S)

        request = dict(model=model, messages=messages, tools=tools,
                       temperature=llm.TEMPERATURE, parallel_tool_calls=False,
                       max_completion_tokens=llm.MAX_OUTPUT_TOKENS)
        if out_of_budget:  # force the model to wrap up
            request["tool_choice"] = {"type": "function", "function": {"name": "submit_diagnosis"}}

        try:
            response = llm.chat_completion(client, stats, **request)
        except Exception as exc:  # Save the failure and let the harness stop for a safe resume.
            stats["api_error"] = llm.safe_api_error_summary(exc)
            return finish(llm.fallback_diagnosis("API request failed"), "api_error")
        llm.add_usage(stats, response)
        msg = response.choices[0].message
        messages.append(llm.assistant_message(msg))

        if not msg.tool_calls:
            # The model wrote plain text instead of calling a tool; nudge it.
            messages.append({"role": "user", "content": "Call a tool, or call submit_diagnosis if you are done."})
            continue

        for call in msg.tool_calls:
            name = call.function.name
            args = llm.parse_arguments(call)

            if name == "submit_diagnosis":
                diagnosis, result = llm.check_submission(args, stats)
                if diagnosis:
                    return finish(diagnosis, "submitted")
            elif args is None:
                result = {"error": "arguments are not valid JSON"}
            elif out_of_budget:
                result = {"error": "tool limit reached; call submit_diagnosis now"}
            else:
                stats["tool_calls"] += 1
                result = run_tool(name, args, log)
                trace.append({"tool": name, "args": args, "result": result})

            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})

    return finish(llm.fallback_diagnosis("model call limit reached"), "model_call_limit")
