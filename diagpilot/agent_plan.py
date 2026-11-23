"""Plan-and-Execute agent (variant C).

1. Plan:     the model lists all the checks it wants (submit_plan).
2. Execute:  our code runs those checks in order. No model calls here.
3. Decide:   the model sees all results at once and either submits the
             diagnosis or makes ONE follow-up plan, which also gets executed.

Same model, rules, tools, limits and output format as the ReAct agent.
"""
import json
import time

from jsonschema import Draft202012Validator

from diagpilot import llm
from diagpilot.parser import ParsedLog, redact_log_filename
from diagpilot.tools import TOOLS, run_tool

MAX_PLANS = 2  # the first plan + one follow-up

SYSTEM_PROMPT = f"""You are DiagPilot. You diagnose faults in a simulated ESP32-S3 device from its telemetry log.

You cannot read the log directly. Work in two stages:
1. Plan: call submit_plan with the list of tool calls you want, in order. They run without you,
   and you then see all the results together.
2. Decide: call submit_diagnosis. If the results leave something unclear, you may instead call
   submit_plan ONE more time with only the extra checks you need.

Available tools (use these names in your plan):
{chr(10).join(f"- {name}: {t['description']}" for name, t in TOOLS.items())}

{llm.SHARED_RULES}

{llm.CATEGORY_GUIDE}"""

PLAN_PARAMETERS = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "minItems": 1,
            "maxItems": llm.MAX_TOOL_CALLS,
            "items": {
                "type": "object",
                "properties": {
                    "tool": {"type": "string", "enum": list(TOOLS)},
                    "args": {"type": "object", "description": "Tool arguments; {} if the tool takes none."},
                    "reason": {"type": "string", "maxLength": 200},
                },
                "required": ["tool", "args", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["steps"],
    "additionalProperties": False,
}
PLAN_VALIDATOR = Draft202012Validator(PLAN_PARAMETERS)

PLAN_SPEC = {"type": "function",
             "function": {"name": "submit_plan",
                          "description": "Submit the ordered list of tool calls to run.",
                          "parameters": PLAN_PARAMETERS}}
SUBMIT_SPEC = llm.tool_specs()[-1]  # submit_diagnosis


def _force(name):
    return {"type": "function", "function": {"name": name}}


def diagnose(log: ParsedLog, client, model=llm.MODEL, question=None) -> dict:
    question = question or "Diagnose the device from its telemetry."
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{redact_log_filename(question, log)}\nLog id: {log.model_id}. Start with your plan."},
    ]
    trace = []
    plans = []  # each plan as submitted, for the report
    stats = llm.new_stats()
    start = time.time()

    def finish(diagnosis, stopped_reason):
        stats["latency_s"] = round(time.time() - start, 2)
        stats["plans"] = len(plans)
        if stopped_reason == "api_error":
            stats["failure_type"] = stats["api_error"]["failure_type"]
        elif stopped_reason == "model_call_limit":
            stats["failure_type"] = ("invalid_diagnosis_schema" if stats["invalid_submits"]
                                      else "model_call_limit")
        return {"diagnosis": diagnosis, "trace": trace, "plans": plans, "stats": stats,
                "stopped_reason": stopped_reason}

    def execute(steps):
        results = []
        for i, step in enumerate(steps, start=1):
            if stats["tool_calls"] >= llm.MAX_TOOL_CALLS:
                results.append({"step": i, "tool": step["tool"], "skipped": "tool limit reached"})
                continue
            stats["tool_calls"] += 1
            result = run_tool(step["tool"], step["args"], log)
            trace.append({"tool": step["tool"], "args": step["args"], "result": result})
            results.append({"step": i, "tool": step["tool"], "args": step["args"], "result": result})
        return {"results": results}

    while stats["model_calls"] < llm.MAX_TOOL_CALLS + 4:
        budget_left = (stats["tool_calls"] < llm.MAX_TOOL_CALLS
                       and time.time() - start <= llm.TIMEOUT_S)

        # Which tools the model may use at this point
        if not plans:
            tools, choice = [PLAN_SPEC], _force("submit_plan")
        elif len(plans) < MAX_PLANS and budget_left:
            tools, choice = [PLAN_SPEC, SUBMIT_SPEC], "required"
        else:
            tools, choice = [SUBMIT_SPEC], _force("submit_diagnosis")

        try:
            response = llm.chat_completion(client, stats,
                model=model, messages=messages, tools=tools, tool_choice=choice,
                temperature=llm.TEMPERATURE, parallel_tool_calls=False,
                max_completion_tokens=llm.MAX_OUTPUT_TOKENS)
        except Exception as exc:
            stats["api_error"] = llm.safe_api_error_summary(exc)
            return finish(llm.fallback_diagnosis("API request failed"), "api_error")
        llm.add_usage(stats, response)
        msg = response.choices[0].message
        messages.append(llm.assistant_message(msg))

        if not msg.tool_calls:
            messages.append({"role": "user", "content": "Call submit_plan or submit_diagnosis."})
            continue

        for call in msg.tool_calls:
            name = call.function.name
            args = llm.parse_arguments(call)

            if name == "submit_diagnosis":
                diagnosis, result = llm.check_submission(args, stats)
                if diagnosis:
                    return finish(diagnosis, "submitted")
            elif name == "submit_plan" and len(plans) < MAX_PLANS:
                problems = ["arguments are not valid JSON"] if args is None else \
                    [e.message for e in PLAN_VALIDATOR.iter_errors(args)]
                if problems:
                    result = {"error": "invalid plan; fix it and submit again", "details": problems[:5]}
                else:
                    plans.append(args["steps"])
                    result = execute(args["steps"])
            else:
                result = {"error": f"'{name}' is not allowed now; call submit_diagnosis"}

            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})

    return finish(llm.fallback_diagnosis("model call limit reached"), "model_call_limit")
