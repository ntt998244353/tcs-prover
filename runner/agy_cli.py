"""Antigravity CLI (``agy``) harness for TCS Prover.

Counterpart of ``runner/claude_cli.py`` for Google Antigravity models (Gemini
Neon/Carbon/Helium/Hydrogen, Orchestrator, and Claude via Antigravity). Uses
``agy``'s native NDJSON protocol (``--input-format stream-json
--output-format stream-json``) so every role gets structured output
(``--json-schema``), live tool streaming, conversation persistence
(``--conversation <id>``), and pause/resume/time-limit handling without any
external proxy.
"""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
import uuid

from runner import providers


HISTORICAL_MESSAGE = (
    "Historical web-cutoff runs require Codex CLI. Use a Codex model or disable the web search cutoff."
)
REASONING_SUMMARY_LEVELS = ("concise", "detailed")

GOAL_TURN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["goal_status", "final_answer", "progress_note"],
    "properties": {
        "goal_status": {"type": "string", "enum": ["complete", "in_progress", "blocked"]},
        "final_answer": {"type": "string"},
        "progress_note": {"type": "string"},
    },
}

GOAL_HARNESS_PROMPT = """TCS PROVER HARNESS NOTE (provider plumbing; the task itself arrives in the user messages)
You are working on one long-running, autonomous goal in a persistent conversation. Nobody answers questions during the work; keep working with your tools.

GOAL OBJECTIVE:
[OBJECTIVE]

End every turn with a JSON object matching the required schema:
- goal_status "complete" only when the goal objective is fully achieved. final_answer must then be exactly the final response the task instructions ask for (for example "PROOF_FILE: proof.md", or the complete inline proof) and nothing else.
- Otherwise goal_status "in_progress" (more work remains) or "blocked" (no further progress is possible right now), an empty final_answer and a short progress_note. You will then be asked to continue."""

CONVERSATION_HARNESS_NOTE = """TCS PROVER HARNESS NOTE (provider plumbing; the message itself arrives in the user turn)
The long-running goal is not running while the user talks with you. Reply in plain text; this turn needs no structured goal status."""

_SESSION_ID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\Z")


def _runtime_module(runtime):
    if runtime is not None:
        return runtime
    import workflow_runner
    return workflow_runner


def _failure(runtime, name):
    return getattr(runtime, name, runtime.Error)


def _session_id(value):
    return bool(isinstance(value, str) and _SESSION_ID_RE.match(value.strip()))


def executable(runtime=None):
    """Find the installed Antigravity CLI (``agy``), resolved via ``os.path.realpath``."""

    runtime = _runtime_module(runtime)
    path = shutil.which("agy") or providers.remembered_program("agy")
    if not path:
        raise _failure(runtime, "CLIUnavailable")(
            "Antigravity CLI (agy) is not installed or is not on PATH."
        )
    return os.path.realpath(path)


def located(runtime, model, stage=None):
    try:
        return executable(runtime)
    except _failure(runtime, "CLIUnavailable") as exc:
        missing = getattr(runtime, "missing_cli", None)
        if missing is None:
            raise
        raise missing("Agy", model, stage) from exc


def _json_line(line):
    text = (line or "").strip()
    if not text.startswith("{"):
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _clip(value, limit=1000):
    text = str(value or "")
    return text if len(text) <= limit else text[:limit] + "…"


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0 else None


def cache_usage(usage):
    """Convert an ``agy`` usage dictionary into TCS Prover's cache-usage format."""

    if not isinstance(usage, dict):
        return None
    inp = _number(usage.get("input_tokens"))
    out = _number(usage.get("output_tokens"))
    cached = _number(usage.get("cache_read_tokens"))
    thinking = _number(usage.get("thinking_tokens"))
    if inp is None and out is None and cached is None:
        return None
    data = {
        "input_tokens": int(inp or 0),
        "cached_input_tokens": int(cached or 0),
        "output_tokens": int(out or 0),
    }
    if thinking is not None:
        data["reasoning_output_tokens"] = int(thinking)
    return data


def _user_event(prompt):
    return json.dumps({"event": "user", "message": {"role": "user", "content": str(prompt)}}, ensure_ascii=False)


def _model_flags(model, effort):
    """Build ``--model`` (and ``--effort`` when the model accepts variable effort)."""

    wire = providers.agy_wire_model(model, effort)
    flags = ["--model", wire]
    builtin = providers.lookup(model)
    if builtin and len(builtin.get("efforts") or ()) > 1:
        clamped = providers.effective_effort(model, effort)
        flags.extend(["--effort", clamped])
    return flags


def command_arguments(executable_path, model, effort, *, schema=None, conversation_id=None,
                      workspace=None, allow_tools=False, sandbox=True):
    """Build the ``agy`` command line for NDJSON stream-json mode."""

    args = [
        executable_path,
        "--input-format", "stream-json",
        "--output-format", "stream-json",
        *_model_flags(model, effort),
        "--no-server",
        "--disable-slash-commands",
    ]
    if workspace:
        args.extend(["--add-dir", str(workspace)])
    if sandbox and allow_tools:
        args.append("--sandbox")
    if allow_tools:
        args.append("--dangerously-skip-permissions")
    if conversation_id:
        args.extend(["--conversation", str(conversation_id)])
    if schema is not None:
        args.extend(["--json-schema", json.dumps(schema, ensure_ascii=False)])
    return args


def child_environment(base):
    env = dict(os.environ if base is None else base)
    # Prevent interactive prompts or pager hangs.
    env.setdefault("NO_COLOR", "1")
    return env


def _failure_detail(result, stderr_lines, limit=8000):
    parts = []
    if isinstance(result, dict):
        err = result.get("error") or result.get("status_message")
        if err:
            parts.append(str(err))
        elif result.get("status") == "ERROR" and result.get("response"):
            parts.append(str(result.get("response")))
    stderr_text = "\n".join(line for line in (stderr_lines or ()) if str(line).strip())
    if stderr_text:
        parts.append(stderr_text)
    return _clip("\n".join(parts).strip(), limit)


class EventTranslator:
    """Translate ``agy`` stream-json events into TCS Prover's ``codex_event`` dicts."""

    def __init__(self, scrub=None):
        self._scrub = scrub or (lambda text: text)
        self._text_buffers = {}
        self._started_items = set()
        self._completed_items = set()

    def thread_started(self, thread_id):
        return {"type": "thread.started", "thread_id": str(thread_id)}

    def turn_started(self, turn_id=None):
        event = {"type": "turn.started"}
        if turn_id is not None:
            event["turn_id"] = str(turn_id)
        return event

    def turn_completed(self, status="completed", usage=None, error=None):
        if status == "failed":
            event = {"type": "turn.failed"}
            if error:
                event["error"] = {"message": self._scrub(_clip(error, 1000))}
            return event
        event = {"type": "turn.completed"}
        if usage:
            event["usage"] = usage
        return event

    def reset_turn(self):
        self._text_buffers.clear()
        self._started_items.clear()
        self._completed_items.clear()

    def translate(self, message):
        """Translate one ``agy`` NDJSON event into a list of ``(event, is_root)`` pairs."""

        if message.get("event") != "step_update":
            return []
        step = message.get("step_update")
        if not isinstance(step, dict):
            return []
        index = step.get("step_index")
        state = step.get("state")
        step_type = step.get("step_type")
        item_id = f"agy-step-{index}"
        events = []

        if step_type == "agent_response":
            delta = step.get("text_delta")
            if isinstance(delta, str) and delta:
                self._text_buffers[item_id] = self._text_buffers.get(item_id, "") + delta
            if state == "DONE" and item_id not in self._completed_items:
                text = self._scrub(self._text_buffers.get(item_id, "")).strip()
                if text:
                    self._completed_items.add(item_id)
                    events.append(({
                        "type": "item.completed",
                        "item": {"id": item_id, "type": "agent_message", "text": text},
                    }, True))
        elif step_type == "tool":
            tool_name = str(step.get("tool_name") or "")
            info = step.get("tool_info") if isinstance(step.get("tool_info"), dict) else {}
            params = info.get("parameters") if isinstance(info.get("parameters"), dict) else {}
            output = info.get("output")
            if tool_name == "run_command":
                command = str(params.get("CommandLine") or params.get("command") or "")
                item = {
                    "id": item_id,
                    "type": "command_execution",
                    "command": self._scrub(command),
                    "status": "completed" if state == "DONE" else "in_progress",
                }
                if output is not None:
                    item["aggregated_output"] = self._scrub(_clip(output, 4000))
            elif tool_name in {"search_web", "web_search"}:
                query = str(params.get("query") or "")
                item = {"id": item_id, "type": "web_search", "query": self._scrub(query)}
            else:
                summary = f"{tool_name}({json.dumps(params, ensure_ascii=False)[:300]})" if params else tool_name
                item = {
                    "id": item_id,
                    "type": "reasoning" if tool_name in {"finish"} else "command_execution",
                    "command": self._scrub(summary) if tool_name != "finish" else None,
                    "text": self._scrub(summary) if tool_name == "finish" else None,
                    "status": "completed" if state == "DONE" else "in_progress",
                }
                item = {k: v for k, v in item.items() if v is not None}
                if output is not None and item["type"] == "command_execution":
                    item["aggregated_output"] = self._scrub(_clip(output, 2000))
            if state == "ACTIVE" and item_id not in self._started_items:
                self._started_items.add(item_id)
                events.append(({"type": "item.started", "item": item}, True))
            elif state == "DONE" and item_id not in self._completed_items:
                self._completed_items.add(item_id)
                events.append(({"type": "item.completed", "item": item}, True))
        return events


def _safe_public_event(runtime, event):
    fn = getattr(runtime, "public_event", None)
    return fn(event) if callable(fn) else event


def run_structured(prompt, schema, stage, model, effort, summary, *, timeout, activity_label, features,
                   workspace, environment, runtime=None, conversation=None, deadline=None, subagents=None,
                   role="structured", record=None, started=None, retried=None):
    """Run one structured ``agy`` request and return its JSON output string (or final text)."""

    runtime = _runtime_module(runtime)
    member = role == "author"
    allow_tools = member or any(f in features for f in ("file_edit", "shell_tool", "multi_agent"))
    fork = getattr(conversation, "fork_from", None) if conversation is not None else None
    resume_id = str(fork).strip() if fork and _session_id(fork) else None
    result = None
    code = None
    initialized = False
    conversation_id = resume_id

    command = command_arguments(
        located(runtime, model, stage),
        model,
        effort,
        schema=schema,
        conversation_id=resume_id,
        workspace=workspace if allow_tools else None,
        allow_tools=allow_tools,
        sandbox=True,
    )
    env = child_environment(environment)
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(workspace),
            env=env,
        )
    except OSError as exc:
        exc.cli_problem = "Agy"
        raise
    if started is not None:
        started(process)

    monitor = runtime.RequestMonitor(
        process, stage, model, effort, timeout=timeout,
        activity_label=activity_label, cli="Agy",
        **({"deadline": deadline} if deadline is not None else {}),
        **({"heartbeat": False} if record is not None else {}),
    )
    translator = EventTranslator()

    def publish(event, root=True):
        event = _safe_public_event(runtime, event)
        if event is None:
            return
        if record is not None:
            record(event, root)
        else:
            runtime.emit("codex_event", stage, event=event, activityLabel=activity_label or "",
                         root=root, provider="agy")

    try:
        monitor.start()
        monitor.send_input(_user_event(prompt))
        for line in monitor.lines():
            message = _json_line(line)
            if message is None:
                continue
            ev = message.get("event")
            if ev == "init":
                initialized = True
                reported = message.get("conversation_id")
                if isinstance(reported, str) and _session_id(reported):
                    conversation_id = reported.lower()
                    if conversation is not None:
                        conversation.session_id = conversation_id
                        conversation.confirmed = True
                publish(translator.turn_started())
                monitor.observed(False)
            elif ev == "result":
                res = message.get("result")
                if isinstance(res, dict):
                    result = res
                    usage = cache_usage(res.get("usage"))
                    failed = res.get("status") != "SUCCESS"
                    publish(translator.turn_completed(
                        "failed" if failed else "completed",
                        usage=usage,
                        error=_failure_detail(res, (), 1000) if failed else None,
                    ))
                    if usage and record is None and hasattr(runtime, "emit_cache_usage"):
                        runtime.emit_cache_usage(stage, usage)
                monitor.observed(False)
            else:
                events = translator.translate(message)
                for event, root in events:
                    publish(event, root)
                if events and conversation is not None:
                    conversation.output = True
                monitor.observed(bool(events))
        code = process.wait()
    finally:
        monitor.close()

    if conversation is not None:
        failed = result if isinstance(result, dict) and result.get("status") != "SUCCESS" else None
        conversation.detail = {
            "provider": _failure_detail(failed, (), limit=10 ** 9),
            "stderr": monitor.stderr_text(),
        }
    stopped = monitor.stopped(stage)
    if stopped is not None:
        raise stopped
    if result is None or result.get("status") != "SUCCESS" or code:
        detail = _failure_detail(result if result is None or result.get("status") != "SUCCESS" else None,
                                 monitor.stderr_lines)
        if resume_id and not initialized:
            raise _failure(runtime, "ConversationUnavailable")(
                f"Antigravity CLI could not continue the saved {stage} conversation: {detail}"
            )
        if code:
            detail = f"{detail}\nAntigravity CLI exited with code {code}.".strip()
        failure = runtime.Error(
            f"Antigravity {stage} failed: {detail}" if detail
            else f"Antigravity {stage} failed without diagnostics."
        )
        if not initialized:
            failure.cli_problem = "Agy"
        raise failure
    structured = result.get("structured_output")
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False)
    return str(result.get("response") or "")


def _extract_goal_turn(result):
    """Parse ``GOAL_TURN_SCHEMA`` from an ``agy`` result dict."""

    structured = result.get("structured_output") if isinstance(result, dict) else None
    if isinstance(structured, dict) and structured.get("goal_status") in {"complete", "in_progress", "blocked"}:
        return (
            structured["goal_status"],
            str(structured.get("final_answer") or ""),
            str(structured.get("progress_note") or ""),
        )
    raw = str((result or {}).get("response") or "").strip()
    if raw:
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict) and parsed.get("goal_status") in {"complete", "in_progress", "blocked"}:
            return (
                parsed["goal_status"],
                str(parsed.get("final_answer") or ""),
                str(parsed.get("progress_note") or ""),
            )
    return "in_progress", "", raw[:500]


def goal_session(runtime, prompt, *, prompts, settings, options, features=(),
                 node_name="author", stages=None, initial_instruction="", handoff_note="",
                 texts=None, examiner=None, service=None):
    """Run the persistent author goal session through ``agy`` stream-json mode.

    Generator protocol matching ``workflow_runner.goal_session`` and
    ``claude_cli.goal_session``.
    """

    runtime = _runtime_module(runtime)
    directory = os.path.abspath(os.fspath(options.get("goal_cwd") or os.getcwd()))
    if runtime.retrieval_policy(directory, features):
        raise _failure(runtime, "ConfigurationError")(HISTORICAL_MESSAGE)
    texts = texts or {}
    stages = stages or {"initial": "solve", "resume": "repair", "failure": "failure"}
    continued = options.get("goal_retry") if isinstance(options.get("goal_retry"), dict) else {}
    stage = continued.get("stage") or stages["initial"]
    values = dict(original_prompt=prompt, directory=directory,
                  solution="", bugs="", round=0, revision_number=0, instruction=initial_instruction)
    values.update(continued.get("values") or {})

    model = settings["model"]
    effort = runtime.effective_effort(model, settings["effort"])
    pause_file = options.get("pause_file")
    deadline = options.get("deadline")
    steer_file = options.get("author_steer_file")
    steer_delivered = options.get("author_steer_delivered")
    saved_thread = options.get("goal_thread_id")
    saved_thread = str(saved_thread).strip().lower() if _session_id(str(saved_thread or "")) else None
    resume_requested = bool(saved_thread and (options.get("goal_resume") or continued.get("thread")))

    def render(name):
        return runtime.render_template(prompts[name], values)

    def emit(kind, **fields):
        runtime.emit(kind, stage, node=node_name, **fields)

    def expired():
        return deadline is not None and time.monotonic() >= deadline

    def pause_cause():
        if not pause_file or not Path(pause_file).is_file():
            return None
        fn = getattr(runtime, "pause_request_cause", None)
        return fn(pause_file) if callable(fn) else "pause"

    def send_user(proc, content):
        proc.stdin.write(_user_event(content) + "\n")
        proc.stdin.flush()

    def build_first_message(resuming):
        parts = []
        if resuming:
            if "reopen" in prompts:
                parts.append(render("reopen"))
            elif "resume" in prompts:
                parts.append(render("resume"))
        else:
            parts.append(GOAL_HARNESS_PROMPT.replace("[OBJECTIVE]", render("goal") if "goal" in prompts else prompt))
            parts.append(prompt)
        pending = continued.get("instruction") if continued else (
            render("repair") if stage == stages["resume"] and "repair" in prompts else str(values.get("instruction") or "")
        )
        if pending:
            parts.append(pending)
        if handoff_note:
            parts.append(handoff_note)
        return "\n\n".join(p for p in parts if p and p.strip())

    def continuation_message():
        if "continuation" in prompts:
            return render("continuation")
        return "Continue working toward the goal objective and end with the required JSON status."

    thread = saved_thread if resume_requested else None
    process = None
    stderr_lines = []
    pausing_reason = ""
    retry_info = None
    safety = False
    delivered = False
    produced_output = False
    translator = EventTranslator()
    stderr_thread = None

    try:
        command = command_arguments(
            located(runtime, model, stage),
            model,
            effort,
            schema=GOAL_TURN_SCHEMA,
            conversation_id=thread,
            workspace=directory,
            allow_tools=True,
            sandbox=True,
        )
        env = child_environment(runtime.environment(model))
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=directory,
                env=env,
            )
        except OSError as exc:
            exc.cli_problem = "Agy"
            raise

        def read_stderr():
            for line in process.stderr:
                stderr_lines.append(line.rstrip("\n"))

        stderr_thread = threading.Thread(target=read_stderr, daemon=True)
        stderr_thread.start()

        current_message = build_first_message(resume_requested)
        emit("request", label="Exact solve input" if not resume_requested else "Resumed author input",
             text=current_message, model=model, modelProvider="agy", reasoningEffort=effort)
        delivered = True
        send_user(process, current_message)

        pending_steer_id = None
        while True:
            if pause_cause():
                pausing_reason = "Author paused at the user's request."
                break
            if expired():
                pausing_reason = "Workflow time limit reached."
                break
            result = None
            translator.reset_turn()
            for line in process.stdout:
                if pause_cause():
                    pausing_reason = "Author paused at the user's request."
                    break
                if expired():
                    pausing_reason = "Workflow time limit reached."
                    break
                message = _json_line(line)
                if message is None:
                    continue
                ev = message.get("event")
                if ev == "init":
                    reported = message.get("conversation_id")
                    if isinstance(reported, str) and _session_id(reported):
                        thread = reported.lower()
                    emit("status", label="Goal resumed" if resume_requested else "Goal started",
                         threadId=thread, text=f"Conversation {thread}")
                    emit("codex_event", event=translator.turn_started(), root=True, provider="agy")
                elif ev == "result":
                    res = message.get("result")
                    if isinstance(res, dict):
                        result = res
                        usage = cache_usage(res.get("usage"))
                        failed = res.get("status") != "SUCCESS"
                        emit("codex_event",
                             event=translator.turn_completed(
                                 "failed" if failed else "completed",
                                 usage=usage,
                                 error=_failure_detail(res, (), 1000) if failed else None),
                             root=True, provider="agy")
                        if usage and hasattr(runtime, "emit_cache_usage"):
                            runtime.emit_cache_usage(stage, usage)
                    break
                else:
                    for event, root in translator.translate(message):
                        produced_output = True
                        emit("codex_event", event=_safe_public_event(runtime, event),
                             root=root, provider="agy")
            if pausing_reason:
                break
            if result is None:
                code = process.wait()
                detail = _failure_detail(None, stderr_lines)
                raise runtime.Error(
                    f"Antigravity CLI stopped unexpectedly (exit {code})." + (f"\n{detail}" if detail else "")
                )
            if result.get("status") != "SUCCESS":
                detail = _failure_detail(result, stderr_lines)
                raise runtime.Error(f"Antigravity author turn failed: {detail or 'no diagnostics'}")
            if pending_steer_id:
                steer_delivered = pending_steer_id
                emit("status", label="Instruction delivered", threadId=thread,
                     steerId=pending_steer_id, text="Live instruction delivered to the author.")
                pending_steer_id = None
            goal_status, final_answer, progress_note = _extract_goal_turn(result)
            if goal_status == "complete" and final_answer.strip():
                emit("status", label="Goal complete", threadId=thread, text=f"Conversation {thread}")
                emit("author_result", label="Author solution", text=final_answer, threadId=thread)
                rejection = yield {"outcome": "done", "output": final_answer}
                if rejection is None:
                    return
                handoff_note = ""
                values.update(rejection)
                values["revision_number"] = values.get("revision_number", 0) + 1
                stage = stages["resume"]
                next_msg = render("repair") if "repair" in prompts else str(rejection.get("bugs") or "")
                emit("request", label="Critic repair input", text=next_msg, threadId=thread,
                     model=model, modelProvider="agy", reasoningEffort=effort)
                send_user(process, next_msg)
                continue
            steer = runtime.pending_author_steer(steer_file, steer_delivered) if steer_file else None
            if steer:
                pending_steer_id, steer_text = steer
                send_user(process, steer_text)
                emit("status", label="Instruction sent", threadId=thread, text=steer_text)
            else:
                next_msg = continuation_message()
                if progress_note:
                    emit("status", label="Author continuing", threadId=thread, text=_clip(progress_note, 400))
                send_user(process, next_msg)
    except Exception as exc:
        if pausing_reason:
            pass
        else:
            pausing_reason = str(exc) or type(exc).__name__
            if runtime.retryable_failure(exc):
                retry_info = {
                    "thread": thread,
                    "stage": stage,
                    "values": dict(values),
                    "instruction": continued.get("instruction") or initial_instruction,
                    "delivered": delivered,
                    "output": produced_output,
                    "steer": steer_delivered,
                }
            else:
                safety = isinstance(exc, _failure(runtime, "SafetyStop"))
    finally:
        if process is not None:
            runtime.stop_process(process)
        if stderr_thread is not None:
            stderr_thread.join(timeout=2)
    if pausing_reason:
        if retry_info is None:
            emit("status", label="Author paused", text=pausing_reason, threadId=thread)
        raise _failure(runtime, "WorkflowPaused")(
            pausing_reason, reason=pausing_reason, thread_id=thread,
            retry=retry_info, safety_stop=safety,
        )


def author_conversation(runtime, instruction, *, settings, options, features=(), conversation_id, label,
                        attempt=1, rewind=None, classic=False):
    """Run one follow-up conversation turn with a paused/finished ``agy`` author."""

    runtime = _runtime_module(runtime)
    directory = os.path.abspath(os.fspath(options.get("goal_cwd") or os.getcwd()))
    if runtime.retrieval_policy(directory, features):
        raise _failure(runtime, "ConfigurationError")(HISTORICAL_MESSAGE)

    def emit(kind, **fields):
        runtime.emit(kind, "conversation", node="author", conversationId=conversation_id, **fields)

    saved = str(options.get("goal_thread_id") or "").strip()
    if not saved:
        raise _failure(runtime, "SavedConversationGone")("The author has not started its conversation yet.")
    if not _session_id(saved):
        raise _failure(runtime, "SavedConversationGone")(
            "The saved author session ID is not an Antigravity conversation ID."
        )
    session = saved.lower()
    model = settings["model"]
    effort = runtime.effective_effort(model, settings["effort"])
    command = command_arguments(
        located(runtime, model, "conversation"),
        model,
        effort,
        schema=None,
        conversation_id=session,
        workspace=directory,
        allow_tools=False,
        sandbox=True,
    )
    env = child_environment(runtime.environment(model))
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=directory,
            env=env,
        )
    except OSError as exc:
        exc.cli_problem = "Agy"
        raise

    monitor = runtime.RequestMonitor(
        process, "conversation", model, effort,
        timeout=getattr(runtime, "AUTHOR_INACTIVITY_SECONDS", 30 * 60),
        activity_label=label, cli="Agy",
    )
    translator = EventTranslator()
    result = None
    try:
        monitor.start()
        monitor.send_input(_user_event(f"{CONVERSATION_HARNESS_NOTE}\n\n{instruction}"))
        for line in monitor.lines():
            message = _json_line(line)
            if message is None:
                continue
            ev = message.get("event")
            if ev == "init":
                emit("codex_event", event=translator.turn_started(), root=True, provider="agy")
            elif ev == "result":
                res = message.get("result")
                if isinstance(res, dict):
                    result = res
                    usage = cache_usage(res.get("usage"))
                    failed = res.get("status") != "SUCCESS"
                    emit("codex_event",
                         event=translator.turn_completed(
                             "failed" if failed else "completed",
                             usage=usage,
                             error=_failure_detail(res, (), 1000) if failed else None),
                         root=True, provider="agy")
                break
            else:
                for event, root in translator.translate(message):
                    emit("codex_event", event=_safe_public_event(runtime, event),
                         root=root, provider="agy")
        code = process.wait()
    finally:
        monitor.close()

    stopped = monitor.stopped("conversation")
    if stopped is not None:
        raise stopped
    if result is None or result.get("status") != "SUCCESS" or code:
        detail = _failure_detail(result if result is None or result.get("status") != "SUCCESS" else None,
                                 monitor.stderr_lines)
        raise _failure(runtime, "ConversationAttemptFailed")(
            f"Antigravity conversation failed: {detail or f'exit {code}'}",
            retry={"delivered": True, "output": False},
        )
    return {"reply": str(result.get("response") or "").strip(), "threadId": session, "compacted": False}
