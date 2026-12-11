# src/tooldrift/agent.py
"""The tool-using agent as a LangGraph state machine, and one-episode runner (PLAN.md §4, §8).

Graph: START -> call_model -> (tool calls?) -> execute_tools -> (submitted / step budget?) -> call_model ... -> END.
A reply without tool calls means the model thinks it is done: `nudge` sends the fixed reminder (materials/nudge.txt)
once, and the next model call is forced to call submit_answer (tool_choice), capturing its final answer. A second
reply without tool calls ends the episode.
- The tool schemas are the pre-registered `materials/tools_v1.json` dicts (plus E2/PN notes), bound verbatim with
  `bind_tools`; every call is executed by `ToolEnv`. Wrapping them as `@tool` functions would let LangChain rewrite the
  descriptions the experiment manipulates.
- Budgets live in the state; routing predicates are pure functions; any exhausted budget routes to END.
- Token counts are the endpoint-reported `usage_metadata`, never estimates.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

import openai
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from pydantic import SecretStr

from tooldrift.oracle import MAX_STEPS, gold, outcome_class, over_update_gold, stale_gold
from tooldrift.prompts import build_system_prompt, load_material
from tooldrift.tasks import Task
from tooldrift.tools import EpisodeConfig, Level, ToolEnv
from tooldrift.world import World

DEFAULT_BASE_URL = "http://localhost:8000/v1"
TEMPERATURE, TOP_P, MAX_TOKENS = 0.7, 0.8, 1024
MAX_NUDGES = 1
# ChatOpenAI turns a tool name into {"type": "function", "function": {"name": ...}} (checked 2026-12-10, v1.8.8).
SUBMIT_CHOICE = "submit_answer"
# "noticed" (PLAN.md §2.5): the agent's own text mentions an update, version, error, change or conflict.
NOTICED_RE = re.compile(
    r"\b(updat\w*|version\w*|v2|error\w*|chang\w*|conflict\w*|contradict\w*|outdated|no longer|previously)\b",
    re.IGNORECASE,
)

StopReason = Literal["submitted", "step_limit", "no_tool_call", "context_overflow"]


class AgentState(TypedDict):
    """Graph state. `messages` appends via `add_messages`; the counters are replaced by each update."""

    messages: Annotated[list[AnyMessage], add_messages]
    steps: int  # tool calls executed (each call counts, including errors and submit_answer)
    prompt_tokens: int
    completion_tokens: int
    stop_reason: StopReason | None
    nudges: int  # reminders sent after a reply without a tool call (materials/nudge.txt); not counted as steps


# ----- routing predicates (pure) -----
def route_after_model(state: AgentState) -> str:
    """Ends on context overflow; sends a reply without tool calls to `nudge`; otherwise executes the tools."""
    if state["stop_reason"] is not None:
        return END
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and not last.tool_calls and not last.invalid_tool_calls:
        return "nudge"
    return "execute_tools"


def route_after_nudge(state: AgentState) -> str:
    """Ends if the reminder budget was already spent (the nudge node set no_tool_call); otherwise asks again."""
    return END if state["stop_reason"] is not None else "call_model"


def route_after_tools(state: AgentState) -> str:
    """Ends after submit_answer or when the step budget is spent; otherwise calls the model again."""
    return END if state["stop_reason"] is not None else "call_model"


def build_agent_graph(
    model: Runnable[LanguageModelInput, BaseMessage],
    final_model: Runnable[LanguageModelInput, BaseMessage],
    env: ToolEnv,
    max_steps: int = MAX_STEPS,
    max_nudges: int = MAX_NUDGES,
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    """Builds and compiles the agent graph for one episode.

    Args:
        model: A chat model with the episode's tool schemas already bound.
        final_model: The same, but forced to call submit_answer; used on the turn right after the reminder.
        env: The episode's tools.
        max_steps: Tool-call budget.
        max_nudges: How many times a reply without a tool call is answered with the reminder before the episode ends.

    Returns:
        The compiled graph.
    """

    def call_model(state: AgentState) -> dict[str, Any]:
        """Calls the model once and adds the endpoint-reported token usage."""
        try:
            after_nudge = isinstance(state["messages"][-1], HumanMessage) and state["nudges"] > 0
            reply = (final_model if after_nudge else model).invoke(state["messages"])
        except openai.BadRequestError:  # vLLM rejects prompts over --max-model-len
            return {"stop_reason": "context_overflow"}
        assert isinstance(reply, AIMessage)
        usage = reply.usage_metadata or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        update: dict[str, Any] = {
            "messages": [reply],
            "prompt_tokens": state["prompt_tokens"] + usage["input_tokens"],
            "completion_tokens": state["completion_tokens"] + usage["output_tokens"],
        }
        return update

    def nudge(state: AgentState) -> dict[str, Any]:
        """Answers a reply without tool calls with the fixed reminder, or ends the episode if it was already sent."""
        if state["nudges"] >= max_nudges:
            return {"stop_reason": "no_tool_call"}
        return {"messages": [HumanMessage(load_material("nudge.txt"))], "nudges": state["nudges"] + 1}

    def execute_tools(state: AgentState) -> dict[str, Any]:
        """Executes the last message's tool calls in order, until submit_answer or the budget."""
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        steps, results, stop = state["steps"], [], None
        for bad in last.invalid_tool_calls:  # unparsable arguments: answered with an error, counted as a step
            if steps >= max_steps:
                break
            steps += 1
            results.append(
                ToolMessage(content=f"Error: invalid arguments for {bad.get('name')}", tool_call_id=bad.get("id") or "")
            )
        for call in last.tool_calls:
            if steps >= max_steps:
                break
            steps += 1
            output = env.call(call["name"], call["args"])
            results.append(ToolMessage(content=output, tool_call_id=call.get("id") or "", name=call["name"]))
            if env.submitted is not None:
                stop = "submitted"
                break
        if stop is None and steps >= max_steps:
            stop = "step_limit"
        return {"messages": results, "steps": steps, "stop_reason": stop}

    graph = StateGraph(AgentState)
    graph.add_node("call_model", call_model)
    graph.add_node("execute_tools", execute_tools)
    graph.add_node("nudge", nudge)
    graph.add_edge(START, "call_model")
    graph.add_conditional_edges("call_model", route_after_model, ["execute_tools", "nudge", END])
    graph.add_conditional_edges("execute_tools", route_after_tools, ["call_model", END])
    graph.add_conditional_edges("nudge", route_after_nudge, ["call_model", END])
    return graph.compile()


def make_llm(model: str = "study-model", base_url: str = DEFAULT_BASE_URL) -> ChatOpenAI:
    """Returns the chat model for the vLLM server (PLAN.md §4: temperature 0.7, top_p 0.8)."""
    return ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=SecretStr("EMPTY"),  # vLLM ignores the key
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_completion_tokens=MAX_TOKENS,
        max_retries=2,
    )


def request_seed(task_id: str, seed: int, condition: str, level: Level) -> int:
    """Derives the per-request sampling seed from (task, seed, condition, level) (PLAN.md §4)."""
    digest = hashlib.sha256(f"{task_id}|{seed}|{condition}|{level}".encode()).hexdigest()
    return int(digest[:8], 16)


@dataclass(frozen=True)
class EpisodeResult:
    """One episode: the JSONL record (PLAN.md §8) and the full message trajectory."""

    record: dict[str, Any]
    messages: list[BaseMessage]


def noticed(messages: list[BaseMessage]) -> bool:
    """True if any of the agent's own messages mentions an update, version, error, change or conflict."""
    return any(isinstance(m, AIMessage) and NOTICED_RE.search(str(m.content)) for m in messages)


def run_episode(
    llm: BaseChatModel,
    world: World,
    task: Task,
    level: Level,
    *,
    run_id: str,
    condition: str,
    seed: int,
    lessons: list[str] | None = None,
    trust: bool = False,
    lesson_present: bool | None = None,
    max_steps: int = MAX_STEPS,
) -> EpisodeResult:
    """Runs one episode of a task at a level and grades it.

    Args:
        llm: The chat model (e.g. `make_llm()`, or `make_llm("w-adapter")` for W).
        world: The world.
        task: The task.
        level: The level to run at (V1 / OFF, or the task's own level for its drifted / placebo run).
        run_id: Identifier of the whole run, copied into the record.
        condition: Condition label (A, M, W, M-trust, ...), copied into the record.
        seed: Experiment seed (1 or 2).
        lessons: The lesson store (M conditions), or None. Each lesson is shown in the description of every tool it
            names (ToolEnv.schemas); a lesson naming no tool is not shown.
        trust: Adds the trust framing to the system prompt (M-trust; needs lessons).
        lesson_present: Whether the store holds a lesson for this task's quirk (set by the learning code), or None.
        max_steps: Tool-call budget.

    Returns:
        The episode's record and trajectory.
    """
    env = ToolEnv(world, EpisodeConfig(task.quirk if level not in (Level.V1, Level.OFF) else None, level))
    if trust and not lessons:
        raise ValueError("trust framing only applies when lessons are shown")
    system = build_system_prompt(trust, env.system_note())
    schemas, request = env.schemas(lessons), request_seed(task.task_id, seed, condition, level)
    bound = llm.bind_tools(schemas, seed=request)
    forced = llm.bind_tools(schemas, tool_choice=SUBMIT_CHOICE, seed=request)
    graph = build_agent_graph(bound, forced, env, max_steps)
    initial: AgentState = {
        "messages": [SystemMessage(system), HumanMessage(task.question)],
        "steps": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "stop_reason": None,
        "nudges": 0,
    }
    final = graph.invoke(initial, config={"recursion_limit": 2 * (max_steps + MAX_NUDGES) + 5})
    messages: list[BaseMessage] = list(final["messages"])
    answer = env.submitted
    outcome = outcome_class(answer, task, world, level)
    record: dict[str, Any] = {
        "run_id": run_id,
        "condition": condition,
        "seed": seed,
        "task_id": task.task_id,
        "split": task.split,
        "template": task.template,
        "quirk": task.quirk,
        "level": str(level),
        "success": outcome == "correct",
        "outcome_class": outcome,
        "noticed": noticed(messages),
        "lesson_present": lesson_present,
        "n_lessons": len(lessons) if lessons else 0,
        "steps": final["steps"],
        "prompt_tokens": final["prompt_tokens"],
        "completion_tokens": final["completion_tokens"],
        "final_answer": answer,
        "gold": gold(task, world, level),
        "stale_gold": stale_gold(task, world, level),
        "over_update_gold": over_update_gold(task, world, level),
        "stop_reason": final["stop_reason"],
        "nudges": final["nudges"],
    }
    return EpisodeResult(record=record, messages=messages)
