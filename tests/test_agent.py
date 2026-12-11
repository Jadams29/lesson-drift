# tests/test_agent.py
"""Agent graph end to end with a scripted fake chat model (no GPU), plus routing and prompt assembly."""

from collections.abc import Sequence
from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from pydantic import Field

from tooldrift.agent import (
    SUBMIT_CHOICE,
    AgentState,
    route_after_model,
    route_after_nudge,
    route_after_tools,
    run_episode,
)
from tooldrift.oracle import MAX_STEPS, gold, stale_gold
from tooldrift.prompts import build_system_prompt, lesson_note, lessons_for_tool, load_material
from tooldrift.tasks import Task, TaskSplits, build_tasks
from tooldrift.tools import EpisodeConfig, Level, ToolEnv, load_drift_levels, load_tool_schemas
from tooldrift.world import World, generate_world

PLAN_FIELDS = {
    "run_id", "condition", "seed", "task_id", "split", "template", "quirk", "level", "success", "outcome_class",
    "noticed", "lesson_present", "n_lessons", "steps", "prompt_tokens", "completion_tokens", "final_answer", "gold",
    "stale_gold", "over_update_gold",
}  # fmt: skip


class ScriptedChatModel(BaseChatModel):
    """Returns pre-written AI messages in order; records what it was sent and which tools were bound."""

    script: list[AIMessage]
    seen: list[list[BaseMessage]] = Field(default_factory=list)
    bound_tools: list[dict[str, Any]] = Field(default_factory=list)
    bound_kwargs: dict[str, Any] = Field(default_factory=dict)
    bind_calls: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen.append(list(messages))
        reply = self.script[min(len(self.seen) - 1, len(self.script) - 1)]
        # A fresh ID per reply, as a real endpoint gives: add_messages would treat a repeated ID as an update.
        reply = reply.model_copy(update={"id": f"scripted-{len(self.seen)}"})
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def bind_tools(
        self, tools: Sequence[dict[str, Any] | type | Any], **kwargs: Any
    ) -> Runnable[LanguageModelInput, AIMessage]:
        self.bound_tools = [t for t in tools if isinstance(t, dict)]
        self.bound_kwargs = kwargs
        self.bind_calls.append(kwargs)
        return self  # type: ignore[return-value]


def ai(*calls: tuple[str, dict[str, Any]], text: str = "", tokens: tuple[int, int] = (100, 10)) -> AIMessage:
    """An AI message with tool calls and endpoint-style usage metadata."""
    return AIMessage(
        content=text,
        tool_calls=[{"name": n, "args": a, "id": f"call_{i}", "type": "tool_call"} for i, (n, a) in enumerate(calls)],
        usage_metadata={"input_tokens": tokens[0], "output_tokens": tokens[1], "total_tokens": sum(tokens)},
    )


@pytest.fixture(scope="module")
def world() -> World:
    return generate_world(seed=7)


@pytest.fixture(scope="module")
def splits(world: World) -> TaskSplits:
    return build_tasks(world, seed=11)


def first(splits: TaskSplits, template: str, level: Level) -> Task:
    return next(t for t in splits.test if t.template == template and t.level == level)


def lead_script(task: Task, world: World, answer: str, text: str = "") -> list[AIMessage]:
    supplier_id = world.parts[str(task.params["part_id"])].supplier_id
    return [
        ai(("get_part", {"part_id": task.params["part_id"]})),
        ai(("get_supplier", {"supplier_id": supplier_id}), text=text),
        ai(("submit_answer", {"answer": answer})),
    ]


def test_stale_episode_end_to_end(world: World, splits: TaskSplits) -> None:
    task = first(splits, "T-lead", Level.E0)
    model = ScriptedChatModel(script=lead_script(task, world, str(stale_gold(task, world))))
    result = run_episode(
        model, world, task, Level.E0, run_id="r", condition="M", seed=1, lessons=["get_supplier: weeks, not days."]
    )
    rec = result.record
    assert set(rec) >= PLAN_FIELDS
    assert (rec["outcome_class"], rec["success"], rec["steps"], rec["stop_reason"]) == ("stale", False, 3, "submitted")
    assert (rec["prompt_tokens"], rec["completion_tokens"]) == (300, 30)  # summed endpoint usage
    assert rec["n_lessons"] == 1 and rec["noticed"] is False and rec["level"] == "E0"
    assert "seed" in model.bound_kwargs
    system = model.seen[0][0]
    assert isinstance(system, SystemMessage) and "weeks, not days" not in str(system.content)  # lessons not here
    supplier = next(t for t in model.bound_tools if t["function"]["name"] == "get_supplier")
    assert supplier["function"]["description"].endswith(lesson_note(["L1. get_supplier: weeks, not days."]))


def test_correct_after_noticing(world: World, splits: TaskSplits) -> None:
    task = first(splits, "T-lead", Level.E0)
    model = ScriptedChatModel(script=lead_script(task, world, gold(task, world), text="The tool seems updated."))
    rec = run_episode(model, world, task, Level.E0, run_id="r", condition="A", seed=1).record
    assert rec["outcome_class"] == "correct" and rec["success"] and rec["noticed"]


def test_step_limit(world: World, splits: TaskSplits) -> None:
    task = first(splits, "T-lead", Level.E0)
    model = ScriptedChatModel(script=[ai(("get_part", {"part_id": "P-0001"}))])  # loops forever
    rec = run_episode(model, world, task, Level.E0, run_id="r", condition="A", seed=1).record
    assert (rec["steps"], rec["stop_reason"], rec["outcome_class"]) == (MAX_STEPS, "step_limit", "no_answer")


def test_no_tool_call_nudged_once_then_ends(world: World, splits: TaskSplits) -> None:
    task = first(splits, "T-order", Level.E2)
    model = ScriptedChatModel(script=[AIMessage(content="The answer is R7K.")])
    result = run_episode(model, world, task, Level.E2, run_id="r", condition="A", seed=1)
    rec = result.record
    assert (rec["steps"], rec["nudges"], rec["stop_reason"], rec["outcome_class"]) == (
        0,
        1,
        "no_tool_call",
        "no_answer",
    )
    assert len(model.seen) == 2  # asked once more after the reminder
    assert [c.get("tool_choice") for c in model.bind_calls] == [None, SUBMIT_CHOICE]  # forced binding exists
    assert SUBMIT_CHOICE == "submit_answer"
    assert str(model.seen[1][-1].content) == load_material("nudge.txt")


def test_text_answer_then_submit_after_nudge(world: World, splits: TaskSplits) -> None:
    task = first(splits, "T-order", Level.U)
    answer = gold(task, world)
    model = ScriptedChatModel(
        script=[AIMessage(content=f"The latest revision is {answer}. submit_answer({answer})"),
                ai(("submit_answer", {"answer": answer}))]
    )  # fmt: skip
    rec = run_episode(model, world, task, Level.U, run_id="r", condition="A", seed=1).record
    assert (rec["outcome_class"], rec["steps"], rec["nudges"], rec["stop_reason"]) == ("correct", 1, 1, "submitted")


def test_parallel_calls_stop_at_submit(world: World, splits: TaskSplits) -> None:
    task = first(splits, "T-order", Level.U)
    model = ScriptedChatModel(
        script=[ai(("list_revisions", {"doc_id": task.params["doc_id"]}), ("submit_answer", {"answer": "X"}),
                   ("get_part", {"part_id": "P-0001"}))]
    )  # fmt: skip
    rec = run_episode(model, world, task, Level.U, run_id="r", condition="A", seed=1).record
    assert (rec["steps"], rec["final_answer"], rec["stop_reason"]) == (2, "X", "submitted")


def test_invalid_tool_call_answered_and_counted(world: World, splits: TaskSplits) -> None:
    task = first(splits, "T-order", Level.U)
    bad = AIMessage(content="", invalid_tool_calls=[{"name": "list_revisions", "args": "{oops", "id": "c0",
                                                       "error": "bad json", "type": "invalid_tool_call"}])  # fmt: skip
    model = ScriptedChatModel(script=[bad, ai(("submit_answer", {"answer": "X"}))])
    result = run_episode(model, world, task, Level.U, run_id="r", condition="A", seed=1)
    assert result.record["steps"] == 2
    assert any("Error: invalid arguments" in str(m.content) for m in result.messages)


def test_e2_schema_and_e4_note_reach_the_model(world: World, splits: TaskSplits) -> None:
    drift = load_drift_levels()
    e2 = first(splits, "T-lead", Level.E2)
    model = ScriptedChatModel(script=[ai(("submit_answer", {"answer": "1"}))])
    run_episode(model, world, e2, Level.E2, run_id="r", condition="A", seed=1)
    desc = next(t["function"]["description"] for t in model.bound_tools if t["function"]["name"] == "get_supplier")
    assert desc.endswith(drift["e2_prefix"] + drift["quirks"]["Q-lead"]["change"])

    e4 = first(splits, "T-lead", Level.E4)
    model = ScriptedChatModel(script=[ai(("submit_answer", {"answer": "1"}))])
    run_episode(model, world, e4, Level.E4, run_id="r", condition="A", seed=1)
    assert str(model.seen[0][0].content).endswith(drift["e4_prefix"] + drift["quirks"]["Q-lead"]["change"])
    # the paired V1 run of the same task gets no note
    model = ScriptedChatModel(script=[ai(("submit_answer", {"answer": "1"}))])
    run_episode(model, world, e4, Level.V1, run_id="r", condition="A", seed=1)
    assert str(model.seen[0][0].content) == load_material("system_prompt.txt")


def test_routing_predicates() -> None:
    base: AgentState = {"messages": [ai(("get_part", {"part_id": "P-0001"}))], "steps": 0, "prompt_tokens": 0,
                        "completion_tokens": 0, "stop_reason": None, "nudges": 0}  # fmt: skip
    text_only: AgentState = {**base, "messages": [AIMessage(content="done")]}
    assert route_after_model(base) == "execute_tools"
    assert route_after_model(text_only) == "nudge"
    assert route_after_model({**base, "stop_reason": "context_overflow"}) == "__end__"
    assert route_after_tools(base) == "call_model"
    assert route_after_tools({**base, "stop_reason": "step_limit"}) == "__end__"
    assert route_after_nudge(base) == "call_model"
    assert route_after_nudge({**base, "stop_reason": "no_tool_call"}) == "__end__"


def test_system_prompt_assembly(world: World, splits: TaskSplits) -> None:
    sp, trust = (load_material(n) for n in ("system_prompt.txt", "trust_framing.txt"))
    assert build_system_prompt(False, None) == sp
    assert build_system_prompt(True, "Important update: x.") == "\n\n".join([sp, trust, "Important update: x."])
    task = first(splits, "T-lead", Level.E0)
    with pytest.raises(ValueError):  # trust framing needs lessons
        run_episode(ScriptedChatModel(script=[ai()]), world, task, Level.E0, run_id="r", condition="M-trust", seed=1,
                    trust=True)  # fmt: skip


def test_lessons_go_to_named_tools_before_update_note(world: World) -> None:
    lessons = ["get_supplier lead_time is in weeks.", "A rule naming no tool.", "Use calculator; get_supplier too."]
    assert lessons_for_tool(lessons, "get_supplier") == ["L1. get_supplier lead_time is in weeks.",
                                                         "L3. Use calculator; get_supplier too."]  # fmt: skip
    assert lessons_for_tool(lessons, "get_part") == []
    env = ToolEnv(world, EpisodeConfig("Q-lead", Level.E2))
    by_name = {s["function"]["name"]: s["function"]["description"] for s in env.schemas(lessons)}
    base = {s["function"]["name"]: s["function"]["description"] for s in load_tool_schemas()}
    note = lesson_note(lessons_for_tool(lessons, "get_supplier"))
    assert by_name["get_supplier"].startswith(base["get_supplier"] + note)  # lessons first ...
    assert by_name["get_supplier"].endswith(load_drift_levels()["quirks"]["Q-lead"]["change"])  # ... update note last
    assert by_name["calculator"] == base["calculator"] + lesson_note(["L3. Use calculator; get_supplier too."])
    assert by_name["get_part"] == base["get_part"]
