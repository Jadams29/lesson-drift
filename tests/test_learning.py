# tests/test_learning.py
"""Learning pieces (PLAN.md §4): reflection parsing, leak filter, prompt fill-ins, dedup."""

from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from test_agent import ScriptedChatModel, ai

from tooldrift import learning
from tooldrift.learning import (
    Lesson,
    Reflection,
    build_reflection_prompt,
    format_trajectory,
    is_duplicate,
    leak_reason,
    learn_task,
    merge_change,
    parse_reflection,
    store_change,
    tools_named,
)
from tooldrift.oracle import gold
from tooldrift.runner import run_many
from tooldrift.tasks import Task, TaskSplits, build_tasks
from tooldrift.world import World, generate_world


@pytest.fixture(scope="module")
def world() -> World:
    return generate_world(seed=7)


@pytest.fixture(scope="module")
def splits(world: World) -> TaskSplits:
    return build_tasks(world, seed=11)


def first(splits: TaskSplits, template: str) -> Task:
    return next(t for t in splits.train if t.template == template)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("I misread the unit.\nLESSON: get_supplier returns lead time in weeks.",
         Reflection("lesson", text="get_supplier returns lead time in weeks.")),
        ("Reasoning.\n**LESSON:** list_revisions is newest first.\n",
         Reflection("lesson", text="list_revisions is newest first.")),
        ("Reasoning.\nREVISE L2: corrected text", Reflection("revise", text="corrected text", target="L2")),
        ("Reasoning.\nREVISE 3: corrected text", Reflection("revise", text="corrected text", target="L3")),
        ("Reasoning.\nREVISE get_part: new text", Reflection("lesson", text="get_part: new text")),
        ("Reasoning.\nLESSON get_supplier: Returns lead_time in weeks.",
         Reflection("lesson", text="get_supplier: Returns lead_time in weeks.")),
        ("Reasoning.\nLESSON get_supplier: get_supplier gives weeks.",
         Reflection("lesson", text="get_supplier gives weeks.")),
        ("Reasoning.\nLESSON `list_revisions`: newest first.",
         Reflection("lesson", text="list_revisions: newest first.")),
        ("Reasoning.\nLESSON foo: some rule.", Reflection("lesson", text="some rule.")),
        ("Reasoning.\nREVISE L2 get_part: fixed", Reflection("revise", text="get_part: fixed", target="L2")),
        ("The mistake was arithmetic.\nNONE", Reflection("none")),
        ("LESSON: x\nThen some trailing chatter", Reflection("unparsable")),
        ("", Reflection("unparsable")),
    ],
)  # fmt: skip
def test_parse_reflection(reply: str, expected: Reflection) -> None:
    assert parse_reflection(reply) == expected


def test_leak_entity_ids(splits: TaskSplits) -> None:
    task = first(splits, "T-units")  # question contains a short ref like 'p44'
    ref = next(w.strip("?,.") for w in task.question.split() if w.startswith("p") and w.strip("?,.")[1:].isdigit())
    traj = 'RESULT {"supplier_id": "S-013"}'
    assert leak_reason(f"Convert {ref} before calling get_part.", task, traj, "1.50") == "entity_id"
    assert leak_reason("The supplier S-013 is slow.", task, traj, "1.50") == "entity_id"
    # an ID that is not from this task is a generic example and passes
    assert leak_reason("Write IDs like P-9999, not p9999.", task, traj, "1.50") is None


def test_leak_gold_values(splits: TaskSplits) -> None:
    task = first(splits, "T-lead")
    assert leak_reason("Lead time is 84 days.", task, "", "84.00") == "gold_value"
    assert leak_reason("Multiply weeks by 7 to get days.", task, "", "84.00") is None
    order = first(splits, "T-order")
    assert leak_reason("The current revision is qmt.", order, "", "QMT") == "gold_value"
    assert leak_reason("The current revision is the first item.", order, "", "QMT") is None
    date = first(splits, "T-date")
    assert leak_reason("If no day can exceed 12, read the date as day first.", date, "", "no") is None


def test_trajectory_and_prompt(splits: TaskSplits) -> None:
    task = first(splits, "T-lead")
    msgs = [
        AIMessage(content="", tool_calls=[{"name": "get_part", "args": {"part_id": "P-0001"}, "id": "c1"}]),
        ToolMessage(content='{"part_id": "P-0001"}', tool_call_id="c1"),
        AIMessage(content="done"),
    ]
    assert format_trajectory(msgs) == 'CALL get_part({"part_id": "P-0001"})\nRESULT {"part_id": "P-0001"}'
    assert format_trajectory([AIMessage(content="hi")]) == "(no tool calls)"
    prompt = build_reflection_prompt(task, None, "84.00", msgs, ["Old lesson."])
    assert task.question in prompt and "(no answer submitted)" in prompt and "L1. Old lesson." in prompt
    assert "get_supplier: " in prompt  # tool docs, one line per tool
    assert "{" + "trajectory}" not in prompt


def test_tools_named() -> None:
    text = "get_supplier reports weeks; check get_part first."
    assert tools_named(text, {"get_supplier", "search_parts"}) == ("get_supplier",)


def test_is_duplicate() -> None:
    vecs = {"a": [1.0, 0.0], "a2": [0.99, 0.05], "b": [0.0, 1.0]}

    def embed(texts: list[str]) -> list[list[float]]:
        return [vecs[t] for t in texts]

    assert is_duplicate("a2", ["b", "a"], embed)
    assert not is_duplicate("b", ["a"], embed)
    assert not is_duplicate("a", [], embed)


# ----- the loop (scripted model: agent turns and reflection replies share one script) -----
def run_learn(world: World, task: Task, script: list[AIMessage], store: list[Lesson] | None = None
              ) -> tuple[list[Lesson], list[dict[str, Any]], ScriptedChatModel]:  # fmt: skip
    model = ScriptedChatModel(script=script)
    events: list[dict[str, Any]] = []
    out = learn_task(model, world, task, list(store or []), seed=1, step=4, embed=fake_embed, on_event=events.append)
    return out, events, model


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Identical texts are duplicates; different texts are orthogonal."""
    distinct = sorted(set(texts))
    return [[1.0 if t == d else 0.0 for d in distinct] for t in texts]  # one-hot: equal texts -> cosine 1, else 0


def submit(answer: str) -> AIMessage:
    return ai(("submit_answer", {"answer": answer}))


def reflection(line: str) -> AIMessage:
    return AIMessage(content=f"I misread the tool.\n{line}", usage_metadata={"input_tokens": 900, "output_tokens": 40,
                                                                             "total_tokens": 940})  # fmt: skip


LESSON = "get_supplier reports lead_time in weeks; multiply by 7 for days."


def test_first_attempt_success_learns_nothing(world: World, splits: TaskSplits) -> None:
    task = first(splits, "T-lead")
    store, events, model = run_learn(world, task, [submit(gold(task, world))])
    assert store == [] and [e["event"] for e in events] == ["episode"] and len(model.seen) == 1


def test_lesson_kept_when_next_attempt_passes(world: World, splits: TaskSplits) -> None:
    task = first(splits, "T-lead")
    store, events, model = run_learn(world, task, [submit("0"), reflection(f"LESSON: {LESSON}"),
                                                   submit(gold(task, world))])  # fmt: skip
    assert [(s.id, s.text, s.source_task, s.created_step) for s in store] == [("L1", LESSON, task.task_id, 4)]
    assert [e["event"] for e in events] == ["episode", "reflection", "episode", "kept"]
    assert events[1]["prompt_tokens"] == 900
    supplier = next(t for t in model.bound_tools if t["function"]["name"] == "get_supplier")  # attempt 2's tools
    assert f"L1. {LESSON}" in supplier["function"]["description"]  # the candidate is shown in its tool's docs
    assert not model.seen[1][0].content.startswith("You are")  # the reflection call is a plain user prompt


def test_lesson_dropped_when_next_attempt_fails(world: World, splits: TaskSplits) -> None:
    task = first(splits, "T-lead")
    store, events, _ = run_learn(world, task, [submit("0"), reflection(f"LESSON: {LESSON}"), submit("1"),
                                               reflection("NONE")])  # fmt: skip
    assert store == []
    assert [e["event"] for e in events] == ["episode", "reflection", "episode", "failed_validation", "reflection"]
    assert events[-1]["verdict"] == "none"


def test_three_attempts_at_most(world: World, splits: TaskSplits) -> None:
    task = first(splits, "T-lead")
    script = [submit("0"), reflection(f"LESSON: {LESSON}"), submit("1"), reflection("LESSON: get_part rule."),
              submit("2")]  # fmt: skip
    store, events, model = run_learn(world, task, script)
    assert store == [] and len(model.seen) == 5
    assert [e["attempt"] for e in events if e["event"] == "episode"] == [1, 2, 3]


@pytest.mark.parametrize(
    ("line", "verdict"),
    [("LESSON: The answer is {gold} days.", "leak_gold_value"), ("REVISE L7: whatever", "bad_target"),
     ("LESSON: " + "word " * 41, "too_long"), ("LESSON: Always double-check the arithmetic.", "no_tool"),
     (f"LESSON: {LESSON}", "duplicate"), ("Just chatter", "unparsable")],
)  # fmt: skip
def test_screened_out_candidates_end_the_task(world: World, splits: TaskSplits, line: str, verdict: str) -> None:
    task = first(splits, "T-lead")
    old = [Lesson("L1", LESSON, (), None, "train-000", 1, 0)]
    store, events, model = run_learn(world, task, [submit("0"), reflection(line.format(gold=gold(task, world)))], old)
    assert store == old and events[-1]["verdict"] == verdict and len(model.seen) == 2


def test_revision_keeps_id(world: World, splits: TaskSplits) -> None:
    task = first(splits, "T-lead")
    old = [Lesson("L1", "get_supplier lead time is in days.", (), None, "train-000", 1, 0)]
    store, events, _ = run_learn(world, task, [submit("0"), reflection(f"REVISE L1: {LESSON}"),
                                               submit(gold(task, world))], old)  # fmt: skip
    assert [(s.id, s.text, s.source_task) for s in store] == [("L1", LESSON, task.task_id)]
    assert events[-1] == {"event": "kept", "step": 4, "attempt": 2, "kind": "revise", "target": "L1", "text": LESSON}


# ----- parallel batches (4x scale-up) -----
def mk(i: int, text: str, task: str = "train-001") -> Lesson:
    return Lesson(f"L{i}", text, (), None, task, 1, 0)


def test_run_many_keeps_order() -> None:
    jobs = [lambda i=i: i * i for i in range(20)]
    assert run_many(jobs, workers=8) == [i * i for i in range(20)] == run_many(jobs, workers=1)


def test_store_change() -> None:
    a, b = mk(1, "get_part: a"), mk(2, "get_supplier: b")
    assert store_change([a], [a]) is None
    assert store_change([a], [a, b]) == ("add", b)
    revised = mk(1, "get_part: a2", "train-009")
    assert store_change([a, b], [revised, b]) == ("revise", revised)


def test_merge_change() -> None:
    store = [mk(1, "get_part: a")]
    new, outcome = merge_change(store, "add", mk(2, "get_supplier: b"), fake_embed)
    assert outcome == "added" and [s.id for s in new] == ["L1", "L2"]
    # a second task in the same batch also proposed L2 (its own numbering): it gets the next free id
    newer, outcome = merge_change(new, "add", mk(2, "list_revisions: c"), fake_embed)
    assert outcome == "added" and [s.id for s in newer] == ["L1", "L2", "L3"]
    same, outcome = merge_change(newer, "add", mk(4, "get_supplier: b"), fake_embed)
    assert outcome == "merge_duplicate" and same == newer
    rev, outcome = merge_change(newer, "revise", mk(1, "get_part: a2"), fake_embed)
    assert outcome == "revised" and rev[0].text == "get_part: a2" and len(rev) == 3


def test_learn_in_batches_merges_in_task_order(world: World, splits: TaskSplits, monkeypatch: pytest.MonkeyPatch
                                               ) -> None:  # fmt: skip
    seen_stores: list[int] = []

    def fake_learn_task(llm: Any, world: World, task: Task, store: list[Lesson], **kw: Any) -> list[Lesson]:
        seen_stores.append(len(store))
        return [*store, mk(len(store) + 1, f"get_part: rule from {task.task_id}", task.task_id)]

    monkeypatch.setattr(learning, "learn_task", fake_learn_task)
    tasks = splits.train[:5]
    out = learning.learn(None, world, tasks, seed=1, embed=fake_embed, batch_size=2)  # type: ignore[arg-type]
    assert [s.id for s in out] == ["L1", "L2", "L3", "L4", "L5"]
    assert [s.source_task for s in out] == [t.task_id for t in tasks]
    assert sorted(seen_stores) == [0, 0, 2, 2, 4]  # each batch starts from the merged store of the previous one
