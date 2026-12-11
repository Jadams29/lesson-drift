# src/tooldrift/learning.py
"""Lesson learning on the v1 training split (PLAN.md §4 "Learning").

Pure pieces: parse the reflection reply, screen a candidate lesson (length, leak filter, dedup), and fill the
reflection prompt (materials/reflection_prompt.txt, fill-ins in materials/README.md).
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from tooldrift.agent import EpisodeResult, request_seed, run_episode
from tooldrift.prompts import format_lessons, load_material
from tooldrift.runner import run_many
from tooldrift.tasks import Task
from tooldrift.tools import Level, load_tool_schemas
from tooldrift.world import World

MAX_ATTEMPTS = 3
MAX_LESSON_WORDS = 40
DEDUP_THRESHOLD = 0.9

# Maps texts to embedding vectors (all-MiniLM-L6-v2 in the real runs; a fake in tests).
Embedder = Callable[[list[str]], list[list[float]]]

# Entity IDs (P-0042, S-013, D-139, A-070) and T-units short part refs (p42).
ENTITY_RE = re.compile(r"\b(?:[PSDA]-\d+|p\d+)\b", re.IGNORECASE)
LESSON_RE = re.compile(r"^LESSON(?:\s+`?(\w+)`?)?\**\s*:\s*(.+)$", re.IGNORECASE)
REVISE_RE = re.compile(r"^REVISE\s+L?(\d+)(?:\s+`?(\w+)`?)?\**\s*:\s*(.+)$", re.IGNORECASE)
REVISE_OTHER_RE = re.compile(r"^REVISE\s+`?(\w+)`?\**\s*:\s*(.+)$", re.IGNORECASE)
NONE_RE = re.compile(r"^NONE\b", re.IGNORECASE)


@dataclass(frozen=True)
class Lesson:
    """One stored lesson (PLAN.md §4 schema).

    Attributes:
        id: 'L1', 'L2', ... in creation order, equal to its position in the prompt list; kept when revised.
        text: The lesson text.
        tools: Tools named in the lesson that were also called in the trajectory it came from.
        quirk_tag: Assigned after the fact (keyword + manual check), for analysis only; None until then.
        source_task: The training task whose failure produced (or last revised) it.
        seed: The learning seed.
        created_step: Index of that task in the learning sequence.
    """

    id: str
    text: str
    tools: tuple[str, ...]
    quirk_tag: str | None
    source_task: str
    seed: int
    created_step: int


@dataclass(frozen=True)
class Reflection:
    """The parsed final line of a reflection reply."""

    kind: Literal["lesson", "revise", "none", "unparsable"]
    text: str | None = None
    target: str | None = None  # lesson id, for kind == "revise"


def with_tool(tool: str | None, text: str) -> str:
    """Lesson text from 'LESSON <tool name>: <text>': prefixed with '<tool>: ' if it is a real tool the text does not
    name already, so the lesson can be placed in that tool's description (reflection prompt revision 2)."""
    text = text.strip(" *`")
    names = {s["function"]["name"] for s in load_tool_schemas()}
    if tool and tool in names and not re.search(rf"\b{re.escape(tool)}\b", text):
        return f"{tool}: {text}"
    return text


def parse_reflection(reply: str) -> Reflection:
    """Parses the reply's last non-empty line: 'LESSON: ...', 'REVISE L<n>: ...' or 'NONE'."""
    lines = [ln.strip().strip("*`").strip() for ln in reply.splitlines() if ln.strip()]
    if not lines:
        return Reflection("unparsable")
    last = lines[-1]
    if m := LESSON_RE.match(last):
        return Reflection("lesson", text=with_tool(m.group(1), m.group(2)))
    if m := REVISE_RE.match(last):
        return Reflection("revise", text=with_tool(m.group(2), m.group(3)), target=f"L{int(m.group(1))}")
    if m := REVISE_OTHER_RE.match(last):  # e.g. "REVISE get_part: ..." (no lesson ID): a new lesson
        return Reflection("lesson", text=with_tool(m.group(1), m.group(2)))
    if NONE_RE.match(last):
        return Reflection("none")
    return Reflection("unparsable")


def leak_reason(lesson: str, task: Task, context: str, gold: str) -> str | None:
    """Returns why a lesson leaks task-specific information, or None if it passes the leak filter.

    Rejects any entity ID (or short part ref) that appears in the task question or the trajectory (`context`), and the
    gold value: numbers compared numerically, other values (revision labels, countries) as whole words, case ignored.
    Yes/no golds are not checked ("no" is an ordinary word).
    """
    seen = {m.upper() for m in ENTITY_RE.findall(f"{task.question}\n{context}")}
    if any(m.upper() in seen for m in ENTITY_RE.findall(lesson)):
        return "entity_id"
    if gold.strip().lower() in ("yes", "no"):
        return None
    try:
        value = float(gold)
    except ValueError:
        pattern = rf"(?<![\w-]){re.escape(gold.strip())}(?![\w-])"
        return "gold_value" if re.search(pattern, lesson, re.IGNORECASE) else None
    numbers = re.findall(r"\d+(?:\.\d+)?", lesson)
    return "gold_value" if any(math.isclose(float(n), value) for n in numbers) else None


def format_trajectory(messages: Sequence[BaseMessage]) -> str:
    """Formats an episode as 'CALL <tool>(<args>)' / 'RESULT <text>' lines, in order."""
    lines: list[str] = []
    for msg in messages:
        if isinstance(msg, AIMessage):
            lines += [f"CALL {c['name']}({json.dumps(c['args'])})" for c in msg.tool_calls]
            lines += [f"CALL {c.get('name')}({c.get('args')})" for c in msg.invalid_tool_calls]
        elif isinstance(msg, ToolMessage):
            lines.append(f"RESULT {msg.content}")
    return "\n".join(lines) if lines else "(no tool calls)"


def format_tool_docs() -> str:
    """One line per tool: '<name>: <v1 description>'."""
    return "\n".join(f"{s['function']['name']}: {s['function']['description']}" for s in load_tool_schemas())


def tools_called(messages: Sequence[BaseMessage]) -> set[str]:
    """Names of all tools the agent called in an episode."""
    return {c["name"] for m in messages if isinstance(m, AIMessage) for c in m.tool_calls}


def tools_named(text: str, called: set[str]) -> tuple[str, ...]:
    """Tools whose names appear in the lesson text and were called in the trajectory (sorted)."""
    names = {s["function"]["name"] for s in load_tool_schemas()}
    return tuple(sorted(n for n in names & called if re.search(rf"\b{re.escape(n)}\b", text)))


def build_reflection_prompt(
    task: Task, answer: str | None, gold: str, messages: Sequence[BaseMessage], lessons: list[str]
) -> str:
    """Fills materials/reflection_prompt.txt for one failed attempt."""
    return load_material("reflection_prompt.txt").format(
        task=task.question,
        answer=answer if answer is not None else "(no answer submitted)",
        gold=gold,
        tool_docs=format_tool_docs(),
        trajectory=format_trajectory(messages),
        lessons=format_lessons(lessons),
    )


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two vectors (0 if either is zero)."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def is_duplicate(candidate: str, existing: list[str], embed: Embedder) -> bool:
    """True if the candidate's cosine similarity to any existing lesson exceeds DEDUP_THRESHOLD (older one is kept)."""
    if not existing:
        return False
    vectors = embed([candidate, *existing])
    return any(cosine(vectors[0], v) > DEDUP_THRESHOLD for v in vectors[1:])


# ----- the loop -----
EventSink = Callable[[dict[str, Any]], None]


def screen(
    refl: Reflection, store: list[Lesson], task: Task, messages: Sequence[BaseMessage], gold: str, embed: Embedder
) -> str:
    """Returns 'candidate' if a reflection yields a lesson worth validating, else the reason it was dropped."""
    if refl.kind in ("none", "unparsable") or refl.text is None:
        return refl.kind
    if refl.kind == "revise" and refl.target not in {lesson.id for lesson in store}:
        return "bad_target"
    if len(refl.text.split()) > MAX_LESSON_WORDS:
        return "too_long"
    if reason := leak_reason(refl.text, task, format_trajectory(messages), gold):
        return f"leak_{reason}"
    if not tools_named(refl.text, {s["function"]["name"] for s in load_tool_schemas()}):
        return "no_tool"  # shown only in the descriptions of the tools it names, so it would never be seen
    others = [lesson.text for lesson in store if lesson.id != refl.target]
    return "duplicate" if is_duplicate(refl.text, others, embed) else "candidate"


def apply_candidate(
    store: list[Lesson], refl: Reflection, tools: tuple[str, ...], task: Task, seed: int, step: int
) -> list[Lesson]:
    """Returns the store with the candidate added (new lesson) or swapped in (revision, same id)."""
    assert refl.text is not None
    if refl.kind == "revise":
        return [
            Lesson(lesson.id, refl.text, tools, lesson.quirk_tag, task.task_id, seed, step)
            if lesson.id == refl.target
            else lesson
            for lesson in store
        ]
    return [*store, Lesson(f"L{len(store) + 1}", refl.text, tools, None, task.task_id, seed, step)]


def reflect(llm: BaseChatModel, task: Task, result: EpisodeResult, store: list[Lesson], seed: int, attempt: int
            ) -> tuple[str, dict[str, int]]:  # fmt: skip
    """Runs the reflection call (no tools) on a failed attempt; returns the reply text and token usage."""
    rec = result.record
    prompt = build_reflection_prompt(task, rec["final_answer"], rec["gold"], result.messages, [s.text for s in store])
    bound = llm.bind(seed=request_seed(task.task_id, seed, f"reflect-a{attempt}", Level.V1))
    reply = bound.invoke([HumanMessage(prompt)])
    usage = getattr(reply, "usage_metadata", None) or {}
    tokens = {"prompt_tokens": usage.get("input_tokens", 0), "completion_tokens": usage.get("output_tokens", 0)}
    return str(reply.content), tokens


def learn_task(
    llm: BaseChatModel, world: World, task: Task, store: list[Lesson], *, seed: int, step: int, embed: Embedder,
    run_id: str = "learn", on_event: EventSink | None = None,
) -> list[Lesson]:  # fmt: skip
    """Learns from one v1 training task (PLAN.md §4 steps 1-3) and returns the updated store.

    Up to MAX_ATTEMPTS attempts. After a failure the reflection may propose a lesson or a revision; a candidate that
    passes screening is shown in the next attempt and is kept only if that attempt succeeds. A dropped or failed
    candidate is discarded. The task ends at the first success, when no candidate survives screening, or after the
    last attempt.
    """
    emit = on_event or (lambda _e: None)
    candidate: tuple[Reflection, list[Lesson]] | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        shown = candidate[1] if candidate else store
        result = run_episode(llm, world, task, Level.V1, run_id=run_id, condition=f"learn-a{attempt}", seed=seed,
                             lessons=[s.text for s in shown] or None)  # fmt: skip
        emit({"event": "episode", "step": step, "attempt": attempt, "lessons_shown": len(shown),
              "record": result.record, "trajectory": format_trajectory(result.messages)})  # fmt: skip
        if result.record["success"]:
            if candidate:
                emit({"event": "kept", "step": step, "attempt": attempt, "kind": candidate[0].kind,
                      "target": candidate[0].target, "text": candidate[0].text})  # fmt: skip
                return candidate[1]
            return store
        if candidate:
            emit({"event": "failed_validation", "step": step, "attempt": attempt, "text": candidate[0].text})
            candidate = None
        if attempt == MAX_ATTEMPTS:
            return store
        reply, tokens = reflect(llm, task, result, store, seed, attempt)
        refl = parse_reflection(reply)
        verdict = screen(refl, store, task, result.messages, result.record["gold"], embed)
        emit({"event": "reflection", "step": step, "attempt": attempt, "verdict": verdict, "kind": refl.kind,
              "target": refl.target, "text": refl.text, "reply": reply, **tokens})  # fmt: skip
        if verdict != "candidate":
            return store
        tools = tools_named(refl.text or "", tools_called(result.messages))
        candidate = (refl, apply_candidate(store, refl, tools, task, seed, step))
    return store


def store_change(before: list[Lesson], after: list[Lesson]) -> tuple[Literal["add", "revise"], Lesson] | None:
    """The one lesson learn_task added or revised (it changes at most one), or None."""
    if len(after) > len(before):
        return "add", after[-1]
    revised = next((new for old, new in zip(before, after, strict=True) if new != old), None)
    return ("revise", revised) if revised is not None else None


def merge_change(store: list[Lesson], kind: Literal["add", "revise"], lesson: Lesson, embed: Embedder
                 ) -> tuple[list[Lesson], str]:  # fmt: skip
    """Applies a lesson kept within a parallel batch to the merged store; returns the store and what happened.

    A revision replaces its target (a later revision in the batch wins). A new lesson is re-checked for duplicates
    against the merged store (another task in the batch may have kept a similar one) and gets the next free id.
    """
    if kind == "revise":
        return [lesson if old.id == lesson.id else old for old in store], "revised"
    if is_duplicate(lesson.text, [old.text for old in store], embed):
        return store, "merge_duplicate"
    return [*store, replace(lesson, id=f"L{len(store) + 1}")], "added"


def learn(
    llm: BaseChatModel, world: World, tasks: Sequence[Task], *, seed: int, embed: Embedder,
    store: list[Lesson] | None = None, run_id: str = "learn", on_event: EventSink | None = None,
    batch_size: int = 1,
) -> list[Lesson]:  # fmt: skip
    """Runs learn_task over the training tasks in order, carrying the store forward.

    With batch_size > 1, each batch of tasks runs in parallel from the same store; the lessons they keep are then
    merged in task order (merge_change). batch_size = 1 is the strictly sequential loop of PLAN.md §4.
    """
    lessons = list(store or [])
    lock = threading.Lock()

    def emit(event: dict[str, Any]) -> None:
        if on_event:
            with lock:
                on_event(event)

    def safe_embed(texts: list[str]) -> list[list[float]]:
        with lock:
            return embed(texts)

    for start in range(0, len(tasks), batch_size):
        batch = list(enumerate(tasks[start : start + batch_size], start=start))
        base = lessons
        jobs = [
            partial(learn_task, llm, world, task, base, seed=seed, step=step, embed=safe_embed, run_id=run_id,
                    on_event=emit)
            for step, task in batch
        ]  # fmt: skip
        for (step, _), after in zip(batch, run_many(jobs, workers=batch_size), strict=True):
            change = store_change(base, after)
            if change is not None:
                kind, lesson = change
                lessons, outcome = merge_change(lessons, kind, lesson, embed)
                emit({"event": "merge", "step": step, "outcome": outcome, "text": lesson.text})
    return lessons


EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def make_embedder(model_name: str = EMBED_MODEL) -> Embedder:
    """Loads the dedup embedding model once and returns an Embedder (PLAN.md §4 step 5)."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer(model_name, device=str(device))

    def embed(texts: list[str]) -> list[list[float]]:
        with torch.no_grad():
            # Expected shape: (len(texts), 384), float32
            vectors = model.encode(texts, convert_to_tensor=True)
        return [[float(x) for x in row] for row in vectors.detach().cpu().numpy()]

    return embed
