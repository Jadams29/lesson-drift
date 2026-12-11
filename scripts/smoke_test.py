# scripts/smoke_test.py
"""Smoke-test the vLLM server from Windows (PLAN.md §7 Day 1, §8).

Checks: (1) a plain chat call, (2) a native tool call, (3) thinking is off,
i.e. completion_tokens roughly equals the visible output's token count.

Run: uv run --with openai python scripts/smoke_test.py
"""

from openai import OpenAI

BASE_URL = "http://localhost:8000/v1"
MODEL = "study-model"
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}

client = OpenAI(base_url=BASE_URL, api_key="unused")


def plain_call() -> None:
    """Sends one plain message and prints the reply and token usage."""
    r = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Reply with exactly: pong"}],
        temperature=0.0,
        max_tokens=50,
        extra_body=NO_THINK,
    )
    print("[1] plain:", repr(r.choices[0].message.content), "| usage:", r.usage)


def tool_call() -> None:
    """Offers one tool and checks the model calls it with a parsed argument."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_part",
                "description": "Look up a part by ID.",
                "parameters": {
                    "type": "object",
                    "properties": {"part_id": {"type": "string"}},
                    "required": ["part_id"],
                },
            },
        }
    ]
    r = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "What is the weight of part P-0042?"}],
        tools=tools,
        temperature=0.0,
        max_tokens=200,
        extra_body=NO_THINK,
    )
    calls = r.choices[0].message.tool_calls
    print("[2] tool_calls:", [(c.function.name, c.function.arguments) for c in calls or []])
    assert calls, "FAIL: no tool call parsed"


def thinking_probe() -> None:
    """Compares completion_tokens with a rough count of the visible output."""
    r = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "In two sentences, what is a bill of materials?"}],
        temperature=0.0,
        max_tokens=300,
        extra_body=NO_THINK,
    )
    text = r.choices[0].message.content or ""
    approx = len(text.split()) * 1.4  # rough words-to-tokens ratio
    print(f"[3] visible ~{approx:.0f} tok vs completion_tokens={r.usage.completion_tokens}")
    print("    text:", repr(text[:200]))
    assert "<think>" not in text, "FAIL: thinking text leaked into the output"
    assert r.usage.completion_tokens < approx * 2 + 20, "FAIL: hidden tokens likely (thinking on?)"


if __name__ == "__main__":
    plain_call()
    tool_call()
    thinking_probe()
    print("SMOKE TEST PASSED")
