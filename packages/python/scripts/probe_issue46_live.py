"""Live check for issue #46: does Anthropic actually read the stable manual from cache?

Needs ANTHROPIC_API_KEY. Makes 3 small calls with claude-haiku-4-5 (a few cents).
Run from packages/python:  python scripts/probe_issue46_live.py
"""

import asyncio

from dendrux.context_blocks import ContextBlock, fold_context
from dendrux.llm.anthropic import AnthropicProvider
from dendrux.types import Message, Role

# ~10k tokens, well above Anthropic's minimum cacheable prefix.
MANUAL = "\n".join(
    f"Policy {i}: items in category {i % 17} may be returned within {10 + i % 20} days "
    f"if unused, with receipt, except clearance stock and gift cards."
    for i in range(400)
)
SYSTEM = Message(role=Role.SYSTEM, content="You are a support agent. Answer in one short sentence.")
CTX = [
    ContextBlock(MANUAL, placement="stable"),
    ContextBlock("date: 1 Dec", placement="dynamic"),
]


def show(label: str, usage) -> None:
    print(
        f"{label:<22} cache_write={usage.cache_creation_input_tokens or 0:>6}  "
        f"cache_read={usage.cache_read_input_tokens or 0:>6}  fresh_input={usage.input_tokens:>6}"
    )


async def main() -> None:
    llm = AnthropicProvider(model="claude-haiku-4-5", max_tokens=60)

    # Conversation A, turn 1
    t1 = fold_context([], CTX, "What is the refund window for category 3?")
    r1 = await llm.complete([SYSTEM, *t1])
    show("A turn 1", r1.usage)

    # Conversation A, turn 2 (history = raw turn, as a dev stores it)
    history = [
        Message(role=Role.USER, content="What is the refund window for category 3?"),
        Message(role=Role.ASSISTANT, content=r1.text or "ok"),
    ]
    t2 = fold_context(history, CTX, "And for category 5?")
    r2 = await llm.complete([SYSTEM, *t2])
    show("A turn 2", r2.usage)

    # Conversation B, turn 1 (different user, same manual)
    b1 = fold_context([], CTX, "Can I return clearance stock?")
    rb = await llm.complete([SYSTEM, *b1])
    show("B turn 1 (new user)", rb.usage)

    print("\nIf the manual were cached, A turn 2 and B turn 1 would show cache_read ~10k.")


asyncio.run(main())
