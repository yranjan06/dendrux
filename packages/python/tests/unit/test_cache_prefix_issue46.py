"""Issue #46 probe: does the cache_control breakpoint land on a byte-stable prefix?

Anthropic only reuses a cached prefix when the next request is byte-identical
up to the flagged block. These tests build real wire payloads with
fold_context + AnthropicProvider._build_api_kwargs and compare the flagged
blocks across requests. No network, no API key.
"""

from __future__ import annotations

from typing import Any

from dendrux.context_blocks import ContextBlock, fold_context, fold_first_message, wire_user_input
from dendrux.llm.anthropic import AnthropicProvider
from dendrux.types import Message, Role

MANUAL = "MANUAL: refunds within 30 days of purchase ..."
SYSTEM = Message(role=Role.SYSTEM, content="You are a support agent.")


def _ctx(*, dynamic: bool) -> list[ContextBlock]:
    blocks = [ContextBlock(MANUAL, placement="stable")]
    if dynamic:
        blocks.append(ContextBlock("date: 1 Dec", placement="dynamic"))
    return blocks


def _payload(messages: list[Message]) -> list[dict[str, Any]]:
    provider = AnthropicProvider(api_key="test-key", model="claude-sonnet-4-6")
    api_kwargs, _ = provider._build_api_kwargs([SYSTEM, *messages], None, {})
    return api_kwargs["messages"]


def _flagged_texts(api_messages: list[dict[str, Any]]) -> list[str]:
    """Text of every content block that carries cache_control, in order."""
    out = []
    for msg in api_messages:
        content = msg["content"]
        if isinstance(content, list):
            out.extend(b["text"] for b in content if "cache_control" in b and "text" in b)
    return out


def _turn1(question: str, *, dynamic: bool) -> list[dict[str, Any]]:
    msgs = fold_context([], _ctx(dynamic=dynamic), question)
    assert msgs is not None
    return _payload(msgs)


def _turn2(*, dynamic: bool) -> list[dict[str, Any]]:
    history = [
        Message(role=Role.USER, content="refund policy?"),
        Message(role=Role.ASSISTANT, content="30 days."),
    ]
    msgs = fold_context(history, _ctx(dynamic=dynamic), "and for gifts?")
    assert msgs is not None
    return _payload(msgs)


# Control: shows the comparison itself is fair. Expected to PASS today.
def test_control_turn2_reuses_turn1_without_dynamic_context() -> None:
    t1_user_flag = _flagged_texts(_turn1("refund policy?", dynamic=False))[0]
    t2_hist0 = _turn2(dynamic=False)[0]["content"][0]["text"]
    assert t1_user_flag == t2_hist0


# Finding A1. Expected to FAIL today: turn 1's flagged block holds the dynamic
# band, which history[0] on turn 2 never has.
def test_turn2_reuses_turn1_prefix_with_dynamic_context() -> None:
    t1_user_flag = _flagged_texts(_turn1("refund policy?", dynamic=True))[0]
    t2_hist0 = _turn2(dynamic=True)[0]["content"][0]["text"]
    assert t1_user_flag == t2_hist0


# Finding A2. Expected to FAIL today: the stable band never ends a block, so
# two users with the same manual share no flagged prefix past the system prompt.
def test_new_conversation_reuses_stable_manual() -> None:
    a = _flagged_texts(_turn1("refund policy?", dynamic=False))
    b = _flagged_texts(_turn1("shipping time?", dynamic=False))
    shared = set(a) & set(b)
    assert any(MANUAL in text for text in shared), f"no shared flagged block holds the manual: {shared}"


# Finding A3. Expected to FAIL today: skill activations precede the stable
# header on turn 1 but are absent from history[0] on turn 2.
def test_activations_do_not_break_stable_head() -> None:
    turn1 = wire_user_input("refund policy?", ["<skill>refunds</skill>"], _ctx(dynamic=False))
    turn2_hist0 = fold_first_message(Message(role=Role.USER, content="refund policy?"), MANUAL).content
    assert turn1 == turn2_hist0
