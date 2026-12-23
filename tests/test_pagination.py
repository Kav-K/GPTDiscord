"""Shared code/search/index answer pagination must retain every character."""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from models.embed_statics_model import EmbedStatics


@pytest.mark.parametrize("length", [0, 1, 3499, 3500, 3501, 7000, 7001, 14003])
def test_chat_pagination_retains_full_output_within_discord_embed_bounds(length):
    text = ("0123456789π🌈" * (length // 12 + 1))[:length]
    pages = EmbedStatics.paginate_chat_embed(text)
    assert "".join(page.description for page in pages) == text
    assert all(0 < len(page.description) <= 3500 for page in pages)
    assert all(len(page.description) <= 4096 for page in pages)
    if len(pages) == 1:
        assert pages[0].title == ""
    elif pages:
        assert [page.title for page in pages] == [
            str(index) for index in range(1, len(pages) + 1)
        ]


def test_split_text_breaks_at_newlines_and_keeps_every_character():
    text = "".join(f"line {number} of the answer\n" for number in range(40))
    chunks = EmbedStatics.split_text(text, 100)
    assert "".join(chunks) == text
    assert all(len(chunk) <= 100 and chunk.endswith("\n") for chunk in chunks)


def test_split_text_handles_long_lines_and_blank_runs():
    text = "intro\n" + "x" * 250
    chunks = EmbedStatics.split_text(text, 100)
    assert "".join(chunks) == text
    # The early newline is ignored rather than producing a tiny first chunk
    assert 90 < len(chunks[0]) <= 100
    blank_run = EmbedStatics.split_text("a" * 90 + "\n" * 150 + "b", 100)
    assert all(chunk.strip() for chunk in blank_run)


def test_chat_pagination_reopens_code_blocks_on_the_next_page():
    code = [f"print({number})" for number in range(1000)]
    text = "Intro\n```python\n" + "\n".join(code) + "\n```\nOutro"
    pages = [page.description for page in EmbedStatics.paginate_chat_embed(text)]
    assert len(pages) > 2
    assert all(len(page) <= 3500 and page.count("```") == 2 for page in pages)
    assert all(page.startswith("```python\n") for page in pages[1:])
    assert all(page.endswith("\n```") for page in pages[:-1])
    assert [
        line for page in pages for line in page.splitlines() if "print" in line
    ] == code


@pytest.mark.parametrize("padding", range(60, 101))
def test_split_text_never_cuts_through_a_fence(padding):
    text = "a" * padding + "\n```js\none\n```\ntwo\n```\n" + "b" * 120 + "\n```"
    chunks = EmbedStatics.split_text(text, 100)
    assert all(len(chunk) <= 100 and chunk.count("```") % 2 == 0 for chunk in chunks)
    assert not any("```js\n```" in chunk for chunk in chunks)
    assert sum(chunk.count("```js\none\n```") for chunk in chunks) == 1


async def test_paginate_and_send_repairs_code_blocks(monkeypatch, tmp_path):
    monkeypatch.setenv("ALLOWED_GUILDS", "1")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    cog_class = importlib.import_module("cogs.text_service_cog").GPT3ComCon
    ctx = SimpleNamespace(reply=AsyncMock(), channel=SimpleNamespace(send=AsyncMock()))
    text = "```python\n" + "value = 1\n" * 400 + "```"
    last_message = await cog_class.paginate_and_send(
        SimpleNamespace(TEXT_CUTOFF=1900), text, ctx
    )
    calls = ctx.reply.await_args_list + ctx.channel.send.await_args_list
    chunks = [call.args[0] for call in calls]
    assert len(chunks) == 3
    for chunk in chunks:
        assert len(chunk) <= 1900
        assert chunk.startswith("```python\n") and chunk.endswith("\n```")
    assert last_message is ctx.channel.send.return_value
