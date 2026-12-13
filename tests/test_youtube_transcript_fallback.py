"""YouTube transcript indexing when YouTube blocks the bot's IP address."""

import asyncio
import importlib
import sys

import pytest

pytest.importorskip("llama_index.core")
pytest.importorskip("langchain_openai")
transcript_api = pytest.importorskip("youtube_transcript_api")

from services.environment_service import EnvService
from tests.test_indexing import integrations, mock_context  # noqa: F401

VIDEO_ID = "abcdefghijk"
LINK = "https://youtu.be/abcdefghijk"
BLOCKED = "YouTube blocked the transcript request"
NO_TRANSCRIPT = "must have an accessible English transcript"


def contents(index):
    return " ".join(node.get_content() for node in index.docstore.docs.values())


def direct_transcript(text):
    return transcript_api.FetchedTranscript(
        snippets=[transcript_api.FetchedTranscriptSnippet(text=text, start=0.0, duration=2.0)],
        video_id=VIDEO_ID,
        language="English",
        language_code="en",
        is_generated=False,
    )


@pytest.fixture
def youtube(integrations, monkeypatch):  # noqa: F811
    """Index_handler with a fake YouTube and a recording Apify client."""
    stonebridgeapi = pytest.importorskip("stonebridgeapi")
    module = importlib.import_module("models.index_model")
    monkeypatch.delenv("YOUTUBE_TRANSCRIPT_FALLBACK_TOKEN", raising=False)
    monkeypatch.delenv("YOUTUBE_TRANSCRIPT_FALLBACK_ACTOR", raising=False)
    state = {"direct": None, "items": [], "error": None, "calls": [], "tokens": []}

    def fetch(self, video_id, languages=("en",)):
        if isinstance(state["direct"], Exception):
            raise state["direct"]
        return direct_transcript(state["direct"])

    def call(client, actor_id, run_input, max_charge_usd=None):
        state["calls"].append((actor_id, run_input))
        state["tokens"].append(client._token)
        if state["error"] is not None:
            raise state["error"]
        return state["items"]

    monkeypatch.setattr(transcript_api.YouTubeTranscriptApi, "fetch", fetch)
    monkeypatch.setattr(stonebridgeapi.Client, "call", call)

    def index():
        return asyncio.to_thread(
            module.Index_handler(None, None).index_youtube_transcript,
            LINK,
            mock_context(integrations),
        )

    state["index"] = index
    return state


def ok_item(*texts):
    return {
        "videoId": VIDEO_ID,
        "status": "ok",
        "language": "en",
        "segments": [
            {"start": float(i), "end": float(i + 1), "text": text}
            for i, text in enumerate(texts)
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [transcript_api.IpBlocked, transcript_api.RequestBlocked])
async def test_blocked_request_with_token_uses_fallback(youtube, monkeypatch, error):
    monkeypatch.setenv("YOUTUBE_TRANSCRIPT_FALLBACK_TOKEN", " apify-token ")
    youtube["direct"] = error(VIDEO_ID)
    youtube["items"] = [ok_item("Fallback codename SAFFRON", "second line")]

    assert "SAFFRON" in contents(await youtube["index"]())
    assert youtube["tokens"] == ["apify-token"]
    assert youtube["calls"] == [
        (
            "stonebridgeapi~youtube-transcript-api",
            {
                "videos": [VIDEO_ID],
                "language": "en",
                "fallbackToDefault": False,
                "outputFormat": "segments",
                "includeMetadata": False,
                "includeChapters": False,
            },
        )
    ]


@pytest.mark.asyncio
async def test_fallback_actor_is_configurable(youtube, monkeypatch):
    monkeypatch.setenv("YOUTUBE_TRANSCRIPT_FALLBACK_TOKEN", "apify-token")
    monkeypatch.setenv("YOUTUBE_TRANSCRIPT_FALLBACK_ACTOR", "someone/transcripts")
    youtube["direct"] = transcript_api.IpBlocked(VIDEO_ID)
    youtube["items"] = [ok_item("Configured actor")]

    assert "Configured actor" in contents(await youtube["index"]())
    assert [actor for actor, _ in youtube["calls"]] == ["someone~transcripts"]


@pytest.mark.asyncio
async def test_blocked_request_without_token_is_reported_honestly(youtube):
    youtube["direct"] = transcript_api.RequestBlocked(VIDEO_ID)

    with pytest.raises(ValueError, match=BLOCKED) as raised:
        await youtube["index"]()
    assert NO_TRANSCRIPT not in str(raised.value)
    assert "YOUTUBE_TRANSCRIPT_FALLBACK_TOKEN" in str(raised.value)
    assert youtube["calls"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        transcript_api.NoTranscriptFound(VIDEO_ID, ["en"], None),
        transcript_api.TranscriptsDisabled(VIDEO_ID),
    ],
)
async def test_missing_transcripts_are_never_retried(youtube, monkeypatch, error):
    monkeypatch.setenv("YOUTUBE_TRANSCRIPT_FALLBACK_TOKEN", "apify-token")
    youtube["direct"] = error

    with pytest.raises(ValueError, match=NO_TRANSCRIPT):
        await youtube["index"]()
    assert youtube["calls"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("token", [None, "apify-token"])
async def test_direct_success_is_unchanged(youtube, monkeypatch, token):
    if token:
        monkeypatch.setenv("YOUTUBE_TRANSCRIPT_FALLBACK_TOKEN", token)
    youtube["direct"] = "Direct codename BASIL"

    assert "BASIL" in contents(await youtube["index"]())
    assert youtube["calls"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "items,error,message",
    [
        ([{"videoId": VIDEO_ID, "status": "no_transcript"}], None, NO_TRANSCRIPT),
        ([{"videoId": VIDEO_ID, "status": "error", "error": "Video unavailable"}], None, "Video unavailable"),
        ([], None, "returned no result"),
        (None, "auth", "rejected YOUTUBE_TRANSCRIPT_FALLBACK_TOKEN"),
        (None, "credit", "out of credit"),
    ],
)
async def test_fallback_failures_have_specific_messages(youtube, monkeypatch, items, error, message):
    stonebridgeapi = sys.modules["stonebridgeapi"]
    monkeypatch.setenv("YOUTUBE_TRANSCRIPT_FALLBACK_TOKEN", "apify-token")
    youtube["direct"] = transcript_api.IpBlocked(VIDEO_ID)
    youtube["items"] = items or []
    youtube["error"] = {
        None: None,
        "auth": stonebridgeapi.AuthenticationError("HTTP 401"),
        "credit": stonebridgeapi.InsufficientCreditError("Your Apify account is out of credit (HTTP 402)."),
    }[error]

    with pytest.raises(ValueError, match=message) as raised:
        await youtube["index"]()
    assert "apify-token" not in str(raised.value)
    assert len(youtube["calls"]) == 1


@pytest.mark.asyncio
async def test_token_without_dependency_explains_the_extra(youtube, monkeypatch):
    monkeypatch.setenv("YOUTUBE_TRANSCRIPT_FALLBACK_TOKEN", "apify-token")
    monkeypatch.setitem(sys.modules, "stonebridgeapi", None)
    youtube["direct"] = transcript_api.IpBlocked(VIDEO_ID)

    with pytest.raises(ValueError, match=r"\[youtube-fallback\]"):
        await youtube["index"]()


def test_fallback_settings(monkeypatch):
    monkeypatch.delenv("YOUTUBE_TRANSCRIPT_FALLBACK_TOKEN", raising=False)
    monkeypatch.delenv("YOUTUBE_TRANSCRIPT_FALLBACK_ACTOR", raising=False)
    assert EnvService.get_youtube_transcript_fallback_token() is None
    assert EnvService.get_youtube_transcript_fallback_actor() == "stonebridgeapi~youtube-transcript-api"
    monkeypatch.setenv("YOUTUBE_TRANSCRIPT_FALLBACK_TOKEN", "  ")
    assert EnvService.get_youtube_transcript_fallback_token() is None
    for actor, expected in [
        (" ", "stonebridgeapi~youtube-transcript-api"),
        ("user/actor-name", "user~actor-name"),
        ("user~actor_name.v2", "user~actor_name.v2"),
        ("aBc123XyZ", "aBc123XyZ"),
    ]:
        monkeypatch.setenv("YOUTUBE_TRANSCRIPT_FALLBACK_ACTOR", actor)
        assert EnvService.get_youtube_transcript_fallback_actor() == expected


@pytest.mark.parametrize(
    "actor", ["../runs", "user/actor/extra", "user/ actor", "https://api.example.com", "user?x=1"]
)
def test_fallback_actor_rejects_malformed_ids(monkeypatch, actor):
    monkeypatch.setenv("YOUTUBE_TRANSCRIPT_FALLBACK_ACTOR", actor)
    with pytest.raises(ValueError, match="YOUTUBE_TRANSCRIPT_FALLBACK_ACTOR"):
        EnvService.get_youtube_transcript_fallback_actor()


def test_startup_requires_the_extra_only_when_a_token_is_set(monkeypatch):
    import gpt3discord

    monkeypatch.delenv("YOUTUBE_TRANSCRIPT_FALLBACK_TOKEN", raising=False)
    monkeypatch.delenv("YOUTUBE_TRANSCRIPT_FALLBACK_ACTOR", raising=False)
    monkeypatch.setattr(gpt3discord.importlib.util, "find_spec", lambda name: None)
    gpt3discord.check_youtube_transcript_fallback()
    monkeypatch.setenv("YOUTUBE_TRANSCRIPT_FALLBACK_TOKEN", "apify-token")
    with pytest.raises(RuntimeError, match=r"gpt3discord\[youtube-fallback\]"):
        gpt3discord.check_youtube_transcript_fallback()
    monkeypatch.setenv("YOUTUBE_TRANSCRIPT_FALLBACK_ACTOR", "../runs")
    with pytest.raises(ValueError, match="YOUTUBE_TRANSCRIPT_FALLBACK_ACTOR"):
        gpt3discord.check_youtube_transcript_fallback()
