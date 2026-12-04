"""Exercise keyed Tapline lookups in /web through the real HTTP client."""

import asyncio
import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import aiohttp
from aiohttp import web
import pytest

from services.environment_service import EnvService
from services.responses_service import SearchResponse
from services.tapline_search_service import SEARCH_URL, USER_AGENT


@pytest.fixture
async def tapline_server(monkeypatch):
    state = SimpleNamespace(
        requests=[], destinations=[], factory_options=[], status=200,
        malformed=False, delay=False,
    )

    async def handle(request):
        state.requests.append({"query": dict(request.query), "headers": dict(request.headers)})
        if state.delay:
            await asyncio.sleep(10)
        if state.status != 200:
            return web.Response(status=state.status, text="private upstream detail")
        if state.malformed:
            return web.Response(text="not JSON", content_type="application/json")
        return web.json_response({"results": [
            {"title": "[Release] @everyone", "url": "https://example.org/a(b)",
             "description": "Current **release** facts. @everyone"},
            {"title": "unsafe", "url": "javascript:alert(1)", "description": "unsafe"},
            {"title": "duplicate", "url": "https://example.org/a(b)", "description": "duplicate"},
            {"url": "https://example.net/docs", "description": None},
        ]})

    app = web.Application()
    app.router.add_get("/v1/brave-search/search", handle)
    runner = web.AppRunner(app, shutdown_timeout=0)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    real_session = aiohttp.ClientSession

    class RoutedSession:
        def __init__(self, **options):
            state.factory_options.append(options)
            self.session = real_session(**options)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            await self.session.close()

        def get(self, url, **options):
            state.destinations.append({
                "url": url, "allow_redirects": options["allow_redirects"],
                "proxy": options["proxy"],
            })
            options.pop("proxy")
            return self.session.get(
                f"http://127.0.0.1:{port}/v1/brave-search/search", **options
            )

    monkeypatch.setattr(aiohttp, "ClientSession", RoutedSession)
    monkeypatch.setattr(EnvService, "get_http_proxy", lambda url: None)
    try:
        yield state
    finally:
        await runner.cleanup()


@pytest.fixture
def command(monkeypatch, tmp_path):
    monkeypatch.setattr(EnvService, "get_allowed_guilds", lambda: [1234])
    monkeypatch.setattr(EnvService, "get_search_roles", lambda: [None])
    monkeypatch.setattr(EnvService, "get_user_input_api_keys", lambda: False)
    monkeypatch.setattr(EnvService, "get_openai_token", lambda: None)
    monkeypatch.setattr(EnvService, "get_openai_model", lambda: None)
    monkeypatch.setattr(EnvService, "save_path", lambda: tmp_path)
    monkeypatch.delenv("WEB_SEARCH_PROVIDER", raising=False)
    monkeypatch.setenv("TAPLINE_API_KEY", "offline-tapline-key")
    from cogs.web_search_cog import WebSearchCog
    responses = SimpleNamespace(search=AsyncMock(return_value=SearchResponse(
        "Synthesized answer", (), "gpt-6.1-sol", {}, 1,
    )))
    parallel = SimpleNamespace(search=AsyncMock(return_value=SearchResponse(
        "Parallel excerpts", (), "", {}, 1,
    )))
    cog = WebSearchCog(None, responses_service=responses, parallel_service=parallel)
    ctx = SimpleNamespace(
        user=SimpleNamespace(id=123, roles=[]), defer=AsyncMock(), respond=AsyncMock(),
    )
    return cog, ctx


async def test_keyed_lookup_sends_key_and_delivers_safe_source_excerpts(
    command, tapline_server, monkeypatch,
):
    cog, ctx = command
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-must-not-be-forwarded")
    await cog.web.callback(cog, ctx, "latest release", provider="tapline")
    cog.responses_service.search.assert_not_awaited()
    cog.parallel_service.search.assert_not_awaited()
    [request] = tapline_server.requests
    assert request["query"] == {"query": "latest release"}
    assert request["headers"]["X-API-Key"] == "offline-tapline-key"
    assert request["headers"]["User-Agent"] == USER_AGENT
    assert "Authorization" not in request["headers"]
    assert tapline_server.destinations == [
        {"url": SEARCH_URL, "allow_redirects": False, "proxy": None},
    ]
    assert all(o["trust_env"] is False for o in tapline_server.factory_options)
    delivered = "\n".join(call.args[0] for call in ctx.respond.call_args_list)
    assert "Current \\*\\*release\\*\\* facts." in delivered
    assert "[\\[Release\\] @everyone](<https://example.org/a%28b%29>)" in delivered
    assert "https://example.net/docs" in delivered
    assert "No excerpt available." in delivered
    assert "javascript:" not in delivered
    assert "duplicate" not in delivered
    assert "offline-tapline-key" not in delivered
    assert all(call.kwargs["allowed_mentions"].everyone is False for call in ctx.respond.call_args_list)


async def test_lookup_returns_up_to_twenty_sources_inline(command, monkeypatch):
    cog, ctx = command

    class ManyResults:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def get(self, url, **options):
            return self

        status = 200

        async def json(self, content_type=None):
            return {"results": [
                {"title": f"Result {n}", "url": f"https://example.org/{n}",
                 "description": "d" * 160}
                for n in range(25)
            ]}

    monkeypatch.setattr(aiohttp, "ClientSession", lambda **options: ManyResults())
    monkeypatch.setattr(EnvService, "get_http_proxy", lambda url: None)
    result = await cog.tapline_service.search("question")
    assert len(result.citations) == 20
    assert result.citations[-1].url == "https://example.org/19"
    await cog.web.callback(cog, ctx, "question", provider="tapline")
    assert all("file" not in call.kwargs for call in ctx.respond.call_args_list)
    assert len(ctx.respond.call_args_list) <= 6


async def test_missing_key_refuses_explicit_tapline_without_request(command, tapline_server, monkeypatch):
    cog, ctx = command
    monkeypatch.delenv("TAPLINE_API_KEY")
    await cog.web.callback(cog, ctx, "question", provider="tapline")
    assert not tapline_server.requests
    assert "TAPLINE_API_KEY" in ctx.respond.call_args.args[0]
    assert ctx.respond.call_args.kwargs["ephemeral"]


@pytest.mark.parametrize("host_key,expected", [(None, "parallel"), ("offline-host-key", "openai")])
async def test_auto_never_selects_tapline(command, tapline_server, monkeypatch, host_key, expected):
    cog, ctx = command
    monkeypatch.setattr(EnvService, "get_openai_token", lambda: host_key)
    await cog.web.callback(cog, ctx, "question")
    assert not tapline_server.requests
    assert cog.parallel_service.search.await_count == (expected == "parallel")
    assert cog.responses_service.search.await_count == (expected == "openai")


@pytest.mark.parametrize("kwargs,expected", [
    ({}, "tapline"),
    ({"model": "gpt-6.1-sol"}, "openai"),
    ({"provider": "parallel"}, "parallel"),
])
async def test_environment_default_and_command_overrides(command, tapline_server, monkeypatch, kwargs, expected):
    cog, ctx = command
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "tapline")
    await cog.web.callback(cog, ctx, "question", **kwargs)
    assert bool(tapline_server.requests) == (expected == "tapline")
    assert cog.parallel_service.search.await_count == (expected == "parallel")
    assert cog.responses_service.search.await_count == (expected == "openai")


async def test_explicit_tapline_skips_personal_openai_keys(command, tapline_server, monkeypatch):
    cog, ctx = command
    monkeypatch.setattr(EnvService, "get_user_input_api_keys", lambda: True)
    database = Mock()
    monkeypatch.setattr(EnvService, "get_api_db", database)
    await cog.web.callback(cog, ctx, "question", provider="tapline")
    database.assert_not_called()
    assert len(tapline_server.requests) == 1


@pytest.mark.parametrize("setting,kwargs", [
    ("disabled", {"provider": "tapline"}),
    ("auto", {"provider": "tapline", "model": "gpt-6.1-sol"}),
])
async def test_disabled_or_model_selection_makes_no_tapline_request(command, tapline_server, monkeypatch, setting, kwargs):
    cog, ctx = command
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", setting)
    await cog.web.callback(cog, ctx, "question", **kwargs)
    assert not tapline_server.requests
    assert ctx.respond.call_args.kwargs["ephemeral"]


@pytest.mark.parametrize("status,message", [
    (401, "rejected the configured API key"),
    (402, "credit or rate limit"),
    (429, "credit or rate limit"),
    (500, "could not complete"),
])
async def test_tapline_http_errors_are_safe_and_never_fall_back(command, tapline_server, status, message):
    cog, ctx = command
    tapline_server.status = status
    await cog.web.callback(cog, ctx, "question", provider="tapline")
    cog.responses_service.search.assert_not_awaited()
    cog.parallel_service.search.assert_not_awaited()
    text = ctx.respond.call_args.args[0]
    assert message in text
    assert "private" not in text
    assert ctx.respond.call_args.kwargs["ephemeral"]


async def test_malformed_body_is_safe(command, tapline_server):
    cog, ctx = command
    tapline_server.malformed = True
    await cog.web.callback(cog, ctx, "question", provider="tapline")
    assert "Tapline returned an invalid search response." == ctx.respond.call_args.args[0]


async def test_timeout_is_safe_without_fallback(command, monkeypatch):
    cog, ctx = command

    class TimeoutSession:
        async def __aenter__(self):
            raise TimeoutError

        async def __aexit__(self, *args):
            pass

    monkeypatch.setattr(aiohttp, "ClientSession", lambda **options: TimeoutSession())
    await cog.web.callback(cog, ctx, "question", provider="tapline")
    cog.parallel_service.search.assert_not_awaited()
    assert "Could not reach Tapline" in ctx.respond.call_args.args[0]


@pytest.mark.parametrize("question", ["  ", "x" * 401])
async def test_invalid_questions_make_no_http_request(command, tapline_server, question):
    cog, ctx = command
    await cog.web.callback(cog, ctx, question, provider="tapline")
    assert not tapline_server.requests
    assert ctx.respond.call_args.kwargs["ephemeral"]


def test_tapline_choice_is_registered_only_with_key(monkeypatch):
    import cogs.web_search_cog as web_search_cog
    monkeypatch.setattr(EnvService, "get_allowed_guilds", lambda: [1234])

    def provider_choices():
        option = next(o for o in web_search_cog.WebSearchCog.web.options if o.name == "provider")
        return [choice.name for choice in option.choices]

    try:
        monkeypatch.setenv("TAPLINE_API_KEY", "offline-tapline-key")
        importlib.reload(web_search_cog)
        assert provider_choices() == ["parallel", "openai", "tapline"]
        monkeypatch.delenv("TAPLINE_API_KEY")
        importlib.reload(web_search_cog)
        assert provider_choices() == ["parallel", "openai"]
    finally:
        monkeypatch.delenv("TAPLINE_API_KEY", raising=False)
        importlib.reload(web_search_cog)
