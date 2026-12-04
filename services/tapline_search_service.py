"""Keyed Tapline web search (Brave results) source lookups for /web."""

import asyncio

import aiohttp
import discord

from services.environment_service import EnvService
from services.responses_service import (
    Citation, ResponsesError, SearchResponse, _citation_url,
)

SEARCH_URL = "https://api.tapline.sh/v1/brave-search/search"
USER_AGENT = "GPTDiscord-web-search/13.2.6"
MAX_QUESTION_LENGTH = 400
MAX_RESULTS = 20


def _search_response(data):
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ResponsesError("Tapline returned an invalid search response.")
    citations, excerpts, seen = [], [], set()
    for item in data["results"]:
        if not isinstance(item, dict):
            continue
        url = _citation_url(item.get("url"))
        if not url or url in seen:
            continue
        seen.add(url)
        title = item.get("title")
        title = title if isinstance(title, str) and title.strip() else url
        citations.append(Citation(title, url))
        description = item.get("description")
        text = description[:1800] if isinstance(description, str) else ""
        # Descriptions are untrusted source text, not bot-authored answers or links.
        excerpts.append(
            f"**Source {len(citations)}**\n"
            + discord.utils.escape_markdown(text or "No excerpt available.")
        )
        if len(citations) == MAX_RESULTS:
            break
    return SearchResponse(
        text=("Web source excerpts from Tapline (Brave results):\n\n" + "\n\n".join(excerpts))
        if excerpts else "Tapline found no web sources for this question.",
        citations=tuple(citations), model="", usage={}, search_calls=1,
    )


class TaplineSearchService:
    """One bounded HTTP request per standalone search with the host's Tapline key."""

    async def search(self, question):
        question = question.strip()
        if not question:
            raise ValueError("Enter a question to search for.")
        if len(question) > MAX_QUESTION_LENGTH:
            raise ValueError("Keep Tapline search questions under 400 characters.")
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
            "X-API-Key": EnvService.get_tapline_api_key(),
        }
        try:
            async with asyncio.timeout(45):
                async with aiohttp.ClientSession(
                    trust_env=False, timeout=aiohttp.ClientTimeout(total=30),
                ) as client:
                    async with client.get(
                        SEARCH_URL, params={"query": question}, headers=headers,
                        proxy=EnvService.get_http_proxy(SEARCH_URL),
                        allow_redirects=False,
                    ) as response:
                        if response.status in {401, 403}:
                            raise ResponsesError(
                                "Tapline rejected the configured API key. Check TAPLINE_API_KEY."
                            )
                        if response.status in {402, 429}:
                            raise ResponsesError(
                                "Tapline's credit or rate limit was reached. Try again later."
                            )
                        if response.status != 200:
                            raise ResponsesError(
                                "Tapline could not complete the search. Try again later."
                            )
                        data = await response.json(content_type=None)
            return _search_response(data)
        except (TimeoutError, aiohttp.ClientError):
            raise ResponsesError(
                "Could not reach Tapline search. Please try again shortly."
            ) from None
        except (ValueError, TypeError, UnicodeError):
            raise ResponsesError("Tapline returned an invalid search response.") from None
