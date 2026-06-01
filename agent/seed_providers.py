"""
Seed Providers — curated list of known NYC restaurant review and ranking sources.

These URLs are crawled directly each run (bypassing the search step) to ensure
high-yield restaurant sources are always included in the web batch.
"""
from __future__ import annotations

import asyncio
from typing import Any

from tools.nimble_extract_tool import NimbleExtractTool
from utils.logger import get_logger

logger = get_logger(__name__)

CONCURRENCY_LIMIT = 5

# Each entry: (url, label) — label is for logging only.
SEED_URLS: list[tuple[str, str]] = [
    # -- The Infatuation ------------------------------------------------
    ("https://www.theinfatuation.com/new-york/guides/best-new-restaurants-nyc", "Infatuation -- best new"),
    ("https://www.theinfatuation.com/new-york/guides/hottest-restaurants-nyc-right-now", "Infatuation -- hottest right now"),
    ("https://www.theinfatuation.com/new-york/guides/best-restaurants-nyc", "Infatuation -- best restaurants"),
    ("https://www.theinfatuation.com/new-york/guides/best-date-night-restaurants-nyc", "Infatuation -- best date night"),
    ("https://www.theinfatuation.com/new-york/guides/best-cheap-eats-nyc", "Infatuation -- best cheap eats"),

    # -- Eater NY -------------------------------------------------------
    ("https://ny.eater.com/maps/best-new-restaurants-nyc", "Eater NY -- best new"),
    ("https://ny.eater.com/maps/best-restaurants-nyc", "Eater NY -- best restaurants"),
    ("https://ny.eater.com/maps/nyc-heatmap-best-restaurants", "Eater NY -- heatmap"),

    # -- NY Times -------------------------------------------------------
    ("https://www.nytimes.com/reviews/dining", "NY Times -- dining reviews"),
    ("https://www.nytimes.com/article/best-restaurants-nyc.html", "NY Times -- best restaurants NYC"),

    # -- Grub Street / NY Mag -------------------------------------------
    ("https://www.grubstreet.com/restaurant-reviews/", "Grub Street -- restaurant reviews"),
    ("https://www.grubstreet.com/article/best-new-restaurants-nyc.html", "Grub Street -- best new"),

    # -- TimeOut NYC ----------------------------------------------------
    ("https://www.timeout.com/newyork/restaurants/best-restaurants-in-nyc", "TimeOut -- best restaurants"),
    ("https://www.timeout.com/newyork/restaurants/best-new-restaurants-in-nyc", "TimeOut -- best new restaurants"),
    ("https://www.timeout.com/newyork/restaurants/best-cheap-eats-in-nyc", "TimeOut -- best cheap eats"),

    # -- Michelin Guide -------------------------------------------------
    ("https://guide.michelin.com/us/en/new-york-state/new-york/restaurants", "Michelin -- NYC restaurants"),
    ("https://guide.michelin.com/us/en/new-york-state/new-york/restaurants/bib-gourmand", "Michelin -- Bib Gourmand NYC"),

    # -- Bon Appetit ----------------------------------------------------
    ("https://www.bonappetit.com/best-new-restaurants", "Bon Appetit -- best new restaurants"),
    ("https://www.bonappetit.com/story/hot-10-best-new-restaurants", "Bon Appetit -- hot 10"),

    # -- Additional high-yield sources ----------------------------------
    ("https://www.thrillist.com/eat/new-york/best-new-restaurants-nyc", "Thrillist -- best new NYC"),
    ("https://www.thrillist.com/eat/new-york/best-restaurants-in-nyc-right-now", "Thrillist -- best right now"),
    ("https://www.opentable.com/lists/best-restaurants-new-york", "OpenTable -- best NYC"),
    ("https://www.yelp.com/search?find_desc=Restaurants&find_loc=New+York%2C+NY&sortby=rating&attrs=NewOnYelp", "Yelp -- new and top-rated NYC"),
]


async def crawl_seed_providers(
    extract_tool: NimbleExtractTool,
    existing_urls: set[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Crawl all seed provider URLs via Nimble Extract.
    Returns a list of dicts matching the web_batch format:
      {"url": ..., "content": ..., "query_used": "seed_provider"}
    Skips URLs already present in *existing_urls*.
    """
    existing_urls = existing_urls or set()
    to_crawl = [(url, label) for url, label in SEED_URLS if url not in existing_urls]
    logger.info(
        f"Seed Providers: {len(to_crawl)} URLs to crawl "
        f"({len(SEED_URLS) - len(to_crawl)} already fetched)"
    )

    semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)

    async def extract_one(url: str, label: str) -> dict[str, Any]:
        async with semaphore:
            loop = asyncio.get_event_loop()
            try:
                result = await loop.run_in_executor(
                    None, lambda: extract_tool._run(url)
                )
                status = "ok" if result.get("content") else "empty"
                logger.info(f"  Seed [{status}] {label}: {url}")
                return {
                    "url": result["url"],
                    "content": result.get("content"),
                    "query_used": "seed_provider",
                }
            except Exception as e:
                logger.error(f"  Seed [FAIL] {label}: {url} -- {e}")
                return {"url": url, "content": None, "query_used": "seed_provider"}

    tasks = [extract_one(url, label) for url, label in to_crawl]
    results = await asyncio.gather(*tasks)
    successful = [r for r in results if r.get("content")]
    logger.info(f"Seed Providers: {len(successful)}/{len(to_crawl)} pages returned content")
    return successful
