"""
EatingTikTokVenueScraper -- scrapes a curated list of NYC food TikTok accounts.
"""
from __future__ import annotations

import asyncio
from typing import Any

from tools.nimble_tiktok_tool import NimbleTikTokAccountTool
from utils.logger import get_logger

logger = get_logger(__name__)

CONCURRENCY_LIMIT = 4

NYC_FOOD_TIKTOK_ACCOUNTS = [
    # Influencers
    "nycfoodcoma",
    "nyceeeats",
    "eatingnyc",
    "devourpower",
    "newforkcity",
    "cheatdayeats",
    "foodbabyny",
    "nycfoodgals",
    "notatouristnyc",
    "secretnyc",
    "nycbucketlist",
    "yourgirleats",
    "justineatsfood",
    "feedmeimfamous",
    "nycfoodguide",
    "foodyoda",
    "hungrypost",
    # Food media
    "infatuation",
    "eaterny",
    "firstwefeast",
    "thrillist",
    "bonappetitmag",
    "timeoutnewyork",
    # Platforms
    "resy",
    "opentable",
    # Restaurants
    "donangienyc",
    "lilianyc",
    "dhamakanyc",
    "atomixnyc",
]

NYC_FOOD_TIKTOK_ACCOUNTS = list(dict.fromkeys(NYC_FOOD_TIKTOK_ACCOUNTS))


class EatingTikTokVenueScraper:
    def __init__(self):
        self._account_tool = NimbleTikTokAccountTool()

    def scrape(self) -> list[dict[str, Any]]:
        logger.info(
            f"EatingTikTokVenueScraper: scraping {len(NYC_FOOD_TIKTOK_ACCOUNTS)} accounts"
        )
        results = asyncio.run(self._scrape_all_concurrent())
        logger.info(f"EatingTikTokVenueScraper: collected {len(results)} posts total")
        return results

    async def _scrape_all_concurrent(self) -> list[dict[str, Any]]:
        semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)

        async def scrape_one(handle: str) -> list[dict[str, Any]]:
            async with semaphore:
                loop = asyncio.get_event_loop()
                try:
                    data = await loop.run_in_executor(
                        None, lambda: self._account_tool._run(handle)
                    )
                    return self._normalize_posts(handle, data)
                except Exception as e:
                    logger.error(f"TikTok account scrape failed for @{handle}: {e}")
                    return []

        tasks = [scrape_one(h) for h in NYC_FOOD_TIKTOK_ACCOUNTS]
        results_nested = await asyncio.gather(*tasks)
        return [item for sublist in results_nested for item in sublist]

    @staticmethod
    def _normalize_posts(handle: str, data: dict[str, Any]) -> list[dict[str, Any]]:
        posts = data.get("top_posts_data") or []
        records = []
        for post in posts:
            post_id = post.get("post_id") or ""
            description = post.get("description") or ""
            post_url = post.get("post_url") or (
                f"https://www.tiktok.com/@{handle}/video/{post_id}" if post_id else ""
            )
            records.append({
                "post_id": post_id,
                "caption": description,
                "description": description,
                "creator_handle": handle,
                "posted_at": post.get("create_date") or "",
                "source_tag": f"venue_account:{handle}",
                "tiktok_url": post_url,
            })
        return records
