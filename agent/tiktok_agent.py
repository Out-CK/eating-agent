"""
EatingTikTokAgent -- discovers trending NYC restaurants via TikTok and inserts them
into the Supabase event_entry_database.

Pipeline:
  0. Scrape curated NYC food TikTok accounts directly.
  1. Search food-related hashtags concurrently.
  2. Merge, deduplicate by post_id, keyword-filter.
  3. Fetch full video pages for high-signal videos.
  4. Parse with Claude -> EventEntry objects.
  5. Assign IDs, dedup intra-batch and cross-DB.
  6. Insert into event_entry_database.
"""
from __future__ import annotations

import asyncio
import re
import time
from datetime import datetime

from agent.duplicate_finder import DuplicateFinder
from agent.tiktok_parser import EatingTikTokParser
from agent.tiktok_venue_scraper import EatingTikTokVenueScraper
from agent.web_batch_parser import EventEntry
from db.operations import insert_event_entries, get_existing_venue_coords
from db.supabase_client import get_supabase_client
from tools.nimble_tiktok_tool import NimbleTikTokHashtagTool, NimbleTikTokVideoTool
from utils.geocoder import enrich_entries_with_coords
from utils.id_generator import IDGenerator
from utils.logger import get_logger

logger = get_logger(__name__)

CONCURRENCY_LIMIT = 4

FOOD_HASHTAGS = [
    "nycfood",
    "nycfoodie",
    "nycrestaurants",
    "nyceats",
    "nycfoodfinds",
    "nycdining",
    "nycbrunch",
    "nychiddengem",
    "nycdate",
    "foodtok",
    "nycpizza",
    "nycramen",
    "nycbites",
]

_FOOD_KEYWORDS_RE = re.compile(
    r"\b(restaurant|dining|eat|food|brunch|dinner|lunch|reservation|resy|opentable|"
    r"tasting menu|omakase|pasta|pizza|ramen|sushi|taco|cocktail|"
    r"michelin|zagat|infatuation|eater|chef|kitchen|menu|cuisine|"
    r"manhattan|brooklyn|queens|williamsburg|west village|east village|soho|tribeca|"
    r"les|chelsea|greenpoint|bushwick|dumbo|park slope|harlem|chinatown|flushing|koreatown)\b",
    re.IGNORECASE,
)

_HIGH_SIGNAL_RE = re.compile(
    r"\b(reservation|resy|opentable|tock|new opening|grand opening|just opened|"
    r"now open|soft opening|tasting menu|michelin)\b",
    re.IGNORECASE,
)


class EatingTikTokAgent:
    def __init__(self):
        self._hashtag_tool = NimbleTikTokHashtagTool()
        self._video_tool = NimbleTikTokVideoTool()
        self._venue_scraper = EatingTikTokVenueScraper()
        self._supabase = get_supabase_client()

    def run(self) -> None:
        run_start = time.time()
        entry_batch_id = datetime.now().strftime("%m%d%Y_%H%M%S") + "_tt"
        logger.info(f"=== Eating TikTok Run START | entry_batch_id={entry_batch_id} ===")

        stats = {
            "venue_posts_collected": 0,
            "hashtags_searched": 0,
            "videos_collected": 0,
            "videos_filtered": 0,
            "video_pages_fetched": 0,
            "entries_parsed": 0,
            "dupes_intrabatch": 0,
            "dupes_crossdb": 0,
            "entries_inserted": 0,
        }

        # Step 0 -- Scrape curated food accounts
        self._step_log("Step 0: Food Account Scraping")
        seen_post_ids: set[str] = set()
        all_videos: list[dict] = []
        try:
            venue_posts = self._venue_scraper.scrape()
            for post in venue_posts:
                pid = post.get("post_id") or ""
                if pid and pid not in seen_post_ids:
                    seen_post_ids.add(pid)
                    all_videos.append(post)
            stats["venue_posts_collected"] = len(all_videos)
            logger.info(f"Food accounts yielded {len(all_videos)} unique posts")
        except Exception as e:
            logger.error(f"Step 0 failed: {e}")

        # Step 1 -- Search TikTok hashtags
        self._step_log("Step 1: TikTok Hashtag Searches")
        try:
            raw_results = asyncio.run(self._search_hashtags_concurrent(FOOD_HASHTAGS))
            stats["hashtags_searched"] = len(FOOD_HASHTAGS)

            for video in raw_results:
                pid = video.get("post_id") or ""
                if pid and pid not in seen_post_ids:
                    seen_post_ids.add(pid)
                    all_videos.append(video)

            stats["videos_collected"] = len(all_videos)
            logger.info(f"After hashtag search: {len(all_videos)} unique TikTok videos total")
        except Exception as e:
            logger.error(f"Step 1 failed: {e}")

        # Step 2 -- Filter by keywords
        self._step_log("Step 2: Keyword Filtering")
        filtered_videos = self._filter_food_videos(all_videos)
        stats["videos_filtered"] = len(filtered_videos)
        logger.info(f"Keyword filter kept {len(filtered_videos)}/{len(all_videos)} videos")

        # Step 3 -- Fetch full video pages for high-signal videos
        self._step_log("Step 3: Fetch Full Video Pages (high-signal)")
        high_signal = [v for v in filtered_videos if self._is_high_signal(v)]
        if len(high_signal) > 20:
            logger.info(f"Capping high-signal videos from {len(high_signal)} to 20")
            high_signal = high_signal[:20]
        logger.info(f"Fetching full video pages for {len(high_signal)} high-signal videos")
        enriched = asyncio.run(self._enrich_video_pages_concurrent(high_signal))

        enriched_by_id = {v.get("post_id"): v for v in enriched if v.get("post_id")}
        records: list[dict] = []
        for video in filtered_videos:
            pid = video.get("post_id")
            records.append(enriched_by_id.get(pid, video))

        stats["video_pages_fetched"] = len(enriched_by_id)

        # Step 4 -- Parse with Claude
        self._step_log("Step 4: Parse TikTok Records -> EventEntries")
        id_generator = IDGenerator(self._supabase)
        entry_batch: list[EventEntry] = []
        try:
            raw_entries = EatingTikTokParser().parse(records)
            stats["entries_parsed"] = len(raw_entries)
            for entry in raw_entries:
                entry.entry_batch_id = entry_batch_id
                entry.event_entry_id = id_generator.next()
                entry.event_type = "eating"
            entry_batch = raw_entries
            logger.info(f"Parsed {len(entry_batch)} raw entries from TikTok")
        except Exception as e:
            logger.error(f"Step 4 failed: {e}")

        # Step 5 -- Geocoding Enrichment
        self._step_log("Step 5: Geocoding Enrichment")
        try:
            known_coords = get_existing_venue_coords()
            entry_dicts = [e.model_dump() for e in entry_batch]
            entry_dicts = enrich_entries_with_coords(entry_dicts, known_coords)
            for entry, d in zip(entry_batch, entry_dicts):
                entry.address = d.get("address")
                entry.lat = d.get("lat")
                entry.lng = d.get("lng")
        except Exception as e:
            logger.error(f"Step 5 failed: {e}")

        # Step 6 -- Intra-Batch Deduplication
        self._step_log("Step 6: Intra-Batch Deduplication")
        dup_finder = DuplicateFinder(id_generator)
        try:
            pre_count = len(entry_batch)
            entry_batch = dup_finder.deduplicate_batch(entry_batch)
            stats["dupes_intrabatch"] = pre_count - len(entry_batch)
        except Exception as e:
            logger.error(f"Step 6 failed: {e}")

        # Step 7 -- Cross-DB Deduplication
        self._step_log("Step 7: Cross-DB Deduplication")
        try:
            pre_count = len(entry_batch)
            entry_batch = dup_finder.cross_reference_db(entry_batch)
            stats["dupes_crossdb"] = pre_count - len(entry_batch)
        except Exception as e:
            logger.error(f"Step 7 failed: {e}")

        # Step 8 -- Insert into Supabase
        self._step_log("Step 8: Insert Event Entries")
        try:
            rows = [e.model_dump() for e in entry_batch]
            stats["entries_inserted"] = insert_event_entries(rows)
        except Exception as e:
            logger.error(f"Step 8 failed: {e}")

        duration = time.time() - run_start
        logger.info(
            f"=== Eating TikTok Run COMPLETE | entry_batch_id={entry_batch_id} | "
            f"duration={duration:.1f}s ===\n"
            f"  Food account posts:      {stats['venue_posts_collected']}\n"
            f"  Hashtags searched:       {stats['hashtags_searched']}\n"
            f"  Total unique videos:     {stats['videos_collected']}\n"
            f"  Videos after filtering:  {stats['videos_filtered']}\n"
            f"  Full pages fetched:      {stats['video_pages_fetched']}\n"
            f"  Raw entries parsed:      {stats['entries_parsed']}\n"
            f"  Intra-batch dupes:       {stats['dupes_intrabatch']}\n"
            f"  Cross-DB dupes:          {stats['dupes_crossdb']}\n"
            f"  New entries inserted:    {stats['entries_inserted']}"
        )

    @staticmethod
    def _filter_food_videos(videos: list[dict]) -> list[dict]:
        result = []
        for v in videos:
            caption = (v.get("caption") or "").strip()
            if _FOOD_KEYWORDS_RE.search(caption):
                result.append(v)
        return result

    @staticmethod
    def _is_high_signal(video: dict) -> bool:
        caption = (video.get("caption") or "").strip()
        return bool(_HIGH_SIGNAL_RE.search(caption))

    async def _search_hashtags_concurrent(self, hashtags: list[str]) -> list[dict]:
        semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)

        async def search_one(tag: str):
            async with semaphore:
                loop = asyncio.get_event_loop()
                try:
                    videos = await loop.run_in_executor(
                        None, lambda: self._hashtag_tool._run(tag)
                    )
                    for v in videos:
                        v.setdefault("source_tag", tag)
                    return videos
                except Exception as e:
                    logger.error(f"Hashtag search failed for #{tag}: {e}")
                    return []

        tasks = [search_one(tag) for tag in hashtags]
        results_nested = await asyncio.gather(*tasks)
        return [item for sublist in results_nested for item in sublist]

    async def _enrich_video_pages_concurrent(self, videos: list[dict]) -> list[dict]:
        semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)

        async def fetch_one(video: dict):
            async with semaphore:
                loop = asyncio.get_event_loop()
                try:
                    page = await loop.run_in_executor(
                        None,
                        lambda: self._video_tool._run(
                            video_id=video["post_id"],
                            account_id=video.get("creator_handle", ""),
                        ),
                    )
                    merged = {**video}
                    if page.get("description"):
                        merged["description"] = page["description"]
                    return merged
                except Exception as e:
                    logger.error(
                        f"Video page fetch failed for post_id={video.get('post_id')}: {e}"
                    )
                    return video

        tasks = [fetch_one(v) for v in videos]
        return list(await asyncio.gather(*tasks))

    @staticmethod
    def _step_log(step_name: str) -> None:
        logger.info(f"--- {step_name} ---")
