"""
Eating Agent -- orchestrator for the NYC restaurant & dining discovery pipeline.
Finds new restaurant openings, pop-ups, food events, and noteworthy dining experiences.
"""
from __future__ import annotations

import asyncio
import time
from datetime import datetime
from typing import Literal

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel

from agent.web_batch_parser import WebBatchParser
from agent.eating_instagram_parser import EatingInstagramParser
from agent.duplicate_finder import EatingDuplicateFinder
from agent.link_finder import LinkFinderAgent
from agent.entry_verifier import EntryVerifier
from agent.seed_providers import crawl_seed_providers
from agent.instagram_agent import NYC_FOOD_INSTAGRAM_ACCOUNTS
from agent.tiktok_venue_scraper import EatingTikTokVenueScraper
from agent.tiktok_parser import EatingTikTokParser
from agent.past_event_archiver import PastEventArchiver
from db.operations import (
    insert_event_entries,
    insert_web_batch,
    get_existing_venue_coords,
    get_recent_instagram_scrapes,
    upsert_instagram_scrape,
)
from db.supabase_client import get_supabase_client
from tools.nimble_extract_tool import NimbleExtractTool
from tools.nimble_instagram_tool import NimbleInstagramProfileTool
from tools.nimble_search_tool import NimbleSearchTool
from utils.geocoder import enrich_entries_with_coords
from utils.id_generator import IDGenerator
from utils.logger import get_logger
from utils.run_tracker import RunTracker

logger = get_logger(__name__)

CONCURRENCY_LIMIT = 5
IG_CONCURRENCY_LIMIT = 4
MODEL = "claude-sonnet-4-6"


# ---------------------------------------------------------------------------
# Search Plan
# ---------------------------------------------------------------------------

EATING_SEARCH_PLAN_PROMPT = """You are an expert at generating search queries to find new and
noteworthy NYC restaurants, pop-ups, food events, and dining experiences.
Generate exactly 40 search queries.

Rules:
- Generate EXACTLY 40 queries -- no more, no fewer.
- Each query must have query_type "broad" or "niche".
- Broad queries (~15): General searches covering the NYC dining scene, e.g.:
    "new restaurant openings NYC this week",
    "best new restaurants New York City 2026",
    "NYC pop-up dining events",
    "restaurant openings Manhattan this month",
    "new Brooklyn restaurants 2026",
    "NYC food events this weekend",
    "new bars opening New York City",
    "upcoming restaurant openings NYC",
    "NYC chef pop-ups 2026",
    "new restaurants Lower East Side NYC",
    "Williamsburg new restaurants Brooklyn",
    "new restaurants opening Queens NYC",
    "NYC restaurant news this week",
    "best new cheap eats NYC 2026",
    "fine dining openings New York City".
- Niche queries (~25): Neighborhood-specific, cuisine-specific, or publication-specific, e.g.:
    "Eater NY new restaurant openings",
    "Infatuation NYC restaurant reviews",
    "Time Out New York new restaurants",
    "Grub Street NYC restaurant openings",
    "NY Times restaurant reviews this week",
    "Gothamist NYC food news",
    "NYC omakase new openings",
    "new pizza restaurants NYC 2026",
    "new taco spots NYC",
    "Chinatown NYC new restaurants",
    "Harlem restaurant openings 2026",
    "Astoria Queens new restaurants",
    "Bushwick restaurants opening",
    "East Village new restaurants NYC",
    "SoHo restaurant openings",
    "West Village new bars NYC",
    "new ramen shops NYC 2026",
    "food hall openings New York City",
    "rooftop bar openings NYC",
    "new bakeries NYC 2026",
    "NYC supper club pop-ups",
    "Prospect Heights Brooklyn new restaurants",
    "Hell's Kitchen new restaurants NYC",
    "new wine bars NYC",
    "Korean restaurant openings NYC".
- Output a JSON array of objects, each with "query" (string) and "query_type" ("broad" or "niche").
"""


class EatingSearchQuery(BaseModel):
    query: str
    query_type: Literal["broad", "niche"]


class EatingSearchPlan(BaseModel):
    queries: list[EatingSearchQuery]


class SearchPlanAgent:
    def __init__(self):
        self._llm = ChatAnthropic(model=MODEL).with_structured_output(EatingSearchPlan)

    def generate(self) -> EatingSearchPlan:
        logger.info("Generating 40-query Eating Search Plan...")
        for attempt in range(2):
            try:
                plan: EatingSearchPlan = self._llm.invoke(
                    [{"role": "user", "content": EATING_SEARCH_PLAN_PROMPT}]
                )
                if len(plan.queries) != 40:
                    logger.warning(
                        f"Eating search plan returned {len(plan.queries)} queries "
                        f"(expected 40). Attempt {attempt + 1}/2."
                    )
                    if attempt == 1:
                        raise ValueError(
                            f"LLM produced {len(plan.queries)} queries after 2 attempts; expected 40."
                        )
                    continue
                logger.info(f"Eating Search Plan generated with {len(plan.queries)} queries")
                return plan
            except ValueError:
                raise
            except Exception as e:
                logger.error(f"Eating Search Plan LLM call failed on attempt {attempt + 1}: {e}")
                if attempt == 1:
                    raise
        raise RuntimeError("Eating Search Plan generation failed unexpectedly")


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class EatingAgent:
    def __init__(self):
        self._search_tool = NimbleSearchTool()
        self._extract_tool = NimbleExtractTool()
        self._instagram_profile_tool = NimbleInstagramProfileTool()
        self._supabase = get_supabase_client()

    def run(self) -> None:
        tracker = RunTracker(agent_name="eating", run_type="web_search").start()
        run_start = time.time()
        entry_batch_id = datetime.now().strftime("%m%d%Y_%H%M%S")
        web_batch_id = datetime.now().strftime("%m%d%Y")
        tracker.entry_batch_id = entry_batch_id
        logger.info(f"=== Eating Run START | entry_batch_id={entry_batch_id} ===")

        stats = {
            "seed_entries": 0,
            "instagram_profiles_scraped": 0,
            "instagram_entries_parsed": 0,
            "tiktok_entries_parsed": 0,
            "queries_executed": 0,
            "pages_round1": 0,
            "pages_round2": 0,
            "entries_parsed": 0,
            "entries_verified": 0,
            "dupes_intrabatch": 0,
            "dupes_crossdb": 0,
            "entries_inserted": 0,
            "entries_archived": 0,
        }

        run_status = "success"
        error_msg = None
        social_entries: list = []
        id_generator = IDGenerator(self._supabase)
        seen_urls: set[str] = set()

        # ------------------------------------------------------------------
        # Step 0a -- Crawl seed provider URLs
        # ------------------------------------------------------------------
        self._step_log("Step 0a: Crawl Seed Providers")
        try:
            seed_entries = crawl_seed_providers(self._extract_tool, seen_urls)
            stats["seed_entries"] = len(seed_entries)
            tracker.set("seed_entries", len(seed_entries))
            for entry in seed_entries:
                entry.entry_batch_id = entry_batch_id
                entry.event_entry_id = id_generator.next()
            social_entries.extend(seed_entries)
            logger.info(f"Seed providers: {len(seed_entries)} entries crawled")
        except Exception as e:
            logger.error(f"Step 0a failed: {e}")

        # ------------------------------------------------------------------
        # Step 0b -- Instagram: Scrape food influencer profiles
        # ------------------------------------------------------------------
        self._step_log("Step 0b: Instagram Food Influencer Scraping")
        try:
            recently_scraped = get_recent_instagram_scrapes(days=5)
            accounts_to_scrape = [
                h for h in NYC_FOOD_INSTAGRAM_ACCOUNTS if h not in recently_scraped
            ]
            logger.info(
                f"Instagram: {len(accounts_to_scrape)} accounts to scrape "
                f"({len(recently_scraped)} skipped -- scraped within 5 days)"
            )
            raw_profiles = asyncio.run(
                self._scrape_instagram_profiles_concurrent(accounts_to_scrape, tracker)
            )
            post_pages: list[dict] = []
            for handle, profile_data in raw_profiles:
                if not profile_data:
                    continue
                posts = profile_data.get("posts") or []
                bio = profile_data.get("biography") or ""
                profile_url = (
                    profile_data.get("profile_url")
                    or f"https://www.instagram.com/{handle}/"
                )
                if not posts:
                    continue
                stats["instagram_profiles_scraped"] += 1
                upsert_instagram_scrape(handle)
                combined_text = f"BIOGRAPHY: {bio}\n\n"
                for post in posts:
                    caption = self._extract_post_caption(post)
                    if caption:
                        combined_text += f"---\nPOST: {caption}\n"
                post_pages.append({
                    "url": profile_url,
                    "handle": handle,
                    "content": combined_text[:30000],
                })
            tracker.set("instagram_profiles_scraped", stats["instagram_profiles_scraped"])
            logger.info(
                f"Instagram: scraped {stats['instagram_profiles_scraped']} profiles "
                f"from {len(accounts_to_scrape)} accounts"
            )
            if post_pages:
                ig_entries = EatingInstagramParser().parse(post_pages)
                stats["instagram_entries_parsed"] = len(ig_entries)
                tracker.set("instagram_entries_parsed", len(ig_entries))
                for entry in ig_entries:
                    entry.entry_batch_id = entry_batch_id
                    entry.event_entry_id = id_generator.next()
                social_entries.extend(ig_entries)
                logger.info(f"Instagram: parsed {len(ig_entries)} eating entries")
        except Exception as e:
            logger.error(f"Step 0b failed: {e}")

        # ------------------------------------------------------------------
        # Step 0c -- TikTok: Scrape venue accounts + hashtag search
        # ------------------------------------------------------------------
        self._step_log("Step 0c: TikTok Food Venue Scraping")
        try:
            tiktok_scraper = EatingTikTokVenueScraper()
            tiktok_parser = EatingTikTokParser()
            tracker.inc("nimble_tiktok_calls")
            raw_tiktok = tiktok_scraper.scrape()
            tracker.inc("nimble_tiktok_successes")
            tiktok_entries = tiktok_parser.parse(raw_tiktok)
            stats["tiktok_entries_parsed"] = len(tiktok_entries)
            tracker.set("tiktok_entries_parsed", len(tiktok_entries))
            for entry in tiktok_entries:
                entry.entry_batch_id = entry_batch_id
                entry.event_entry_id = id_generator.next()
            social_entries.extend(tiktok_entries)
            logger.info(f"TikTok: parsed {len(tiktok_entries)} eating entries")
        except Exception as e:
            logger.error(f"Step 0c failed: {e}")
            tracker.inc("nimble_tiktok_failures")

        # ------------------------------------------------------------------
        # Step 1 -- Generate Search Plan (40 queries)
        # ------------------------------------------------------------------
        self._step_log("Step 1: Generate Eating Search Plan")
        try:
            search_plan = SearchPlanAgent().generate()
        except Exception as e:
            logger.error(f"Step 1 failed: {e}")
            tracker.finish(status="failed", error_message=str(e))
            return

        # ------------------------------------------------------------------
        # Step 2 -- Web Search Round 1
        # ------------------------------------------------------------------
        self._step_log("Step 2: Web Search Round 1")
        web_batch: list[dict] = []
        try:
            round1_results = asyncio.run(
                self._run_searches_concurrent(search_plan.queries, tracker)
            )
            stats["queries_executed"] = len(search_plan.queries)
            tracker.set("queries_executed", len(search_plan.queries))
            for result in round1_results:
                if result["url"] not in seen_urls:
                    seen_urls.add(result["url"])
                    web_batch.append(result)
            stats["pages_round1"] = len(web_batch)
            tracker.set("pages_fetched_round1", len(web_batch))
            logger.info(f"Round 1: {len(web_batch)} unique pages collected")
        except Exception as e:
            logger.error(f"Step 2 failed: {e}")
            run_status = "partial"
            error_msg = f"Step 2: {e}"

        # ------------------------------------------------------------------
        # Step 3 -- Store Round 1 Web Batch
        # ------------------------------------------------------------------
        self._step_log("Step 3: Store Round 1 Web Batch")
        if web_batch:
            try:
                insert_web_batch([
                    {
                        "web_batch_id": web_batch_id,
                        "source_url": r["url"],
                        "query_used": r.get("query_used", ""),
                        "round": 1,
                        "content": r.get("content", ""),
                    }
                    for r in web_batch
                ])
            except Exception as e:
                logger.error(f"Step 3 failed: {e}")

        # ------------------------------------------------------------------
        # Step 4 -- Find Additional Links
        # ------------------------------------------------------------------
        self._step_log("Step 4: Link Finder")
        additional_urls: list[str] = []
        try:
            additional_urls = LinkFinderAgent().find_links(web_batch, seen_urls)
            logger.info(f"Link Finder found {len(additional_urls)} additional URLs")
        except Exception as e:
            logger.error(f"Step 4 failed: {e}")

        # ------------------------------------------------------------------
        # Step 5 -- Web Extract Round 2
        # ------------------------------------------------------------------
        self._step_log("Step 5: Web Extract Round 2")
        round2_batch: list[dict] = []
        try:
            if additional_urls:
                round2_results = asyncio.run(
                    self._run_extracts_concurrent(additional_urls, tracker)
                )
                round2_batch = [r for r in round2_results if r.get("content")]
                stats["pages_round2"] = len(round2_batch)
                tracker.set("pages_fetched_round2", len(round2_batch))
                logger.info(f"Round 2: {len(round2_batch)} pages extracted")
        except Exception as e:
            logger.error(f"Step 5 failed: {e}")

        # ------------------------------------------------------------------
        # Step 6 -- Store Round 2 Web Content
        # ------------------------------------------------------------------
        self._step_log("Step 6: Store Round 2 Web Content")
        if round2_batch:
            try:
                insert_web_batch([
                    {
                        "web_batch_id": web_batch_id,
                        "source_url": r["url"],
                        "query_used": "link_finder",
                        "round": 2,
                        "content": r.get("content", ""),
                    }
                    for r in round2_batch
                ])
            except Exception as e:
                logger.error(f"Step 6 failed: {e}")

        # ------------------------------------------------------------------
        # Step 7 -- Parse Web Batch into Eating Entries
        # ------------------------------------------------------------------
        self._step_log("Step 7: Parse Web Batch")
        full_batch = web_batch + round2_batch
        entry_batch: list = []
        try:
            raw_entries = WebBatchParser().parse(full_batch)
            stats["entries_parsed"] = len(raw_entries)
            tracker.set("raw_entries_parsed", len(raw_entries))
            for entry in raw_entries:
                entry.entry_batch_id = entry_batch_id
                entry.event_entry_id = id_generator.next()
            # Merge social entries + web entries into one batch
            entry_batch = social_entries + raw_entries
            logger.info(
                f"Parsed {len(raw_entries)} web entries + "
                f"{len(social_entries)} social entries = {len(entry_batch)} total"
            )
        except Exception as e:
            logger.error(f"Step 7 failed: {e}")
            entry_batch = social_entries

        # ------------------------------------------------------------------
        # Step 7b -- Entry Verifier
        # ------------------------------------------------------------------
        self._step_log("Step 7b: Entry Verifier")
        try:
            pre_verify = len(entry_batch)
            entry_batch = EntryVerifier().verify(entry_batch)
            stats["entries_verified"] = len(entry_batch)
            tracker.set("entries_verified", len(entry_batch))
            tracker.set("entries_rejected_by_verifier", pre_verify - len(entry_batch))
            logger.info(
                f"Verifier kept {len(entry_batch)}/{pre_verify} entries "
                f"({pre_verify - len(entry_batch)} rejected)"
            )
        except Exception as e:
            logger.error(f"Step 7b failed: {e}")

        # ------------------------------------------------------------------
        # Step 7c -- Geocoding Enrichment
        # ------------------------------------------------------------------
        self._step_log("Step 7c: Geocoding Enrichment")
        try:
            known_coords = get_existing_venue_coords()
            entry_dicts = [e.model_dump() for e in entry_batch]
            cached_before = sum(1 for d in entry_dicts if d.get("lat"))
            entry_dicts = enrich_entries_with_coords(entry_dicts, known_coords)
            cached_after = sum(1 for d in entry_dicts if d.get("lat"))
            tracker.set("venues_geocoded", cached_after - cached_before)
            tracker.set("venues_from_cache", cached_before)
            for entry, d in zip(entry_batch, entry_dicts):
                entry.address = d.get("address")
                entry.lat = d.get("lat")
                entry.lng = d.get("lng")
        except Exception as e:
            logger.error(f"Step 7c failed: {e}")

        # ------------------------------------------------------------------
        # Step 7d -- Media Enrichment
        # ------------------------------------------------------------------
        self._step_log("Step 7d: Media Enrichment")
        try:
            from agent.media_enricher import MediaEnricher
            enricher = MediaEnricher()
            pre_media = sum(1 for e in entry_batch if getattr(e, "media_url", None))
            entry_batch = enricher.enrich(entry_batch)
            post_media = sum(1 for e in entry_batch if getattr(e, "media_url", None))
            tracker.set(
                "media_enricher_lookups",
                len([e for e in entry_batch if not getattr(e, "media_url", None)])
                + (post_media - pre_media),
            )
            tracker.set("media_enricher_found", post_media - pre_media)
        except Exception as e:
            logger.error(f"Step 7d failed: {e}")

        # ------------------------------------------------------------------
        # Step 8 -- Intra-Batch Deduplication (restaurant-aware)
        # ------------------------------------------------------------------
        self._step_log("Step 8: Intra-Batch Deduplication")
        dup_finder = EatingDuplicateFinder(id_generator)
        try:
            pre_count = len(entry_batch)
            entry_batch = dup_finder.deduplicate_batch(entry_batch)
            stats["dupes_intrabatch"] = pre_count - len(entry_batch)
            tracker.set("intra_batch_dupes_removed", pre_count - len(entry_batch))
        except Exception as e:
            logger.error(f"Step 8 failed: {e}")

        # ------------------------------------------------------------------
        # Step 9 -- Cross-DB Deduplication
        # ------------------------------------------------------------------
        self._step_log("Step 9: Cross-DB Deduplication")
        try:
            pre_count = len(entry_batch)
            entry_batch = dup_finder.cross_reference_db(entry_batch)
            stats["dupes_crossdb"] = pre_count - len(entry_batch)
            tracker.set("cross_db_dupes_removed", pre_count - len(entry_batch))
        except Exception as e:
            logger.error(f"Step 9 failed: {e}")

        # Count missing fields before insert
        tracker.count_missing_fields(entry_batch)

        # ------------------------------------------------------------------
        # Step 10 -- Insert
        # ------------------------------------------------------------------
        self._step_log("Step 10: Insert Eating Entries")
        try:
            fresh_id_gen = IDGenerator(self._supabase)
            for entry in entry_batch:
                entry.event_entry_id = fresh_id_gen.next()
            rows = [e.model_dump() for e in entry_batch]
            stats["entries_inserted"] = insert_event_entries(rows)
            tracker.set("entries_inserted", stats["entries_inserted"])
        except Exception as e:
            logger.error(f"Step 10 failed: {e}")
            run_status = "failed"
            error_msg = f"Step 10: {e}"

        # ------------------------------------------------------------------
        # Step 11 -- Archive Past Events
        # ------------------------------------------------------------------
        self._step_log("Step 11: Archive Past Events")
        try:
            stats["entries_archived"] = PastEventArchiver().run()
            tracker.set("entries_archived", stats["entries_archived"])
        except Exception as e:
            logger.error(f"Step 11 failed: {e}")

        # ------------------------------------------------------------------
        # Step 12 -- Log Metrics
        # ------------------------------------------------------------------
        duration = time.time() - run_start
        logger.info(
            f"=== Eating Run COMPLETE | entry_batch_id={entry_batch_id} | "
            f"duration={duration:.1f}s ===\n"
            f"  Seed entries crawled:        {stats['seed_entries']}\n"
            f"  Instagram profiles scraped:  {stats['instagram_profiles_scraped']}\n"
            f"  Instagram entries parsed:    {stats['instagram_entries_parsed']}\n"
            f"  TikTok entries parsed:       {stats['tiktok_entries_parsed']}\n"
            f"  Web queries executed:        {stats['queries_executed']}\n"
            f"  Pages fetched (Round 1):     {stats['pages_round1']}\n"
            f"  Pages fetched (Round 2):     {stats['pages_round2']}\n"
            f"  Web entries parsed:          {stats['entries_parsed']}\n"
            f"  Entries after verifier:      {stats['entries_verified']}\n"
            f"  Intra-batch dupes removed:   {stats['dupes_intrabatch']}\n"
            f"  Cross-DB dupes removed:      {stats['dupes_crossdb']}\n"
            f"  New entries inserted:        {stats['entries_inserted']}\n"
            f"  Entries archived:            {stats['entries_archived']}"
        )

        tracker.finish(status=run_status, error_message=error_msg)

    # ------------------------------------------------------------------
    # Concurrent helpers
    # ------------------------------------------------------------------

    async def _scrape_instagram_profiles_concurrent(
        self, handles: list[str], tracker: RunTracker
    ) -> list[tuple[str, dict]]:
        semaphore = asyncio.Semaphore(IG_CONCURRENCY_LIMIT)

        async def scrape_one(handle: str) -> tuple[str, dict]:
            async with semaphore:
                loop = asyncio.get_event_loop()
                tracker.inc("nimble_instagram_calls")
                try:
                    data = await loop.run_in_executor(
                        None, lambda: self._instagram_profile_tool._run(handle)
                    )
                    tracker.inc("nimble_instagram_successes")
                    return (handle, data)
                except Exception as e:
                    logger.error(f"Instagram profile failed for @{handle}: {e}")
                    tracker.inc("nimble_instagram_failures")
                    return (handle, {})

        return list(await asyncio.gather(*[scrape_one(h) for h in handles]))

    async def _run_searches_concurrent(
        self, queries, tracker: RunTracker
    ) -> list[dict]:
        semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)

        async def search_one(sq):
            async with semaphore:
                loop = asyncio.get_event_loop()
                tracker.inc("nimble_search_calls")
                try:
                    results = await loop.run_in_executor(
                        None, lambda: self._search_tool._run(sq.query, sq.query_type)
                    )
                    tracker.inc("nimble_search_successes")
                    return [{**r, "query_used": sq.query} for r in results]
                except Exception as e:
                    logger.error(f"Search failed for '{sq.query}': {e}")
                    tracker.inc("nimble_search_failures")
                    return []

        results_nested = await asyncio.gather(*[search_one(sq) for sq in queries])
        return [item for sublist in results_nested for item in sublist]

    async def _run_extracts_concurrent(
        self, urls: list[str], tracker: RunTracker
    ) -> list[dict]:
        semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)

        async def extract_one(url: str):
            async with semaphore:
                loop = asyncio.get_event_loop()
                tracker.inc("nimble_extract_calls")
                try:
                    result = await loop.run_in_executor(
                        None, lambda: self._extract_tool._run(url)
                    )
                    if result.get("content"):
                        tracker.inc("nimble_extract_successes")
                    else:
                        tracker.inc("nimble_extract_failures")
                    return result
                except Exception as e:
                    logger.error(f"Extract failed for '{url}': {e}")
                    tracker.inc("nimble_extract_failures")
                    return {"url": url, "content": None}

        return list(await asyncio.gather(*[extract_one(u) for u in urls]))

    @staticmethod
    def _extract_post_caption(post: dict) -> str:
        """Pull the caption text out of a post object regardless of schema shape."""
        for key in ("caption", "description", "text", "edge_media_to_caption"):
            val = post.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
            if isinstance(val, dict):
                edges = val.get("edges") or []
                if edges:
                    node_text = (edges[0].get("node") or {}).get("text") or ""
                    if node_text:
                        return node_text.strip()
        return ""

    @staticmethod
    def _step_log(step_name: str) -> None:
        logger.info(f"--- {step_name} ---")
