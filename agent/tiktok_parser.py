"""
EatingTikTokParser -- converts raw TikTok video records into eating EventEntry objects.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import List

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel

from agent.web_batch_parser import EventEntry
from utils.logger import get_logger

logger = get_logger(__name__)

MODEL = "claude-sonnet-4-6"
BATCH_SIZE = 10

SYSTEM_PROMPT_TEMPLATE = """You are a restaurant and dining data extraction specialist. You will receive a list of TikTok
videos (captions, descriptions, and source URLs). Extract all TRENDING or NOTEWORTHY NYC restaurants mentioned.

Today's date is {today}.

Rules:
- Only extract restaurants that seem TRENDING or NOTEWORTHY -- new openings, viral dishes, chef collaborations,
  pop-ups, special tasting menus, or places getting significant buzz. Skip generic food posts or ads.
- Only extract restaurants located in NYC (Manhattan, Brooklyn, Queens, Bronx, Staten Island).
- Set event_type = "eating" always.
- artist = restaurant name.
- venue = neighborhood (e.g., "West Village", "Williamsburg", "Lower East Side").
- event_title format: "Restaurant Name (Neighborhood)"
- date = "{six_months_date}" (6 months from today -- these are ongoing restaurant recommendations).
- multi_day_event = True (restaurants are ongoing, not single-day events).
- genre = cuisine type (e.g., "Italian", "Japanese", "Mexican", "New American", "Korean", "Thai").
- description = why this restaurant is trending, what dishes are mentioned, what makes it noteworthy.
- Populate no_tickets_source_1 with the TikTok video URL.
- Populate no_tickets_webpage_contents_1 with the caption/description text.
- If the caption contains a reservation link (resy.com, opentable.com, tock.com, exploretock.com),
  use tickets_source_1 for the reservation URL and tickets_webpage_contents_1 for the text instead.
- media_url = food photo/thumbnail URL if available in the post data.
- If restaurant name OR neighborhood cannot be confidently extracted, SKIP that entry.
- DO NOT set event_entry_id or entry_batch_id -- leave them as empty strings "".
- Return a JSON object with key "entries" containing an array of EventEntry objects.
- Be conservative: only extract restaurants you are highly confident about.
"""


class EntryList(BaseModel):
    entries: List[EventEntry]


class EatingTikTokParser:
    def __init__(self):
        today = date.today()
        six_months = today + timedelta(days=180)
        self._system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            today=today.strftime("%m-%d-%Y"),
            six_months_date=six_months.strftime("%m-%d-%Y"),
        )
        self._llm = ChatAnthropic(model=MODEL).with_structured_output(EntryList)

    def parse(self, records: list[dict]) -> list[EventEntry]:
        logger.info(f"EatingTikTokParser processing {len(records)} videos in batches of {BATCH_SIZE}...")
        all_entries: list[EventEntry] = []

        for batch_start in range(0, len(records), BATCH_SIZE):
            batch = records[batch_start: batch_start + BATCH_SIZE]
            try:
                entries = self._parse_batch(batch)
                logger.info(
                    f"Batch {batch_start}-{batch_start + len(batch)}: parsed {len(entries)} entries"
                )
                all_entries.extend(entries)
            except Exception as e:
                logger.error(
                    f"EatingTikTokParser batch {batch_start}-{batch_start + len(batch)} failed: {e}"
                )

        logger.info(f"EatingTikTokParser total entries parsed: {len(all_entries)}")
        return all_entries

    def _parse_batch(self, batch: list[dict]) -> list[EventEntry]:
        videos_text = ""
        for rec in batch:
            handle = rec.get("creator_handle", "unknown")
            post_id = rec.get("post_id", "")
            caption = rec.get("description") or rec.get("caption") or ""
            posted_at = rec.get("posted_at", "")
            tiktok_url = f"https://www.tiktok.com/@{handle}/video/{post_id}" if post_id else ""

            videos_text += (
                f"\n\n---\n"
                f"TIKTOK URL: {tiktok_url}\n"
                f"CREATOR: @{handle}\n"
                f"POSTED AT: {posted_at}\n"
                f"CAPTION/DESCRIPTION:\n{caption[:3000]}"
            )

        result: EntryList = self._llm.invoke(
            [
                {"role": "system", "content": self._system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Today's date is {date.today().strftime('%m-%d-%Y')}. "
                        f"Extract trending/noteworthy NYC restaurant entries from these TikTok videos:{videos_text}"
                    ),
                },
            ]
        )
        entries = result.entries or []
        for entry in entries:
            entry.event_type = "eating"
        return entries
