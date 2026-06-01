"""
EatingInstagramParser -- parses scraped Instagram profile content into eating EventEntry objects.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import List, Optional

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel

from agent.web_batch_parser import EventEntry
from utils.logger import get_logger

logger = get_logger(__name__)

MODEL = "claude-sonnet-4-6"
BATCH_SIZE = 4

SYSTEM_PROMPT_TEMPLATE = """You are a restaurant and dining data extraction specialist analyzing scraped Instagram profiles.
Your job is to find TRENDING or NOTEWORTHY NYC restaurants mentioned in the posts and captions.

Today's date is {today}.

Rules:
- Extract only restaurants located in New York City (Manhattan, Brooklyn, Queens, Bronx, Staten Island).
- Only extract restaurants that seem TRENDING or NOTEWORTHY — new openings, viral dishes, chef collaborations,
  pop-ups, special tasting menus, or places getting significant buzz. Skip generic food posts or ads.
- Set event_type = "eating" always.
- artist = restaurant name.
- venue = neighborhood (e.g., "West Village", "Williamsburg", "Lower East Side").
- event_title format: "Restaurant Name (Neighborhood)"
- date = "{six_months_date}" (6 months from today — these are ongoing restaurant recommendations).
- multi_day_event = True (restaurants are ongoing, not single-day events).
- genre = cuisine type (e.g., "Italian", "Japanese", "Mexican", "New American", "Korean", "Thai").
- description = why this restaurant is trending, what dishes are mentioned, what makes it noteworthy.
- For reservation links found in post captions or bios (resy.com, opentable.com, tock.com, exploretock.com,
  yelp.com/reservations), populate tickets_source_1 with the reservation URL.
  Otherwise use no_tickets_source_1 with the Instagram profile URL as the source.
- media_url = food photo URL if found in the post data.
- DO NOT set event_entry_id or entry_batch_id — leave them as empty strings "".
- Return JSON with key "entries" containing an array of EventEntry objects.

Instagram-specific guidance:
- Look for posts about new openings ("just opened", "now open", "grand opening", "soft opening").
- Look for viral dishes, chef's specials, tasting menus, omakase experiences.
- Reservation links (resy.com, opentable.com, tock.com) -> tickets_source_1.
- Regular ticket links (eventbrite.com) -> tickets_source_1.
- If no reservation link is found, set no_tickets_source_1 to the Instagram profile URL.
- Populate no_tickets_webpage_contents_1 with a snippet of the post content for context.
"""


class EntryList(BaseModel):
    entries: List[EventEntry]


class EatingInstagramParser:
    def __init__(self):
        today = date.today()
        six_months = today + timedelta(days=180)
        self._system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            today=today.strftime("%m-%d-%Y"),
            six_months_date=six_months.strftime("%m-%d-%Y"),
        )
        self._llm = ChatAnthropic(model=MODEL).with_structured_output(EntryList)

    def parse(self, post_pages: list[dict]) -> list[EventEntry]:
        logger.info(
            f"EatingInstagramParser: processing {len(post_pages)} profiles "
            f"in batches of {BATCH_SIZE}"
        )
        all_entries: list[EventEntry] = []

        for batch_start in range(0, len(post_pages), BATCH_SIZE):
            batch = post_pages[batch_start: batch_start + BATCH_SIZE]
            try:
                entries = self._parse_batch(batch)
                logger.info(
                    f"Batch {batch_start}-{batch_start + len(batch)}: "
                    f"parsed {len(entries)} entries"
                )
                all_entries.extend(entries)
            except Exception as e:
                logger.error(
                    f"EatingInstagramParser batch "
                    f"{batch_start}-{batch_start + len(batch)} failed: {e}"
                )

        logger.info(f"EatingInstagramParser total entries: {len(all_entries)}")
        return all_entries

    def _parse_batch(self, batch: list[dict]) -> list[EventEntry]:
        pages_text = ""
        for record in batch:
            content_snippet = (record.get("content") or "")[:6000]
            pages_text += (
                f"\n\n---\n"
                f"INSTAGRAM PROFILE URL: {record.get('url', '')}\n"
                f"SCRAPED CONTENT:\n{content_snippet}"
            )

        result: EntryList = self._llm.invoke([
            {"role": "system", "content": self._system_prompt},
            {
                "role": "user",
                "content": (
                    "Extract trending/noteworthy NYC restaurant entries from these Instagram profiles:"
                    + pages_text
                ),
            },
        ])
        entries = result.entries or []

        for entry in entries:
            entry.event_type = "eating"
            if not entry.no_tickets_source_1 and not entry.tickets_source_1:
                for record in batch:
                    if record.get("url"):
                        entry.no_tickets_source_1 = record["url"]
                        entry.no_tickets_webpage_contents_1 = (
                            (record.get("content") or "")[:10000]
                        )
                        break

        return entries
