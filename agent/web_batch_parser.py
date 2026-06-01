from __future__ import annotations

from datetime import date, timedelta
from typing import List, Optional

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel

from utils.logger import get_logger

logger = get_logger(__name__)

MODEL = "claude-sonnet-4-6"
BATCH_SIZE = 3

# Compute a date ~6 months from today for the "date" field default
_six_months_date = (date.today() + timedelta(days=180)).strftime("%m-%d-%Y")

SYSTEM_PROMPT = f"""You are a trending restaurant data extraction specialist. For each web page provided,
extract all individual NYC restaurants that are presented as TRENDING, HOT, NEW, or BUZZY.

Rules:
- Only extract restaurants that are explicitly presented as trending, hot, new, buzzy,
  must-try, or hardest-to-get-into. Skip ordinary restaurant listings, ads, and old reviews.
- Set event_type = "eating" always.
- artist = the restaurant name.
- venue = the neighborhood (e.g., West Village, Williamsburg, East Village, Soho, Tribeca,
  LES, Chelsea, Bushwick, Park Slope, DUMBO, Fort Greene, Harlem, UES, UWS, Chinatown,
  Flushing, Crown Heights, Greenpoint, Nolita, NoHo, Gramercy, Hell's Kitchen, etc.).
  If the neighborhood is not mentioned, use the borough (e.g., Manhattan, Brooklyn).
- event_title format: "Restaurant Name (Neighborhood)" — e.g., "Don Angie (West Village)"
- description = why the restaurant is trending, signature dishes, chef info, vibe.
  Be specific and enticing — mention actual dishes, chef names, accolades.
- For the `genre` field, assign exactly ONE cuisine type from this list:
  Italian, Japanese, Chinese, Mexican, Thai, Indian, French, Korean, American,
  Mediterranean, Middle Eastern, Caribbean, African, Vietnamese, Peruvian,
  Seafood, Pizza, Steakhouse, Bakery/Pastry, Other.
  Use context clues from the page. If cuisine cannot be determined, set genre to "Other".
- date = "{_six_months_date}" (use this exact value for all entries).
- multi_day_event = True always (restaurants are ongoing).
- start_time and end_time: set to restaurant hours if mentioned, otherwise leave null.
- tickets_source_1 = reservation link (Resy, OpenTable, Tock, Yelp Reservations) if found
  on the page. Otherwise leave null.
- no_tickets_source_1 = the source article/page URL where this restaurant was mentioned.
- For the `media_url` field: look for image markdown tags in the page content (format: ![alt](url)).
  Extract the URL of the most relevant image — prefer food photos, restaurant interior shots,
  or dish close-ups. Skip navigation icons, logos under 100px, social media share buttons,
  tracking pixels, and ad banners. If no suitable image is found, leave media_url as null.
- If the venue's full street address is visible anywhere on the page, populate the `address` field
  (e.g., "24 Bedford St, New York, NY 10014"). If no street address is visible, leave `address` empty.
- If restaurant name OR neighborhood cannot be confidently extracted, SKIP that entry.
- DO NOT set event_entry_id or entry_batch_id — leave them as empty strings "".
- Return a JSON object with key "entries" containing an array of EventEntry objects.
"""


class EventEntry(BaseModel):
    event_entry_id: str = ""
    entry_batch_id: str = ""
    event_title: str
    description: str
    artist: str
    venue: str
    event_type: str = "eating"
    multi_day_event: bool
    date: str
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    tickets_source_1: Optional[str] = None
    tickets_webpage_contents_1: Optional[str] = None
    tickets_source_2: Optional[str] = None
    tickets_webpage_contents_2: Optional[str] = None
    tickets_source_3: Optional[str] = None
    tickets_webpage_contents_3: Optional[str] = None
    tickets_source_4: Optional[str] = None
    tickets_webpage_contents_4: Optional[str] = None
    no_tickets_source_1: Optional[str] = None
    no_tickets_webpage_contents_1: Optional[str] = None
    no_tickets_source_2: Optional[str] = None
    no_tickets_webpage_contents_2: Optional[str] = None
    no_tickets_source_3: Optional[str] = None
    no_tickets_webpage_contents_3: Optional[str] = None
    no_tickets_source_4: Optional[str] = None
    no_tickets_webpage_contents_4: Optional[str] = None
    genre: Optional[str] = None
    media_url: Optional[str] = None
    webpage_contents: Optional[str] = None
    address: Optional[str] = None
    lat: Optional[float] = None
    lng: Optional[float] = None


class EntryList(BaseModel):
    entries: List[EventEntry]


class WebBatchParser:
    def __init__(self):
        self._llm = ChatAnthropic(model=MODEL).with_structured_output(EntryList)

    def parse(self, web_batch: list[dict]) -> list[EventEntry]:
        """Parse a full Web Batch into Event Entries, processing BATCH_SIZE pages per LLM call."""
        logger.info(f"WebBatchParser processing {len(web_batch)} pages in batches of {BATCH_SIZE}...")
        all_entries: list[EventEntry] = []

        for batch_start in range(0, len(web_batch), BATCH_SIZE):
            batch = web_batch[batch_start: batch_start + BATCH_SIZE]
            try:
                entries = self._parse_batch(batch)
                logger.info(
                    f"Batch {batch_start}-{batch_start + len(batch)}: parsed {len(entries)} entries"
                )
                all_entries.extend(entries)
            except Exception as e:
                logger.error(
                    f"WebBatchParser batch {batch_start}-{batch_start + len(batch)} failed: {e}"
                )

        logger.info(f"WebBatchParser total entries parsed: {len(all_entries)}")
        return all_entries

    def _parse_batch(self, batch: list[dict]) -> list[EventEntry]:
        pages_text = ""
        for record in batch:
            content_snippet = (record.get("content") or "")[:8000]
            pages_text += (
                f"\n\n---\n"
                f"PAGE URL: {record.get('url', '')}\n"
                f"QUERY USED: {record.get('query_used', '')}\n"
                f"CONTENT:\n{content_snippet}"
            )

        result: EntryList = self._llm.invoke(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Extract trending restaurant entries from these pages:{pages_text}"},
            ]
        )
        entries = result.entries or []
        # Attach full webpage content to each entry
        for entry in entries:
            if not entry.webpage_contents:
                for record in batch:
                    if record.get("url"):
                        entry.webpage_contents = (record.get("content") or "")[:10000]
                        break
        return entries
