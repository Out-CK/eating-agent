"""
EntryVerifier -- fills missing fields on parsed restaurant entries via targeted web searches.

For each entry missing genre, address, or reservation link, runs a single web search
for "{restaurant_name} NYC restaurant" and uses Claude to extract the missing fields
from the search snippets.
"""
from __future__ import annotations

from typing import Optional

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel

from agent.web_batch_parser import EventEntry
from tools.nimble_search_tool import NimbleSearchTool
from utils.logger import get_logger

logger = get_logger(__name__)

MODEL = "claude-sonnet-4-6"
MAX_ENTRIES_PER_RUN = 20

VERIFY_SYSTEM_PROMPT = """You are a restaurant data verification specialist. Given search result snippets
about a NYC restaurant, extract the following fields if they can be confidently determined.

Return a JSON object with these fields (all optional — use null if not found):
- genre: exactly ONE cuisine type from this list:
  Italian, Japanese, Chinese, Mexican, Thai, Indian, French, Korean, American,
  Mediterranean, Middle Eastern, Caribbean, African, Vietnamese, Peruvian,
  Seafood, Pizza, Steakhouse, Bakery/Pastry, Other.
- address: full street address (e.g., "24 Bedford St, New York, NY 10014").
- media_url: URL of a food/restaurant photo if found in the snippets.
- reservation_link: reservation URL (Resy, OpenTable, Tock, Yelp Reservations) if found.
- start_time: opening time in "HH:MMam/pm" format if found (e.g., "05:00pm").
- end_time: closing time in "HH:MMam/pm" format if found (e.g., "11:00pm").

Only return values you are confident about. Use null for anything uncertain.
"""


class VerificationResult(BaseModel):
    genre: Optional[str] = None
    address: Optional[str] = None
    media_url: Optional[str] = None
    reservation_link: Optional[str] = None
    start_time: Optional[str] = None
    end_time: Optional[str] = None


class EntryVerifier:
    def __init__(self):
        self._llm = ChatAnthropic(model=MODEL).with_structured_output(VerificationResult)
        self._search = NimbleSearchTool()

    def verify(self, entries: list[EventEntry]) -> list[EventEntry]:
        """
        Fill missing fields on entries that lack genre, address, or reservation link.
        Caps processing at MAX_ENTRIES_PER_RUN entries.
        """
        needs_verification = [
            e for e in entries
            if not e.genre or not e.address or not e.tickets_source_1
        ]

        if not needs_verification:
            logger.info("EntryVerifier: all entries have genre, address, and reservation link")
            return entries

        to_verify = needs_verification[:MAX_ENTRIES_PER_RUN]
        logger.info(
            f"EntryVerifier: verifying {len(to_verify)} of {len(needs_verification)} "
            f"entries needing enrichment (cap: {MAX_ENTRIES_PER_RUN})"
        )

        verified_count = 0
        for entry in to_verify:
            try:
                result = self._verify_entry(entry)
                if result:
                    self._apply_result(entry, result)
                    verified_count += 1
            except Exception as e:
                logger.warning(
                    f"EntryVerifier failed for '{entry.artist}': {e}"
                )

        logger.info(f"EntryVerifier complete: enriched {verified_count}/{len(to_verify)} entries")
        return entries

    def _verify_entry(self, entry: EventEntry) -> Optional[VerificationResult]:
        """Run a single web search and extract missing fields."""
        query = f"{entry.artist} NYC restaurant"
        logger.debug(f"EntryVerifier searching: {query}")

        try:
            results = self._search.run({"query": query, "query_type": "niche"})
        except Exception as e:
            logger.warning(f"Search failed for '{query}': {e}")
            return None

        if not results:
            return None

        # Build snippets from search results
        snippets: list[str] = []
        for r in results[:5]:
            title = r.get("title", "")
            content = (r.get("content") or "")[:1500]
            url = r.get("url", "")
            snippets.append(f"Title: {title}\nURL: {url}\nContent: {content}")

        if not snippets:
            return None

        combined = "\n\n---\n".join(snippets)

        # Build list of what we're looking for
        missing_fields: list[str] = []
        if not entry.genre:
            missing_fields.append("genre (cuisine type)")
        if not entry.address:
            missing_fields.append("address")
        if not entry.tickets_source_1:
            missing_fields.append("reservation_link")
        if not entry.media_url:
            missing_fields.append("media_url")
        if not entry.start_time:
            missing_fields.append("start_time (opening hours)")
        if not entry.end_time:
            missing_fields.append("end_time (closing hours)")

        prompt = (
            f"Restaurant: \"{entry.artist}\" in {entry.venue}, NYC\n\n"
            f"I need to find these missing fields: {', '.join(missing_fields)}\n\n"
            f"Search results:\n\n{combined}\n\n"
            f"Extract the missing fields from these search results."
        )

        try:
            result: VerificationResult = self._llm.invoke(
                [
                    {"role": "system", "content": VERIFY_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ]
            )
            return result
        except Exception as e:
            logger.warning(f"LLM verification failed for '{entry.artist}': {e}")
            return None

    def _apply_result(self, entry: EventEntry, result: VerificationResult) -> None:
        """Apply non-null verification results back to the entry."""
        applied: list[str] = []

        if result.genre and not entry.genre:
            entry.genre = result.genre
            applied.append(f"genre={result.genre}")
        if result.address and not entry.address:
            entry.address = result.address
            applied.append(f"address={result.address}")
        if result.reservation_link and not entry.tickets_source_1:
            entry.tickets_source_1 = result.reservation_link
            applied.append(f"reservation={result.reservation_link}")
        if result.media_url and not entry.media_url:
            entry.media_url = result.media_url
            applied.append("media_url")
        if result.start_time and not entry.start_time:
            entry.start_time = result.start_time
            applied.append(f"start_time={result.start_time}")
        if result.end_time and not entry.end_time:
            entry.end_time = result.end_time
            applied.append(f"end_time={result.end_time}")

        if applied:
            logger.info(f"  Verified '{entry.artist}': {', '.join(applied)}")
