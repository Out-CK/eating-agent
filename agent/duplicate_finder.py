from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Optional

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel

from db.operations import get_existing_future_entries
from agent.web_batch_parser import EventEntry
from utils.logger import get_logger

logger = get_logger(__name__)

MODEL = "claude-sonnet-4-6"

MERGE_SYSTEM_PROMPT = """You are comparing two or more restaurant entries that refer to the same
restaurant. Select the BEST version of event_title and description from the candidates.
Prefer descriptions that mention specific dishes, chef names, and why the restaurant is buzzy.
Return a JSON object with keys "event_title" and "description"."""

# Suffixes commonly appended to restaurant names that should be stripped for comparison
_RESTAURANT_SUFFIX_RE = re.compile(
    r"\s+(nyc|new york|restaurant|bar|cafe|kitchen|eatery|bistro|trattoria|brasserie)\s*$",
    re.IGNORECASE,
)

# Parenthetical qualifiers like "(West Village)" that appear in names
_PAREN_RE = re.compile(r"\s*[\(\[].*?[\)\]]")


def _normalize_restaurant(name: str) -> str:
    """Normalize restaurant name for dedup comparison."""
    n = name.strip().lower()
    # Remove parentheticals
    n = _PAREN_RE.sub("", n).strip()
    # Remove trailing restaurant-related suffixes (iterative to handle multiple)
    for _ in range(3):
        prev = n
        n = _RESTAURANT_SUFFIX_RE.sub("", n).strip()
        if n == prev:
            break
    # Collapse whitespace
    n = re.sub(r"\s+", " ", n).strip()
    return n


class MergeChoice(BaseModel):
    event_title: str
    description: str


class DuplicateFinder:
    def __init__(self, id_generator):
        self._llm = ChatAnthropic(model=MODEL).with_structured_output(MergeChoice)
        self._id_gen = id_generator

    # ------------------------------------------------------------------
    # Operation A -- Intra-Batch Deduplication
    # ------------------------------------------------------------------

    def deduplicate_batch(self, entries: list[EventEntry]) -> list[EventEntry]:
        """
        Deduplicate restaurant entries within a batch.
        Key: normalize(artist) — same restaurant from multiple sources is the same entry.
        """
        logger.info(f"Intra-batch dedup: starting with {len(entries)} entries")

        # Union-Find
        parent = list(range(len(entries)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            parent[find(x)] = find(y)

        # Build index keyed on normalized restaurant name
        name_index: dict[str, int] = {}

        for i, e in enumerate(entries):
            key = _normalize_restaurant(e.artist)

            if key in name_index:
                union(i, name_index[key])
            else:
                name_index[key] = i

        # Group by root
        groups: dict[int, list[int]] = defaultdict(list)
        for i in range(len(entries)):
            groups[find(i)].append(i)

        deduplicated: list[EventEntry] = []
        removed = 0
        for root, members in groups.items():
            group = [entries[i] for i in members]
            if len(group) == 1:
                deduplicated.append(group[0])
            else:
                merged = self._merge_group(group)
                deduplicated.append(merged)
                removed += len(group) - 1
                logger.info(
                    f"Merged {len(group)} duplicates: "
                    + " | ".join(f"[{e.event_entry_id}] {e.artist}" for e in group)
                )

        logger.info(
            f"Intra-batch dedup complete: {len(deduplicated)} entries remain, {removed} removed"
        )
        return deduplicated

    def _merge_group(self, group: list[EventEntry]) -> EventEntry:
        candidates_text = "\n\n".join(
            f"Candidate {i + 1}:\n  event_title: {e.event_title}\n  description: {e.description}"
            for i, e in enumerate(group)
        )
        try:
            choice: MergeChoice = self._llm.invoke(
                [
                    {"role": "system", "content": MERGE_SYSTEM_PROMPT},
                    {"role": "user", "content": candidates_text},
                ]
            )
            best_title = choice.event_title
            best_desc = choice.description
        except Exception as e:
            logger.warning(f"LLM merge failed, using first entry values: {e}")
            best_title = group[0].event_title
            best_desc = group[0].description

        # Prefer the entry with the most non-null fields
        def _field_count(entry: EventEntry) -> int:
            count = 0
            for field_name in entry.model_fields:
                val = getattr(entry, field_name)
                if val is not None and val != "" and val != []:
                    count += 1
            return count

        base = max(group, key=_field_count)

        # Collect the best non-null values across all candidates for key fields
        best_genre = base.genre
        best_media_url = base.media_url
        best_address = base.address
        best_lat = base.lat
        best_lng = base.lng
        best_start_time = base.start_time
        best_end_time = base.end_time

        for e in group:
            if not best_genre and e.genre:
                best_genre = e.genre
            if not best_media_url and e.media_url:
                best_media_url = e.media_url
            if not best_address and e.address:
                best_address = e.address
            if best_lat is None and e.lat is not None:
                best_lat = e.lat
            if best_lng is None and e.lng is not None:
                best_lng = e.lng
            if not best_start_time and e.start_time:
                best_start_time = e.start_time
            if not best_end_time and e.end_time:
                best_end_time = e.end_time

        merged_dict: dict[str, Any] = {
            "event_entry_id": self._id_gen.next(),
            "entry_batch_id": base.entry_batch_id,
            "event_title": best_title,
            "description": best_desc,
            "artist": base.artist,
            "venue": base.venue,
            "event_type": base.event_type,
            "multi_day_event": base.multi_day_event,
            "date": base.date,
            "start_time": best_start_time,
            "end_time": best_end_time,
            "genre": best_genre,
            "media_url": best_media_url,
            "webpage_contents": base.webpage_contents,
            "address": best_address,
            "lat": best_lat,
            "lng": best_lng,
        }

        merged_dict.update(self._merge_source_slots(group, "tickets"))
        merged_dict.update(self._merge_source_slots(group, "no_tickets"))

        return EventEntry(**merged_dict)

    def _merge_source_slots(self, group: list[EventEntry], prefix: str) -> dict[str, Optional[str]]:
        urls: list[str] = []
        contents: list[str] = []

        for entry in group:
            for slot in range(1, 5):
                url = getattr(entry, f"{prefix}_source_{slot}", None)
                content = getattr(entry, f"{prefix}_webpage_contents_{slot}", None)
                if url and url not in urls:
                    urls.append(url)
                    contents.append(content or "")

        if len(urls) > 4:
            logger.warning(
                f"Merge overflow: {len(urls)} {prefix} sources found, keeping first 4"
            )
            urls = urls[:4]
            contents = contents[:4]

        result: dict[str, Optional[str]] = {}
        for slot in range(1, 5):
            if slot <= len(urls):
                result[f"{prefix}_source_{slot}"] = urls[slot - 1]
                result[f"{prefix}_webpage_contents_{slot}"] = contents[slot - 1]
            else:
                result[f"{prefix}_source_{slot}"] = None
                result[f"{prefix}_webpage_contents_{slot}"] = None
        return result

    # ------------------------------------------------------------------
    # Operation B -- Cross-Reference Against Event Entry Database
    # ------------------------------------------------------------------

    def cross_reference_db(self, entries: list[EventEntry]) -> list[EventEntry]:
        """
        Remove entries that already exist in the DB.
        For restaurants, dedup is based on normalized restaurant name only
        (same restaurant = same entry regardless of source).
        """
        logger.info(f"Cross-DB dedup: checking {len(entries)} entries against DB...")
        existing = [e for e in get_existing_future_entries() if e.get("event_type") == "eating"]

        # Build lookup set from DB rows using normalized restaurant name
        db_names: set[str] = set()
        for r in existing:
            db_names.add(_normalize_restaurant(r["artist"]))

        net_new: list[EventEntry] = []
        removed = 0
        for entry in entries:
            norm_name = _normalize_restaurant(entry.artist)
            if norm_name in db_names:
                logger.info(
                    f"Cross-DB duplicate skipped: [{entry.event_entry_id}] {entry.artist}"
                )
                removed += 1
            else:
                net_new.append(entry)

        logger.info(f"Cross-DB dedup: {len(net_new)} net-new entries, {removed} removed")
        return net_new
