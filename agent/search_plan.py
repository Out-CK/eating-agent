from __future__ import annotations

from typing import List, Literal

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel

from utils.logger import get_logger

logger = get_logger(__name__)

MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = """You are an expert at generating search queries to find trending and buzzy NYC restaurants.
Your task is to produce exactly 40 search queries that will surface the widest possible range of
hot, new, and trending restaurants in New York City.

Rules:
- Generate EXACTLY 40 queries — no more, no fewer.
- Each query must have a query_type of "broad" or "niche".
- Broad queries (~15): General searches like "hottest restaurants NYC right now",
  "trending restaurants NYC 2026", "best new restaurants NYC", "hardest reservation NYC",
  "viral NYC restaurants TikTok", "most popular restaurants NYC this month",
  "best new restaurant openings NYC", "NYC restaurant heatmap",
  "buzzy restaurants New York City", "best restaurants NYC right now",
  "where to eat NYC 2026", "new NYC restaurants worth the hype",
  "hottest dining NYC", "best NYC restaurants food critics", "NYC Michelin new restaurants".
- Niche queries (~25): By neighborhood + cuisine combinations. Must include dedicated queries
  covering each of these neighborhoods:
    West Village, East Village, Williamsburg, Greenpoint, Soho, Tribeca, LES (Lower East Side),
    Chelsea, Bushwick, Park Slope, DUMBO, Fort Greene, Harlem, UES (Upper East Side),
    UWS (Upper West Side), Chinatown, Flushing, Crown Heights.
  And covering these cuisine types across the niche queries:
    Italian, Japanese/Omakase, Chinese, Mexican, Thai, Indian, French, Korean, American,
    Mediterranean, Seafood, Pizza.
  Examples: "best new Italian West Village NYC", "trending omakase NYC",
  "new restaurant openings Williamsburg 2026", "best Korean restaurants NYC",
  "hottest restaurants Tribeca", "best new Chinese restaurants Flushing NYC",
  "trending Mexican restaurants East Village NYC", "best Thai food Bushwick NYC".
- Output a JSON array of objects, each with "query" (string) and "query_type" ("broad" or "niche").
"""


class SearchQuery(BaseModel):
    query: str
    query_type: Literal["broad", "niche"]


class SearchPlan(BaseModel):
    queries: List[SearchQuery]


class SearchPlanAgent:
    def __init__(self):
        self._llm = ChatAnthropic(model=MODEL).with_structured_output(SearchPlan)

    def generate(self) -> SearchPlan:
        logger.info("Generating 40-query Search Plan...")
        for attempt in range(2):
            try:
                plan: SearchPlan = self._llm.invoke(
                    [{"role": "user", "content": SYSTEM_PROMPT}]
                )
                if len(plan.queries) != 40:
                    logger.warning(
                        f"Search plan returned {len(plan.queries)} queries (expected 40). "
                        f"Attempt {attempt + 1}/2."
                    )
                    if attempt == 1:
                        raise ValueError(
                            f"LLM produced {len(plan.queries)} queries after 2 attempts; expected 40."
                        )
                    continue
                logger.info(f"Search Plan generated with {len(plan.queries)} queries")
                for i, q in enumerate(plan.queries, 1):
                    logger.debug(f"  [{i:02d}] [{q.query_type}] {q.query}")
                return plan
            except ValueError:
                raise
            except Exception as e:
                logger.error(f"Search Plan LLM call failed on attempt {attempt + 1}: {e}")
                if attempt == 1:
                    raise
        # Should not reach here
        raise RuntimeError("Search Plan generation failed unexpectedly")
