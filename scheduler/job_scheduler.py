import time

import pytz
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from utils.logger import get_logger

logger = get_logger(__name__)

eastern = pytz.timezone("America/New_York")


def run_eating_run() -> None:
    """Entry point called by the scheduler for the daily Eating Run."""
    from agent.eating_agent import EatingAgent
    logger.info("Scheduled Eating Run triggered")
    try:
        EatingAgent().run()
    except Exception as e:
        logger.error(f"Scheduled Eating Run failed: {e}", exc_info=True)


def run_venue_enricher() -> None:
    """Entry point for the daily Venue Enricher run."""
    from agent.venue_enricher import VenueEnricher
    logger.info("Scheduled Venue Enricher triggered")
    try:
        VenueEnricher(event_type="eating").run()
    except Exception as e:
        logger.error(f"Scheduled Venue Enricher failed: {e}", exc_info=True)


def start_scheduler() -> None:
    """Start the APScheduler and block until Ctrl+C."""
    scheduler = BackgroundScheduler(timezone=eastern)
    scheduler.add_job(
        run_eating_run,
        trigger=CronTrigger(hour=12, minute=0, timezone=eastern),
        id="daily_eating_run",
        name="Daily Eating Run",
        replace_existing=True,
    )
    scheduler.add_job(
        run_venue_enricher,
        trigger=CronTrigger(hour=12, minute=30, timezone=eastern),
        id="daily_venue_enricher",
        name="Daily Venue Enricher",
        replace_existing=True,
    )
    scheduler.start()
    logger.info("Scheduler started -- Eating Run fires daily at 12:00 America/New_York")
    logger.info("Venue Enricher fires daily at 12:30 America/New_York")
    logger.info("Press Ctrl+C to stop")
    try:
        while True:
            time.sleep(60)
    except (KeyboardInterrupt, SystemExit):
        logger.info("Shutting down scheduler...")
        scheduler.shutdown()
        logger.info("Scheduler stopped")
