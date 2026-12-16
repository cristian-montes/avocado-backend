"""Daily usage credits backed by Firestore (reliable across instances/cold starts).

Why Firestore: in-memory counters reset on cold start and don't hold across the 2 Cloud
Run instances, so they can't reliably cap abuse. Firestore transactions give atomic,
shared, persistent per-day counters.

Collections:
- usage/{sub}_{YYYYMMDD}      -> { count: int, date: str }
- usage_global/{YYYYMMDD}     -> { count: int, date: str }

Both keyed by date so they roll over daily with no cron. Free tier is plenty for MVP.
"""
import datetime
import logging

from google.cloud import firestore

from app import config

logger = logging.getLogger(__name__)

_client = None


def _db():
    global _client
    if _client is None:
        _client = firestore.Client()
    return _client


def _today() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d")


class DailyLimitExceeded(Exception):
    """Raised when a user or the global daily cap is reached."""

    def __init__(self, scope: str):
        self.scope = scope  # "user" | "global"
        super().__init__(scope)


def check_and_increment(user_sub: str) -> int:
    """Atomically count one scan for this user today; return remaining user credits.

    Raises DailyLimitExceeded if the per-user or global cap is hit (no increment).
    Fails closed on Firestore errors (treats as exhausted) to protect the bill.
    """
    if not user_sub:
        # Auth guarantees a sub; defensive only.
        raise DailyLimitExceeded("user")

    date = _today()
    user_ref = _db().collection("usage").document(f"{user_sub}_{date}")
    global_ref = _db().collection("usage_global").document(date)

    try:
        @firestore.transactional
        def txn(transaction):
            user_snap = user_ref.get(transaction=transaction)
            global_snap = global_ref.get(transaction=transaction)

            user_count = (user_snap.get("count") or 0) if user_snap.exists else 0
            global_count = (global_snap.get("count") or 0) if global_snap.exists else 0

            if user_count >= config.DAILY_PER_USER:
                raise DailyLimitExceeded("user")
            if global_count >= config.DAILY_GLOBAL:
                raise DailyLimitExceeded("global")

            transaction.set(user_ref, {"count": user_count + 1, "date": date})
            transaction.set(global_ref, {"count": global_count + 1, "date": date})
            return config.DAILY_PER_USER - (user_count + 1)

        remaining = txn(_db().transaction())
        return remaining
    except DailyLimitExceeded:
        raise
    except Exception:
        # Fail closed: if we can't count reliably, don't let unlimited use through.
        logger.exception("Firestore usage check failed; failing closed")
        raise DailyLimitExceeded("global")


def get_usage(user_sub: str) -> dict:
    """Read-only usage for UI display (does NOT increment)."""
    if not user_sub:
        return {"limit": config.DAILY_PER_USER, "used_today": 0,
                "remaining": config.DAILY_PER_USER}
    date = _today()
    try:
        snap = _db().collection("usage").document(f"{user_sub}_{date}").get()
        used = (snap.get("count") or 0) if snap.exists else 0
    except Exception:
        logger.exception("Firestore usage read failed")
        used = 0
    used = min(used, config.DAILY_PER_USER)
    return {
        "limit": config.DAILY_PER_USER,
        "used_today": used,
        "remaining": max(0, config.DAILY_PER_USER - used),
    }
