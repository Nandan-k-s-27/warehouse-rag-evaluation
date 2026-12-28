"""Limits that hold across all copies of the API, because they live in the database."""

import math
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from decimal import ROUND_CEILING, Decimal
from typing import Any
from zoneinfo import ZoneInfo

import anthropic
import httpx2 as httpx
import psycopg
import structlog
from psycopg_pool import ConnectionPool

log = structlog.get_logger()
_MICRO_USD = Decimal("0.000001")
_CLEANUP_ONE_IN = 200


def _round_up_usd(amount: float) -> Decimal:
    if not math.isfinite(amount) or amount < 0:
        raise ValueError(f"USD amount must be finite and non-negative, got {amount!r}")
    return Decimal(str(amount)).quantize(_MICRO_USD, rounding=ROUND_CEILING)


def _may_have_been_billed(error: BaseException | None) -> bool:
    """True if the request may have reached a model before we stopped waiting for the reply."""
    while error is not None:
        if isinstance(error, anthropic.APITimeoutError | httpx.ReadTimeout):
            return True
        error = error.__cause__
    return False


class LimitReached(Exception):
    """Too many requests or too much money. The message is safe to show to the user."""

    def __init__(self, message: str, retry_after: int) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class Reservation:
    """The real cost, reported by the code that made the paid call."""

    def __init__(self) -> None:
        self.actual_usd = 0.0


class Limits:
    def __init__(
        self,
        pool: ConnectionPool[psycopg.Connection[Any]],
        requests_per_minute: int,
        daily_limit_usd: float,
        business_tz: str = "Asia/Kolkata",
    ) -> None:
        if not math.isfinite(daily_limit_usd) or daily_limit_usd < 0:
            raise ValueError(f"daily_limit_usd must be finite and non-negative, got {daily_limit_usd!r}")
        self._pool = pool
        self._requests_per_minute = requests_per_minute
        self._daily_limit_usd = Decimal(str(daily_limit_usd))
        self._tz = ZoneInfo(business_tz)

    def count_request(self, user: str) -> None:
        with self._pool.connection() as connection:
            row = connection.execute(
                """
                INSERT INTO ops.request_window (user_name, window_start, requests)
                VALUES (%s, date_trunc('minute', now()), 1)
                ON CONFLICT (user_name, window_start) DO UPDATE SET requests = ops.request_window.requests + 1
                RETURNING requests, 60 - EXTRACT(SECOND FROM now())::int
                """,
                (user,),
            ).fetchone()
            if secrets.randbelow(_CLEANUP_ONE_IN) == 0:
                connection.execute(
                    """
                    DELETE FROM ops.request_window
                    WHERE ctid IN (
                        SELECT ctid FROM ops.request_window
                        WHERE window_start < now() - interval '1 hour'
                        LIMIT 1000
                    )
                    """
                )
        if row and row[0] > self._requests_per_minute:
            raise LimitReached("Too many questions. Please wait a minute.", max(1, row[1]))

    @contextmanager
    def reserve(self, largest_usd: float) -> Iterator[Reservation]:
        """Hold the largest possible cost, then replace it with the real one.

        If the process dies in between, the hold stays until midnight. That errs on the safe side.
        """
        reservation = Reservation()
        hold = _round_up_usd(largest_usd)
        if hold == 0:
            yield reservation
            return
        today = datetime.now(self._tz).date()
        params = {"day": today, "amount": hold, "limit": self._daily_limit_usd}
        update_sql = """
            UPDATE ops.daily_spend SET reserved_usd = reserved_usd + %(amount)s
            WHERE day = %(day)s
              AND spent_usd + reserved_usd + %(amount)s <= %(limit)s
            RETURNING day
        """
        with self._pool.connection() as connection:
            row = connection.execute(update_sql, params).fetchone()
            if row is None:
                # Either today's row does not exist yet or the limit would be exceeded.
                connection.execute(
                    "INSERT INTO ops.daily_spend (day) VALUES (%s) ON CONFLICT DO NOTHING",
                    (today,),
                )
                row = connection.execute(update_sql, params).fetchone()
        if row is None:
            raise LimitReached("The spending limit for today has been reached.", 3600)
        try:
            yield reservation
        except Exception as error:
            if reservation.actual_usd == 0 and _may_have_been_billed(error):
                reservation.actual_usd = float(hold)
            raise
        finally:
            actual = reservation.actual_usd
            if not math.isfinite(actual) or actual < 0:
                log.error(
                    "invalid_actual_spend",
                    actual_usd=repr(actual),
                    reserved_usd=str(hold),
                    settled_usd=str(hold),
                )
                settled = hold
            else:
                settled = Decimal(str(actual)).quantize(_MICRO_USD, rounding=ROUND_CEILING)
            try:
                with self._pool.connection() as connection:
                    connection.execute(
                        """
                        UPDATE ops.daily_spend
                        SET reserved_usd = GREATEST(reserved_usd - %s, 0), spent_usd = spent_usd + %s
                        WHERE day = %s
                        """,
                        (hold, settled, row[0]),
                    )
            except Exception:  # never mask an in-flight exception during settlement
                log.error(
                    "spend_settle_failed",
                    day=row[0].isoformat(),
                    reserved_usd=str(hold),
                    actual_usd=str(settled),
                    exc_info=True,
                )
