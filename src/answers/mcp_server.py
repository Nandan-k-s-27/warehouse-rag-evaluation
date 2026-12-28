"""An MCP server, so that an assistant can read the metrics. It can read numbers and nothing else.

It runs on the user's own machine over standard input and output. The roles come from ANSWERS_MCP_ROLES, which the
person who installs it sets, and not from the assistant.
"""

import re
import time
import uuid
from collections.abc import Callable, Collection
from datetime import date
from typing import Annotated, Any

import psycopg
import structlog
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool, PoolTimeout
from pydantic import BaseModel, Field, ValidationError

from answers import logs
from answers.config import get_settings
from answers.db import open_pool
from answers.limits import LimitReached, Limits
from answers.metrics import CATALOG, Metric, MetricError, MetricRequest, run_metric
from answers.metrics.catalog import CATEGORIES, CITIES

log = structlog.get_logger()
ROLE_PATTERN = re.compile(r"^[a-z][a-z_]*$")
UNITS = {"inr": "Indian rupees (INR)", "percent": "percent", "count": "a whole number"}

Start = Annotated[date, Field(description="First day, included. Format YYYY-MM-DD.")]
End = Annotated[date, Field(description="Day after the last day. This date is excluded. Format YYYY-MM-DD.")]
City = Annotated[str | None, Field(description=f"Leave out for all cities, or one of: {', '.join(CITIES)}.")]
Category = Annotated[
    str | None, Field(description=f"Leave out for all categories, or one of: {', '.join(CATEGORIES)}.")
]


class MetricAnswer(BaseModel):
    value: float
    value_exact: str
    unit: str
    summary: str
    sql: str


def _record_mcp(
    pool: ConnectionPool[psycopg.Connection[Any]],
    roles: frozenset[str],
    metric_name: str,
    status: str,
    chunk_ids: list[str],
    elapsed_ms: float,
) -> None:
    row: dict[str, Any] = {
        "answer_id": str(uuid.uuid4()),
        "question_id": f"mcp:{metric_name}",  # ops.daily_health counts typed questions only, as for the API
        "user_name": "mcp",
        "roles": sorted(roles),
        "route": "metric",
        "metric": metric_name,
        "status": status,
        "chunk_ids": chunk_ids,
        "model": "sql",
        "fallback_used": False,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
        "latency_ms": {"total": round(elapsed_ms, 1)},
    }
    try:
        with pool.connection() as connection:
            connection.execute(
                """
                INSERT INTO ops.answer_log (
                    answer_id, question_id, user_name, roles, route, metric, status,
                    chunk_ids, model, fallback_used, input_tokens, output_tokens, cost_usd, latency_ms
                ) VALUES (
                    %(answer_id)s, %(question_id)s, %(user_name)s, %(roles)s, %(route)s, %(metric)s,
                    %(status)s, %(chunk_ids)s, %(model)s, %(fallback_used)s, %(input_tokens)s,
                    %(output_tokens)s, %(cost_usd)s, %(latency_ms)s
                )
                """,
                {**row, "latency_ms": Jsonb(row["latency_ms"])},
            )
    except (psycopg.Error, PoolTimeout) as error:
        log.error("mcp_audit_log_failed", kind=type(error).__name__, metric=metric_name)


def _tool(
    metric: Metric,
    pool: ConnectionPool[psycopg.Connection[Any]],
    roles: frozenset[str],
    limits: Limits,
) -> Callable[..., MetricAnswer]:
    def run(start: Start, end: End, city: City = None, category: Category = None) -> MetricAnswer:
        started = time.perf_counter()
        try:
            limits.count_request("mcp")
            request = MetricRequest(metric=metric.name, start=start, end=end, city=city, category=category)
            with pool.connection() as connection, connection.transaction():
                connection.execute("SET TRANSACTION READ ONLY")
                result = run_metric(connection, request, roles)
        except LimitReached as error:
            raise ToolError(str(error)) from error
        except ValidationError as error:
            raise ToolError("; ".join(item["msg"] for item in error.errors())) from error
        except MetricError as error:
            _record_mcp(pool, roles, metric.name, "not_found", [], (time.perf_counter() - started) * 1000)
            raise ToolError(str(error)) from error
        except (psycopg.Error, PoolTimeout) as error:
            log.error("mcp_db_failed", kind=type(error).__name__, metric=metric.name)
            raise ToolError("The database is temporarily unavailable.") from error
        _record_mcp(
            pool,
            roles,
            metric.name,
            "answered",
            [f"metric:{metric.name}"],
            (time.perf_counter() - started) * 1000,
        )
        return MetricAnswer(
            value=float(result.value),
            value_exact=str(result.value),
            unit=result.unit,
            summary=result.sentence(),
            sql=result.sql,
        )

    return run


def build_server(
    pool: ConnectionPool[psycopg.Connection[Any]],
    roles: Collection[str],
    *,
    requests_per_minute: int = 30,
) -> MCPServer[Any]:
    frozen_roles = frozenset(roles)
    for role in frozen_roles:
        if not ROLE_PATTERN.fullmatch(role):
            raise ValueError(f"invalid role name: {role!r}")
    limits = Limits(pool, requests_per_minute, 0.0)
    server: MCPServer[Any] = MCPServer(
        "warehouse-answers",
        instructions=(
            "Exact business figures of Marigold Retail, straight from the warehouse. Use the numbers as they are; "
            "do not add up several calls when one call with a longer period gives the total."
        ),
    )
    tool_count = 0
    for metric in CATALOG.values():
        if set(metric.allowed_roles) & frozen_roles:  # a tool that this user may not use is not even listed
            server.add_tool(
                _tool(metric, pool, frozen_roles, limits),
                name=metric.name,
                title=metric.title,
                description=f"{metric.description} The result is in {UNITS[metric.unit]}.",
                annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False),
            )
            tool_count += 1
    if tool_count == 0:
        log.warning("mcp_no_tools", roles=sorted(frozen_roles))
    return server


def main() -> None:
    settings = get_settings()
    logs.configure("WARNING")  # standard output belongs to the protocol; logs go to standard error
    with open_pool(settings.database_url, max_size=4) as pool:
        build_server(pool, settings.mcp_roles, requests_per_minute=settings.requests_per_minute).run()


if __name__ == "__main__":
    main()
