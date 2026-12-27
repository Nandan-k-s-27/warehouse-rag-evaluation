export type Source = { chunk_id: string; title: string; quote: string };

export type Answer = {
  status: string;
  answer: string;
  sources: Source[];
  metric: { sql: string; request: unknown } | null;
  model: string;
  cost_usd: number;
  latency_ms: Record<string, number>;
};

/** A reason that is safe to show: the API's own message, or only the status code. */
export class ApiError extends Error {}

const UNREACHABLE = "The API does not answer. Start it with `uv run answers serve`.";

async function request(path: string, token: string, init: RequestInit = {}): Promise<unknown> {
  let response: Response;
  try {
    response = await fetch(path, {
      ...init,
      // The token is the only credential: no cookies, so users never share a session.
      credentials: "omit",
      headers: { ...init.headers, Authorization: `Bearer ${token}` },
      signal: AbortSignal.timeout(90_000),
    });
  } catch {
    throw new ApiError(UNREACHABLE);
  }
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok || !isObject(body)) {
    const detail = isObject(body) ? body.detail : null;
    throw new ApiError(typeof detail === "string" ? detail : `HTTP ${response.status}`);
  }
  return body;
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export async function ask(question: string, token: string): Promise<Answer> {
  return (await request("/v1/ask", token, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  })) as Answer;
}

export async function readSource(sourceId: string, token: string): Promise<string> {
  const body = (await request(`/v1/sources/${encodeURIComponent(sourceId)}`, token)) as { body?: unknown };
  if (typeof body.body !== "string") throw new ApiError("The document has no text.");
  return body.body;
}
