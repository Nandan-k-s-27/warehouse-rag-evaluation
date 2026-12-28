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
const TIMEOUT_SECONDS = 90;
const TIMED_OUT = `The API did not answer within ${TIMEOUT_SECONDS} seconds. Try again.`;

async function request(path: string, token: string, init: RequestInit = {}): Promise<unknown> {
  let response: Response;
  try {
    response = await fetch(path, {
      ...init,
      // The token is the only credential: no cookies, so users never share a session.
      credentials: "omit",
      headers: { ...init.headers, Authorization: `Bearer ${token}` },
      signal: AbortSignal.timeout(TIMEOUT_SECONDS * 1000),
    });
  } catch (error) {
    throw new ApiError(isTimeout(error) ? TIMED_OUT : UNREACHABLE);
  }
  // A body that is not JSON is reported by its status. A time limit that ran out while reading it is not.
  const body: unknown = await response.json().catch((error: unknown) => {
    if (isTimeout(error)) throw new ApiError(TIMED_OUT);
    return null;
  });
  if (!response.ok || !isObject(body)) {
    const detail = isObject(body) ? body.detail : null;
    throw new ApiError(typeof detail === "string" ? detail : `HTTP ${response.status}`);
  }
  return body;
}

// The only signal on a request is the time limit, so an abort means the same as a timeout.
function isTimeout(error: unknown): boolean {
  const name = isObject(error) ? error.name : null;
  return name === "TimeoutError" || name === "AbortError";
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
