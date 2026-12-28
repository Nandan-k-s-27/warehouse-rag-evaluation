// Every value from the API is rendered as a text node. React escapes it, so nothing in a document can become markup.
import { type FormEvent, useRef, useState } from "react";

import { type Answer, ask, readSource, type Source } from "./api";

// Tokens of the demo users from compose.yaml. In a real company the token comes from the company sign-in.
const DEMO_USERS = [
  { label: "Store employee", token: "demo-staff" },
  { label: "Store manager", token: "demo-manager" },
  { label: "Finance", token: "demo-finance" },
  { label: "People team", token: "demo-hr" },
];
const EXAMPLES = [
  "What is the return window for electronics?",
  "Net revenue in Pune last quarter?",
  "What replaced part KX-4471?",
  "What is our CEO's salary?",
];
const SIGNS: Record<string, string> = { answered: "✅", not_found: "🤷", blocked: "🔒" };

type State =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "failed"; message: string }
  | { kind: "done"; result: Answer; token: string; id: number };

export default function App() {
  const [token, setToken] = useState(DEMO_USERS[0].token);
  const [question, setQuestion] = useState("");
  const [state, setState] = useState<State>({ kind: "idle" });

  // An answer belongs to the question that was asked: editing clears it, and no edit is taken while one is on its way.
  function changeQuestion(next: string) {
    if (state.kind === "loading" || next === question) return;
    setQuestion(next);
    setState({ kind: "idle" });
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!question.trim() || state.kind === "loading") return;
    setState({ kind: "loading" });
    try {
      const result = await ask(question, token);
      setState({ kind: "done", result, token, id: Date.now() });
    } catch (error) {
      setState({ kind: "failed", message: error instanceof Error ? error.message : "Something went wrong." });
    }
  }

  return (
    <div className="layout">
      <aside>
        <label htmlFor="role">You are</label>
        <select
          id="role"
          value={token}
          disabled={state.kind === "loading"}
          onChange={(event) => {
            setToken(event.target.value);
            setState({ kind: "idle" }); // never leave one role's answer on screen for another
          }}
        >
          {DEMO_USERS.map((user) => (
            <option key={user.token} value={user.token}>
              {user.label}
            </option>
          ))}
        </select>
        <p className="muted">Your role decides which documents and metrics the system can see.</p>
      </aside>

      <main>
        <h1>Answers you can audit</h1>
        <p className="muted">
          Numbers come from SQL. Explanations come from documents. Without a source there is no answer.
        </p>
        <p className="muted">
          A demo: the company and its data are made up. Do not type personal information. Your question may be sent to
          Anthropic's Claude to write the answer.
        </p>

        <div className="examples" role="group" aria-label="Examples">
          {EXAMPLES.map((example) => (
            <button
              type="button"
              key={example}
              disabled={state.kind === "loading"}
              onClick={() => changeQuestion(example)}
            >
              {example}
            </button>
          ))}
        </div>

        <form onSubmit={submit}>
          <label htmlFor="question">Your question</label>
          <div className="ask">
            <input
              id="question"
              value={question}
              maxLength={500}
              readOnly={state.kind === "loading"}
              onChange={(event) => changeQuestion(event.target.value)}
            />
            <button type="submit" className="primary" disabled={state.kind === "loading" || !question.trim()}>
              Ask
            </button>
          </div>
        </form>

        <section aria-live="polite">
          {state.kind === "loading" && <p className="muted">Looking it up…</p>}
          {state.kind === "failed" && (
            <p role="alert" className="alert">
              {state.message}
            </p>
          )}
          {state.kind === "done" && <Result key={state.id} result={state.result} token={state.token} />}
        </section>
      </main>
    </div>
  );
}

function Result({ result, token }: { result: Answer; token: string }) {
  const status = result.status.replaceAll("_", " ");
  const total = result.latency_ms?.total;
  return (
    <article>
      <h2>
        <span aria-hidden="true">{SIGNS[result.status] ?? "⚠️"} </span>
        {status.charAt(0).toUpperCase() + status.slice(1)}
      </h2>
      <p className="text">{result.answer}</p>

      {result.metric && (
        <details>
          <summary>The SQL behind this number</summary>
          <pre>{result.metric.sql}</pre>
          <pre>{JSON.stringify(result.metric.request, null, 2)}</pre>
        </details>
      )}

      <Sources sources={result.sources ?? []} token={token} />

      <dl className="figures">
        <div>
          <dt>Time</dt>
          <dd>{typeof total === "number" ? `${(total / 1000).toFixed(1)} s` : "n/a"}</dd>
        </div>
        <div>
          <dt>Cost</dt>
          <dd>{typeof result.cost_usd === "number" ? `$${result.cost_usd.toFixed(4)}` : "n/a"}</dd>
        </div>
        <div>
          <dt>Answered by</dt>
          <dd>{result.model || "unknown"}</dd>
        </div>
      </dl>
      <details>
        <summary>Time for each step, in milliseconds</summary>
        <pre>{JSON.stringify(result.latency_ms ?? {}, null, 2)}</pre>
      </details>
    </article>
  );
}

function Sources({ sources, token }: { sources: Source[]; token: string }) {
  // One request for each document, however many of its chunks are cited.
  const [cache] = useState(() => new Map<string, Promise<string | null>>());
  const load = (sourceId: string) => {
    let pending = cache.get(sourceId);
    if (!pending) {
      pending = readSource(sourceId, token).catch(() => {
        cache.delete(sourceId); // a failure is not kept, so opening the source again retries
        return null;
      });
      cache.set(sourceId, pending);
    }
    return pending;
  };
  return sources.map((source, index) => <SourceItem key={index} source={source} load={load} />);
}

function SourceItem({ source, load }: { source: Source; load: (id: string) => Promise<string | null> }) {
  const [body, setBody] = useState<string | null>();
  const wasOpen = useRef(false);
  const isDocument = Boolean(source.chunk_id) && !source.chunk_id.startsWith("metric:");
  return (
    <details
      onToggle={(event) => {
        // Fetched only when opened: a source that nobody reads does not count against the request limit.
        // One try for each opening, even if a second event reports the same one: a failed try is no longer cached.
        const opened = event.currentTarget.open && !wasOpen.current;
        wasOpen.current = event.currentTarget.open;
        if (opened && isDocument && !body) void load(source.chunk_id.split("#")[0]).then(setBody);
      }}
    >
      <summary>Source: {source.title || "Untitled"}</summary>
      <blockquote>{source.quote}</blockquote>
      {isDocument && body === null && <p className="muted">Could not load full document.</p>}
      {body && (
        <>
          <p className="muted">The whole document</p>
          <p className="text">{body}</p>
        </>
      )}
    </details>
  );
}
