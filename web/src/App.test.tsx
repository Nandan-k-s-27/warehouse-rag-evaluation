// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";

import App from "./App";

const ANSWER = {
  status: "answered",
  answer: "7 days.",
  metric: null,
  model: "extractive",
  cost_usd: 0,
  latency_ms: { total: 1200 },
  sources: [{ chunk_id: "returns#1", title: "Returns", quote: "<b>7 days</b>" }],
};

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });

function fakeApi(reply: () => Promise<Response>, source = () => json({ body: "The whole text." })) {
  const fetch = vi.fn((_url: string, init?: RequestInit) =>
    init?.method === "POST" ? reply() : Promise.resolve(source()),
  );
  vi.stubGlobal("fetch", fetch);
  return fetch;
}

// The headers arrived, then the time limit ran out while the body was still being read.
const brokenBody = (name: string) =>
  ({ ok: true, status: 200, json: () => Promise.reject(new DOMException("slow", name)) }) as unknown as Response;

function askAs(role: string) {
  render(<App />);
  fireEvent.change(screen.getByLabelText("You are"), { target: { value: role } });
  fireEvent.change(screen.getByLabelText("Your question"), { target: { value: "How long?" } });
  fireEvent.click(screen.getByRole("button", { name: "Ask" }));
}

function open(details: HTMLDetailsElement) {
  details.open = true;
  fireEvent(details, new Event("toggle"));
}

function close(details: HTMLDetailsElement) {
  details.open = false;
  fireEvent(details, new Event("toggle"));
}

const sourceNamed = (title: string) => screen.getByText(`Source: ${title}`).closest("details")!;

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

test("shows the answer and its source as text, with the token of the role", async () => {
  const fetch = fakeApi(async () => json(ANSWER));
  askAs("demo-finance");
  await screen.findByText("7 days.");
  open(sourceNamed("Returns"));
  await screen.findByText("The whole text.");
  expect(screen.getByText("<b>7 days</b>")).toBeTruthy(); // never rendered as markup
  expect(document.querySelector("b")).toBeNull();
  expect(fetch.mock.calls[0][1]?.headers).toMatchObject({ Authorization: "Bearer demo-finance" });
});

test.each([
  ["a limit", () => Promise.resolve(json({ detail: "Too many questions." }, 429)), "Too many questions."],
  ["an HTML error", () => Promise.resolve(new Response("<html>", { status: 502 })), "HTTP 502"],
  ["a list", () => Promise.resolve(json([{ msg: "bad" }], 422)), "HTTP 422"],
  ["an outage", () => Promise.reject(new TypeError("down")), "does not answer"],
  ["a timeout", () => Promise.reject(new DOMException("slow", "TimeoutError")), "within 90 seconds"],
  ["a timeout in the body", () => Promise.resolve(brokenBody("TimeoutError")), "within 90 seconds"],
  ["an abort in the body", () => Promise.resolve(brokenBody("AbortError")), "within 90 seconds"],
])("explains %s", async (_name, reply, expected) => {
  fakeApi(reply);
  askAs("demo-staff");
  expect((await screen.findByRole("alert")).textContent).toContain(expected);
});

test("fetches one document once, and says when it cannot", async () => {
  const sources = [
    { chunk_id: "a/b#1", title: "First", quote: "q1" },
    { chunk_id: "a/b#2", title: "Second", quote: "q2" },
  ];
  const fetch = fakeApi(
    async () => json({ ...ANSWER, sources }),
    () => json({ detail: "no" }, 404),
  );
  askAs("demo-staff");
  await screen.findByText("7 days.");
  open(sourceNamed("First"));
  open(sourceNamed("Second"));
  expect(await screen.findAllByText("Could not load full document.")).toHaveLength(2);
  expect(fetch.mock.calls.slice(1).map(([url]) => url)).toEqual(["/v1/sources/a%2Fb"]);
});

test("clears the answer when the role changes", async () => {
  fakeApi(async () => json(ANSWER));
  askAs("demo-finance");
  await screen.findByText("7 days.");
  fireEvent.change(screen.getByLabelText("You are"), { target: { value: "demo-staff" } });
  expect(screen.queryByText("7 days.")).toBeNull();
});

test("fetches a document again after a failure, then keeps it", async () => {
  const sources = [
    { chunk_id: "a#1", title: "First", quote: "q1" },
    { chunk_id: "a#2", title: "Second", quote: "q2" },
  ];
  const replies = [json({ detail: "Too many questions." }, 429), json({ body: "The whole text." })];
  const fetch = fakeApi(
    async () => json({ ...ANSWER, sources }),
    () => replies.shift() ?? json({ detail: "one request too many" }, 500),
  );
  askAs("demo-staff");
  await screen.findByText("7 days.");
  open(sourceNamed("First"));
  await screen.findByText("Could not load full document.");
  close(sourceNamed("First"));
  open(sourceNamed("First"));
  await screen.findByText("The whole text.");
  open(sourceNamed("Second"));
  await waitFor(() => expect(screen.getAllByText("The whole text.")).toHaveLength(2));
  expect(fetch).toHaveBeenCalledTimes(3); // the question, the failure, the retry
});

const typeQuestion = (value: string) => fireEvent.change(screen.getByLabelText("Your question"), { target: { value } });
const EXAMPLE = "What replaced part KX-4471?";

test.each([
  ["the question is edited", () => typeQuestion("Another?")],
  ["an example is clicked", () => fireEvent.click(screen.getByRole("button", { name: EXAMPLE }))],
])("clears the answer and the failure when %s", async (_name, change) => {
  fakeApi(async () => json(ANSWER));
  askAs("demo-staff");
  await screen.findByText("7 days.");
  change();
  expect(screen.queryByText("7 days.")).toBeNull();

  cleanup();
  fakeApi(async () => json({ detail: "Too many questions." }, 429));
  askAs("demo-staff");
  await screen.findByRole("alert");
  change();
  expect(screen.queryByRole("alert")).toBeNull();
});

test("keeps the question unchanged while it is being answered", async () => {
  let reply!: (response: Response) => void;
  fakeApi(() => new Promise<Response>((resolve) => (reply = resolve)));
  askAs("demo-staff");
  const input = screen.getByLabelText<HTMLInputElement>("Your question");
  const example = screen.getByRole<HTMLButtonElement>("button", { name: EXAMPLE });
  expect(input.readOnly).toBe(true);
  expect(example.disabled).toBe(true);
  typeQuestion("Another?");
  fireEvent.click(example);
  expect(input.value).toBe("How long?");
  reply(json(ANSWER));
  await screen.findByText("7 days.");
  expect(input.value).toBe("How long?");
  expect(input.readOnly).toBe(false);
  expect(example.disabled).toBe(false);
});
