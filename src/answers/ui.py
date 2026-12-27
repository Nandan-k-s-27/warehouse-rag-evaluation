"""A small interface over the API. `uv run streamlit run src/answers/ui.py`"""

import http.cookiejar
import os
import re
from typing import Any
from urllib.parse import quote

import httpx2 as httpx
import streamlit as st

API = os.environ.get("ANSWERS_API_URL", "http://127.0.0.1:8000")
# Tokens of the demo users from compose.yaml. In a real company the token comes from the company sign-in.
DEMO_USERS = {
    "Store employee": "demo-staff",
    "Store manager": "demo-manager",
    "Finance": "demo-finance",
    "People team": "demo-hr",
}
EXAMPLES = (
    "What is the return window for electronics?",
    "Net revenue in Pune last quarter?",
    "What replaced part KX-4471?",
    "What is our CEO's salary?",
)
SIGNS = {"answered": "✅", "not_found": "🤷", "blocked": "🔒"}
_MD_INLINE = re.compile(r"([\\`*_\[\]<>!~|$])")
_MD_LINE_LEAD = re.compile(r"(?m)^([ \t]*)(#+|>|[-+]\s|\d+[.)]\s)")
_MD_RULE = re.compile(r"(?m)^([ \t]*)(-{3,}|={3,}|\*{3,}|_{3,})([ \t]*)$")
_MD_SCHEME = re.compile(r"(?i)\b(https?|ftp)://")
_MD_WWW = re.compile(r"(?i)\bwww\.")
_MD_EMAIL_AT = re.compile(r"(?<=\w)@(?=\w)")


def _escape_markdown(text: str) -> str:
    escaped = _MD_INLINE.sub(r"\\\1", text)
    escaped = _MD_SCHEME.sub(r"\1\\://", escaped)
    escaped = _MD_WWW.sub(r"www\\.", escaped)
    escaped = _MD_EMAIL_AT.sub(r"\\@", escaped)
    escaped = _MD_RULE.sub(r"\1\\\2\3", escaped)
    return _MD_LINE_LEAD.sub(r"\1\\\2", escaped)


@st.cache_resource
def _client() -> httpx.Client:
    # Block cookie persistence so a shared client never leaks session state across users.
    cookies = http.cookiejar.CookieJar(policy=http.cookiejar.DefaultCookiePolicy(allowed_domains=[]))
    return httpx.Client(
        timeout=90,
        limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
        cookies=cookies,
    )


def call(method: str, path: str, token: str, **options: Any) -> httpx.Response | None:
    try:
        return _client().request(
            method, API + path, headers={"Authorization": f"Bearer {token}"}, timeout=90, **options
        )
    except httpx.TransportError:
        st.error(f"The API at {API} does not answer. Start it with `uv run answers serve`.")
        return None


def problem(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        body = None
    detail = body.get("detail") if isinstance(body, dict) else None
    text = detail if isinstance(detail, str) else f"HTTP {response.status_code}"
    return _escape_markdown(text)


def show_sources(sources: list[dict[str, Any]], token: str) -> None:
    fetched: dict[str, str | None] = {}
    for item in sources:
        if not isinstance(item, dict):
            continue
        title = _escape_markdown(str(item.get("title") or "Untitled"))
        quote_text = str(item.get("quote") or "")
        chunk_id = str(item.get("chunk_id") or "")
        with st.expander(f"Source: {title}"):
            st.text(quote_text)  # st.text never renders markup from a document
            if chunk_id and not chunk_id.startswith("metric:"):
                source_id = chunk_id.split("#", 1)[0]
                if source_id not in fetched:
                    document = call("GET", f"/v1/sources/{quote(source_id, safe='')}", token)
                    body_text: str | None = None
                    if document is not None and document.is_success:
                        try:
                            payload = document.json()
                        except ValueError:
                            payload = None
                        if isinstance(payload, dict) and isinstance(payload.get("body"), str):
                            body_text = payload["body"]
                    fetched[source_id] = body_text
                st.divider()
                full_body = fetched[source_id]
                if full_body is not None:
                    st.caption("The whole document")
                    st.text(full_body)
                else:
                    st.caption("Could not load full document.")


def show(result: dict[str, Any], token: str) -> None:
    status_text = str(result.get("status") or "unknown")
    status_label = _escape_markdown(status_text.replace("_", " ").capitalize())
    st.subheader(f"{SIGNS.get(status_text, '⚠️')} {status_label}")
    st.text(str(result.get("answer") or ""))
    metric = result.get("metric")
    if isinstance(metric, dict):
        with st.expander("The SQL behind this number"):
            st.code(str(metric.get("sql") or ""), language="sql")
            st.json(metric.get("request") or {})
    sources = result.get("sources")
    if isinstance(sources, list):
        show_sources(sources, token)
    latency = result.get("latency_ms")
    latency_dict = latency if isinstance(latency, dict) else {}
    total_ms = latency_dict.get("total")
    time_text = f"{total_ms / 1000:.1f} s" if isinstance(total_ms, int | float) else "n/a"
    cost = result.get("cost_usd")
    cost_text = f"${cost:.4f}" if isinstance(cost, int | float) else "n/a"
    columns = st.columns(3)
    columns[0].metric("Time", time_text)
    columns[1].metric("Cost", cost_text)
    columns[2].metric("Answered by", str(result.get("model") or "unknown"))
    with st.expander("Time for each step, in milliseconds"):
        st.json(latency_dict)


def main() -> None:
    st.set_page_config(page_title="Answers you can audit", page_icon="🔎")
    st.title("Answers you can audit")
    st.caption("Numbers come from SQL. Explanations come from documents. Without a source there is no answer.")
    person = st.sidebar.selectbox("You are", DEMO_USERS)
    token = DEMO_USERS.get(person, "")
    st.sidebar.caption("Your role decides which documents and metrics the system can see.")
    example = st.pills("Examples", EXAMPLES)
    with st.form("ask"):
        question = st.text_input("Your question", value=example or "", max_chars=500)
        asked = st.form_submit_button("Ask", type="primary")
    if asked and question.strip():
        with st.spinner("Looking it up"):
            response = call("POST", "/v1/ask", token, json={"question": question})
        if response is None:
            return
        if response.is_success:
            try:
                payload = response.json()
            except ValueError:
                st.warning(f"HTTP {response.status_code}")
                return
            if isinstance(payload, dict):
                show(payload, token)
            else:
                st.warning(f"HTTP {response.status_code}")
        else:
            st.warning(problem(response))


main()
