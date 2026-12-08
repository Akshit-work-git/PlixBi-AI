"""One-command PlixBi launcher.

Serves the workspace and a real PyTorch model when trained artifacts exist.
Without artifacts, the browser starts PlixBi Local through WebLLM; the
HTTP API stays explicitly unavailable instead of returning canned answers.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
from pathlib import Path
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time
import uuid
import webbrowser
import re
from collections import Counter
from html import unescape
from urllib.parse import parse_qs, quote_plus, urlparse
from urllib.request import Request, urlopen
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"


def _clean_html(value: str) -> str:
    value = re.sub(r"<[^>]+>", " ", value or "")
    return re.sub(r"\s+", " ", unescape(value)).strip()


_SEARCH_STOPWORDS = {
    "a", "an", "and", "are", "best", "current", "for", "from", "hai",
    "in", "is", "ka", "ke", "ki", "kon", "kaun", "latest", "of", "on",
    "right", "sabse", "sbse", "the", "to", "today", "who",
}


def _search_terms(value: str) -> list[str]:
    return [
        token for token in re.findall(r"[a-z0-9]{2,}", value.lower())
        if token not in _SEARCH_STOPWORDS
    ]


def _rank_search_results(query: str, results: list[dict], limit: int) -> list[dict]:
    """Remove off-topic RSS matches and put primary/reputable sources first."""
    wanted = Counter(_search_terms(query))
    trusted = (
        ".gov", ".edu", "wikipedia.org", "reuters.com", "apnews.com",
        "bbc.", "formula1.com", "fia.com", "who.int", "un.org",
    )
    ranked, seen = [], set()
    for result in results:
        url = result.get("url", "").strip()
        key = re.sub(r"[#?].*$", "", url).rstrip("/").lower()
        if not key or key in seen:
            continue
        seen.add(key)
        title_terms = Counter(_search_terms(result.get("title", "")))
        body_terms = Counter(_search_terms(result.get("snippet", "")))
        title_overlap = sum(min(count, title_terms[term]) for term, count in wanted.items())
        body_overlap = sum(min(count, body_terms[term]) for term, count in wanted.items())
        score = title_overlap * 4 + body_overlap
        if any(domain in url.lower() for domain in trusted):
            score += 2
        if wanted and score <= 0:
            continue
        ranked.append((score, result))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [result for _, result in ranked[:limit]]


def _google_search(query: str, limit: int) -> list[dict]:
    """Use Google Custom Search when configured, then a public Google result page.

    Set GOOGLE_SEARCH_API_KEY and GOOGLE_SEARCH_CX for the stable official API.
    The HTML path keeps a zero-setup local demo useful but can be rate-limited by
    Google, so callers always retain the independent Bing/DDG fallbacks below.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131 Safari/537.36",
        "Accept-Language": "en-IN,en;q=0.9",
    }
    api_key, cx = os.getenv("GOOGLE_SEARCH_API_KEY"), os.getenv("GOOGLE_SEARCH_CX")
    if api_key and cx:
        url = (
            "https://www.googleapis.com/customsearch/v1?key=" + quote_plus(api_key)
            + "&cx=" + quote_plus(cx) + "&num=" + str(min(10, max(1, limit * 2)))
            + "&q=" + quote_plus(query)
        )
        try:
            with urlopen(Request(url, headers={**headers, "Accept": "application/json"}), timeout=9) as response:
                data = json.loads(response.read().decode("utf-8", "replace"))
            results = [
                {"title": item.get("title", ""), "url": item.get("link", ""), "snippet": item.get("snippet", ""), "engine": "Google"}
                for item in data.get("items", [])
            ]
            ranked = _rank_search_results(query, results, limit)
            if ranked:
                return ranked
        except Exception as exc:
            print("Google Custom Search failed:", repr(exc))

    try:
        url = f"https://www.google.com/search?hl=en&num={min(10, max(5, limit * 2))}&q={quote_plus(query)}"
        with urlopen(Request(url, headers=headers), timeout=9) as response:
            page = response.read().decode("utf-8", "replace")
        results = []
        pattern = re.compile(r'<a[^>]+href="(https?://[^"#]+)"[^>]*>[\s\S]*?<h3[^>]*>([\s\S]*?)</h3>', re.I)
        matches = list(pattern.finditer(page))
        for index, match in enumerate(matches):
            link = unescape(match.group(1)).split("&amp;", 1)[0]
            if any(host in link.lower() for host in ("google.com/", "googleusercontent.com/", "gstatic.com/")):
                continue
            title = _clean_html(match.group(2))
            end = matches[index + 1].start() if index + 1 < len(matches) else min(len(page), match.end() + 1800)
            snippet = _clean_html(page[match.end():min(end, match.end() + 1800)])[:520]
            if title and link:
                results.append({"title": title, "url": link, "snippet": snippet or title, "engine": "Google"})
        ranked = _rank_search_results(query, results, limit)
        if ranked:
            return ranked
    except Exception as exc:
        print("Google web search failed:", repr(exc))
    return []


def search_web(query: str, limit: int = 5) -> list[dict]:
    """Fetch current public-web result snippets without an API key.

    Bing's RSS representation is deliberately used instead of scraping its
    visual page. If it is unavailable, DuckDuckGo's JSON instant-answer feed
    supplies a smaller fallback result set.
    """
    query = re.sub(r"\s+", " ", query).strip()[:500]
    if not query:
        return []
    google_results = _google_search(query, limit)
    if google_results:
        return google_results
    headers = {"User-Agent": "Mozilla/5.0 PlixBi/1.0", "Accept": "application/rss+xml, application/xml, application/json"}
    try:
        request = Request(f"https://www.bing.com/search?format=rss&q={quote_plus(query)}", headers=headers)
        with urlopen(request, timeout=8) as response:
            root = ElementTree.fromstring(response.read())
        results = []
        for item in root.findall("./channel/item"):
            title = _clean_html(item.findtext("title", "")); link = (item.findtext("link", "") or "").strip(); snippet = _clean_html(item.findtext("description", ""))
            if title and link and link.startswith(("http://", "https://")):
                results.append({"title": title, "url": link, "snippet": snippet})
            if len(results) >= max(limit * 3, 12):
                break
        if results:
            return _rank_search_results(query, results, limit)
    except Exception as exc:
        print("Bing RSS search failed:", repr(exc))
    try:
        request = Request(f"https://api.duckduckgo.com/?q={quote_plus(query)}&format=json&no_html=1&skip_disambig=1", headers=headers)
        with urlopen(request, timeout=8) as response:
            data = json.loads(response.read().decode("utf-8", "replace"))
        results = []
        if data.get("AbstractText") and data.get("AbstractURL"):
            results.append({"title": data.get("Heading") or query, "url": data["AbstractURL"], "snippet": data["AbstractText"]})
        for topic in data.get("RelatedTopics", []):
            if isinstance(topic, dict) and topic.get("Text") and topic.get("FirstURL"):
                results.append({"title": topic["Text"].split(" - ", 1)[0][:160], "url": topic["FirstURL"], "snippet": topic["Text"]})
            if len(results) >= limit:
                break
        return _rank_search_results(query, results, limit)
    except Exception as exc:
        print("DuckDuckGo search failed:", repr(exc)); return []


def current_f1_leader() -> dict | None:
    """Return the live championship leader from the maintained Ergast API."""
    url = "https://api.jolpi.ca/ergast/f1/current/driverstandings/1.json"
    try:
        request = Request(url, headers={"User-Agent": "Mozilla/5.0 PlixBi/1.0", "Accept": "application/json"})
        with urlopen(request, timeout=8) as response:
            data = json.loads(response.read().decode("utf-8", "replace"))
        table = data["MRData"]["StandingsTable"]
        item = table["StandingsLists"][0]["DriverStandings"][0]
        driver = item["Driver"]
        return {
            "name": f"{driver['givenName']} {driver['familyName']}",
            "position": int(item["position"]),
            "points": float(item["points"]),
            "wins": int(item["wins"]),
            "season": table["season"],
            "round": table.get("round"),
            "team": item.get("Constructors", [{}])[0].get("name", ""),
            "url": url,
        }
    except (KeyError, IndexError, TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
        print("F1 standings lookup failed:", repr(exc))
        return None


class UnavailableEngine:
    mode = "unavailable"
    label = "Browser model required"

    def stream(self, messages: list[dict]):
        raise RuntimeError("No trained checkpoint is connected. Open PlixBi chat to start PlixBi Local, or provide a checkpoint and tokenizer.")


class ModelEngine:
    mode = "model"
    label = "Scratch model"

    def __init__(self, config: str, checkpoint: str, tokenizer: str, adapter: str | None):
        from serve.inference import Generator
        self.generator = Generator(config, checkpoint, tokenizer, adapter=adapter)

    def stream(self, messages: list[dict]):
        return self.generator.stream_chat(messages, max_new_tokens=384)


def make_handler(engine):
    class PlixBiHandler(BaseHTTPRequestHandler):
        server_version = "PlixBi/1.0"

        def log_message(self, fmt, *args):
            print(f"[{self.log_date_time_string()}] {fmt % args}")

        def send_json(self, payload, status=HTTPStatus.OK):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status); self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.send_header("Access-Control-Allow-Origin", "*"); self.end_headers(); self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(HTTPStatus.NO_CONTENT); self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS"); self.send_header("Access-Control-Allow-Headers", "Content-Type"); self.end_headers()

        def do_GET(self):
            if self.path == "/health":
                return self.send_json({"status": "ok", "brand": "PlixBi", "mode": engine.mode, "engine": engine.label})
            parsed = urlparse(self.path)
            if parsed.path == "/v1/search":
                query = parse_qs(parsed.query).get("q", [""])[0].strip()
                if not query:
                    return self.send_json({"detail": "q is required"}, HTTPStatus.UNPROCESSABLE_ENTITY)
                return self.send_json({"query": query, "results": search_web(query)})
            if parsed.path == "/v1/sports/f1/leader":
                leader = current_f1_leader()
                if not leader:
                    return self.send_json({"detail": "Current F1 standings are unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)
                return self.send_json(leader)
            path = "/index.html" if self.path in ("/", "") else self.path.split("?", 1)[0]
            candidate = (STATIC / path.lstrip("/")).resolve()
            if STATIC.resolve() not in candidate.parents or not candidate.is_file():
                return self.send_error(HTTPStatus.NOT_FOUND)
            data = candidate.read_bytes(); content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK); self.send_header("Content-Type", content_type); self.send_header("Content-Length", str(len(data))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(data)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.send_error(HTTPStatus.NOT_FOUND)
            if engine.mode != "model":
                return self.send_json({"detail": "No trained checkpoint is connected. Open PlixBi chat to start PlixBi Local, or start PlixBi with model artifacts."}, HTTPStatus.SERVICE_UNAVAILABLE)
            try:
                length = int(self.headers.get("Content-Length", "0")); request = json.loads(self.rfile.read(length) or b"{}")
                messages = request.get("messages")
                if not isinstance(messages, list) or not messages:
                    return self.send_json({"detail": "messages must be a non-empty list"}, HTTPStatus.UNPROCESSABLE_ENTITY)
                request_id = "chatcmpl-" + uuid.uuid4().hex
                if request.get("stream", False):
                    self.send_response(HTTPStatus.OK); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache"); self.send_header("Connection", "close"); self.send_header("Access-Control-Allow-Origin", "*"); self.end_headers()
                    start = {"id": request_id, "object": "chat.completion.chunk", "created": int(time.time()), "model": "plixbi", "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
                    self.wfile.write(("data: " + json.dumps(start) + "\n\n").encode()); self.wfile.flush()
                    for piece in engine.stream(messages):
                        chunk = {"id": request_id, "object": "chat.completion.chunk", "created": int(time.time()), "model": "plixbi", "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                        self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode()); self.wfile.flush()
                    end = {"id": request_id, "object": "chat.completion.chunk", "created": int(time.time()), "model": "plixbi", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                    self.wfile.write(("data: " + json.dumps(end) + "\n\ndata: [DONE]\n\n").encode()); self.wfile.flush(); self.close_connection = True
                else:
                    text = "".join(engine.stream(messages))
                    self.send_json({"id": request_id, "object": "chat.completion", "created": int(time.time()), "model": "plixbi", "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]})
            except Exception as exc:
                print("request error:", repr(exc))
                if not self.wfile.closed:
                    try: self.send_json({"detail": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                    except Exception: pass

    return PlixBiHandler


def main():
    p = argparse.ArgumentParser(description="Launch the PlixBi UI and backend together")
    p.add_argument("--config", default="configs/model_25m.yaml"); p.add_argument("--checkpoint", default="artifacts/dpo/model.pt")
    p.add_argument("--tokenizer", default="artifacts/tokenizer.json"); p.add_argument("--adapter"); p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8000)
    p.add_argument("--require-model", action="store_true", help="fail when trained model artifacts are absent"); p.add_argument("--no-browser", action="store_true")
    args = p.parse_args(); checkpoint, tokenizer = Path(args.checkpoint), Path(args.tokenizer)
    if checkpoint.is_file() and tokenizer.is_file():
        print("Loading PlixBi model…"); engine = ModelEngine(args.config, str(checkpoint), str(tokenizer), args.adapter)
    elif args.require_model:
        raise SystemExit(f"Model artifacts missing. Expected {checkpoint} and {tokenizer}")
    else:
        engine = UnavailableEngine(); print("No trained checkpoint/tokenizer found. PlixBi Local starts automatically in the browser; canned API responses are disabled.")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine)); url = f"http://{args.host}:{args.port}/"

    def open_browser():
        try:
            if os.name == "nt": os.startfile(url)
            else: webbrowser.open(url)
        except OSError as exc:
            print(f"Could not open the browser automatically: {exc}\nOpen this URL manually: {url}")

    if not args.no_browser:
        threading.Timer(1.0, open_browser).start()
    print(f"PlixBi is ready at {url}  [{engine.mode.upper()}]")
    print("Keep this window open. Press Ctrl+C here to stop PlixBi.")
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt: print("\nPlixBi stopped.")
    finally: server.server_close()


if __name__ == "__main__": main()


