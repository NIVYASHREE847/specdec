"""StudyLocal without a model: course search, arithmetic check, prompts, queue, privacy and failures."""
import asyncio
import json
import logging
import time

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from tests.test_demo import live_server
from tutor import app as tutor
from tutor.arithmetic import check
from tutor.course import Index, load

live = pytest.importorskip("contextlib").contextmanager(getattr(live_server, "__wrapped__", live_server))


@pytest.mark.parametrize("question, title", [
    ("Solve the linear equation 4x + 7 = 31", "Linear equations"), ("What is 20% of 350?", "Percentages"),
    ("A shop sells pens at 3 for 2 rupees. How much do 18 pens cost?", "Ratio and unit price"),
    ("A train covers 120 km in 2 hours. What is its speed?", "Speed, distance and time"),
    ("why does my for loop stop early", "Loops in Python"), ("check if a string is a palindrome", "Strings in Python"),
    ("Who won the cricket world cup?", None), ("Tell me about photosynthesis in plants", None), ("???", None)])
def test_course_page(question, title):
    s = Index(load()).find(question)
    assert (s and s.title) == title


@pytest.mark.parametrize("text, checked, wrong", [
    ("18 / 3 = 6, then 6 * 2 = 12", 2, []), ("3 × 4 = 13", 1, ["12"]), ("10 / 4 = 2", 1, ["2.5"]), ("100 / 3 = 33.33", 1, []),
    ("1,200 + 300 = 1,500", 1, []), ("(4 + 2) * 3 = 18", 1, []), ("2x + 3 = 7", 0, []), ("x + 2 * 3 = 9", 0, []), ("5 - 2 = 3x", 0, []),
    ("5 + 5 = 10 + 2", 0, []), ("2^3 + 1 = 9", 0, []), ("4 / 0 = 0", 0, []), ("no sums", 0, []),
    ("1. 20 - 5 = 15", 1, []), ("1) 20 - 5 = 16", 1, ["15"]), ("x - 2 * 3 = 9", 0, []), ("so -3 + 5 = 2", 1, []), ("(4 + 2 = 6)", 1, []),
    ("= 15, 3 + 4 = 8", 1, ["7"]), ("5 + 5 = 10 + 2 = 12", 0, []), ("a2 + 3 = 5", 0, []), ("2 ^ 3 + 1 = 9", 0, []),
    ("9" * 90 + " * " + "9" * 90 + " / 0.1 = 1", 1, ["1e+181"])])
def test_arithmetic(text, checked, wrong):
    r = check(text)
    assert r["checked"] == checked and [w["expected"] for w in r["wrong"]] == wrong


@pytest.mark.parametrize("text", ["1 + " * 3000 + "1", "1  +  1  " * 3000, "( " * 5000 + "1", "1 )" * 5000, "- " * 5000 + "1 =", "1 + " * 3000 + "1 = 2",
                                  "1 + 1 = " * 1000, "9" * 5000 + " =", "x " * 5000 + "1"])
def test_strange_text_cannot_hang_the_checker(text):
    start = time.perf_counter()
    check(text)
    assert time.perf_counter() - start < 1


def test_queue_limit_holds_for_simultaneous_requests(monkeypatch):
    monkeypatch.setattr(tutor, "MAX_WAITING", 2)
    b = Backend(delay=0.3)

    async def many(url):
        async with httpx.AsyncClient(timeout=20, trust_env=False) as c:
            return await asyncio.gather(*(c.post(url + "/api/ask", json={"question": f"loop {i}"}) for i in range(10)))
    with live(b.app) as backend, live(tutor.create_app()) as url:
        monkeypatch.setenv("TUTOR_BACKEND", backend)
        replies = asyncio.run(many(url))
    refused = [r for r in replies if r.status_code == 503 or events(r.text)[-1].get("kind") == "Full"]
    assert len(b.seen) == 10 - len(refused) and 2 <= len(b.seen) <= 3 and b.most == 1


def test_the_course_pages_pass_their_own_check():
    for s in load():
        assert not check(s.text)["wrong"], s.title


class Backend:
    """A fake model server that records requests and how many run at once."""

    def __init__(self, pieces=("6 * 2", " = 13"), delay=0.0, broken=False):
        self.app, self.seen, self.running, self.most = FastAPI(), [], 0, 0

        @self.app.post("/v1/chat/completions")
        async def chat(request: Request):
            self.seen.append(await request.json())

            async def stream():
                self.running += 1
                self.most = max(self.most, self.running)
                try:
                    for p in pieces:
                        await asyncio.sleep(delay)
                        yield "data: " + json.dumps({"choices": [{"delta": {"content": p}}]}) + "\n\n"
                    if not broken:
                        yield "data: " + json.dumps({"choices": [], "usage": {"completion_tokens": len(pieces)}}) + "\n\ndata: [DONE]\n\n"
                finally:
                    self.running -= 1
            return StreamingResponse(stream(), media_type="text/event-stream")


def events(text):
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


def post(url, **body):
    return httpx.post(url + "/api/ask", json={"question": "Solve the linear equation 3x + 5 = 20", **body}, timeout=20, trust_env=False)


def test_answer_source_and_wrong_sum(monkeypatch):
    b = Backend()
    with live(b.app) as backend, live(tutor.create_app()) as url:
        monkeypatch.setenv("TUTOR_BACKEND", backend)
        ev = events(post(url, mode="steps", history=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]).text)
    assert [e["type"] for e in ev] == ["source", "text", "text", "done"]
    assert ev[0]["title"] == "Linear equations"
    assert ev[-1]["arithmetic"] == {"checked": 1, "wrong": [{"sum": "6 * 2 = 13", "expected": "12"}]}
    sent = b.seen[0]
    assert [m["role"] for m in sent["messages"]] == ["system", "user", "assistant", "user"]
    assert "numbered steps" in sent["messages"][0]["content"] and "Do the same operation" in sent["messages"][0]["content"]
    assert sent["temperature"] == 0 and sent["ignore_eos"] is False


def test_hint_must_not_ask_for_the_answer():
    m = tutor.build_messages(tutor.Question(question="2 + 2?"), None)
    assert "Do not give the final answer" in m[0]["content"] and "Course page" not in m[0]["content"]


def test_students_wait_in_a_queue(monkeypatch):
    b = Backend(delay=0.3)

    async def three(url):
        async with httpx.AsyncClient(timeout=20, trust_env=False) as c:
            return await asyncio.gather(*(c.post(url + "/api/ask", json={"question": f"loop {i}"}) for i in range(3)))
    with live(b.app) as backend, live(tutor.create_app()) as url:
        monkeypatch.setenv("TUTOR_BACKEND", backend)
        all_events = [events(r.text) for r in asyncio.run(three(url))]
    assert b.most == 1 and all(e[-1]["type"] == "done" for e in all_events)
    assert sorted(max([x["ahead"] for x in e if x["type"] == "queue"], default=0) for e in all_events) == [0, 1, 2]


def test_a_student_who_leaves_frees_the_engine(monkeypatch):
    b = Backend(pieces=["x"] * 100, delay=0.05)
    with live(b.app) as backend, live(tutor.create_app()) as url:
        monkeypatch.setenv("TUTOR_BACKEND", backend)
        with httpx.stream("POST", url + "/api/ask", json={"question": "first"}, timeout=20, trust_env=False) as r:
            for line in r.iter_lines():
                if '"text"' in line and '"type": "text"' in line:
                    break
        with httpx.stream("POST", url + "/api/ask", json={"question": "second"}, timeout=3, trust_env=False) as r:
            assert any('"type": "text"' in line for line in r.iter_lines())


@pytest.mark.parametrize("broken", [True, False])
def test_failures_are_shown_and_do_not_block_the_next(monkeypatch, broken):
    b = Backend(broken=True)
    with live(b.app) as backend, live(tutor.create_app()) as url:
        monkeypatch.setenv("TUTOR_BACKEND", backend if broken else "http://127.0.0.1:9")
        for _ in range(2):
            last = events(post(url).text)[-1]
            assert last["type"] == "error" and "3x" not in json.dumps(last)


def test_access_code_and_limits(monkeypatch):
    b = Backend()
    with live(b.app) as backend, live(tutor.create_app()) as url:
        monkeypatch.setenv("TUTOR_BACKEND", backend)
        monkeypatch.setenv("TUTOR_CODE", "maths é")
        assert post(url).status_code == 401
        ok = httpx.post(url + "/api/ask", json={"question": "loop"}, headers={"X-Tutor-Code": "maths%20%C3%A9"}, timeout=20, trust_env=False)
        assert ok.status_code == 200
        monkeypatch.delenv("TUTOR_CODE")
        for bad in ({"question": " "}, {"question": "x" * 2001}, {"mode": "cheat"}, {"history": [{"role": "system", "content": "x"}]}):
            assert post(url, **bad).status_code == 422
    assert len(b.seen) == 1


def test_questions_are_not_logged(monkeypatch, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    b = Backend()
    with live(b.app) as backend, live(tutor.create_app()) as url:
        monkeypatch.setenv("TUTOR_BACKEND", backend)
        post(url, question="secretword loop")
    out = capfd.readouterr()
    assert "secretword" not in caplog.text + out.out + out.err


def test_page_uses_text_only():
    html = (tutor.Path(tutor.__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
    assert "innerHTML" not in html and "insertAdjacentHTML" not in html and "http://" not in html and "https://" not in html
    assert "localStorage" not in html and "AI-written" in html
