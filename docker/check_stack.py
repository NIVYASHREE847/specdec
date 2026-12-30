"""Check a running Compose stack: page, race, Prometheus, and the Grafana dashboard's own queries.

    GRAFANA_ADMIN_PASSWORD=... python docker/check_stack.py      # standard library only
"""
import base64
import json
import os
import time
import urllib.request
from pathlib import Path

AUTH = "Basic " + base64.b64encode(f"admin:{os.environ['GRAFANA_ADMIN_PASSWORD']}".encode()).decode()


def call(url, body=None, auth=False):
    headers = {"Content-Type": "application/json", **({"Authorization": AUTH} if auth else {})}
    data = json.dumps(body).encode() if body is not None else None
    with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=60) as r:
        return r.read().decode()


def wait(name, check, seconds=120):
    end = time.time() + seconds
    while True:
        try:
            result = check()
            if result:
                print(f"ok: {name}", flush=True)
                return result
            error = "empty result"
        except Exception as e:  # reported below if it never succeeds
            error = repr(e)
        if time.time() > end:
            raise SystemExit(f"FAILED: {name}: {error}")
        time.sleep(3)


def main():
    wait("demo page", lambda: "<html" in call("http://127.0.0.1:8080/").lower())
    wait("gateway health", lambda: call("http://127.0.0.1:8080/health"))
    for _ in range(3):
        events = [json.loads(line[5:]) for line in call("http://127.0.0.1:8080/api/race", {"prompt": "hi", "max_tokens": 100}).splitlines()
                  if line.startswith("data:") and line[5:].strip() != "[DONE]"]
        sides = {e["side"] for e in events if e["type"] == "stats"}
        if sides != {"baseline", "optimized"} or any(e["type"] == "error" for e in events):
            raise SystemExit(f"FAILED: race, finished sides {sides}")
        time.sleep(6)  # let Prometheus scrape between races
    print("ok: 3 races")
    wait("Grafana health", lambda: json.loads(call("http://127.0.0.1:3000/api/health"))["database"] == "ok")
    dashboard = wait("Grafana dashboard", lambda: json.loads(call("http://127.0.0.1:3000/api/dashboards/uid/specdec-demo", auth=True)))
    local = json.loads((Path(__file__).parent / "grafana/dashboards/demo.json").read_text(encoding="utf-8"))
    if dashboard["dashboard"]["title"] != local["title"]:
        raise SystemExit("FAILED: wrong dashboard")

    def values(expr):
        body = {"from": "now-5m", "to": "now", "queries": [{"refId": "A", "expr": expr, "instant": True,
                "datasource": {"type": "prometheus", "uid": "prometheus"}}]}
        frames = json.loads(call("http://127.0.0.1:3000/api/ds/query", body, auth=True))["results"]["A"].get("frames", [])
        return [(f["schema"]["fields"][-1].get("labels"), f["data"]["values"][-1]) for f in frames if f["data"]["values"]]

    for panel in local["panels"]:
        for target in panel.get("targets", []):
            if "draft" in target["expr"]:
                print(f"not checked (the fake servers report no drafts): {panel['title']}")
                continue
            print(wait(f"panel {panel['title']}", lambda: len(v := values(target["expr"])) == 2 and v))


if __name__ == "__main__":
    main()
