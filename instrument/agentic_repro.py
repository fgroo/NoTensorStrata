#!/usr/bin/env python3
"""agentic_repro.py - multi-turn agent-shape repro for the IQ3_XXS collapse family.

Simulates the failing shape: an agent session that starts coherent and accumulates
context across many turns with real generation each turn.  Scores every assistant
message offline for the collapse signatures seen in production:

  dot_run      - the tail dissolves into '.' lines / one-char runs
  repeated_line- one stripped line dominates the last 600 chars (>= 8x)
  empty        - no content at all

Usage:
  python3 agentic_repro.py --url http://localhost:23420 --model swift-1.5-strata-vision \
      --out /tmp/agentic-repro/iq3xxs --sessions 6 --turns 6 --max-tokens 800
"""
import argparse, json, os, time, urllib.error, urllib.request
from collections import Counter

TASK = ("Build a web-based Mario Kart-style racing game in ~/junk-coding/try-mario-kart: "
        "a self-contained web app (HTML/CSS/JS, no external assets) with pseudo-3D mode-7 style "
        "rendering, a course, items (shells, bananas, boost), 3 AI opponents, item boxes, and a "
        "lap/time HUD, runnable locally in the browser.")
CONTINUATIONS = [
    "Continue with the next file.",
    "Now write the mode-7 renderer.",
    "Add the item system: boxes, shells, bananas, boost.",
    "Now the AI opponents with rubber-banding.",
    "Add the HUD: lap counter, timer, minimap.",
    "There is a collision bug when two karts overlap - fix it.",
    "Add procedural audio: engine hum and item pickup blips.",
    "Optimize the per-pixel loop to hold 60fps.",
    "Add drift with boost charge.",
    "Write the README with controls.",
]


def score(text):
    s = {"dot_run": False, "repeated_line": False, "empty": not text.strip()}
    tail = text[-600:]
    compact = tail.replace("\n", "")
    if len(compact) >= 15 and len(set(compact[-15:])) <= 2:
        s["dot_run"] = True
    lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
    if lines and Counter(lines).most_common(1)[0][1] >= 8:
        s["repeated_line"] = True
    s["degenerate"] = s["dot_run"] or s["repeated_line"] or s["empty"]
    return s


def chat(url, model, messages, max_tokens):
    body = json.dumps({"model": model, "messages": messages, "max_tokens": max_tokens,
                       "temperature": 1.0, "top_p": 0.95, "top_k": 20}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    # the server is occasionally still in its post-request cleanup/cache-trim
    # window when the next session starts (author batch-8 response, section 3):
    # a 503 here is transient, not a failed turn.
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                d = json.loads(r.read())
            break
        except urllib.error.HTTPError as e:
            if e.code != 503 or attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    m = d["choices"][0]["message"]
    text = m.get("content") or ""
    for tc in (m.get("tool_calls") or []):
        fn = tc.get("function", {})
        text += "\n" + fn.get("name", "") + " " + (fn.get("arguments") or "")
    return text, (m.get("reasoning_content") or ""), d["choices"][0].get("finish_reason")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:23420")
    ap.add_argument("--model", default="swift-1.5-strata-vision")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sessions", type=int, default=6)
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=800)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summary = []
    for sess in range(a.sessions):
        msgs = [{"role": "system", "content": "You are a coding agent. Write real, complete files. Think briefly, then act."},
                {"role": "user", "content": TASK}]
        sess_score = {"session": sess, "turns": []}
        for t in range(a.turns):
            if t > 0:
                msgs.append({"role": "user", "content": CONTINUATIONS[(t - 1) % len(CONTINUATIONS)]})
            t0 = time.time()
            try:
                content, reasoning, finish = chat(a.url, a.model, msgs, a.max_tokens)
            except Exception as e:
                sess_score["turns"].append({"turn": t, "error": str(e)[:200]})
                break
            sc = score(content)
            sc.update({"turn": t, "chars": len(content), "think_chars": len(reasoning),
                       "finish": finish, "ctx_chars": sum(len(m["content"]) for m in msgs),
                       "secs": round(time.time() - t0, 1)})
            sess_score["turns"].append(sc)
            with open(os.path.join(a.out, f"s{sess}t{t}.txt"), "w") as f:
                f.write(content)
            msgs.append({"role": "assistant", "content": content})
        deg = sum(1 for x in sess_score["turns"] if x.get("degenerate"))
        sess_score["degenerate_turns"] = deg
        sess_score["last_ctx_chars"] = sess_score["turns"][-1].get("ctx_chars", 0) if sess_score["turns"] else 0
        summary.append(sess_score)
        print(json.dumps(sess_score), flush=True)
    tot = sum(s["degenerate_turns"] for s in summary)
    tt = sum(len(s["turns"]) for s in summary)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(f"TOTAL: {tot} degenerate of {tt} turns across {len(summary)} sessions")


if __name__ == "__main__":
    main()
