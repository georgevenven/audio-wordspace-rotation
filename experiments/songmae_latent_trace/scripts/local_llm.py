"""Run the same payloads and prompts through a local open-weights LLM (Ollama, on this machine).

The local model is called directly, not through opencode: the attached JSON is pasted after the prompt.
Nothing leaves the machine and there is no usage limit.

  python local_llm.py <queue> [think]
  queue: bench | esc10 | esc50 | enc | diar | phone | music | all
Answers are written next to the DeepSeek ones as raw_gemma.txt (or raw_gemma_think.txt); the benchmark
windows go to llm_axis/local__gemma4-26b[-think]/ so llm_axis.py eval lists them.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vocab import parse_json, parse_units

OLLAMA = "http://localhost:11434/api/chat"
MODEL = "gemma4:26b-a4b-it-q4_K_M"


def context_for(prompt, think):
    """Two fixed context sizes (switching size reloads the model). About 0.82 tokens per character here."""
    need = int(len(prompt) * 0.9) + (30000 if think else 6000)
    return 40000 if need <= 40000 else (72000 if need <= 72000 else 110000)


def chat(prompt, think, temperature):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "stream": False, "think": think,
            "options": {"num_ctx": context_for(prompt, think), "temperature": temperature, "num_predict": 28000 if think else 6000}}
    req = urllib.request.Request(OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=2400))
    return r["message"].get("content", ""), dict(prompt_tokens=r.get("prompt_eval_count"), output_tokens=r.get("eval_count"),
                                                thinking_chars=len(r["message"].get("thinking") or ""), num_ctx=body["options"]["num_ctx"])


def valid_units(path):
    d = parse_json(path)
    return bool(d and isinstance(d.get("units"), list) and d["units"])


def valid_labels(path):
    d = parse_json(path)
    return bool(d and isinstance(d.get("labels"), dict) and d["labels"])


def jobs(queue, suffix):
    """(payload file, prompt file, answer file, validator)"""
    out = []
    if queue in ("bench", "all"):
        from llm_axis import BASE, MULTI, windows
        for d in windows():
            out.append((d / "spans.json", d / "prompt.txt", BASE / f"local__gemma4-26b{suffix.replace('_', '-')}" / ("__".join(d.relative_to(MULTI).parts) + ".txt"), valid_units))
    for q in ("esc10", "esc50"):
        if queue in (q, "all"):
            for c in sorted((HERE / "esc" / "episodes").glob(f"{q}_*/*/episode.json")):
                out.append((c, c.parent / "prompt.txt", c.parent / f"raw_gemma{suffix}.txt", valid_labels))
    if queue in ("seg", "all"):
        for c in sorted((HERE / "seg_llm").glob("*/spans.json")):
            out.append((c, c.parent / "prompt.txt", c.parent / f"raw_gemma{suffix}.txt", valid_units))
    if queue in ("enc", "all"):
        for c in sorted((HERE / "enc_axis").glob("*/*/spans.json")):
            out.append((c, c.parent / "prompt.txt", c.parent / f"raw_gemma{suffix}.txt", valid_units))
    for q in ("diar", "phone", "music"):
        if queue in (q, "all"):
            for c in sorted((HERE / "tasks" / q).glob("**/spans.json")):
                out.append((c, c.parent / "prompt.txt", c.parent / f"raw_gemma{suffix}.txt", valid_units))
    return out


def main(queue, think):
    suffix = "_think" if think else ""
    todo = [j for j in jobs(queue, suffix) if not j[3](j[2])]
    # small-context jobs first, so the model is reloaded at most twice
    todo.sort(key=lambda j: context_for(j[1].read_text() + j[0].read_text(), think))
    print(f"{queue}{suffix}: {len(todo)} calls", flush=True)
    for i, (payload, prompt, out, valid) in enumerate(todo, 1):
        out.parent.mkdir(parents=True, exist_ok=True)
        text = prompt.read_text() + f"\n\nContents of the attached {payload.name}:\n" + payload.read_text()
        ok, meta, t0 = False, {}, time.time()
        for temperature in (0.2, 0.6):
            try:
                content, meta = chat(text, think, temperature)
            except Exception as exc:
                content, meta = "", {"error": repr(exc)[:200]}
            out.write_text(content)
            if valid(out):
                ok = True
                break
        with open(out.parent / "times.jsonl", "a") as f:
            f.write(json.dumps({"window": out.stem, "ok": ok, "seconds": round(time.time() - t0, 1), **meta}) + "\n")
        print(f"{i}/{len(todo)} {out.parent.name}/{out.name} ok={ok} {time.time() - t0:.0f}s {meta}", flush=True)
    print("LOCAL_DONE", queue, suffix, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], len(sys.argv) > 2 and sys.argv[2] == "think")
