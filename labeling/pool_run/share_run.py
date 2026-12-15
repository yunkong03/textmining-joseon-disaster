"""Label one chunk of the disaster pool with the Claude Code CLI, same condition as method D test run.

Usage (from the repo root, Claude Code installed and logged in):
  python3 share_run.py chunk_B.csv            # optional: --workers 8
Writes chunk_B.jsonl next to the chunk file. Re-running resumes (finished articles are skipped).
Needs only: out/corpus/sillok_kda_clean.csv.gz (in the repo) and system.txt (shipped with this file).
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL = "claude-opus-5-5"
TIMEOUT_SEC = 300


def cli_path(path: Path) -> str:
    """Inside WSL the reachable claude is often the Windows build, which needs a Windows path."""
    if shutil.which("wslpath"):
        return subprocess.run(["wslpath", "-w", str(path)], capture_output=True, text=True, check=True).stdout.strip()
    return str(path)


def call(system_file: str, message: str) -> tuple[str, dict]:
    cmd = ["claude", "-p", "--system-prompt-file", system_file, "--tools", "", "--setting-sources", "",
           "--strict-mcp-config", "--no-session-persistence", "--model", MODEL, "--output-format", "json"]
    # cwd = temp dir: a Windows claude started inside a WSL folder reads it over the network share (~4x slower)
    proc = subprocess.run(cmd, input=message.encode("utf-8"), capture_output=True, timeout=TIMEOUT_SEC,
                          shell=sys.platform == "win32", cwd=tempfile.gettempdir())
    out = json.loads(proc.stdout.decode("utf-8"))
    if out.get("is_error"):
        raise RuntimeError(f"claude -p error: {str(out.get('result'))[:200]}")
    return out.get("result", ""), {"cost_usd": out.get("total_cost_usd"), "usage": out.get("usage")}


def parse(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    label = json.loads(text[start:end + 1])
    if label.get("article_kind") not in {"O", "D", "R", "X"}:
        raise ValueError(f"bad article_kind {label.get('article_kind')}")
    return label


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("chunk")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--corpus", default="out/corpus/sillok_kda_clean.csv.gz")
    args = ap.parse_args()

    chunk = Path(args.chunk).resolve()
    out_path = chunk.with_suffix(".jsonl")
    system_file = cli_path(HERE / "system.txt")
    ids = pd.read_csv(chunk, dtype=str).article_id.tolist()
    corpus = pd.read_csv(args.corpus, usecols=["article_id", "title", "body_clean"]).set_index("article_id")
    done = set()
    if out_path.exists():
        done = {json.loads(l)["article_id"] for l in out_path.read_text(encoding="utf-8").splitlines() if '"error": ""' in l}
    todo = [a for a in ids if a not in done]
    print(f"{chunk.name}: {len(ids)} articles, {len(done)} done, {len(todo)} to go", flush=True)
    lock = threading.Lock()

    def one(aid: str) -> str:
        row = corpus.loc[aid]
        message = f"[표제] {row['title']}\n[본문] {row['body_clean']}"
        started = time.time()
        try:
            text, meta = call(system_file, message)
            label, error = parse(text), ""
        except Exception as exc:  # recorded and retried on the next run
            text, meta, label, error = locals().get("text", ""), {}, None, f"{type(exc).__name__}: {exc}"
        rec = {"article_id": aid, "label": label, "error": error, "raw": text, "model": MODEL,
               "time": datetime.now().isoformat(timespec="seconds"), "seconds": round(time.time() - started, 1), **meta}
        with lock, out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return error

    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, a) for a in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            failed += bool(fut.result())
            if n % 50 == 0 or n == len(futures):
                print(f"  {datetime.now():%H:%M} {n}/{len(futures)} errors {failed}", flush=True)
    print(f"wrote {out_path}. Errors are retried if you run the same command again.")


if __name__ == "__main__":
    main()
