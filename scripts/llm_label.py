"""Label split articles with an LLM: train drafts for human review, and method D test predictions.

Each article is judged in a fresh call that sees only the guideline prompt (labeling/llm_prompt.md),
the optional few-shot examples (labeling/fewshot_examples.json) and that one article.

Backends:
  cli   Claude Code print mode (`claude -p`), billed to the user's Claude plan. Used for train drafts.
  baze  BAZE API gateway, Anthropic Messages format, key from $BAZE_API_KEY. Used for the reported D run.

Usage:
  python3 scripts/llm_label.py run --split train --backend cli --shots few
  python3 scripts/llm_label.py run --split test --backend baze --shots few --model claude-opus-5-5
  python3 scripts/llm_label.py export <run.jsonl>     # -> CSVs for review (train) or evaluate.py (test)
Output (resumable, one JSON line per article):
  train: labeling/annotations/llm_draft/<run>.jsonl
  test : methods/D_llm/runs/<run>.jsonl
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROMPT_DOC = ROOT / "labeling" / "llm_prompt.md"
FEWSHOT = ROOT / "labeling" / "fewshot_examples.json"
SPLIT = ROOT / "labeling" / "split.csv"
CORPUS = ROOT / "out" / "corpus" / "sillok_kda_clean.csv.gz"  # has both body (train labels) and body_clean (method D)
EPISODES = ROOT / "out" / "episodes.csv"
OUT_DIRS = {"train": ROOT / "labeling" / "annotations" / "llm_draft", "test": ROOT / "methods" / "D_llm" / "runs"}
PROMPT_VERSION = "v0.3"  # follows labeling/guideline.md
BAZE_BASE_URL = "https://api.baze.co/v1/gateway/claude"
CLI_TIMEOUT_SEC = 300
MAX_TOKENS = 8000
KINDS = {"O", "D", "R", "X"}
RESP_RE = re.compile(r"^R\d$")
DECISIONS = {"수용", "부분수용", "거부", "보류·회부", "왕발의", "불명"}


# ---------- prompt ----------

def code_block_after(doc: str, heading: str) -> str:
    part = doc.split(heading, 1)[1]
    return part.split("```", 2)[1].strip("\n")


def user_message(row: dict, episodes: pd.DataFrame, split: str) -> str:
    """Train labels see the event (only to flag a different cause in memo); method D sees what A-C see."""
    if split == "test":
        return f"[표제] {row['title']}\n[본문] {row['body_clean']}"
    ep = episodes.loc[row["episode_id"]]
    leap = "윤" if row["leap"] else ""
    return (f"[재해 사건] {row['episode_id']} / 유형: {ep['type']} / 기간: {ep['start']} ~ {ep['end']}\n"
            f"[기사] {row['article_id']} / 세종 {row['reign']}년 {leap}{row['month']}월 {row['day']}일\n"
            f"[표제] {row['title']}\n[본문] {row['body']}")


def system_prompt(shots: str, corpus: pd.DataFrame, episodes: pd.DataFrame, split: str) -> str:
    doc = PROMPT_DOC.read_text(encoding="utf-8")
    schema = code_block_after(doc, "## 출력 형식")
    if split == "test":  # article_id encodes the date, so method D never sees it
        schema = re.sub(r'\n\s*"article_id":[^\n]*', "", schema)
    parts = [code_block_after(doc, "## 시스템 프롬프트"),
             "출력 JSON 형식 (키 이름을 그대로 쓴다):\n" + schema,
             "R이 아니면 link_basis는 \"없음\", resp_types와 decisions는 빈 배열이다."]
    if shots == "few":
        parts.append("아래는 판정 예시다.")
        for ex in json.loads(FEWSHOT.read_text(encoding="utf-8")):
            row = {**corpus.loc[ex["article_id"]].to_dict(), "episode_id": ex["episode_id"]}
            msg = user_message(row, episodes, split)
            output = ex["output"]
            if split == "test":
                output = {k: v for k, v in output.items() if k != "article_id"}
                if output["memo"].startswith("사건과 다른 이유"):
                    output["memo"] = ""
            parts.append(f"<예시 {ex['example']}>\n{msg}\n\n정답:\n{json.dumps(output, ensure_ascii=False)}\n</예시>")
    return "\n\n".join(parts)


# ---------- parsing ----------

def parse_output(text: str, article_id: str) -> tuple[dict | None, str]:
    """Return (label, error). Never guess: anything off-schema becomes an error for a human to judge."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None, "no JSON object"
    try:
        label = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc}"
    if label.get("article_kind") not in KINDS:
        return None, f"bad article_kind {label.get('article_kind')!r}"
    if "article_id" in label and label["article_id"] != article_id:
        return None, f"article_id mismatch {label.get('article_id')!r}"
    codes = label.get("resp_types") or []
    if not all(isinstance(c, str) and RESP_RE.match(c) for c in codes):
        return None, f"bad resp_types {codes!r}"
    for d in label.get("decisions") or []:
        if d.get("king_decision") not in DECISIONS:
            return None, f"bad king_decision {d.get('king_decision')!r}"
    return label, ""


# ---------- backends ----------

def windows_path(path: Path) -> str:
    """The claude CLI reachable from WSL is the Windows build, so file arguments need Windows paths."""
    return subprocess.run(["wslpath", "-w", str(path)], capture_output=True, text=True, check=True).stdout.strip()


def call_cli(system_file: Path, message: str, model: str) -> tuple[str, dict]:
    cmd = ["claude", "-p", "--system-prompt-file", windows_path(system_file), "--tools", "",
           "--setting-sources", "", "--strict-mcp-config", "--no-session-persistence",
           "--model", model, "--output-format", "json"]
    proc = subprocess.run(cmd, input=message.encode("utf-8"), capture_output=True, timeout=CLI_TIMEOUT_SEC)
    out = json.loads(proc.stdout.decode("utf-8"))
    if out.get("is_error"):
        raise RuntimeError(f"claude -p error: {str(out.get('result'))[:200]}")
    return out.get("result", ""), {"cost_usd": out.get("total_cost_usd"), "usage": out.get("usage")}


def make_baze_client():
    import anthropic  # only needed for this backend

    key = os.environ.get("BAZE_API_KEY")
    if not key:
        raise SystemExit("BAZE_API_KEY is not set (add it to ~/.bashrc yourself; never paste it into chat)")
    return anthropic.Anthropic(base_url=BAZE_BASE_URL, auth_token=key)


def call_baze(client, system: str, message: str, model: str) -> tuple[str, dict]:
    resp = client.messages.create(
        model=model, max_tokens=MAX_TOKENS,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": message}],
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError("refusal")
    text = "".join(b.text for b in resp.content if b.type == "text")
    return text, {"usage": resp.usage.model_dump(), "stop_reason": resp.stop_reason}


# ---------- run ----------

def load_items(split: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    corpus = pd.read_csv(CORPUS).set_index("article_id", drop=False)
    episodes = pd.read_csv(EPISODES).set_index("episode_id")
    items = pd.read_csv(SPLIT)
    items = items[items["split"] == split]
    examples = {ex["article_id"] for ex in json.loads(FEWSHOT.read_text(encoding="utf-8"))}
    if examples & set(items["article_id"]):
        raise SystemExit(f"few-shot example inside the {split} split: {examples & set(items['article_id'])}")
    rows = corpus.loc[items["article_id"]].drop(columns="article_id").reset_index()
    rows["episode_id"] = items["episode_id"].values
    return rows, corpus, episodes


def run(args) -> None:
    rows, corpus, episodes = load_items(args.split)
    if args.limit:
        rows = rows.head(args.limit)
    name = f"{args.split}_{args.backend}_{args.model}_{args.shots}_{PROMPT_VERSION}"
    out_dir = OUT_DIRS[args.split]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path, system_path = out_dir / f"{name}.jsonl", out_dir / f"{name}.system.txt"
    system = system_prompt(args.shots, corpus, episodes, args.split)
    if system_path.exists() and system_path.read_text(encoding="utf-8") != system:
        raise SystemExit(f"prompt changed since {system_path.name} was written; start a new run name instead of mixing")
    system_path.write_text(system, encoding="utf-8")

    done = set()
    if out_path.exists():
        done = {json.loads(line)["article_id"] for line in out_path.read_text(encoding="utf-8").splitlines()
                if '"error": ""' in line}  # failed items are retried
    todo = [r for r in rows.to_dict("records") if r["article_id"] not in done]
    print(f"{name}: {len(rows)} articles, {len(done)} done, {len(todo)} to go", flush=True)

    client = make_baze_client() if args.backend == "baze" else None
    lock = threading.Lock()

    def one(row):
        msg = user_message(row, episodes, args.split)
        started = time.time()
        try:
            if args.backend == "cli":
                text, meta = call_cli(system_path, msg, args.model)
            else:
                text, meta = call_baze(client, system, msg, args.model)
            label, error = parse_output(text, row["article_id"])
        except Exception as exc:  # recorded per article and retried on the next run
            text, meta, label, error = "", {}, None, f"{type(exc).__name__}: {exc}"
        rec = {"article_id": row["article_id"], "episode_id": row["episode_id"], "label": label, "error": error,
               "raw": text, "model": args.model, "backend": args.backend, "shots": args.shots,
               "prompt_version": PROMPT_VERSION, "time": datetime.now().isoformat(timespec="seconds"),
               "seconds": round(time.time() - started, 1), **meta}
        with lock, out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return error

    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, r) for r in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            failed += bool(fut.result())
            if n % 10 == 0 or n == len(futures):
                print(f"  {n}/{len(futures)} (errors {failed})", flush=True)
    print(f"wrote {out_path}")


# ---------- export ----------

def latest_records(path: Path) -> list[dict]:
    recs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["article_id"] not in recs or not rec["error"]:
            recs[rec["article_id"]] = rec
    return list(recs.values())


def export(args) -> None:
    path = Path(args.run).resolve()
    recs = latest_records(path)
    errors = [r for r in recs if r["error"]]
    ok = [r for r in recs if not r["error"]]
    stem = path.with_suffix("")
    if path.parent == OUT_DIRS["test"].resolve():
        pred = pd.DataFrame([{"article_id": r["article_id"], "article_kind": r["label"]["article_kind"],
                              "resp_types": ";".join(r["label"].get("resp_types") or [])} for r in ok])
        out = path.parent.parent / "predictions_test.csv"
        pred.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"{len(pred)} predictions -> {out} ({len(errors)} parse errors are left out and count as missing)")
        return
    annot = f"llm:{recs[0]['model']}"
    arts = [{"article_id": r["article_id"], "episode_id": r["episode_id"], "annotator": annot,
             "article_kind": r["label"]["article_kind"] if r["label"] else "",
             "link_basis": (r["label"] or {}).get("link_basis", ""),
             "resp_types": ";".join((r["label"] or {}).get("resp_types") or []),
             "evidence": (r["label"] or {}).get("evidence", ""),
             "memo": f"PARSE_ERROR {r['error']}" if r["error"] else (r["label"] or {}).get("memo", "")}
            for r in recs]
    decs = [{"decision_id": f"{r['article_id']}-{i}", "article_id": r["article_id"], "episode_id": r["episode_id"],
             "annotator": annot, "resp_type": d.get("resp_type", ""), "proposer": d.get("proposer", ""),
             "proposer_detail": d.get("proposer_detail", ""), "king_decision": d.get("king_decision", ""),
             "implemented": "", "evidence": d.get("evidence", ""), "memo": ""}
            for r in ok for i, d in enumerate(r["label"].get("decisions") or [], 1)]
    pd.DataFrame(arts).sort_values("article_id").to_csv(f"{stem}_articles.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(decs).to_csv(f"{stem}_decisions.csv", index=False, encoding="utf-8-sig")
    print(f"{len(arts)} articles ({len(errors)} parse errors), {len(decs)} decisions -> {stem}_*.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--split", choices=["train", "test"], required=True)
    r.add_argument("--backend", choices=["cli", "baze"], required=True)
    r.add_argument("--shots", choices=["zero", "few"], default="few")
    r.add_argument("--model", default="claude-opus-5-5")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--limit", type=int, default=0, help="first N articles only (trial run)")
    e = sub.add_parser("export")
    e.add_argument("run")
    args = ap.parse_args()
    if args.cmd == "run" and args.backend == "cli" and not shutil.which("claude"):
        raise SystemExit("claude CLI not found on PATH")
    run(args) if args.cmd == "run" else export(args)


if __name__ == "__main__":
    sys.exit(main())
