"""Merge the three pool chunks, earlier pool labels, and the seven few-shot articles.

Input JSONL files are kept unchanged. Exported labels retain model and source
provenance, since chunks B and C contain Codex continuations.
"""

import csv
import gzip
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from llm_label import parse_output
from rules import COMMON_LINK, LINK_RULES, response_hits


ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "labeling" / "pool_run"
OUT = ROOT / "methods" / "D_llm" / "pool"
SOURCES = [
    ("seed", RUN / "seed_904.jsonl"),
    ("fewshot", RUN / "fewshot_7.jsonl"),
    ("A", RUN / "chunk_A.jsonl"),
    ("B_claude", RUN / "chunk_B.jsonl"),
    ("B_codex", RUN / "chunk_B_codex_completion.jsonl"),
    ("C", RUN / "chunk_C_combined.jsonl"),
]
CODES = [f"R{i}" for i in range(1, 10)] + ["R0"]
HEAVEN = {"R1", "R2", "R3", "R4"}
PEOPLE = {"R5", "R6", "R7", "R9"}
LINK_WORDS = sum(LINK_RULES.values(), []) + COMMON_LINK
PRED_COLS = [
    "article_id", "reign", "leap", "month", "day", "seq", "title",
    "in_pool", "types", "episode_ids", "article_kind", "resp_types",
    "axis", "p_R", "in_kma_episode", "rule_hit_pool", "rule_hit_any",
    "rule_resp_any", "used_in", *[f"p_{code}" for code in CODES],
    "fewshot", "model", "source",
]
ARTICLE_COLS = [
    "article_id", "episode_id", "annotator", "article_kind", "link_basis",
    "resp_types", "evidence", "memo", "model", "source", "fewshot",
]
DECISION_COLS = [
    "decision_id", "article_id", "episode_id", "annotator", "resp_type",
    "proposer", "proposer_detail", "king_decision", "implemented", "evidence",
    "memo", "model", "source", "fewshot",
]
QA_COLS = ["article_id", "source", "model", "issue", "original", "exported", "note"]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_source(name, path):
    if not path.is_file():
        raise FileNotFoundError(path)
    chosen = {}
    stats = {"rows": 0, "errors": 0, "models": Counter(), "times": [], "cost": 0.0,
             "successful_rows": 0, "successful_duplicate_rows": 0}
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            rec = json.loads(line)
            stats["rows"] += 1
            aid = rec["article_id"]
            stats["models"][rec.get("model", "")] += 1
            if rec.get("time"):
                stats["times"].append(rec["time"])
            if rec.get("error") != "":
                stats["errors"] += 1
                continue
            parsed, error = parse_output(rec.get("raw") or "", aid)
            if error:
                raise ValueError(f"{path}:{line_no}: {aid}: {error}")
            if parsed != rec.get("label"):
                raise ValueError(f"{path}:{line_no}: raw/label mismatch for {aid}")
            stats["successful_rows"] += 1
            if aid in chosen:
                stats["successful_duplicate_rows"] += 1
            chosen[aid] = rec  # latest successful result wins
            if isinstance(rec.get("cost_usd"), (int, float)):
                stats["cost"] += rec["cost_usd"]
    stats["unique_success"] = len(chosen)
    stats["sha256"] = sha256(path)
    return chosen, stats


def expected_chunk(letter):
    return {row["article_id"] for row in read_csv(RUN / f"chunk_{letter}.csv")}


def pool_metadata():
    by_article = {}
    for row in read_csv(ROOT / "out" / "sejong_pool.csv"):
        aid = row["article_id"]
        item = by_article.setdefault(aid, {"types": set(), "episode_ids": [],
                                           "in_kma_episode": False, "rule_hit_pool": False})
        item["types"].add(row["type"])
        item["episode_ids"].append(row["episode_id"])
        item["in_kma_episode"] |= row["in_kma_episode"] == "True"
        item["rule_hit_pool"] |= row["rule_hit"] == "True"
    return by_article


def corpus_metadata(pool_ids):
    result = {}
    cols = ["article_id", "reign", "leap", "month", "day", "seq", "title", "body"]
    with gzip.open(ROOT / "out" / "corpus" / "sillok_kda_clean.csv.gz", "rt", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            aid = row["article_id"]
            if aid not in pool_ids:
                continue
            if aid in result:
                raise ValueError(f"duplicate corpus article_id {aid}")
            text = (row["title"] or "") + " " + (row["body"] or "")
            result[aid] = {k: row[k] for k in cols if k != "body"}
            resp = ";".join(response_hits(text))
            result[aid]["rule_resp_any"] = resp
            result[aid]["rule_hit_any"] = str(bool(resp) and any(word in text for word in LINK_WORDS))
    if set(result) != pool_ids:
        raise ValueError(f"corpus metadata missing {len(pool_ids - set(result))} pool articles")
    return result


def axis_of(codes):
    codes = set(codes)
    heaven, people = bool(codes & HEAVEN), bool(codes & PEOPLE)
    return "둘 다" if heaven and people else "하늘" if heaven else "백성" if people else "기타" if codes else ""


def normalized_basis(aid, source, rec, qa):
    label = rec["label"]
    basis, kind = label.get("link_basis", ""), label["article_kind"]
    if kind != "R" and basis != "없음":
        qa.append(dict(article_id=aid, source=source, model=rec["model"], issue="nonR_link_basis",
                       original=basis, exported="없음", note="R이 아닌 기사의 출력 규칙에 따라 정규화; 원본 JSONL은 보존"))
        return "없음"
    if kind == "R" and basis not in {"명시", "의례", "맥락"}:
        if aid == "kda_12109022_001" and "결실이 안 된" in label.get("evidence", ""):
            qa.append(dict(article_id=aid, source=source, model=rec["model"], issue="R_link_basis",
                           original=basis, exported="명시", note="본문에 '결실이 안 된 고을'이 직접 언급됨; 원본 JSONL은 보존"))
            return "명시"
        raise ValueError(f"{aid}: invalid R link_basis {basis!r}")
    return basis


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pool = pool_metadata()
    pool_ids = set(pool)
    expected = {letter: expected_chunk(letter) for letter in "ABC"}
    if len(expected["A"] | expected["B"] | expected["C"]) != sum(map(len, expected.values())):
        raise ValueError("chunk CSVs overlap")
    sources, stats, merged = {}, {}, {}
    for name, path in SOURCES:
        chosen, info = load_source(name, path)
        sources[name], stats[name] = chosen, info
        if name == "A" and set(chosen) != expected["A"]:
            raise ValueError(f"A coverage mismatch: {len(expected['A'] - set(chosen))} missing")
        if name == "B_claude" and not set(chosen) <= expected["B"]:
            raise ValueError("B Claude has IDs outside chunk B")
        if name == "B_codex" and set(chosen) != expected["B"] - set(sources["B_claude"]):
            raise ValueError("B Codex completion does not match missing B IDs")
        if name == "C" and set(chosen) != expected["C"]:
            raise ValueError(f"C coverage mismatch: {len(expected['C'] - set(chosen))} missing")
        for aid, rec in chosen.items():
            if aid in merged:
                raise ValueError(f"overlapping sources for {aid}: {merged[aid][0]} and {name}")
            merged[aid] = (name, rec)
    if set(merged) != pool_ids:
        raise ValueError(f"pool coverage mismatch: missing {len(pool_ids - set(merged))}, outside {len(set(merged) - pool_ids)}")
    if len(sources["fewshot"]) != 7:
        raise ValueError("few-shot source must contain exactly 7 articles")
    corpus = corpus_metadata(pool_ids)
    used_in = {row["article_id"]: row["split"] for row in read_csv(ROOT / "labeling" / "split.csv")}

    preds, arts, decs, qa = [], [], [], []
    for aid in sorted(pool_ids):
        source, rec = merged[aid]
        label = rec["label"]
        kind = label["article_kind"]
        codes = label.get("resp_types") or []
        decisions = label.get("decisions") or []
        basis = normalized_basis(aid, source, rec, qa)
        if kind == "R" and not decisions:
            qa.append(dict(article_id=aid, source=source, model=rec["model"], issue="R_no_decisions",
                           original="[]", exported="[]", note="원본에 결정 항목이 없음; 임의로 만들지 않음"))
        if kind == "R" and not codes or kind != "R" and (codes or decisions):
            raise ValueError(f"{aid}: kind/codes/decisions conflict")
        if set(codes) - set(CODES):
            raise ValueError(f"{aid}: invalid response code")
        if any(d.get("resp_type") not in codes for d in decisions):
            raise ValueError(f"{aid}: decision response code missing from article")
        pool_row = pool[aid]
        ep_ids = ";".join(pool_row["episode_ids"])
        text_codes = ";".join(codes)
        common = dict(model=rec["model"], source=source, fewshot=str(source == "fewshot"))
        pred = {**corpus[aid], "in_pool": "True", "types": ";".join(sorted(pool_row["types"])),
                "episode_ids": ep_ids, "article_kind": kind, "resp_types": text_codes,
                "axis": axis_of(codes), "p_R": "", "in_kma_episode": str(pool_row["in_kma_episode"]),
                "rule_hit_pool": str(pool_row["rule_hit_pool"]), "used_in": used_in.get(aid, ""),
                **{f"p_{code}": "" for code in CODES}, **common}
        preds.append(pred)
        arts.append(dict(article_id=aid, episode_id=ep_ids, annotator=f"llm:{rec['model']}",
                         article_kind=kind, link_basis=basis, resp_types=text_codes,
                         evidence=label.get("evidence", ""), memo=label.get("memo", ""), **common))
        for i, d in enumerate(decisions, 1):
            decs.append(dict(decision_id=f"{aid}-{i}", article_id=aid, episode_id=ep_ids,
                             annotator=f"llm:{rec['model']}", resp_type=d.get("resp_type", ""),
                             proposer=d.get("proposer", ""), proposer_detail=d.get("proposer_detail", ""),
                             king_decision=d.get("king_decision", ""), implemented="",
                             evidence=d.get("evidence", ""), memo=d.get("memo", ""), **common))

    write_csv(OUT / "predictions_pool.csv", PRED_COLS, preds)
    write_csv(OUT / "articles.csv", ARTICLE_COLS, arts)
    write_csv(OUT / "decisions.csv", DECISION_COLS, decs)
    write_csv(OUT / "decisions_pool.csv", DECISION_COLS, decs)
    write_csv(OUT / "quality_issues.csv", QA_COLS, qa)
    with (OUT / "combined_pool.jsonl").open("w", encoding="utf-8") as fh:
        for aid in sorted(pool_ids):
            source, rec = merged[aid]
            fh.write(json.dumps({**rec, "source": source, "fewshot": source == "fewshot"}, ensure_ascii=False) + "\n")

    baseline = {row["article_id"]: row for row in read_csv(OUT / "reproduction_baseline.csv")}
    if len(baseline) != 100 or not set(baseline) <= pool_ids:
        raise ValueError("test baseline must cover 100 pool articles")
    comparisons, recheck = [], []
    for aid, old in baseline.items():
        source, rec = merged[aid]
        new = rec["label"]
        old_codes = [x for x in old["resp_types"].split(";") if x]
        new_codes = new.get("resp_types") or []
        same_kind = new["article_kind"] == old["article_kind"]
        same_set = set(new_codes) == set(old_codes)
        comparisons.append(dict(article_id=aid, source=source, model=rec["model"],
                                baseline_kind=old["article_kind"], pool_kind=new["article_kind"],
                                baseline_resp_types=old["resp_types"], pool_resp_types=";".join(new_codes),
                                kind_match=str(same_kind), resp_set_match=str(same_set),
                                exact_match=str(same_kind and same_set),
                                string_match=str(old["resp_types"] == ";".join(new_codes))))
        recheck.append(dict(article_id=aid, article_kind=new["article_kind"], resp_types=";".join(new_codes)))
    compare_cols = ["article_id", "source", "model", "baseline_kind", "pool_kind",
                    "baseline_resp_types", "pool_resp_types", "kind_match", "resp_set_match",
                    "exact_match", "string_match"]
    write_csv(OUT / "test_reproduction.csv", compare_cols, comparisons)
    write_csv(OUT / "predictions_test_recheck.csv", ["article_id", "article_kind", "resp_types"], recheck)

    summary = dict(generated_at=datetime.now().isoformat(timespec="seconds"), pool_articles=len(preds),
                   decisions=len(decs), by_kind=dict(Counter(r["article_kind"] for r in preds)),
                   by_model=dict(Counter(r["model"] for r in preds)),
                   quality_issues=dict(Counter(r["issue"] for r in qa)),
                   test=dict(n=len(comparisons), kind_matches=sum(r["kind_match"] == "True" for r in comparisons),
                             code_set_matches=sum(r["resp_set_match"] == "True" for r in comparisons),
                             exact_matches=sum(r["exact_match"] == "True" for r in comparisons),
                             string_matches=sum(r["string_match"] == "True" for r in comparisons)),
                   sources={name: {**{k: v for k, v in s.items() if k not in {"models", "times"}},
                                   "models": dict(s["models"]),
                                   "first_time": min(s["times"]) if s["times"] else "",
                                   "last_time": max(s["times"]) if s["times"] else ""}
                            for name, s in stats.items()})
    (OUT / "merge_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(preds)} pool articles, {len(decs)} decisions, {len(qa)} quality notes")
    print(f"test: kind {summary['test']['kind_matches']}/100, code sets {summary['test']['code_set_matches']}/100, exact {summary['test']['exact_matches']}/100")
    print(OUT)


if __name__ == "__main__":
    sys.exit(main())
