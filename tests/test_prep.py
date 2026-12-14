"""Tests for the shared helpers: ID parsing, corpus cleaning, evaluation.  Run: python3 -m pytest tests"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from sillok_ids import make_id, month_page_ids, parse_id  # noqa: E402


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_normal_and_leap_ids():
    normal = parse_id("kda_12507012_004")
    assert (normal.reign, normal.month, normal.leap, normal.day, normal.seq) == (25, 7, False, 12, 4)
    leap = parse_id("kda_10201101_001")
    assert (leap.reign, leap.month, leap.leap, leap.day) == (2, 1, True, 1)


def test_make_id_round_trip_and_month_page():
    assert make_id("kda", 2, 1, True, 1, 1) == "kda_10201101_001"
    assert month_page_ids("kda", 2, 1, True) == ["kda_1020110", "kda_1020111", "kda_1020112", "kda_1020113"]
    assert month_page_ids("kda", 2, 1, True, (0,)) == ["kda_1020110"]


def test_parse_rejects_garbage():
    with pytest.raises(ValueError):
        parse_id("kda_2501009_001")


def test_clean_removes_noise_and_keeps_hanja_terms():
    clean_mod = load_script("09_clean_corpus.py")
    raw = "모두 성조(聖祖) 005) 를 추대하고 경원부(慶源府) 에 이르러 감선(減膳)하였다. 이 일을 아뢰었다."
    out = clean_mod.clean(raw)
    assert "005)" not in out and "(" not in out
    assert "성조를" in out and "경원부에" in out and "감선하였다" in out
    assert "이 일을" in out  # standalone 이 is not glued to the previous word
    assert "감선:減膳" in clean_mod.hanja_terms(raw)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_evaluate_scores_and_errors(tmp_path: Path):
    gold = tmp_path / "gold.csv"
    method = tmp_path / "methods" / "Z_dummy"
    write_csv(gold, [
        {"article_id": "a1", "article_kind": "R", "resp_types": "R1"},
        {"article_id": "a2", "article_kind": "O", "resp_types": ""},
        {"article_id": "a3", "article_kind": "R", "resp_types": "R4;R6"},
        {"article_id": "a4", "article_kind": "X", "resp_types": ""},
    ])
    write_csv(method / "predictions_test.csv", [
        {"article_id": "a1", "article_kind": "R", "resp_types": "R1"},
        {"article_id": "a2", "article_kind": "X", "resp_types": ""},
        {"article_id": "a3", "article_kind": "R", "resp_types": ""},
        {"article_id": "a4", "article_kind": "R", "resp_types": ""},
    ])
    subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"), str(method), "--gold", str(gold)], check=True)
    result = json.loads((method / "eval_test.json").read_text(encoding="utf-8"))
    assert result["is_response"]["accuracy"] == 0.75
    assert result["resp_types"]["per_code"]["R6"]["recall"] == 0.0
    errors = pd.read_csv(method / "errors_test.csv")
    assert list(errors["article_id"]) == ["a4"]  # O vs X and an empty resp_types are not errors


def test_evaluate_fails_when_predictions_missing(tmp_path: Path):
    gold = tmp_path / "gold.csv"
    method = tmp_path / "methods" / "Z_dummy"
    write_csv(gold, [{"article_id": "a1", "article_kind": "R", "resp_types": "R1"},
                     {"article_id": "a2", "article_kind": "O", "resp_types": ""}])
    write_csv(method / "predictions_test.csv", [{"article_id": "a1", "article_kind": "R", "resp_types": "R1"}])
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"), str(method), "--gold", str(gold)],
                          capture_output=True, text=True)
    assert proc.returncode != 0 and "miss 1 test articles" in proc.stderr


def test_llm_output_parsing_rejects_off_schema():
    llm = load_script("llm_label.py")
    good = '```json\n{"article_id": "kda_1", "article_kind": "R", "resp_types": ["R1"], "decisions": [{"king_decision": "수용"}]}\n```'
    label, err = llm.parse_output(good, "kda_1")
    assert err == "" and label["resp_types"] == ["R1"]
    assert llm.parse_output(good, "kda_2")[1].startswith("article_id mismatch")
    assert llm.parse_output('{"article_id": "kda_1", "article_kind": "Q"}', "kda_1")[1].startswith("bad article_kind")
    assert llm.parse_output('{"article_id": "kda_1", "article_kind": "R", "resp_types": ["감선"]}', "kda_1")[1].startswith("bad resp_types")
    assert llm.parse_output("판정 불가", "kda_1")[1] == "no JSON object"


def test_review_sheets_roundtrip_train_drafts(tmp_path, monkeypatch):
    """Unedited train sheets import back to the LLM draft labels; bad codes are reported."""
    from openpyxl import load_workbook

    mod = load_script("14_review_sheets.py")
    monkeypatch.setattr(mod, "SHEETS", tmp_path / "sheets")
    monkeypatch.setattr(mod, "ANNOT", tmp_path)
    mod.build(None)
    for i in range(1, mod.N_PARTS + 1):
        path = tmp_path / "sheets" / f"train_review_{i}.xlsx"
        wb = load_workbook(path)
        wb["안내"][mod.NAME_CELL] = f"reviewer{i}"
        wb.save(path)
    mod.import_sheets(type("A", (), {"split": "train"}))
    got = pd.read_csv(tmp_path / "train_articles.csv", encoding="utf-8-sig").fillna("")
    draft = pd.read_csv(f"{mod.DRAFT}_articles.csv").fillna("")
    merged = got.merge(draft, on="article_id", suffixes=("", "_llm"))
    assert len(merged) == 600
    assert (merged["article_kind"] == merged["article_kind_llm"]).all()
    assert (merged["resp_types"] == merged["resp_types_llm"]).all()
    dec = pd.read_csv(tmp_path / "train_decisions.csv", encoding="utf-8-sig")
    assert set(dec["decision_id"]) == set(pd.read_csv(f"{mod.DRAFT}_decisions.csv")["decision_id"])

    bad = pd.DataFrame([{"article_id": "a1", "article_kind": "R", "link_basis": "명시", "resp_types": "R5,R6"}])
    assert any("resp_types" in e for e in mod.check_articles(bad, "t"))


def test_method_d_input_has_no_event_date_or_id():
    """D must see the same input as A-C: title + body_clean, nothing that reveals event or date."""
    llm = load_script("llm_label.py")
    rows, corpus, episodes = llm.load_items("test")
    row = rows.to_dict("records")[0]
    assert llm.user_message(row, episodes, "test") == f"[표제] {row['title']}\n[본문] {row['body_clean']}"
    prompt = llm.system_prompt("few", corpus, episodes, "test")
    assert "kda" not in prompt and "article_id" not in prompt
