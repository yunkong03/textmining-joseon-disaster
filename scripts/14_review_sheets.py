"""Excel sheets for human review (train) and human labeling (test), and the way back to CSV.

build:  labeling/sheets/train_review_{1..4}.xlsx  (75 articles each, LLM draft prefilled, editable)
        labeling/sheets/test_labeling_{1..4}.xlsx (25 articles each, empty: no LLM output, so the
        human gold is not pulled toward method D)
import: reads the filled sheets back, checks codes, writes
        labeling/annotations/{train,test}_articles.csv and _decisions.csv (template columns)

Run: python3 scripts/14_review_sheets.py build
     python3 scripts/14_review_sheets.py import train|test
"""
import argparse
import math
import re
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "labeling" / "split.csv"
CORPUS = ROOT / "out" / "corpus" / "sillok_kda.csv.gz"
EPISODES = ROOT / "out" / "episodes.csv"
DRAFT = ROOT / "labeling" / "annotations" / "llm_draft" / "train_cli_claude-opus-5-5_few_v0.3"
SHEETS = ROOT / "labeling" / "sheets"
ANNOT = ROOT / "labeling" / "annotations"
TEMPLATES = ROOT / "labeling" / "templates"

N_PARTS = 4
NAME_CELL = "B3"  # 안내 sheet: whoever fills the file writes their name here
DECISION_ROWS = 300  # empty rows with dropdowns in a test 결정 sheet
MAX_ROW_HEIGHT = 409  # Excel's limit
LINE_HEIGHT = 15

KINDS = ["O", "D", "R", "X"]
LINK_BASES = ["명시", "의례", "맥락", "없음"]
RESP_CODES = [f"R{i}" for i in range(1, 10)] + ["R0"]
PROPOSERS = ["왕", "세자", "의정부", "육조", "대간", "승정원", "지방관", "기타신하"]
KING_DECISIONS = ["수용", "부분수용", "거부", "보류·회부", "왕발의", "불명"]
IMPLEMENTED = ["예", "아니오", "불명"]
RESP_TYPES_RE = re.compile(r"^R\d(;R\d)*$")

ARTICLE_EDIT = ["article_kind", "link_basis", "resp_types", "evidence", "memo"]
DECISION_EDIT = ["n", "resp_type", "proposer", "proposer_detail", "king_decision", "implemented", "evidence", "memo"]
CONTEXT = ["article_id", "사건", "날짜", "표제", "본문"]
WIDTHS = {"article_id": 18, "사건": 22, "날짜": 16, "표제": 40, "본문": 90, "evidence": 40, "memo": 50,
          "llm_evidence": 30, "llm_memo": 50, "proposer_detail": 24}
EDIT_FILL = PatternFill("solid", fgColor="FFF2CC")
LLM_FILL = PatternFill("solid", fgColor="E7E6E6")
HEADER_FONT = Font(bold=True)

CODE_TABLE = [
    ("article_kind", "O", "관측·현상 기록 (혜성이 나타났다, 비가 왔다)"),
    ("article_kind", "D", "피해 보고 (수재로 ○결 손실)"),
    ("article_kind", "R", "대응: 조정이나 관리가 무엇을 하거나 하자고 함. 결정 시트에 행을 적는다"),
    ("article_kind", "X", "재해와 무관 (흉년·실농도 재해로 본다. 소속 사건과 다른 재해여도 대응이 있으면 R)"),
    ("link_basis", "명시", "본문에 '가뭄으로', '한재를 구하려' 등이 있음"),
    ("link_basis", "의례", "기우제·기청제·해괴제처럼 의례 이름이 재해를 가리킴"),
    ("link_basis", "맥락", "같은 논의를 이어받은 기사 (앞 기사 ID를 memo에)"),
    ("link_basis", "없음", "R이 아닐 때"),
    ("resp", "R1", "의례: 기우제, 기청제, 해괴제, 구식례, 산천·종묘·사직 제사, 기도"),
    ("resp", "R2", "근신: 감선, 철악, 피전, 정사·조계 정지, 연회 정지"),
    ("resp", "R3", "구언: 백관에게 득실을 말하게 함, 구언 교지"),
    ("resp", "R4", "형벌 완화: 사면, 소결, 석방, 죄수 구호"),
    ("resp", "R5", "구제: 진휼, 곡식·종자 지급, 시신 매장, 진휼사 파견"),
    ("resp", "R6", "부담 경감: 조세·공물·진상 감면, 공역 정지"),
    ("resp", "R7", "조사·보고: 피해 조사, 경차관 파견, 보고를 명함"),
    ("resp", "R8", "책임·인사: 재해를 이유로 한 해면 청, 자책"),
    ("resp", "R9", "금령: 금주, 도살 금지, 사치 금지"),
    ("resp", "R0", "기타 (memo에 내용)"),
    ("king_decision", "수용", "그대로 따랐다, 윤허하였다, 의논대로 하였다"),
    ("king_decision", "부분수용", "일부만 받아들이거나 고쳐서 받아들임"),
    ("king_decision", "거부", "윤허하지 않았다, 따르지 않았다"),
    ("king_decision", "보류·회부", "호조에 내렸다, 다시 상고하라"),
    ("king_decision", "왕발의", "왕이 먼저 명령했고 따로 제안이 없음"),
    ("king_decision", "불명", "결정이 기사에 드러나지 않음"),
    ("implemented", "예/아니오/불명", "같은 사건 기간 안에 시행 기록이 있는가"),
]

GUIDE = {
    "train": [
        "학습 300건 검수 시트 ({part}/{n}, {count}건)",
        "LLM(Claude Opus 5.5) 초안이 노란 칸에 미리 들어가 있습니다. 본문을 읽고 틀린 곳만 고치세요.",
        "이름:",
        "회색 칸(llm_)은 원래 LLM 판정입니다. 비교용이니 고치지 마세요.",
        "결정 시트: 기사 하나에 제안·명령이 여러 개면 n(순번)으로 구분합니다. 행을 지우거나 추가해도 됩니다.",
        "article_kind를 R이 아닌 것으로 바꾸면 그 기사의 결정 행도 지워 주세요.",
        "애매하면 memo에 '불확실'이라고 쓰고 회의 안건으로 올립니다. 기준: labeling/guideline.md, 코드표 시트",
    ],
    "test": [
        "시험 100건 판정 시트 ({part}/{n}, {count}건)",
        "LLM 결과는 일부러 넣지 않았습니다. 이 판정이 A~D 모두를 채점하는 정답이 됩니다.",
        "이름:",
        "기사 시트: 노란 칸을 채우세요. X면 article_kind만 쓰고 link_basis는 '없음'.",
        "결정 시트: R 기사마다 제안·명령 하나당 한 행. article_id를 복사하고 n(1,2,…)을 붙입니다.",
        "LLM이나 다른 사람 판정은 보지 말고 혼자 판정해 주세요.",
        "애매하면 memo에 '불확실'이라고 쓰고 회의 안건으로 올립니다. 기준: labeling/guideline.md, 코드표 시트",
    ],
}


def date_label(row) -> str:
    year = "즉위년" if row["reign"] == 0 else f"{row['reign']}년"
    leap = "윤" if row["leap"] else ""
    return f"세종 {year} {leap}{row['month']}월 {row['day']}일"


def load_articles(split: str) -> pd.DataFrame:
    ids = pd.read_csv(SPLIT, encoding="utf-8-sig").query("split == @split")
    corpus = pd.read_csv(CORPUS)
    episodes = pd.read_csv(EPISODES).set_index("episode_id")
    df = ids.merge(corpus, on="article_id", how="left", validate="one_to_one")
    missing = df["body"].isna().sum()
    if missing:
        raise SystemExit(f"{missing} {split} articles not in corpus")
    ep = episodes.loc[df["episode_id"]]
    df["사건"] = (df["episode_id"] + "\n" + ep["type"].values + " " + ep["start"].values + "~" + ep["end"].values)
    df["날짜"] = df.apply(date_label, axis=1)
    df = df.rename(columns={"title": "표제", "body": "본문"})
    order = corpus.reset_index()[["article_id", "index"]]
    return df.merge(order, on="article_id").sort_values("index").drop(columns="index").reset_index(drop=True)


def split_parts(df: pd.DataFrame) -> list[pd.DataFrame]:
    """Contiguous chunks in chronological order: neighbours of the same episode stay together (needed for 맥락)."""
    size = math.ceil(len(df) / N_PARTS)
    return [df.iloc[i * size:(i + 1) * size] for i in range(N_PARTS)]


def add_dropdown(ws, col_letter: str, values: list[str], n_rows: int) -> None:
    dv = DataValidation(type="list", formula1='"' + ",".join(values) + '"', allow_blank=True)
    dv.error, dv.errorTitle = "목록에 있는 값만 넣을 수 있습니다", "값 확인"
    ws.add_data_validation(dv)
    dv.add(f"{col_letter}2:{col_letter}{n_rows + 1}")


def write_table(ws, df: pd.DataFrame, edit_cols: list[str], dropdowns: dict[str, list[str]], n_rows: int) -> None:
    ws.append(list(df.columns))
    for values in df.itertuples(index=False):
        ws.append(["" if pd.isna(v) else v for v in values])
    for idx, col in enumerate(df.columns, start=1):
        letter = ws.cell(row=1, column=idx).column_letter
        ws.column_dimensions[letter].width = WIDTHS.get(col, 12)
        ws.cell(row=1, column=idx).font = HEADER_FONT
        fill = EDIT_FILL if col in edit_cols else LLM_FILL if col.startswith("llm_") else None
        for r in range(1, n_rows + 2):
            cell = ws.cell(row=r, column=idx)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if fill and r > 1:
                cell.fill = fill
        if col in dropdowns:
            add_dropdown(ws, letter, dropdowns[col], n_rows)
    ws.freeze_panes = "B2"
    if "본문" in df.columns:
        chars_per_line = WIDTHS["본문"] / 2  # hangul/hanja take two width units
        for r, body in enumerate(df["본문"], start=2):
            lines = math.ceil(len(str(body)) / chars_per_line) + 1
            ws.row_dimensions[r].height = min(MAX_ROW_HEIGHT, lines * LINE_HEIGHT)


def write_guide(wb: Workbook, kind: str, part: int, count: int) -> None:
    ws = wb.active
    ws.title = "안내"
    for i, line in enumerate(GUIDE[kind], start=1):
        ws.cell(row=i, column=1, value=line.format(part=part, n=N_PARTS, count=count))
    ws[NAME_CELL].fill = EDIT_FILL
    ws["A1"].font = HEADER_FONT
    ws.column_dimensions["A"].width = 100
    ws.column_dimensions["B"].width = 20
    codes = wb.create_sheet("코드표")
    codes.append(["필드", "값", "뜻"])
    for row in CODE_TABLE:
        codes.append(list(row))
    for letter, width in zip("ABC", (16, 16, 80)):
        codes.column_dimensions[letter].width = width


def decision_dropdowns() -> dict[str, list[str]]:
    return {"resp_type": RESP_CODES, "proposer": PROPOSERS, "king_decision": KING_DECISIONS,
            "implemented": IMPLEMENTED}


ARTICLE_DROPDOWNS = {"article_kind": KINDS, "link_basis": LINK_BASES}


def train_frames(part: pd.DataFrame, drafts: pd.DataFrame, decisions: pd.DataFrame):
    draft = part[CONTEXT].merge(drafts, on="article_id", how="left", validate="one_to_one")
    llm = draft[ARTICLE_EDIT].add_prefix("llm_")
    articles = pd.concat([draft[CONTEXT], llm, draft[ARTICLE_EDIT]], axis=1)
    dec = decisions[decisions["article_id"].isin(part["article_id"])].copy()
    dec["n"] = dec["decision_id"].str.rsplit("-", n=1).str[1].astype(int)
    dec = dec.merge(part[["article_id", "표제"]], on="article_id")
    llm_cols = ["resp_type", "proposer", "king_decision", "evidence"]
    dec = pd.concat([dec[["article_id", "표제"]], dec[llm_cols].add_prefix("llm_"), dec[DECISION_EDIT]], axis=1)
    return articles, dec


def build_one(path: Path, kind: str, part_no: int, articles: pd.DataFrame, decisions: pd.DataFrame) -> None:
    wb = Workbook()
    write_guide(wb, kind, part_no, len(articles))
    ws = wb.create_sheet("기사", 1)
    write_table(ws, articles, ARTICLE_EDIT, ARTICLE_DROPDOWNS, len(articles))
    ws = wb.create_sheet("결정", 2)
    n_rows = len(decisions) + 50 if kind == "train" else DECISION_ROWS  # room to add rows
    write_table(ws, decisions, ["article_id", *DECISION_EDIT] if kind == "test" else DECISION_EDIT,
                decision_dropdowns(), n_rows)
    wb.save(path)


def build(_args) -> None:
    SHEETS.mkdir(exist_ok=True)
    drafts = pd.read_csv(f"{DRAFT}_articles.csv")
    decisions = pd.read_csv(f"{DRAFT}_decisions.csv")
    for i, part in enumerate(split_parts(load_articles("train")), start=1):
        arts, decs = train_frames(part, drafts, decisions)
        build_one(SHEETS / f"train_review_{i}.xlsx", "train", i, arts, decs)
    empty_dec = pd.DataFrame(columns=["article_id", *DECISION_EDIT])
    for i, part in enumerate(split_parts(load_articles("test")), start=1):
        path = SHEETS / f"test_labeling_{i}.xlsx"
        if path.exists():  # may already hold human labels
            print(f"kept existing {path.name}")
            continue
        arts = part[CONTEXT].assign(**{c: "" for c in ARTICLE_EDIT})
        build_one(path, "test", i, arts, empty_dec)
    print(f"sheets in {SHEETS}")


def check_articles(df: pd.DataFrame, where: str) -> list[str]:
    errors = []
    for r in df.itertuples():
        tag = f"{where} 기사 {r.article_id}"
        if r.article_kind not in KINDS:
            errors.append(f"{tag}: article_kind '{r.article_kind}'")
        if r.link_basis not in LINK_BASES:
            errors.append(f"{tag}: link_basis '{r.link_basis}'")
        is_r = r.article_kind == "R"
        if is_r and not RESP_TYPES_RE.match(r.resp_types):
            errors.append(f"{tag}: R인데 resp_types '{r.resp_types}' (예: R1;R5)")
        if not is_r and (r.resp_types or r.link_basis not in ("없음", "")):
            errors.append(f"{tag}: R이 아닌데 resp_types/link_basis가 채워짐")
    return errors


def check_decisions(dec: pd.DataFrame, articles: pd.DataFrame, where: str) -> list[str]:
    errors = []
    kinds = articles.set_index("article_id")["article_kind"]
    for r in dec.itertuples():
        tag = f"{where} 결정 {r.article_id}-{r.n}"
        if kinds.get(r.article_id) != "R":
            errors.append(f"{tag}: 기사 시트에서 R이 아님 (또는 없는 article_id)")
        if r.resp_type not in RESP_CODES:
            errors.append(f"{tag}: resp_type '{r.resp_type}'")
        if r.proposer not in PROPOSERS:
            errors.append(f"{tag}: proposer '{r.proposer}'")
        if r.king_decision not in KING_DECISIONS:
            errors.append(f"{tag}: king_decision '{r.king_decision}'")
        if r.implemented not in ("", *IMPLEMENTED):
            errors.append(f"{tag}: implemented '{r.implemented}'")
    dupes = dec[dec.duplicated(["article_id", "n"])]
    errors += [f"{where} 결정 {a}-{n}: 순번 중복" for a, n in zip(dupes["article_id"], dupes["n"])]
    missing = set(articles.loc[articles["article_kind"] == "R", "article_id"]) - set(dec["article_id"])
    errors += [f"{where} 기사 {a}: R인데 결정 행이 없음" for a in sorted(missing)]
    return errors


def read_sheet(path: Path, name: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=name, dtype=str).fillna("")
    return df.apply(lambda col: col.str.strip())


def read_part(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    name = load_workbook(path, read_only=True)["안내"][NAME_CELL].value
    errors = [] if name else [f"{path.name}: 안내 시트 {NAME_CELL}에 이름이 없음"]
    articles = read_sheet(path, "기사")
    dec = read_sheet(path, "결정")
    dec = dec[dec["article_id"] != ""].copy()
    bad_n = ~dec["n"].str.fullmatch(r"\d+")
    errors += [f"{path.name} 결정 {a}: n '{n}'은 숫자여야 함" for a, n in zip(dec.loc[bad_n, "article_id"], dec.loc[bad_n, "n"])]
    dec = dec[~bad_n]
    errors += check_articles(articles, path.name) + check_decisions(dec, articles, path.name)
    articles["annotator"] = dec["annotator"] = name or ""
    return articles, dec, errors


def to_template(df: pd.DataFrame, template: Path) -> pd.DataFrame:
    cols = pd.read_csv(template, encoding="utf-8-sig", nrows=0).columns
    return df.reindex(columns=cols).fillna("")


def import_sheets(args) -> None:
    split_name = args.split
    prefix = {"train": "train_review", "test": "test_labeling"}[split_name]
    paths = [SHEETS / f"{prefix}_{i}.xlsx" for i in range(1, N_PARTS + 1)]
    absent = [p.name for p in paths if not p.exists()]
    if absent:
        raise SystemExit(f"missing: {', '.join(absent)}")
    parts = [read_part(p) for p in paths]
    errors = [e for _, _, errs in parts for e in errs]
    if errors:
        print("\n".join(errors), file=sys.stderr)
        raise SystemExit(f"{len(errors)} problems; fix the sheets and rerun")
    split = pd.read_csv(SPLIT, encoding="utf-8-sig").query("split == @split_name")[["article_id", "episode_id"]]
    articles = pd.concat([a for a, _, _ in parts]).merge(split, on="article_id", validate="one_to_one")
    if len(articles) != len(split):
        raise SystemExit(f"{len(articles)} articles in sheets, {len(split)} in split")
    dec = pd.concat([d for _, d, _ in parts]).merge(split, on="article_id")
    dec["decision_id"] = dec["article_id"] + "-" + dec["n"]
    a_out, d_out = ANNOT / f"{args.split}_articles.csv", ANNOT / f"{args.split}_decisions.csv"
    to_template(articles, TEMPLATES / "articles_template.csv").to_csv(a_out, index=False, encoding="utf-8-sig")
    to_template(dec, TEMPLATES / "decisions_template.csv").to_csv(d_out, index=False, encoding="utf-8-sig")
    print(f"wrote {a_out} ({len(articles)}) and {d_out} ({len(dec)})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").set_defaults(func=build)
    imp = sub.add_parser("import")
    imp.add_argument("split", choices=["train", "test"])
    imp.set_defaults(func=import_sheets)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
