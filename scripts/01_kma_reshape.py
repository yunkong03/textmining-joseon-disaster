"""Reshape KMA 조선왕조실록 기상기록 Excel (HTML table, 4 rows per record) into one row per record."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "raw" / "kma" / "kma_joseon_sillok_all.xls.html"
OUT = ROOT / "raw" / "kma" / "kma_records.csv"
COLS = ["c0", "sillok", "vol", "king", "reign", "year_gz", "lunar_month", "lunar_day", "day_gz",
        "year", "month", "day", "dow", "seq"]
ROWS_PER_RECORD = 4


def main() -> None:
    raw = pd.read_html(SRC)[0]
    raw.columns = COLS
    if len(raw) % ROWS_PER_RECORD:
        raise ValueError(f"unexpected row count {len(raw)}")
    meta = raw.iloc[0::ROWS_PER_RECORD].reset_index(drop=True)
    ko = raw.iloc[1::ROWS_PER_RECORD]["sillok"].reset_index(drop=True)
    hanja = raw.iloc[2::ROWS_PER_RECORD]["sillok"].reset_index(drop=True)
    if not (raw.iloc[1::ROWS_PER_RECORD]["c0"].eq("번역").all() and raw.iloc[2::ROWS_PER_RECORD]["c0"].eq("원문").all()):
        raise ValueError("row layout changed: 번역/원문 rows misaligned")
    recs = meta.drop(columns="c0").assign(text_ko=ko, text_hanja=hanja)
    recs.insert(0, "rec_no", range(1, len(recs) + 1))
    recs.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"records: {len(recs)}")
    print(recs.groupby("sillok", sort=False).agg(n=("rec_no", "size"), y0=("year", "min"), y1=("year", "max")).to_string())


if __name__ == "__main__":
    main()
