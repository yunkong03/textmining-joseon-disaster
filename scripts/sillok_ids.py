"""Sillok article ID helpers shared by the scripts.

Article ID format (checked against sillok.history.go.kr, 2026-12-05):
    k{x}a_1{RR}{MM}{L}{DD}_{SSS}
      RR  reign year (00 = accession year)
      MM  lunar month
      L   0 = normal month, 1 = leap month (윤달)
      DD  day
      SSS article order within the day
Example: kda_12507012_004 = 세종 25년 7월 12일 4번째 기사; kda_10201101_001 = 세종 2년 윤1월 1일.
Day-list pages come in ten-day chunks: k{x}a_1{RR}{MM}{L}{T}, T = 0 (days 1-9), 1 (10-19), 2 (20-29), 3 (30).
A month is complete only after fetching every chunk (checked: 25년 7월 30+55+46 = 131 articles; 2년 1월 has one on day 30).
The six-digit page k{x}a_1{RR}{MM}0 also lists the whole normal month (checked on three months), but not leap months.
"""
import re
from typing import NamedTuple

ID_RE = re.compile(r"^(k[a-z]a)_(\d)(\d{2})(\d{2})(\d)(\d{2})_(\d{3})$")


class SillokId(NamedTuple):
    code: str
    reign: int
    month: int
    leap: bool
    day: int
    seq: int


def parse_id(aid: str) -> SillokId:
    m = ID_RE.match(aid)
    if not m:
        raise ValueError(f"not a sillok article id: {aid!r}")
    code, _, reign, month, leap, day, seq = m.groups()
    return SillokId(code, int(reign), int(month), leap == "1", int(day), int(seq))


def make_id(code: str, reign: int, month: int, leap: bool, day: int, seq: int) -> str:
    return f"{code}_1{reign:02d}{month:02d}{int(leap)}{day:02d}_{seq:03d}"


TEN_DAY_CHUNKS = (0, 1, 2, 3)


def month_page_ids(code: str, reign: int, month: int, leap: bool,
                   chunks: tuple[int, ...] = TEN_DAY_CHUNKS) -> list[str]:
    return [f"{code}_1{reign:02d}{month:02d}{int(leap)}{chunk}" for chunk in chunks]


def month_prefix(code: str, reign: int, month: int, leap: bool) -> str:
    return f"{code}_1{reign:02d}{month:02d}{int(leap)}"


def month_order(sid: SillokId) -> tuple[int, int, int]:
    """Sort key: a leap month comes right after the normal month with the same number."""
    return (sid.reign, sid.month, int(sid.leap))
