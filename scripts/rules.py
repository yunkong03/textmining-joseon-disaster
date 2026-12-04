"""Keyword rules for picking candidate articles. They choose what people read first; they are not labels.

RESPONSE_RULES keys follow the R codes of labeling/guideline.md so rule hits can be compared with human labels.
LINK_RULES are disaster words per disaster type (국역 uses 큰물/큰비 far more than 홍수: 김현준 조사).
"""
RESPONSE_RULES = {
    "R1": ["기우", "비를 빌", "비 오기를 빌", "우사", "기청", "영제", "해괴제", "구식", "석척", "토룡", "원단", "원구",
           "산천에 제사", "시장을 옮", "저자를 옮", "사시"],
    "R2": ["감선", "철악", "피전", "정전을 피", "반찬을 줄", "음악을 정지", "선(膳)을 감", "조회를 정지", "하례를 정지"],
    "R3": ["구언", "바른 말을 구", "옳은 말을 구", "직언"],
    "R4": ["사면", "소결", "죄수를 놓", "석방", "보석", "원통한", "체수", "옥수", "죄를 용서"],
    "R5": ["진휼", "구휼", "진제", "곡식을 주", "종자를 주", "환상", "진휼사"],
    "R6": ["조세를 면", "감면", "견감", "공물을 면", "진상을 정지", "역사를 정지", "축성", "영선을 정지", "복호", "추징"],
    "R7": ["경차관", "답험", "손실", "보고하게", "살피게", "조사하게"],
    "R8": ["해면", "사면을 청", "관직을 사면", "직을 사면", "자책"],  # not 사직: also 社稷 (altar of soil)
    "R9": ["금주", "술을 금", "술 사용", "술 쓰는", "술을 쓰지", "술마시", "술 마시", "도살을 금", "사치를 금"],
}
LINK_RULES = {
    "가뭄": ["가뭄", "가물", "한재", "한기", "비가 오지", "비가 내리지", "비를 기다", "한발", "旱"],
    "수해": ["큰물", "큰비", "수재", "수해", "홍수", "물이 넘", "떠내려", "침수", "장마", "大水", "水災"],
    "천문이변": ["일식", "혜성", "성변", "객성", "패성", "유성", "천변", "구식", "日食", "彗"],
}
COMMON_LINK = ["재변", "재이", "천견", "변고", "흉년", "기근"]


def response_hits(text: str) -> list[str]:
    return [code for code, words in RESPONSE_RULES.items() if any(w in text for w in words)]


def has_link(text: str, disaster_type: str) -> bool:
    return any(w in text for w in LINK_RULES.get(disaster_type, []) + COMMON_LINK)
