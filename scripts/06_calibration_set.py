"""Build the 12-article calibration sheet (3 per king, mixed disaster types and difficulty).

Each annotator copies labeling/calibration_12.csv to labeling/calibration_<name>.csv and fills
the blank label columns without discussion. Then run 07_agreement.py.
Output: labeling/calibration_12.csv, labeling/templates/{articles,decisions}_template.csv
"""
import csv
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "labeling"
TIMELINE = ROOT / "scripts" / "05_episode_timeline.py"

# (article_id, king, episode_id, disaster type). Chosen to cover O/D/R kinds, accept/reject, and edge rules.
CALIBRATION = [
    ("kca_11105021_002", "태종", "kca-drought-011", "가뭄"),
    ("kca_11106014_001", "태종", "kca-drought-011", "가뭄"),
    ("kca_11106014_002", "태종", "kca-drought-011", "가뭄"),
    ("kca_11301001_002", "태종", "kca-eclipse-002", "천문이변"),
    ("kda_11804025_005", "세종", "kda-drought-035", "가뭄"),
    ("kda_11607023_002", "세종", "kda-flood-023", "수해"),
    ("kga_10411026_001", "세조", "kga-comet-006", "천문이변"),
    ("kga_11007017_001", "세조", "kga-flood-008", "수해"),
    ("kga_11007022_004", "세조", "kga-flood-008", "수해"),
    ("kia_11606010_004", "성종", "kia-drought-016", "가뭄"),
    ("kia_12112001_003", "성종", "kia-comet-002", "천문이변"),
    ("kia_10306027_003", "성종", "kia-flood-003", "수해"),
]
LABEL_COLS = ["article_kind", "link_basis", "resp_types", "proposer", "king_decision", "evidence", "memo"]
ARTICLE_COLS = ["article_id", "episode_id", "annotator", "article_kind", "link_basis", "resp_types", "evidence", "memo"]
DECISION_COLS = ["decision_id", "article_id", "episode_id", "annotator", "resp_type", "proposer", "proposer_detail",
                 "king_decision", "implemented", "evidence", "memo"]


def load_timeline_module():
    spec = importlib.util.spec_from_file_location("timeline", TIMELINE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main() -> None:
    tl = load_timeline_module()
    tl.ART_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, (aid, king, ep, dtype) in enumerate(CALIBRATION, 1):
        title, body = tl.article_text(aid)  # cached after first fetch
        if not body:
            raise RuntimeError(f"empty article body: {aid}")
        rows.append([n, aid, king, ep, dtype, title, body] + [""] * len(LABEL_COLS))
    write_csv(LAB / "calibration_12.csv",
              ["no", "article_id", "king", "episode_id", "type", "title", "text_ko"] + LABEL_COLS, rows)
    write_csv(LAB / "templates" / "articles_template.csv", ARTICLE_COLS, [])
    write_csv(LAB / "templates" / "decisions_template.csv", DECISION_COLS, [])
    print(f"calibration rows: {len(rows)} -> {LAB / 'calibration_12.csv'}")


if __name__ == "__main__":
    main()
