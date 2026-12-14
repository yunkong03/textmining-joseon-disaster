"""Fine-tune on the shared train split and evaluate a saved model separately."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


KINDS = ("O", "D", "R", "X")
TYPES = tuple(f"R{i}" for i in range(10))
LABEL_COLUMNS = ("article_id", "article_kind", "resp_types")
TITLE_COLUMN = "title"
EXPECTED_COUNTS = {"train": 600, "test": 100}
EVALUATION_FILES = ("predictions_test.csv", "eval_test.json", "errors_test.csv")


def read_rows(path, columns):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        missing = set(columns) - set(header)
        if missing or len(header) != len(set(header)):
            raise ValueError(f"{path.name}의 열 이름을 확인하세요. 누락된 열: {sorted(missing)}")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name} {reader.line_num}행의 열 개수가 맞지 않습니다.")
            yield row


def load_split(path):
    split = {"train": [], "test": []}
    seen = set()
    for row in read_rows(path, ("article_id", "split")):
        article_id = row["article_id"].strip()
        name = row["split"].strip()
        if not article_id or article_id in seen or name not in split:
            raise ValueError(f"{path.name}: 잘못된 기사 ID 또는 분할 값 ({article_id!r}, {name!r}).")
        seen.add(article_id)
        split[name].append(article_id)
    counts = {name: len(ids) for name, ids in split.items()}
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"팀 분할은 {EXPECTED_COUNTS}여야 합니다. 현재: {counts}")
    return split


def require_matching_ids(actual, expected, source):
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        raise ValueError(
            f"{source}: 분할과 기사 ID가 다릅니다. "
            f"누락 {len(missing)}건 {missing[:5]}, 추가 {len(extra)}건 {extra[:5]}."
        )


def load_labels(path, ids):
    labels = {}
    for row in read_rows(path, LABEL_COLUMNS):
        article_id = row["article_id"].strip()
        kind = row["article_kind"].strip().upper()
        codes = {
            code.strip().upper()
            for code in row["resp_types"].replace(",", ";").split(";")
            if code.strip()
        }
        if not article_id or article_id in labels:
            raise ValueError(f"{path.name}: 빈 기사 ID 또는 중복 기사 ID ({article_id!r}).")
        if (
            kind not in KINDS
            or codes - set(TYPES)
            or (kind == "R") != bool(codes)
        ):
            raise ValueError(f"{path.name}: {article_id}의 라벨을 확인하세요 ({kind!r}, {sorted(codes)!r}).")
        labels[article_id] = (kind, tuple(c for c in TYPES if c in codes))
    require_matching_ids(labels, ids, path.name)
    return labels


def load_texts(path, ids, body_column, title_column):
    wanted = set(ids)
    texts = {}
    columns = ("article_id", body_column, title_column) if title_column else ("article_id", body_column)
    for row in read_rows(path, columns):
        article_id = row["article_id"].strip()
        if article_id in wanted:
            body = row[body_column].strip()
            if article_id in texts or not body:
                raise ValueError(f"{path.name}: {article_id}의 {body_column} 본문이 비어 있거나 중복됩니다.")
            title = row[title_column].strip() if title_column else ""
            texts[article_id] = f"{title}\n{body}" if title else body
    require_matching_ids(texts, wanted, f"{path.name}의 기사 텍스트")
    return texts


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def split_hash(split):
    canonical = {name: sorted(ids) for name, ids in split.items()}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode("utf-8")).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check(args, split):
    ids = split["train"]
    labels = load_labels(args.train_labels, ids)
    if args.test_labels:
        load_labels(args.test_labels, split["test"])
        ids = ids + split["test"]
    texts = load_texts(args.corpus, ids, args.text_column, TITLE_COLUMN)
    counts = {kind: sum(label[0] == kind for label in labels.values()) for kind in KINDS}
    print(f"기사 ID와 본문 {len(texts)}건 확인. 학습 라벨 분포: {counts}")


def train(args, split):
    target = args.checkpoint
    if target.exists():
        raise ValueError(f"체크포인트 경로가 이미 있습니다: {target}")
    ids = split["train"]
    labels = load_labels(args.train_labels, ids)
    texts = load_texts(args.corpus, ids, args.text_column, TITLE_COLUMN)
    train_digest = file_hash(args.train_labels)
    corpus_digest = file_hash(args.corpus)

    import bert_model

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as scratch:
        staged = Path(scratch) / "checkpoint"
        summary = bert_model.fit(args, ids, texts, labels, staged)
        write_json(staged / "training.json", {
            **summary,
            "base_model": args.model,
            "n_train": len(ids),
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "max_length": args.max_length,
            "text_column": args.text_column,
            "title_column": TITLE_COLUMN,
            "split_sha256": split_hash(split),
            "train_labels_sha256": train_digest,
            "corpus_sha256": corpus_digest,
        })
        staged.rename(target)
    print(f"체크포인트 저장: {target}")


def write_predictions(path, ids, predictions):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(LABEL_COLUMNS)
        writer.writerows(
            (article_id, kind, ";".join(codes)) for article_id, (kind, codes) in zip(ids, predictions, strict=True)
        )


def evaluate(args, split):
    repo = args.split.resolve().parent.parent
    evaluator = repo / "scripts" / "evaluate.py"
    if not evaluator.is_file():
        raise ValueError(
            f"팀 공용 평가 코드를 찾을 수 없습니다: {evaluator}. "
            "--split에 팀 저장소의 labeling/split.csv를 지정하세요."
        )
    target = (args.results or (repo / "methods" / "C_bert")).resolve()
    if any((target / filename).exists() for filename in EVALUATION_FILES):
        raise ValueError(f"{target}에 시험 결과가 이미 있습니다. --results로 새 경로를 지정하세요.")
    config = json.loads((args.checkpoint / "training.json").read_text(encoding="utf-8"))
    if config["split_sha256"] != split_hash(split):
        raise ValueError("학습 때와 시험 때의 split.csv가 다릅니다.")
    ids = split["test"]
    load_labels(args.test_labels, ids)
    texts = load_texts(args.corpus, ids, config["text_column"], config.get("title_column"))

    import bert_model

    predictions = bert_model.predict(args, config, ids, texts)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as scratch:
        staged = Path(scratch) / target.name
        staged.mkdir()
        write_predictions(staged / "predictions_test.csv", ids, predictions)
        subprocess.run(
            [sys.executable, str(evaluator), str(staged), "--gold", str(args.test_labels.resolve())],
            check=True,
        )
        if target.exists():
            for filename in EVALUATION_FILES:
                (staged / filename).rename(target / filename)
        else:
            staged.rename(target)
    print(f"팀 공용 평가 결과 저장: {target}")


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    for name, action in (("check", check), ("train", train), ("evaluate", evaluate)):
        command = commands.add_parser(name, help={
            "check": "CSV와 본문을 학습 전에 확인",
            "train": "팀 학습용 600건으로 BERT 파인튜닝",
            "evaluate": "완성한 모델을 팀 시험용 100건으로 평가",
        }[name])
        command.set_defaults(action=action)
        command.add_argument("--split", type=Path, required=True)
        command.add_argument("--corpus", type=Path, required=True)
        if name != "evaluate":
            command.add_argument("--train-labels", type=Path, required=True)
            command.add_argument("--text-column", default="body_clean")
        if name != "train":
            command.add_argument("--test-labels", type=Path, required=name == "evaluate")
        if name != "check":
            command.add_argument("--checkpoint", type=Path, required=True)
            command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
            command.add_argument("--batch-size", type=int, default=4)
    training = commands.choices["train"]
    training.add_argument("--model", default="klue/bert-base")
    training.add_argument("--epochs", type=int, default=3)
    training.add_argument("--learning-rate", type=float, default=2e-5)
    training.add_argument("--max-length", type=int, default=384)
    training.add_argument("--seed", type=int, default=42)
    commands.choices["evaluate"].add_argument(
        "--results", type=Path, help="예측·평가 결과 폴더. 기본값은 팀 저장소의 methods/C_bert.",
    )
    return root


def main():
    cli = parser()
    args = cli.parse_args()
    if args.command != "check" and args.batch_size < 1:
        cli.error("--batch-size는 1 이상이어야 합니다.")
    if args.command == "train" and (args.epochs < 1 or args.learning_rate <= 0 or not 8 <= args.max_length <= 512):
        cli.error("epochs는 1 이상, learning-rate는 양수, max-length는 8~512로 지정하세요.")
    try:
        args.action(args, load_split(args.split))
    except subprocess.CalledProcessError as error:
        cli.error(f"팀 공용 평가 코드가 종료 코드 {error.returncode}로 실패했습니다.")
    except (OSError, ValueError, ImportError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
