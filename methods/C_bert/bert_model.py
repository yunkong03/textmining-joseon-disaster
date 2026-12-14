"""A shared BERT encoder with one article head and one response-type head."""

from collections import Counter

import torch
import transformers
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, set_seed

from run_bert import KINDS, TYPES


class DisasterBert(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        if encoder.config.model_type != "bert":
            raise ValueError("--model에는 BERT 계열 체크포인트를 지정하세요.")
        self.encoder = encoder
        size = encoder.config.hidden_size
        self.dropout = nn.Dropout(encoder.config.hidden_dropout_prob)
        self.kind_head = nn.Linear(size, len(KINDS))
        self.type_head = nn.Linear(size, len(TYPES))

    def forward(self, input_ids, attention_mask):
        features = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        features = self.dropout(features)
        return self.kind_head(features), self.type_head(features)


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("현재 PyTorch에서 CUDA를 사용할 수 없습니다. --device cpu를 사용하세요.")
    return torch.device(name)


def encode_articles(tokenizer, ids, texts, max_length):
    usable = max_length - 2
    head_length = usable * 2 // 3
    tail_length = usable - head_length
    if any(token is None for token in (tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id)):
        raise ValueError("BERT 토크나이저에 CLS, SEP, PAD 토큰이 있어야 합니다.")
    encodings = []
    truncated = 0
    for article_id in ids:
        tokens = tokenizer(texts[article_id], add_special_tokens=False, verbose=False)["input_ids"]
        if len(tokens) > usable:
            tokens = tokens[:head_length] + tokens[-tail_length:]
            truncated += 1
        sequence = [tokenizer.cls_token_id, *tokens, tokenizer.sep_token_id]
        encodings.append(torch.tensor(sequence, dtype=torch.long))
    return encodings, truncated


def padding(sequences, pad_id):
    input_ids = pad_sequence(sequences, batch_first=True, padding_value=pad_id)
    lengths = torch.tensor([len(sequence) for sequence in sequences])
    attention_mask = torch.arange(input_ids.shape[1])[None, :] < lengths[:, None]
    return input_ids, attention_mask


def fit(args, ids, texts, labels, output):
    device = device_for(args.device)
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = DisasterBert(AutoModel.from_pretrained(args.model, use_safetensors=True)).to(device)
    encodings, truncated = encode_articles(tokenizer, ids, texts, args.max_length)

    kind_counts = Counter(kind for kind, _ in labels.values())
    type_counts = Counter(code for _, codes in labels.values() for code in codes)
    if len(kind_counts) < 2 or not type_counts:
        raise ValueError("학습에는 둘 이상의 기사 유형과 대응 코드가 있는 R 기사가 필요합니다.")
    kind_weights = torch.tensor(
        [1 / kind_counts[kind] ** 0.5 if kind_counts[kind] else 0 for kind in KINDS],
        dtype=torch.float32, device=device,
    )
    kind_loss = nn.CrossEntropyLoss(weight=kind_weights)
    response_loss = nn.BCEWithLogitsLoss()
    dataset = []
    for article_id, sequence in zip(ids, encodings):
        kind, codes = labels[article_id]
        dataset.append((
            sequence, KINDS.index(kind),
            torch.tensor([float(code in codes) for code in TYPES], dtype=torch.float32),
        ))

    def collate(batch):
        sequences, kinds, codes = zip(*batch)
        inputs, mask = padding(sequences, tokenizer.pad_token_id)
        return inputs, mask, torch.tensor(kinds, dtype=torch.long), torch.stack(codes)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    history = []
    print(f"사용 장치: {device}. 학습 기사: {len(ids)}건. 길이 제한 적용: {truncated}건.", flush=True)
    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for inputs, mask, kinds, codes in loader:
            inputs, mask, kinds, codes = [item.to(device) for item in (inputs, mask, kinds, codes)]
            optimizer.zero_grad(set_to_none=True)
            kind_logits, type_logits = model(inputs, mask)
            loss = kind_loss(kind_logits, kinds)
            response_rows = kinds == KINDS.index("R")
            if response_rows.any():
                loss = loss + response_loss(type_logits[response_rows], codes[response_rows])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
        mean_loss = total_loss / len(loader)
        history.append({"epoch": epoch, "mean_batch_loss": mean_loss})
        print(f"Epoch {epoch}/{args.epochs} loss {mean_loss:.4f}", flush=True)

    model.encoder.save_pretrained(output / "encoder", safe_serialization=True)
    tokenizer.save_pretrained(output / "tokenizer")
    torch.save({
        "kind_head": model.kind_head.state_dict(),
        "type_head": model.type_head.state_dict(),
    }, output / "heads.pt")
    return {
        "device": str(device),
        "torch_version": str(torch.__version__),
        "transformers_version": transformers.__version__,
        "kind_counts": {kind: kind_counts[kind] for kind in KINDS},
        "response_counts": {code: type_counts[code] for code in TYPES},
        "train_truncated": truncated,
        "history": history,
    }


@torch.inference_mode()
def predict(args, config, ids, texts):
    device = device_for(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint / "tokenizer", local_files_only=True)
    encoder = AutoModel.from_pretrained(
        args.checkpoint / "encoder", local_files_only=True, use_safetensors=True,
    )
    model = DisasterBert(encoder)
    heads = torch.load(args.checkpoint / "heads.pt", weights_only=True, map_location="cpu")
    model.kind_head.load_state_dict(heads["kind_head"])
    model.type_head.load_state_dict(heads["type_head"])
    model.to(device).eval()

    inputs, truncated = encode_articles(tokenizer, ids, texts, config["max_length"])
    print(f"사용 장치: {device}. 시험 기사: {len(ids)}건. 길이 제한 적용: {truncated}건.", flush=True)
    batches = DataLoader(
        inputs, batch_size=args.batch_size,
        collate_fn=lambda rows: padding(rows, tokenizer.pad_token_id),
    )
    seen_kinds = torch.tensor([config["kind_counts"][kind] > 0 for kind in KINDS], device=device)
    seen_types = [i for i, code in enumerate(TYPES) if config["response_counts"][code]]
    predictions = []
    for ids_tensor, mask in batches:
        kind_logits, type_logits = model(ids_tensor.to(device), mask.to(device))
        best_kind = kind_logits.masked_fill(~seen_kinds, -torch.inf).argmax(dim=1).tolist()
        probabilities = type_logits.sigmoid().tolist()
        for kind_index, probs in zip(best_kind, probabilities):
            kind = KINDS[kind_index]
            codes = []
            if kind == "R":
                codes = [TYPES[i] for i in seen_types if probs[i] >= 0.5]
                if not codes:
                    codes = [TYPES[max(seen_types, key=probs.__getitem__)]]
            predictions.append((kind, tuple(codes)))
    return predictions
