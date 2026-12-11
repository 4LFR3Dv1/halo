"""Local semantic comparison for E01. Source text never leaves the process."""

from collections import defaultdict
import re

from moderator.e01_sources import sha

EMBEDDING_REPO = "Xenova/multilingual-e5-small"
EMBEDDING_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
EMBEDDING_FILES = ("tokenizer.json", "model_quantized.onnx")
VIEWS = {"claim": 0.91, "evidence": 0.94}


def normalize(text):
    return re.sub(r"\s+", " ", re.sub(r"\b[0-9a-f]{40,64}\b", "<sha>", text.lower())).strip()


def view(row, name):
    payload = row["input"]
    claim = normalize(payload["alegacao"])
    if name == "claim":
        return claim
    values = [str(value) for item in payload["evidencias"] for key, value in item.items()
              if key not in {"id", "tipo", "url", "capturado_em", "receipt", "provenance"}]
    return normalize(" ".join([claim, *values]))


def embed(path, texts):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path / EMBEDDING_FILES[0]))
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>")
    tokenizer.enable_truncation(max_length=512)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path / EMBEDDING_FILES[1]), options,
                                   providers=["CPUExecutionProvider"])
    vectors = []
    for start in range(0, len(texts), 12):
        tokens = tokenizer.encode_batch(["query: " + text for text in texts[start:start+12]])
        mask = np.array([token.attention_mask for token in tokens], dtype=np.int64)
        feeds = {
            "input_ids": np.array([token.ids for token in tokens], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.zeros_like(mask),
        }
        output = session.run(None, {entry.name: feeds[entry.name] for entry in session.get_inputs()})[0]
        pooled = (output * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
        vectors.extend(pooled / np.linalg.norm(pooled, axis=1)[:, None])
    return np.stack(vectors)


def compare(path, rows):
    import numpy as np

    result = dict(model=EMBEDDING_REPO, revision=EMBEDDING_REVISION, settings={
        "provider": "CPUExecutionProvider", "pooling": "attention-mask average + L2",
        "max_tokens": 512, "thresholds": VIEWS,
        "model_files_sha256": {name: sha((path / name).read_bytes()) for name in EMBEDDING_FILES},
        "private_inputs": "local only; public report omits identities and texts"}, views={})
    for name, threshold in VIEWS.items():
        texts = list(dict.fromkeys(view(row, name) for row in rows))
        lookup = {text: i for i, text in enumerate(texts)}
        values = embed(path, texts)
        indices = np.array([lookup[view(row, name)] for row in rows])
        similarities = values[indices] @ values[indices].T
        comparisons = defaultdict(list)
        for index, left in enumerate(rows):
            for partner, right in enumerate(rows[index+1:], index+1):
                if left["split"] != "train" and right["split"] != "train":
                    continue
                if left.get("pair") and right.get("pair") and left["pair"]["id"] == right["pair"]["id"]:
                    continue
                dimensions = sorted((left["split"], right["split"]))
                if "private" in {left["visibility"], right["visibility"]}:
                    dimensions.append("private")
                key = "/".join(dimensions)
                matching = [row["id"] if row["visibility"] == "public" else "[private local]"
                            for row in (left, right)]
                comparisons[key].append(dict(score=round(float(similarities[index, partner]), 6),
                                             cases=matching))
        result["views"][name] = {}
        for key, found in sorted(comparisons.items()):
            found.sort(key=lambda item: item["score"], reverse=True)
            result["views"][name][key] = dict(comparisons=len(found), max_cosine=found[0]["score"],
                                               flagged=[x for x in found if x["score"] >= threshold],
                                               top=found[:5])
    return result
