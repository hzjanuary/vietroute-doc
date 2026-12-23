"""Load a completed VietRoute adapter using the pinned upstream base.

Requires the transformer experiment dependencies. The interface accepts text,
not scanned images. Abstained outputs require human review.
"""
import argparse
import json
from pathlib import Path

from train_distilbert import BASE, REV, LABELS

def route(probabilities, threshold):
    if len(probabilities) != len(LABELS):
        raise ValueError("Expected seven probabilities.")
    order = sorted(range(6), key=lambda index: (probabilities[index], index))
    first, second = order[-1], order[-2]
    confidence = float(probabilities[first])
    margin = confidence - float(probabilities[second])
    unknown_wins = max(range(7), key=lambda i: (probabilities[i], -i)) == 6
    accepted = (
        not unknown_wins
        and confidence >= threshold["confidence"]
        and margin >= threshold["margin"]
    )
    return {"label": LABELS[first] if accepted else "review_required",
            "candidate": LABELS[first], "confidence": confidence, "margin": margin,
            "unknown_probability": float(probabilities[6]), "accepted": accepted}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True, type=Path)
    p.add_argument("--threshold", required=True, type=Path)
    p.add_argument("--text-file", required=True, type=Path)
    a = p.parse_args()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from peft import PeftModel
    from safetensors import safe_open
    from train_distilbert import MAX_LEN
    weights = a.adapter / "adapter_model.safetensors"
    with safe_open(str(weights), framework="pt", device="cpu") as f:
        keys = list(f.keys())
    if not all(any(part in k for k in keys)
               for part in ("lora_A", "lora_B", "pre_classifier", "classifier")):
        raise RuntimeError("Incomplete adapter or classification head.")
    config = json.loads((a.adapter / "adapter_config.json").read_text())
    if config["base_model_name_or_path"] != BASE:
        raise RuntimeError("Unexpected adapter base.")
    threshold = json.loads(a.threshold.read_text())["chosen"]
    if not all(0 <= threshold[k] <= 1 for k in ("confidence", "margin")):
        raise ValueError("Invalid calibration threshold.")
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REV, trust_remote_code=False, token=False)
    base = AutoModelForSequenceClassification.from_pretrained(
        BASE, revision=REV, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={s:i for i,s in enumerate(LABELS)},
        use_safetensors=True, trust_remote_code=False, token=False)
    model = PeftModel.from_pretrained(base, str(a.adapter), is_trainable=False)
    model.eval()
    inputs = tokenizer(a.text_file.read_text(encoding="utf-8"),
                       truncation=True, max_length=MAX_LEN, return_tensors="pt")
    with torch.inference_mode():
        probabilities = torch.softmax(model(**inputs).logits.float(), dim=1)[0].tolist()
    print(json.dumps(route(probabilities, threshold), ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
