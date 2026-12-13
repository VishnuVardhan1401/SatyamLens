import argparse
import json
import joblib
import numpy as np

from src.nlp.data import (
    normalize_text,
    MODEL_DIR,
    REPORT_DIR,
)


class ClaimPredictor:

    def __init__(self, selection):
        self.selection = selection

        self.label_map = {
            int(k): v
            for k, v in selection["label_map"].items()
        }

        self.kind = selection["kind"]

        if self.kind == "classical":
            self.model = joblib.load(
                MODEL_DIR / "best_classical.joblib"
            )

        elif self.kind == "transformer":
            import torch

            from transformers import (
                AutoTokenizer,
                AutoModelForSequenceClassification,
            )

            self.torch = torch

            self.device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

            path = MODEL_DIR / "roberta_best"

            self.tokenizer = (
                AutoTokenizer.from_pretrained(
                    str(path),
                    local_files_only=True,
                )
            )

            self.model = (
                AutoModelForSequenceClassification
                .from_pretrained(
                    str(path),
                    local_files_only=True,
                )
                .to(self.device)
            )

            self.model.eval()

        else:
            raise ValueError("Unsupported model type")

    def predict_many(self, claims):
        texts = [
            normalize_text(text)
            for text in claims
        ]

        if self.kind == "classical":
            labels = self.model.predict(texts)
            scores = [None] * len(labels)

            if hasattr(self.model, "predict_proba"):
                probabilities = (
                    self.model.predict_proba(texts)
                )

                classes = self.model.classes_

                scores = [
                    float(row[np.where(classes == label)[0][0]])
                    for row, label in zip(probabilities, labels)
                ]

        else:
            labels, scores = [], []

            for start in range(0, len(texts), 16):
                batch = texts[start:start + 16]

                inputs = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=128,
                ).to(self.device)

                with self.torch.inference_mode():
                    logits = self.model(**inputs).logits
                    probabilities = logits.softmax(dim=-1)

                    confidence, predictions = (
                        probabilities.max(dim=-1)
                    )

                labels.extend(predictions.cpu().tolist())
                scores.extend(confidence.cpu().tolist())

        return [
            {
                "predicted_label": self.label_map[int(label)],
                "label_id": int(label),
                "model_score": score,
                "score_type": (
                    "uncalibrated_class_probability"
                    if score is not None
                    else "unavailable"
                ),
                "model": self.selection["model"],
                "verification_status": "unverified",
                "requires_evidence": True,
            }
            for label, score in zip(labels, scores)
        ]

    def predict(self, claim):
        return self.predict_many([claim])[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    args = parser.parse_args()

    selection = json.loads(
        (REPORT_DIR / "selection.json").read_text()
    )

    predictor = ClaimPredictor(selection)

    print(json.dumps(
        predictor.predict(args.text),
        indent=2,
    ))