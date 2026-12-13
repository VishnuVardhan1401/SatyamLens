import json
import numpy as np
import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    set_seed,
)

from src.nlp.data import (
    load_development_data,
    TEXT_COL,
    LABEL_COL,
    MODEL_DIR,
    REPORT_DIR,
    ROOT,
    SEED,
)
from src.nlp.metrics import calculate_metrics


MODEL_NAME = "FacebookAI/roberta-base"
MAX_LENGTH = 128


def make_dataset(df, tokenizer):
    dataset = Dataset.from_dict({
        "text": df[TEXT_COL].tolist(),
        "labels": df[LABEL_COL].tolist(),
    })

    return dataset.map(
        lambda batch: tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
        ),
        batched=True,
        remove_columns=["text"],
    )


def compute_metrics(result):
    logits = result.predictions
    labels = result.label_ids

    predictions = np.argmax(logits, axis=-1)

    metrics = calculate_metrics(labels, predictions)

    return {
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
    }


def main():
    set_seed(SEED)

    train, validation, label_map = (
        load_development_data()
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            MODEL_NAME,
            num_labels=6,
            id2label=label_map,
            label2id={
                name: idx
                for idx, name in label_map.items()
            },
            use_safetensors=True,
        )
    )

    train_dataset = make_dataset(train, tokenizer)
    val_dataset = make_dataset(validation, tokenizer)

    args = TrainingArguments(
        output_dir=str(
            ROOT / "artifacts/nlp/roberta"
        ),
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        save_total_limit=1,
        save_only_model=True,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        seed=SEED,
        data_seed=SEED,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(
            tokenizer=tokenizer
        ),
        compute_metrics=compute_metrics,
    )

    trainer.train()

    output = trainer.predict(val_dataset)

    predictions = np.argmax(
        output.predictions,
        axis=-1,
    )

    metrics = calculate_metrics(
        output.label_ids,
        predictions,
    )

    destination = MODEL_DIR / "roberta_best"

    trainer.save_model(str(destination))
    tokenizer.save_pretrained(str(destination))

    result = {
        "model": MODEL_NAME,
        "model_revision": getattr(
            model.config, "_commit_hash", None
        ),
        "seed": SEED,
        "label_map": label_map,
        "max_length": MAX_LENGTH,
        "training_rows": len(train),
        "validation_rows": len(validation),
        "metrics": metrics,
    }

    (REPORT_DIR / "transformer_results.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print("Validation Macro F1:", metrics["macro_f1"])


if __name__ == "__main__":
    main()