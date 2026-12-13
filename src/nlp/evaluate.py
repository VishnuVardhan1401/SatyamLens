import argparse
import json

from src.nlp.data import (
    load_development_data,
    load_split,
    check_label_map,
    assert_no_overlap,
    TEXT_COL,
    LABEL_COL,
    REPORT_DIR,
)
from src.nlp.metrics import calculate_metrics
from src.nlp.predict import ClaimPredictor


def read_json(name):
    return json.loads(
        (REPORT_DIR / name).read_text()
    )


def write_json(name, data):
    (REPORT_DIR / name).write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )


def freeze_selection(classical_only=False):
    path = REPORT_DIR / "selection.json"

    if path.exists():
        raise RuntimeError("Model selection already frozen")

    classical = read_json("classical_results.json")

    selection = {
        "kind": "classical",
        "model": classical["best_model"],
        "macro_f1": classical["best_macro_f1"],
        "label_map": classical["label_map"],
        "transformer_deferred": classical_only,
    }

    if not classical_only:
        transformer = read_json(
            "transformer_results.json"
        )

        for key in [
            "label_map",
            "training_rows",
            "validation_rows",
        ]:
            if transformer[key] != classical[key]:
                raise ValueError(
                    f"Experiment mismatch: {key}"
                )

        score = transformer["metrics"]["macro_f1"]

        if score > selection["macro_f1"]:
            selection.update({
                "kind": "transformer",
                "model": transformer["model"],
                "macro_f1": score,
            })

    selection["beats_dummy"] = (
        selection["macro_f1"]
        > classical["models"]["dummy"]["macro_f1"]
    )

    write_json("selection.json", selection)
    print(selection)


def evaluate_test():
    if (REPORT_DIR / "test_results.json").exists():
        raise RuntimeError("Final evaluation already recorded")

    selection = read_json("selection.json")

    train, validation, label_map = (
        load_development_data()
    )

    test = load_split("test")

    check_label_map(test, label_map)

    assert_no_overlap(train, test)
    assert_no_overlap(validation, test)

    predictor = ClaimPredictor(selection)

    outputs = predictor.predict_many(
        test[TEXT_COL].tolist()
    )

    predictions = [
        item["label_id"]
        for item in outputs
    ]

    metrics = calculate_metrics(
        test[LABEL_COL],
        predictions,
    )

    metrics["selected_model"] = selection["model"]
    metrics["test_rows"] = len(test)

    write_json("test_results.json", metrics)

    print("Test accuracy:", metrics["accuracy"])
    print("Test Macro F1:", metrics["macro_f1"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "action",
        choices=["freeze", "test"],
    )

    parser.add_argument(
        "--classical-only",
        action="store_true",
    )

    args = parser.parse_args()

    if args.action == "freeze":
        freeze_selection(args.classical_only)
    else:
        evaluate_test()