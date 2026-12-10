import json
import joblib
import sklearn
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
)
from sklearn.metrics import make_scorer, f1_score

from src.nlp.data import (
    load_development_data,
    TEXT_COL,
    LABEL_COL,
    MODEL_DIR,
    REPORT_DIR,
    LABEL_IDS,
    SEED,
)
from src.nlp.metrics import calculate_metrics


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    train, val, label_map = load_development_data()

    x_train = train[TEXT_COL]
    y_train = train[LABEL_COL]

    x_val = val[TEXT_COL]
    y_val = val[LABEL_COL]

    candidates = {
        "dummy": (
            DummyClassifier(strategy="most_frequent"),
            {},
        ),
        "logistic_regression": (
            LogisticRegression(
                max_iter=2000,
                random_state=SEED,
            ),
            {
                "clf__C": [0.1, 1, 10],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "naive_bayes": (
            MultinomialNB(),
            {
                "clf__alpha": [0.1, 0.5, 1.0],
            },
        ),
        "linear_svm": (
            LinearSVC(
                random_state=SEED,
                max_iter=5000,
            ),
            {
                "clf__C": [0.1, 1, 10],
                "clf__class_weight": [None, "balanced"],
            },
        ),
    }

    scorer = make_scorer(
        f1_score,
        labels=LABEL_IDS,
        average="macro",
        zero_division=0,
    )

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=SEED,
    )

    results = {}

    best_name = None
    best_model = None
    best_score = -1.0
    best_predictions = None

    for name, (classifier, grid) in candidates.items():

        pipeline = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=30000,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("clf", classifier),
        ])

        if grid:
            search = GridSearchCV(
                pipeline,
                param_grid=grid,
                scoring=scorer,
                cv=cv,
                n_jobs=1,
                refit=True,
                error_score="raise",
            )

            search.fit(x_train, y_train)

            model = search.best_estimator_
            params = search.best_params_
            cv_score = float(search.best_score_)

        else:
            model = pipeline.fit(x_train, y_train)
            params = {}
            cv_score = None

        predictions = model.predict(x_val)

        metrics = calculate_metrics(
            y_val,
            predictions,
        )

        metrics["best_params"] = params
        metrics["cv_macro_f1"] = cv_score

        results[name] = metrics

        print(
            name,
            "Macro F1:",
            round(metrics["macro_f1"], 4),
        )

        if (
            name != "dummy"
            and metrics["macro_f1"] > best_score
        ):
            best_name = name
            best_model = model
            best_score = metrics["macro_f1"]
            best_predictions = predictions

    joblib.dump(
        best_model,
        MODEL_DIR / "best_classical.joblib",
    )

    summary = {
        "seed": SEED,
        "sklearn_version": sklearn.__version__,
        "label_map": label_map,
        "training_rows": len(train),
        "validation_rows": len(val),
        "best_model": best_name,
        "best_macro_f1": best_score,
        "models": results,
    }

    (REPORT_DIR / "classical_results.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    errors = val.loc[
        np.asarray(y_val) != best_predictions,
        [TEXT_COL, LABEL_COL],
    ].copy()

    errors["predicted_label_id"] = best_predictions[
        np.asarray(y_val) != best_predictions
    ]

    error_path = MODEL_DIR / "validation_errors.csv"
    errors.to_csv(error_path, index=False)

    print("Best classical model:", best_name)
    print("Best validation Macro F1:", best_score)


if __name__ == "__main__":
    main()