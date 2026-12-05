"""Run with python -m notebook.train_models from the project root."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import joblib
import mlflow
import numpy as np
import optuna
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from notebook.project_data import (
    CATEGORICAL, DERIVED, NUMERIC, OUTPUT, SOURCE, TARGET, DerivedFeatures, clean_snapshot,
)

SEED = 42
MODELS = ("Logistic Regression", "Decision Tree", "Random Forest", "XGBoost")
BASE = {
    "Logistic Regression": {"C": 1.0},
    "Decision Tree": {"max_depth": 8, "min_samples_leaf": 15},
    "Random Forest": {"n_estimators": 45, "max_depth": 10, "min_samples_leaf": 10},
    "XGBoost": {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.1},
}


def make_pipeline(name, groups, params):
    numeric = list(NUMERIC)
    categorical = list(CATEGORICAL)
    for group in groups:
        numeric.extend(col for col in DERIVED[group] if col != "ChannelDevice")
    if "channel" in groups:
        categorical.append("ChannelDevice")
    preprocessor = ColumnTransformer([
        ("num", StandardScaler() if name == MODELS[0] else "passthrough", numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), categorical),
    ])
    if name == MODELS[0]:
        model = LogisticRegression(max_iter=400, random_state=SEED, **params)
    elif name == MODELS[1]:
        model = DecisionTreeClassifier(random_state=SEED, **params)
    elif name == MODELS[2]:
        model = RandomForestClassifier(random_state=SEED, n_jobs=4, **params)
    else:
        model = XGBClassifier(random_state=SEED, n_jobs=4, tree_method="hist", **params)
    return Pipeline([("derive", DerivedFeatures(groups)), ("preprocess", preprocessor), ("model", model)])


def search_params(name, trial):
    if name == MODELS[0]:
        return {"C": trial.suggest_float("C", 0.01, 10, log=True)}
    if name == MODELS[1]:
        return {"max_depth": trial.suggest_int("max_depth", 4, 14),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 8, 64)}
    if name == MODELS[2]:
        return {"n_estimators": trial.suggest_int("n_estimators", 45, 90, step=15),
                "max_depth": trial.suggest_int("max_depth", 7, 15),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 35)}
    return {"n_estimators": trial.suggest_int("n_estimators", 80, 160, step=20),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.035, 0.2, log=True)}


def assess(pipeline, X, y):
    probability = pipeline.predict_proba(X)[:, 1]
    prediction = pipeline.predict(X)
    fpr, tpr, _ = roc_curve(y, probability)
    keep = np.linspace(0, len(fpr) - 1, min(250, len(fpr))).astype(int)
    return {
        "roc_auc": roc_auc_score(y, probability), "average_precision": average_precision_score(y, probability),
        "accuracy": accuracy_score(y, prediction), "precision": precision_score(y, prediction, zero_division=0),
        "recall": recall_score(y, prediction, zero_division=0), "f1": f1_score(y, prediction, zero_division=0),
        "confusion": confusion_matrix(y, prediction, labels=[0, 1]).tolist(),
        "roc": list(zip(fpr[keep].tolist(), tpr[keep].tolist())),
    }


def train(output, trials, cv_rows, folds):
    output.mkdir(parents=True, exist_ok=True)
    tracker = output / "tracking.sqlite"
    mlflow.set_tracking_uri("sqlite:///" + tracker.as_posix())
    mlflow.set_registry_uri("sqlite:///" + tracker.as_posix())
    experiment_name = "Customer Snapshot Evaluation"
    client = MlflowClient()
    if client.get_experiment_by_name(experiment_name) is None:
        client.create_experiment(experiment_name, artifact_location=(output / "tracking-artifacts").as_uri())
    mlflow.set_experiment(experiment_name)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    customers, audit = clean_snapshot()
    X = customers.drop(columns=TARGET)
    y = customers[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y,
    )
    if len(X_train) > cv_rows:
        X_cv, _, y_cv, _ = train_test_split(X_train, y_train, train_size=cv_rows, random_state=SEED, stratify=y_train)
    else:
        X_cv, y_cv = X_train, y_train
    splits = list(StratifiedKFold(folds, shuffle=True, random_state=SEED).split(X_cv, y_cv))

    def scores(name, groups, params):
        pipe = make_pipeline(name, groups, params)
        return cross_val_score(pipe, X_cv, y_cv, cv=splits, scoring="roc_auc", error_score="raise").tolist()

    candidates = []
    ablations = []
    trials_by_model = {}
    configurations = []
    for name in MODELS:
        variants = [(), *((group,) for group in DERIVED), tuple(DERIVED)]
        results = []
        for groups in variants:
            values = scores(name, groups, BASE[name])
            result = {"model": name, "groups": list(groups), "fold_auc": values, "mean_auc": float(np.mean(values))}
            print(f"{name} | {groups or 'raw'}: {result['mean_auc']:.5f}", flush=True)
            results.append(result)

        leading = max(results, key=lambda row: row["mean_auc"])
        # The raw schema wins ties within a predeclared AUC tolerance.
        if leading["mean_auc"] - results[0]["mean_auc"] < 0.0005:
            leading = results[0]
        groups = tuple(leading["groups"])
        candidates.extend(results)
        if len(groups) > 1:
            for removed in groups:
                subset = tuple(group for group in groups if group != removed)
                values = scores(name, subset, BASE[name])
                ablations.append({
                    "model": name, "removed_group": removed, "fold_auc": values,
                    "delta_auc": float(np.mean(values)) - leading["mean_auc"],
                })
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.enqueue_trial(BASE[name])

        def objective(trial):
            fold_auc = scores(name, groups, search_params(name, trial))
            trial.set_user_attr("fold_auc", fold_auc)
            return float(np.mean(fold_auc))

        study.optimize(objective, n_trials=trials)
        trials_by_model[name] = [
            {"trial": trial.number, "auc": trial.value, "params": trial.params, "fold_auc": trial.user_attrs["fold_auc"]}
            for trial in study.trials
        ]
        configurations.append({
            "model": name, "groups": list(groups), "params": study.best_params, "cv_auc": study.best_value,
            "cv_std": float(np.std(study.best_trial.user_attrs["fold_auc"])),
        })
    winner = max(configurations, key=lambda row: row["cv_auc"])
    summary = {
        "seed": SEED, "rows": len(customers), "folds": folds, "cv_rows": len(X_cv),
        "train_rows": len(X_train), "test_rows": len(X_test), "audit": audit,
        "feature_comparison": candidates, "models": configurations, "winner": winner["model"],
        "trials": trials_by_model, "ablations": ablations,
    }
    with SOURCE.open("rb") as source:
        summary["source_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    print(f"Selected on CV: {winner['model']}. Evaluating held-out test data.", flush=True)
    with mlflow.start_run(run_name="Customer Snapshot Benchmark") as experiment:
        run_id = experiment.info.run_id
        run_dir = output / "runs" / run_id
        run_dir.mkdir(parents=True)
        mlflow.log_params({"seed": SEED, "folds": folds, "cv_rows": len(X_cv), "selected_model": winner["model"]})
        for config in configurations:
            name = config["model"]
            with mlflow.start_run(run_name=name, nested=True):
                pipe = make_pipeline(name, tuple(config["groups"]), config["params"])
                pipe.fit(X_train, y_train)
                config["test"] = assess(pipe, X_test, y_test)
                mlflow.log_params(config["params"] | {"features": ",".join(config["groups"]) or "raw"})
                mlflow.log_metrics({"cv_auc": config["cv_auc"], **{
                    key: value for key, value in config["test"].items() if isinstance(value, (int, float))
                }})
                if config is winner:
                    bundle_path = run_dir / "model.joblib"
                    background = X_train.sample(min(64, len(X_train)), random_state=SEED)
                    joblib.dump({"pipeline": pipe, "model": name, "background": background, "run_id": run_id}, bundle_path)
                    example = background.head(3)
                    with tempfile.TemporaryDirectory(dir=run_dir) as temporary:
                        code = Path(temporary) / "notebook"
                        code.mkdir()
                        for source in ("__init__.py", "project_data.py"):
                            shutil.copy2(Path(__file__).with_name(source), code / source)
                        logged = mlflow.sklearn.log_model(
                            pipe, name="selected_pipeline", code_paths=[str(code)],
                            signature=infer_signature(example, pipe.predict(example)),
                            input_example=example,
                        )
                    version = mlflow.register_model(logged.model_uri, "CustomerPurchaseSnapshot")
                    summary["registry_version"] = version.version
        summary["run_id"] = run_id
        path = run_dir / "evaluation.json"
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        mlflow.log_artifact(str(path))
    pending = output / "latest.pending"
    pending.write_text(run_id, encoding="utf-8")
    pending.replace(output / "latest.txt")
    print(f"Published {run_id} in {output}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--cv-rows", type=int, default=100000)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    if args.trials < 1 or args.folds < 2 or args.cv_rows < args.folds * 2:
        parser.error("trials >= 1, folds >= 2 and cv-rows >= folds * 2 are required")
    if not SOURCE.is_file():
        parser.error(f"source file missing: {SOURCE}")
    train(args.output.resolve(), args.trials, args.cv_rows, args.folds)


if __name__ == "__main__":
    main()
