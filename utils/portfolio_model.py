"""Read a published run and handle shared prediction and explanation."""

import json
import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from notebook.project_data import LABELS, OUTPUT, normalize_inputs


def active_run():
    pointer = OUTPUT / "latest.txt"
    if not pointer.is_file():
        return None
    run_id = pointer.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise ValueError("实验指针无效，请重新运行训练。")
    return run_id


@st.cache_data(show_spinner=False)
def read_evaluation(run_id):
    path = OUTPUT / "runs" / run_id / "evaluation.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["run_id"] != run_id:
        raise ValueError("评估报告与当前实验版本不匹配。")
    return result


@st.cache_resource(show_spinner=False)
def read_bundle(run_id):
    bundle = joblib.load(OUTPUT / "runs" / run_id / "model.joblib")
    if bundle["run_id"] != run_id or bundle["model"] != read_evaluation(run_id)["winner"]:
        raise ValueError("模型与当前实验版本不匹配。")
    return bundle


def predict_rows(pipeline, frame):
    frame = frame.reset_index(drop=True)
    features, invalid = normalize_inputs(frame)
    valid = ~invalid.any(axis=1)
    result = pd.DataFrame({
        "记录": frame.index + 1,
        "状态": np.where(valid, "完成", "输入无效"),
        "购买概率": np.nan,
        "预测类别": pd.Series(pd.NA, index=frame.index, dtype="string"),
        "问题字段": "",
    })
    if valid.any():
        matrix = features.loc[valid]
        result.loc[valid, "购买概率"] = pipeline.predict_proba(matrix)[:, 1]
        classes = pipeline.predict(matrix)
        result.loc[valid, "预测类别"] = np.where(classes == 1, "购买成功", "未购买")
    for idx, checks in invalid.loc[~valid].iterrows():
        result.loc[idx, "问题字段"] = "、".join(LABELS[field] for field in checks.index[checks])
    return result, features.loc[valid]


def feature_titles(pipe):
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    labels = []
    for name in names:
        part, feature = name.split("__", maxsplit=1)
        if part == "cat":
            field, value = feature.split("_", maxsplit=1)
            labels.append(f"{LABELS[field]} = {value}")
        else:
            labels.append(LABELS.get(feature, feature))
    return labels


@st.cache_resource(show_spinner=False)
def load_explainer(run_id):
    import shap

    bundle = read_bundle(run_id)
    pipe = bundle["pipeline"]
    training_matrix = pipe[:-1].transform(bundle["background"])
    if bundle["model"] == "Logistic Regression":
        return shap.LinearExplainer(pipe.named_steps["model"], training_matrix)
    return shap.TreeExplainer(pipe.named_steps["model"])


def native_explanation(run_id, frame):
    import shap

    pipe = read_bundle(run_id)["pipeline"]
    matrix = pipe[:-1].transform(frame)
    explanation = load_explainer(run_id)(matrix)
    values = np.asarray(explanation.values)
    base = np.asarray(explanation.base_values)
    if values.ndim == 3:
        values = values[:, :, 1]
        base = base[:, 1]
    titles = feature_titles(pipe)
    if values.shape != (len(frame), len(titles)) or not np.isfinite(values).all() or not np.isfinite(base).all():
        raise ValueError("模型返回的解释维度或数值无效。")
    return shap.Explanation(values=values, base_values=base, data=matrix, feature_names=titles)


def explain_rows(run_id, frame):
    explanation = native_explanation(run_id, frame)
    return pd.DataFrame(explanation.values, index=frame.index, columns=explanation.feature_names), explanation.base_values
