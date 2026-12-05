"""Source schema and deterministic preparation for the customer snapshot."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "customerData_500k.csv"
OUTPUT = ROOT / "notebook" / "result" / "portfolio"
TARGET = "PurchaseStatus"
CATEGORICAL = (
    "Gender", "ProductCategory", "PreferredDevice", "Region", "ReferralSource",
    "CustomerSegment",
)
NUMERIC = (
    "Age", "AnnualIncome", "NumberOfPurchases", "TimeSpentOnWebsite",
    "CustomerTenureYears", "LastPurchaseDaysAgo", "LoyaltyProgram",
    "DiscountsAvailed", "SessionCount", "CustomerSatisfaction",
)
FEATURES = NUMERIC + CATEGORICAL
RANGES = {"Age": (15, 100), "LoyaltyProgram": (0, 1), "CustomerSatisfaction": (1, 5)}
INTEGER = {
    "Age", "NumberOfPurchases", "LastPurchaseDaysAgo", "LoyaltyProgram",
    "DiscountsAvailed", "SessionCount", "CustomerSatisfaction",
}
DERIVED = {
    "history": ("AnnualPurchases", "LogPurchaseGap"),
    "engagement": ("LogSessions", "LogVisitDuration"),
    "loyalty": ("UsedDiscount", "MemberUsedDiscount", "MemberSatisfaction"),
    "channel": ("ChannelDevice",),
}
LABELS = {
    "Age": "年龄", "AnnualIncome": "年收入（美元）", "NumberOfPurchases": "累计购买次数",
    "TimeSpentOnWebsite": "平均访问停留（分钟）", "CustomerTenureYears": "入驻年限",
    "LastPurchaseDaysAgo": "距最近购买（天）", "LoyaltyProgram": "参与忠诚计划",
    "DiscountsAvailed": "使用优惠次数", "SessionCount": "会话次数",
    "CustomerSatisfaction": "满意度评分", "Gender": "性别", "ProductCategory": "常购品类",
    "PreferredDevice": "常用设备", "Region": "地区", "ReferralSource": "来源渠道",
    "CustomerSegment": "客户层级", TARGET: "购买状态",
    "AnnualPurchases": "历史年均购买次数", "LogPurchaseGap": "最近购买间隔对数",
    "LogSessions": "会话次数对数", "LogVisitDuration": "停留时长对数",
    "UsedDiscount": "使用过优惠", "MemberUsedDiscount": "会员 × 使用过优惠",
    "MemberSatisfaction": "会员 × 满意度", "ChannelDevice": "渠道 × 设备",
}


def normalize_inputs(frame):
    """Return canonical fields and row-level problems without imputing invalid values."""
    missing = set(FEATURES).difference(frame.columns)
    if missing:
        raise ValueError("缺少字段：" + "、".join(sorted(missing)))
    values = frame.loc[:, list(FEATURES)].copy()
    problems = pd.DataFrame(index=values.index)
    for col in NUMERIC:
        value = pd.to_numeric(values[col], errors="coerce")
        low, high = RANGES.get(col, (0, np.inf))
        invalid = ~np.isfinite(value) | ~value.between(low, high)
        if col in INTEGER:
            invalid |= value.mod(1).ne(0)
        problems[col] = invalid
        values[col] = value.astype(float)
    for col in CATEGORICAL:
        value = values[col].astype("string").str.strip()
        if col in ("Gender", "ProductCategory"):
            value = value.str.title()
        if col == "Gender":
            value = value.replace({"M": "Male", "F": "Female", "男": "Male", "女": "Female"})
        problems[col] = value.isna() | value.eq("").fillna(True)
        values[col] = value.astype(object)
    return values, problems


def clean_snapshot(path=SOURCE):
    raw = pd.read_csv(path)
    values, problems = normalize_inputs(raw)
    labels = pd.to_numeric(raw[TARGET], errors="coerce")
    invalid_target = ~labels.isin([0, 1])
    invalid = problems.any(axis=1) | invalid_target
    valid = values.assign(**{TARGET: labels})[~invalid]
    clean = valid.drop_duplicates().reset_index(drop=True)
    clean[TARGET] = clean[TARGET].astype(int)
    audit = {
        "raw_rows": len(raw), "clean_rows": len(clean),
        "duplicates_removed": len(valid) - len(clean), "invalid_rows": int(invalid.sum()),
        "invalid_target": int(invalid_target.sum()),
        "raw_positive_share": float(labels.loc[~invalid_target].mean()),
        "missing_by_field": raw.isna().sum().to_dict(),
        "invalid_by_feature": problems.sum().to_dict(),
    }
    return clean, audit


class DerivedFeatures(TransformerMixin, BaseEstimator):
    """Deterministic features shared by fit, transform, and inference."""

    def __init__(self, groups=()):
        self.groups = groups

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = X.copy()
        if "history" in self.groups:
            # One month is the minimum exposure used for an annualized estimate.
            frame["AnnualPurchases"] = frame["NumberOfPurchases"] / frame["CustomerTenureYears"].clip(lower=1 / 12)
            frame["LogPurchaseGap"] = np.log1p(frame["LastPurchaseDaysAgo"])
        if "engagement" in self.groups:
            frame["LogSessions"] = np.log1p(frame["SessionCount"])
            frame["LogVisitDuration"] = np.log1p(frame["TimeSpentOnWebsite"])
        if "loyalty" in self.groups:
            frame["UsedDiscount"] = frame["DiscountsAvailed"].gt(0).astype(int)
            frame["MemberUsedDiscount"] = frame["LoyaltyProgram"] * frame["UsedDiscount"]
            frame["MemberSatisfaction"] = frame["LoyaltyProgram"] * frame["CustomerSatisfaction"]
        if "channel" in self.groups:
            frame["ChannelDevice"] = frame["ReferralSource"] + " · " + frame["PreferredDevice"]
        return frame
