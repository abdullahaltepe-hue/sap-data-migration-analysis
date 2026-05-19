"""
Migration Anomaly Detection Module
Uses ML-based approaches to detect data anomalies during SAP migration.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Dict, List, Tuple
from dataclasses import dataclass


@dataclass
class AnomalyResult:
    total_records: int
    anomaly_count: int
    anomaly_rate: float
    severity_distribution: Dict[str, int]
    top_anomalies: pd.DataFrame


class MigrationAnomalyDetector:
    """
    Detects anomalies in migrated SAP data using multiple approaches:
    - Isolation Forest for multivariate anomalies
    - Z-score for univariate outliers
    - Business rule violations
    """

    def __init__(self, contamination: float = 0.01):
        self.contamination = contamination
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=200,
            max_samples="auto",
        )
        self.label_encoders: Dict[str, LabelEncoder] = {}

    def prepare_features(self, df: pd.DataFrame, feature_columns: List[str]) -> np.ndarray:
        features = pd.DataFrame()

        for col in feature_columns:
            if col not in df.columns:
                continue

            if df[col].dtype == "object":
                le = LabelEncoder()
                encoded = le.fit_transform(df[col].fillna("MISSING"))
                features[col] = encoded
                self.label_encoders[col] = le
            elif np.issubdtype(df[col].dtype, np.datetime64):
                features[f"{col}_dayofyear"] = df[col].dt.dayofyear
                features[f"{col}_year"] = df[col].dt.year
            else:
                features[col] = df[col].fillna(df[col].median())

        return self.scaler.fit_transform(features)

    def detect_isolation_forest(self, df: pd.DataFrame, feature_columns: List[str]) -> AnomalyResult:
        X = self.prepare_features(df, feature_columns)
        predictions = self.model.fit_predict(X)
        scores = self.model.decision_function(X)

        anomaly_mask = predictions == -1
        anomaly_df = df[anomaly_mask].copy()
        anomaly_df["anomaly_score"] = scores[anomaly_mask]

        severity = []
        for score in anomaly_df["anomaly_score"]:
            if score < -0.3:
                severity.append("CRITICAL")
            elif score < -0.2:
                severity.append("HIGH")
            elif score < -0.1:
                severity.append("MEDIUM")
            else:
                severity.append("LOW")
        anomaly_df["severity"] = severity

        severity_dist = anomaly_df["severity"].value_counts().to_dict()

        return AnomalyResult(
            total_records=len(df),
            anomaly_count=anomaly_mask.sum(),
            anomaly_rate=round(anomaly_mask.sum() / len(df) * 100, 4),
            severity_distribution=severity_dist,
            top_anomalies=anomaly_df.nsmallest(20, "anomaly_score"),
        )

    def detect_zscore_outliers(self, df: pd.DataFrame, numeric_columns: List[str], threshold: float = 3.0) -> Dict:
        outliers = {}

        for col in numeric_columns:
            if col not in df.columns or not np.issubdtype(df[col].dtype, np.number):
                continue

            z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
            outlier_mask = z_scores > threshold
            outlier_indices = df.index[outlier_mask].tolist()

            outliers[col] = {
                "count": len(outlier_indices),
                "percentage": round(len(outlier_indices) / len(df) * 100, 4),
                "max_zscore": round(float(z_scores.max()), 2),
                "sample_values": df.loc[outlier_indices[:5], col].tolist(),
            }

        return outliers

    def detect_business_rule_violations(self, df: pd.DataFrame, rules: List[Dict]) -> Dict:
        """
        Detect violations of SAP business rules.
        Rule format: {"name": "rule_name", "condition": lambda df: boolean_mask}
        """
        violations = {}

        for rule in rules:
            try:
                violation_mask = rule["condition"](df)
                violation_count = violation_mask.sum()
                violations[rule["name"]] = {
                    "count": int(violation_count),
                    "percentage": round(violation_count / len(df) * 100, 4),
                    "severity": rule.get("severity", "MEDIUM"),
                    "sample_indices": df.index[violation_mask][:10].tolist(),
                }
            except Exception as e:
                violations[rule["name"]] = {"error": str(e)}

        return violations

    def run_full_detection(
        self,
        df: pd.DataFrame,
        feature_columns: List[str],
        numeric_columns: List[str],
        business_rules: List[Dict],
    ) -> Dict:
        iso_result = self.detect_isolation_forest(df, feature_columns)
        zscore_outliers = self.detect_zscore_outliers(df, numeric_columns)
        rule_violations = self.detect_business_rule_violations(df, business_rules)

        total_issues = (
            iso_result.anomaly_count
            + sum(v.get("count", 0) for v in zscore_outliers.values())
            + sum(v.get("count", 0) for v in rule_violations.values() if "count" in v)
        )

        return {
            "summary": {
                "total_records": len(df),
                "total_issues_detected": total_issues,
                "isolation_forest_anomalies": iso_result.anomaly_count,
                "zscore_outliers": sum(v.get("count", 0) for v in zscore_outliers.values()),
                "business_rule_violations": sum(
                    v.get("count", 0) for v in rule_violations.values() if "count" in v
                ),
            },
            "isolation_forest": {
                "anomaly_rate": iso_result.anomaly_rate,
                "severity_distribution": iso_result.severity_distribution,
            },
            "zscore_outliers": zscore_outliers,
            "business_rules": rule_violations,
        }
