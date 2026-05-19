"""
Data Quality Scoring Module for SAP Migration
Implements weighted DQ scoring across multiple dimensions.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass


@dataclass
class QualityDimension:
    name: str
    weight: float
    score: float
    details: Dict


class DataQualityScorer:
    """
    Calculates data quality scores based on six dimensions:
    - Completeness: Are all required fields populated?
    - Consistency: Do related fields have consistent values?
    - Validity: Do values conform to business rules?
    - Uniqueness: Are there duplicate records?
    - Timeliness: Is the data current?
    - Accuracy: Do values match expected patterns?
    """

    DIMENSION_WEIGHTS = {
        "completeness": 0.25,
        "consistency": 0.20,
        "validity": 0.20,
        "uniqueness": 0.15,
        "timeliness": 0.10,
        "accuracy": 0.10,
    }

    SAP_VALIDATION_RULES = {
        "MARA": {
            "MATNR": {"pattern": r"^MAT\d{8}$", "max_length": 18},
            "MTART": {"allowed_values": ["FERT", "HALB", "ROH", "HIBE", "DIEN", "NLAG"]},
            "MEINS": {"allowed_values": ["EA", "KG", "L", "M", "PC", "TO", "M3"]},
        },
        "LFA1": {
            "LIFNR": {"pattern": r"^V\d{7}$", "max_length": 10},
            "LAND1": {"max_length": 3},
            "KTOKK": {"allowed_values": ["0001", "0002", "0003", "0004"]},
        },
        "KNA1": {
            "KUNNR": {"pattern": r"^C\d{7}$", "max_length": 10},
            "KTOKD": {"allowed_values": ["0001", "0002", "0003", "0004"]},
        },
    }

    def __init__(self, table_name: str):
        self.table_name = table_name
        self.dimensions: Dict[str, QualityDimension] = {}
        self.overall_score: float = 0.0

    def score_completeness(self, df: pd.DataFrame, required_fields: List[str]) -> QualityDimension:
        field_scores = {}
        for field in required_fields:
            if field in df.columns:
                completeness = df[field].notna().sum() / len(df)
                field_scores[field] = round(completeness * 100, 2)

        avg_score = np.mean(list(field_scores.values())) if field_scores else 0

        dimension = QualityDimension(
            name="completeness",
            weight=self.DIMENSION_WEIGHTS["completeness"],
            score=round(avg_score, 2),
            details={"field_scores": field_scores, "threshold": 99.0},
        )
        self.dimensions["completeness"] = dimension
        return dimension

    def score_consistency(self, df: pd.DataFrame, consistency_rules: List[Dict]) -> QualityDimension:
        """
        Check cross-field consistency rules.
        Example rule: {"fields": ["LAND1", "REGIO"], "type": "dependency"}
        """
        violations = 0
        total_checks = 0
        rule_results = {}

        for rule in consistency_rules:
            fields = rule["fields"]
            if all(f in df.columns for f in fields):
                total_checks += len(df)
                if rule["type"] == "dependency":
                    mask = df[fields[0]].notna() & df[fields[1]].isna()
                    rule_violations = mask.sum()
                    violations += rule_violations
                    rule_results[f"{fields[0]}->{fields[1]}"] = {
                        "violations": int(rule_violations),
                        "pct": round(rule_violations / len(df) * 100, 2),
                    }

        score = ((total_checks - violations) / max(total_checks, 1)) * 100

        dimension = QualityDimension(
            name="consistency",
            weight=self.DIMENSION_WEIGHTS["consistency"],
            score=round(score, 2),
            details={"rule_results": rule_results, "total_violations": violations},
        )
        self.dimensions["consistency"] = dimension
        return dimension

    def score_validity(self, df: pd.DataFrame) -> QualityDimension:
        rules = self.SAP_VALIDATION_RULES.get(self.table_name, {})
        field_validity = {}

        for field, rule in rules.items():
            if field not in df.columns:
                continue

            valid_count = len(df)

            if "allowed_values" in rule:
                valid_mask = df[field].isin(rule["allowed_values"]) | df[field].isna()
                valid_count = valid_mask.sum()

            if "pattern" in rule:
                valid_mask = df[field].astype(str).str.match(rule["pattern"]) | df[field].isna()
                valid_count = min(valid_count, valid_mask.sum())

            if "max_length" in rule:
                valid_mask = df[field].astype(str).str.len() <= rule["max_length"]
                valid_count = min(valid_count, valid_mask.sum())

            field_validity[field] = round(valid_count / len(df) * 100, 2)

        avg_score = np.mean(list(field_validity.values())) if field_validity else 100

        dimension = QualityDimension(
            name="validity",
            weight=self.DIMENSION_WEIGHTS["validity"],
            score=round(avg_score, 2),
            details={"field_validity": field_validity},
        )
        self.dimensions["validity"] = dimension
        return dimension

    def score_uniqueness(self, df: pd.DataFrame, key_fields: List[str]) -> QualityDimension:
        if not all(f in df.columns for f in key_fields):
            score = 100.0
            details = {"message": "Key fields not found"}
        else:
            duplicates = df.duplicated(subset=key_fields, keep=False).sum()
            score = ((len(df) - duplicates) / len(df)) * 100
            details = {
                "duplicate_count": int(duplicates),
                "duplicate_pct": round(duplicates / len(df) * 100, 2),
                "key_fields": key_fields,
            }

        dimension = QualityDimension(
            name="uniqueness",
            weight=self.DIMENSION_WEIGHTS["uniqueness"],
            score=round(score, 2),
            details=details,
        )
        self.dimensions["uniqueness"] = dimension
        return dimension

    def calculate_overall_score(self) -> float:
        weighted_sum = sum(
            dim.score * dim.weight for dim in self.dimensions.values()
        )
        total_weight = sum(dim.weight for dim in self.dimensions.values())
        self.overall_score = round(weighted_sum / max(total_weight, 0.01), 2)
        return self.overall_score

    def generate_scorecard(self) -> pd.DataFrame:
        rows = []
        for dim_name, dim in self.dimensions.items():
            status = "PASS" if dim.score >= 95 else "WARNING" if dim.score >= 85 else "FAIL"
            rows.append({
                "Dimension": dim_name.title(),
                "Weight": f"{dim.weight * 100:.0f}%",
                "Score": f"{dim.score:.1f}%",
                "Status": status,
            })
        rows.append({
            "Dimension": "OVERALL",
            "Weight": "100%",
            "Score": f"{self.overall_score:.1f}%",
            "Status": "PASS" if self.overall_score >= 95 else "NEEDS WORK",
        })
        return pd.DataFrame(rows)
