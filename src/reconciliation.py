"""
Migration Reconciliation Engine
Validates data integrity between SAP source and target systems.
"""

import pandas as pd
import numpy as np
import hashlib
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum


class ReconciliationType(Enum):
    ROW_COUNT = "row_count"
    HASH_BASED = "hash_based"
    AGGREGATE = "aggregate"
    SAMPLE_BASED = "sample_based"


@dataclass
class ReconciliationResult:
    check_type: ReconciliationType
    table_name: str
    passed: bool
    source_value: any
    target_value: any
    variance: float
    details: Dict


class MigrationReconciler:
    """
    Performs multi-level reconciliation between source (ECC) and target (S/4HANA).

    Reconciliation levels:
    1. Row count matching
    2. Hash-based record comparison
    3. Aggregate value reconciliation (sums, counts)
    4. Statistical sample validation
    """

    TOLERANCE_THRESHOLDS = {
        "row_count": 0.0,
        "aggregate_sum": 0.001,
        "hash_match": 0.0,
        "sample_accuracy": 0.999,
    }

    def __init__(self, source_df: pd.DataFrame, target_df: pd.DataFrame, table_name: str):
        self.source = source_df
        self.target = target_df
        self.table_name = table_name
        self.results: List[ReconciliationResult] = []

    def reconcile_row_counts(self) -> ReconciliationResult:
        source_count = len(self.source)
        target_count = len(self.target)
        variance = abs(source_count - target_count) / max(source_count, 1)

        result = ReconciliationResult(
            check_type=ReconciliationType.ROW_COUNT,
            table_name=self.table_name,
            passed=variance <= self.TOLERANCE_THRESHOLDS["row_count"],
            source_value=source_count,
            target_value=target_count,
            variance=round(variance * 100, 4),
            details={
                "difference": abs(source_count - target_count),
                "direction": "target_higher" if target_count > source_count else "source_higher",
            },
        )
        self.results.append(result)
        return result

    def reconcile_hash(self, key_column: str) -> ReconciliationResult:
        def compute_row_hash(row):
            row_str = "|".join(str(v) for v in row.values)
            return hashlib.md5(row_str.encode()).hexdigest()

        source_hashes = self.source.apply(compute_row_hash, axis=1)
        target_hashes = self.target.apply(compute_row_hash, axis=1)

        source_set = set(zip(self.source[key_column], source_hashes))
        target_set = set(zip(self.target[key_column], target_hashes))

        matched = source_set & target_set
        match_rate = len(matched) / max(len(source_set), 1)

        only_in_source = source_set - target_set
        only_in_target = target_set - source_set

        result = ReconciliationResult(
            check_type=ReconciliationType.HASH_BASED,
            table_name=self.table_name,
            passed=match_rate >= (1 - self.TOLERANCE_THRESHOLDS["hash_match"]),
            source_value=len(source_set),
            target_value=len(target_set),
            variance=round((1 - match_rate) * 100, 4),
            details={
                "matched_records": len(matched),
                "match_rate": round(match_rate * 100, 4),
                "only_in_source": len(only_in_source),
                "only_in_target": len(only_in_target),
                "sample_mismatches": list(only_in_source)[:5],
            },
        )
        self.results.append(result)
        return result

    def reconcile_aggregates(self, numeric_columns: List[str]) -> ReconciliationResult:
        agg_results = {}
        all_passed = True

        for col in numeric_columns:
            if col in self.source.columns and col in self.target.columns:
                source_sum = self.source[col].sum()
                target_sum = self.target[col].sum()
                variance = abs(source_sum - target_sum) / max(abs(source_sum), 1)

                passed = variance <= self.TOLERANCE_THRESHOLDS["aggregate_sum"]
                if not passed:
                    all_passed = False

                agg_results[col] = {
                    "source_sum": float(source_sum),
                    "target_sum": float(target_sum),
                    "variance_pct": round(variance * 100, 4),
                    "passed": passed,
                }

        result = ReconciliationResult(
            check_type=ReconciliationType.AGGREGATE,
            table_name=self.table_name,
            passed=all_passed,
            source_value="multiple",
            target_value="multiple",
            variance=0.0,
            details={"column_results": agg_results},
        )
        self.results.append(result)
        return result

    def reconcile_sample(self, key_column: str, sample_size: int = 1000) -> ReconciliationResult:
        sample_keys = self.source[key_column].sample(
            min(sample_size, len(self.source)), random_state=42
        )

        source_sample = self.source[self.source[key_column].isin(sample_keys)].sort_values(key_column)
        target_sample = self.target[self.target[key_column].isin(sample_keys)].sort_values(key_column)

        found_in_target = target_sample[key_column].isin(sample_keys).sum()
        accuracy = found_in_target / len(sample_keys)

        result = ReconciliationResult(
            check_type=ReconciliationType.SAMPLE_BASED,
            table_name=self.table_name,
            passed=accuracy >= self.TOLERANCE_THRESHOLDS["sample_accuracy"],
            source_value=len(sample_keys),
            target_value=found_in_target,
            variance=round((1 - accuracy) * 100, 4),
            details={
                "sample_size": len(sample_keys),
                "found_in_target": int(found_in_target),
                "accuracy": round(accuracy * 100, 4),
                "missing_keys": list(
                    set(sample_keys) - set(target_sample[key_column])
                )[:10],
            },
        )
        self.results.append(result)
        return result

    def run_full_reconciliation(self, key_column: str, numeric_columns: Optional[List[str]] = None) -> Dict:
        self.reconcile_row_counts()
        self.reconcile_sample(key_column)

        if numeric_columns:
            self.reconcile_aggregates(numeric_columns)

        summary = {
            "table": self.table_name,
            "total_checks": len(self.results),
            "passed": sum(1 for r in self.results if r.passed),
            "failed": sum(1 for r in self.results if not r.passed),
            "overall_status": "PASS" if all(r.passed for r in self.results) else "FAIL",
            "results": [
                {
                    "check": r.check_type.value,
                    "passed": r.passed,
                    "variance": f"{r.variance}%",
                }
                for r in self.results
            ],
        }
        return summary

    def generate_reconciliation_report(self) -> pd.DataFrame:
        rows = []
        for r in self.results:
            rows.append({
                "Check Type": r.check_type.value,
                "Table": r.table_name,
                "Status": "PASS" if r.passed else "FAIL",
                "Source": r.source_value,
                "Target": r.target_value,
                "Variance (%)": r.variance,
            })
        return pd.DataFrame(rows)
