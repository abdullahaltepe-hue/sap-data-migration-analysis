"""
SAP Master Data Profiling Engine
Performs statistical profiling on SAP ERP master data tables.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional
from datetime import datetime


@dataclass
class ProfileResult:
    table_name: str
    total_records: int
    completeness: Dict[str, float]
    uniqueness: Dict[str, float]
    value_distributions: Dict[str, pd.Series]
    data_types: Dict[str, str]
    null_percentages: Dict[str, float]
    timestamp: datetime


class SAPDataProfiler:
    """Profiles SAP master data tables for migration readiness."""

    SAP_TABLES = {
        "MARA": "Material Master - General",
        "LFA1": "Vendor Master - General",
        "KNA1": "Customer Master - General",
        "SKA1": "GL Account Master",
        "T001": "Company Codes",
        "EKKO": "Purchase Order Header",
        "VBAK": "Sales Order Header",
    }

    CRITICAL_FIELDS = {
        "MARA": ["MATNR", "MTART", "MBRSH", "MATKL", "MEINS", "BSTME"],
        "LFA1": ["LIFNR", "LAND1", "NAME1", "BUKRS", "STRAS", "ORT01"],
        "KNA1": ["KUNNR", "LAND1", "NAME1", "BUKRS", "KTOKD"],
        "SKA1": ["SAKNR", "KTOPL", "XBILK", "GVTYP", "KTOKS"],
    }

    def __init__(self, connection_string: Optional[str] = None):
        self.connection_string = connection_string
        self.profiles: Dict[str, ProfileResult] = {}

    def profile_dataframe(self, df: pd.DataFrame, table_name: str) -> ProfileResult:
        completeness = {}
        uniqueness = {}
        null_percentages = {}
        value_distributions = {}

        for col in df.columns:
            non_null = df[col].notna().sum()
            completeness[col] = round(non_null / len(df) * 100, 2)
            null_percentages[col] = round((1 - non_null / len(df)) * 100, 2)

            if df[col].dtype == "object":
                unique_count = df[col].nunique()
                uniqueness[col] = round(unique_count / max(non_null, 1) * 100, 2)
                value_distributions[col] = df[col].value_counts().head(20)
            else:
                uniqueness[col] = round(df[col].nunique() / max(non_null, 1) * 100, 2)

        result = ProfileResult(
            table_name=table_name,
            total_records=len(df),
            completeness=completeness,
            uniqueness=uniqueness,
            value_distributions=value_distributions,
            data_types={col: str(dtype) for col, dtype in df.dtypes.items()},
            null_percentages=null_percentages,
            timestamp=datetime.now(),
        )

        self.profiles[table_name] = result
        return result

    def assess_migration_readiness(self, table_name: str) -> Dict:
        if table_name not in self.profiles:
            raise ValueError(f"Table {table_name} has not been profiled yet.")

        profile = self.profiles[table_name]
        critical_fields = self.CRITICAL_FIELDS.get(table_name, [])

        issues = []
        for field in critical_fields:
            if field in profile.null_percentages:
                if profile.null_percentages[field] > 0:
                    issues.append({
                        "field": field,
                        "issue": "missing_values",
                        "null_pct": profile.null_percentages[field],
                        "severity": "HIGH" if profile.null_percentages[field] > 5 else "MEDIUM",
                    })

        readiness_score = max(0, 100 - sum(
            i["null_pct"] * (2 if i["severity"] == "HIGH" else 1)
            for i in issues
        ))

        return {
            "table": table_name,
            "readiness_score": round(readiness_score, 1),
            "total_issues": len(issues),
            "critical_issues": len([i for i in issues if i["severity"] == "HIGH"]),
            "issues": issues,
            "recommendation": "READY" if readiness_score >= 95 else "NEEDS_REMEDIATION",
        }

    def generate_profiling_report(self) -> pd.DataFrame:
        rows = []
        for table_name, profile in self.profiles.items():
            avg_completeness = np.mean(list(profile.completeness.values()))
            rows.append({
                "Table": table_name,
                "Description": self.SAP_TABLES.get(table_name, "Unknown"),
                "Records": profile.total_records,
                "Avg Completeness (%)": round(avg_completeness, 2),
                "Columns": len(profile.data_types),
                "Profiled At": profile.timestamp.strftime("%Y-%m-%d %H:%M"),
            })
        return pd.DataFrame(rows)


def generate_sample_sap_data(table: str, n_records: int = 10000) -> pd.DataFrame:
    """Generate synthetic SAP-like data for demonstration."""
    np.random.seed(42)

    if table == "MARA":
        return pd.DataFrame({
            "MATNR": [f"MAT{str(i).zfill(8)}" for i in range(n_records)],
            "MTART": np.random.choice(["FERT", "HALB", "ROH", "HIBE"], n_records),
            "MBRSH": np.random.choice(["M", "C", "P", "E"], n_records),
            "MATKL": np.random.choice([f"0{i}" for i in range(10, 99)], n_records),
            "MEINS": np.random.choice(["EA", "KG", "L", "M", "PC"], n_records),
            "BSTME": np.random.choice(["EA", "KG", "L", "M", "PC", None], n_records, p=[0.25, 0.2, 0.15, 0.15, 0.2, 0.05]),
            "MAKTX": [f"Material Description {i}" for i in range(n_records)],
            "ERSDA": pd.date_range("2018-01-01", periods=n_records, freq="h"),
            "LAEDA": pd.date_range("2023-01-01", periods=n_records, freq="h"),
        })

    elif table == "LFA1":
        return pd.DataFrame({
            "LIFNR": [f"V{str(i).zfill(7)}" for i in range(n_records)],
            "LAND1": np.random.choice(["DE", "US", "TR", "GB", "FR", "CN"], n_records),
            "NAME1": [f"Vendor Company {i}" for i in range(n_records)],
            "BUKRS": np.random.choice(["1000", "2000", "3000"], n_records),
            "STRAS": [f"Street {i}" if np.random.random() > 0.03 else None for i in range(n_records)],
            "ORT01": np.random.choice(["Berlin", "Istanbul", "London", "Paris", "New York", None], n_records, p=[0.2, 0.2, 0.15, 0.15, 0.2, 0.1]),
            "KTOKK": np.random.choice(["0001", "0002", "0003"], n_records),
        })

    return pd.DataFrame()
