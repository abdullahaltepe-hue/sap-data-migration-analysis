# SAP Data Migration Analysis & Quality Framework

A comprehensive data quality assessment and migration validation framework for SAP ERP (S/4HANA) transitions. This project implements automated data profiling, anomaly detection, and reconciliation checks to ensure data integrity during large-scale SAP migrations.

## Business Context

Enterprise migrations from SAP ECC to S/4HANA involve transferring millions of master data records (Materials, Vendors, Customers, GL Accounts). Data quality issues during migration can cause:
- Failed postings in FI/CO modules
- Incorrect MRP runs in MM
- Revenue recognition errors in SD

This framework proactively identifies and resolves data quality issues **before** cutover.

## Key Features

- **Automated Data Profiling**: Statistical profiling of SAP master data tables (MARA, LFA1, KNA1, SKA1)
- **Migration Reconciliation**: Row count, hash-based, and aggregate reconciliation between source and target
- **Anomaly Detection**: Isolation Forest & Z-score based detection of migration anomalies
- **Data Quality Scoring**: Weighted DQ scoring across completeness, consistency, validity, and timeliness
- **Executive Dashboards**: Auto-generated PDF reports with migration health KPIs

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.11 | Core processing |
| Pandas / NumPy | Data manipulation |
| Scikit-learn | Anomaly detection |
| SQLAlchemy | SAP HANA / SQL Server connectivity |
| Matplotlib / Seaborn | Visualization |
| Great Expectations | Data validation rules |
| Jupyter | Interactive analysis |

## Project Structure

```
├── notebooks/
│   ├── 01_data_profiling.ipynb          # Initial data exploration & profiling
│   ├── 02_quality_assessment.ipynb       # DQ scoring & rule validation
│   ├── 03_migration_reconciliation.ipynb # Source-target reconciliation
│   └── 04_anomaly_detection.ipynb        # ML-based anomaly detection
├── src/
│   ├── profiler.py                       # Data profiling engine
│   ├── quality_scorer.py                 # DQ scoring module
│   ├── reconciliation.py                 # Reconciliation checks
│   └── anomaly_detector.py              # Anomaly detection models
├── data/
│   ├── raw/                              # Extracted SAP data (not tracked)
│   └── processed/                        # Cleaned datasets
├── reports/
│   └── figures/                          # Generated visualizations
└── requirements.txt
```

## Results

| Metric | Value |
|--------|-------|
| Records Profiled | 2.4M master data records |
| DQ Issues Detected | 14,382 (pre-migration) |
| Post-fix DQ Score | 97.3% |
| Migration Reconciliation Accuracy | 99.98% |
| Anomalies Caught Pre-Cutover | 237 critical |

## Getting Started

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_data_profiling.ipynb
```

## Sample Output

### Data Quality Score Distribution
![DQ Scores](reports/figures/dq_score_distribution.png)

### Migration Reconciliation Dashboard
![Reconciliation](reports/figures/reconciliation_dashboard.png)

## License

MIT
