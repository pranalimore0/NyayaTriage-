# NyayaTriage

**Survival analysis and data-driven prioritization for judicial backlog management.**

> **Important Notice:** The default dataset (`data/synthetic/nyayatriage_synthetic_cases.csv`) is **100% synthetic** and does not represent real Indian judicial records. All prioritization policy weights and urgency criteria are **illustrative demonstration parameters only**, not approved operational policy, and **human review is required as the final step**.

---

## Project Structure

```text
NyayaTriage-/
├── app/
│   ├── streamlit_app.py          # 6-page Streamlit frontend entrypoint
│   ├── pages_impl.py             # Page implementations (Overview, Upload, Survival Lab, Top-K, Explorer, Methodology)
│   ├── state.py                  # Session state & module orchestration
│   └── theme.py                  # Judicial analytics theme (dark navy sidebar, light canvas, blue/teal accents)
├── data/
│   └── synthetic/
│       ├── nyayatriage_synthetic_cases.csv
│       └── README_SYNTHETIC_DATA.md
├── scripts/
│   ├── generate_synthetic_data.py
│   ├── validate_synthetic_data.py
│   ├── run_cox_survival.py       # End-to-end Cox PH survival pipeline
│   └── run_prioritization.py     # End-to-end fixed Top-K prioritization runner
├── src/nyayatriage/
│   ├── data/
│   │   └── synthetic_generator.py
│   ├── survival/                 # Modular survival analysis package
│   │   ├── config.py             # DatasetSchemaConfig (DDL-replaceable), SplitConfig, CoxPHConfig
│   │   ├── data_loader.py        # CSV loading & reproducible stratified train/test split
│   │   ├── preprocessing.py      # Numerical/categorical preprocessing & leakage guards
│   │   ├── cox_ph.py             # L2-regularized Cox PH (Breslow partial likelihood & baseline hazard)
│   │   ├── evaluation.py         # Harrell's C-index & IPCW Integrated Brier Score with validity guards
│   │   ├── registry.py           # Model-status cards & training config persistence
│   │   └── reporting.py          # SVG survival curves & HTML report generation
│   └── prioritization/           # Separate fixed Top-K prioritization layer
│       ├── config.py             # PolicyWeights, EligibilityConfig, PrioritizationConfig
│       └── engine.py             # Eligibility filter, min-max normalization, scoring, tie-breaking, CSV export
└── tests/
    ├── test_cox_survival_pipeline.py
    └── test_prioritization.py
```

---

## Key Components

1. **Synthetic Dataset & Validation**:
   - 10,000 right-censored synthetic cases (`seed=42`, filing range `2010-01-01` to `2018-12-31`, observation cutoff `2020-09-30`).
   - Validated via `scripts/validate_synthetic_data.py`.

2. **Survival Analysis Module (`nyayatriage.survival`)**:
   - **Cox PH**: Trained on an 80/20 stratified split (`random_state=42`) with strict exclusion of identifiers (`ddl_case_id`, `dist_code`, `court_no`) and target-leaking fields (`disp_name`, `date_of_decision`, `date_next_list`, `date_first_list`, `date_last_list`, `date_of_filing`).
   - **Model-Status Cards**: Tracks `Cox PH` (`trained`), while `Random Survival Forest`, `DeepSurv`, and `DeepHit` remain `not_implemented` with `metrics: null`.
   - Modular `DatasetSchemaConfig` allows replacing synthetic data with Development Data Lab (DDL) data.

3. **Fixed Top-K Prioritization (`nyayatriage.prioritization`)**:
   - Decoupled from survival modelling; filters eligible pending cases (`event == 0`), combines model-derived prolonged-delay risk $S(365\text{d})$ with configurable illustrative weights, applies deterministic tie-breaking, and exports a ranked CSV shortlist.

4. **Streamlit Frontend (`app/streamlit_app.py`)**:
   - Six pages: **Overview Dashboard**, **Dataset Upload and Validation**, **Survival Analysis Laboratory**, **Top-K Prioritization Workbench**, **Individual Case Explorer**, and **System Methodology and Limitations**.

---

## Quickstart

### 1. Validate Synthetic Data
```powershell
python scripts/validate_synthetic_data.py
```

### 2. Run Cox PH Survival Pipeline
```powershell
python scripts/run_cox_survival.py
```
Outputs are written to `outputs/survival/` (`training_config.json`, `model_status_cards.json`, `selected_case_predictions.csv`, `survival_report.html`).

### 3. Run Fixed Top-K Prioritization
```powershell
python scripts/run_prioritization.py --top-k 10
```
Exports `outputs/prioritization/top_k_shortlist.csv`.

### 4. Launch Streamlit Frontend
```powershell
streamlit run app/streamlit_app.py
```

### 5. Run Tests
```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```
