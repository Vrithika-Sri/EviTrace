# EviTrace

**EviTrace** is a multi-agent AI research prototype accompanying the paper:
**"Beyond Detection: A Multi-Agent AI Framework for Explainable Fraud Investigation with Evidence Verification and Investigation Quality Score (IQS)"**

## Features & Architecture

1. **Dataset Management & Leakage-Free Preprocessing (`detection/`)**:
   - Supports CSV uploads and local filesystem CSV loading with automatic schema detection for **IEEE-CIS**, **PaySim**, and custom schemas (with manual column override).
   - Includes a clearly labelled **Synthetic Demonstration Dataset** for interface testing.
   - Time-aware splitting for temporal datasets and stratified splitting otherwise, with fixed random seed (`42`) and strict target-leakage removal.
   - Fraud labels (`isFraud` / target column) are never exposed to investigation agents.

2. **Experiment 1 — Fraud Detection & SHAP (`detection/`)**:
   - Trains **Logistic Regression** (`class_weight='balanced'`) and **XGBoost** (`scale_pos_weight`) on identical splits.
   - Computes Precision, Recall, F1-score, ROC-AUC, Accuracy, Confusion Matrices, and ROC curves.
   - Uses XGBoost as the primary detector with configurable probability threshold and post-hoc **SHAP** (`TreeExplainer`) explanations.

3. **Experiment 2 — Multi-Agent Investigation (`agents/`, `investigation/`)**:
   - Orchestrated with **LangGraph** (`StateGraph`):
     - **Planner Agent**: builds structured investigation plan based on transaction & available schema.
     - **Retriever Agent**: retrieves real historical/related transactions within a configurable time window and assigns unique `EV-XXX` Evidence IDs (`transactional`, `relational`, `behavioural`).
     - **Graph Analysis Agent (NetworkX)**: constructs account relationship subgraph and computes in/out degrees, multi-hop paths, circular patterns, and rapid pass-through behavior (or explicitly reports limitations when account identifiers are missing).
     - **Pattern Matching Agent**: transparent rule-based indicators for *Structuring / Smurfing*, *Mule Account Layering*, *Rapid Pass-through*, and *Account Takeover Indicators* (marks `UNAVAILABLE` if required fields are absent).
     - **Report Generation Agent**: produces a 13-section evidence-grounded report.
     - **Critic Agent**: extracts atomic claims, verifies cited Evidence IDs, checks numerical/entity grounding and contradictions, distinguishes missing IDs vs existing-but-unsupported citations vs uncited claims, and triggers revisions (`APPROVED`, `REQUEST_REVISION`, `LOW_CONFIDENCE`).

4. **Experiments 3–6 — Ablation, Hallucination, IQS & Case Study (`evaluation/`)**:
   - **Ablation (Config A Without Critic vs Config B With Critic)** on identical flagged transactions.
   - **Hallucination Rate**: `HR = (Unsupported Atomic Claims / Total Atomic Claims) * 100`.
   - **Investigation Quality Score (IQS)**: `IQS = w1*EC + w2*LC + w3*(1 - HR) + w4*RC` (configurable weights summing to `1.0`), plus optional separate human evaluation storage and correlation analysis.
   - **Case Study** exportable to JSON and PDF, plus **Page 7 Research Results** exporting Tables IV–VIII, case-level metrics, and claim-level records to CSV/JSON.

## Project Structure

```text
fintech/
├── app.py                     # 7-page Streamlit dashboard entry point
├── config.py                  # Reproducibility settings, paths, IQS & rule defaults
├── requirements.txt           # Python dependencies
├── .env.example               # Optional LLM & experiment environment template
├── .gitignore                 # Excludes datasets, secrets, caches, and outputs
├── .streamlit/
│   └── config.toml            # Streamlit server upload size limit (1024 MB)
├── agents/                    # Planner, Retriever, Graph, Pattern, Critic, Report, LLM client
├── dashboard/                 # 7 Streamlit pages and shared UI helpers
├── detection/                 # Dataset loading, preprocessing, LR/XGBoost training, SHAP
├── evaluation/                # Hallucination evaluator, EC/LC/RC, IQS, ablation, human eval
├── investigation/             # LangGraph orchestrator, EvidenceManager, Pydantic schemas, exports
├── tests/                     # Automated pytest suite (detection, investigation, PaySim)
├── data/                      # Local uploads & processed data (excluded from Git)
├── models/                    # Saved models (excluded from Git)
└── outputs/                   # Generated reports & experiment results (excluded from Git)
```

## Installation & Running on Windows

Tested in this workspace with **Python 3.13.7** (refer to `requirements.txt` for package dependencies).

1. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

2. (Optional) Configure an OpenAI-compatible LLM in `.env` (copy `.env.example` to `.env`):
   ```powershell
   Copy-Item .env.example .env
   ```
   - If `OPENAI_API_KEY` is omitted or `LLM_PROVIDER=none`, EviTrace runs cleanly using its **Deterministic Rule-Based Fallback** and explicitly labels all outputs as `deterministic_rule_based`.

3. Launch the Streamlit dashboard:
   ```powershell
   streamlit run app.py
   ```
   *(If `streamlit` is not on your Windows PATH, run `python -m streamlit run app.py`.)*

4. Run the automated test suite:
   ```powershell
   python -m pytest tests -v
   ```

## Dataset Setup (Including PaySim)

> **Note on Dataset Availability**: The PaySim financial transaction CSV (`PS_20174392719_1491204439457_log.csv`, ~470.67 MB) and generated `outputs/` are **excluded from this Git repository** due to file size limits.

To use PaySim or another external fraud dataset:
1. Obtain the PaySim dataset CSV independently from its official academic/public distribution (or prepare your own fraud dataset CSV containing transaction, amount, account, timestamp, and binary fraud label columns).
2. Place the CSV anywhere on your local disk (for example inside `data/uploads/`).
3. Launch EviTrace and open **Page 1 (Dataset Overview)**:
   - **Option A — Browser Upload**: Upload small/medium CSV files via the UI (`.streamlit/config.toml` sets `maxUploadSize = 1024` MB).
   - **Option B — Local File Path (Recommended for Full PaySim)**: Enter the full local path to large CSVs (e.g., `data\uploads\PS_20174392719_1491204439457_log.csv`) to load directly via `pandas.read_csv` without browser upload memory duplication.
   - **Option C — Synthetic Demonstration Dataset**: Generates a clearly labelled synthetic demonstration dataset (`synthetic_demonstration`) for testing without an external CSV.

### PaySim Compatibility Notes & Limitations

- **Schema & Leakage Protection**: PaySim columns (`step`, `type`, `amount`, `nameOrig`, `nameDest`, `isFraud`) are auto-detected, `isFlaggedFraud` is excluded from model features to prevent leakage, and deterministic `generated_tx_id` identifiers are created.
- **Unavailable Device/IP Telemetry (ATO)**: Standard PaySim contains balance fields (`oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`) but **no device or IP attributes**. Accordingly, `Account Takeover Indicators` is reported as `UNAVAILABLE` (explaining that balance drain alone is insufficient to confirm ATO without device/IP telemetry).
- **Configurable Structuring Thresholds**: Default structuring thresholds (`7,500–10,000`, `min_count=3`) target sub-$10k split structuring and can be adjusted on Page 3. PaySim fraud often consists of high-value `TRANSFER`/`CASH_OUT` drains rather than sub-$10k splitting, so `Structuring / Smurfing` is expected to report `NOT_MATCHED` for non-structuring PaySim cases.
- **Representative Temporal Sampling**: When a row cap (`max_rows > 0`) is applied to a large temporal dataset like PaySim (6.36M rows), `preprocess_dataset` performs **time-bucketed stratified sampling** across the full `[min_step, max_step]` range while preserving the original fraud prevalence and maintaining strict chronological train/test separation (`train_max <= test_min`). Note that subsampling reduces the density of multi-hop account neighborhoods per unit time; for full neighborhood fidelity, set `Max rows cap = 0` when hardware memory permits, and always report `original_row_count`, `sampled_row_count`, `sampling_strategy`, and `time_range` from the exported metadata.

## Executing the Research Experiments

1. **Page 1 (Dataset Overview)**: Load your fraud dataset CSV (or load the clearly labelled Synthetic Demonstration Dataset), verify schema columns, and click **Run Preprocessing & Split**.
2. **Page 2 (Fraud Detection)**: Click **Train Models & Compute SHAP Explanations** to generate **Table IV**, ROC curves, confusion matrices, SHAP plots, and the flagged transaction queue.
3. **Page 3 (Multi-Agent Investigation)**: Choose sample size (default 30) and click **Run Multi-Agent Investigation Batch (With Critic)** to generate **Table V**.
4. **Page 4 (Critic Agent Ablation)**: Click **Run Critic Agent Ablation Study (Config A vs Config B)** to generate **Table VI** and **Table VII** plus claim-level breakdowns.
5. **Page 5 (IQS Evaluation)**: Adjust weights if needed, inspect **Table VIII** and score distributions, and optionally submit human reviewer ratings.
6. **Page 6 (Case Study)**: Select any flagged transaction to inspect the complete 13-section trace and export JSON/PDF.
7. **Page 7 (Research Results)**: View Tables IV–VIII side-by-side and export the reproducible CSV/JSON bundle.
