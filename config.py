"""Central configuration and reproducibility settings for the research prototype."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUT_MODELS_DIR = OUTPUTS_DIR / "models"
OUTPUT_REPORTS_DIR = OUTPUTS_DIR / "reports"
OUTPUT_RESULTS_DIR = OUTPUTS_DIR / "experiment_results"
OUTPUT_VIZ_DIR = OUTPUTS_DIR / "visualizations"

for _d in [
    UPLOADS_DIR,
    PROCESSED_DIR,
    MODELS_DIR,
    OUTPUT_MODELS_DIR,
    OUTPUT_REPORTS_DIR,
    OUTPUT_RESULTS_DIR,
    OUTPUT_VIZ_DIR,
]:
    _d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED: int = int(os.getenv("RANDOM_SEED", "42"))
DEFAULT_FRAUD_THRESHOLD: float = float(os.getenv("DEFAULT_FRAUD_THRESHOLD", "0.50"))
DEFAULT_INVESTIGATION_SAMPLE_SIZE: int = int(
    os.getenv("DEFAULT_INVESTIGATION_SAMPLE_SIZE", "30")
)
MAX_CRITIC_REVISIONS: int = int(os.getenv("MAX_CRITIC_REVISIONS", "2"))

# Configurable Pattern Matching defaults (documented rationale: 7,500-10,000 targets
# common sub-10k CTR structuring; increase/adjust for larger-value payment systems like PaySim)
DEFAULT_STRUCTURING_LOWER: float = float(os.getenv("DEFAULT_STRUCTURING_LOWER", "7500.0"))
DEFAULT_STRUCTURING_UPPER: float = float(os.getenv("DEFAULT_STRUCTURING_UPPER", "10000.0"))
DEFAULT_STRUCTURING_MIN_COUNT: int = int(os.getenv("DEFAULT_STRUCTURING_MIN_COUNT", "3"))
DEFAULT_ATO_DRAIN_THRESHOLD: float = float(os.getenv("DEFAULT_ATO_DRAIN_THRESHOLD", "0.85"))

# Default IQS weights (must sum to 1.0):
# w1: Evidence Coverage (EC)
# w2: Logical Consistency (LC)
# w3: Hallucination Avoidance (1 - HR)
# w4: Report Completeness (RC)
DEFAULT_IQS_WEIGHTS = {
    "w1_ec": 0.25,
    "w2_lc": 0.25,
    "w3_hr": 0.30,
    "w4_rc": 0.20,
}

# Optional LLM Configuration
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "none").strip().lower()
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.0"))


def is_llm_configured() -> bool:
    """Return True only when an external LLM API key and provider are explicitly configured."""
    return bool(OPENAI_API_KEY) and LLM_PROVIDER not in ("", "none", "off", "false")
