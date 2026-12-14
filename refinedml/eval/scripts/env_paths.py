"""Engine-neutral path & endpoint shim for bundled evaluation and teacher scripts.

Delegates all endpoint & path resolution to `RefinedMLSettings` (`pydantic-settings`).
Contains zero inference-engine-specific code.
"""
from __future__ import annotations

from pathlib import Path

from refinedml.config import EndpointConfig, RefinedMLSettings, get_student_endpoint, get_teacher_endpoint

SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_s = RefinedMLSettings()
ROOT = str(_s.repo_root)

_runs_dir = _s.resolve(_s.runs_dir)
_eval_out = _s.resolve(_s.eval_output_dir)
PILOT_DIR = str(_eval_out.parent)
P4_DIR = str(_eval_out)
RECORDS_DIR = str(_runs_dir / "records")
DATA_EVAL_DIR = str(_s.repo_root / "data" / "eval_suites")

_student: EndpointConfig = get_student_endpoint()
_teacher: EndpointConfig = get_teacher_endpoint()

STUDENT_URL = _student.root_url
STUDENT_MODEL = _student.model
TEACHER_URL = _teacher.root_url
TEACHER_MODEL = _teacher.model

HF_MODELS_DIR = str(_s.resolve(_s.hf_models_dir))
HF_BASE_MODEL = str(_s.resolve(_s.base_model_dir))
HF_METRICX_DIR = str(_s.resolve(_s.metricx_model_dir))
HF_MT5_TOK_DIR = str(_s.resolve(_s.mt5_tokenizer_dir))
HF_IBENCH_DIR = str(_s.resolve(_s.ibench_dir))
DATASETS_DIR = str(_s.resolve(_s.datasets_dir))
HUMANEVAL_DATA = str(_s.resolve(_s.humaneval_data))
MATH500_DATA = str(_s.resolve(_s.math500_data))
WIKI_DIR = str(_s.resolve(_s.wiki_dir))
UV_CACHE_DIR = str(_s.resolve(_s.uv_cache_dir))
