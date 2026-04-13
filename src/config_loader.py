"""
config_loader.py
----------------
Loads config.yaml from the project root and applies environment variable
overrides (from .env file or shell environment).

Priority (highest → lowest):
  shell env vars  >  .env file  >  config.yaml

Usage:
    from src.config_loader import CFG, resolve

    model_path  = CFG.stage1_model     # e.g. "models/tier1_minilm_logic.joblib"
    model_abs   = resolve(CFG.stage1_model)  # absolute path from project root
"""

import os
import pathlib
from typing import Any

# ── Optional dotenv support ────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()          # loads .env from cwd / parent dirs automatically
except ImportError:
    pass                   # python-dotenv not installed — env vars still work

try:
    import yaml
except ImportError:
    raise ImportError(
        "PyYAML is required: pip install pyyaml"
    )


# ── Locate project root (directory that contains config.yaml) ──────────────
def _find_project_root() -> pathlib.Path:
    """Walk up from this file until we find config.yaml."""
    candidate = pathlib.Path(__file__).resolve().parent
    for _ in range(5):
        if (candidate / "config.yaml").exists():
            return candidate
        candidate = candidate.parent
    # Fallback: cwd
    return pathlib.Path.cwd()


PROJECT_ROOT = _find_project_root()


# ── Config wrapper ─────────────────────────────────────────────────────────
class _Config:
    """
    Thin wrapper around the YAML dict that:
      - exposes top-level keys as attributes
      - resolves env var overrides
    """

    _ENV_MAP = {
        # env var name       ->  dotted yaml key path
        "STAGE1_MODEL":       "stage1_model",
        "STAGE2_MODEL":       "stage2_model",
        "STAGE1_THRESHOLD":   "stage1_threshold",
        "REPORTS_DIR":        "evaluation.reports_dir",
        "REPORT_FORMAT":      "evaluation.report_format",
    }

    def __init__(self, path: pathlib.Path):
        with open(path) as f:
            self._data: dict = yaml.safe_load(f)
        self._apply_env_overrides()

    # ── env override ──────────────────────────────────────────────────
    def _apply_env_overrides(self):
        for env_key, yaml_key in self._ENV_MAP.items():
            val = os.environ.get(env_key)
            if val is None:
                continue
            parts = yaml_key.split(".")
            d = self._data
            for p in parts[:-1]:
                d = d.setdefault(p, {})
            # Attempt numeric conversion
            try:
                val = float(val)
            except ValueError:
                pass
            d[parts[-1]] = val

    # ── attribute access ──────────────────────────────────────────────
    def __getattr__(self, name: str) -> Any:
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(f"Config has no key '{name}'")

    def get(self, dotted_key: str, default=None) -> Any:
        """Access nested keys with dot notation: cfg.get('data.tier1_csv')"""
        parts = dotted_key.split(".")
        d = self._data
        try:
            for p in parts:
                d = d[p]
            return d
        except (KeyError, TypeError):
            return default

    def __repr__(self) -> str:
        import json
        return json.dumps(self._data, indent=2, default=str)


# ── Singleton ──────────────────────────────────────────────────────────────
CFG = _Config(PROJECT_ROOT / "config.yaml")


def resolve(relative_path: str) -> pathlib.Path:
    """Convert a config-relative path to an absolute path anchored at project root."""
    return PROJECT_ROOT / relative_path


def summary() -> str:
    """Return a human-readable summary of the active configuration."""
    lines = [
        "Active Configuration",
        "─" * 40,
        f"  Project root  : {PROJECT_ROOT}",
        f"  Stage-1 model : {CFG.stage1_model}",
        f"  Stage-2 model : {CFG.stage2_model}",
        f"  S1 threshold  : {CFG.stage1_threshold}",
        f"  Tier-1 CSV    : {CFG.get('data.tier1_csv')}",
        f"  Tier-2 CSV    : {CFG.get('data.tier2_csv')}",
        f"  Reports dir   : {CFG.get('evaluation.reports_dir')}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary())
