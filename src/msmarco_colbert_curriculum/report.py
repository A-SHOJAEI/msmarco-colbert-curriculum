from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from msmarco_colbert_curriculum.reporting import build_report_markdown
from msmarco_colbert_curriculum.utils.files import read_json


def run_report(cfg: Dict[str, Any]) -> Path:
    repo_root = Path(cfg["_repo_root"])
    artifacts_dir = repo_root / cfg["project"]["artifacts_dir"]
    results_path = artifacts_dir / "results.json"
    if not results_path.exists():
        raise FileNotFoundError(
            f"Missing {results_path}. Run evaluation first (`make eval` or `python -m ... eval`)."
        )

    results = read_json(results_path)
    report_md = build_report_markdown(results)
    report_path = artifacts_dir / "report.md"
    report_path.write_text(report_md, encoding="utf-8")
    return report_path
