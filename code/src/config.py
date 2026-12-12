"""Centralized configuration and path validation for dataset and project files."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Mapping

from dotenv import load_dotenv


SQLITE_DATABASE_FILENAMES: dict[str, str] = {
    "ads": "ads.sqlite",
    "case_scopes": "case_scopes.sqlite",
    "delivery_report": "delivery_report.sqlite",
    "outcome_reports": "outcome_reports.sqlite",
    "secondary_reports": "secondary_reports.sqlite",
    "ad_limits": "ad_limits.sqlite",
    "ab_tests": "ab_tests.sqlite",
    "video_segment_metrics": "video_segment_metrics.sqlite",
}


def resolve_project_root() -> Path:
    """Resolve the repository root relative to this module (code/src/config.py)."""
    return Path(__file__).resolve().parent.parent.parent


@dataclass(frozen=True)
class ProjectConfig:
    """Immutable configuration holding all relative-resolved project and dataset paths."""

    project_root: Path = field(default_factory=resolve_project_root)

    @property
    def code_dir(self) -> Path:
        return self.project_root / "code"

    @property
    def dataset_dir(self) -> Path:
        return self.project_root / "dataset"

    @property
    def marketing_requests_csv(self) -> Path:
        return self.dataset_dir / "marketing_requests.csv"

    @property
    def sample_marketing_requests_csv(self) -> Path:
        return self.dataset_dir / "sample_marketing_requests.csv"

    @property
    def sample_output_csv(self) -> Path:
        return self.dataset_dir / "sample_output.csv"

    @property
    def output_template_csv(self) -> Path:
        return self.dataset_dir / "output.csv"

    @property
    def output_csv(self) -> Path:
        return self.project_root / "output.csv"

    @property
    def output_json_guide_md(self) -> Path:
        return self.dataset_dir / "output_json.md"

    @property
    def campaign_briefs_dir(self) -> Path:
        return self.dataset_dir / "campaign_briefs"

    @property
    def media_dir(self) -> Path:
        return self.dataset_dir / "media"

    @property
    def traces_dir(self) -> Path:
        return self.code_dir / "traces"

    @property
    def evaluation_dir(self) -> Path:
        return self.code_dir / "evaluation"

    @property
    def evaluation_md(self) -> Path:
        return self.evaluation_dir / "evaluation.md"

    @property
    def usage_report_md(self) -> Path:
        return self.evaluation_dir / "usage_report.md"

    @property
    def media_cache_json(self) -> Path:
        return self.code_dir / ".cache" / "media_vision_cache.json"

    @property
    def gemini_model(self) -> str:
        load_dotenv(dotenv_path=self.project_root / ".env", override=False)
        return os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    @property
    def gemini_complex_model(self) -> str:
        load_dotenv(dotenv_path=self.project_root / ".env", override=False)
        return os.getenv("GEMINI_COMPLEX_MODEL", self.gemini_model)

    @property
    def gemini_vision_model(self) -> str:
        load_dotenv(dotenv_path=self.project_root / ".env", override=False)
        return os.getenv("GEMINI_VISION_MODEL", self.gemini_model)

    @property
    def sqlite_databases(self) -> Mapping[str, Path]:
        return {
            name: self.dataset_dir / filename
            for name, filename in SQLITE_DATABASE_FILENAMES.items()
        }

    @property
    def ads_db(self) -> Path:
        return self.sqlite_databases["ads"]

    @property
    def case_scopes_db(self) -> Path:
        return self.sqlite_databases["case_scopes"]

    @property
    def delivery_report_db(self) -> Path:
        return self.sqlite_databases["delivery_report"]

    @property
    def outcome_reports_db(self) -> Path:
        return self.sqlite_databases["outcome_reports"]

    @property
    def secondary_reports_db(self) -> Path:
        return self.sqlite_databases["secondary_reports"]

    @property
    def ad_limits_db(self) -> Path:
        return self.sqlite_databases["ad_limits"]

    @property
    def ab_tests_db(self) -> Path:
        return self.sqlite_databases["ab_tests"]

    @property
    def video_segment_metrics_db(self) -> Path:
        return self.sqlite_databases["video_segment_metrics"]

    def validate(self) -> None:
        """Validate that all required directories, CSVs, and SQLite databases exist."""
        required_dirs = [
            ("project_root", self.project_root),
            ("code_dir", self.code_dir),
            ("dataset_dir", self.dataset_dir),
            ("campaign_briefs_dir", self.campaign_briefs_dir),
            ("media_dir", self.media_dir),
        ]
        for label, path in required_dirs:
            if not path.is_dir():
                raise FileNotFoundError(f"Required directory '{label}' not found: {path}")

        required_files = [
            ("marketing_requests_csv", self.marketing_requests_csv),
            ("sample_marketing_requests_csv", self.sample_marketing_requests_csv),
            ("sample_output_csv", self.sample_output_csv),
            ("output_template_csv", self.output_template_csv),
            ("output_json_guide_md", self.output_json_guide_md),
        ]
        for db_name, db_path in self.sqlite_databases.items():
            required_files.append((f"{db_name}_db", db_path))

        for label, path in required_files:
            if not path.is_file():
                raise FileNotFoundError(f"Required file '{label}' not found: {path}")

        brief_files = list(self.campaign_briefs_dir.glob("*.md"))
        if not brief_files:
            raise FileNotFoundError(
                f"No campaign brief markdown files found in: {self.campaign_briefs_dir}"
            )


def get_config(project_root: Path | None = None, validate: bool = True) -> ProjectConfig:
    """Create and optionally validate a ProjectConfig instance."""
    cfg = ProjectConfig(project_root=project_root or resolve_project_root())
    if validate:
        cfg.validate()
    return cfg
