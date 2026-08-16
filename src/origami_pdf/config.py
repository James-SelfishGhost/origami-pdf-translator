"""Core pipeline configuration."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class PipelineConfig(BaseModel):
    """Configuration shared by local inspect and render stages."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    run_root: Path = Path("runs")
    dpi: int = Field(default=300, gt=0)
