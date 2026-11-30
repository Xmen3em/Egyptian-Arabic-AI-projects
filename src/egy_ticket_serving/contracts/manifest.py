"""Versioned dataset manifest contracts."""

from pydantic import BaseModel, ConfigDict, Field


class DatasetManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_version: str
    policy_version: str
    records_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    split_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_registry_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: str
    reviewer_count: int = Field(ge=0)
    complete_splits: list[str]
    scenario_splits: dict[str, str] = Field(default_factory=dict)
    near_duplicate_candidates: list[dict[str, str]] = Field(default_factory=list)
