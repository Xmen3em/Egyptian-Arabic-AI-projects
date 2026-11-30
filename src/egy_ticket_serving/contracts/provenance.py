"""Source-approval contracts; no network collection is implemented here."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, HttpUrl


class Redistribution(StrEnum):
    ALLOWED = "allowed"
    DENY = "deny"
    DERIVED_ONLY = "derived_only"


class SourceApproval(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(pattern=r"^[a-z][a-z0-9_-]+$")
    url: HttpUrl
    owner: str = Field(min_length=1)
    license: str = Field(min_length=1)
    retrieved_at: str | None = None
    redistribution: Redistribution
    approved: bool
    approval_note: str = Field(min_length=1)


def approved_for_fetch(source: SourceApproval) -> bool:
    license_name = source.license.strip().casefold()
    return source.approved and license_name not in {
        "", "unknown", "unclear", "unlicensed", "all rights reserved", "no derivatives",
    }
