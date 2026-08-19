from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from origami_pdf.run_coordinator import initial_run_job
from origami_pdf.run_request import (
    PrivacySettings,
    RunRequest,
    default_run_request,
    parse_run_request,
    read_run_request,
    write_run_request,
)

DOCUMENT_ID = hashlib.sha256(b"run-request-v2-source").hexdigest()


def canonical_sha256(payload: dict[str, object]) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def request_payload() -> dict[str, object]:
    return default_run_request(
        document_id=DOCUMENT_ID,
        page_count=114,
    ).model_dump(mode="json")


@pytest.mark.parametrize(
    ("privacy", "expected"),
    [
        ({}, "none"),
        ({"allow_bounded_crop_uploads": False}, "none"),
        ({"allow_bounded_crop_uploads": True}, "crops"),
        ({"bounded_crop_upload_acknowledged": False}, "none"),
        ({"bounded_crop_upload_acknowledged": True}, "crops"),
        (
            {
                "allow_bounded_crop_uploads": False,
                "bounded_crop_upload_acknowledged": True,
            },
            "none",
        ),
        (
            {
                "allow_bounded_crop_uploads": True,
                "bounded_crop_upload_acknowledged": False,
            },
            "crops",
        ),
    ],
)
def test_v1_permission_migration_preserves_exact_precedence(
    privacy: dict[str, object], expected: str
) -> None:
    payload = request_payload()
    payload["schema_version"] = 1
    payload.pop("vision_input_mode")
    payload["privacy"] = {
        **privacy,
        "non_zdr_route_acknowledged": False,
        "acknowledged_by": "legacy operator",
        "acknowledged_at": "2026-08-17T12:00:00Z",
    }

    migrated = parse_run_request(json.dumps(payload))

    assert migrated.schema_version == 2
    assert migrated.vision_input_mode == "crops"
    assert migrated.privacy.vision_upload_scope == expected
    assert migrated.model_dump(mode="json")["privacy"] == {
        "vision_upload_scope": expected
    }


@pytest.mark.parametrize(
    "privacy",
    [
        {"allow_bounded_crop_uploads": None},
        {"bounded_crop_upload_acknowledged": None},
        {"allow_bounded_crop_uploads": "yes"},
        {
            "allow_bounded_crop_uploads": True,
            "bounded_crop_upload_acknowledged": None,
        },
    ],
)
def test_v1_rejects_every_present_null_or_non_boolean_permission(
    privacy: dict[str, object],
) -> None:
    payload = request_payload()
    payload["schema_version"] = 1
    payload.pop("vision_input_mode")
    payload["privacy"] = privacy
    with pytest.raises(ValueError, match="must be a boolean"):
        parse_run_request(json.dumps(payload))


def test_v1_file_reader_and_writer_migrate_then_write_only_v2(tmp_path: Path) -> None:
    payload = request_payload()
    payload["schema_version"] = 1
    payload.pop("vision_input_mode")
    payload["privacy"] = {"allow_bounded_crop_uploads": True}
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps(payload), encoding="utf-8")

    migrated = read_run_request(legacy)
    current = tmp_path / "current.json"
    assert write_run_request(current, migrated) is True
    persisted = json.loads(current.read_text(encoding="utf-8"))

    assert persisted["schema_version"] == 2
    assert persisted["privacy"] == {"vision_upload_scope": "crops"}
    legacy_identity_payload = {
        key: value for key, value in payload.items() if key != "model_snapshots"
    }
    assert migrated.request_sha256() == canonical_sha256(legacy_identity_payload)
    assert migrated.latest_request_sha256() != migrated.request_sha256()
    assert initial_run_job(migrated).request_sha256 == migrated.request_sha256()
    assert (
        initial_run_job(migrated, latest_identity=True).request_sha256
        == migrated.latest_request_sha256()
    )
    assert persisted["vision_input_mode"] == "crops"
    assert not {
        "allow_bounded_crop_uploads",
        "bounded_crop_upload_acknowledged",
        "non_zdr_route_acknowledged",
        "acknowledged_by",
        "acknowledged_at",
    } & set(persisted["privacy"])
    restored = read_run_request(current)
    assert restored.request_sha256() == migrated.latest_request_sha256()


def test_v1_migration_drops_only_named_metadata() -> None:
    payload = request_payload()
    payload["schema_version"] = 1
    payload["privacy"] = {
        "bounded_crop_upload_acknowledged": False,
        "unexpected_acknowledgement": "must not disappear",
    }

    with pytest.raises(ValidationError, match="unexpected_acknowledgement"):
        parse_run_request(json.dumps(payload))


def test_v2_rejects_mixed_or_legacy_permission_fields() -> None:
    payload = request_payload()
    payload["privacy"] = {
        "vision_upload_scope": "crops_and_full_pages",
        "allow_bounded_crop_uploads": True,
    }
    with pytest.raises(ValueError, match="may not mix"):
        parse_run_request(json.dumps(payload))

    payload["privacy"] = {"allow_bounded_crop_uploads": True}
    with pytest.raises(ValidationError, match="allow_bounded_crop_uploads"):
        parse_run_request(json.dumps(payload))


def test_privacy_defaults_none_and_full_page_benchmark_is_not_an_ordinary_mode() -> (
    None
):
    request = default_run_request(document_id=DOCUMENT_ID, page_count=114)
    assert request.privacy == PrivacySettings(vision_upload_scope="none")
    assert request.vision_input_mode == "crops"

    payload = request_payload()
    payload["vision_input_mode"] = "full_page_benchmark"
    with pytest.raises(ValidationError, match="vision_input_mode"):
        RunRequest.model_validate(payload)


def test_scope_and_ordinary_mode_enter_request_identity() -> None:
    request = default_run_request(document_id=DOCUMENT_ID, page_count=114)
    full_pages = request.model_copy(
        update={"privacy": PrivacySettings(vision_upload_scope="crops_and_full_pages")}
    )
    adaptive = full_pages.model_copy(update={"vision_input_mode": "adaptive"})

    assert request.request_sha256() != full_pages.request_sha256()
    assert full_pages.request_sha256() != adaptive.request_sha256()
