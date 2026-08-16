from __future__ import annotations

import pytest
from pydantic import ValidationError

from origami_pdf.translation import (
    GlossaryEntry,
    GlossarySource,
    TranslationArtifact,
    TranslationBatchResult,
    TranslationContext,
    TranslationItem,
    TranslationRequest,
    TranslationResult,
    TranslatorProvenance,
    translation_cache_key,
)


def request_for_key(
    *,
    text: str = "谷折り",
    step: str = "1",
    english_term: str = "valley fold",
) -> TranslationRequest:
    return TranslationRequest(
        items=[
            TranslationItem(
                region_id="p1-r1",
                source_text=text,
                preserve_tokens=["12 cm"],
            )
        ],
        context=TranslationContext(page_index=0, step_number=step),
        glossary=[
            GlossaryEntry(
                source_term="谷折り",
                english=english_term,
                status="accepted",
                sources=[
                    GlossarySource(
                        page_index=0,
                        region_id="p1-r1",
                        evidence_text="谷折り",
                    )
                ],
            )
        ],
    )


def test_cache_key_is_deterministic_and_sensitive_to_meaning_and_routing() -> None:
    baseline_request = request_for_key()
    baseline = translation_cache_key(
        baseline_request,
        model="provider/model-a",
        prompt_version="v1",
        privacy_settings={"zdr": True, "plugins": False, "tools": False},
    )
    assert baseline == translation_cache_key(
        request_for_key(),
        model="provider/model-a",
        prompt_version="v1",
        privacy_settings={"tools": False, "plugins": False, "zdr": True},
    )
    variants = [
        translation_cache_key(
            request_for_key(text="山折り"),
            model="provider/model-a",
            prompt_version="v1",
        ),
        translation_cache_key(
            request_for_key(step="2"),
            model="provider/model-a",
            prompt_version="v1",
        ),
        translation_cache_key(
            request_for_key(english_term="fold inward"),
            model="provider/model-a",
            prompt_version="v1",
        ),
        translation_cache_key(
            baseline_request,
            model="provider/model-b",
            prompt_version="v1",
        ),
        translation_cache_key(
            baseline_request,
            model="provider/model-a",
            prompt_version="v2",
        ),
        translation_cache_key(
            baseline_request,
            model="provider/model-a",
            prompt_version="v1",
            privacy_settings={"zdr": False, "plugins": False, "tools": False},
        ),
    ]
    assert all(key != baseline for key in variants)
    assert len(set(variants)) == len(variants)


def test_cache_key_binds_both_ocr_source_identities() -> None:
    request = request_for_key()
    first = translation_cache_key(
        request,
        model="provider/model",
        prompt_version="v1",
        document_id="a" * 64,
        source_image_sha256="b" * 64,
    )
    assert first != translation_cache_key(
        request,
        model="provider/model",
        prompt_version="v1",
        document_id="c" * 64,
        source_image_sha256="b" * 64,
    )
    assert first != translation_cache_key(
        request,
        model="provider/model",
        prompt_version="v1",
        document_id="a" * 64,
        source_image_sha256="d" * 64,
    )
    with pytest.raises(ValueError, match="supplied together"):
        translation_cache_key(
            request,
            model="provider/model",
            prompt_version="v1",
            document_id="a" * 64,
        )


def test_cache_key_uses_image_digest_without_embedding_image() -> None:
    request = TranslationRequest(
        items=[TranslationItem(region_id="r1", source_text="折る")],
        context=TranslationContext(page_index=0),
        image_data_urls=["data:image/png;base64,aW1hZ2U="],
    )
    key = translation_cache_key(request, model="provider/model", prompt_version="v1")
    assert len(key) == 64
    assert "aW1hZ2U=" not in key


def test_strict_models_reject_coercion_and_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        TranslationContext(page_index="0")
    with pytest.raises(ValidationError):
        TranslationItem(region_id="r1", source_text="折る", unexpected=True)


def test_request_rejects_duplicate_region_ids() -> None:
    with pytest.raises(ValidationError, match="region IDs must be unique"):
        TranslationRequest(
            items=[
                TranslationItem(region_id="r1", source_text="折る"),
                TranslationItem(region_id="r1", source_text="開く"),
            ],
            context=TranslationContext(page_index=0),
        )


def test_batch_rejects_missing_translation_results() -> None:
    provenance = TranslatorProvenance(
        requested_model="provider/model",
        resolved_model="provider/model-version",
        provider="provider",
        prompt_version="v1",
    )
    result = TranslationResult(
        region_id="r1",
        source_text="折る",
        english="Fold.",
        glossary_terms=[],
        preserve_tokens=[],
        confidence="high",
        ambiguities=[],
        needs_review=False,
        review_reason=None,
        translator=provenance,
    )
    with pytest.raises(ValidationError, match=r"missing=\['r2'\]"):
        TranslationBatchResult(
            requested_region_ids=["r1", "r2"],
            results=[result],
            provenance=provenance,
        )


def test_translation_artifact_requires_both_source_identities() -> None:
    provenance = TranslatorProvenance(
        requested_model="provider/model",
        resolved_model="provider/model-version",
        provider="provider",
        prompt_version="v1",
    )
    result = TranslationResult(
        region_id="r1",
        source_text="折る",
        english="Fold.",
        glossary_terms=[],
        preserve_tokens=[],
        confidence="high",
        ambiguities=[],
        needs_review=False,
        review_reason=None,
        translator=provenance,
    )
    batch = TranslationBatchResult(
        requested_region_ids=["r1"],
        results=[result],
        provenance=provenance,
    )
    artifact = TranslationArtifact(
        document_id="a" * 64,
        source_image_sha256="b" * 64,
        request_sha256="c" * 64,
        zdr=True,
        model="provider/model",
        prompt_version="v1",
        page_index=0,
        source_region_ids=["r1"],
        result=batch,
    )
    payload = artifact.model_dump(mode="json")
    assert payload["schema_version"] == 1
    assert payload["document_id"] == "a" * 64
    assert payload["source_image_sha256"] == "b" * 64
    for required_identity in ("document_id", "source_image_sha256"):
        incomplete = dict(payload)
        incomplete.pop(required_identity)
        with pytest.raises(ValidationError):
            TranslationArtifact.model_validate(incomplete)
