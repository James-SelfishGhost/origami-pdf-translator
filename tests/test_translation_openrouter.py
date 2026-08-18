from __future__ import annotations

import json
import threading
import time
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from origami_pdf.translation import (
    DEFAULT_CORRECTIVE_FALLBACK_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    DEFAULT_PROMPT_VERSION,
    DEFAULT_REVIEW_PROMPT_VERSION,
    MAX_ITEM_TEXT_UTF8_BYTES,
    MAX_OUTPUT_TOKENS,
    MAX_REQUEST_ITEMS,
    PINNED_MODEL_PRICING,
    BilledResponse,
    GlossaryEntry,
    GlossarySource,
    ModelPricePolicy,
    OpenRouterSemanticReviewer,
    OpenRouterTranslator,
    TranslationConfigurationError,
    TranslationContext,
    TranslationHTTPError,
    TranslationItem,
    TranslationLengthError,
    TranslationProviderError,
    TranslationRequest,
    TranslationReviewItem,
    TranslationReviewRequest,
    TranslationRouteUnavailableError,
    TranslationSchemaError,
    TranslationTransientProviderError,
    TranslationTransportError,
    TranslatorProvenance,
    translation_cache_key,
)

PROVENANCE_FIXTURE = TranslatorProvenance(
    requested_model="fixture/model",
    resolved_model="fixture/model",
    provider="fixture-provider",
    prompt_version=DEFAULT_PROMPT_VERSION,
)

MODEL = DEFAULT_OPENROUTER_MODEL
API_KEY = "openrouter-test-secret"
IMAGE_BODY = "aW1hZ2UtYm9keQ=="
IMAGE_DATA_URL = f"data:image/png;base64,{IMAGE_BODY}"


def test_default_model_has_immutable_dated_price_metadata() -> None:
    policy = PINNED_MODEL_PRICING[MODEL]
    assert policy.input_usd_per_million_tokens == 2.31
    assert policy.output_usd_per_million_tokens == 7.26
    assert policy.as_of == "2026-08-15"
    assert policy.source.endswith("/z-ai/glm-5.2/endpoints")
    with pytest.raises(TypeError):
        PINNED_MODEL_PRICING[MODEL] = policy  # type: ignore[index]


def test_explicit_policy_overrides_the_project_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    policy = ModelPricePolicy(
        input_usd_per_million_tokens=9.0,
        output_usd_per_million_tokens=18.0,
        source="operator-reviewed",
        as_of="2026-08-18",
    )

    translator = OpenRouterTranslator(model=MODEL, price_policy=policy)

    assert translator.price_policy is policy
    assert translator.price_ceiling is policy


def test_absent_policy_prices_estimates_without_becoming_a_routing_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A disabled ceiling is disabled: pinned pricing stays informational only.

    The project pins prices so cost estimates and unmetered-response accounting
    have a basis. That basis must never leak onto the wire as a
    ``provider.max_price`` the operator never asked for, because an implicit
    ceiling silently removes every provider above it from routing.
    """

    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    translator = OpenRouterTranslator(model=MODEL)

    assert translator.price_ceiling is None
    assert translator.price_policy is PINNED_MODEL_PRICING[MODEL]


def test_default_prompt_version_tracks_milestone_two_contract() -> None:
    assert DEFAULT_PROMPT_VERSION == "origami-translation-v7"


def test_supported_models_have_dated_pinned_price_metadata() -> None:
    assert set(PINNED_MODEL_PRICING) == {
        "openai/gpt-5.6-terra",
        "deepseek/deepseek-v4-flash-0731",
        "deepseek/deepseek-v4-pro-0813",
        "z-ai/glm-5.2",
    }
    flash = PINNED_MODEL_PRICING["deepseek/deepseek-v4-flash-0731"]
    glm = PINNED_MODEL_PRICING["z-ai/glm-5.2"]
    assert (
        flash.input_usd_per_million_tokens,
        flash.output_usd_per_million_tokens,
    ) == (0.28, 0.56)
    assert (
        glm.input_usd_per_million_tokens,
        glm.output_usd_per_million_tokens,
    ) == (2.31, 7.26)
    assert all(
        PINNED_MODEL_PRICING[model].as_of == "2026-08-15"
        for model in (
            "deepseek/deepseek-v4-flash-0731",
            "deepseek/deepseek-v4-pro-0813",
            "z-ai/glm-5.2",
        )
    )
    assert "~deepseek/deepseek-v4-flash-latest" not in PINNED_MODEL_PRICING


def test_corrective_fallback_has_immutable_dated_price_identity() -> None:
    policy = PINNED_MODEL_PRICING[DEFAULT_CORRECTIVE_FALLBACK_MODEL]
    assert DEFAULT_CORRECTIVE_FALLBACK_MODEL == "openai/gpt-5.6-terra"
    assert (
        policy.input_usd_per_million_tokens,
        policy.output_usd_per_million_tokens,
    ) == (1.0, 6.0)
    assert policy.as_of == "2026-08-16"
    assert policy.source.endswith("/openai/gpt-5.6-terra/endpoints")


def make_request(
    *, two_items: bool = False, image: bool = False, region_prefix: str = "p001"
) -> TranslationRequest:
    items = [
        TranslationItem(
            region_id=f"{region_prefix}-r0001",
            source_text="Aを谷折りする",
            preserve_tokens=["A"],
            reading_order=1,
            ocr_confidence=0.98,
        )
    ]
    if two_items:
        items.append(
            TranslationItem(
                region_id=f"{region_prefix}-r0002",
                source_text="裏返す",
                preserve_tokens=[],
                reading_order=2,
                ocr_confidence=0.96,
            )
        )
    return TranslationRequest(
        items=items,
        context=TranslationContext(
            page_index=0,
            step_number="3",
            page_title="Basic folds",
            preceding_text=["Begin with the colored side down."],
            following_text=["Open the flap."],
        ),
        glossary=[
            GlossaryEntry(
                source_term="谷折り",
                normalized_variants=["谷折"],
                english="valley fold",
                part_of_speech="noun",
                sources=[
                    GlossarySource(
                        page_index=0,
                        region_id="p000-r0004",
                        evidence_text="谷折り",
                    )
                ],
                status="accepted",
            )
        ],
        image_data_urls=[IMAGE_DATA_URL] if image else [],
    )


def model_result(
    *,
    region_id: str = "p001-r0001",
    english: str = "Valley-fold point A.",
) -> dict[str, object]:
    return {
        "region_id": region_id,
        "english": english,
        "glossary_terms": ["谷折り"] if region_id == "p001-r0001" else [],
        "confidence": "high",
        "ambiguities": [],
        "needs_review": False,
        "review_reason": None,
    }


def openrouter_response(results: list[dict[str, object]]) -> dict[str, Any]:
    return {
        "id": "gen-123",
        "object": "chat.completion",
        "created": 1786838400,
        "model": "example/resolved-model-2026-08",
        "provider": "ExampleProvider",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": json.dumps({"results": results}, ensure_ascii=False),
                },
            }
        ],
        "usage": {
            "prompt_tokens": 101,
            "completion_tokens": 37,
            "total_tokens": 138,
            "cost": 0.0012,
            "cost_details": {"upstream_inference_cost": 0.001},
            "prompt_tokens_details": {"cached_tokens": 12},
        },
        "cost": 0.0013,
    }


def test_request_enforces_zdr_strict_schema_and_local_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    captured: dict[str, object] = {}
    clock = iter((10.0, 10.25))

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers["Authorization"]
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=openrouter_response([model_result()]))

    translator = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        allow_image_upload=True,
        monotonic=lambda: next(clock),
    )
    result = translator.translate(make_request(image=True))

    assert captured["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert captured["authorization"] == f"Bearer {API_KEY}"
    assert result.latency_seconds == 0.25
    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["model"] == MODEL
    assert payload["provider"] == {
        "zdr": True,
        "require_parameters": True,
        "sort": "throughput",
    }
    assert payload["temperature"] == 0.0
    assert payload["stream"] is False
    assert payload["reasoning"] == {"effort": "minimal", "exclude": True}
    assert "plugins" not in payload
    assert "tools" not in payload
    response_format = payload["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    schema = response_format["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["results"]
    user_content = payload["messages"][1]["content"]
    assert user_content[0]["type"] == "text"
    assert user_content[1] == {
        "type": "image_url",
        "image_url": {"url": IMAGE_DATA_URL},
    }
    prompt_request = json.loads(user_content[0]["text"])
    assert prompt_request["context"]["page_index"] == 0
    assert prompt_request["context"]["step_number"] == "3"
    assert "image_data_urls" not in prompt_request
    assert set(prompt_request["glossary"][0]) == {
        "english",
        "normalized_variants",
        "part_of_speech",
        "source_term",
    }
    assert "sources" not in prompt_request["glossary"][0]
    assert "status" not in prompt_request["glossary"][0]
    assert "notes" not in prompt_request["glossary"][0]
    result_schema = schema["$defs"]["_ModelResult"]
    assert "source_text" not in result_schema["properties"]
    assert "preserve_tokens" not in result_schema["properties"]
    assert "Echo source_text" not in payload["messages"][0]["content"]


def test_translation_schema_binds_region_ids_to_the_exact_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A strict provider must not be able to answer with a neighbour's region IDs.

    Neighbouring page context is deliberately supplied, so a generic
    ``region_id: string`` lets a provider answer page 3 with page 2's IDs --
    deterministically, on every epoch of a shared batch, after billing each one.
    The dispatched schema therefore admits exactly the requested IDs and exactly
    as many results as regions were asked for.
    """

    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["raw"] = request.content
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json=openrouter_response(
                [model_result(), model_result(region_id="p001-r0002")]
            ),
        )

    translator = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    translator.translate(make_request(two_items=True))

    payload = captured["payload"]
    assert isinstance(payload, dict)
    schema = payload["response_format"]["json_schema"]["schema"]
    results_schema = schema["properties"]["results"]
    assert results_schema["minItems"] == 2
    assert results_schema["maxItems"] == 2
    result_schema = schema["$defs"]["_ModelResult"]
    region_id_schema = result_schema["properties"]["region_id"]
    assert region_id_schema["type"] == "string"
    assert region_id_schema["enum"] == ["p001-r0001", "p001-r0002"]
    for neighbour in ("p000-r0004", "p002-r0001", "p001-r0003"):
        assert neighbour not in region_id_schema["enum"]
    assert "id" not in result_schema["properties"]
    assert schema["additionalProperties"] is False
    assert result_schema["additionalProperties"] is False
    assert set(result_schema["required"]) == set(result_schema["properties"])
    assert schema["required"] == ["results"]
    # Compact prompt glossaries keep accepted terminology but omit review-only
    # source-region provenance; the response schema still excludes neighbour IDs.
    assert "谷折り".encode() in captured["raw"]  # type: ignore[operator]
    assert b"p000-r0004" not in captured["raw"]  # type: ignore[operator]


def test_translation_schema_avoids_keywords_strict_providers_reject(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exactness must never cost routability.

    Ordered ``prefixItems`` with a per-position ``const`` would also pin order,
    but it is outside the strict structured-output subset, and a strict
    validator rejects the entire request on an unsupported keyword. The
    remaining freedom -- a permutation or a duplicate drawn from the requested
    set -- is what the runtime one-to-one gate exists to reject.
    """

    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["raw"] = request.content
        return httpx.Response(200, json=openrouter_response([model_result()]))

    translator = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    translator.translate(make_request())

    raw = captured["raw"]
    assert isinstance(raw, bytes)
    for unsupported in (b"prefixItems", b"allOf", b"uniqueItems", b"contains"):
        assert unsupported not in raw


def test_requested_region_ids_change_payload_and_cache_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bound schema is part of the request, so it must move both identities."""

    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    payloads: dict[str, bytes] = {}

    def dispatch(label: str, request: TranslationRequest) -> None:
        def handler(http_request: httpx.Request) -> httpx.Response:
            payloads[label] = http_request.content
            return httpx.Response(
                200,
                json=openrouter_response(
                    [model_result(region_id=item.region_id) for item in request.items]
                ),
            )

        OpenRouterTranslator(
            model=MODEL,
            client=httpx.Client(transport=httpx.MockTransport(handler)),
        ).translate(request)

    page_one = make_request()
    page_three = make_request(region_prefix="p003")
    dispatch("p001", page_one)
    dispatch("p003", page_three)

    assert payloads["p001"] != payloads["p003"]
    assert {
        label: json.loads(content)["response_format"]["json_schema"]["schema"]["$defs"][
            "_ModelResult"
        ]["properties"]["region_id"]["enum"]
        for label, content in payloads.items()
    } == {"p001": ["p001-r0001"], "p003": ["p003-r0001"]}
    assert translation_cache_key(
        page_one, model=MODEL, prompt_version=DEFAULT_PROMPT_VERSION
    ) != translation_cache_key(
        page_three, model=MODEL, prompt_version=DEFAULT_PROMPT_VERSION
    )


def test_image_request_requires_explicit_benchmark_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    called = False

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json=openrouter_response([model_result()]))

    translator = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(TranslationConfigurationError, match="image uploads"):
        translator.translate(make_request(image=True))
    assert called is False


def test_request_can_disable_zdr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=openrouter_response([model_result()]))

    translator = OpenRouterTranslator(
        model=MODEL,
        zdr=False,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    translator.translate(make_request())

    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["provider"] == {
        "zdr": False,
        "require_parameters": True,
        "sort": "throughput",
    }


def test_only_an_explicit_ceiling_reaches_the_wire_as_provider_max_price(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=openrouter_response([model_result()]))

    def dispatched(price_policy: ModelPricePolicy | None) -> dict[str, Any]:
        translator = OpenRouterTranslator(
            model=MODEL,
            client=httpx.Client(transport=httpx.MockTransport(handler)),
            price_policy=price_policy,
        )
        translator.translate(make_request())
        payload = captured["payload"]
        assert isinstance(payload, dict)
        provider = payload["provider"]
        assert isinstance(provider, dict)
        return provider

    default_provider = dispatched(None)
    assert "max_price" not in default_provider
    assert default_provider["require_parameters"] is True

    ceiling = dispatched(
        ModelPricePolicy(
            input_usd_per_million_tokens=4.0,
            output_usd_per_million_tokens=12.0,
            source="operator-reviewed",
            as_of="2026-08-18",
        )
    )
    # The operator's numbers, not the project's pinned ones.
    assert ceiling["max_price"] == {"prompt": 4.0, "completion": 12.0}


def test_measured_cost_wins_and_pinned_pricing_backs_an_unmetered_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removing the routing ceiling must not remove cost accounting."""

    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    metered = openrouter_response([model_result()])
    unmetered = openrouter_response([model_result()])
    del unmetered["cost"]
    usage = unmetered["usage"]
    assert isinstance(usage, dict)
    del usage["cost"]
    bodies = iter((metered, unmetered))

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(bodies))

    translator = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    assert translator.price_ceiling is None
    assert translator.translate(make_request()).cost == 0.0013

    policy = PINNED_MODEL_PRICING[MODEL]
    assert translator.translate(make_request()).cost == pytest.approx(
        (
            101 * policy.input_usd_per_million_tokens
            + 37 * policy.output_usd_per_million_tokens
        )
        / 1_000_000
    )


def test_success_retains_allowlisted_provenance_usage_and_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=openrouter_response([model_result()]))

    translator = OpenRouterTranslator(
        model=MODEL,
        prompt_version="prompt-v7",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    batch = translator.translate(make_request())

    assert batch.requested_region_ids == ["p001-r0001"]
    assert [result.region_id for result in batch.results] == ["p001-r0001"]
    assert batch.results[0].source_text == "Aを谷折りする"
    assert batch.results[0].preserve_tokens == ["A"]
    assert batch.response_id == "gen-123"
    assert batch.created == 1786838400
    assert batch.provenance.requested_model == MODEL
    assert batch.provenance.resolved_model == "example/resolved-model-2026-08"
    assert batch.provenance.provider == "ExampleProvider"
    assert batch.provenance.prompt_version == "prompt-v7"
    assert batch.results[0].translator == batch.provenance
    assert batch.usage is not None
    assert batch.usage.requests == 1
    assert batch.usage.prompt_tokens == 101
    assert batch.usage.completion_tokens == 37
    assert batch.usage.total_tokens == 138
    assert batch.usage.cost == 0.0012
    # A provider that reports no reasoning token count leaves it unknown.
    assert batch.usage.reasoning_tokens is None
    assert batch.cost == 0.0013
    persisted = batch.model_dump(mode="json")
    assert set(persisted["usage"]) == {
        "requests",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "reasoning_tokens",
        "cost",
    }
    assert "response_metadata" not in persisted


def test_estimate_uses_the_exact_dispatched_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=openrouter_response([model_result()]))

    translator = OpenRouterTranslator(
        model=MODEL,
        max_tokens=257,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    request = make_request()
    estimate = translator.estimate_request_cost(request)
    translator.translate(request)

    serialized = json.dumps(
        captured["payload"],
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    policy = PINNED_MODEL_PRICING[MODEL]
    assert (
        estimate
        == (
            len(serialized) * policy.input_usd_per_million_tokens
            + 257 * policy.output_usd_per_million_tokens
        )
        / 1_000_000
    )


def test_unaccepted_glossary_term_from_model_is_escalated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    def handler(_: httpx.Request) -> httpx.Response:
        result = model_result()
        result["glossary_terms"] = ["valley fold"]
        return httpx.Response(200, json=openrouter_response([result]))

    translator = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    translated = translator.translate(make_request()).results[0]
    assert translated.glossary_terms == []
    assert translated.needs_review is True
    assert translated.review_reason == (
        "model reported unaccepted glossary terms: valley fold"
    )


def test_malformed_structured_json_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    def handler(_: httpx.Request) -> httpx.Response:
        body = openrouter_response([model_result()])
        body["choices"][0]["message"]["content"] = "{not-json"
        return httpx.Response(200, json=body)

    translator = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(TranslationSchemaError, match="malformed at line 1, column 2"):
        translator.translate(make_request())


def test_missing_region_id_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=openrouter_response([model_result()]))

    translator = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(TranslationSchemaError, match=r"missing=\['p001-r0002'\]"):
        translator.translate(make_request(two_items=True))


def test_translation_normalizes_irrelevant_review_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    model_output = model_result()
    model_output["review_reason"] = "No concerns after all."
    body = openrouter_response([model_output])
    translator = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
        ),
    )

    result = translator.translate(make_request())

    assert result.results[0].needs_review is False
    assert result.results[0].review_reason is None


def test_translation_promotes_unflagged_low_confidence_to_review(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    model_output = model_result()
    model_output["confidence"] = "low"
    body = openrouter_response([model_output])
    translator = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
        ),
    )

    result = translator.translate(make_request())

    assert result.results[0].needs_review is True
    assert result.results[0].review_reason == (
        "model reported ambiguity or low confidence"
    )


def test_local_preserve_tokens_must_appear_in_english(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=openrouter_response([model_result(english="Valley-fold the point.")]),
        )

    translator = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(TranslationSchemaError, match="omitted preserve tokens"):
        translator.translate(make_request())


def test_model_controlled_identity_echo_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    def handler(_: httpx.Request) -> httpx.Response:
        changed = model_result()
        changed["source_text"] = "別の原文"
        return httpx.Response(200, json=openrouter_response([changed]))

    translator = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(TranslationSchemaError, match="schema validation"):
        translator.translate(make_request())


def test_authoritative_source_allows_local_whitespace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    request = make_request()
    source_item = request.items[0].model_copy(update={"source_text": "Aを\n谷折りする"})
    request = request.model_copy(update={"items": [source_item]})

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=openrouter_response([model_result()]))

    translator = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = translator.translate(request)

    assert result.results[0].source_text == "Aを\n谷折りする"


def test_http_error_is_precise_and_redacts_secret_and_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={
                "error": {
                    "code": 429,
                    "type": "rate_limit",
                    "message": f"key={API_KEY}; payload={IMAGE_DATA_URL}",
                }
            },
        )

    translator = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        allow_image_upload=True,
    )
    with pytest.raises(TranslationHTTPError) as caught:
        translator.translate(make_request(image=True))
    message = str(caught.value)
    assert "OpenRouter HTTP 429" in message
    assert "code=429" in message
    assert "type=rate_limit" in message
    assert API_KEY not in message
    assert IMAGE_BODY not in message
    assert "<redacted-api-key>" in message
    assert "<redacted-image-data>" in message


@pytest.mark.parametrize(
    ("detail", "route_unavailable"),
    [
        ("No endpoints found that can handle the requested parameters", True),
        ("No endpoints found that can handle the requested parameters.", False),
        ("No endpoints found that satisfy the max price for this request", False),
        ("No endpoints found for this model", False),
    ],
)
def test_only_the_exact_route_failure_detail_is_transient(
    monkeypatch: pytest.MonkeyPatch,
    detail: str,
    route_unavailable: bool,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={"error": {"code": 404, "message": detail}},
        )

    translator = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(TranslationHTTPError) as caught:
        translator.translate(make_request())

    expected_type = (
        TranslationRouteUnavailableError if route_unavailable else TranslationHTTPError
    )
    assert type(caught.value) is expected_type
    assert caught.value.status_code == 404


def test_max_price_route_failure_names_the_ceiling_that_was_actually_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={
                "error": {
                    "code": 404,
                    "message": "No endpoints found that satisfy the max price for this request",
                }
            },
        )

    def route_failure(price_policy: ModelPricePolicy | None) -> str:
        translator = OpenRouterTranslator(
            model=MODEL,
            client=httpx.Client(transport=httpx.MockTransport(handler)),
            zdr=True,
            price_policy=price_policy,
        )
        with pytest.raises(TranslationHTTPError) as caught:
            translator.translate(make_request())
        return str(caught.value)

    explicit = route_failure(
        ModelPricePolicy(
            input_usd_per_million_tokens=2.31,
            output_usd_per_million_tokens=7.26,
        )
    )
    assert "provider.max_price prompt=2.31 and completion=7.26" in explicit
    assert "provider.zdr=true" in explicit
    assert "Advanced settings" in explicit

    # No ceiling was configured, so the guidance must not invent one the
    # operator could go looking for in the request they actually sent.
    without_ceiling = route_failure(None)
    assert "The request sent no provider.max_price ceiling" in without_ceiling
    assert "prompt=2.31" not in without_ceiling
    assert "provider.zdr=true" in without_ceiling


def test_absent_api_key_and_model_fail_before_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(TranslationConfigurationError, match="OPENROUTER_API_KEY"):
        OpenRouterTranslator(model=MODEL)

    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    with pytest.raises(
        TranslationConfigurationError, match="explicit OpenRouter model"
    ):
        OpenRouterTranslator(model="")
    with pytest.raises(TranslationConfigurationError, match="max_tokens"):
        OpenRouterTranslator(model=MODEL, max_tokens=MAX_OUTPUT_TOKENS + 1)


def test_remote_image_urls_are_rejected_without_echoing_input() -> None:
    remote = "https://private.example/scans/page-1.png"
    with pytest.raises(ValidationError) as caught:
        TranslationRequest(
            items=[TranslationItem(region_id="r1", source_text="折る")],
            context=TranslationContext(page_index=0),
            image_data_urls=[remote],
        )
    assert "base64 data URLs" in str(caught.value)
    assert remote not in str(caught.value)


@pytest.mark.parametrize(
    ("finish_reason", "error_type"),
    [
        ("length", TranslationLengthError),
        ("error", TranslationTransientProviderError),
        ("content_filter", TranslationProviderError),
    ],
)
def test_non_success_finish_reason_is_rejected_before_parsing(
    monkeypatch: pytest.MonkeyPatch,
    finish_reason: str,
    error_type: type[TranslationProviderError],
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    def handler(_: httpx.Request) -> httpx.Response:
        body = openrouter_response([model_result()])
        body["choices"][0]["finish_reason"] = finish_reason
        body["choices"][0]["message"]["content"] = "{truncated"
        return httpx.Response(200, json=body)

    translator = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(error_type, match=finish_reason):
        translator.translate(make_request())

    drained = translator.drain_billed_failures()
    assert len(drained) == 1
    assert drained[0].billed.response_id == "gen-123"
    assert drained[0].billed.usage is not None
    assert drained[0].billed.usage.total_tokens == 138
    assert drained[0].billed.cost == 0.0013
    assert f"finish_reason={finish_reason}" in drained[0].reason


def test_model_refusal_is_billed_but_not_transient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    def handler(_: httpx.Request) -> httpx.Response:
        body = openrouter_response([model_result()])
        body["choices"][0]["message"]["refusal"] = "request refused by policy"
        return httpx.Response(200, json=body)

    translator = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(TranslationProviderError, match="refused") as raised:
        translator.translate(make_request())

    assert not isinstance(raised.value, TranslationTransientProviderError)
    drained = translator.drain_billed_failures()
    assert len(drained) == 1
    assert drained[0].billed.response_id == "gen-123"
    assert drained[0].billed.cost == 0.0013
    assert "request refused by policy" in drained[0].reason


def test_oversized_requests_make_no_http_call_and_costly_requests_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=openrouter_response([model_result()]))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    translator = OpenRouterTranslator(model=MODEL, client=client)
    oversized = make_request()
    oversized_item = oversized.items[0].model_copy(
        update={"source_text": "x" * (MAX_ITEM_TEXT_UTF8_BYTES + 1)}
    )
    too_many_items = TranslationRequest(
        items=[
            TranslationItem(region_id=f"r{index}", source_text="折る")
            for index in range(MAX_REQUEST_ITEMS + 1)
        ],
        context=TranslationContext(page_index=0),
    )
    with pytest.raises(TranslationConfigurationError, match="item limit"):
        translator.translate(too_many_items)

    oversized = oversized.model_copy(update={"items": [oversized_item]})
    with pytest.raises(TranslationConfigurationError, match="byte limit"):
        translator.translate(oversized)

    assert calls == 0

    expensive = OpenRouterTranslator(
        model="example/unpriced",
        client=client,
        allow_unpriced_model=True,
        price_policy=ModelPricePolicy(
            input_usd_per_million_tokens=1_000.0,
            output_usd_per_million_tokens=1_000.0,
        ),
        max_tokens=MAX_OUTPUT_TOKENS,
    )
    request = make_request()
    assert expensive.estimate_request_cost(request) > 1.0
    batch = expensive.translate(request)
    assert batch.cost == 0.0013
    assert calls == 1


def test_unpriced_model_requires_explicit_opt_in_price_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=openrouter_response([model_result()]))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(TranslationConfigurationError, match="no pinned price"):
        OpenRouterTranslator(model="example/unpriced", client=client)
    with pytest.raises(TranslationConfigurationError, match="requires a price policy"):
        OpenRouterTranslator(
            model="example/unpriced",
            client=client,
            allow_unpriced_model=True,
        )

    translator = OpenRouterTranslator(
        model="example/unpriced",
        client=client,
        allow_unpriced_model=True,
        price_policy=ModelPricePolicy(
            input_usd_per_million_tokens=1.0,
            output_usd_per_million_tokens=1.0,
        ),
        max_tokens=1,
    )
    translator.translate(make_request())
    assert calls == 1


def make_review_request(*, two_items: bool = False) -> TranslationReviewRequest:
    items = [
        TranslationReviewItem(
            region_id="p001-r0001",
            source_text="Aを谷折りする",
            draft_english="Valley-fold point A.",
            preserve_tokens=["A"],
            reading_order=1,
            draft_confidence="high",
            draft_needs_review=False,
        )
    ]
    if two_items:
        items.append(
            TranslationReviewItem(
                region_id="p001-r0002",
                source_text="裏返す",
                draft_english="Turn it over.",
                reading_order=2,
                draft_confidence="high",
                draft_needs_review=False,
            )
        )
    return TranslationReviewRequest(
        items=items,
        context=TranslationContext(
            page_index=0,
            step_number="3",
            page_title="Basic folds",
            preceding_text=["Begin with the colored side down."],
            following_text=["Open the flap."],
        ),
        glossary=make_request().glossary,
    )


def review_outcome(
    *,
    region_id: str = "p001-r0001",
    disposition: str = "accepted",
    corrected_english: str | None = None,
    severity: str = "info",
    rationale: str | None = None,
    critical_errors: list[dict[str, str]] | None = None,
    failed: tuple[str, ...] = (),
) -> dict[str, object]:
    criteria = (
        "source_meaning_preserved",
        "fold_type_and_direction",
        "reference_point_or_edge",
        "layer_repetition_and_symmetry",
        "measurements_and_labels_preserved",
        "terminology_consistency",
        "natural_concise_english",
        "safe_region_length",
    )
    outcome: dict[str, object] = {
        "region_id": region_id,
        "critical_errors": critical_errors or [],
        "disposition": disposition,
        "corrected_english": corrected_english,
        "severity": severity,
        "category": "semantic",
        "rationale": rationale,
        "notes": None,
    }
    for name in criteria:
        outcome[name] = {
            "status": "fail" if name in failed else "pass",
            "notes": None,
        }
    return outcome


def openrouter_review_response(regions: list[dict[str, object]]) -> dict[str, Any]:
    body = openrouter_response([model_result()])
    body["choices"][0]["message"]["content"] = json.dumps(
        {"regions": regions}, ensure_ascii=False
    )
    return body


def test_review_request_is_text_only_zdr_and_strictly_schemad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    captured: dict[str, object] = {}
    clock = iter((4.0, 4.5))

    def handler(request: httpx.Request) -> httpx.Response:
        captured["raw"] = request.content
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json=openrouter_review_response(
                [
                    review_outcome(),
                    review_outcome(
                        region_id="p001-r0002",
                        disposition="revised",
                        corrected_english="Turn the model over.",
                        severity="warning",
                        rationale="the draft omitted the model",
                    ),
                ]
            ),
        )

    reviewer = OpenRouterSemanticReviewer(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        monotonic=lambda: next(clock),
    )
    result = reviewer.review(make_review_request(two_items=True))

    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["provider"] == {
        "zdr": True,
        "require_parameters": True,
        "sort": "throughput",
    }
    assert payload["temperature"] == 0.0
    assert payload["stream"] is False
    assert isinstance(payload["messages"][1]["content"], str)
    assert b"image_url" not in captured["raw"]  # type: ignore[operator]
    assert b"image_data_urls" not in captured["raw"]  # type: ignore[operator]
    assert "image_data_urls" not in TranslationReviewRequest.model_fields
    assert reviewer.allow_image_upload is False
    system_prompt = payload["messages"][0]["content"]
    assert DEFAULT_REVIEW_PROMPT_VERSION in system_prompt
    for expected in (
        "fold type and direction",
        "reference point",
        "layer counts",
        "preserve tokens",
        "terminology",
        "concise English",
        "length safe",
    ):
        assert expected in system_prompt
    json_schema = payload["response_format"]["json_schema"]
    assert json_schema["name"] == "origami_translation_review"
    assert json_schema["strict"] is True
    schema = json_schema["schema"]
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["regions"]
    outcome_schema = schema["$defs"]["RegionReviewOutcome"]
    assert outcome_schema["additionalProperties"] is False
    assert set(outcome_schema["required"]) == set(outcome_schema["properties"])
    prompt_request = json.loads(payload["messages"][1]["content"])
    assert prompt_request["items"][0]["draft_english"] == "Valley-fold point A."
    assert prompt_request["items"][0]["preserve_tokens"] == ["A"]
    assert prompt_request["context"]["preceding_text"] == [
        "Begin with the colored side down."
    ]
    assert set(prompt_request["glossary"][0]) == {
        "english",
        "normalized_variants",
        "part_of_speech",
        "source_term",
    }

    assert result.requested_region_ids == ["p001-r0001", "p001-r0002"]
    assert [outcome.region_id for outcome in result.outcomes] == [
        "p001-r0001",
        "p001-r0002",
    ]
    assert result.outcomes[1].corrected_english == "Turn the model over."
    assert result.outcomes[0].failed_criteria() == []
    assert result.provenance.prompt_version == DEFAULT_REVIEW_PROMPT_VERSION
    assert result.provenance.resolved_model == "example/resolved-model-2026-08"
    assert result.cost == 0.0013
    assert result.usage is not None
    assert result.usage.total_tokens == 138
    assert result.latency_seconds == 0.5


def test_review_schema_binds_region_id_field_to_the_exact_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review answers are bound to the same IDs under the same field name.

    ``region_id`` is the field every persisted review format keys on, so a
    reviewer that renames it to ``id`` or answers about a neighbouring page is
    just as unusable as a bad translation -- and just as billable.
    """

    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json=openrouter_review_response(
                [review_outcome(), review_outcome(region_id="p001-r0002")]
            ),
        )

    reviewer = OpenRouterSemanticReviewer(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    reviewer.review(make_review_request(two_items=True))

    payload = captured["payload"]
    assert isinstance(payload, dict)
    schema = payload["response_format"]["json_schema"]["schema"]
    regions_schema = schema["properties"]["regions"]
    assert regions_schema["minItems"] == 2
    assert regions_schema["maxItems"] == 2
    outcome_schema = schema["$defs"]["RegionReviewOutcome"]
    assert "region_id" in outcome_schema["properties"]
    assert "id" not in outcome_schema["properties"]
    region_id_schema = outcome_schema["properties"]["region_id"]
    assert region_id_schema["type"] == "string"
    assert region_id_schema["enum"] == ["p001-r0001", "p001-r0002"]
    for neighbour in ("p000-r0004", "p002-r0001"):
        assert neighbour not in region_id_schema["enum"]
    assert outcome_schema["additionalProperties"] is False
    assert set(outcome_schema["required"]) == set(outcome_schema["properties"])
    assert schema["required"] == ["regions"]
    assert schema["additionalProperties"] is False


def test_review_can_disable_zdr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=openrouter_review_response([review_outcome()]))

    reviewer = OpenRouterSemanticReviewer(
        model=MODEL,
        zdr=False,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    reviewer.review(make_review_request())

    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["provider"]["zdr"] is False


def test_review_requires_requested_coverage_and_normalizes_overcomplete_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    regions: list[dict[str, object]] = []

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=openrouter_review_response(regions))

    reviewer = OpenRouterSemanticReviewer(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    regions = [review_outcome()]
    with pytest.raises(TranslationSchemaError, match=r"missing=\['p001-r0002'\]"):
        reviewer.review(make_review_request(two_items=True))

    regions = [review_outcome(), review_outcome(region_id="p001-r0003")]
    assert reviewer.review(make_review_request()).requested_region_ids == ["p001-r0001"]

    regions = [review_outcome(), review_outcome()]
    assert reviewer.review(make_review_request()).requested_region_ids == ["p001-r0001"]

    regions = [
        review_outcome(),
        review_outcome(
            disposition="revised",
            corrected_english="Valley-fold A.",
            severity="warning",
            rationale="different answer",
        ),
    ]
    with pytest.raises(TranslationSchemaError, match="duplicate region IDs"):
        reviewer.review(make_review_request())


def test_review_revision_must_repeat_every_preserve_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=openrouter_review_response(
                [
                    review_outcome(
                        disposition="revised",
                        corrected_english="Valley-fold the marked corner.",
                        severity="error",
                        rationale="clearer wording",
                    )
                ]
            ),
        )

    reviewer = OpenRouterSemanticReviewer(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(TranslationSchemaError, match="omitted preserve tokens"):
        reviewer.review(make_review_request())


@pytest.mark.parametrize(
    "outcome",
    [
        review_outcome(rationale="accepted regions cannot explain themselves here"),
        review_outcome(
            disposition="revised", severity="warning", rationale="missing correction"
        ),
        review_outcome(
            disposition="false_positive",
            rationale="graphical",
            corrected_english="not allowed",
        ),
        review_outcome(disposition="needs_review", severity="error"),
    ],
)
def test_review_outcomes_must_map_onto_a_revision_entry(
    monkeypatch: pytest.MonkeyPatch, outcome: dict[str, object]
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=openrouter_review_response([outcome]))

    reviewer = OpenRouterSemanticReviewer(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(TranslationSchemaError, match="schema validation"):
        reviewer.review(make_review_request())


def test_accepted_review_normalizes_an_unchanged_corrected_english(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=openrouter_review_response(
                [review_outcome(corrected_english="Valley-fold point A.")]
            ),
        )

    reviewer = OpenRouterSemanticReviewer(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = reviewer.review(make_review_request())

    assert result.outcomes[0].disposition == "accepted"
    assert result.outcomes[0].corrected_english is None


def test_accepted_review_rejects_changed_corrected_english(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=openrouter_review_response(
                [review_outcome(corrected_english="Mountain-fold point A.")]
            ),
        )

    reviewer = OpenRouterSemanticReviewer(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(
        TranslationSchemaError,
        match="accepted review region changes the draft English",
    ):
        reviewer.review(make_review_request())


def test_semantic_reviewer_never_dispatches_translation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=openrouter_review_response([review_outcome()]))

    reviewer = OpenRouterSemanticReviewer(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(TranslationConfigurationError, match="only dispatches review"):
        reviewer.translate(make_request())
    assert calls == 0


def test_review_estimate_matches_the_dispatched_payload_and_never_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["raw"] = request.content
        return httpx.Response(200, json=openrouter_review_response([review_outcome()]))

    reviewer = OpenRouterSemanticReviewer(
        model=MODEL,
        max_tokens=MAX_OUTPUT_TOKENS,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    request = make_review_request()
    estimate = reviewer.estimate_review_cost(request)
    reviewer.review(request)

    policy = PINNED_MODEL_PRICING[MODEL]
    raw = captured["raw"]
    assert isinstance(raw, bytes)
    assert (
        estimate
        == (
            len(raw) * policy.input_usd_per_million_tokens
            + MAX_OUTPUT_TOKENS * policy.output_usd_per_million_tokens
        )
        / 1_000_000
    )
    assert estimate > 0.1


def test_invalid_translation_content_still_reports_the_billed_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rejected response is still a paid response, with its metering intact.

    Identity, provenance, usage, measured cost, latency, and the pre-dispatch
    estimate are read before strict content validation, so the exact failure
    that hid the clean-room page-3 spend now carries its own receipt.
    """

    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    clock = iter((1.0, 1.75))

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=openrouter_response([model_result(), model_result()]),
        )

    translator = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        monotonic=lambda: next(clock),
    )
    request = make_request()
    estimate = translator.estimate_request_cost(request)

    with pytest.raises(TranslationSchemaError, match="duplicate region IDs") as raised:
        translator.translate(request)

    billed = raised.value.billed
    assert billed is not None
    assert billed.response_id == "gen-123"
    assert billed.created == 1786838400
    assert billed.provenance.resolved_model == "example/resolved-model-2026-08"
    assert billed.provenance.provider == "ExampleProvider"
    assert billed.usage is not None
    assert billed.usage.prompt_tokens == 101
    assert billed.usage.completion_tokens == 37
    assert billed.cost == 0.0013
    assert billed.estimated_cost == pytest.approx(estimate)
    assert billed.latency_seconds == 0.75

    drained = translator.drain_billed_failures()
    assert [failure.billed for failure in drained] == [billed]
    assert "duplicate region IDs" in drained[0].reason
    assert translator.drain_billed_failures() == ()


def test_invalid_review_content_still_reports_the_billed_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The review schema failure that hid clean-room spend now bills itself."""

    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    def handler(_: httpx.Request) -> httpx.Response:
        outcome = review_outcome()
        outcome["id"] = outcome.pop("region_id")
        return httpx.Response(200, json=openrouter_review_response([outcome]))

    reviewer = OpenRouterSemanticReviewer(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(TranslationSchemaError, match="schema validation") as raised:
        reviewer.review(make_review_request())

    billed = raised.value.billed
    assert billed is not None
    assert billed.response_id == "gen-123"
    assert billed.cost == 0.0013
    assert billed.estimated_cost is not None and billed.estimated_cost > 0.0
    drained = reviewer.drain_billed_failures()
    assert len(drained) == 1
    assert drained[0].billed == billed
    assert "region_id" in drained[0].reason


def test_transient_review_finish_still_reports_the_billed_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    def handler(_: httpx.Request) -> httpx.Response:
        body = openrouter_review_response([review_outcome()])
        body["choices"][0]["finish_reason"] = "error"
        return httpx.Response(200, json=body)

    reviewer = OpenRouterSemanticReviewer(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(TranslationTransientProviderError, match="finish_reason=error"):
        reviewer.review(make_review_request())

    drained = reviewer.drain_billed_failures()
    assert len(drained) == 1
    assert drained[0].billed.response_id == "gen-123"
    assert drained[0].billed.cost == 0.0013
    assert "finish_reason=error" in drained[0].reason


def test_total_response_deadline_stops_a_trickling_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Body activity must not reset the request's wall-clock deadline."""

    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    class TrickleBody(httpx.SyncByteStream):
        def __init__(self) -> None:
            self.closed = threading.Event()

        def __iter__(self):
            while not self.closed.wait(0.005):
                yield b" "

        def close(self) -> None:
            self.closed.set()

    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, stream=TrickleBody())
        )
    ) as client:
        translator = OpenRouterTranslator(
            model=MODEL,
            client=client,
            timeout=0.05,
        )
        started_at = time.monotonic()
        with pytest.raises(
            TranslationTransportError,
            match="0.05-second total response deadline",
        ):
            translator.translate(make_request())
        elapsed = time.monotonic() - started_at

    assert elapsed < 0.5
    assert translator.drain_billed_failures() == ()


def test_a_failure_without_a_provider_envelope_reports_no_billed_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No envelope, no receipt: an unanswered request must not invent spend."""

    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)

    def transport_handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    translator = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(transport_handler)),
    )
    with pytest.raises(TranslationTransportError):
        translator.translate(make_request())
    assert translator.drain_billed_failures() == ()

    def unroutable_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={
                "error": {
                    "message": (
                        "No endpoints found that can handle the requested parameters"
                    )
                }
            },
        )

    unroutable = OpenRouterTranslator(
        model=MODEL,
        client=httpx.Client(transport=httpx.MockTransport(unroutable_handler)),
    )
    with pytest.raises(TranslationRouteUnavailableError):
        unroutable.translate(make_request())
    assert unroutable.drain_billed_failures() == ()


def test_a_persisted_evidence_failure_never_claims_a_billed_response() -> None:
    """Only a model response can be billed, so only it may carry a receipt."""

    internal = TranslationSchemaError("chunks are incomplete", model_response=False)
    internal.attach_billed_response(
        BilledResponse(provenance=PROVENANCE_FIXTURE, cost=1.0)
    )

    assert internal.billed is None
