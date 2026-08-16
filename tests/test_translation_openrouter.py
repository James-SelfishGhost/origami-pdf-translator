from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from origami_pdf.translation import (
    DEFAULT_MAX_ESTIMATED_REQUEST_DOLLARS,
    DEFAULT_OPENROUTER_MODEL,
    DEFAULT_PROMPT_VERSION,
    MAX_ITEM_TEXT_UTF8_BYTES,
    MAX_OUTPUT_TOKENS,
    MAX_REQUEST_ITEMS,
    PINNED_MODEL_PRICING,
    GlossaryEntry,
    GlossarySource,
    ModelPricePolicy,
    OpenRouterTranslator,
    TranslationConfigurationError,
    TranslationContext,
    TranslationHTTPError,
    TranslationItem,
    TranslationProviderError,
    TranslationRequest,
    TranslationSchemaError,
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

def test_default_prompt_version_tracks_milestone_two_contract() -> None:
    assert DEFAULT_PROMPT_VERSION == "origami-translation-v5"

def test_benchmark_models_have_dated_pinned_price_metadata() -> None:
    assert set(PINNED_MODEL_PRICING) == {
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
    assert all(policy.as_of == "2026-08-15" for policy in PINNED_MODEL_PRICING.values())
    assert "~deepseek/deepseek-v4-flash-latest" not in PINNED_MODEL_PRICING


def make_request(*, two_items: bool = False, image: bool = False) -> TranslationRequest:
    items = [
        TranslationItem(
            region_id="p001-r0001",
            source_text="Aを谷折りする",
            preserve_tokens=["A"],
            reading_order=1,
            ocr_confidence=0.98,
        )
    ]
    if two_items:
        items.append(
            TranslationItem(
                region_id="p001-r0002",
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
        "max_price": {"prompt": 2.31, "completion": 7.26},
    }
    assert payload["temperature"] == 0.0
    assert payload["stream"] is False
    assert "reasoning" not in payload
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
        "max_price": {"prompt": 2.31, "completion": 7.26},
    }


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
    assert batch.usage.prompt_tokens == 101
    assert batch.usage.completion_tokens == 37
    assert batch.usage.total_tokens == 138
    assert batch.usage.cost == 0.0012
    assert (
        translator.max_estimated_request_dollars
        == DEFAULT_MAX_ESTIMATED_REQUEST_DOLLARS
    )
    assert batch.cost == 0.0013
    persisted = batch.model_dump(mode="json")
    assert set(persisted["usage"]) == {
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cost",
    }
    assert "response_metadata" not in persisted



def test_estimate_uses_the_exact_dispatched_payload_budget(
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
        max_estimated_request_dollars=1.0,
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
    assert estimate == (
        len(serialized) * policy.input_usd_per_million_tokens
        + 257 * policy.output_usd_per_million_tokens
    ) / 1_000_000


def test_unaccepted_glossary_term_from_model_is_rejected(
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
    with pytest.raises(TranslationSchemaError, match="not present"):
        translator.translate(make_request())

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


@pytest.mark.parametrize("finish_reason", ["length", "content_filter"])
def test_non_success_finish_reason_is_rejected_before_parsing(
    monkeypatch: pytest.MonkeyPatch,
    finish_reason: str,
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
    with pytest.raises(TranslationProviderError, match=finish_reason):
        translator.translate(make_request())


def test_oversized_and_over_budget_requests_make_no_http_call(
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

    translator = OpenRouterTranslator(
        model=MODEL,
        client=client,
        max_estimated_request_dollars=0.000001,
    )
    with pytest.raises(TranslationConfigurationError, match="estimated OpenRouter"):
        translator.translate(make_request())
    assert calls == 0


def test_unpriced_model_requires_explicit_opt_in_price_policy_and_ceiling(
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
        max_estimated_request_dollars=0.000001,
    )
    with pytest.raises(TranslationConfigurationError, match="estimated OpenRouter"):
        translator.translate(make_request())
    assert calls == 0

    translator = OpenRouterTranslator(
        model="example/unpriced",
        client=client,
        allow_unpriced_model=True,
        price_policy=ModelPricePolicy(
            input_usd_per_million_tokens=1.0,
            output_usd_per_million_tokens=1.0,
        ),
        max_tokens=1,
        max_estimated_request_dollars=1.0,
    )
    translator.translate(make_request())
    assert calls == 1
