#!/usr/bin/env python3
"""Build a capability catalog and a change report from a pinned local models.dev JSON file.

Use a new output directory for each run. Keep both generated files together
until the changes and the data license have been reviewed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

SOURCE = "models.dev/api.json"
MODALITIES = ("text", "image", "audio", "video")
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
MAX_TOKEN_LIMIT = 100_000_000
FACT_FIELDS = ("input", "tools", "structured_output", "reasoning", "context", "output", "efforts")

# models.dev provider slugs that can match an upstream provider family.
VENDOR_PROVIDERS = (
    "anthropic",
    "cohere",
    "deepseek",
    "google",
    "meta",
    "minimax",
    "mistral",
    "moonshotai",
    "openai",
    "qwen",
    "subq",
    "volcengine",
    "xai",
    "zhipuai",
)


def bounded_limit(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= MAX_TOKEN_LIMIT:
        return value
    return None


def parse_efforts(model: dict) -> list[str] | None:
    options = model.get("reasoning_options")
    if not isinstance(options, list):
        return None
    seen: set[str] = set()
    known_empty = False
    for option in options:
        if not isinstance(option, dict) or option.get("type") != "effort":
            continue
        values = option.get("values")
        if not isinstance(values, list):
            continue
        known_empty |= not values
        for value in values:
            if isinstance(value, str):
                normalized = value.strip().lower()
                if normalized in EFFORTS:
                    seen.add(normalized)
    if not seen and not known_empty:
        return None
    return [effort for effort in EFFORTS if effort in seen]


def facts(model: dict) -> dict | None:
    modalities = model.get("modalities") or {}
    limit = model.get("limit") or {}
    raw_input = modalities.get("input") if isinstance(modalities, dict) else None
    input_modalities = sorted({kind for kind in raw_input if kind in MODALITIES}) if isinstance(raw_input, list) else []
    tools = model.get("tool_call")
    structured_output = model.get("structured_output")
    reasoning = model.get("reasoning")
    context = bounded_limit(limit.get("context")) if isinstance(limit, dict) else None
    output = bounded_limit(limit.get("output")) if isinstance(limit, dict) else None
    efforts = parse_efforts(model) if reasoning is not False else None

    result: dict[str, object] = {}
    if input_modalities or raw_input == []:
        result["input"] = input_modalities
    if isinstance(tools, bool):
        result["tools"] = tools
    if isinstance(structured_output, bool):
        result["structured_output"] = structured_output
    if isinstance(reasoning, bool):
        result["reasoning"] = reasoning
    if context is not None:
        result["context"] = context
    if output is not None:
        result["output"] = output
    if efforts is not None:
        result["efforts"] = efforts
    return result or None


def merge_declarations(declarations: dict[str, dict]) -> dict | None:
    vendor = [value for provider, value in declarations.items() if provider in VENDOR_PROVIDERS]
    if len(vendor) == 1:
        return vendor[0]

    merged: dict[str, object] = {}
    if len(vendor) > 1:
        for field in FACT_FIELDS:
            if all(field in entry for entry in vendor):
                encoded = {json.dumps(entry[field], sort_keys=True) for entry in vendor}
                if len(encoded) == 1:
                    merged[field] = vendor[0][field]
        return merged or None

    resellers = list(declarations.values())
    for field in FACT_FIELDS:
        counts = Counter(
            json.dumps(entry[field], sort_keys=True) if field in entry else None
            for entry in resellers
        )
        ranked = counts.most_common(2)
        if not ranked:
            continue
        top_value, top_count = ranked[0]
        if top_value is None:
            continue
        if len(ranked) == 1 or top_count > ranked[1][1]:
            merged[field] = json.loads(top_value)
    return merged or None


def rows(snapshot: dict) -> dict:
    entries = {(None, key): value for key, value in snapshot.get("models", {}).items()}
    for provider, models in snapshot.get("providers", {}).items():
        entries.update({(provider, key): value for key, value in models.items()})
    return entries


def refresh_report(version: str, raw: bytes, previous: bytes, generated: bytes) -> dict:
    before = rows(json.loads(previous)) if previous else {}
    after = rows(json.loads(generated))
    changes = []
    for key in sorted(before.keys() | after.keys(), key=lambda key: (key[0] or "", key[1])):
        if before.get(key) != after.get(key):
            changes.append({"provider": key[0], "model": key[1],
                            "before": before.get(key), "after": after.get(key)})
    return {
        "source": SOURCE,
        "source_version": version,
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "previous_lf_sha256": hashlib.sha256(previous.replace(b"\r\n", b"\n")).hexdigest() if previous else None,
        "output_lf_sha256": hashlib.sha256(generated).hexdigest(),
        "changes": changes,
    }


def unique_object(items: list[tuple[str, object]]) -> dict:
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError("duplicate key in catalog input")
        obj[key] = value
    return obj


def generate(raw: bytes) -> bytes:
    providers = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
    if not isinstance(providers, dict):
        raise ValueError("expected an object keyed by provider")
    # model id -> provider -> facts, plus the canonical alias each id claims.
    by_model: dict[str, dict[str, dict]] = {}
    canonical: dict[str, tuple[bool, str]] = {}
    scoped: dict[str, dict[str, dict]] = {}
    for provider, entry in sorted(providers.items()):
        models = entry.get("models") if isinstance(entry, dict) else None
        if not provider or not isinstance(models, dict):
            raise ValueError("expected each provider to have a models object")
        kept = {}
        is_vendor = provider in VENDOR_PROVIDERS
        for model_id, model in sorted(models.items()):
            if not model_id or not isinstance(model, dict):
                raise ValueError("expected a model object with a nonempty ID")
            value = facts(model)
            if value is None:
                continue
            by_model.setdefault(model_id, {})[provider] = value
            if is_vendor:
                kept[model_id] = value
            alias = model.get("canonical_model_id")
            if isinstance(alias, str) and alias and alias != model_id:
                existing = canonical.get(alias)
                if existing is None or (is_vendor and not existing[0]):
                    canonical[alias] = (is_vendor, model_id)
        if kept:
            scoped[provider] = kept

    # One vendor wins. Multiple vendors must agree on each field.
    # Otherwise use the unique most frequent reseller value, counting omissions.
    global_facts: dict[str, dict] = {}
    for model_id, declarations in by_model.items():
        chosen = merge_declarations(declarations)
        if chosen is not None:
            global_facts[model_id] = chosen

    for alias, (_, model_id) in sorted(canonical.items()):
        value = global_facts.get(model_id)
        if value is not None:
            global_facts.setdefault(alias, value)

    document = {
        "source": "models.dev",
        "models": {key: global_facts[key] for key in sorted(global_facts)},
        "providers": {
            provider: {key: models[key] for key in sorted(models)}
            for provider, models in sorted(scoped.items())
        },
    }
    if not (global_facts or scoped):
        raise ValueError("input contains no usable capability data")
    return (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="local UTF-8 models.dev API data")
    parser.add_argument("--source-version", required=True, help="upstream commit or release")
    parser.add_argument("--input-sha256", required=True, help="expected digest of the exact input bytes")
    parser.add_argument("--previous", type=Path, help="existing generated catalog to compare")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for both results")
    args = parser.parse_args()
    version = args.source_version.strip()
    if not version:
        parser.error("--source-version must be nonempty")
    raw = args.input.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.input_sha256.lower():
        parser.error("input SHA-256 mismatch")
    try:
        generated = generate(raw)
        previous = args.previous.read_bytes() if args.previous else b""
        if args.previous:
            old = json.loads(previous, object_pairs_hook=unique_object)
            if (not isinstance(old, dict) or old.get("source") != "models.dev"
                    or not isinstance(old.get("models"), dict)
                    or not isinstance(old.get("providers"), dict)
                    or not all(isinstance(models, dict) for models in old["providers"].values())):
                raise ValueError("expected a previous generated catalog")
        report = refresh_report(version, raw, previous, generated)
    except ValueError as error:
        parser.error(str(error))

    directory = args.output_dir
    try:
        directory.mkdir(parents=True)
    except FileExistsError:
        parser.error("use a new output directory")
    (directory / "models_dev_capabilities.json").write_bytes(generated)
    (directory / "changes.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Recorded {len(report['changes'])} capability changes")
    print(f"Catalog SHA-256 {report['output_lf_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
