#!/usr/bin/env python3
"""Build the capability catalog from a pinned local models.dev JSON file.

The output directory gets three files. The catalog is written only if the input
has the expected digest and nothing was lost beyond the given limits.

    models_dev_capabilities.json  the catalog
    source.json                   what it was made from, to repeat the run
    changes.json                  every changed capability of the providers in
                                  the previous catalog, the new providers, the
                                  coverage before and after, and what the input
                                  had that the catalog cannot hold

Use `--reproduce source.json` to check that an input still gives a catalog.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

CATALOG = "models_dev_capabilities.json"
SOURCE = "models.dev/api.json"
MODALITIES = ("text", "image", "audio", "video")
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
MAX_TOKEN_LIMIT = 100_000_000
# Catalog field: field of `limit` in the input.
LIMITS = {"context": "context", "input_limit": "input", "output": "output"}
FLAGS = {"tools": "tool_call", "structured_output": "structured_output", "reasoning": "reasoning"}
FIELDS = ("input", *FLAGS, *LIMITS, "efforts")

# The creators of models, by the name that `canonical_model_id` starts with. The
# first tuple has the services that a creator runs itself, the preferred one
# first. Plans for coding tools are not here, because they have other limits. The
# second tuple tells the creator of a model without a `canonical_model_id`.
CREATORS = {
    "alibaba": (("alibaba", "alibaba-cn"), ("qwen", "qwq", "wan")),
    "anthropic": (("anthropic",), ("claude",)),
    "bytedance-seed": (("volcengine", "byteplus"), ("doubao", "seed")),
    "cohere": (("cohere",), ("command", "c4ai", "north", "tiny-aya", "embed-")),
    "deepseek": (("deepseek",), ("deepseek",)),
    "google": (("google",), ("gemini", "gemma", "imagen", "veo")),
    "meta": (("meta",), ("muse", "llama")),
    "minimax": (("minimax", "minimax-cn"), ("minimax",)),
    "mistral": (("mistral",), ("mistral", "ministral", "magistral", "codestral", "devstral",
                               "pixtral", "voxtral")),
    "moonshotai": (("moonshotai", "moonshotai-cn"), ("kimi", "moonshot")),
    "openai": (("openai",), ("gpt", "chatgpt", "codex", "o1", "o3", "o4", "text-embedding-3",
                             "text-embedding-ada")),
    "subquadratic": (("subq",), ("subq",)),
    "xai": (("xai",), ("grok",)),
    "zhipuai": (("zhipuai", "zai"), ("glm", "cogview")),
}


def digest(data: bytes) -> str:
    """Line endings do not count, so a checkout on Windows has the same digest."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def known_names(values: list, known: tuple, kind: str, ignored: Counter) -> list[str] | None:
    """The known names in a fixed order. A list with only unknown names says nothing."""
    names = {value.strip().lower() if isinstance(value, str) else None for value in values}
    for name in names.difference(known):
        ignored[f"{kind} {name}"] += 1
    found = [name for name in known if name in names]
    return found if found or not values else None


def efforts(model: dict, ignored: Counter) -> list[str] | None:
    options = model.get("reasoning_options")
    lists = [option["values"] for option in options
             if isinstance(option, dict) and option.get("type") == "effort"
             and isinstance(option.get("values"), list)] if isinstance(options, list) else []
    if not lists:
        return None
    return known_names([value for values in lists for value in values], EFFORTS, "effort", ignored)


def facts(model: dict, ignored: Counter) -> dict:
    """What one provider states about one model. A missing field is unknown."""
    result: dict[str, object] = {}
    modalities = model.get("modalities")
    names = modalities.get("input") if isinstance(modalities, dict) else None
    if isinstance(names, list):
        found = known_names(names, MODALITIES, "modality", ignored)
        if found is not None:
            result["input"] = sorted(found)
    for field, name in FLAGS.items():
        if isinstance(model.get(name), bool):
            result[field] = model[name]
    limit = model.get("limit")
    for field, name in LIMITS.items():
        value = limit.get(name) if isinstance(limit, dict) else None
        if type(value) is int and 1 <= value <= MAX_TOKEN_LIMIT:
            result[field] = value
        elif value is not None:
            ignored[f"limit.{name} out of range"] += 1
    if result.get("reasoning") is not False:
        levels = efforts(model, ignored)
        if levels is not None:
            result["efforts"] = levels
    return result


def creator_of(model_id: str, canonical: str | None) -> str | None:
    """Who made a model. A provider can offer the models of others too."""
    if canonical:
        return canonical.split("/")[0]
    name = model_id.lower()
    return next((creator for creator, (_, prefixes) in CREATORS.items() if name.startswith(prefixes)), None)


def creators_statement(model_id: str, stated: dict[str, dict], canonical: dict) -> tuple[str, dict] | None:
    """What the creator of a model states at its own service."""
    for creator, (services, _) in CREATORS.items():
        for provider in services:
            if (provider in stated
                    and creator_of(model_id, canonical.get((provider, model_id))) == creator):
                return creator, stated[provider]
    return None


def merge(statements: list[dict], ignored: Counter) -> dict:
    """The most frequent statement about each field. To say nothing counts as one."""
    merged: dict[str, object] = {}
    for field in FIELDS:
        ranked = Counter(json.dumps(value.get(field)) for value in statements).most_common(2)
        if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
            ignored[f"undecided {field}"] += 1
        elif ranked[0][0] != "null":
            merged[field] = json.loads(ranked[0][0])
    return merged


def difference(own: dict, common: dict) -> dict:
    """What a provider states differently. `None` marks what it does not state."""
    return {field: own.get(field) for field in FIELDS if own.get(field) != common.get(field)}


def unique_object(items: list[tuple[str, object]]) -> dict:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate key in catalog input")
    return obj


def same_name(left: str, right: str) -> bool:
    return left.rsplit("/", 1)[-1].lower() == right.rsplit("/", 1)[-1].lower()


def generate(raw: bytes) -> tuple[bytes, dict]:
    providers = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
    if not isinstance(providers, dict):
        raise ValueError("expected an object keyed by provider")
    ignored: Counter = Counter()
    # Model ID to provider to facts, and the `creator/model` that an entry claims.
    stated: dict[str, dict[str, dict]] = {}
    canonical: dict[tuple[str, str], str] = {}
    for provider, entry in sorted(providers.items()):
        models = entry.get("models") if isinstance(entry, dict) else None
        if not provider or not isinstance(models, dict):
            raise ValueError("expected each provider to have a models object")
        for model_id, model in sorted(models.items()):
            if not model_id or not isinstance(model, dict):
                raise ValueError("expected a model object with a nonempty ID")
            value = facts(model, ignored)
            if not value:
                ignored["model without facts"] += 1
                continue
            stated.setdefault(model_id, {})[provider] = value
            claim = model.get("canonical_model_id")
            if isinstance(claim, str) and claim:
                canonical[provider, model_id] = claim
    if not stated:
        raise ValueError("input contains no usable capability data")

    creators = {model_id: creators_statement(model_id, by_provider, canonical)
                for model_id, by_provider in stated.items()}
    common = {model_id: creators[model_id][1] if creators[model_id]
              else merge(list(by_provider.values()), ignored)
              for model_id, by_provider in stated.items()}
    own: dict[str, dict] = {}
    for model_id, by_provider in stated.items():
        for provider, value in by_provider.items():
            own.setdefault(provider, {})[model_id] = difference(value, common[model_id])
    # A `creator/model` that no provider uses as an ID. The creator knows it best.
    # Other providers also claim it for variants such as `model-fast`, so only
    # their entries with the same name count.
    claims: dict[str, tuple[list[dict], list[dict]]] = {}
    for (provider, model_id), claim in canonical.items():
        if claim not in stated:
            by_creator = provider in CREATORS.get(claim.split("/")[0], ((), ()))[0]
            if by_creator or same_name(claim, model_id):
                claims.setdefault(claim, ([], []))[not by_creator].append(stated[model_id][provider])
    for claim, (by_creator, by_others) in claims.items():
        creator, _, name = claim.partition("/")
        statement = creators.get(name)
        common[claim] = (statement[1] if statement and statement[0] == creator
                         else merge(by_creator or by_others, ignored))
    document = {
        "source": "models.dev",
        "models": {model_id: value for model_id, value in common.items() if value},
        "providers": own,
    }
    notes = {
        "ignored": dict(sorted(ignored.items())),
        "missing_creators": sorted(creator for creator, (services, _) in CREATORS.items()
                                   if not providers.keys() & set(services)),
    }
    return (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode(), notes


def scopes(catalog: bytes) -> dict[str, dict[str, dict]]:
    """Complete facts by provider and model. The empty provider has the common ones."""
    document = json.loads(catalog, object_pairs_hook=unique_object)
    models, providers = (document.get(key) if isinstance(document, dict) else None
                         for key in ("models", "providers"))
    if (not isinstance(models, dict) or not isinstance(providers, dict)
            or document.get("source") != "models.dev"
            or not all(isinstance(entries, dict) for entries in providers.values())):
        raise ValueError("expected a previous generated catalog")
    result = {"": models}
    for provider, entries in providers.items():
        result[provider] = {
            model_id: {field: value for field, value in {**models.get(model_id, {}), **own}.items()
                       if value is not None}
            for model_id, own in entries.items()
        }
    return result


def coverage(entries: dict[str, dict]) -> dict[str, int]:
    count = Counter(field for value in entries.values() for field in value)
    return {"models": len(entries), **{field: count[field] for field in FIELDS}}


def compare(before: dict, after: dict, max_loss: float) -> tuple[dict, list[str]]:
    """The changes, and the reasons not to accept them."""
    changes, losses, total = [], [], {}
    for scope in sorted(before.keys() | after.keys()):
        old, new = before.get(scope, {}), after.get(scope, {})
        # The catalog itself has the entries of a new provider.
        for model_id in sorted(old.keys() | new.keys()) if scope in before else ():
            if old.get(model_id) != new.get(model_id):
                changes.append({"provider": scope or None, "model": model_id,
                                "before": old.get(model_id), "after": new.get(model_id)})
        name = scope or "(common)"
        total[name] = {"before": coverage(old), "after": coverage(new)}
        if old and not new:
            losses.append(f"{name}: no longer in the input")
            continue
        for field in ("models", *FIELDS):
            had = [key for key, value in old.items() if field == "models" or field in value]
            lost = [key for key in had if key not in new or (field != "models" and field not in new[key])]
            if len(lost) > max(2, len(had) * max_loss / 100):
                losses.append(f"{name}: {field} lost for {len(lost)} of {len(had)}")
    added = sorted(scope for scope in after.keys() - before.keys() if scope)
    return {"changes": changes, "new_providers": added, "coverage": total}, losses


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="local UTF-8 models.dev API data")
    parser.add_argument("--source-version", help="upstream commit or release")
    parser.add_argument("--input-sha256", help="expected digest of the exact input bytes")
    parser.add_argument("--output-dir", type=Path, help="new directory for the results")
    parser.add_argument("--previous", type=Path, help="catalog to compare with")
    parser.add_argument("--max-loss", type=float, default=5, metavar="PERCENT",
                        help="refuse if a provider loses more models or values than this, and more than two")
    parser.add_argument("--allow-loss", action="append", default=[], metavar="PROVIDER",
                        help="accept any loss of this provider, or of the \"(common)\" entries, after you looked at it")
    parser.add_argument("--reproduce", type=Path, metavar="SOURCE_JSON",
                        help="only check that the input gives the recorded catalog")
    args = parser.parse_args()

    raw = args.input.read_bytes()
    recorded = {}
    if args.reproduce:
        recorded = json.loads(args.reproduce.read_bytes())
        args.input_sha256 = recorded["input_sha256"]
    elif not (args.source_version or "").strip() or not args.input_sha256 or not args.output_dir:
        parser.error("--source-version, --input-sha256 and --output-dir are required")
    if hashlib.sha256(raw).hexdigest() != args.input_sha256.lower():
        parser.error("input SHA-256 mismatch")
    try:
        catalog, notes = generate(raw)
        after = scopes(catalog)
        previous = args.previous.read_bytes() if args.previous else b""
        before = scopes(previous) if previous else {}
    except ValueError as error:
        parser.error(str(error))
    if args.reproduce:
        if digest(catalog) != recorded["catalog_sha256"]:
            parser.error("the input gives another catalog")
        print(f"Reproduced {recorded['catalog_sha256']}")
        return 0

    report, losses = compare(before, after, args.max_loss)
    refused = [loss for loss in losses if loss.split(":")[0] not in args.allow_loss]
    source = {
        "source": SOURCE,
        "source_version": args.source_version.strip(),
        "input_sha256": args.input_sha256.lower(),
        "generator_sha256": digest(Path(__file__).read_bytes()),
        "catalog_sha256": digest(catalog),
        "catalog_bytes": len(catalog),
    }
    report = {
        **source, **notes, **report,
        "previous_sha256": digest(previous) if previous else None,
        "losses": losses,
    }
    try:
        args.output_dir.mkdir(parents=True)
    except FileExistsError:
        parser.error("use a new output directory")

    def write(name: str, value: dict) -> None:
        text = json.dumps(value, indent=2, sort_keys=True) + "\n"
        (args.output_dir / name).write_text(text, encoding="utf-8", newline="\n")

    write("changes.json", report)
    changes = report["changes"]
    removed = sum(change["after"] is None for change in changes)
    added = sum(change["before"] is None for change in changes)
    print(f"{len(report['new_providers'])} new providers. In the others, {removed} models were removed, "
          f"{added} added and {len(changes) - removed - added} changed")
    if not previous:
        print("Lost data is not checked without --previous", file=sys.stderr)
    if notes["missing_creators"]:
        print("Creators without a provider in the input:", *notes["missing_creators"], file=sys.stderr)
    if refused:
        print("No catalog written. Look at changes.json, then use --allow-loss or --max-loss:",
              *refused, sep="\n  ", file=sys.stderr)
        return 1
    write("source.json", source)
    (args.output_dir / CATALOG).write_bytes(catalog)
    print(f"Catalog {len(catalog)} bytes, SHA-256 {source['catalog_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
