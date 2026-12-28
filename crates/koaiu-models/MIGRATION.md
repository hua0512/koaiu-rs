# Moving from koaiu-models 0.1 to 0.2

One lookup replaces the capability function, the functions that normalized a reasoning level and the functions that returned a single field of a profile. There are no deprecated forwarders. The catalog data is the same.

```rust
use koaiu_models::ModelQuery;

let model = ModelQuery { provider: "anthropic", id: "claude-sonnet-4-5" }.resolve();
let tools = model.catalog().and_then(|facts| facts.tools());
assert_eq!(tools, Some(true));
```

## Capabilities and limits

| 0.1 | 0.2 |
| --- | --- |
| `capability_facts(provider, model)` | `ModelQuery { provider, id }.resolve().catalog()` |
| `anthropic::context_window`, `openai::context_window`, `meta::context_window`, `subq::context_window` | `limits().input_tokens` |
| `meta::max_output_tokens`, `mistral::max_output_tokens` | `limits().output_tokens` |

The provider's entry still wins over the global one, with the same aliases. `CatalogFacts::is_provider_scoped` is new. `limits()` covers all vendors, so you no longer choose the module first. `google::model_token_limits` stays, because it also has a combined limit.

## Reasoning levels

| 0.1 | 0.2 |
| --- | --- |
| `anthropic::normalize_output_effort(raw)` | `effort(raw)` |
| `meta::normalize_reasoning_effort(raw, model)` | `effort(raw)` |
| `meta::normalize_anthropic_effort(raw, model)` | `messages_effort(raw)` |
| `mistral::clamp_reasoning_effort(raw, model)` | `effort(raw)` |
| `subq::normalize_savant_reasoning_effort(raw)` | `effort(raw)` |
| `xai::normalize_reasoning_effort(model, raw)` | `effort(raw)` |
| `zhipu::normalize_reasoning_effort(model, raw)` | `effort(raw)` |

`None` meant something else in each of these. It now has a name:

| 0.1 returned `None` because | 0.2 |
| --- | --- |
| Mistral or Grok takes the level as it is | `Accepted(level)`, or `Unknown` if only the family name matched |
| Claude, Meta or SubQ rejects the level | `Unsupported` |
| The model belongs to another vendor | The rule of that vendor, or `Unknown` |

To keep the old behavior, send `level()` if there is one, send the original value for `Unknown`, and reject or drop the setting for `Unsupported`.

These results differ:

- A Grok model that takes no reasoning level, such as `grok-composer-2.5-fast`, is `Unsupported`. Before, you had to check `rejects_reasoning` as well.
- The Meta and SubQ functions applied to any name. `effort` only applies them to names of these families. For an alias, resolve the model behind it.
- Levels are also known for GPT-6, DeepSeek and Gemini models with named levels. Separators do not matter for any vendor, so `extra-high` is `xhigh`.

`supports_openai_max_effort` stays. It describes what a conversion to an OpenAI format keeps.

## Fields of a profile

| 0.1 | 0.2 |
| --- | --- |
| `openai::is_gpt_image(m)` | `openai::image_profile(m).is_some()` |
| `openai::is_gpt_image_26(m)` | `image_profile(m).is_some_and(\|p\| p.release == (2, 6))` |
| `openai::is_codex_image(m)` | `image_profile(m).is_some_and(\|p\| p.codex_direct)` |
| `openai::has_verified_image_count_contract(m)` | `image_profile(m).is_some_and(\|p\| p.verified_count_contract)` |
| `openai::supports_audio_input(m)` | `openai::gpt6_profile(m).is_some_and(\|p\| p.supports_audio_input)` |
| `anthropic::canonical_profiled_model(m)` | `anthropic::profile(m).map(\|p\| p.canonical_model)` |
| `deepseek::supports_responses_images(m)` | `deepseek::profile(m).is_some_and(\|p\| p.supports_responses_images)` |
| `bytedance::seedream_supports_streaming(m)` | `bytedance::seedream_profile(m).is_some_and(\|p\| p.supports_streaming)` |
| `meta::canonical_reference_model(m)`, `subq::canonical_reference_model(m)` | `profile(m).map(\|p\| p.canonical_model)` in the same module |

Image profiles match exact names, as before.

## Unchanged

- Family predicates, including `zhipu::is_glm53_flash` and `google::is_gemini4_argon`, which match a prefix.
- `xai::is_fast_reference_model`, which matches an exact list.
- Questions about a date or a region, such as `google::developer_replacement_on` and `anthropic::vertex_availability`.
- `canonicalize_ingress_model`, `canonical_model` and the vendor functions.
