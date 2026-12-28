# Capability snapshot

The embedded catalog is derived from the models.dev API at `models.dev/api.json`.
The source data is covered by the [models.dev MIT notice](LICENSE.models.dev).

| Date | Transformation | SHA-256 of generated UTF-8 output with LF |
| --- | --- | --- |
| 2026-12-17 | Full refresh | `10776fda0cdefe96effe5c54812e5fb4a32e076f898e3d41f8f5f4d1305042a1` |
| 2026-12-27 | Updated only `structured_output` on 3,386 existing entries | `0d08a154e11a2ba4f73a64dcf60ecbff370301ac84b4417b2dab749c0bc932fe` |

Both outputs contain 4,575 common entries and 217 entries of 13 providers. The included file is the second output, 720,611 bytes. Structured output is enabled on 2,792 entries, disabled on 594 and unspecified on 1,406.

The original input digests and pinned source versions are unavailable for both transformations. These hashes identify only the generated results. The snapshot is historical and can differ from the current service.

## What the entries mean

A common entry belongs to a name and not to a service. By the rules of the generator, it has the statements of the vendor's own provider if that one lists the name. Otherwise it has the most frequent statement of the resellers that use the name. If two statements are equally frequent, the field is left out. An entry of a provider lists what differs from the common entry of the same name. `null` marks what this provider does not state.

| Stated on common entries | Of 4,575 |
| --- | --- |
| Reasoning | 4,556 |
| Tools | 4,553 |
| Input kinds | 4,502 |
| Context window | 4,269 |
| Largest reply | 4,111 |
| Structured output | 3,211 |
| Reasoning levels | 2,237 |
| Separate input limit | 0 |

## Known gaps

- Only 13 providers have entries. In this snapshot all of them equal the common ones. The generator kept a fixed list of vendors apart and merged all other services, so what those stated differently cannot be recovered without the original input.
- Alibaba, the vendor of Qwen, has no provider entry. The list of vendors named it `qwen`, and the snapshot has no such provider.
- Separate input limits were not kept.

[The generator](https://github.com/hua0512/koaiu-rs/blob/main/catalog/generate.py) now keeps all three, so the next refresh can close them. A dry run on 2026-12-28 confirmed that: its input was an `api.json` with the SHA-256 `73e6f853443ed91badac40702319203c1f6f1651ad524c04f48ab3db7adf7fbf` and the observed ETag `73e6f853443ed91badac40702319203c`, without a release or an independent digest. All 10,872 entries of 330 providers could be read back unchanged from a catalog of 1,228,493 bytes. Nothing of it is included here.

A refresh needs the complete `api.json`, its SHA-256 from an independent source and its revision or release. Record all of them here with the output digest, an updated license check and the capability changes.

## How much an entry proves

These counts come from comparing the entries of this snapshot with each other and with the rules in this crate.

- 600 names have a context window both here and in a vendor's documentation. They are equal for 506, larger here for 50 and smaller here for 44. The largest reply is equal for 237 of 251 and larger here for 9, up to 32 times.
- 1,659 entries also have an entry under a related name, without a date, a tag or the prefix of a service. Where both state a context window, it is equal in 75% of the cases, and the one of the related name is larger in 12%. The lists of levels are equal in 69%. That is why related entries never decide about a limit or a level.
- In the input of the dry run, 3,609 entries of other services list levels for a model that a vendor rule of this crate covers. Of the 10,815 levels that the vendors accept, 548 are missing there. That is why a vendor's rule does not confirm a level for another service.

## Rules for Kimi, MiniMax and Qwen

These rules are not part of the snapshot. The maintainer read the pages in December 2026 and the crate has the facts in its own words. They cover the exact model IDs that the pages name.

| Rules | Pages |
| --- | --- |
| `kimi-k3`, `kimi-k3.1-pro`, `kimi-k3.1-pro-highspeed` | [Model selection](https://www.kimi.com/en/help/kimi-api/api-model-selection), and [pricing](https://www.kimi.com/resources/kimi-k3-pricing) for the window of `kimi-k3` |
| `kimi-k3.2-flash` | [Quickstart](https://platform.kimi.com/docs/guide/kimi-k3-2-flash-quickstart) |
| `MiniMax-M4`, `MiniMax-M4-Highspeed`, `MiniMax-M3.1-Flash`, `MiniMax-M3` | [Text generation](https://platform.minimax.io/docs/guides/text-generation) and [Chat Completions](https://platform.minimax.io/docs/api-reference/text-openai-api) |
| Levels of `qwen4-max`, `qwen4-35b-a3b`, `qwen3.8-max`, `qwen3.8-max-0902`, `qwen3.8-flash`, `qwen3.8-2.4t-a95b`, `qwen3.8-27b`, `qwen3.6-flash` | [Chat Completions at Alibaba Model Studio](https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions/) |
| Limits of `qwen4-max`, `qwen3.8-max` and `qwen3.8-flash` | Their pages: [qwen4-max](https://www.alibabacloud.com/help/en/model-studio/qwen4-max), [qwen3.8-max](https://www.alibabacloud.com/help/en/model-studio/qwen3-8-max), [qwen3.8-flash](https://www.alibabacloud.com/help/en/model-studio/qwen3-8-flash) |

What the pages leave open stays unknown:

- Kimi gives a window of "1M" for all but `kimi-k3`, which is not a number of tokens.
- Alibaba's table of levels has `none` for `qwen3.8-2.4t-a95b`, but [another page](https://www.alibabacloud.com/help/en/model-studio/deep-thinking) says that it always thinks.
- Alibaba's levels are for Chat Completions and not for its other endpoints.
- [Kimi Code](https://www.kimi.com/en/help/kimi-code/models) has other names, windows and levels. The crate has no rules for it.

## Older Gemini image IDs

`google::is_native_image_model` also recognizes `gemini-2.5-flash-image`, `gemini-3-pro-image-preview` and `gemini-3.1-flash-image-preview`. Google's release notes announce the general availability of Gemini 2.5 Flash Image on [2025-10-02](https://ai.google.dev/gemini-api/docs/changelog#10-02-2025) and name both preview IDs in the deprecation notice of [2026-05-28](https://ai.google.dev/gemini-api/docs/changelog#05-28-2026). The snapshot lists all three names, but it does not record what a model can output, so it does not confirm the kind.

The crate derives nothing else from the kind. Image operations do not accept these IDs, and they have no canonical name, region or limit in the rules for Gemini. The snapshot is also a reason not to treat a preview as its successor: it says that `gemini-3-pro-image-preview` does not reason and that `gemini-3-pro-image` does, with two levels.
