# Capability snapshot

The embedded catalog is derived from the models.dev API at `models.dev/api.json`.
The source data is covered by the [models.dev MIT notice](LICENSE.models.dev).

| Date | Transformation | SHA-256 of generated UTF-8 output with LF |
| --- | --- | --- |
| 2026-12-17 | Full refresh | `10776fda0cdefe96effe5c54812e5fb4a32e076f898e3d41f8f5f4d1305042a1` |
| 2026-12-27 | Updated only `structured_output` on 3,386 existing entries | `0d08a154e11a2ba4f73a64dcf60ecbff370301ac84b4417b2dab749c0bc932fe` |

Both outputs contain 4,575 global entries and 217 scoped entries across 13 providers. The included file is the second output, 720,611 bytes. Structured output is enabled on 2,792 entries, disabled on 594 and unspecified on 1,406.

The original input digests and pinned source versions are unavailable for both transformations. These hashes identify only the generated results. The snapshot is historical and can differ from the current service.

Future refreshes should record a source version, the raw input digest, the output digest, an updated license check and an explicit capability diff.
