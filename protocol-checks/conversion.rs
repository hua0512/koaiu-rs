mod sample;

use std::hint::black_box;
use std::time::Instant;

use bytes::Bytes;
use koaiu_dialect::DialectPair;
use koaiu_models::{CatalogFacts, ModelQuery};
use koaiu_protocol::Dialect;
use sample::Forecast;

fn measure<T>(name: &str, count: u32, mut operation: impl FnMut() -> T) {
    for _ in 0..count / 5 {
        black_box(operation());
    }
    let mut runs = [0.0; 7];
    for ns in &mut runs {
        let start = Instant::now();
        for _ in 0..count {
            black_box(operation());
        }
        *ns = start.elapsed().as_secs_f64() * 1e9 / f64::from(count);
    }
    runs.sort_by(f64::total_cmp);
    println!(
        "{name:28} {count:6} ops/round   median {:9.1} ns/op   range {:.1}..{:.1}",
        runs[3], runs[0], runs[6]
    );
}

fn lookup(id: &str) -> Option<&'static CatalogFacts> {
    ModelQuery {
        provider: "anthropic",
        id,
    }
    .resolve()
    .catalog()
}

/// A Messages history with tool calls, about `turns` times 1.2 KiB.
fn history(turns: usize) -> Bytes {
    let text = "the quick \\\"brown\\\" fox\\n".repeat(20);
    let messages: Vec<String> = (0..turns)
        .map(|i| {
            format!(
                r#"{{"role":"user","content":"{text}"}},
                {{"role":"assistant","content":[
                    {{"type":"tool_use","id":"call_{i}","name":"read","input":{{"line":{i}}}}}]}},
                {{"role":"user","content":[
                    {{"type":"tool_result","tool_use_id":"call_{i}","content":"{text}"}}]}}"#
            )
        })
        .collect();
    Bytes::from(format!(
        r#"{{"model":"weather","max_tokens":20,"messages":[{}],
            "tools":[{{"name":"read","input_schema":{{"type":"object"}}}}]}}"#,
        messages.join(",")
    ))
}

fn main() {
    let start = Instant::now();
    let first = lookup("claude-sonnet-4-5").unwrap();
    println!("First catalog lookup {:?}", start.elapsed());
    assert_eq!(first.tools(), Some(true));
    for (kind, id) in [
        ("exact", "claude-sonnet-4-5"),
        ("normalized", "CLAUDE-SONNET-4-5"),
        ("absent", "demo-anemometer"),
    ] {
        assert_eq!(lookup(id).is_some(), kind != "absent");
        measure(&format!("catalog {kind}"), 20_000, || lookup(black_box(id)));
    }

    let native = DialectPair {
        client: Dialect::AnthropicMessages,
        upstream: Dialect::AnthropicMessages,
    };
    for size in [1024, 65536, 1048576] {
        let prefix = r#"{"model":"weather","messages":[{"role":"user","content":""#;
        let suffix = r#""}],"max_tokens":20}"#;
        let fill = "a".repeat(size - prefix.len() - suffix.len());
        let request = Bytes::from(format!("{prefix}{fill}{suffix}"));
        let sent = native.request(&request).unwrap().into_body();
        assert_eq!(sent.len(), size);
        assert_eq!(sent.as_ptr(), request.as_ptr());
        measure(&format!("native request {size} B"), 10_000, || {
            native.request(black_box(&request)).unwrap()
        });
    }

    let targets = [
        Dialect::OpenAiChatCompletions,
        Dialect::OpenAiResponses,
        Dialect::GeminiGenerateContent,
    ];
    for (turns, count) in [(1, 2_000), (200, 20)] {
        let body = history(turns);
        for targets in [&targets[..1], &targets[..]] {
            let name = format!("prepare {} B for {}", body.len(), targets.len());
            measure(&name, count, || {
                for &upstream in targets {
                    let pair = DialectPair { upstream, ..native };
                    drop(black_box(pair.request(black_box(&body)).unwrap()));
                }
            });
        }
    }

    let ex = Forecast::new();
    let bytes = ex.stream(ex.events.len());
    assert!(
        std::str::from_utf8(&bytes)
            .unwrap()
            .contains("response.completed")
    );
    measure("request + JSON", 500, || {
        ex.reply().json(ex.message.clone()).unwrap()
    });
    for width in [1, 64, ex.events.len()] {
        assert_eq!(ex.stream(width), bytes);
        measure(&format!("request + SSE / {width} B"), 100, || {
            ex.stream(black_box(width))
        });
    }
}
