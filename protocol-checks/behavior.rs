mod sample;

use bytes::Bytes;
use koaiu_dialect::DialectError;
use koaiu_models::capability_facts;
use koaiu_protocol::{InputTokens, TokenUsage};
use sample::{Forecast, PAIR, STATIONS};
use serde_json::Value;

#[test]
fn stations_keep_distinct_calls_even_when_the_second_finishes_first() {
    let ex = Forecast::new();
    let result = ex.reply().json(ex.message.clone()).unwrap();
    let response: Value = serde_json::from_slice(&result).unwrap();
    assert_eq!(response["created_at"], sample::CREATED_AT);
    assert_eq!(response["output"].as_array().unwrap().len(), 2);
    for (i, station) in STATIONS.iter().enumerate() {
        let call = &response["output"][i];
        assert_eq!(call["namespace"], *station);
        assert_eq!(call["name"], "read");
        assert_eq!(call["call_id"], format!("sensor_{station}"));
        assert_eq!(
            call["arguments"],
            [r#"{"unit":"°C"}"#, r#"{"unit":"°F"}"#][i]
        );
    }

    let wire = ex.stream(ex.events.len());
    assert_eq!(ex.stream(1), wire);
    let events: Vec<Value> = std::str::from_utf8(&wire)
        .unwrap()
        .lines()
        .filter_map(|s| s.strip_prefix("data: "))
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    let indices = |kind: &str| {
        events
            .iter()
            .filter(|e| e["type"] == kind)
            .map(|e| e["output_index"].as_u64().unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        indices("response.function_call_arguments.delta"),
        [0, 1, 0, 1]
    );
    assert_eq!(indices("response.output_item.done"), [1, 0]);
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "response.completed")
            .count(),
        1
    );
    assert_eq!(events.last().unwrap()["response"], response);
}

#[test]
fn bad_temperature_is_typed_without_echoing_input() {
    let bad = Bytes::from_static(br#"{"model":"weather","input":"sky","temperature":"showers"}"#);
    let Err(err) = PAIR.request(&bad) else {
        panic!("expected a number")
    };
    assert!(matches!(err, DialectError::InvalidJson(_)));
    assert!(!format!("{err} {err:?}").contains("showers"));
}

#[test]
fn broken_station_data_cannot_complete_a_call() {
    let ex = Forecast::new();
    let mut message: Value = serde_json::from_slice(&ex.message).unwrap();
    message["content"][0].as_object_mut().unwrap().remove("id");
    assert!(matches!(
        ex.reply().json_value(message),
        Err(DialectError::UnexpectedShape(_))
    ));

    let mut chunks = ex.reply().chunks();
    let start = b"data: {\"type\":\"message_start\",\"message\":{\"id\":\"sky\"}}\n\n";
    let tail = b"event: message_delta\ndata: {\"cloud";
    let output = chunks.push(Bytes::from([start.as_slice(), tail].concat()));
    assert!(output.error.is_none());
    assert!(
        std::str::from_utf8(&output.bytes)
            .unwrap()
            .contains("response.created")
    );
    let end = chunks.finish();
    assert!(end.bytes.is_empty());
    assert!(matches!(end.error, Some(DialectError::InvalidJson(_))));
    assert!(chunks.finish().error.is_none());
}

#[test]
fn overlapping_cache_counts_cannot_inflate_the_total() {
    let input = InputTokens::from_inclusive(7, 5, 6);
    assert_eq!(input, InputTokens::from_buckets(0, 5, 2).unwrap());
    assert_eq!(TokenUsage::new(input, 3).unwrap().total(), 10);
    assert!(TokenUsage::new(input, u64::MAX).is_none());
}

#[test]
fn normalized_model_lookup_and_missing_entries() {
    let known = capability_facts("anthropic", "claude-sonnet-4-5").unwrap();
    let normalized = capability_facts("Anthropic", " CLAUDE-SONNET-4-5 ").unwrap();
    assert_eq!(known.tools(), Some(true));
    assert_eq!(normalized.tools(), known.tools());
    for (provider, alias, model) in [
        ("moonshotai", "moonshot", "Kimi-K3"),
        ("x-ai", "xai", "grok-4-3"),
        ("zai", "zhipu", "GLM-5.3"),
    ] {
        let facts = capability_facts(provider, model).unwrap();
        assert_eq!(Some(facts), capability_facts(alias, model));
        assert_ne!(Some(facts), capability_facts("weather", model));
    }
    assert!(capability_facts("weather", "demo-anemometer").is_none());
}

#[cfg(feature = "async-stream")]
#[test]
fn async_output_matches_chunks_and_source_failure_is_final() {
    use futures::{StreamExt, stream};
    use koaiu_dialect::translate::DialectStreamError;

    tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap()
        .block_on(async {
            let ex = Forecast::new();
            let source = stream::iter(
                ex.events
                    .chunks(7)
                    .map(|b| Ok::<_, ()>(Bytes::copy_from_slice(b))),
            );
            let mut output = std::pin::pin!(ex.reply().stream(source));
            let mut wire = Vec::new();
            while let Some(item) = output.next().await {
                wire.extend(item.unwrap());
            }
            assert_eq!(wire, ex.stream(19));

            let failed = stream::iter([Err("fog"), Ok(ex.events.clone())]);
            let mut output = std::pin::pin!(ex.reply().stream(failed));
            let failure = output.next().await.unwrap().unwrap_err();
            assert!(matches!(failure, DialectStreamError::Source("fog")));
            assert!(!format!("{failure} {failure:?}").contains("fog"));
            assert!(output.next().await.is_none());
        });
}
