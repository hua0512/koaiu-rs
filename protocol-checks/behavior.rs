mod sample;

use bytes::Bytes;
use koaiu_dialect::{Dialect, DialectError, ReplyError};
#[cfg(feature = "async-stream")]
use koaiu_dialect::{Failure, FailureKind, SourceOutcome};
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
        Err(ReplyError::Conversion(DialectError::UnexpectedShape(_)))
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

/// Hosts store these names, so every way to write one has to agree. Serde
/// knows all variants, which shows whether `FromStr` misses a new one.
#[test]
fn a_dialect_has_one_name() {
    let unknown = "responses".parse::<Dialect>().unwrap_err().to_string();
    let names = unknown.rsplit_once("one of ").unwrap().1;
    let serde = serde_json::from_str::<Dialect>("\"responses\"").unwrap_err();
    let serde = serde.to_string().replace('`', "");
    assert!(
        serde.contains(&format!("one of {names} at line")),
        "{serde}"
    );

    for name in names.split(", ") {
        let dialect: Dialect = name.parse().unwrap();
        assert_eq!(dialect.as_str(), name);
        assert_eq!(dialect.to_string(), name);
        assert_eq!(serde_json::to_value(dialect).unwrap(), name);
        assert_eq!(
            serde_json::from_value::<Dialect>(name.into()).unwrap(),
            dialect
        );
    }
    // The names of 0.1 for these two were different in Serde.
    assert!("open_ai_responses".parse::<Dialect>().is_err());
}

#[test]
fn overlapping_cache_counts_cannot_inflate_the_total() {
    let input = InputTokens::from_inclusive(7, 5, 6);
    assert_eq!(input, InputTokens::from_buckets(0, 5, 2).unwrap());
    assert_eq!(TokenUsage::new(input, 3).unwrap().total(), 10);
    assert!(TokenUsage::new(input, u64::MAX).is_none());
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
            assert!(output.outcome().succeeded());
            assert!(output.failure().is_none());

            let failed = stream::iter([Err("fog"), Ok(ex.events.clone())]);
            let mut output = std::pin::pin!(ex.reply().stream(failed));
            let failure = output.next().await.unwrap().unwrap_err();
            assert!(matches!(failure, DialectStreamError::Source("fog")));
            assert!(!format!("{failure} {failure:?}").contains("fog"));
            assert!(output.next().await.is_none());
            assert_eq!(output.outcome().source, SourceOutcome::Pending);
        });
}

/// The items of these streams are all `Ok`. Only the outcome tells them apart.
#[cfg(feature = "async-stream")]
#[test]
fn an_async_stream_reports_how_the_reply_ended() {
    use futures::{Stream, StreamExt, stream};
    use koaiu_dialect::translate::ReplyStream;
    use std::{convert::Infallible, pin::Pin};

    /// A host can name the type and keep it.
    struct Connection<S> {
        reply: Pin<Box<ReplyStream<S>>>,
    }

    async fn drain<S>(mut connection: Connection<S>) -> (Vec<u8>, SourceOutcome, Option<Failure>)
    where
        S: Stream<Item = Result<Bytes, Infallible>>,
    {
        let mut wire = Vec::new();
        while let Some(item) = connection.reply.next().await {
            wire.extend(item.unwrap());
        }
        let failure = connection.reply.failure().cloned();
        (wire, connection.reply.outcome().source, failure)
    }

    let ex = Forecast::new();
    let error = b"data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\"}}\n\n";
    // Two events of the reply come before the failure.
    let events = std::str::from_utf8(&ex.events).unwrap();
    let begun: String = events.split_inclusive("\n\n").take(2).collect();
    let failed = [begun.as_bytes(), error].concat();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    for (events, source, kind) in [
        (&ex.events[..], SourceOutcome::Completed, None),
        (
            &failed,
            SourceOutcome::Failed,
            Some(FailureKind::Overloaded),
        ),
    ] {
        let chunks: Vec<_> = events
            .chunks(11)
            .map(|chunk| Ok(Bytes::copy_from_slice(chunk)))
            .collect();
        let connection = Connection {
            reply: Box::pin(ex.reply().stream(stream::iter(chunks))),
        };
        let (wire, outcome, failure) = runtime.block_on(drain(connection));
        assert!(!wire.is_empty());
        assert_eq!(outcome, source);
        assert_eq!(failure.map(|failure| failure.kind), kind);
    }
}

#[cfg(feature = "async-stream")]
#[test]
fn an_async_json_body_follows_the_rules_of_a_whole_one() {
    use futures::{StreamExt, executor::block_on, stream};
    use koaiu_dialect::translate::JsonStreamError;

    let ex = Forecast::new();
    let read = |body: Bytes| {
        let chunks: Vec<_> = body
            .chunks(9)
            .map(|c| Ok::<_, ()>(Bytes::copy_from_slice(c)))
            .collect();
        let mut out = std::pin::pin!(ex.reply().json_stream(stream::iter(chunks)));
        let item = block_on(out.next()).unwrap();
        assert!(block_on(out.next()).is_none());
        item
    };
    assert_eq!(
        read(ex.message.clone()).unwrap(),
        ex.reply().json(ex.message.clone()).unwrap()
    );
    for cut in [0, ex.message.len() / 2] {
        let end = read(ex.message.slice(..cut));
        assert!(matches!(
            end,
            Err(JsonStreamError::Reply(ReplyError::Truncated))
        ));
    }
}
