//! The same reply must mean the same thing for every pair of text formats,
//! whether it is streamed or whole and however its bytes are split.
mod bridges;
mod calls;
mod citations;
mod framing;
mod lifecycles;
mod resumable;
mod rounds;
mod unfinished;
mod wire;

use bytes::Bytes;
use koaiu_dialect::{
    Dialect, DialectError, DialectPair, FailureKind, ReplyError, ResponseTranslator, SourceOutcome,
    translate::StreamOutcome,
};
use serde_json::{Value, json};
use wire::*;

const SHAPES: [Shape; 5] = [
    Shape::Deltas(1),
    Shape::Deltas(4),
    Shape::Deltas(usize::MAX),
    Shape::Eager,
    Shape::Late,
];

fn replies() -> Vec<Reply> {
    let with = |mut reply: Reply, usage| {
        reply.usage = usage;
        reply
    };
    let forecast = call("c1", "forecast", r#"{"city":"Zürich","days":2}"#);
    let tides = call("c2", "tides", r#"{"city":"\"Bay\"\n🌊"}"#);
    let read = call("c3", "Read", r#"{"path":"a.txt"}"#);
    vec![
        reply([text("Sunny – 21 °C ☀️\n\"quoted\"")], Stop::End),
        reply([text("no counts")], Stop::End),
        reply(
            [
                thought("Check\nboth."),
                text("One moment."),
                forecast.clone(),
                tides.clone(),
                read,
            ],
            Stop::Tools,
        ),
        reply([tides, forecast], Stop::Tools),
        reply([call("c4", "tides", "{}")], Stop::Tools),
        with(
            reply([thought("Long thought."), text("cut o")], Stop::Length),
            Some(Usage {
                input: 30,
                cached: 0,
                output: 16,
                reasoning: 7,
            }),
        ),
        reply([text("I ca")], Stop::Filter),
        with(reply([text("no usage")], Stop::End), None),
    ]
}

/// Whether a side of the conversion is a stream or one JSON body.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Form {
    Sse,
    Json,
}

/// A conversion of a reply: the pair, what the upstream sent and what the
/// client asked for.
#[derive(Clone, Copy, Debug)]
struct Route {
    pair: DialectPair,
    from: Form,
    to: Form,
}

/// The arguments that reach the client when a reply ends inside a call.
/// `None` means that the client does not see the call.
fn cut_off_arguments(route: Route, sent: &str) -> Option<String> {
    let Route { pair, from, to } = route;
    let arrived = match (pair.upstream, from) {
        // The parts of a streamed call are values, not text.
        (GEMINI, Form::Sse) => "",
        (GEMINI, Form::Json) => return None,
        // A whole reply does not say what was generated.
        (MESSAGES, Form::Json) if pair.client == CHAT => return None,
        (MESSAGES, Form::Json) => "",
        _ => sent,
    };
    match pair.client {
        // Only a complete object fits a part or a whole Messages reply, so
        // the call is left out. The stop reason still says what happened.
        GEMINI => None,
        MESSAGES if to == Form::Json => None,
        // A block starts with an empty input, and no delta changes it.
        MESSAGES if arrived.is_empty() => Some("{}".to_owned()),
        // No text at all could also mean a call without arguments.
        CHAT if arrived.is_empty() => (to == Form::Sse).then(|| "{".to_owned()),
        _ => Some(arrived.to_owned()),
    }
}

/// What the client must see. Everything not changed here arrives unchanged.
fn expected(route: Route, sent: &Reply) -> Reply {
    let Route { pair, to, .. } = route;
    let mut seen = sent.clone();
    if [pair.client, pair.upstream].contains(&MESSAGES)
        && let Some(usage) = &mut seen.usage
    {
        // Messages has no count for reasoning tokens.
        usage.reasoning = 0;
    }
    let is_native = pair.client == pair.upstream;
    if pair.client == MESSAGES && to == Form::Sse && !is_native && seen.usage.is_none() {
        // `message_delta` requires counts, so an unknown count is zero here.
        // A whole reply leaves the usage out.
        seen.usage = Some(Usage {
            input: 0,
            cached: 0,
            output: 0,
            reasoning: 0,
        });
    }
    seen.parts = std::mem::take(&mut seen.parts)
        .into_iter()
        .filter_map(|part| match part {
            Part::Call {
                id,
                name,
                arguments,
            } if is_cut_off(&arguments) => {
                let arguments = cut_off_arguments(route, &arguments)?;
                Some(call(&id, &name, &arguments))
            }
            part => Some(part),
        })
        .collect();
    normal(seen)
}

fn streamed(pair: DialectPair) -> Route {
    let (from, to) = (Form::Sse, Form::Sse);
    Route { pair, from, to }
}

fn buffered(pair: DialectPair) -> Route {
    let (from, to) = (Form::Json, Form::Json);
    Route { pair, from, to }
}

/// Compare arguments as JSON, because whole Messages and GenerateContent
/// replies carry them as objects.
fn normal(mut reply: Reply) -> Reply {
    for part in &mut reply.parts {
        if let Part::Call { arguments, .. } = part
            && let Ok(value) = serde_json::from_str::<Value>(arguments)
        {
            *arguments = value.to_string();
        }
    }
    reply
}

type KindAndText = (std::mem::Discriminant<DialectError>, String);

fn kind_and_text(error: &DialectError) -> KindAndText {
    (std::mem::discriminant(error), error.to_string())
}

/// Everything a caller learns from one converted stream.
#[derive(Debug, PartialEq)]
struct Run {
    out: String,
    outcome: StreamOutcome,
    error: Option<KindAndText>,
}

fn convert(reply: ResponseTranslator, wire: &Bytes, width: usize) -> Run {
    let mut chunks = reply.chunks();
    let mut out = Vec::new();
    let mut at = 0;
    let end = loop {
        let last = at == wire.len();
        let step = if last {
            chunks.finish()
        } else {
            let end = at.saturating_add(width).min(wire.len());
            let part = wire.slice(at..end);
            at = end;
            chunks.push(part)
        };
        out.extend_from_slice(&step.bytes);
        if last || step.error.is_some() {
            break step;
        }
    };
    Run {
        out: String::from_utf8(out).unwrap(),
        outcome: end.outcome,
        error: end.error.as_ref().map(kind_and_text),
    }
}

/// Convert in pieces of every width. The bytes, the outcome and the error
/// must not depend on where the transport splits the stream.
fn convert_all_widths(pair: DialectPair, wire: &Bytes, context: &str) -> Run {
    convert_each_width(|| handler(pair), wire, context)
}

fn convert_each_width(
    handler: impl Fn() -> ResponseTranslator,
    wire: &Bytes,
    context: &str,
) -> Run {
    let whole = convert(handler(), wire, usize::MAX);
    for width in [1, 7, 64] {
        let split = convert(handler(), wire, width);
        assert_eq!(split, whole, "width {width} {context}");
    }
    whole
}

/// A native stream keeps its bytes. Only Chat writes its own `[DONE]` frame.
fn assert_native(dialect: Dialect, out: &str, wire: &Bytes) {
    let wire = std::str::from_utf8(wire).unwrap();
    if dialect != CHAT {
        assert_eq!(out, wire);
        return;
    }
    let events = out.strip_suffix("data: [DONE]\n\n").unwrap();
    let last = wire.strip_prefix(events).expect("unchanged events");
    assert!(last.trim_end().ends_with("[DONE]") && !last.contains('{'));
}

/// Messages and GenerateContent pass through without being inspected.
fn is_inspected(pair: DialectPair) -> bool {
    pair.client != pair.upstream || [CHAT, RESPONSES].contains(&pair.client)
}

#[test]
fn streams_keep_their_meaning() {
    for pair in pairs() {
        for sent in replies() {
            for shape in SHAPES {
                let events = events(pair.upstream, &sent, shape);
                for spelling in SPELLINGS {
                    let wire = sse(&events, spelling);
                    let context = format!("{pair:?} {shape:?} {spelling:?} {sent:?}");
                    let run = convert_all_widths(pair, &wire, &context);
                    assert_eq!(run.error, None, "{context}");
                    assert_eq!(run.outcome.succeeded(), is_inspected(pair), "{context}");
                    if pair.client == pair.upstream {
                        assert_native(pair.client, &run.out, &wire);
                        continue;
                    }
                    let seen = normal(read_stream(pair.client, run.out.as_bytes()));
                    assert_eq!(seen, expected(streamed(pair), &sent), "{context}");
                }
            }
        }
    }
}

#[test]
fn whole_replies_keep_their_meaning() {
    for pair in pairs() {
        for sent in replies() {
            let body = Bytes::from(whole(pair.upstream, &sent).to_string());
            let out = handler(pair).json(body.clone()).unwrap();
            if pair.client == pair.upstream {
                assert_eq!(out, body);
                continue;
            }
            let seen = read_whole(pair.client, &serde_json::from_slice(&out).unwrap());
            assert_eq!(normal(seen), expected(buffered(pair), &sent), "{pair:?}");
        }
    }
}

#[test]
fn a_reply_that_ends_inside_a_call_is_a_partial_stop() {
    let sent = reply(
        [
            text("One moment."),
            call("c1", "forecast", r#"{"city":"Bay"}"#),
            call("c2", "tides", r#"{"city":"B"#),
        ],
        Stop::Length,
    );
    for pair in pairs().filter(|pair| pair.client != pair.upstream) {
        for shape in [
            Shape::Deltas(1),
            Shape::Deltas(4),
            Shape::Deltas(usize::MAX),
        ] {
            let context = format!("{pair:?} {shape:?}");
            let wire = sse(&events(pair.upstream, &sent, shape), Spelling::Plain);
            let run = convert_all_widths(pair, &wire, &context);
            assert_eq!(run.error, None, "{context}");
            assert!(run.outcome.succeeded(), "{context}");
            let seen = normal(read_stream(pair.client, run.out.as_bytes()));
            assert_eq!(seen, expected(streamed(pair), &sent), "{context}");
        }
        let out = handler(pair)
            .json_value(whole(pair.upstream, &sent))
            .unwrap();
        let seen = normal(read_whole(pair.client, &out));
        assert_eq!(seen, expected(buffered(pair), &sent), "{pair:?}");
    }
}

#[test]
fn a_stream_that_breaks_never_looks_complete() {
    let sent = reply(
        [
            thought("Hm."),
            text("Sunny now"),
            call("c1", "forecast", r#"{"city":"Bay"}"#),
        ],
        Stop::Tools,
    );
    for pair in pairs() {
        for shape in [Shape::Deltas(4), Shape::Eager] {
            let prefix = sse(&body_events(pair.upstream, &sent, shape), Spelling::Plain);
            let join = |tail: &str| Bytes::from([&prefix[..], tail.as_bytes()].concat());
            let failure = failure_event(pair.upstream);
            let endings = [
                (
                    join(&format!("data: {failure}\n\n")),
                    SourceOutcome::Failed,
                    false,
                ),
                (prefix.clone(), SourceOutcome::Truncated, false),
                (
                    join("data: {\"id\":\"r1\",\"ty"),
                    SourceOutcome::Truncated,
                    true,
                ),
                (join("data: {\"id\":}\n\n"), SourceOutcome::Pending, true),
            ];
            for (wire, source, malformed) in endings {
                let tail = String::from_utf8_lossy(&wire[prefix.len()..]);
                let context = format!("{pair:?} {shape:?} {tail:?}");
                let run = convert_all_widths(pair, &wire, &context);
                assert!(!run.outcome.succeeded(), "{context}");
                assert!(run.out.contains("Sunn"), "{context}");
                if !is_inspected(pair) {
                    assert_eq!(run.outcome.source, SourceOutcome::Unverified);
                    assert_eq!(run.out.as_bytes(), wire, "{context}");
                }
                if pair.client == pair.upstream {
                    continue;
                }
                assert_eq!(run.outcome.source, source, "{context}");
                if malformed {
                    let kind = std::mem::discriminant(&DialectError::InvalidJson(""));
                    assert_eq!(run.error.as_ref().unwrap().0, kind, "{context}");
                }
                // What arrived is delivered, without a normal end.
                let seen = read_stream(pair.client, run.out.as_bytes());
                assert_eq!(seen.stop, Stop::Failed, "{context}");
            }
        }
    }
}

/// Chat and Responses carry arguments as text, so their clients see what the
/// model wrote. A `tool_use` block and a `functionCall` part need an object.
/// There the conversion fails, after the output it had already delivered. The
/// Chat decoder also rejects arguments that are not JSON for every client.
#[test]
fn malformed_arguments_of_a_finished_call_are_not_repaired() {
    let rejected = std::mem::discriminant(&DialectError::UnexpectedShape(""));
    let finished = |body: &str| {
        Bytes::from(body.replace(r#""status":"incomplete""#, r#""status":"completed""#))
    };
    let mut cases = Vec::new();
    for arguments in [r#"{"city":"#, "[1]", "null"] {
        for name in ["tides", "Read"] {
            for upstream in [CHAT, RESPONSES] {
                for client in TEXT.into_iter().filter(|client| *client != upstream) {
                    cases.push((DialectPair { client, upstream }, name, arguments));
                }
            }
        }
    }
    for (pair, name, arguments) in cases {
        let sent = reply(
            [text("One moment."), call("c1", name, arguments)],
            Stop::Tools,
        );
        let accepted = [CHAT, RESPONSES].contains(&pair.client)
            && !(pair.upstream == CHAT && is_cut_off(arguments));
        let quoted = Value::from(arguments).to_string();
        let context = format!("{pair:?} {name} {arguments}");

        let body = whole(pair.upstream, &sent).to_string();
        let converted = handler(pair).json(finished(&body));
        if let Ok(out) = &converted {
            assert!(std::str::from_utf8(out).unwrap().contains(&quoted));
        }
        let error = converted.as_ref().err().map(|error| match error {
            ReplyError::Conversion(error) => kind_and_text(error),
            other => panic!("{context}: {other:?}"),
        });
        let kind = error.as_ref().map(|(kind, _)| *kind);
        assert_eq!(kind, (!accepted).then_some(rejected), "{context}");

        for shape in SHAPES {
            let context = format!("{context} {shape:?}");
            let wire = sse(&events(pair.upstream, &sent, shape), Spelling::Plain);
            let wire = finished(std::str::from_utf8(&wire).unwrap());
            let run = convert_all_widths(pair, &wire, &context);
            assert_eq!(run.error, error, "{context}");
            assert_eq!(run.outcome.succeeded(), accepted, "{context}");
            if !accepted {
                // An event that cannot be converted delivers nothing. With
                // `Late` that event carries the whole reply.
                let is_one_event = pair.upstream == RESPONSES && matches!(shape, Shape::Late);
                assert_eq!(run.out.contains("\"O"), !is_one_event, "{context}");
                let seen = read_stream(pair.client, run.out.as_bytes());
                assert_eq!(seen.stop, Stop::Failed, "{context}");
            } else if pair.client == CHAT {
                let seen = read_stream(CHAT, run.out.as_bytes());
                assert_eq!(seen.parts, sent.parts, "{context}");
            } else {
                assert!(run.out.contains(&quoted), "{context}");
            }
        }
    }
}

#[test]
fn whole_replies_that_failed_stay_failed() {
    let failures = [
        (
            CHAT,
            json!({"id":"r1","model":"weather","choices":[{"index":0,
                "message":{"role":"assistant","content":"Sunn"},"finish_reason":"error",
                "error":{"code":"busy","message":"down"}}]}),
        ),
        (
            RESPONSES,
            json!({"id":"r1","object":"response","model":"weather","status":"failed","output":[],
                "error":{"code":"server_error","message":"down"}}),
        ),
        (
            GEMINI,
            json!({"responseId":"r1","modelVersion":"weather","candidates":[
                {"index":0,"finishReason":"MALFORMED_FUNCTION_CALL"}]}),
        ),
    ];
    for (upstream, body) in failures {
        for client in TEXT.into_iter().filter(|client| *client != upstream) {
            let end = handler(DialectPair { client, upstream }).json_value(body.clone());
            let Err(ReplyError::Failed { failure, body }) = end else {
                panic!("{upstream:?} -> {client:?} hides a failure");
            };
            assert_eq!(failure.kind, FailureKind::Internal, "{upstream:?}");
            assert_eq!(failure.http_status(), 500, "{upstream:?}");
            let body: Value = serde_json::from_slice(&body).unwrap();
            let message = body["error"]["message"].as_str().unwrap();
            assert!(!message.is_empty() && (upstream == GEMINI || message == "down"));
        }
    }
}

/// The deltas of a Chat stream as events with the usual end.
fn chat_stream(deltas: &[Value], sent: &Reply) -> Bytes {
    let mut events = body_events(CHAT, &reply([], sent.stop), Shape::Eager);
    for delta in deltas {
        let mut event = events[0].clone();
        event["choices"][0]["delta"] = delta.clone();
        events.push(event);
    }
    events.extend(terminal_events(CHAT, sent));
    sse(&events, Spelling::Plain)
}

/// A model can think again after a part of its answer or between calls. Whole
/// Chat replies have one field for all of it, but a stream shows the order.
#[test]
fn reasoning_after_the_answer_began_is_kept() {
    let arguments = |index: usize, piece: &str| json!({"tool_calls":[{"index":index,"function":{"arguments":piece}}]});
    let start = |index: usize, id: &str, name: &str| {
        json!({"tool_calls":[{"index":index,"id":id,"type":"function",
            "function":{"name":name,"arguments":""}}]})
    };
    let deltas = [
        json!({"reasoning_content":"First."}),
        json!({"content":"Hel"}),
        json!({"reasoning_content":"More 🌊."}),
        json!({"content":"lo ü"}),
        start(0, "c1", "forecast"),
        arguments(0, r#"{"city""#),
        start(1, "c2", "tides"),
        arguments(1, r#"{"city":"#),
        json!({"reasoning_content":"Last."}),
        arguments(0, r#":"Zürich"}"#),
        arguments(1, r#""Bay"}"#),
    ];
    let (first, more, last) = (thought("First."), thought("More 🌊."), thought("Last."));
    let answer = text("Hello ü");
    let one = call("c1", "forecast", r#"{"city":"Zürich"}"#);
    let two = call("c2", "tides", r#"{"city":"Bay"}"#);
    let sent = reply([], Stop::Tools);
    let wire = chat_stream(&deltas, &sent);
    for client in [RESPONSES, MESSAGES, GEMINI] {
        let pair = DialectPair {
            client,
            upstream: CHAT,
        };
        let calls_last = [&first, &answer, &more, &one, &two, &last].map(Clone::clone);
        let split = [&first, &text("Hel"), &more, &text("lo ü")].map(Clone::clone);
        let streamed = match client {
            // One item takes the whole answer.
            RESPONSES => calls_last.to_vec(),
            MESSAGES => [split.as_slice(), &[one.clone(), two.clone(), last.clone()]].concat(),
            // A part holds complete arguments, which Chat has at its end.
            _ => [split.as_slice(), &[last.clone(), one.clone(), two.clone()]].concat(),
        };
        let run = convert_all_widths(pair, &wire, "late reasoning");
        assert!(run.outcome.succeeded());
        let seen = normal(read_stream(client, run.out.as_bytes()));
        assert_eq!(
            seen,
            Reply {
                parts: streamed,
                ..sent.clone()
            }
        );
        let body = bridges::collect_ample(pair, &wire);
        let seen = normal(read_whole(client, &body));
        assert_eq!(
            seen,
            Reply {
                parts: calls_last.to_vec(),
                ..sent.clone()
            }
        );
    }
}

/// A provider that alternates for every token does not lose any of it.
#[test]
fn reasoning_that_alternates_with_the_answer_is_complete() {
    let turns = 0..500;
    let deltas: Vec<_> = turns
        .clone()
        .flat_map(|turn| {
            [
                json!({"reasoning_content":format!("t{turn} ")}),
                json!({"content":format!("a{turn} ")}),
            ]
        })
        .collect();
    let sent = reply([], Stop::End);
    let wire = chat_stream(&deltas, &sent);
    let thoughts: String = turns.clone().map(|turn| format!("t{turn} ")).collect();
    let answer: String = turns.map(|turn| format!("a{turn} ")).collect();
    for client in [RESPONSES, MESSAGES, GEMINI] {
        let pair = DialectPair {
            client,
            upstream: CHAT,
        };
        let run = convert_all_widths(pair, &wire, "alternating");
        assert!(run.outcome.succeeded());
        let (mut seen_thoughts, mut seen_answer) = (String::new(), String::new());
        for part in read_stream(client, run.out.as_bytes()).parts {
            match part {
                Part::Thought(text) => seen_thoughts.push_str(&text),
                Part::Text(text) => seen_answer.push_str(&text),
                Part::Call { .. } => panic!("no call was sent"),
            }
        }
        assert_eq!(seen_thoughts, thoughts);
        assert_eq!(seen_answer, answer);
    }
}
