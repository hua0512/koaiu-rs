//! A stream collected into one JSON body, and one JSON body sent as a stream.
use std::ops::ControlFlow;

use koaiu_dialect::{CollectLimits, translate::ReplyLimit};

use super::*;

const AMPLE: CollectLimits = CollectLimits {
    wire_bytes: 1 << 20,
    reply_bytes: 1 << 20,
};

/// How a conversion ended, without provider text.
#[derive(Debug, PartialEq)]
enum End {
    Reply(Value),
    Failed(u16, Value),
    Truncated,
    TooLarge(ReplyLimit),
    Rejected(KindAndText),
}

impl End {
    fn of(result: Result<Bytes, ReplyError>) -> Self {
        let json = |body: &[u8]| serde_json::from_slice(body).unwrap();
        match result {
            Ok(body) => Self::Reply(json(&body)),
            Err(ReplyError::Failed { failure, body }) => {
                Self::Failed(failure.http_status(), json(&body))
            }
            Err(ReplyError::Truncated) => Self::Truncated,
            Err(ReplyError::TooLarge(limit)) => Self::TooLarge(limit),
            Err(ReplyError::Conversion(error)) => Self::Rejected(kind_and_text(&error)),
            Err(error) => panic!("new kind of error: {error}"),
        }
    }

    fn reply(self, context: &str) -> Value {
        match self {
            Self::Reply(body) => body,
            other => panic!("{context}: {other:?}"),
        }
    }
}

fn collect(pair: DialectPair, wire: &Bytes, width: usize, limits: CollectLimits) -> End {
    collect_with(handler(pair), wire, width, limits)
}

fn collect_with(
    reply: ResponseTranslator,
    wire: &Bytes,
    width: usize,
    limits: CollectLimits,
) -> End {
    let mut reply = reply.collect(limits);
    let mut at = 0;
    while at < wire.len() {
        let end = at.saturating_add(width).min(wire.len());
        if let ControlFlow::Break(()) = reply.push(wire.slice(at..end)) {
            break;
        }
        at = end;
    }
    End::of(reply.finish())
}

/// The whole reply that a complete stream forms.
pub fn collect_ample(pair: DialectPair, wire: &Bytes) -> Value {
    collect_all_widths(pair, wire, AMPLE, "a complete stream").reply("a complete stream")
}

/// The whole reply for a request that has its own tools, if there is one.
pub fn collect_each_width(handler: impl Fn() -> ResponseTranslator, wire: &Bytes) -> Option<Value> {
    let whole = collect_with(handler(), wire, usize::MAX, AMPLE);
    for width in [1, 7, 64] {
        assert_eq!(collect_with(handler(), wire, width, AMPLE), whole);
    }
    match whole {
        End::Reply(body) => Some(body),
        _ => None,
    }
}

/// Collect in pieces of every width, with one result.
fn collect_all_widths(
    pair: DialectPair,
    wire: &Bytes,
    limits: CollectLimits,
    context: &str,
) -> End {
    let whole = collect(pair, wire, usize::MAX, limits);
    for width in [1, 7, 64] {
        let split = collect(pair, wire, width, limits);
        assert_eq!(split, whole, "width {width} {context}");
    }
    whole
}

fn collected(pair: DialectPair) -> Route {
    let (from, to) = (Form::Sse, Form::Json);
    Route { pair, from, to }
}

fn synthetic(pair: DialectPair) -> Route {
    let (from, to) = (Form::Json, Form::Sse);
    Route { pair, from, to }
}

#[test]
fn collected_streams_keep_their_meaning() {
    for pair in pairs() {
        for sent in replies() {
            for shape in SHAPES {
                let events = events(pair.upstream, &sent, shape);
                for spelling in SPELLINGS {
                    let wire = sse(&events, spelling);
                    let context = format!("{pair:?} {shape:?} {spelling:?} {sent:?}");
                    let body = collect_all_widths(pair, &wire, AMPLE, &context).reply(&context);
                    let seen = normal(read_whole(pair.client, &body));
                    assert_eq!(seen, expected(collected(pair), &sent), "{context} {body}");
                }
            }
        }
    }
}

#[test]
fn whole_replies_become_streams_with_the_same_meaning() {
    for pair in pairs() {
        for sent in replies() {
            let context = format!("{pair:?} {sent:?}");
            let body = whole(pair.upstream, &sent).to_string();
            let out = handler(pair).sse_from_json(body.as_bytes(), 1 << 20);
            let out = out.unwrap_or_else(|error| panic!("{context}: {error}"));
            let seen = normal(read_stream(pair.client, &out));
            assert_eq!(seen, expected(synthetic(pair), &sent), "{context}");
        }
    }
}

/// The two bridges are inverse for a native reply, field by field.
#[test]
fn native_replies_survive_both_bridges() {
    for dialect in TEXT {
        let pair = DialectPair {
            client: dialect,
            upstream: dialect,
        };
        for sent in replies() {
            let body = whole(dialect, &sent);
            let out = handler(pair).sse_from_json(body.to_string().as_bytes(), 1 << 20);
            let wire = out.unwrap();
            let context = format!("{pair:?} {sent:?}");
            let back = collect_all_widths(pair, &wire, AMPLE, &context);
            assert_eq!(back, End::Reply(body), "{context}");
        }
    }
}

#[test]
fn a_cut_off_call_is_a_partial_reply_in_both_bridges() {
    let sent = reply(
        [
            text("One moment."),
            call("c1", "forecast", r#"{"city":"Bay"}"#),
            call("c2", "tides", r#"{"city":"B"#),
        ],
        Stop::Length,
    );
    for pair in pairs() {
        for shape in [
            Shape::Deltas(1),
            Shape::Deltas(4),
            Shape::Deltas(usize::MAX),
        ] {
            let context = format!("{pair:?} {shape:?}");
            let wire = sse(&events(pair.upstream, &sent, shape), Spelling::Plain);
            let body = collect_all_widths(pair, &wire, AMPLE, &context).reply(&context);
            let seen = normal(read_whole(pair.client, &body));
            assert_eq!(seen, expected(collected(pair), &sent), "{context} {body}");
        }
        let body = whole(pair.upstream, &sent).to_string();
        let out = handler(pair).sse_from_json(body.as_bytes(), 1 << 20);
        let seen = normal(read_stream(pair.client, &out.unwrap()));
        assert_eq!(seen, expected(synthetic(pair), &sent), "{pair:?}");
    }
}

/// A reply that ends without its terminal, inside an event, with a failure or
/// with invalid JSON is never returned as a reply.
#[test]
fn a_broken_stream_has_no_whole_reply() {
    let sent = reply(
        [thought("Hm."), text("Sunny now"), call("c1", "tides", "{}")],
        Stop::Tools,
    );
    let invalid = std::mem::discriminant(&DialectError::InvalidJson(""));
    for pair in pairs() {
        for shape in [Shape::Deltas(4), Shape::Eager] {
            let prefix = sse(&body_events(pair.upstream, &sent, shape), Spelling::Plain);
            let ending = |tail: &str| {
                let wire = Bytes::from([&prefix[..], tail.as_bytes()].concat());
                collect_all_widths(pair, &wire, AMPLE, &format!("{pair:?} {shape:?} {tail:?}"))
            };
            assert_eq!(ending(""), End::Truncated, "{pair:?}");
            assert_eq!(ending("data: {\"id\":\"r1\",\"ty"), End::Truncated);
            assert_eq!(ending("event: ping\n"), End::Truncated);
            assert_eq!(ending(": waiting\n\n"), End::Truncated);
            let End::Rejected((kind, _)) = ending("data: {\"id\":}\n\n") else {
                panic!("{pair:?} accepted invalid JSON");
            };
            assert_eq!(kind, invalid);

            // The failure wins over everything that arrived before it.
            let failure = failure_event(pair.upstream);
            let End::Failed(status, body) = ending(&format!("data: {failure}\n\n")) else {
                panic!("{pair:?} hides a failure");
            };
            let expected = match pair.upstream {
                MESSAGES | GEMINI => 503,
                _ => 500,
            };
            assert_eq!(status, expected, "{pair:?} {body}");
            assert_eq!(body["error"]["message"], "down", "{pair:?} {body}");
            assert_eq!(body["type"] == "error", pair.client == MESSAGES);
        }
        assert_eq!(collect(pair, &Bytes::new(), 1, AMPLE), End::Truncated);
    }
}

#[test]
fn a_whole_reply_without_an_end_or_with_a_failure_is_no_reply() {
    let sent = reply([text("Sunny")], Stop::End);
    for pair in pairs() {
        let stream = |body: &str| {
            let end = End::of(handler(pair).sse_from_json(body.as_bytes(), 1 << 20));
            // Without a conversion `json` does not look at the body.
            if pair.client != pair.upstream {
                let body = Bytes::from(body.to_owned());
                let whole = End::of(handler(pair).json(body.clone()));
                assert_eq!(whole, end, "{pair:?}");
                if let Ok(value) = serde_json::from_slice(&body) {
                    let parsed = handler(pair).json_value(value);
                    let parsed = End::of(parsed.map(|value| value.to_string().into()));
                    assert_eq!(parsed, end, "{pair:?}");
                }
            }
            end
        };
        let body = whole(pair.upstream, &sent);
        let text = body.to_string();
        assert_eq!(stream(&text[..text.len() - 9]), End::Truncated, "{pair:?}");
        assert_eq!(stream(""), End::Truncated, "{pair:?}");
        assert!(matches!(stream("{]"), End::Rejected(_)), "{pair:?}");
        assert_eq!(stream("{}"), End::Truncated, "{pair:?}");

        let mut open = body;
        match pair.upstream {
            CHAT => open["choices"][0]["finish_reason"] = Value::Null,
            RESPONSES => open["status"] = "in_progress".into(),
            MESSAGES => open["stop_reason"] = Value::Null,
            _ => {
                let candidate = open["candidates"][0].as_object_mut().unwrap();
                candidate.remove("finishReason");
            }
        }
        assert_eq!(stream(&open.to_string()), End::Truncated, "{pair:?}");

        let mut failure = failure_event(pair.upstream);
        if pair.upstream == RESPONSES {
            failure = failure["response"].take();
        }
        let End::Failed(status, body) = stream(&failure.to_string()) else {
            panic!("{pair:?} hides a failure");
        };
        assert!([500, 503].contains(&status), "{pair:?}");
        assert_eq!(body["error"]["message"], "down", "{pair:?} {body}");
    }
}

#[test]
fn each_limit_is_exact_and_reported() {
    let sent = reply(
        [
            thought("Check."),
            text("One moment."),
            call("c1", "forecast", r#"{"city":"Bay"}"#),
        ],
        Stop::Tools,
    );
    for pair in pairs() {
        for shape in [Shape::Deltas(1), Shape::Eager] {
            let context = format!("{pair:?} {shape:?}");
            let wire = sse(&events(pair.upstream, &sent, shape), Spelling::Plain);
            let limited = |wire_bytes, reply_bytes| {
                let limits = CollectLimits {
                    wire_bytes,
                    reply_bytes,
                };
                collect_all_widths(pair, &wire, limits, &context)
            };
            let ample = collect(pair, &wire, usize::MAX, AMPLE);
            assert_eq!(limited(wire.len(), 1 << 20), ample, "{context}");
            for wire_bytes in [0, 1, wire.len() / 2] {
                let end = limited(wire_bytes, 1 << 20);
                assert_eq!(end, End::TooLarge(ReplyLimit::WireBytes), "{context}");
            }
            // The limit covers the content, but a reply is never much larger
            // than its limit allows and never silently shortened.
            let content = "Check.One moment.forecast{\"city\":\"Bay\"}".len();
            for reply_bytes in [0, 5, content - 1] {
                let end = limited(1 << 20, reply_bytes);
                assert_eq!(end, End::TooLarge(ReplyLimit::ReplyBytes), "{context}");
            }
            assert_eq!(limited(1 << 20, content + 600), ample, "{context}");
        }
        let body = whole(pair.upstream, &sent).to_string();
        let stream = |limit| handler(pair).sse_from_json(body.as_bytes(), limit);
        let size = stream(usize::MAX).unwrap().len();
        assert_eq!(stream(size).unwrap().len(), size);
        for limit in [0, size / 2, size - 1] {
            let end = End::of(stream(limit));
            assert_eq!(end, End::TooLarge(ReplyLimit::OutputBytes), "{pair:?}");
        }
    }
}

/// Zeros that a format needs as placeholders are not counts.
#[test]
fn placeholder_counts_are_not_reported_as_usage() {
    let mut sent = reply([text("Sunny")], Stop::End);
    let wire_with = |sent: &Reply, counts: Option<Value>| {
        let mut events = events(MESSAGES, sent, Shape::Deltas(4));
        events[0]["message"]["usage"] = json!({"input_tokens":0,"output_tokens":0});
        if let Some(counts) = counts {
            let at = events.len() - 2;
            events[at]["usage"] = counts;
        }
        sse(&events, Spelling::Plain)
    };
    sent.usage = None;
    for client in TEXT {
        let pair = DialectPair {
            client,
            upstream: MESSAGES,
        };
        let unknown = collect_all_widths(pair, &wire_with(&sent, None), AMPLE, "unknown");
        let unknown = unknown.reply("unknown");
        if client == MESSAGES {
            // The provider's own fields stay, without the placeholder.
            assert_eq!(unknown["usage"], json!({"input_tokens":0}));
        } else {
            assert_eq!(read_whole(client, &unknown).usage, None, "{unknown}");
        }
        let zero = json!({"input_tokens":0,"output_tokens":0});
        let zero = collect_all_widths(pair, &wire_with(&sent, Some(zero)), AMPLE, "zero");
        let reported = read_whole(client, &zero.reply("zero")).usage;
        let none_used = Usage {
            input: 0,
            cached: 0,
            output: 0,
            reasoning: 0,
        };
        assert_eq!(reported, Some(none_used), "{client:?}");
    }
}

/// A search without counts must not look like a report of zero tokens.
#[test]
fn a_search_does_not_invent_counts() {
    let body = json!({"responseId":"r1","modelVersion":"weather","candidates":[{"index":0,
        "content":{"role":"model","parts":[{"text":"Sunny"}]},"finishReason":"STOP",
        "groundingMetadata":{"webSearchQueries":["weather"],"groundingChunks":[
            {"web":{"uri":"https://example.com","title":"Example"}}]}}]});
    let wire = sse(std::slice::from_ref(&body), Spelling::Plain);
    for client in [CHAT, RESPONSES, MESSAGES] {
        let pair = DialectPair {
            client,
            upstream: GEMINI,
        };
        let out = handler(pair).json_value(body.clone()).unwrap();
        assert!(out["usage"].is_null(), "{client:?} {out}");
        let out = collect(pair, &wire, 7, AMPLE).reply("search");
        assert!(out["usage"].is_null(), "{client:?} {out}");
        if client != MESSAGES {
            let run = convert(handler(pair), &wire, usize::MAX);
            assert!(!run.out.contains("_tokens"), "{client:?} {}", run.out);
        }
    }
}

#[test]
fn malformed_arguments_of_a_finished_call_have_no_object_form() {
    for arguments in [r#"{"city":"#, "[1]", "null"] {
        let sent = reply(
            [text("One moment."), call("c1", "tides", arguments)],
            Stop::Tools,
        );
        for pair in pairs() {
            // The other formats cannot carry such arguments at all.
            if ![CHAT, RESPONSES].contains(&pair.upstream) {
                continue;
            }
            let finished =
                |text: &str| text.replace(r#""status":"incomplete""#, r#""status":"completed""#);
            let context = format!("{pair:?} {arguments}");
            let body = finished(&whole(pair.upstream, &sent).to_string());
            let accepts = handler(pair).json(body.clone().into()).is_ok();
            for shape in SHAPES {
                let wire = sse(&events(pair.upstream, &sent, shape), Spelling::Plain);
                let wire = finished(std::str::from_utf8(&wire).unwrap()).into();
                let end = collect_all_widths(pair, &wire, AMPLE, &context);
                assert_eq!(matches!(end, End::Reply(_)), accepts, "{context} {end:?}");
                assert_eq!(matches!(end, End::Rejected(_)), !accepts, "{context}");
            }
            let end = handler(pair).sse_from_json(body.as_bytes(), 1 << 20);
            assert_eq!(end.is_ok(), accepts, "{context}");
        }
    }
}

/// A Messages tool block can start with input. Deltas are the whole input and
/// replace it, also if the reply ends inside of them. Empty ones say nothing.
#[test]
fn deltas_replace_the_input_that_a_tool_block_starts_with() {
    let paris = r#"{"city":"Paris","day":2}"#;
    let calls = [
        call("c1", "tides", paris),
        call("c2", "tides", r#"{"city":"Oslo"}"#),
    ];
    let cut = [text("One moment."), call("c1", "tides", r#"{"city":"Par"#)];
    for (sent, shape) in [
        (reply(calls.clone(), Stop::Tools), Shape::Deltas(4)),
        (reply(calls.clone(), Stop::Tools), Shape::Deltas(usize::MAX)),
        (reply(cut, Stop::Length), Shape::Deltas(4)),
        // Only here the block starts with the input that counts.
        (reply(calls.clone(), Stop::Tools), Shape::Eager),
        (reply(calls, Stop::Length), Shape::Eager),
    ] {
        let mut wire = Vec::new();
        for mut event in events(MESSAGES, &sent, shape) {
            let is_call = event["content_block"]["type"] == "tool_use";
            let index = event["index"].clone();
            if is_call && shape != Shape::Eager {
                event["content_block"]["input"] = json!({"city":"Rome","hour":7});
            }
            wire.push(event);
            if is_call {
                wire.push(json!({"type":"content_block_delta","index":index,
                    "delta":{"type":"input_json_delta","partial_json":""}}));
            }
        }
        for spelling in SPELLINGS {
            let wire = sse(&wire, spelling);
            for client in TEXT {
                let pair = DialectPair {
                    client,
                    upstream: MESSAGES,
                };
                let context = format!("{client:?} {shape:?} {spelling:?} {sent:?}");
                let body = collect_all_widths(pair, &wire, AMPLE, &context).reply(&context);
                let seen = normal(read_whole(client, &body));
                assert_eq!(seen, expected(collected(pair), &sent), "{context} {body}");

                let run = convert_all_widths(pair, &wire, &context);
                if client == MESSAGES {
                    assert_native(client, &run.out, &wire);
                    continue;
                }
                assert_eq!(run.error, None, "{context}");
                let seen = normal(read_stream(client, run.out.as_bytes()));
                assert_eq!(seen, expected(streamed(pair), &sent), "{context}");
            }
        }
    }
}

/// Some upstreams send the object itself where the format has its text. The
/// text that was streamed before can have it in another spelling.
#[test]
fn arguments_can_arrive_as_an_object() {
    fn unquote(value: &mut Value) {
        match value {
            Value::Array(values) => values.iter_mut().for_each(unquote),
            Value::Object(fields) => {
                for (name, value) in fields {
                    let object = value.as_str().filter(|_| name == "arguments");
                    let object = object.and_then(|text| serde_json::from_str(text).ok());
                    match object.filter(Value::is_object) {
                        Some(object) => *value = object,
                        None => unquote(value),
                    }
                }
            }
            _ => {}
        }
    }
    let sent = reply(
        [
            call("c1", "tides", r#"{ "city": "Paris", "day": 2 }"#),
            call("c2", "tides", "{}"),
        ],
        Stop::Tools,
    );
    let shapes = [
        Shape::Deltas(4),
        Shape::Deltas(usize::MAX),
        Shape::Eager,
        Shape::Late,
    ];
    let odd = pairs().filter(|pair| [CHAT, RESPONSES].contains(&pair.upstream));
    for pair in odd.filter(|pair| pair.client != pair.upstream) {
        let DialectPair { client, upstream } = pair;
        let mut body = whole(upstream, &sent);
        unquote(&mut body);
        let body = body.to_string();
        let converted = handler(pair).json(body.clone().into()).unwrap();
        let seen = read_whole(client, &serde_json::from_slice(&converted).unwrap());
        assert_eq!(normal(seen), expected(buffered(pair), &sent), "{pair:?}");
        let stream = handler(pair).sse_from_json(body.as_bytes(), 1 << 20);
        let seen = normal(read_stream(client, &stream.unwrap()));
        assert_eq!(seen, expected(synthetic(pair), &sent), "{pair:?}");

        for shape in shapes {
            let context = format!("{pair:?} {shape:?}");
            let mut wire = events(upstream, &sent, shape);
            wire.iter_mut().for_each(unquote);
            let wire = sse(&wire, Spelling::Plain);
            let body = collect_all_widths(pair, &wire, AMPLE, &context).reply(&context);
            let seen = normal(read_whole(client, &body));
            assert_eq!(seen, expected(collected(pair), &sent), "{context}");
            let run = convert_all_widths(pair, &wire, &context);
            assert_eq!(run.error, None, "{context}");
            let seen = normal(read_stream(client, run.out.as_bytes()));
            assert_eq!(seen, expected(streamed(pair), &sent), "{context}");
        }
    }
}

/// At the start of a call an empty object only holds the place. At its end it
/// is the value, and contradicts what was streamed just like the text `{}`.
#[test]
fn a_final_empty_object_counts_like_its_text() {
    let paris = r#"{"city":"Paris"}"#;
    let item = |arguments: Option<&Value>| {
        let mut item = json!({"type":"function_call","id":"i0","call_id":"c1","name":"tides"});
        if let Some(arguments) = arguments {
            item["arguments"] = arguments.clone();
        }
        item
    };
    // The final value is in one of three events, or in none.
    let stream = |start: &Value, streamed: &str, end: Option<(usize, &Value)>| {
        let last = |place: usize| end.filter(|end| end.0 == place).map(|end| end.1);
        let call = |event: &str| json!({"type":event,"output_index":0,"item_id":"i0"});
        let mut wire = vec![json!({"type":"response.created",
            "response":{"id":"r1","model":"m","status":"in_progress","output":[]}})];
        let mut added = call("response.output_item.added");
        added["item"] = item(Some(start));
        wire.push(added);
        for piece in streamed.split_inclusive(':') {
            let mut delta = call("response.function_call_arguments.delta");
            delta["delta"] = json!(piece);
            wire.push(delta);
        }
        if let Some(value) = last(0) {
            let mut done = call("response.function_call_arguments.done");
            done["arguments"] = value.clone();
            wire.push(done);
        }
        if let Some(value) = last(1) {
            let mut done = call("response.output_item.done");
            done["item"] = item(Some(value));
            wire.push(done);
        }
        wire.push(json!({"type":"response.completed",
            "response":{"id":"r1","model":"m","status":"completed","output":[item(last(2))]}}));
        sse(&wire, Spelling::Plain)
    };
    for client in [CHAT, MESSAGES, GEMINI] {
        let pair = DialectPair {
            client,
            upstream: RESPONSES,
        };
        for start in [json!(""), json!({}), json!("{}")] {
            let context = format!("{client:?} {start}");
            let wire = stream(&start, paris, None);
            let body = collect_all_widths(pair, &wire, AMPLE, &context).reply(&context);
            let seen = normal(read_whole(client, &body)).parts;
            assert_eq!(seen, [call("c1", "tides", paris)], "{context}");

            for (streamed, is_reply) in [(paris, false), ("{}", true), ("", true)] {
                for place in 0..3 {
                    let context = format!("{context} {streamed} {place}");
                    let [text, object] = [json!("{}"), json!({})].map(|end| {
                        let wire = stream(&start, streamed, Some((place, &end)));
                        let run = convert_all_widths(pair, &wire, &context);
                        (collect_all_widths(pair, &wire, AMPLE, &context), run)
                    });
                    assert_eq!(object, text, "{context}");
                    assert_eq!(matches!(object.0, End::Reply(_)), is_reply, "{context}");
                }
            }
        }
        // Chat Completions has no final value, only the start.
        let pair = DialectPair {
            client,
            upstream: CHAT,
        };
        let sent = reply([call("c1", "tides", paris)], Stop::Tools);
        let mut wire = events(CHAT, &sent, Shape::Deltas(4));
        let starts = wire.iter_mut().filter_map(|event| {
            let call = event.pointer_mut("/choices/0/delta/tool_calls/0/function")?;
            call.get("name").is_some().then_some(call)
        });
        let starts: Vec<_> = starts.map(|call| call["arguments"] = json!({})).collect();
        assert_eq!(starts.len(), 1);
        if client != CHAT {
            let wire = sse(&wire, Spelling::Plain);
            let body = collect_all_widths(pair, &wire, AMPLE, "start").reply("start");
            let seen = normal(read_whole(client, &body));
            assert_eq!(seen, expected(collected(pair), &sent));
        }
    }
}

/// A call without arguments, as whole reply and as stream. If the reply was
/// cut short, only a value shows that there is no more to come.
#[test]
fn a_call_without_arguments_is_the_same_in_both_forms() {
    fn set(value: &mut Value, arguments: Option<&Value>) {
        match value {
            Value::Array(values) => values.iter_mut().for_each(|value| set(value, arguments)),
            Value::Object(fields) if fields.contains_key("arguments") => {
                // The status is optional, and here only the end can tell.
                fields.remove("status");
                match arguments {
                    Some(arguments) => fields["arguments"] = arguments.clone(),
                    None => drop(fields.remove("arguments")),
                }
            }
            Value::Object(fields) => fields.values_mut().for_each(|value| set(value, arguments)),
            _ => {}
        }
    }
    let forms = [
        (None, false),
        (Some(Value::Null), false),
        (Some(json!("")), false),
        (Some(json!("{}")), true),
        (Some(json!({})), true),
    ];
    let odd = pairs().filter(|pair| [CHAT, RESPONSES].contains(&pair.upstream));
    for pair in odd.filter(|pair| pair.client != pair.upstream) {
        let DialectPair { client, upstream } = pair;
        for stop in [Stop::Tools, Stop::Length] {
            for (arguments, is_value) in &forms {
                let context = format!("{pair:?} {stop:?} {arguments:?}");
                let is_done = stop == Stop::Tools || *is_value;
                let sent = reply([call("c1", "tides", "{}")], stop);
                let mut body = whole(upstream, &sent);
                set(&mut body, arguments.as_ref());
                let body = handler(pair).json(body.to_string().into()).unwrap();
                let body = serde_json::from_slice(&body).unwrap();
                let from_whole = normal(read_whole(client, &body)).parts;
                let expected = match client {
                    _ if is_done => vec![call("c1", "tides", "{}")],
                    CHAT | RESPONSES => vec![call("c1", "tides", "")],
                    _ => Vec::new(),
                };
                assert_eq!(from_whole, expected, "{context}");

                let is_start = arguments.as_ref().is_some_and(Value::is_object);
                if upstream == CHAT && stop == Stop::Length && is_start {
                    // In a stream this can be the start of a call that was cut.
                    continue;
                }
                let mut wire = events(upstream, &sent, Shape::Late);
                let set = |event| set(event, arguments.as_ref());
                wire.iter_mut().for_each(set);
                let wire = sse(&wire, Spelling::Plain);
                let body = collect_all_widths(pair, &wire, AMPLE, &context).reply(&context);
                let from_stream = normal(read_whole(client, &body)).parts;
                assert_eq!(from_stream, from_whole, "{context}");
            }
        }
    }
}

/// Fields that the library does not know, exactly as each provider sends them.
#[test]
fn native_bridges_keep_unknown_fields() {
    let bodies = [
        (
            CHAT,
            json!({"id":"r1","object":"chat.completion","created":1,"model":"m",
                "system_fingerprint":"fp","x_provider":{"region":"eu"},
                "choices":[
                    {"index":0,"message":{"role":"assistant","content":"a","x_note":"n"},
                        "logprobs":{"content":[{"token":"a","logprob":-0.5}]},
                        "finish_reason":"stop","x_filter":[1]},
                    {"index":1,"message":{"role":"assistant","content":null,"tool_calls":[
                        {"id":"c1","type":"function","x_tag":"t",
                            "function":{"name":"f","arguments":"{}"}}]},
                        "finish_reason":"tool_calls"}],
                "usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3,"x_cost":0.5}}),
        ),
        (
            RESPONSES,
            json!({"id":"r1","object":"response","created_at":1,"model":"m",
                "status":"completed","x_provider":{"region":"eu"},"output":[
                    {"id":"i0","type":"reasoning","summary":[{"type":"summary_text","text":"s"}],
                        "content":[{"type":"reasoning_text","text":"t"}],
                        "encrypted_content":"e","status":"completed"},
                    {"id":"i1","type":"x_tool_call","action":{"q":"w"},"status":"completed"},
                    {"id":"i2","type":"message","role":"assistant","phase":"final_answer",
                        "status":"completed","content":[{"type":"output_text","text":"a",
                        "annotations":[{"type":"url_citation","start_index":0,"end_index":1,
                            "url":"https://example.com","title":"x"}],
                        "logprobs":[{"token":"a","logprob":-0.5}]}]}],
                "usage":{"input_tokens":1,"output_tokens":2,"total_tokens":3,"x_cost":0.5}}),
        ),
        (
            MESSAGES,
            json!({"id":"r1","type":"message","role":"assistant","model":"m","content":[
                    {"type":"thinking","thinking":"t","signature":"s"},
                    {"type":"redacted_thinking","data":"d"},
                    {"type":"server_tool_use","id":"s1","name":"web_search","input":{"query":"w"}},
                    {"type":"web_search_tool_result","tool_use_id":"s1","content":[]},
                    {"type":"text","text":"a","citations":[{"type":"char_location","x":1}]},
                    {"type":"tool_use","id":"c1","name":"f","input":{},"caller":{"type":"direct"}}],
                "stop_reason":"tool_use","stop_sequence":null,"x_provider":{"region":"eu"},
                "container":{"id":"k"},"context_management":{"applied_edits":[]},
                "usage":{"input_tokens":1,"output_tokens":2,"service_tier":"standard"}}),
        ),
        (
            GEMINI,
            json!({"responseId":"r1","modelVersion":"m","x_provider":{"region":"eu"},
                "candidates":[{"index":0,"x_score":0.5,"content":{"role":"model","parts":[
                    {"text":"t","thought":true},{"text":"a","thoughtSignature":"Zg=="},
                    {"text":"b"},{"executableCode":{"language":"PYTHON","code":"1"}},
                    {"functionCall":{"name":"f","args":{}}}]},"finishReason":"STOP",
                    "citationMetadata":{"citationSources":[{"uri":"https://example.com"}]}}],
                "usageMetadata":{"promptTokenCount":1,"totalTokenCount":1}}),
        ),
    ];
    for (dialect, body) in bodies {
        let pair = DialectPair {
            client: dialect,
            upstream: dialect,
        };
        let wire = handler(pair).sse_from_json(body.to_string().as_bytes(), 1 << 20);
        let wire = wire.unwrap();
        let back = collect_all_widths(pair, &wire, AMPLE, &format!("{dialect:?}"));
        assert_eq!(back, End::Reply(body));
    }
}

/// Stop sequences that the upstream cannot enforce still end the text.
#[test]
fn emulated_stop_sequences_work_in_both_bridges() {
    let pair = DialectPair {
        client: MESSAGES,
        upstream: RESPONSES,
    };
    let request = Bytes::from_static(
        br#"{"model":"weather","max_tokens":64,"stop_sequences":["END"],
            "messages":[{"role":"user","content":"hi"}]}"#,
    );
    let handler = || {
        let options = koaiu_dialect::RequestOptions::default().emulate_stop_sequences();
        let sent = pair.request_with_options(&request, &options).unwrap();
        sent.into_parts().1
    };
    let sent = reply([text("Sunny END of story")], Stop::End);
    let wire = sse(&events(RESPONSES, &sent, Shape::Deltas(2)), Spelling::Plain);
    let mut collector = handler().collect(AMPLE);
    assert!(collector.push(wire).is_continue());
    let body: Value = serde_json::from_slice(&collector.finish().unwrap()).unwrap();
    assert_eq!(body["content"][0]["text"], "Sunny ");
    assert_eq!(body["stop_reason"], "stop_sequence");
    assert_eq!(body["stop_sequence"], "END");

    let body = whole(RESPONSES, &sent).to_string();
    let out = handler().sse_from_json(body.as_bytes(), 1 << 20).unwrap();
    let out = std::str::from_utf8(&out).unwrap();
    assert!(!out.contains("story"));
    assert!(out.contains(r#""stop_reason":"stop_sequence","stop_sequence":"END""#));
}
