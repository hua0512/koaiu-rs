//! Conversations of several rounds with an upstream that leaves out call IDs
//! or uses them twice.
use std::{collections::HashMap, ops::ControlFlow};

use koaiu_dialect::{
    CollectLimits, RequestOptions, ResponseOptions, ResponseTranslator,
    diagnostics::ConversionCode, reasoning::strip_chat_signed_id,
};

use super::*;

/// The argument tells the calls of a conversation apart.
fn part(id: Option<&str>, days: u64) -> Value {
    let mut call = json!({"name":"forecast","args":{"days":days}});
    if let Some(id) = id {
        call["id"] = json!(id);
    }
    json!({"functionCall":call})
}

fn result_of(days: u64) -> String {
    format!("result {days}")
}

/// A call and its result in the history of a client.
fn exchange(client: Dialect, calls: &[(String, u64)]) -> Vec<Value> {
    let arguments = |days: u64| json!({"days":days}).to_string();
    let calls = calls.iter().map(|(id, days)| (id, *days));
    match client {
        CHAT => {
            let made = calls.clone().map(|(id, days)| {
                json!({"id":id,"type":"function",
                    "function":{"name":"forecast","arguments":arguments(days)}})
            });
            let made: Vec<_> = made.collect();
            let turn = json!({"role":"assistant","content":null,"tool_calls":made});
            let results = calls.map(
                |(id, days)| json!({"role":"tool","tool_call_id":id,"content":result_of(days)}),
            );
            std::iter::once(turn).chain(results).collect()
        }
        RESPONSES => {
            let made = calls.clone().map(|(id, days)| {
                json!({"type":"function_call","call_id":id,"name":"forecast",
                    "arguments":arguments(days)})
            });
            let results = calls.map(|(id, days)| {
                json!({"type":"function_call_output","call_id":id,"output":result_of(days)})
            });
            made.chain(results).collect()
        }
        GEMINI => {
            let made: Vec<_> = calls
                .clone()
                .map(|(id, days)| part(Some(id), days))
                .collect();
            let results = calls.map(|(id, days)| {
                json!({"functionResponse":{"id":id,"name":"forecast",
                    "response":{"result":result_of(days)}}})
            });
            let results: Vec<_> = results.collect();
            vec![
                json!({"role":"model","parts":made}),
                json!({"role":"user","parts":results}),
            ]
        }
        _ => {
            let made = calls.clone().map(|(id, days)| {
                json!({"type":"tool_use","id":id,"name":"forecast","input":{"days":days}})
            });
            let made: Vec<_> = made.collect();
            let results = calls.map(|(id, days)| {
                json!({"type":"tool_result","tool_use_id":id,"content":result_of(days)})
            });
            let results: Vec<_> = results.collect();
            vec![
                json!({"role":"assistant","content":made}),
                json!({"role":"user","content":results}),
            ]
        }
    }
}

fn request(client: Dialect, history: &[Value]) -> Bytes {
    let first = match client {
        GEMINI => json!({"role":"user","parts":[{"text":"hi"}]}),
        _ => json!({"role":"user","content":"hi"}),
    };
    let mut turns = vec![first];
    turns.extend_from_slice(history);
    let body = match client {
        GEMINI => json!({"contents":turns}),
        RESPONSES => json!({"model":"m","input":turns}),
        _ => json!({"model":"m","max_tokens":9,"messages":turns}),
    };
    Bytes::from(body.to_string())
}

/// Every call that the upstream sees has its own ID and its own result.
fn assert_linked(upstream: Dialect, sent: &Bytes, count: usize) {
    let sent: Value = serde_json::from_slice(sent).unwrap();
    let entries = |list: &str, nested: &str| -> Vec<Value> {
        let turns = sent[list].as_array().unwrap().iter();
        let nested = turns.flat_map(|turn| match turn[nested].as_array() {
            Some(nested) => nested.clone(),
            None => vec![turn.clone()],
        });
        nested.collect()
    };
    let mut calls = HashMap::new();
    let mut results = Vec::new();
    let entries = match upstream {
        CHAT => entries("messages", "tool_calls"),
        RESPONSES => entries("input", ""),
        MESSAGES => entries("messages", "content"),
        _ => entries("contents", "parts"),
    };
    let text = |value: &Value| value.as_str().unwrap().to_owned();
    for entry in &entries {
        if let Some(call) = entry.get("functionCall") {
            calls.insert(text(&call["id"]), call["args"].clone());
        } else if let Some(result) = entry.get("functionResponse") {
            results.push((text(&result["id"]), result["response"].to_string()));
        } else if let Some(function) = entry.get("function") {
            let arguments = serde_json::from_str(function["arguments"].as_str().unwrap());
            calls.insert(text(&entry["id"]), arguments.unwrap());
        } else if entry["role"] == "tool" {
            results.push((text(&entry["tool_call_id"]), text(&entry["content"])));
        } else if entry["type"] == "function_call" {
            let arguments = serde_json::from_str(entry["arguments"].as_str().unwrap());
            calls.insert(text(&entry["call_id"]), arguments.unwrap());
        } else if entry["type"] == "function_call_output" {
            results.push((text(&entry["call_id"]), text(&entry["output"])));
        } else if entry["type"] == "tool_use" {
            calls.insert(text(&entry["id"]), entry["input"].clone());
        } else if entry["type"] == "tool_result" {
            results.push((text(&entry["tool_use_id"]), entry["content"].to_string()));
        }
    }
    assert_eq!((calls.len(), results.len()), (count, count), "{sent}");
    for (id, result) in results {
        let days = calls[&id]["days"].as_u64().unwrap();
        assert!(result.contains(&result_of(days)), "{sent}");
    }
}

/// One reply as each upstream writes it: whole, and streamed in several ways.
struct Spoken {
    whole: Value,
    streams: Vec<Vec<Value>>,
}

fn gemini(parts: &[Value], finish: Option<&str>) -> Value {
    let mut candidate = json!({"index":0,"content":{"role":"model","parts":parts}});
    if let Some(finish) = finish {
        candidate["finishReason"] = json!(finish);
    }
    json!({"candidates":[candidate],"responseId":"r","modelVersion":"m"})
}

fn gemini_reply(parts: &[Value]) -> Spoken {
    let whole = gemini(parts, Some("STOP"));
    let parts = parts.iter();
    let mut events: Vec<_> = parts
        .map(|part| gemini(std::slice::from_ref(part), None))
        .collect();
    events.push(gemini(&[], Some("STOP")));
    Spoken {
        streams: vec![vec![whole.clone()], events],
        whole,
    }
}

fn chat(field: &str, content: &Value, finish: Option<&str>) -> Value {
    let kind = if field == "delta" {
        "chat.completion.chunk"
    } else {
        "chat.completion"
    };
    json!({"id":"r","object":kind,"created":1,"model":"m",
        "choices":[{"index":0,field:content,"finish_reason":finish}]})
}

fn chat_stream(deltas: impl IntoIterator<Item = Value>, finish: &str) -> Vec<Value> {
    let events = deltas.into_iter().map(|delta| chat("delta", &delta, None));
    let end = [chat("delta", &json!({}), Some(finish)), Value::Null];
    events.chain(end).collect()
}

/// Calls in `tool_calls`. `None` leaves the field out and `Some("")` is empty.
fn chat_reply(calls: &[(Option<&str>, u64)]) -> Spoken {
    let arguments = |days: u64| json!({"days":days}).to_string();
    let entry = |id: Option<&str>, arguments: &str| {
        let mut entry = json!({"type":"function",
            "function":{"name":"forecast","arguments":arguments}});
        if let Some(id) = id {
            entry["id"] = json!(id);
        }
        entry
    };
    let whole: Vec<_> = calls
        .iter()
        .map(|(id, days)| entry(*id, &arguments(*days)))
        .collect();
    let indexed = |index: usize, mut entry: Value| {
        entry["index"] = json!(index);
        entry
    };
    let at_once: Vec<_> = whole
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, e)| indexed(i, e))
        .collect();
    let names = calls
        .iter()
        .enumerate()
        .map(|(i, (id, _))| indexed(i, entry(*id, "")));
    // The arguments of all calls alternate after the calls were announced.
    let pieces = [0..4, 4..usize::MAX].into_iter().flat_map(|range| {
        calls.iter().enumerate().map(move |(i, (_, days))| {
            let arguments = arguments(*days);
            let piece = &arguments[range.start..range.end.min(arguments.len())];
            json!({"index":i,"function":{"arguments":piece}})
        })
    });
    let deltas = names
        .chain(pieces)
        .map(|entry| json!({"tool_calls":[entry]}));
    Spoken {
        whole: chat(
            "message",
            &json!({"role":"assistant","content":null,"tool_calls":whole}),
            Some("tool_calls"),
        ),
        streams: vec![
            chat_stream(
                [json!({"role":"assistant","tool_calls":at_once})],
                "tool_calls",
            ),
            chat_stream(deltas, "tool_calls"),
        ],
    }
}

/// One call in the deprecated field, which has no place for an ID.
fn legacy_reply(days: u64) -> Spoken {
    let arguments = json!({"days":days}).to_string();
    let call = json!({"name":"forecast","arguments":arguments});
    let whole = json!({"role":"assistant","content":null,"function_call":call});
    let mut padded = whole.clone();
    padded["tool_calls"] = json!([]);
    let (start, end) = arguments.split_at(5);
    let pieces = [
        json!({"role":"assistant","function_call":{"name":"forecast","arguments":""}}),
        json!({"function_call":{"arguments":start}}),
        json!({"tool_calls":[],"function_call":{"arguments":end}}),
    ];
    Spoken {
        streams: vec![
            chat_stream([whole.clone()], "function_call"),
            chat_stream([padded], "function_call"),
            chat_stream(pieces, "function_call"),
        ],
        whole: chat("message", &whole, Some("function_call")),
    }
}

/// Calls without a `call_id`, which this format requires.
fn responses_reply(calls: &[(Option<&str>, u64)]) -> Spoken {
    let items = calls.iter().map(|(id, days)| {
        let mut item = json!({"type":"function_call","status":"completed","name":"forecast",
            "arguments":json!({"days":days}).to_string()});
        if let Some(id) = id {
            item["call_id"] = json!(id);
        }
        item
    });
    let items: Vec<_> = items.collect();
    let whole = json!({"id":"r","object":"response","created_at":1,"model":"m",
        "status":"completed","output":items});
    let completed = json!({"type":"response.completed","response":whole});
    let live = items.iter().enumerate().flat_map(|(index, item)| {
        ["added", "done"].map(|step| {
            json!({"type":format!("response.output_item.{step}"),"output_index":index,"item":item})
        })
    });
    Spoken {
        streams: vec![
            vec![completed.clone()],
            live.chain([completed.clone()]).collect(),
        ],
        whole,
    }
}

/// The calls that a client sees, for each way to deliver the same reply.
fn calls_in_every_form(
    client: Dialect,
    spoken: &Spoken,
    prepare: impl Fn() -> ResponseTranslator,
) -> Vec<(String, u64)> {
    let body = Bytes::from(spoken.whole.to_string());
    let mut seen = vec![
        read_whole(
            client,
            &serde_json::from_slice(&prepare().json(body.clone()).unwrap()).unwrap(),
        ),
        read_stream(client, &prepare().sse_from_json(&body, 1 << 20).unwrap()),
    ];
    for events in &spoken.streams {
        let wire = sse(events, Spelling::Plain);
        for width in [1, 7, usize::MAX] {
            let split = || {
                let ends = (0..wire.len()).step_by(width.min(wire.len()));
                ends.map(|at| wire.slice(at..at.saturating_add(width).min(wire.len())))
            };
            let mut chunks = prepare().chunks();
            let mut out = Vec::new();
            for piece in split() {
                out.extend_from_slice(&chunks.push(piece).bytes);
            }
            let end = chunks.finish();
            assert!(end.error.is_none() && end.outcome.succeeded());
            out.extend_from_slice(&end.bytes);
            seen.push(read_stream(client, &out));

            let mut reply = prepare().collect(CollectLimits {
                wire_bytes: 1 << 20,
                reply_bytes: 1 << 20,
            });
            for piece in split() {
                assert_eq!(reply.push(piece), ControlFlow::Continue(()));
            }
            let body = reply.finish().unwrap();
            seen.push(read_whole(client, &serde_json::from_slice(&body).unwrap()));
        }
    }
    let calls = |reply: Reply| -> Vec<(String, u64)> {
        assert_eq!(reply.stop, Stop::Tools);
        let calls = reply.parts.into_iter().filter_map(|part| match part {
            Part::Call { id, arguments, .. } => {
                let arguments: Value = serde_json::from_str(&arguments).unwrap();
                Some((id, arguments["days"].as_u64().unwrap()))
            }
            _ => None,
        });
        calls.collect()
    };
    let mut seen = seen.into_iter().map(calls);
    let first = seen.next().unwrap();
    for other in seen {
        assert_eq!(other, first, "{client:?}");
    }
    first
}

/// Play a conversation for every client. Each round is a reply and the IDs
/// that the client must see for its calls.
fn converse(upstream: Dialect, rounds: &[(Spoken, Vec<&str>)]) {
    for client in TEXT.into_iter().filter(|client| *client != upstream) {
        let pair = DialectPair { client, upstream };
        let options = RequestOptions::default().with_model("m");
        let mut history = Vec::new();
        let mut count = 0;
        for (spoken, expected) in rounds {
            let body = request(client, &history);
            let prepare = || {
                let sent = pair.request_with_options(&body, &options).unwrap();
                let (sent, reply) = sent.into_parts();
                assert_linked(upstream, &sent, count);
                reply
            };
            let calls = calls_in_every_form(client, spoken, prepare);
            let ids = calls.iter().map(|(id, _)| strip_chat_signed_id(id));
            assert_eq!(ids.collect::<Vec<_>>(), *expected, "{pair:?}");
            history.extend(exchange(client, &calls));
            count += calls.len();
        }
        let body = request(client, &history);
        let sent = pair.request_with_options(&body, &options).unwrap();
        assert_linked(upstream, sent.body(), count);
    }
}

#[test]
fn calls_without_ids_stay_apart_over_several_rounds() {
    let mut signed = part(None, 1);
    signed["thoughtSignature"] = json!("theirs");
    let first = [
        json!({"text":"plan","thought":true}),
        json!({"text":"Let me see. "}),
        signed,
        part(None, 2),
    ];
    let second = [
        part(Some("call_3"), 3),
        json!({"text":"And "}),
        part(None, 4),
        // The history has this ID, so a result would fit two calls.
        part(Some("call_0"), 5),
        part(None, 6),
        part(Some("x"), 7),
        // This reply gave the ID away before the upstream used it.
        part(Some("call_2"), 8),
    ];
    converse(
        GEMINI,
        &[
            (gemini_reply(&first), vec!["call_0", "call_1"]),
            (
                gemini_reply(&second),
                vec!["call_3", "call_2", "call_4", "call_5", "x", "call_6"],
            ),
            (gemini_reply(&[part(None, 9)]), vec!["call_7"]),
        ],
    );
}

/// The same rules hold for the formats that require an ID.
#[test]
fn repeated_and_missing_ids_of_other_upstreams_stay_apart_too() {
    let first = [(None, 1), (None, 2)];
    let second = [
        (Some("a"), 3),
        (Some(""), 4),
        (Some("a"), 5),
        (Some("call_0"), 6),
    ];
    let third = [(Some("a"), 7), (Some("b"), 8)];
    for (upstream, reply) in [
        (CHAT, chat_reply as fn(&[(Option<&str>, u64)]) -> Spoken),
        (RESPONSES, responses_reply),
    ] {
        converse(
            upstream,
            &[
                (reply(&first), vec!["call_0", "call_1"]),
                (reply(&second), vec!["a", "call_2", "call_3", "call_4"]),
                (reply(&third), vec!["call_5", "b"]),
            ],
        );
    }
}

#[test]
fn legacy_calls_stay_apart_over_several_rounds() {
    converse(
        CHAT,
        &[
            (legacy_reply(1), vec!["call_0"]),
            (legacy_reply(2), vec!["call_1"]),
            // A server can change the form between two replies.
            (
                chat_reply(&[(None, 3), (Some("call_1"), 4)]),
                vec!["call_2", "call_3"],
            ),
            (legacy_reply(5), vec!["call_4"]),
        ],
    );
}

/// Some servers fill both fields. The call must not arrive twice.
#[test]
fn a_call_in_both_chat_fields_is_one_call() {
    let legacy = json!({"name":"forecast","arguments":"{\"days\":1}"});
    let entry = json!({"index":0,"id":"c1","type":"function","function":legacy});
    let both = json!({"role":"assistant","content":null,"tool_calls":[entry],
        "function_call":legacy});
    let spoken = Spoken {
        whole: chat("message", &both, Some("tool_calls")),
        streams: vec![
            chat_stream([both.clone()], "tool_calls"),
            chat_stream(
                [
                    json!({"tool_calls":[entry]}),
                    json!({"function_call":legacy}),
                ],
                "tool_calls",
            ),
        ],
    };
    converse(CHAT, &[(spoken, vec!["c1"])]);

    // The first form was already delivered, so the second cannot replace it.
    let wire = chat_stream(
        [
            json!({"function_call":legacy}),
            json!({"tool_calls":[entry]}),
        ],
        "tool_calls",
    );
    let pair = DialectPair {
        client: MESSAGES,
        upstream: CHAT,
    };
    let (_, reply) = pair.request(&request(MESSAGES, &[])).unwrap().into_parts();
    let mut chunks = reply.chunks();
    let step = chunks.push(sse(&wire, Spelling::Plain));
    assert!(matches!(step.error, Some(DialectError::UnexpectedShape(_))));
    assert!(!chunks.finish().outcome.succeeded());
}

/// A `function` message only has a name. It answers the call just made, not
/// an older one that the user interrupted.
#[test]
fn a_legacy_result_answers_the_latest_turn() {
    let call = |days: u64| {
        json!({"role":"assistant","content":null,"function_call":{"name":"forecast",
            "arguments":json!({"days":days}).to_string()}})
    };
    let user = |text: &str| json!({"role":"user","content":text});
    let result = |days: u64| json!({"role":"function","name":"forecast","content":result_of(days)});
    let interrupted = [call(1), user("Not that one."), call(2), result(2)];
    let both_answered = [call(1), call(2), result(1), result(2)];
    let late = [call(1), user("Go on."), result(1)];
    for (history, linked) in [(&interrupted[..], 1), (&both_answered, 2), (&late, 1)] {
        for upstream in [RESPONSES, MESSAGES, GEMINI] {
            let pair = DialectPair {
                client: CHAT,
                upstream,
            };
            let sent = pair.request(&request(CHAT, history)).unwrap();
            assert_eq!(answers(sent.body()), linked, "{pair:?}");
        }
    }
}

/// Count the results, each of which must have the ID of its own call.
fn answers(sent: &Bytes) -> usize {
    let mut seen = Vec::new();
    named_objects(&serde_json::from_slice(sent).unwrap(), &mut seen);
    let mut answers = 0;
    for (id, object) in &seen {
        let days = (1..=9).find(|days| object.contains(&result_of(*days)));
        let Some(days) = days else { continue };
        answers += 1;
        let made = json!({"days":days}).to_string();
        let is_call = |(call, object): &(String, String)| {
            call == id && object.replace('\\', "").contains(&made)
        };
        assert!(seen.iter().any(is_call), "{seen:?}");
    }
    answers
}

/// Conversations from before 0.3 have one ID in several turns, and there are
/// servers that count from zero in every reply.
#[test]
fn a_history_with_repeated_ids_is_told_apart() {
    let options = RequestOptions::default().with_model("m");
    let repeated = |days: u64| (LEGACY_ID.to_owned(), days);
    for client in TEXT {
        let mut history: Vec<_> = (1..=3)
            .flat_map(|days| exchange(client, &[repeated(days)]))
            .collect();
        for upstream in TEXT.into_iter().filter(|upstream| *upstream != client) {
            let pair = DialectPair { client, upstream };
            let sent = pair.request_with_options(&request(client, &history), &options);
            assert_linked(upstream, sent.unwrap().body(), 3);
        }
        if client == CHAT {
            continue;
        }

        // A reply does not get an ID that only the converted request has. The
        // next request begins like this one, which keeps prompt caches valid.
        let pair = DialectPair {
            client,
            upstream: CHAT,
        };
        let messages = |history: &[Value]| {
            let sent = pair.request_with_options(&request(client, history), &options);
            let (body, reply) = sent.unwrap().into_parts();
            let mut body: Value = serde_json::from_slice(&body).unwrap();
            let Value::Array(messages) = body["messages"].take() else {
                panic!("no messages");
            };
            (messages, reply)
        };
        let (before, _) = messages(&history);
        let calls = calls_in_every_form(client, &legacy_reply(4), || messages(&history).1);
        assert_eq!(calls, [("call_2".to_owned(), 4)]);
        history.extend(exchange(client, &calls));
        let (after, _) = messages(&history);
        assert_eq!(after[..before.len()], before);
    }
}

const LEGACY_ID: &str = "call_legacy_0";

/// What was interrupted is not answered later. Two calls of one turn that
/// share their ID cannot be told apart, so nothing is sent.
#[test]
fn a_repeated_id_is_linked_only_if_that_is_certain() {
    let options = RequestOptions::default().with_model("m");
    let made = |days: u64| (LEGACY_ID.to_owned(), days);
    for client in TEXT {
        let interruption = match client {
            GEMINI => json!({"role":"user","parts":[{"text":"Not that one."}]}),
            _ => json!({"role":"user","content":"Not that one."}),
        };
        let mut interrupted = exchange(client, &[made(1)]);
        interrupted[1] = interruption;
        interrupted.extend(exchange(client, &[made(2)]));
        let at_once = exchange(client, &[made(1), made(2)]);
        for upstream in TEXT.into_iter().filter(|upstream| *upstream != client) {
            let pair = DialectPair { client, upstream };
            let send = |history: &[Value]| {
                let body = request(client, history);
                pair.request_with_options(&body, &options)
            };
            assert_eq!(answers(send(&interrupted).unwrap().body()), 1, "{pair:?}");

            let error = send(&at_once).unwrap_err();
            if client == MESSAGES {
                // This format does not allow such a turn in the first place.
                assert!(matches!(error, DialectError::UnexpectedShape(_)));
                continue;
            }
            let diagnostic = error.diagnostic(client, upstream);
            let code = ConversionCode::UnresolvedHistory;
            assert_eq!(diagnostic.code, code, "{pair:?}: {error}");
            assert_ne!(diagnostic.path, "$", "{pair:?}");
        }
    }
}

/// A host that runs hosted tools itself sends several requests for one reply.
#[test]
fn responses_rounds_see_the_calls_of_earlier_rounds() {
    let pair = DialectPair {
        client: MESSAGES,
        upstream: CHAT,
    };
    let history = exchange(MESSAGES, &[("call_0".to_owned(), 1)]);
    let sent = pair.request(&request(MESSAGES, &history)).unwrap();
    let (outbound, reply) = sent.into_parts();
    let (rounds, _) = reply.into_responses_rounds().unwrap();

    let mut body: Value = serde_json::from_slice(&outbound).unwrap();
    for id in ["call_1", "call_2"] {
        let (body_sent, reply) = rounds.request(body.to_string().into()).into_parts();
        assert_linked(CHAT, &body_sent, 1 + usize::from(id == "call_2"));
        let calls = calls_in_every_form(RESPONSES, &legacy_reply(2), {
            let (rounds, body) = (&rounds, &body_sent);
            move || rounds.request(body.clone()).into_parts().1
        });
        drop(reply);
        assert_eq!(calls, [(id.to_owned(), 2)]);
        body["messages"]
            .as_array_mut()
            .unwrap()
            .extend(exchange(CHAT, &calls));
    }
}

/// SDKs write fields that are not set as `null`.
#[test]
fn null_fields_count_as_absent() {
    let turns = [
        (
            CHAT,
            json!({"model":"m","messages":[
            {"role":"assistant","content":"a","tool_calls":null,"function_call":null},
            {"role":"user","content":"hi"}],"tools":null,"functions":null}),
        ),
        (RESPONSES, json!({"model":"m","input":"hi","tools":null})),
        (
            MESSAGES,
            json!({"model":"m","max_tokens":9,"tools":null,
            "messages":[{"role":"user","content":"hi"}]}),
        ),
        (
            GEMINI,
            json!({"contents":[{"role":null,"parts":[{"text":"hi"}]}],
            "tools":null,"safetySettings":null}),
        ),
    ];
    let options = RequestOptions::default().with_model("m");
    for (client, body) in turns {
        for upstream in TEXT.into_iter().filter(|upstream| *upstream != client) {
            let pair = DialectPair { client, upstream };
            let sent = pair.request_with_options(body.clone(), &options);
            let sent = sent.unwrap_or_else(|error| panic!("{pair:?}: {error}"));
            assert_eq!(sent.omissions(), Some(&[][..]), "{pair:?}");
        }
    }
}

/// The other direction: the history of a Gemini client has some IDs.
#[test]
fn calls_without_ids_in_a_gemini_history_stay_apart() {
    let result = |id: Option<&str>, days: u64| {
        let mut result = json!({"name":"forecast","response":{"result":result_of(days)}});
        if let Some(id) = id {
            result["id"] = json!(id);
        }
        json!({"functionResponse":result})
    };
    let body = json!({"contents":[
        {"role":"user","parts":[{"text":"hi"}]},
        {"role":"model","parts":[part(None, 1), part(None, 2)]},
        {"role":"user","parts":[result(None, 1), result(None, 2)]},
        {"role":"model","parts":[part(Some("call_0"), 3), part(None, 4)]},
        {"role":"user","parts":[result(Some("call_0"), 3), result(None, 4)]}]});
    let expected = [("call_1", 1), ("call_2", 2), ("call_0", 3), ("call_3", 4)];
    for client in [CHAT, RESPONSES, MESSAGES] {
        let pair = DialectPair {
            client: GEMINI,
            upstream: client,
        };
        let options = RequestOptions::default().with_model("m");
        let sent = pair.request_with_options(body.clone(), &options).unwrap();
        let mut seen = Vec::new();
        named_objects(&serde_json::from_slice(sent.body()).unwrap(), &mut seen);
        assert_eq!(seen.len(), 2 * expected.len());
        for (id, days) in expected {
            let of_call: String = seen
                .iter()
                .filter(|(seen, _)| seen == id)
                .map(|(_, object)| object.replace('\\', ""))
                .collect();
            assert!(of_call.contains(&json!({"days":days}).to_string()));
            assert!(of_call.contains(&result_of(days)), "{client:?} {seen:?}");
        }
    }
}

/// Each object that has the ID of a call, with its text.
fn named_objects(value: &Value, seen: &mut Vec<(String, String)>) {
    let ids = ["id", "call_id", "tool_use_id", "tool_call_id"];
    for id in ids.iter().filter_map(|field| value.get(field)?.as_str()) {
        seen.push((id.to_owned(), value.to_string()));
    }
    let nested = value.as_array().into_iter().flatten();
    let fields = value.as_object().into_iter().flat_map(|map| map.values());
    for value in nested.chain(fields) {
        named_objects(value, seen);
    }
}

/// Every client sends its replies back as they are. Each round has a thought
/// and two calls, and nothing of one round moves to the next.
#[test]
fn reasoning_stays_with_the_calls_of_its_round() {
    let plan = |round: u64| format!("Plan {round}.");
    let days_of = |round: u64| [2 * round, 2 * round + 1];
    let spoken = |round: u64| {
        let call = |days: u64| {
            call(
                &format!("c{days}"),
                "forecast",
                &format!(r#"{{"days":{days}}}"#),
            )
        };
        let [first, second] = days_of(round).map(call);
        reply([thought(&plan(round)), first, second], Stop::Tools)
    };
    // The turn of the client with its own copy of the reply.
    let turn = |client: Dialect, body: &Value, round: u64| -> Vec<Value> {
        let calls = days_of(round).map(|days| (format!("c{days}"), days));
        let mut turn = exchange(client, &calls);
        match client {
            CHAT => turn[0] = body["choices"][0]["message"].clone(),
            MESSAGES => turn[0]["content"] = body["content"].clone(),
            GEMINI => turn[0] = body["candidates"][0]["content"].clone(),
            _ => {
                let output = body["output"].as_array().unwrap();
                turn.splice(..calls.len(), output.iter().cloned());
            }
        }
        turn
    };
    for pair in pairs().filter(|pair| pair.client != pair.upstream) {
        let DialectPair { client, upstream } = pair;
        let options = RequestOptions::default().with_model("m");
        for is_stream in [false, true] {
            let mut history = Vec::new();
            for round in 0..3 {
                let body = request(client, &history);
                let prepare = || {
                    let sent = pair.request_with_options(&body, &options).unwrap();
                    let (sent, reply) = sent.into_parts();
                    let options = ResponseOptions::default().with_created_at(1);
                    (sent, reply.with_options(options))
                };
                let (sent, reply) = prepare();
                let count = usize::try_from(2 * round).unwrap();
                assert_linked(upstream, &sent, count);
                let sent = std::str::from_utf8(&sent).unwrap();
                // Gemini does not get thoughts without a signature back.
                let mut order = Vec::new();
                for round in 0..round {
                    order.extend((upstream != GEMINI).then(|| plan(round)));
                    order.extend(days_of(round).map(|days| format!("\"c{days}\"")));
                    order.extend(days_of(round).map(result_of));
                }
                let places: Vec<_> = order.iter().map(|text| sent.find(text).unwrap()).collect();
                assert!(places.is_sorted(), "{pair:?} {is_stream} {sent}");
                for text in order.iter().filter(|text| !text.starts_with('"')) {
                    assert_eq!(sent.matches(text).count(), 1, "{pair:?} {is_stream} {sent}");
                }
                let spoken = spoken(round);
                let body = if is_stream {
                    let events = events(upstream, &spoken, Shape::Deltas(4));
                    let wire = sse(&events, Spelling::Plain);
                    bridges::collect_each_width(|| prepare().1, &wire).unwrap()
                } else {
                    let body = reply.json(whole(upstream, &spoken).to_string().into());
                    serde_json::from_slice(&body.unwrap()).unwrap()
                };
                history.extend(turn(client, &body, round));
            }
        }
    }
}
