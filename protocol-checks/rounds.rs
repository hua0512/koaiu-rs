//! Conversations of several rounds with an upstream that leaves out call IDs.
use std::{collections::HashMap, ops::ControlFlow};

use koaiu_dialect::{
    RequestOptions, ResponseTranslator, reasoning::strip_chat_signed_id, translate::CollectLimits,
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
    let mut turns = vec![json!({"role":"user","content":"hi"})];
    turns.extend_from_slice(history);
    let body = match client {
        RESPONSES => json!({"model":"m","input":turns}),
        _ => json!({"model":"m","max_tokens":9,"messages":turns}),
    };
    Bytes::from(body.to_string())
}

/// Every call that the upstream sees has its own ID and its own result.
fn assert_linked(sent: &Bytes, count: usize) {
    let sent: Value = serde_json::from_slice(sent).unwrap();
    let parts = sent["contents"].as_array().unwrap().iter();
    let parts: Vec<_> = parts
        .flat_map(|content| content["parts"].as_array().unwrap())
        .collect();
    let calls = parts.iter().filter_map(|part| part.get("functionCall"));
    let calls: HashMap<_, _> = calls
        .map(|call| (call["id"].as_str().unwrap(), &call["args"]["days"]))
        .collect();
    let results = parts.iter().filter_map(|part| part.get("functionResponse"));
    let results: Vec<_> = results.collect();
    assert_eq!((calls.len(), results.len()), (count, count), "{sent}");
    for result in results {
        let days = calls[result["id"].as_str().unwrap()].as_u64().unwrap();
        assert!(result["response"].to_string().contains(&result_of(days)));
    }
}

fn gemini(parts: &[Value], finish: Option<&str>) -> Value {
    let mut candidate = json!({"index":0,"content":{"role":"model","parts":parts}});
    if let Some(finish) = finish {
        candidate["finishReason"] = json!(finish);
    }
    json!({"candidates":[candidate],"responseId":"r","modelVersion":"m"})
}

/// The calls that a client sees, for each way to deliver the same reply.
fn calls_in_every_form(
    client: Dialect,
    parts: &[Value],
    prepare: impl Fn() -> ResponseTranslator,
) -> Vec<(String, u64)> {
    let whole = gemini(parts, Some("STOP"));
    let one_event = sse(std::slice::from_ref(&whole), Spelling::Plain);
    let mut events: Vec<_> = parts
        .iter()
        .map(|part| gemini(std::slice::from_ref(part), None))
        .collect();
    events.push(gemini(&[], Some("STOP")));
    let many_events = sse(&events, Spelling::Plain);

    let body = Bytes::from(whole.to_string());
    let mut seen = vec![
        read_whole(
            client,
            &serde_json::from_slice(&prepare().json(body.clone()).unwrap()).unwrap(),
        ),
        read_stream(client, &prepare().sse_from_json(&body, 1 << 20).unwrap()),
    ];
    for wire in [one_event, many_events] {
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

#[test]
fn calls_without_ids_stay_apart_over_several_rounds() {
    let mut signed = part(None, 1);
    signed["thoughtSignature"] = json!("theirs");
    let rounds = [
        (
            vec![
                json!({"text":"plan","thought":true}),
                json!({"text":"Let me see. "}),
                signed,
                part(None, 2),
            ],
            vec!["call_0", "call_1"],
        ),
        (
            vec![
                part(Some("call_3"), 3),
                json!({"text":"And "}),
                part(None, 4),
                // The history has this ID, so a result would fit two calls.
                part(Some("call_0"), 5),
                part(None, 6),
                part(Some("x"), 7),
                // This reply gave the ID away before the upstream used it.
                part(Some("call_2"), 8),
            ],
            vec!["call_3", "call_2", "call_4", "call_5", "x", "call_6"],
        ),
        (vec![part(None, 9)], vec!["call_7"]),
    ];
    for client in [CHAT, RESPONSES, MESSAGES] {
        let pair = DialectPair {
            client,
            upstream: GEMINI,
        };
        let mut history = Vec::new();
        let mut count = 0;
        for (parts, expected) in &rounds {
            let body = request(client, &history);
            let prepare = || {
                let options = RequestOptions::default().with_model("m");
                let sent = pair.request_with_options(&body, &options).unwrap();
                let (sent, reply) = sent.into_parts();
                assert_linked(&sent, count);
                reply
            };
            let calls = calls_in_every_form(client, parts, prepare);
            let own: Vec<_> = calls
                .iter()
                .map(|(id, _)| strip_chat_signed_id(id))
                .collect();
            assert_eq!(own, *expected, "{client:?}");
            history.extend(exchange(client, &calls));
            count += calls.len();
        }
        let body = request(client, &history);
        let options = RequestOptions::default().with_model("m");
        let sent = pair.request_with_options(&body, &options).unwrap();
        assert_linked(sent.body(), 9);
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
