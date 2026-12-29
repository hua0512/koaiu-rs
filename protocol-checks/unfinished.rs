//! What a Messages provider says about calls and replies that it did not
//! finish, and about replies that it sends again.
use koaiu_dialect::{
    RequestOptions, ResponseOptions,
    diagnostics::{ConversionCode, Omission, Repair},
    dialects::responses::{ResponsesHistory, analyze_tool_output_continuation},
    reasoning::encode_gemini_signature,
    terminal::Terminal,
};

use super::*;

/// Brackets inside of strings end nothing.
const WHOLE: &str = r#"{"city":"6\" } ]","stops":[{"at":"B\\"},{}]}"#;
const OTHER: &str = r#"{"city":"Zürich {[","stops":[{"at":"\"\u007d"}]}"#;

const TEXT_CLIENTS: [Dialect; 3] = [CHAT, RESPONSES, GEMINI];

fn from_messages(client: Dialect) -> DialectPair {
    let upstream = MESSAGES;
    DialectPair { client, upstream }
}

/// Add fields to the event that opens or closes a block, or to the block.
fn mark(events: &mut [Value], index: usize, step: &str, fields: &Value) {
    let kind = format!("content_block_{step}");
    let mut events = events.iter_mut();
    let event = events.find(|event| event["type"] == *kind && event["index"] == index);
    let event = event.unwrap();
    let target = match step {
        "start" => &mut event["content_block"],
        _ => event,
    };
    for (key, value) in fields.as_object().unwrap() {
        target[key] = value.clone();
    }
}

fn marks() -> [(&'static str, Value); 5] {
    let named = json!({"type":"incomplete_tool_use"});
    [
        ("stop", json!({"incomplete":true})),
        ("stop", json!({"content_block":named})),
        ("stop", json!({"content_block":named,"incomplete":true})),
        ("start", json!({"incomplete":true})),
        ("start", named),
    ]
}

/// What a client has of an unfinished call with these arguments, or `None` if
/// it does not see the call.
fn left_over(client: Dialect, to: Form, arguments: &str) -> Option<String> {
    let is_blank = arguments.trim().is_empty();
    let shows_cut = !is_blank && is_cut_off(arguments);
    match (client, to) {
        (RESPONSES, _) => Some(arguments.to_owned()),
        (CHAT, _) if shows_cut => Some(arguments.to_owned()),
        // The arguments that arrived before the mark cannot be taken back.
        (CHAT, Form::Sse) if is_blank => Some(format!("{arguments}{{")),
        (CHAT, Form::Sse) => Some(arguments.strip_suffix('}').unwrap().to_owned()),
        _ => None,
    }
}

const REASONS: [(&str, Stop); 6] = [
    ("tool_use", Stop::Tools),
    ("end_turn", Stop::Tools),
    ("max_tokens", Stop::Length),
    ("server_timeout", Stop::Length),
    ("schema_enforcement_failed", Stop::Length),
    ("refusal", Stop::Filter),
];

/// Put the arguments into the event that opens the block, without deltas.
fn seed(events: &mut Vec<Value>, index: usize, arguments: &str) {
    events.retain(|event| event["type"] != "content_block_delta" || event["index"] != index);
    let input: Value = serde_json::from_str(arguments).unwrap();
    mark(events, index, "start", &json!({"input":input}));
}

/// The provider marks one call. No client can run it, for any arguments and
/// any reason to stop, and the call next to it stays complete.
#[test]
fn a_call_that_is_marked_unfinished_is_never_run() {
    let sent = |arguments: &str, order: &str| {
        let parts = order.split(' ').map(|name| match name {
            "text" => text("One moment."),
            "cut" => call("cut", "tides", arguments),
            _ => call("whole", "forecast", OTHER),
        });
        reply(parts.collect::<Vec<_>>(), Stop::Tools)
    };
    // What the client must see of it.
    let expected = |client: Dialect, to: Form, sent: &Reply, stop: Stop| {
        let mut seen = sent.clone();
        seen.parts.retain_mut(|part| match part {
            Part::Call { id, arguments, .. } if id == "cut" => {
                let left = left_over(client, to, arguments);
                left.map(|left| *arguments = left).is_some()
            }
            _ => true,
        });
        let has_call = seen.parts.iter().any(
            |part| matches!(part, Part::Call { id, .. } if id == "whole" || client == RESPONSES),
        );
        seen.stop = match stop {
            Stop::Tools if !has_call => Stop::End,
            stop => stop,
        };
        normal(seen)
    };
    for order in ["text cut whole", "text whole cut", "text cut"] {
        let place = order.split(' ').position(|name| name == "cut").unwrap();
        for (arguments, is_seed) in [
            (WHOLE, false),
            (WHOLE, true),
            ("", false),
            (" ", false),
            (&WHOLE[..20], false),
        ] {
            let sent = sent(arguments, order);
            for (at, (step, fields)) in marks().into_iter().enumerate() {
                // The marks do not depend on the reason to stop.
                let reasons = if at == 0 { &REASONS[..] } else { &REASONS[..1] };
                for &(reason, stop) in reasons {
                    let context =
                        format!("{order} {arguments:?} {is_seed} {step} {fields} {reason}");
                    let mut events = events(MESSAGES, &sent, Shape::Deltas(16));
                    if is_seed {
                        seed(&mut events, place, arguments);
                    }
                    mark(&mut events, place, step, &fields);
                    let end = events.len() - 2;
                    events[end]["delta"]["stop_reason"] = reason.into();
                    let wire = sse(&events, Spelling::Plain);
                    for client in TEXT_CLIENTS {
                        let context = format!("{client:?} {context}");
                        let pair = from_messages(client);
                        let run = convert_all_widths(pair, &wire, &context);
                        assert_eq!(run.error, None, "{context}");
                        let seen = normal(read_marked_stream(client, run.out.as_bytes()));
                        let live = expected(client, Form::Sse, &sent, stop);
                        assert_eq!(seen, live, "{context}");
                        let body = bridges::collect_ample(pair, &wire);
                        let seen = normal(read_whole(client, &body));
                        let whole = expected(client, Form::Json, &sent, stop);
                        assert_eq!(seen, whole, "{context}");
                    }
                    let native = from_messages(MESSAGES);
                    let run = convert_all_widths(native, &wire, &context);
                    assert_native(MESSAGES, &run.out, &wire);
                    // A block of a whole reply does not say it to every client.
                    let body = bridges::collect_ample(native, &wire);
                    let kinds = body["content"].as_array().unwrap().iter();
                    let ids = kinds.map(|block| block["id"].as_str().unwrap_or("text"));
                    let kept = order.split(' ').filter(|name| *name != "cut");
                    assert!(ids.eq(kept), "{context} {body}");
                    assert_eq!(body["stop_reason"], reason, "{context}");
                    assert_eq!(body["usage"]["output_tokens"], 9, "{context}");
                }
            }
        }
    }
}

/// Messages cannot take the schema of this tool, so its arguments are inside
/// of another object. The client never sees that object.
#[test]
fn an_unfinished_call_is_shown_without_its_wrapper() {
    let pair = from_messages(RESPONSES);
    let request = json!({"model":"weather","input":"hi","tools":[{"type":"function",
        "name":"tides","parameters":{"anyOf":[
            {"type":"object","properties":{"city":{"type":"string"}}},
            {"type":"object","properties":{"port":{"type":"string"}}}]}}]});
    let request = Bytes::from(request.to_string());
    let prepare = || {
        let (body, reply) = pair.request(&request).unwrap().into_parts();
        let options = ResponseOptions::default().with_created_at(1);
        (body, reply.with_options(options))
    };
    let body: Value = serde_json::from_slice(&prepare().0).unwrap();
    let wrapper = body["tools"][0]["input_schema"]["required"][0].as_str();
    let wrapper = wrapper.unwrap();
    let object = |arguments: &str| format!(r#"{{"{wrapper}":{arguments}}}"#);
    for (input, shown) in [
        (object(WHOLE), WHOLE),
        (object(&WHOLE[..20]), ""),
        (r#"{"city":"Bay"}"#.to_owned(), ""),
        ("{}".to_owned(), ""),
    ] {
        let sent = reply([call("a", "tides", &input)], Stop::Tools);
        let mut wire = events(MESSAGES, &sent, Shape::Deltas(16));
        mark(&mut wire, 0, "stop", &json!({"incomplete":true}));
        let wire = sse(&wire, Spelling::Plain);
        let run = convert_each_width(|| prepare().1, &wire, &input);
        assert_eq!(run.error, None, "{input}");
        let live = read_marked_stream(RESPONSES, run.out.as_bytes());
        let kept = bridges::collect_each_width(|| prepare().1, &wire).unwrap();
        let mut seen = vec![live, read_whole(RESPONSES, &kept)];
        if !is_cut_off(&input) {
            let mut body = whole(MESSAGES, &sent);
            body["content"][0]["incomplete"] = true.into();
            let body = prepare().1.json(body.to_string().into()).unwrap();
            seen.push(read_whole(
                RESPONSES,
                &serde_json::from_slice(&body).unwrap(),
            ));
        }
        // Apart from the complete blocks it can also break off.
        let mut body = whole(MESSAGES, &reply([], Stop::Tools));
        body["incomplete_content"] = json!([{"type":"incomplete_tool_use","tool_use_id":"a",
            "name":"tides","partial_json":input,"toolset_name":null}]);
        let body = prepare().1.json(body.to_string().into()).unwrap();
        let body = serde_json::from_slice(&body).unwrap();
        seen.push(read_whole(RESPONSES, &body));
        for seen in seen {
            assert_eq!(seen.parts, [call("a", "tides", shown)], "{input}");
        }
    }
}

/// A whole reply has the mark in the block. A stream that is made from it
/// says the same, and so does a conversion of that stream.
#[test]
fn a_marked_block_of_a_whole_reply_is_no_complete_call() {
    let marks = marks();
    for arguments in [WHOLE, "{}"] {
        let calls = [
            text("One moment."),
            call("cut", "tides", arguments),
            call("whole", "forecast", OTHER),
        ];
        let sent = reply(calls, Stop::Tools);
        for (_, fields) in &marks[3..] {
            for (reason, stop) in REASONS {
                let context = format!("{arguments} {fields} {reason}");
                let mut body = whole(MESSAGES, &sent);
                for (key, value) in fields.as_object().unwrap() {
                    body["content"][1][key] = value.clone();
                }
                body["stop_reason"] = reason.into();
                let bytes = Bytes::from(body.to_string());
                let native = from_messages(MESSAGES);
                let kept = handler(native).json(bytes.clone()).unwrap();
                assert_eq!(kept, bytes, "{context}");
                let wire = handler(native).sse_from_json(&bytes, 1 << 20).unwrap();
                let ends = payloads(&wire);
                let ends = ends
                    .iter()
                    .filter(|event| event["type"] == "content_block_stop");
                let ends: Vec<_> = ends.map(|event| event["incomplete"] == true).collect();
                assert_eq!(ends, [false, true, false], "{context}");

                for client in TEXT_CLIENTS {
                    let context = format!("{client:?} {context}");
                    let pair = from_messages(client);
                    let mut expected = sent.clone();
                    expected.stop = stop;
                    if client == RESPONSES {
                        // An empty object says no more than nothing.
                        let left = if arguments == "{}" { "" } else { arguments };
                        expected.parts[1] = call("cut", "tides", left);
                    } else {
                        expected.parts.remove(1);
                    }
                    let expected = normal(expected);
                    let body = handler(pair).json(bytes.clone()).unwrap();
                    let body: Value = serde_json::from_slice(&body).unwrap();
                    let synthetic = handler(pair).sse_from_json(&bytes, 1 << 20).unwrap();
                    let chained = convert_all_widths(pair, &wire, &context);
                    let mut seen = vec![
                        read_whole(client, &body),
                        read_marked_stream(client, &synthetic),
                        read_whole(client, &bridges::collect_ample(pair, &wire)),
                    ];
                    if client != CHAT {
                        // A live Chat client also has the start of the call.
                        seen.push(read_marked_stream(client, chained.out.as_bytes()));
                    }
                    for mut seen in seen {
                        if let Part::Call { id, arguments, .. } = &mut seen.parts[1]
                            && id == "cut"
                            && arguments == "{}"
                        {
                            arguments.clear();
                        }
                        assert_eq!(normal(seen), expected, "{context}");
                    }
                    if client == RESPONSES {
                        let item = &body["output"][1];
                        assert_eq!(item["status"], "incomplete", "{context}");
                    }
                }
            }
        }
    }
    // Without an ID it is no call that a client could be told about, and the
    // rest of the reply counts. A call without a mark still needs one.
    let mut body = whole(MESSAGES, &reply([call("a", "tides", "{}")], Stop::Tools));
    let block = body["content"][0].as_object_mut().unwrap();
    block.remove("id");
    let nameless = Bytes::from(body.to_string());
    body["content"][0]["type"] = "incomplete_tool_use".into();
    for client in TEXT_CLIENTS {
        let read = |body: Bytes| handler(from_messages(client)).json(body);
        assert!(read(nameless.clone()).is_err(), "{client:?}");
        let body: Value = serde_json::from_slice(&read(body.to_string().into()).unwrap()).unwrap();
        let seen = read_whole(client, &body);
        let calls = seen.parts.iter();
        assert_eq!(
            calls.filter(|p| matches!(p, Part::Call { .. })).count(),
            0,
            "{client:?}"
        );
    }
}

/// What the client adds after a reply with the calls `lost` and `kept`: the
/// results with these IDs, and a message.
fn next_turn(client: Dialect, answered: &[&str], is_custom: bool) -> Vec<Value> {
    let results = answered.iter().map(|id| {
        let output = format!("result {id}");
        if client == MESSAGES {
            return json!({"type":"tool_result","tool_use_id":id,"content":output});
        }
        let is_custom = is_custom && *id == "lost";
        let kind = if is_custom {
            "custom_tool_call"
        } else {
            "function_call"
        };
        json!({"type":format!("{kind}_output"),"call_id":id,"output":output})
    });
    let results = results.collect::<Vec<_>>();
    if client == RESPONSES {
        let message = json!({"role":"user","content":"Go on."});
        return results.into_iter().chain([message]).collect();
    }
    let content = [results, vec![json!({"type":"text","text":"Go on."})]].concat();
    vec![json!({"role":"user","content":content})]
}

/// Convert a request with such a history for every other upstream. `lost` is
/// 1 if the history still has the unfinished call.
fn assert_only_whole_calls(client: Dialect, body: &Value, answered: &[&str], lost: usize) {
    let is_kept_answered = answered.contains(&"kept");
    let body = Bytes::from(body.to_string());
    let marking = RequestOptions::default().mark_unanswered_calls();
    for upstream in TEXT.into_iter().filter(|upstream| *upstream != client) {
        for (options, is_marking) in [(RequestOptions::default(), false), (marking.clone(), true)] {
            let context = format!("{client:?} {upstream:?} {answered:?} {is_marking} {body:?}");
            let options = options.with_model("weather");
            let pair = DialectPair { client, upstream };
            let sent = pair.request_with_options(&body, &options).unwrap();
            let text = std::str::from_utf8(sent.body()).unwrap();
            // Neither the call nor its ID, its thought or a result for it.
            assert!(!text.contains("lost"), "{context} {text}");
            assert!(!text.contains("6\\\""), "{context} {text}");
            assert!(text.contains("Go on."), "{context} {text}");
            assert_eq!(text.contains("result kept"), is_kept_answered, "{context}");
            // The next call is as it was, with its own thought.
            let is_repaired = is_marking && upstream == MESSAGES && !is_kept_answered;
            let is_sent = is_kept_answered || is_repaired || upstream == RESPONSES;
            assert_eq!(text.contains("forecast"), is_sent, "{context} {text}");
            if is_sent && upstream != GEMINI {
                assert_eq!(text.matches("Plan kept.").count(), 1, "{context} {text}");
            }
            let unanswered = lost + usize::from(!is_sent);
            let unmatched = usize::from(answered.contains(&"lost"));
            let omissions = [
                (unanswered > 0).then_some(Omission::UnansweredCalls(unanswered)),
                (unmatched > 0).then_some(Omission::UnmatchedResults(unmatched)),
            ];
            let omissions: Vec<_> = omissions.into_iter().flatten().collect();
            assert_eq!(sent.omissions(), Some(&omissions[..]), "{context}");
            let repairs = is_repaired.then_some(Repair::MarkedCalls(1));
            assert_eq!(sent.repairs(), Some(repairs.as_slice()), "{context}");
        }
    }
}

const ANSWERED: [&[&str]; 4] = [&["kept"], &["kept", "lost"], &["lost"], &[]];

/// A provider finishes one of two calls. The client continues, with a history
/// that was stored or with one of its own.
#[test]
fn the_next_request_has_no_unfinished_call() {
    let pair = from_messages(RESPONSES);
    for (is_custom, order) in [
        (false, ["lost", "kept"]),
        (false, ["kept", "lost"]),
        (true, ["lost", "kept"]),
        (true, ["kept", "lost"]),
    ] {
        let schema = json!({"type":"object","properties":{}});
        let tool = |name: &str| json!({"type":"function","name":name,"parameters":schema});
        let first = if is_custom {
            json!({"type":"custom","name":"tides"})
        } else {
            tool("tides")
        };
        let request = json!({"model":"weather","tools":[first, tool("forecast")],
            "input":[{"role":"user","content":"hi"}]});
        let object = json!({"input":WHOLE}).to_string();
        let parts = order.iter().flat_map(|name| {
            let call = match *name {
                "lost" if is_custom => call(name, "tides", &object),
                "lost" => call(name, "tides", WHOLE),
                _ => call(name, "forecast", OTHER),
            };
            [thought(&format!("Plan {name}.")), call]
        });
        let sent = reply(parts.collect::<Vec<_>>(), Stop::Tools);
        let mut events = events(MESSAGES, &sent, Shape::Deltas(16));
        let place = order.iter().position(|name| *name == "lost").unwrap();
        mark(
            &mut events,
            2 * place + 1,
            "stop",
            &json!({"incomplete":true}),
        );
        let wire = sse(&events, Spelling::Plain);
        let prepare = || {
            let sent = pair.request(&Bytes::from(request.to_string())).unwrap();
            let options = ResponseOptions::default().with_created_at(1);
            sent.into_parts().1.with_options(options)
        };
        let run = convert_each_width(prepare, &wire, "a mixed reply");
        let last = payloads(run.out.as_bytes()).pop().unwrap();
        let whole = bridges::collect_each_width(prepare, &wire).unwrap();
        assert_eq!(last["type"], "response.completed");
        for reply in [&last, &whole] {
            let history = ResponsesHistory::record(&request, reply).unwrap();
            let recorded = json!(history.items()).to_string();
            assert!(!recorded.contains("lost"), "{recorded}");
            assert_eq!(history.items().len(), 3, "{recorded}");
            let (id, items) = history.into_parts();
            // A client can keep what it got, and so can an older store.
            let output = reply.get("response").unwrap_or(reply)["output"].as_array();
            let own = [
                request["input"].as_array().unwrap().clone(),
                output.unwrap().clone(),
            ];
            for (items, lost) in [(items, 0), (own.concat(), 1)] {
                for answered in ANSWERED {
                    let history = ResponsesHistory::from_parts(id.clone(), items.clone());
                    let input = next_turn(RESPONSES, answered, is_custom);
                    let mut next = json!({"previous_response_id":id,"input":input});
                    history.unwrap().apply(&mut next).unwrap();
                    let is_valid = analyze_tool_output_continuation(&next).validate_inline();
                    assert_eq!(is_valid.is_ok(), !answered.contains(&"lost"), "{next}");
                    assert_only_whole_calls(RESPONSES, &next, answered, lost);
                }
            }
        }
    }
}

/// A Messages client gets the native reply and sends its blocks back.
#[test]
fn a_marked_block_of_a_history_is_no_complete_call() {
    for order in [["lost", "kept"], ["kept", "lost"]] {
        let parts = order.iter().flat_map(|name| {
            let call = match *name {
                "lost" => call(name, "tides", WHOLE),
                _ => call(name, "forecast", OTHER),
            };
            [thought(&format!("Plan {name}.")), call]
        });
        let sent = reply(parts.collect::<Vec<_>>(), Stop::Tools);
        let place = order.iter().position(|name| *name == "lost").unwrap();
        for fields in [
            json!({"incomplete":true}),
            json!({"type":"incomplete_tool_use"}),
            json!({"type":"incomplete_tool_use","incomplete":true}),
        ] {
            let mut content = whole(MESSAGES, &sent)["content"].take();
            for block in content.as_array_mut().unwrap() {
                if block["type"] == "thinking" {
                    block["signature"] = "".into();
                }
            }
            for (key, value) in fields.as_object().unwrap() {
                content[2 * place + 1][key] = value.clone();
            }
            let first = [
                json!({"role":"user","content":"hi"}),
                json!({"role":"assistant","content":content}),
            ];
            for answered in ANSWERED {
                let messages = [first.to_vec(), next_turn(MESSAGES, answered, false)].concat();
                let body = json!({"max_tokens":9,"messages":messages});
                assert_only_whole_calls(MESSAGES, &body, answered, 1);
            }
        }
    }
    // The role of the message does not matter.
    let lost = json!({"type":"tool_use","id":"lost","name":"tides","input":{"a":1},
        "incomplete":true});
    let messages = json!([{"role":"user","content":[{"type":"text","text":"hi"},lost]}]);
    let body = json!({"model":"m","max_tokens":9,"messages":messages});
    let body = Bytes::from(body.to_string());
    for upstream in TEXT.into_iter().filter(|upstream| *upstream != MESSAGES) {
        let pair = DialectPair {
            client: MESSAGES,
            upstream,
        };
        let sent = pair.request(&body).unwrap();
        assert_eq!(sent.omissions(), Some(&[Omission::UnansweredCalls(1)][..]));
        assert!(!std::str::from_utf8(sent.body()).unwrap().contains("tides"));
    }
}

/// An ID can repeat. A result belongs to the latest call that has it, so one
/// for an unfinished call does not move to an older call.
#[test]
fn a_result_for_an_unfinished_call_answers_no_older_one() {
    let user = json!({"role":"user","content":"hi"});
    let item = |days: u64, status: &str| {
        json!({"type":"function_call","call_id":"a","name":"forecast","status":status,
            "arguments":json!({"days":days}).to_string()})
    };
    let block = |days: u64, kind: &str| {
        json!({"role":"assistant","content":[
            {"type":kind,"id":"a","name":"forecast","input":{"days":days}}]})
    };
    let output = |text: &str| json!({"type":"function_call_output","call_id":"a","output":text});
    let result = |text: &str| json!({"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":text}]});
    let (whole, cut) = (item(1, "completed"), item(2, "incomplete"));
    let (whole_block, cut_block) = (block(1, "tool_use"), block(2, "incomplete_tool_use"));
    for (client, open, answered) in [
        (
            RESPONSES,
            json!([user, whole, user, cut, output("lost")]),
            json!([user, whole, output("one"), cut, output("lost"), user]),
        ),
        (
            MESSAGES,
            json!([user, whole_block, user, cut_block, result("lost")]),
            json!([
                user,
                whole_block,
                result("one"),
                cut_block,
                result("lost"),
                user
            ]),
        ),
    ] {
        for upstream in TEXT.into_iter().filter(|upstream| *upstream != client) {
            let pair = DialectPair { client, upstream };
            for (history, is_answered) in [(&open, false), (&answered, true)] {
                let body = match client {
                    RESPONSES => json!({"model":"m","input":history}),
                    _ => json!({"model":"m","max_tokens":9,"messages":history}),
                };
                let options = RequestOptions::default().with_model("m");
                let body = Bytes::from(body.to_string());
                let sent = pair.request_with_options(&body, &options).unwrap();
                let text = std::str::from_utf8(sent.body()).unwrap();
                assert!(!text.contains("lost"), "{pair:?} {text}");
                assert_eq!(text.contains("one"), is_answered, "{pair:?} {text}");
                let unanswered = if is_answered || upstream == RESPONSES {
                    1
                } else {
                    2
                };
                let omissions = [
                    Omission::UnansweredCalls(unanswered),
                    Omission::UnmatchedResults(1),
                ];
                assert_eq!(sent.omissions(), Some(&omissions[..]), "{pair:?} {text}");
            }
        }
    }
}

/// The other rules for calls also hold for one that is marked.
#[test]
fn an_unfinished_call_keeps_its_signature_or_is_refused() {
    let user = json!({"role":"user","content":"Go on."});
    let call = json!({"type":"function_call","call_id":"lost","name":"tides","arguments":"{}",
        "status":"incomplete","thought_signature":encode_gemini_signature("PRIVATE")});
    let search = json!({"type":"tool_search_call","call_id":"lost","execution":"client",
        "arguments":{"query":"tides"},"status":"incomplete"});
    let found = json!({"type":"tool_search_output","call_id":"lost","execution":"client",
        "status":"completed","tools":[]});
    let pair = DialectPair {
        client: RESPONSES,
        upstream: GEMINI,
    };
    let convert = |input: Value, options: &RequestOptions| {
        let body = Bytes::from(json!({"model":"m","input":input}).to_string());
        pair.request_with_options(&body, options)
    };
    let options = RequestOptions::default();
    let error = convert(json!([user, call, user]), &options).unwrap_err();
    let diagnostic = error.diagnostic(RESPONSES, GEMINI);
    assert_eq!(diagnostic.code, ConversionCode::UnresolvedHistory);
    assert_eq!(diagnostic.path, "/input/1/thought_signature");
    let omitting = options.clone().omit_unusable_signatures();
    for (input, options, unmatched) in [
        (json!([user, call, user]), &omitting, false),
        (json!([user, search, found, user]), &options, true),
    ] {
        let sent = convert(input, options).unwrap();
        let text = std::str::from_utf8(sent.body()).unwrap();
        assert!(!text.contains("lost") && !text.contains("tides"), "{text}");
        let unmatched = unmatched.then_some(Omission::UnmatchedResults(1));
        let omissions = [Some(Omission::UnansweredCalls(1)), unmatched];
        let omissions: Vec<_> = omissions.into_iter().flatten().collect();
        assert_eq!(sent.omissions(), Some(&omissions[..]));
    }
}

/// Only `true` and the type of the block say something. A call without
/// arguments is complete, and arguments that break off without a mark are
/// still malformed.
#[test]
fn other_values_of_a_mark_say_nothing() {
    let sent = reply(
        [call("a", "tides", "{}"), call("b", "forecast", WHOLE)],
        Stop::Tools,
    );
    let plain = events(MESSAGES, &sent, Shape::Deltas(16));
    let broken = reply([call("a", "tides", &WHOLE[..20])], Stop::Tools);
    for fields in [
        json!({"incomplete":false}),
        json!({"incomplete":null}),
        json!({"incomplete":"true"}),
        json!({"incomplete":{"incomplete":true}}),
        json!({"content_block":{"type":"tool_use"}}),
        json!({"content_block":"incomplete_tool_use"}),
        // Fields of other things say nothing about this block.
        json!({"content_block":{"content_block":{"incomplete":true}}}),
        json!({"content_block":{"next":{"type":"incomplete_tool_use"}}}),
        json!({"delta":{"incomplete":true}}),
        json!({"type_of_block":"incomplete_tool_use"}),
        json!({"replayed":true}),
    ] {
        let mut marked = plain.clone();
        mark(&mut marked, 0, "stop", &fields);
        mark(&mut marked, 1, "stop", &fields);
        let [plain, marked] = [&plain, &marked].map(|events| sse(events, Spelling::Plain));
        for client in TEXT_CLIENTS {
            let pair = from_messages(client);
            let run = |wire| convert_all_widths(pair, wire, "no mark");
            assert_eq!(run(&marked), run(&plain), "{client:?} {fields}");
            let mut wire = events(MESSAGES, &broken, Shape::Deltas(16));
            mark(&mut wire, 0, "stop", &fields);
            let run = run(&sse(&wire, Spelling::Plain));
            assert!(run.error.is_some(), "{client:?} {fields}");
        }
        for wire in [&plain, &marked] {
            let body = bridges::collect_ample(from_messages(MESSAGES), wire);
            assert_eq!(body["content"][0]["input"], json!({}), "{fields}");
            assert_eq!(body["content"].as_array().unwrap().len(), 2, "{fields}");
        }
    }
}

/// Every reader of a Messages stop agrees. `stop_details` never change it.
#[test]
fn a_messages_stop_means_the_same_for_every_reader() {
    let partial = |reason: &str, filtered| Terminal::Incomplete {
        reason: reason.to_owned(),
        filtered,
    };
    let words = reply([text("One mo")], Stop::End);
    let cut = reply(
        [text("One mo"), call("a", "tides", &WHOLE[..20])],
        Stop::End,
    );
    for (reason, terminal, stop) in [
        ("end_turn", Terminal::Completed, Stop::End),
        ("pause_turn", Terminal::Completed, Stop::End),
        ("not_yet_known", Terminal::Completed, Stop::End),
        ("max_tokens", partial("max_tokens", false), Stop::Length),
        (
            "model_context_window_exceeded",
            partial("model_context_window_exceeded", false),
            Stop::Length,
        ),
        (
            "schema_enforcement_failed",
            partial("schema_enforcement_failed", false),
            Stop::Length,
        ),
        (
            "server_timeout",
            partial("server_timeout", false),
            Stop::Length,
        ),
        ("refusal", partial("refusal", true), Stop::Filter),
    ] {
        for details in [
            None,
            Some(Value::Null),
            Some(json!({"type":reason,"explanation":"why"})),
            Some(json!({"type":"refusal","category":null})),
            Some(json!({"type":"server_timeout","after":{"seconds":3}})),
            Some(json!({"type":"not_yet_known"})),
            Some(json!("text")),
            Some(json!([1])),
        ] {
            let context = format!("{reason} {details:?}");
            let is_early = terminal != Terminal::Completed;
            let end = |sent: &Reply| {
                let mut body = whole(MESSAGES, sent);
                let mut events = events(MESSAGES, sent, Shape::Deltas(4));
                let last = events.len() - 2;
                body["stop_reason"] = reason.into();
                events[last]["delta"]["stop_reason"] = reason.into();
                if let Some(details) = &details {
                    body["stop_details"] = details.clone();
                    events[last]["delta"]["stop_details"] = details.clone();
                }
                (body, events)
            };
            let (body, events) = end(&words);
            for value in [&body, &events[events.len() - 2]] {
                let read = Terminal::read(MESSAGES, value);
                assert_eq!(read.as_ref(), Some(&terminal), "{context}");
            }
            let wire = sse(&events, Spelling::Plain);
            for client in [CHAT, GEMINI] {
                let pair = from_messages(client);
                let run = convert_all_widths(pair, &wire, &context);
                let json = handler(pair).json(body.to_string().into()).unwrap();
                let json = serde_json::from_slice(&json).unwrap();
                for seen in [
                    read_stream(client, run.out.as_bytes()),
                    read_whole(client, &bridges::collect_ample(pair, &wire)),
                    read_whole(client, &json),
                ] {
                    assert_eq!(seen.stop, stop, "{client:?} {context}");
                    assert_eq!(seen.parts, words.parts, "{client:?} {context}");
                    assert_eq!(seen.usage, words.usage, "{client:?} {context}");
                }
            }
            let native = from_messages(MESSAGES);
            let kept = bridges::collect_ample(native, &wire);
            assert_eq!(kept["stop_reason"], reason, "{context}");
            assert_eq!(kept.get("stop_details"), details.as_ref(), "{context}");
            assert_eq!(kept["usage"], body["usage"], "{context}");

            // Only an early stop explains arguments that break off.
            let (_, events) = end(&cut);
            let wire = sse(&events, Spelling::Plain);
            for client in TEXT_CLIENTS {
                let run = convert_all_widths(from_messages(client), &wire, &context);
                assert_eq!(run.error.is_none(), is_early, "{client:?} {context}");
            }
            let kept = bridges::collect_each_width(|| handler(native), &wire);
            let blocks = kept.map(|body| body["content"].as_array().unwrap().len());
            assert_eq!(blocks, is_early.then_some(1), "{context}");
        }
    }
}

/// A provider can mark what it sends again. A handler for a new connection
/// needs all of it, so the mark removes nothing.
#[test]
fn a_new_handler_reads_a_repeated_reply_in_full() {
    let sent = reply(
        [
            text("Again. "),
            call("a", "tides", WHOLE),
            text("Again. "),
            call("b", "forecast", "{}"),
        ],
        Stop::Tools,
    );
    let plain = events(MESSAGES, &sent, Shape::Deltas(4));
    let mut repeated = plain.clone();
    for event in &mut repeated {
        event["replayed"] = true.into();
        for nested in ["message", "content_block", "delta"] {
            if event[nested].is_object() {
                event[nested]["replayed"] = true.into();
            }
        }
    }
    let [plain, repeated] = [plain, repeated].map(|events| sse(&events, Spelling::Plain));
    for client in TEXT_CLIENTS {
        let pair = from_messages(client);
        let run = convert_all_widths(pair, &repeated, "repeated");
        assert_eq!(run, convert_all_widths(pair, &plain, "plain"), "{client:?}");
        assert_eq!(
            bridges::collect_ample(pair, &repeated),
            bridges::collect_ample(pair, &plain)
        );
    }
}

/// Two connections in one handler are no reply. If the same message starts
/// again, its text could come twice, so the conversion fails before that.
#[test]
fn a_message_that_starts_again_is_not_sent_twice() {
    let sent = reply([text("Again. "), text("Again. ")], Stop::End);
    let first = events(MESSAGES, &sent, Shape::Deltas(4));
    let is_end = |event: &Value| event["type"] == "message_delta";
    let end = first.iter().position(is_end).unwrap();
    let is_delta = |event: &Value| event["type"] == "content_block_delta";
    let inside = first.iter().position(is_delta).unwrap() + 1;
    for client in TEXT_CLIENTS {
        let pair = from_messages(client);
        for (cut, is_open) in [(end, false), (inside, true)] {
            let wire = sse(&[&first[..cut], &first].concat(), Spelling::Plain);
            let run = convert_all_widths(pair, &wire, "a second start");
            assert!(run.error.is_some(), "{client:?} {is_open}");
            assert!(!run.outcome.succeeded(), "{client:?} {is_open}");
            let once = sse(&first[..cut], Spelling::Plain);
            let once = convert(handler(pair), &once, usize::MAX);
            assert!(!once.out.is_empty());
            // `once` ends by itself, which can add more events.
            assert!(once.out.starts_with(&run.out), "{client:?} {is_open}");
            let collect = || bridges::collect_each_width(|| handler(pair), &wire);
            assert_eq!(collect(), None, "{client:?} {is_open}");
        }

        // Only the ID tells that it is the same message.
        let mut other = first.clone();
        other[0]["message"]["id"] = "another".into();
        let wire = sse(&[&first[..end], &other].concat(), Spelling::Plain);
        let run = convert_all_widths(pair, &wire, "another message");
        assert_eq!(run.error, None, "{client:?}");

        // A start that repeats nothing is harmless, and equal text in another
        // block belongs to the reply.
        let twice = [&first[..1], &first].concat();
        let run = convert_all_widths(pair, &sse(&twice, Spelling::Plain), "one start");
        let seen = read_stream(client, run.out.as_bytes());
        let texts: String = seen
            .parts
            .iter()
            .map(|part| match part {
                Part::Text(text) => text.as_str(),
                _ => "",
            })
            .collect();
        assert_eq!((texts.as_str(), run.error), ("Again. Again. ", None));

        // Nothing after the end counts, whatever it says.
        let mut timed_out = first.clone();
        timed_out[end]["delta"]["stop_reason"] = "server_timeout".into();
        let alone = sse(&timed_out, Spelling::Plain);
        let more = sse(&[&timed_out[..], &first].concat(), Spelling::Plain);
        let run = |wire| convert_all_widths(pair, wire, "after the end").out;
        assert_eq!(run(&more), run(&alone), "{client:?}");
        let collected = |wire| bridges::collect_ample(pair, wire);
        assert_eq!(collected(&more), collected(&alone), "{client:?}");
        let seen = read_whole(client, &collected(&alone));
        assert_eq!((seen.stop, seen.usage), (Stop::Length, sent.usage));
    }
}

/// Take the end of a call out of a Responses stream, and mark its item.
fn cut_item(events: &mut Vec<Value>, index: usize) {
    events.retain(|event| {
        let is_end = event["type"] == "response.output_item.done";
        !is_end || event["output_index"] != index
    });
    let last = events.last_mut().unwrap();
    last["response"]["output"][index]["status"] = "incomplete".into();
}

/// A live Chat client gets the last bracket late, but still in its place. A
/// plain value can be complete at any point, so all of it comes late.
#[test]
fn a_chat_client_gets_whole_arguments_only_at_the_end() {
    let (client, upstream) = (CHAT, RESPONSES);
    let pair = DialectPair { client, upstream };
    let spaced = format!(" {WHOLE} \n");
    for (arguments, start) in [
        (
            spaced.as_str(),
            spaced.trim_end().strip_suffix('}').unwrap(),
        ),
        ("[[1],{}]", "[[1],{}"),
        ("42", "{"),
        (" \"a}\\\"\"", " {"),
        ("true ", "{"),
        ("null", "{"),
    ] {
        let sent = reply(
            [
                call("lost", "tides", arguments),
                call("kept", "forecast", arguments),
            ],
            Stop::Tools,
        );
        for size in 1..4 {
            let context = format!("{arguments:?} {size}");
            let mut events = events(upstream, &sent, Shape::Deltas(size));
            for (is_cut, shown) in [(false, arguments), (true, start)] {
                if is_cut {
                    cut_item(&mut events, 0);
                }
                let wire = sse(&events, Spelling::Plain);
                let run = convert_all_widths(pair, &wire, &context);
                let mut expected = sent.clone();
                expected.parts[0] = call("lost", "tides", shown);
                let seen = read_stream(client, run.out.as_bytes());
                assert_eq!(seen, expected, "{context}");
                assert_eq!(is_cut_off(shown), is_cut, "{context}");
            }
        }
    }
    // Messages has no place for blanks, but its arguments are objects.
    let sent = reply([call("a", "tides", &spaced)], Stop::Tools);
    let wire = sse(&events(MESSAGES, &sent, Shape::Deltas(1)), Spelling::Plain);
    let run = convert_all_widths(from_messages(CHAT), &wire, "blanks");
    assert_eq!(read_stream(CHAT, run.out.as_bytes()).parts, sent.parts);
}

/// A Messages client can be another handler of this library. The block of an
/// unfinished call looks like any other, so the event that closes it tells.
#[test]
fn a_converted_messages_stream_says_which_call_is_unfinished() {
    let pair = DialectPair {
        client: MESSAGES,
        upstream: RESPONSES,
    };
    for arguments in [WHOLE, "{}", "", &WHOLE[..20]] {
        for order in ["lost kept", "kept lost", "lost"] {
            let context = format!("{order} {arguments:?}");
            let parts = order.split(' ').map(|name| match name {
                "lost" => call(name, "tides", arguments),
                _ => call(name, "forecast", OTHER),
            });
            let sent = reply(parts.collect::<Vec<_>>(), Stop::Tools);
            let mut events = events(RESPONSES, &sent, Shape::Deltas(16));
            let lost = order.split(' ').position(|name| name == "lost");
            cut_item(&mut events, lost.unwrap());
            let wire = sse(&events, Spelling::Plain);
            let run = convert_all_widths(pair, &wire, &context);
            assert_eq!(run.error, None, "{context}");
            let wire = Bytes::from(run.out);
            let ends = payloads(&wire);
            let ends = ends.iter().filter(|e| e["type"] == "content_block_stop");
            for end in ends {
                let is_lost = end["index"].as_u64() == lost.map(|at| at as u64);
                let mark = is_lost.then_some(&Value::Bool(true));
                assert_eq!(end.get("incomplete"), mark, "{context}");
            }

            let mut expected = sent.clone();
            expected.parts.remove(lost.unwrap());
            let is_alone = expected.parts.is_empty();
            for client in TEXT {
                let context = format!("{client:?} {context}");
                let next = from_messages(client);
                let body = bridges::collect_ample(next, &wire);
                let mut seen = read_whole(client, &body);
                let stop = seen.stop;
                let is_shown = is_cut_off(arguments) && !arguments.is_empty();
                if client == RESPONSES || client == CHAT && is_shown {
                    let part = seen.parts.remove(lost.unwrap());
                    let shown = call("lost", "tides", arguments);
                    assert_eq!(part, shown, "{context}");
                }
                if client == RESPONSES {
                    let status = &body["output"][lost.unwrap()]["status"];
                    assert_eq!(status, "incomplete", "{context}");
                }
                assert_eq!(normal(seen).parts, normal(expected.clone()).parts);
                // Responses has no reason to stop. The reader takes any call.
                let has_call = !is_alone || client == RESPONSES;
                assert_eq!(stop == Stop::Tools, has_call, "{context}");
            }
        }
    }
}

/// The calls whose end a client got from these events, by their place.
fn ended(client: Dialect, events: &[Value]) -> Vec<usize> {
    let place = |value: &Value| usize::try_from(value.as_u64().unwrap()).unwrap();
    let mut arguments = [String::new(), String::new()];
    let mut ended = Vec::new();
    for event in events {
        match client {
            CHAT => {
                let entries = event["choices"][0]["delta"]["tool_calls"].as_array();
                for entry in entries.into_iter().flatten() {
                    let text = &mut arguments[place(&entry["index"])];
                    let was_whole = !is_cut_off(text);
                    text.push_str(entry["function"]["arguments"].as_str().unwrap());
                    if !was_whole && !is_cut_off(text) {
                        ended.push(place(&entry["index"]));
                    }
                }
            }
            RESPONSES if event["type"] == "response.output_item.done" => {
                ended.push(place(&event["output_index"]));
            }
            MESSAGES if event["type"] == "content_block_stop" => {
                ended.push(place(&event["index"]));
            }
            GEMINI => {
                let parts = event["candidates"][0]["content"]["parts"].as_array();
                let calls = parts
                    .into_iter()
                    .flatten()
                    .map(|part| &part["functionCall"]);
                ended.extend(calls.map(|call| usize::from(call["id"] == "b")));
            }
            _ => {}
        }
    }
    ended
}

/// The arguments of two calls arrive in turns, three pieces each. Each call
/// gets its own and ends once, after the last of them.
#[test]
fn pieces_of_parallel_calls_end_each_call_once() {
    let texts = [WHOLE, OTHER];
    let sent = reply(
        [call("a", "tides", WHOLE), call("b", "forecast", OTHER)],
        Stop::Tools,
    );
    let size = WHOLE.len().max(OTHER.chars().count()).div_ceil(3);
    let text_formats = [CHAT, RESPONSES, MESSAGES];
    for upstream in text_formats {
        let events = events(upstream, &sent, Shape::Deltas(size));
        let place = |event: &Value| {
            let chat = &event["choices"][0]["delta"]["tool_calls"][0];
            let is_piece = [&event["delta"], &event["delta"]["partial_json"]]
                .into_iter()
                .chain([&chat["function"]["arguments"]])
                .any(|piece| piece.as_str().is_some_and(|piece| !piece.is_empty()));
            let index = [&event["output_index"], &event["index"], &chat["index"]];
            let index = index.into_iter().find_map(Value::as_u64);
            is_piece.then(|| usize::try_from(index.unwrap()).unwrap())
        };
        let order: Vec<_> = events.iter().filter_map(place).collect();
        assert_eq!(order, [0, 1, 0, 1, 0, 1], "{upstream:?}");

        for client in TEXT.into_iter().filter(|client| *client != upstream) {
            let pair = DialectPair { client, upstream };
            let context = format!("{pair:?}");
            let mut chunks = handler(pair).chunks();
            let mut out = Vec::new();
            let mut pieces = [0, 0];
            for event in &events {
                let step = chunks.push(sse(std::slice::from_ref(event), Spelling::Plain));
                assert!(step.error.is_none(), "{context}");
                out.extend_from_slice(&step.bytes);
                if let Some(place) = place(event) {
                    pieces[place] += 1;
                }
                for place in ended(client, &payloads(&out)) {
                    assert_eq!(pieces[place], 3, "{context} ended early");
                }
            }
            out.extend_from_slice(&chunks.finish().bytes);
            let mut ends = ended(client, &payloads(&out));
            ends.sort_unstable();
            assert_eq!(ends, [0, 1], "{context}");
            let wire = sse(&events, Spelling::Plain);
            let run = convert_all_widths(pair, &wire, &context);
            assert_eq!(run.out.as_bytes(), out, "{context}");
            let body = bridges::collect_ample(pair, &wire);
            for seen in [read_stream(client, &out), read_whole(client, &body)] {
                assert_eq!(seen.stop, Stop::Tools, "{context}");
                let calls = seen.parts.into_iter().zip(texts);
                for ((part, text), id) in calls.zip(["a", "b"]) {
                    let Part::Call {
                        id: seen,
                        arguments,
                        ..
                    } = part
                    else {
                        panic!("{context}: {part:?}");
                    };
                    let [seen_value, value] =
                        [&arguments, text].map(|text| serde_json::from_str::<Value>(text).unwrap());
                    assert_eq!((seen.as_str(), seen_value), (id, value), "{context}");
                    if client != GEMINI && client != MESSAGES {
                        assert_eq!(arguments, text, "{context}");
                    }
                }
            }
        }
    }
}
