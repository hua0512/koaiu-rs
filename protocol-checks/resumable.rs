//! Messages replies that end inside a block and can be resumed. A whole reply
//! has that block in `incomplete_content`, and a stream marks its end.
use koaiu_dialect::{ReplyError, RequestOptions, diagnostics::Omission};

use super::{bridges::collect_ample, *};

const TOKEN: &str = "RESUME-ME";
const CLIENTS: [Dialect; 3] = [CHAT, RESPONSES, GEMINI];
const WHOLE: &str = r#"{"city":"Bay","days":2}"#;

fn pair(client: Dialect) -> DialectPair {
    let upstream = MESSAGES;
    DialectPair { client, upstream }
}

fn partial_text(text: &str) -> Value {
    json!({"type":"incomplete_text","text":text})
}

fn partial_call(id: &str, json: &str) -> Value {
    json!({"type":"incomplete_tool_use","name":"tides","tool_use_id":id,"partial_json":json,
        "toolset_name":null})
}

/// A whole reply with complete parts, then partial blocks.
fn stopped(parts: &[Part], partial: &[Value], reason: &str) -> Value {
    let mut body = whole(MESSAGES, &reply(parts, Stop::Tools));
    body["incomplete_content"] = partial.into();
    body["stop_reason"] = reason.into();
    body["stop_details"] = json!({"type":reason,"resumption":{"token":TOKEN}});
    body
}

fn bytes(body: &Value) -> Bytes {
    body.to_string().into()
}

fn split(client: Dialect, body: &Value) -> Bytes {
    let wire = handler(pair(client)).sse_from_json(&bytes(body), 1 << 20);
    wire.unwrap()
}

fn json_of(client: Dialect, body: &Value) -> Value {
    let body = handler(pair(client)).json(bytes(body)).unwrap();
    serde_json::from_slice(&body).unwrap()
}

/// Every way to a whole reply and to a stream, from either form.
fn converted(client: Dialect, body: &Value) -> [Value; 2] {
    let out = json_of(client, body);
    let native = split(MESSAGES, body);
    let run = convert_all_widths(pair(client), &native, "native events");
    assert_eq!(run.error, None, "{client:?} {body}");
    for seen in [out.to_string(), run.out] {
        assert!(!seen.contains(TOKEN), "{client:?} {seen}");
    }
    [out, collect_ample(pair(client), &native)]
}

const REASONS: [&str; 5] = [
    "server_timeout",
    "max_tokens",
    "tool_use",
    "end_turn",
    "not_yet_known",
];

fn stops_early(reason: &str) -> bool {
    ["server_timeout", "max_tokens"].contains(&reason)
}

/// The partial call is never one to run, whatever its text looks like, and the
/// complete call next to it stays as it is.
#[test]
fn a_partial_call_of_a_whole_reply_is_never_run() {
    let done = [text("Done."), call("whole", "forecast", WHOLE)];
    for json in [
        "",
        " ",
        "{\"city\":",
        "{\"city\":\"B",
        "not json",
        "{}",
        WHOLE,
    ] {
        for reason in REASONS {
            let body = stopped(&done, &[partial_call("cut", json)], reason);
            for client in CLIENTS {
                let context = format!("{client:?} {json:?} {reason}");
                for out in converted(client, &body) {
                    let seen = normal(read_whole(client, &out));
                    assert_eq!(
                        seen.parts[..2],
                        normal(reply(done.clone(), Stop::Tools)).parts
                    );
                    // The same rule as for any call that a format cannot mark.
                    let shows_cut = !json.trim().is_empty() && is_cut_off(json);
                    let rest = match client {
                        RESPONSES => vec![call("cut", "tides", json)],
                        CHAT if shows_cut => vec![call("cut", "tides", json)],
                        _ => Vec::new(),
                    };
                    let rest = normal(reply(rest, Stop::Tools)).parts;
                    assert_eq!(seen.parts[2..], rest, "{context}");
                    if client == RESPONSES {
                        let status = |at: usize| out["output"][at]["status"].as_str().unwrap();
                        assert_eq!((status(1), status(2)), ("completed", "incomplete"));
                    }
                    let stop = if stops_early(reason) {
                        Stop::Length
                    } else {
                        Stop::Tools
                    };
                    assert_eq!(seen.stop, stop, "{context} {out}");
                }
            }
        }
    }
}

/// Only Responses can mark a single text. For the others the reason to stop
/// has to say that the reply was cut short, or the text would look complete.
#[test]
fn a_partial_text_never_looks_complete() {
    let done = [text("Done. "), call("whole", "forecast", WHOLE)];
    for reason in REASONS {
        let body = stopped(&done, &[partial_text("Half a sen")], reason);
        for client in CLIENTS {
            let context = format!("{client:?} {reason}");
            let [out, collected] = converted(client, &stopped(&done, &[partial_text("")], reason));
            assert_eq!(out, collected, "{context}");
            let [out, collected] = converted(client, &body);
            assert_eq!(out, collected, "{context}");
            let is_shown = client == RESPONSES || stops_early(reason);
            assert_eq!(
                out.to_string().contains("Half a sen"),
                is_shown,
                "{context} {out}"
            );
            if client == RESPONSES {
                let output = out["output"].as_array().unwrap();
                let status = output.iter().map(|item| item["status"].as_str().unwrap());
                let status: Vec<_> = status.collect();
                assert_eq!(
                    status,
                    ["completed", "completed", "incomplete"],
                    "{context}"
                );
                assert_eq!(output[2]["content"][0]["text"], "Half a sen");
                // A live client gets the same item when it ends.
                let live = split(client, &body);
                let done = payloads(&live).into_iter();
                let mut done = done.filter(|event| event["type"] == "response.output_item.done");
                assert_eq!(done.next_back().unwrap()["item"]["status"], "incomplete");
            }
        }
    }
}

/// In a native stream a partial block has its own deltas, and only its end
/// says what it is. The whole reply has it apart from the complete blocks.
#[test]
fn both_native_forms_keep_a_partial_block_apart() {
    let done = [text("Done. "), call("whole", "forecast", WHOLE)];
    let mut named = partial_call("cut", "{\"city\":\"B");
    named["toolset_name"] = "coast".into();
    named["caller"] = json!({"type":"direct"});
    let mut cited = partial_text("Half");
    cited["citations"] = json!([{"type":"char_location","cited_text":"H"}]);
    let search = json!({"type":"server_tool_use","id":"s","name":"web_search","input":{},
        "partial_json":"{\"query","incomplete":true});
    for (partial, blocks) in [
        (vec![partial_text("Half a sen")], 1),
        (vec![partial_call("cut", "")], 1),
        (vec![partial_call("cut", "{\"city\":")], 1),
        (vec![partial_call("cut", WHOLE)], 1),
        (vec![cited, named], 2),
        (vec![search], 1),
        (vec![], 0),
        // No stream form is known for these, or something is missing.
        (
            vec![json!({"type":"incomplete_thinking","thinking":"Hm"})],
            0,
        ),
        (
            vec![json!({"type":"incomplete_text"}), partial_call(" ", "{")],
            0,
        ),
        // The IDs are not clear, or a complete call has the ID.
        (vec![two_ids("cut", "other"), partial_text("Half")], 1),
        (
            vec![partial_call("whole", "{"), partial_call("cut", "{")],
            1,
        ),
        (vec![json!("text"), json!(null)], 0),
    ] {
        let context = format!("{partial:?}");
        let body = stopped(&done, &partial, "server_timeout");
        let kept = handler(pair(MESSAGES)).json(bytes(&body)).unwrap();
        assert_eq!(kept, bytes(&body), "{context}");

        let wire = split(MESSAGES, &body);
        let events = payloads(&wire);
        assert_eq!(events[0]["message"]["content"], json!([]), "{context}");
        let left = &events[0]["message"]["incomplete_content"];
        assert_eq!(left.as_array().unwrap().len(), partial.len() - blocks);
        let ends = events
            .iter()
            .filter(|event| event["type"] == "content_block_stop");
        let ends: Vec<_> = ends.map(|event| event["incomplete"] == true).collect();
        let expected = [vec![false; done.len()], vec![true; blocks]].concat();
        assert_eq!(ends, expected, "{context}");
        // Its content comes with deltas, and its start says nothing special.
        for event in events
            .iter()
            .filter(|event| event["type"] == "content_block_start")
        {
            let block = &event["content_block"];
            if block["type"] == "tool_use" {
                assert_eq!(block["input"], json!({}), "{context}");
                assert!(block["id"].is_string());
                assert!(block["tool_use_id"].is_null() && block["partial_json"].is_null());
            }
        }
        let run = convert_all_widths(pair(MESSAGES), &wire, &context);
        assert_native(MESSAGES, &run.out, &wire);
        assert_eq!(collect_ample(pair(MESSAGES), &wire), body, "{context}");
    }
    // A block can also open with all of its input.
    let mut events = payloads(&split(MESSAGES, &stopped(&[], &[], "server_timeout")));
    let mut block = json!({"type":"tool_use","id":"cut","name":"tides"});
    block["input"] = json!({"city":"Bay"});
    let start = json!({"type":"content_block_start","index":0,"content_block":block});
    let stop = json!({"type":"content_block_stop","index":0,"incomplete":true});
    events.splice(1..1, [start, stop]);
    let body = collect_ample(pair(MESSAGES), &sse(&events, Spelling::Plain));
    assert_eq!(
        body["incomplete_content"],
        json!([partial_call("cut", r#"{"city":"Bay"}"#)])
    );
    // A reply without the field does not get one, and other values stay.
    for value in [
        None,
        Some(json!(null)),
        Some(json!({"type":"incomplete_text","text":"a"})),
    ] {
        let mut body = stopped(&done, &[], "end_turn");
        body.as_object_mut().unwrap().remove("incomplete_content");
        if let Some(value) = &value {
            body["incomplete_content"] = value.clone();
        }
        assert_eq!(collect_ample(pair(MESSAGES), &split(MESSAGES, &body)), body);
        for client in CLIENTS {
            let seen = read_whole(client, &json_of(client, &body));
            assert_eq!(
                normal(seen).parts,
                normal(reply(done.clone(), Stop::Tools)).parts
            );
        }
    }
}

/// Partial blocks only inform. One that cannot be used changes nothing.
#[test]
fn other_partial_blocks_leave_the_reply_as_it_is() {
    let done = [text("Done."), call("whole", "forecast", WHOLE)];
    for partial in [
        json!({"type":"incomplete_thinking","thinking":"PARTIAL","signature":"PARTIAL"}),
        json!({"type":"incomplete_server_tool_use","name":"web_search","tool_use_id":"s",
            "partial_json":"PARTIAL"}),
        json!({"type":"server_tool_use","id":"s","name":"web_search","partial_json":"PARTIAL"}),
        json!({"type":"tool_use","id":"PARTIAL","name":"tides","input":{}}),
        json!({"type":"text","text":"PARTIAL"}),
        json!({"type":"incomplete_tool_use","name":"tides","partial_json":"PARTIAL"}),
        json!({"type":"incomplete_tool_use","tool_use_id":" ","name":"tides",
            "partial_json":"PARTIAL"}),
        json!({"type":"incomplete_tool_use","tool_use_id":"PARTIAL","partial_json":"{"}),
        json!({"type":"incomplete_tool_use","tool_use_id":"PARTIAL","name":"tides",
            "partial_json":{"a":1}}),
        // A result for this ID belongs to the complete call.
        json!({"type":"incomplete_tool_use","tool_use_id":"whole","name":"tides",
            "partial_json":"PARTIAL"}),
        json!({"type":"incomplete_text","text":["PARTIAL"]}),
        json!("PARTIAL"),
        // Either ID could be the right one.
        two_ids("PARTIAL", "other"),
        two_ids("PARTIAL", "whole"),
        two_ids("whole", "PARTIAL"),
        json!({"type":"incomplete_tool_use","tool_use_id":"PARTIAL","id":7,"name":"tides"}),
        json!({"type":"incomplete_tool_use","tool_use_id":7,"id":"PARTIAL","name":"tides"}),
        json!({"type":"incomplete_tool_use","tool_use_id":"a","name":"tides","input":"PARTIAL"}),
        json!({"type":"tool_use","id":"PARTIAL","name":"tides","input":{},"incomplete":true}),
        json!({"type":"tool_use","id":"whole","name":"tides","input":{},"incomplete":true}),
    ] {
        let plain = stopped(&done, &[], "server_timeout");
        let body = stopped(&done, std::slice::from_ref(&partial), "server_timeout");
        for client in CLIENTS {
            assert_eq!(
                json_of(client, &body),
                json_of(client, &plain),
                "{client:?} {partial}"
            );
            assert_eq!(
                split(client, &body),
                split(client, &plain),
                "{client:?} {partial}"
            );
            // The native stream made from it says no more than the reply.
            let run = convert_all_widths(pair(client), &split(MESSAGES, &body), "native events");
            let expected = split(MESSAGES, &plain);
            let expected = convert_all_widths(pair(client), &expected, "native events");
            assert_eq!(run, expected, "{client:?} {partial}");
        }
        let native = split(MESSAGES, &body);
        assert_eq!(collect_ample(pair(MESSAGES), &native), body, "{partial}");
    }
}

fn two_ids(tool_use_id: &str, id: &str) -> Value {
    json!({"type":"incomplete_tool_use","tool_use_id":tool_use_id,"id":id,"name":"tides",
        "partial_json":"{\"city"})
}

fn assert_refused(error: impl Into<ReplyError>, context: &str) {
    let ReplyError::Conversion(DialectError::UnexpectedShape(what)) = error.into() else {
        panic!("{context}");
    };
    assert_eq!(what, "anthropic tool identity", "{context}");
}

const TWO_IDS: [(&str, &str); 2] = [("old", "new"), ("new", "old")];

/// Nobody can say which call the late result belongs to. The older call must
/// not get it.
#[test]
fn a_history_with_two_ids_for_a_call_is_refused() {
    let user = |content: Value| json!({"role":"user","content":content});
    let said = |content: Value| json!({"role":"assistant","content":content});
    let older = json!({"type":"tool_use","id":"old","name":"tides","input":{"days":1}});
    let late = json!([{"type":"tool_result","tool_use_id":"old","content":"LATE"}]);
    for (tool_use_id, id) in TWO_IDS {
        let messages = json!([
            user("hi".into()),
            said(json!([older])),
            user("go".into()),
            said(json!([two_ids(tool_use_id, id)])),
            user(late.clone())
        ]);
        let body = json!({"model":"weather","max_tokens":9,"messages":messages});
        for upstream in CLIENTS {
            let client = MESSAGES;
            let pair = DialectPair { client, upstream };
            let options = RequestOptions::default().with_model("weather");
            let context = format!("{upstream:?} {tool_use_id}");
            match pair.request_with_options(&bytes(&body), &options) {
                Err(error) => assert_refused(error, &context),
                Ok(sent) => panic!("{context} {:?}", sent.body()),
            }
        }
        let native = pair(MESSAGES).request(&bytes(&body)).unwrap();
        let sent: Value = serde_json::from_slice(native.body()).unwrap();
        assert_eq!(sent["messages"], body["messages"]);
    }
}

/// A block of the reply itself has to say which call it is. Native replies keep
/// both IDs, also when the form changes.
#[test]
fn a_reply_with_two_ids_for_a_call_is_only_native() {
    for (tool_use_id, id) in TWO_IDS {
        let block = two_ids(tool_use_id, id);
        let mut body = stopped(&[], &[], "server_timeout");
        let mut live = payloads(&split(MESSAGES, &body));
        let start = json!({"type":"content_block_start","index":0,"content_block":block});
        let stop = json!({"type":"content_block_stop","index":0});
        live.splice(1..1, [start, stop]);
        let live = sse(&live, Spelling::Plain);
        let kept = collect_ample(pair(MESSAGES), &live);
        assert_eq!(kept["content"], json!([]));
        let kept_block = &kept["incomplete_content"][0];
        for key in ["type", "tool_use_id", "id", "name", "partial_json"] {
            assert_eq!(kept_block[key], block[key], "{key}");
        }
        let again = split(MESSAGES, &kept);
        assert_eq!(collect_ample(pair(MESSAGES), &again), kept);

        body["content"] = json!([block]);
        for client in CLIENTS {
            let context = format!("{client:?} {tool_use_id}");
            let error = handler(pair(client)).json(bytes(&body)).unwrap_err();
            assert_refused(error, &context);
            let run = convert_all_widths(pair(client), &live, &context);
            assert!(run.error.is_some(), "{context} {}", run.out);
        }
    }
}

/// Nothing arrived, so there is nothing to show.
#[test]
fn a_partial_call_without_input_has_no_arguments() {
    let none = json!({"type":"incomplete_tool_use","tool_use_id":"cut","name":"tides"});
    for fields in [
        json!({}),
        json!({"partial_json":null}),
        json!({"input":null}),
        json!({"input":null,"partial_json":null}),
        json!({"input":{}}),
    ] {
        let mut entry = none.clone();
        for (key, value) in fields.as_object().unwrap() {
            entry[key] = value.clone();
        }
        let body = stopped(
            &[text("Done.")],
            std::slice::from_ref(&entry),
            "server_timeout",
        );
        let native = split(MESSAGES, &body);
        assert!(
            !std::str::from_utf8(&native)
                .unwrap()
                .contains(r#"json":"null"#)
        );
        for out in converted(RESPONSES, &body) {
            assert_eq!(out["output"][1]["arguments"], "", "{entry}");
            assert_eq!(out["output"][1]["status"], "incomplete", "{entry}");
        }
        assert_eq!(
            converted(CHAT, &body)[0]["choices"][0]["message"]["tool_calls"],
            json!(null)
        );
    }
    // A blank ID is a missing one, whichever field has it.
    for (tool_use_id, id) in [(json!(" "), json!("cut")), (json!("cut"), json!(""))] {
        let mut entry = none.clone();
        entry["tool_use_id"] = tool_use_id;
        entry["id"] = id;
        for out in converted(RESPONSES, &stopped(&[], &[entry], "server_timeout")) {
            assert_eq!(out["output"][0]["call_id"], "cut");
        }
    }
    // An object in its place is what arrived, in either form.
    let mut entry = none.clone();
    entry["input"] = json!({"city":"Bay"});
    for out in converted(RESPONSES, &stopped(&[], &[entry], "server_timeout")) {
        assert_eq!(out["output"][0]["arguments"], r#"{"city":"Bay"}"#);
    }
    // The same for a complete call.
    let mut body = whole(MESSAGES, &reply([call("a", "tides", "{}")], Stop::Tools));
    body["content"][0]["input"] = json!(null);
    for out in converted(RESPONSES, &body) {
        assert_eq!(out["output"][0]["arguments"], "{}");
    }
}

/// A client can append all that it got to its history. The provider refuses
/// partial blocks there, and no other format gets one as something complete.
#[test]
fn a_partial_block_is_no_history() {
    let user = |content: Value| json!({"role":"user","content":content});
    let said = |content: Value| json!({"role":"assistant","content":content});
    let older = json!({"type":"tool_use","id":"cut","name":"tides","input":{"days":1}});
    let late = json!([{"type":"tool_result","tool_use_id":"cut","content":"LATE"}]);
    let partial = json!([partial_text("PARTIAL"), partial_call("cut", WHOLE)]);
    let mut with_field = said(json!([{"type":"text","text":"Done."}]));
    with_field["incomplete_content"] = partial.clone();
    for (messages, omissions) in [
        (
            json!([user("hi".into()), said(partial.clone()), user(late.clone())]),
            vec![
                Omission::UnansweredCalls(1),
                Omission::UnmatchedResults(1),
                Omission::UnsupportedContent(1),
            ],
        ),
        // The older call with this ID gets no result from it.
        (
            json!([
                user("hi".into()),
                said(json!([older])),
                user("go".into()),
                said(partial.clone()),
                user(late)
            ]),
            vec![
                Omission::UnansweredCalls(2),
                Omission::UnmatchedResults(1),
                Omission::UnsupportedContent(1),
            ],
        ),
        (
            json!([user("hi".into()), with_field, user("go on".into())]),
            vec![],
        ),
    ] {
        let body = json!({"model":"weather","max_tokens":9,"messages":messages});
        for upstream in CLIENTS {
            let client = MESSAGES;
            let pair = DialectPair { client, upstream };
            let options = RequestOptions::default().with_model("weather");
            let sent = pair.request_with_options(&bytes(&body), &options).unwrap();
            let text = std::str::from_utf8(sent.body()).unwrap();
            assert!(
                !text.contains("PARTIAL") && !text.contains("LATE"),
                "{text}"
            );
            assert!(
                !text.contains("Bay") && !text.contains("partial_json"),
                "{text}"
            );
            let mut omissions = omissions.clone();
            if upstream == RESPONSES
                && let Some(Omission::UnansweredCalls(count)) = omissions.first_mut()
            {
                // It takes the older call without a result.
                *count = 1;
            }
            assert_eq!(
                sent.omissions(),
                Some(&omissions[..]),
                "{upstream:?} {text}"
            );
        }
        let native = pair(MESSAGES).request(&bytes(&body)).unwrap();
        let sent: Value = serde_json::from_slice(native.body()).unwrap();
        assert_eq!(sent["messages"], body["messages"]);
    }
}

/// The second connection starts its block indices again and repeats what the
/// first one brought. A new handler has seen none of it and needs it all.
#[test]
fn a_resumed_reply_is_whole_without_the_first_connection() {
    let sent = reply(
        [text("High tide at nine."), call("a", "tides", WHOLE)],
        Stop::Tools,
    );
    let resumed = events(MESSAGES, &sent, Shape::Deltas(4));
    let is_call = |event: &&Value| event["type"] == "content_block_delta" && event["index"] == 1;
    let cut = resumed.iter().position(|event| is_call(&event)).unwrap() + 2;
    let mut first = resumed[..cut].to_vec();
    first.push(json!({"type":"content_block_stop","index":1,"incomplete":true}));
    let mut end = resumed[resumed.len() - 2].clone();
    end["delta"]["stop_reason"] = "server_timeout".into();
    end["delta"]["stop_details"] = json!({"type":"server_timeout","resumption":{"token":TOKEN}});
    first.extend([end, resumed.last().unwrap().clone()]);
    let plain = sse(&resumed, Spelling::Plain);
    let mut resumed = resumed;
    for event in &mut resumed[..cut] {
        if event["type"] == "content_block_delta" {
            event["replayed"] = true.into();
        }
    }
    let [first, resumed] = [first, resumed].map(|events| sse(&events, Spelling::Plain));
    for client in CLIENTS {
        let run = convert_all_widths(pair(client), &first, "first");
        assert!(
            run.error.is_none() && !run.out.contains(TOKEN),
            "{client:?}"
        );
        let body = collect_ample(pair(client), &first);
        assert_eq!(read_whole(client, &body).stop, Stop::Length);
        if client == RESPONSES {
            assert_eq!(body["output"][1]["status"], "incomplete");
        }
        let run = convert_all_widths(pair(client), &resumed, "resumed");
        assert_eq!(
            run,
            convert_all_widths(pair(client), &plain, "plain"),
            "{client:?}"
        );
        let body = collect_ample(pair(client), &resumed);
        assert_eq!(
            normal(read_whole(client, &body)),
            normal(sent.clone()),
            "{client:?}"
        );
    }
    let run = convert_all_widths(pair(MESSAGES), &resumed, "native");
    assert_native(MESSAGES, &run.out, &resumed);
    let body = collect_ample(pair(MESSAGES), &first);
    assert_eq!(
        body["content"],
        json!([{"type":"text","text":"High tide at nine."}])
    );
    let json = &WHOLE[..8];
    assert_eq!(body["incomplete_content"], json!([partial_call("a", json)]));
    assert_eq!(body["stop_details"]["resumption"]["token"], TOKEN);
    assert_eq!(
        collect_ample(pair(MESSAGES), &resumed),
        whole(MESSAGES, &sent)
    );
}
