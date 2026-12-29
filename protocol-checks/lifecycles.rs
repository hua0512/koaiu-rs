//! Calls and reasoning that overlap, end late or break off. The strict
//! readers check the identity, the order and the end of every item.
use super::{bridges::collect_each_width, *};

const PATCH: &str = r#"{"input":"+ low \"tide\"\n🌊"}"#;
const OPAQUE: &str = "c3ludGhldGlj.b3BhcXVl";

fn pair(client: Dialect, upstream: Dialect) -> DialectPair {
    DialectPair { client, upstream }
}

/// The free-form tool `patch` and the function `tides`.
fn custom_request(client: Dialect) -> Value {
    let schema = json!({"type":"object","properties":{"city":{"type":"string"}}});
    match client {
        CHAT => json!({"model":"weather","messages":[{"role":"user","content":"hi"}],"tools":[
            {"type":"custom","custom":{"name":"patch"}},
            {"type":"function","function":{"name":"tides","parameters":schema}}]}),
        _ => json!({"model":"weather","input":"hi","tools":[{"type":"custom","name":"patch"},
            {"type":"function","name":"tides","parameters":schema}]}),
    }
}

/// What the upstream gets and the handler of its reply.
fn exchange(pair: DialectPair) -> (Value, ResponseTranslator) {
    let request = Bytes::from(custom_request(pair.client).to_string());
    let (body, handler) = pair.request(&request).unwrap().into_parts();
    let options = koaiu_dialect::ResponseOptions::default().with_created_at(1);
    let body = serde_json::from_slice(&body).unwrap();
    (body, handler.with_options(options))
}

/// Everything a client can get for one upstream stream.
fn deliver(pair: DialectPair, wire: &Bytes, context: &str) -> (Run, Option<Value>) {
    let handler = || exchange(pair).1;
    let run = convert_each_width(handler, wire, context);
    (run, collect_each_width(handler, wire))
}

fn whole_reply(pair: DialectPair, body: &Value) -> Option<Value> {
    let body = Bytes::from(body.to_string());
    let out = exchange(pair).1.json(body).ok()?;
    Some(serde_json::from_slice(&out).unwrap())
}

/// The provider says of a free-form call that it is unfinished. Its object
/// can be whole, break off or lack the input, and the next call is complete.
#[test]
fn an_unfinished_custom_call_is_marked_with_any_object() {
    let route = pair(RESPONSES, MESSAGES);
    let reply = |object: &str| {
        let calls = [
            call("c1", "patch", object),
            call("c2", "patch", r#"{"input":"next"}"#),
        ];
        reply(calls, Stop::Tools)
    };
    for (object, shown) in [
        (r#"{"input":"one"}"#, "one"),
        ("{}", ""),
        (r#"{"other":"one"}"#, ""),
        (r#"{"input":"on"#, "on"),
    ] {
        let expected = [(shown, "incomplete"), ("next", "completed")];
        let sent = reply(object);
        let mut wire = events(MESSAGES, &sent, Shape::Deltas(4));
        let mut stops = wire
            .iter_mut()
            .filter(|e| e["type"] == "content_block_stop" && e["index"] == 0);
        stops.next().unwrap()["incomplete"] = true.into();
        let (run, collected) = deliver(route, &sse(&wire, Spelling::Plain), object);
        assert_eq!(run.error, None, "{object}");
        let events = payloads(run.out.as_bytes());
        let ends = events
            .iter()
            .filter(|e| e["type"] == "response.output_item.done");
        let ends: Vec<_> = ends.map(|event| &event["output_index"]).collect();
        assert_eq!(ends, [1], "{object}");
        let last = &events.last().unwrap()["response"];
        assert_eq!(inputs(last), expected, "{object}");
        assert_eq!(inputs(&collected.unwrap()), expected, "{object}");
        if is_cut_off(object) {
            continue;
        }
        let mut body = whole(MESSAGES, &sent);
        body["content"][0]["incomplete"] = true.into();
        assert_eq!(
            inputs(&whole_reply(route, &body).unwrap()),
            expected,
            "{object}"
        );
    }
}

/// The input and the status of each custom call.
fn inputs(reply: &Value) -> Vec<(&str, &str)> {
    let items = reply["output"].as_array().unwrap().iter();
    items
        .map(|item| {
            assert_eq!(item["type"], "custom_tool_call");
            let field = |name: &str| item[name].as_str().unwrap();
            (field("input"), field("status"))
        })
        .collect()
}

/// The part of `input` that has arrived with an object that breaks off.
fn arrived<'a>(object: &str, input: &'a str) -> &'a str {
    let ends = input.char_indices().map(|(at, _)| at).chain([input.len()]);
    let mut shown = ends.map(|at| &input[..at]).filter(|start| {
        let whole = json!({ "input": start }).to_string();
        object.starts_with(whole.strip_suffix("\"}").unwrap())
    });
    shown.next_back().unwrap_or_default()
}

/// A free-form tool becomes a function with one text for upstreams without
/// such tools. A client runs what is in it, so a call that breaks off inside
/// this object must never look like a finished one.
#[test]
fn a_custom_call_ends_only_with_its_whole_object() {
    let route = pair(RESPONSES, CHAT);
    let (sent, _) = exchange(route);
    let declared = &sent["tools"][0]["function"];
    assert_eq!(declared["name"], "patch");
    assert_eq!(declared["parameters"]["required"], json!(["input"]));

    let ends = PATCH.char_indices().map(|(at, _)| at);
    for arguments in ends.map(|at| &PATCH[..at]).chain([PATCH]) {
        let is_whole = arguments == PATCH;
        for stop in [Stop::Failed, Stop::Length, Stop::Filter, Stop::Tools] {
            let context = format!("{stop:?} {arguments:?}");
            let calls = [
                call("c1", "patch", r#"{"input":"first"}"#),
                call("c2", "patch", arguments),
            ];
            let sent = reply(
                calls,
                if stop == Stop::Failed {
                    Stop::End
                } else {
                    stop
                },
            );
            let mut wire = body_events(CHAT, &sent, Shape::Deltas(3));
            match stop {
                Stop::Failed => wire.push(failure_event(CHAT)),
                _ => wire.extend(terminal_events(CHAT, &sent)),
            }
            let (run, collected) = deliver(route, &sse(&wire, Spelling::Plain), &context);
            let seen = read_stream(RESPONSES, run.out.as_bytes());
            let mut ended = payloads(run.out.as_bytes());
            ended.retain(|event| event["type"] == "response.custom_tool_call_input.done");
            let ended = ended.len();

            // A call without any arguments is a finished one.
            if stop == Stop::Tools && !is_whole && !arguments.is_empty() {
                assert!(run.error.is_some() && !run.outcome.succeeded(), "{context}");
                assert_eq!((seen.stop, ended), (Stop::Failed, 0), "{context}");
                assert_eq!(collected, None, "{context}");
                assert_eq!(whole_reply(route, &whole(CHAT, &sent)), None, "{context}");
                continue;
            }
            assert_eq!(run.error, None, "{context}");
            assert_eq!(seen.stop, stop, "{context}");
            let is_ended = is_whole || stop == Stop::Tools;
            assert_eq!(ended, 1 + usize::from(is_ended), "{context}");
            let last = payloads(run.out.as_bytes()).pop().unwrap();
            // The object around the input is no part of it.
            let shown = arrived(arguments, "+ low \"tide\"\n🌊");
            let status = if is_ended { "completed" } else { "incomplete" };
            let expected = vec![("first", "completed"), (shown, status)];
            assert_eq!(inputs(&last["response"]), expected, "{context}");
            if stop == Stop::Failed {
                assert_eq!(collected, None, "{context}");
                continue;
            }
            assert_eq!(inputs(&collected.unwrap()), expected, "{context}");
            let whole = whole_reply(route, &whole(CHAT, &sent)).unwrap();
            assert_eq!(inputs(&whole), expected, "{context}");
        }
    }
}

/// Text that is no attempt at the object is the input of the call as it is.
#[test]
fn plain_text_can_replace_the_object_of_a_custom_call() {
    let route = pair(RESPONSES, CHAT);
    for input in [
        "+ low",
        "{ + low }",
        "{ + low",
        "    if tide {\n\t    low();\n    }\n\n",
        "\r\n {tide: 1} ",
        " {\"tide\": \"low\"}\n",
        "{tide: low, \"input\": \"low\"}",
        " \n",
        "[{\"input\": \"low\"}]\n",
        "\"input\": \"low\" ",
    ] {
        let sent = reply([call("c1", "patch", input)], Stop::Tools);
        let wire = sse(&events(CHAT, &sent, Shape::Deltas(3)), Spelling::Plain);
        let (run, collected) = deliver(route, &wire, input);
        let seen = read_stream(RESPONSES, run.out.as_bytes());
        assert_eq!(seen.parts, sent.parts);
        assert_eq!(inputs(&collected.unwrap()), [(input, "completed")]);
    }
}

/// A Chat upstream can also answer with free-form calls. Such a text has no
/// visible end, and calls can go on in turns, so only a normal stop shows that
/// they are whole.
#[test]
fn free_form_calls_of_a_reply_that_was_cut_short_stay_open() {
    let route = pair(RESPONSES, CHAT);
    let custom = |index: usize, input: &str| {
        json!({"index":index,"id":format!("c{index}"),"type":"custom",
            "custom":{"name":"patch","input":input}})
    };
    for stop in [Stop::Length, Stop::Filter, Stop::Tools] {
        let sent = reply([], stop);
        let deltas = [
            json!({"tool_calls":[custom(0, "one")]}),
            json!({"tool_calls":[custom(1, "tw")]}),
            json!({"tool_calls":[{"index":0,"custom":{"input":" more\n"}}]}),
            json!({"tool_calls":[{"index":1,"custom":{"input":"o"}}]}),
        ];
        let (run, collected) = deliver(route, &chat_stream(&deltas, &sent), "free-form");
        assert_eq!(read_stream(RESPONSES, run.out.as_bytes()).stop, stop);
        let status = match stop {
            Stop::Tools => "completed",
            _ => "incomplete",
        };
        let expected = vec![("one more\n", status), ("two", status)];
        assert_eq!(inputs(&collected.unwrap()), expected, "{stop:?}");
        let mut body = whole(CHAT, &sent);
        body["choices"][0]["message"]["tool_calls"] =
            json!([custom(0, "one more\n"), custom(1, "two")]);
        assert_eq!(inputs(&whole_reply(route, &body).unwrap()), expected);
    }
}

/// The arguments of each call in a reply that has nothing else.
fn arguments_of(reply: Reply) -> Vec<String> {
    let parts = reply.parts.into_iter();
    parts
        .map(|part| match part {
            Part::Call { arguments, .. } => arguments,
            part => panic!("not a call: {part:?}"),
        })
        .collect()
}

/// How an upstream shows the end of one call.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Shown {
    /// Only by deltas.
    Never,
    Input,
    Item,
}

/// Two free-form calls of a Responses upstream, streamed at the same time.
/// `statuses` are those of the finished items, which can have none.
fn free_form(end: &str, shown: [Shown; 2], statuses: [Option<&str>; 2]) -> (Vec<Value>, Value) {
    let mut events = body_events(RESPONSES, &reply([], Stop::End), Shape::Eager);
    let mut ends = Vec::new();
    let mut output = Vec::new();
    for (index, text) in ["one", "two"].into_iter().enumerate() {
        let id = format!("ctc_{index}");
        let mut item = json!({"type":"custom_tool_call","id":id,"call_id":format!("c{index}"),
            "name":"patch","input":""});
        events.push(json!({"type":"response.output_item.added","output_index":index,"item":item}));
        for piece in [&text[..1], &text[1..]] {
            events.push(json!({"type":"response.custom_tool_call_input.delta",
                "output_index":index,"item_id":id,"delta":piece}));
        }
        item["input"] = text.into();
        if let Some(status) = statuses[index] {
            item["status"] = status.into();
        }
        match shown[index] {
            Shown::Never => {}
            Shown::Input => ends.push(json!({"type":"response.custom_tool_call_input.done",
                "output_index":index,"item_id":id,"input":text})),
            Shown::Item => ends.push(json!({"type":"response.output_item.done",
                "output_index":index,"item":item})),
        }
        output.push(item);
    }
    events.extend(ends);
    let mut last = json!({"id":"r1","object":"response","created_at":1,"model":"weather",
        "status":end,"output":output});
    if end == "incomplete" {
        last["incomplete_details"] = json!({"reason":"max_output_tokens"});
    }
    (events, last)
}

/// The closing brace that other formats need says that a free-form input is
/// whole, so it needs evidence from the provider.
#[test]
fn a_custom_call_the_provider_did_not_finish_gets_no_closing_brace() {
    use Shown::{Input, Item, Never};
    const WHOLE: Option<&str> = Some("completed");
    const CUT: Option<&str> = Some("incomplete");
    let route = pair(CHAT, RESPONSES);
    let arguments = |is_whole: [bool; 2]| {
        let text = |input: &str, is_whole: bool| {
            let end = if is_whole { "\"}" } else { "" };
            format!("{{\"input\":\"{input}{end}")
        };
        [text("one", is_whole[0]), text("two", is_whole[1])]
    };
    // The events that end each call, its status in the finished item, whether
    // the last event repeats the items, and which calls are whole.
    let cut =
        |shown, statuses, repeats, is_whole| ("incomplete", shown, statuses, repeats, is_whole);
    let normal = |shown, repeats| ("completed", shown, [None; 2], repeats, [true; 2]);
    let cases = [
        cut([Never, Never], [None, None], false, [false, false]),
        cut([Never, Never], [None, None], true, [false, false]),
        cut([Never, Never], [WHOLE, CUT], true, [true, false]),
        cut([Never, Never], [WHOLE, WHOLE], true, [true, true]),
        cut([Item, Never], [None, None], false, [true, false]),
        cut([Item, Never], [WHOLE, CUT], true, [true, false]),
        cut([Item, Item], [WHOLE, CUT], false, [true, false]),
        cut([Item, Item], [WHOLE, CUT], true, [true, false]),
        cut([Input, Input], [None, None], true, [true, true]),
        cut([Item, Item], [None, None], true, [true, true]),
        normal([Never, Never], false),
        normal([Item, Input], true),
    ];
    for case in cases {
        let (end, shown, statuses, repeats, is_whole) = case;
        let (mut events, mut last) = free_form(end, shown, statuses);
        // Without its events only the status shows the end of a call.
        let by_items = statuses.map(|status| end == "completed" || status == WHOLE);
        let terminal =
            |response: &Value| json!({"type":format!("response.{end}"),"response":response});
        let late = [events[0].clone(), terminal(&last)];
        let (_, late) = deliver(route, &sse(&late, Spelling::Plain), "late");
        for whole in [late, whole_reply(route, &last)] {
            let whole = arguments_of(read_whole(CHAT, &whole.unwrap()));
            assert_eq!(whole, arguments(by_items), "{case:?}");
        }
        // A format that needs an object leaves the unfinished call out.
        let blocks = handler(pair(MESSAGES, RESPONSES)).json_value(last.clone());
        let blocks = read_whole(MESSAGES, &blocks.unwrap()).parts.len();
        let whole = by_items.into_iter().filter(|is_whole| *is_whole);
        assert_eq!(blocks, whole.count(), "{case:?}");

        if !repeats {
            last["output"] = json!([]);
        }
        events.push(terminal(&last));
        let wire = sse(&events, Spelling::Plain);
        let (run, collected) = deliver(route, &wire, &format!("{case:?}"));
        assert_eq!(run.error, None, "{case:?}");
        let streamed = read_stream(CHAT, run.out.as_bytes());
        let stop = if end == "completed" {
            Stop::Tools
        } else {
            Stop::Length
        };
        assert_eq!(streamed.stop, stop, "{case:?}");
        assert_eq!(arguments_of(streamed), arguments(is_whole), "{case:?}");
        assert_eq!(
            arguments_of(read_whole(CHAT, &collected.unwrap())),
            arguments(is_whole),
            "{case:?}"
        );
    }
}

/// A later place that can repeat the input of a free-form call.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Place {
    /// `custom_tool_call_input.done`, which has no status.
    InputDone,
    ItemDone,
    Terminal,
}

/// The place, the status there and the input there, which both can be missing.
type Repeat<'a> = (Place, Option<&'a str>, Option<&'a str>);

/// One free-form call that is streamed in pieces and then repeated.
fn repeated(end: &str, pieces: &[&str], repeats: &[Repeat]) -> Bytes {
    let item = |status: Option<&str>, input: Option<&str>| {
        let mut item = json!({"type":"custom_tool_call","id":"ctc_0","call_id":"c0",
            "name":"patch"});
        for (key, value) in [("status", status), ("input", input)] {
            if let Some(value) = value {
                item[key] = value.into();
            }
        }
        item
    };
    let mut events = body_events(RESPONSES, &reply([], Stop::End), Shape::Eager);
    events.push(json!({"type":"response.output_item.added","output_index":0,
        "item":item(Some("in_progress"), Some(""))}));
    for piece in pieces {
        events.push(json!({"type":"response.custom_tool_call_input.delta",
            "output_index":0,"item_id":"ctc_0","delta":piece}));
    }
    let mut output = json!([]);
    for &(place, status, input) in repeats {
        match place {
            Place::InputDone => {
                let mut event = item(None, input);
                event["type"] = "response.custom_tool_call_input.done".into();
                event["output_index"] = 0.into();
                event["item_id"] = "ctc_0".into();
                events.push(event);
            }
            Place::ItemDone => events.push(json!({"type":"response.output_item.done",
                "output_index":0,"item":item(status, input)})),
            Place::Terminal => output = json!([item(status, input)]),
        }
    }
    events.push(
        json!({"type":format!("response.{end}"),"response":{"id":"r1",
        "object":"response","created_at":1,"model":"weather","status":end,"output":output}}),
    );
    sse(&events, Spelling::Plain)
}

/// The arguments of the one call, or `None` if the reply failed.
fn repeated_arguments(end: &str, pieces: &[&str], repeats: &[Repeat]) -> Option<String> {
    let context = format!("{end} {pieces:?} {repeats:?}");
    let wire = repeated(end, pieces, repeats);
    let (run, collected) = deliver(pair(CHAT, RESPONSES), &wire, &context);
    assert_eq!(run.error.is_none(), collected.is_some(), "{context}");
    let Some(collected) = collected else {
        assert!(!run.outcome.succeeded(), "{context}");
        return None;
    };
    let streamed = arguments_of(read_stream(CHAT, run.out.as_bytes()));
    let collected = arguments_of(read_whole(CHAT, &collected));
    assert_eq!(streamed, collected, "{context}");
    let [arguments] = <[String; 1]>::try_from(streamed).unwrap();
    Some(arguments)
}

/// An item can leave its input out or have an empty text in its place. What
/// was streamed stays, and only a status or a done event says that it is whole.
/// An item that is still in progress depends on how the reply ends.
#[test]
fn what_repeats_a_free_form_input_can_add_to_it_but_not_change_it() {
    let pieces = ["tw", "o "];
    for end in ["incomplete", "completed"] {
        for place in [Place::InputDone, Place::ItemDone, Place::Terminal] {
            for status in [
                None,
                Some("incomplete"),
                Some("in_progress"),
                Some("completed"),
            ] {
                let is_whole = match (place, status) {
                    (Place::InputDone, _) | (_, Some("completed")) => true,
                    (_, Some("incomplete")) => false,
                    (Place::ItemDone, None) => true,
                    _ => end == "completed",
                };
                let close = if is_whole { "\"}" } else { "" };
                let shown = |input| repeated_arguments(end, &pieces, &[(place, status, input)]);
                for (input, text) in [
                    (Some(""), "two "),
                    (Some("two "), "two "),
                    (Some("two  x "), "two  x "),
                ] {
                    let expected = format!("{{\"input\":\"{text}{close}");
                    let context = format!("{end} {place:?} {status:?} {input:?}");
                    assert_eq!(shown(input), Some(expected), "{context}");
                }
                if place != Place::InputDone {
                    assert_eq!(shown(None), shown(Some("")), "{end} {place:?} {status:?}");
                }
                for conflict in ["tw", "one", "two"] {
                    let context = format!("{end} {place:?} {status:?} {conflict:?}");
                    assert_eq!(shown(Some(conflict)), None, "{context}");
                }
            }
        }
    }
}

/// Without any event for the call, a cut-off reply shows the same as in JSON.
#[test]
fn a_call_in_progress_when_the_reply_was_cut_short_is_not_whole() {
    let route = pair(CHAT, RESPONSES);
    for (end, status, is_whole) in [
        ("incomplete", Some("incomplete"), false),
        ("incomplete", Some("in_progress"), false),
        ("incomplete", Some("completed"), true),
        ("completed", Some("in_progress"), true),
        ("completed", None, true),
    ] {
        // A later item does not make an unfinished one whole.
        let (events, last) = free_form(end, [Shown::Never; 2], [status, Some("completed")]);
        let close = if is_whole { "\"}" } else { "" };
        let first = format!("{{\"input\":\"one{close}");
        let expected = [first, r#"{"input":"two"}"#.to_owned()];
        let terminal = json!({"type":format!("response.{end}"),"response":last});
        let mut live = events.clone();
        live.push(terminal.clone());
        for events in [live, vec![events[0].clone(), terminal]] {
            let (run, collected) = deliver(route, &sse(&events, Spelling::Plain), end);
            let streamed = read_stream(CHAT, run.out.as_bytes());
            assert_eq!(arguments_of(streamed), expected, "{end} {status:?}");
            let collected = read_whole(CHAT, &collected.unwrap());
            assert_eq!(arguments_of(collected), expected, "{end} {status:?}");
        }
        let whole = read_whole(CHAT, &whole_reply(route, &last).unwrap());
        assert_eq!(arguments_of(whole), expected, "{end} {status:?}");
        // A format that needs an object leaves the unfinished call out.
        let blocks = handler(pair(MESSAGES, RESPONSES)).json_value(last);
        let blocks = read_whole(MESSAGES, &blocks.unwrap()).parts.len();
        assert_eq!(blocks, 1 + usize::from(is_whole), "{end} {status:?}");
    }
}

/// Once the provider has said that an input is whole, a later item cannot
/// take that back.
#[test]
fn a_finished_free_form_call_stays_finished() {
    let done = |place| (place, Some("completed"), Some("two "));
    let ends = [
        vec![done(Place::InputDone)],
        vec![done(Place::ItemDone)],
        vec![done(Place::InputDone), done(Place::ItemDone)],
    ];
    for earlier in ends {
        for place in [Place::ItemDone, Place::Terminal] {
            for status in [None, Some("incomplete"), Some("in_progress")] {
                for input in [None, Some(""), Some("two ")] {
                    let mut repeats = earlier.clone();
                    repeats.push((place, status, input));
                    let seen = repeated_arguments("incomplete", &["tw", "o "], &repeats);
                    assert_eq!(seen.as_deref(), Some(r#"{"input":"two "}"#), "{repeats:?}");
                }
            }
        }
    }
    // Another text is a contradiction, also after the item ended. What the
    // client already has stays as it is.
    for (ended, place) in [
        (Place::InputDone, Place::ItemDone),
        (Place::InputDone, Place::Terminal),
        (Place::ItemDone, Place::ItemDone),
        (Place::ItemDone, Place::Terminal),
    ] {
        for status in [None, Some("incomplete"), Some("completed")] {
            for conflict in ["tw", "one", "two  x"] {
                let repeats = [done(ended), (place, status, Some(conflict))];
                for end in ["incomplete", "completed"] {
                    let seen = repeated_arguments(end, &["two "], &repeats);
                    assert_eq!(seen, None, "{end} {repeats:?}");
                }
                let wire = repeated("completed", &["two "], &repeats);
                let run = convert(exchange(pair(CHAT, RESPONSES)).1, &wire, usize::MAX);
                let sent: String = payloads(run.out.as_bytes())
                    .iter()
                    .filter_map(|event| {
                        let call = &event["choices"][0]["delta"]["tool_calls"][0];
                        call["function"]["arguments"].as_str().map(str::to_owned)
                    })
                    .collect();
                assert_eq!(sent, r#"{"input":"two "}"#, "{repeats:?}");
            }
        }
    }
}

/// All arguments of a stream share one limit. A repeated input does not count
/// again, and what a done event adds does.
#[test]
fn a_repeated_free_form_input_counts_once() {
    let route = pair(CHAT, RESPONSES);
    let text = "tide ".repeat(5 << 18);
    let start = &text[..text.len() / 2];
    let cut = |place| (place, Some("incomplete"), Some(text.as_str()));
    let repeats = [cut(Place::ItemDone), cut(Place::Terminal)];
    let wire = repeated("incomplete", &[start], &repeats);
    // The text that a call starts with can also be repeated by its deltas.
    let opened = String::from_utf8(repeated("incomplete", &[&text], &repeats).to_vec()).unwrap();
    let empty = r#""status":"in_progress","input":"""#;
    assert_eq!(opened.matches(empty).count(), 1);
    let opened = opened.replace(
        empty,
        &format!(r#""status":"in_progress","input":"{text}""#),
    );
    for wire in [wire, Bytes::from(opened)] {
        let run = convert(exchange(route).1, &wire, usize::MAX);
        assert_eq!(run.error, None);
        let seen = arguments_of(read_stream(CHAT, run.out.as_bytes()));
        assert!(seen == [format!("{{\"input\":\"{text}")]);
    }

    for shown in [Shown::Input, Shown::Item] {
        let (mut events, last) = free_form("completed", [shown; 2], [None; 2]);
        events.push(json!({"type":"response.completed","response":last}));
        for (longer, fits) in [(0, true), (1, true), (2, false)] {
            let mut events = events.clone();
            events.last_mut().unwrap()["response"]["output"] = json!([]);
            let ends = events.iter_mut().filter_map(|event| match shown {
                Shown::Input => event.get_mut("input"),
                _ if event["type"] == "response.output_item.done" => {
                    event.pointer_mut("/item/input")
                }
                _ => None,
            });
            for input in ends.take(longer) {
                *input = format!("{}{text}", input.as_str().unwrap()).into();
            }
            let wire = sse(&events, Spelling::Plain);
            let run = convert(exchange(route).1, &wire, usize::MAX);
            assert_eq!(run.error.is_none(), fits, "{shown:?} {longer}");
        }
    }
}

/// The finished reasoning item with its opaque content can come at any time
/// while calls are open, also between their last delta and their end.
#[test]
fn reasoning_can_end_while_calls_are_open() {
    let calls = [
        call("c1", "forecast", r#"{"city":"Bay","days":2}"#),
        call("c2", "tides", r#"{"city":"{}"}"#),
    ];
    for count in [1, 2] {
        let mut parts = vec![thought("Check.")];
        parts.extend_from_slice(&calls[..count]);
        let sent = reply(parts, Stop::Tools);
        let mut events = events(RESPONSES, &sent, Shape::Deltas(4));
        let find = |events: &[Value], kind: &str, index: usize| {
            let found = |event: &Value| event["type"] == kind && event["output_index"] == index;
            events.iter().position(found).unwrap()
        };
        // Arguments also end with an event of their own.
        for index in 1..=count {
            let at = find(&events, "response.output_item.done", index);
            let item = &events[at]["item"];
            let done = json!({"type":"response.function_call_arguments.done","output_index":index,
                "item_id":item["id"],"arguments":item["arguments"]});
            events.insert(at, done);
        }
        let end = find(&events, "response.output_item.done", 0);
        let mut done = events.remove(end);
        done["item"]["encrypted_content"] = OPAQUE.into();
        let last = events.len() - 1;
        events[last]["response"]["output"][0] = done["item"].clone();
        let opened = find(&events, "response.output_item.added", count) + 1;
        for at in opened..=last {
            let mut events = events.clone();
            events.insert(at, done.clone());
            let wire = sse(&events, Spelling::Plain);
            let context = format!("{count} calls, event {at} of {last}");
            let route = pair(MESSAGES, RESPONSES);
            let run = convert_all_widths(route, &wire, &context);
            assert!(run.outcome.succeeded(), "{context}");
            let seen = normal(read_stream(MESSAGES, run.out.as_bytes()));
            assert_eq!(seen, expected(streamed(route), &sent), "{context}");
            let signature = json!({"type":"signature_delta","signature":OPAQUE});
            let mut signed = payloads(run.out.as_bytes());
            signed.retain(|event| event["delta"] == signature);
            assert_eq!(signed.len(), 1, "{context}");
            assert_eq!(run.out.matches(OPAQUE).count(), 1, "{context}");

            let body = bridges::collect_ample(route, &wire);
            assert_eq!(body["content"][0]["signature"], OPAQUE, "{context}");
            assert_eq!(body.to_string().matches(OPAQUE).count(), 1, "{context}");
            let seen = normal(read_whole(MESSAGES, &body));
            assert_eq!(seen.parts, sent.parts, "{context}");

            // These formats have no field for it and say so.
            for client in [CHAT, GEMINI] {
                let run = convert_all_widths(pair(client, RESPONSES), &wire, &context);
                let (_, message) = run.error.unwrap();
                assert!(message.contains("/output/encrypted_content"), "{message}");
                assert!(!run.out.contains(OPAQUE) && !message.contains(OPAQUE));
                assert_eq!(read_stream(client, run.out.as_bytes()).stop, Stop::Failed);
            }
        }
    }
}

/// Text can start after a call opened and go on between its arguments. Every
/// event still names the item it belongs to.
#[test]
fn text_that_starts_inside_a_call_keeps_each_item_apart() {
    let start = |index: usize, name: &str, piece: &str| {
        json!({"index":index,"id":format!("c{index}"),"type":"function",
            "function":{"name":name,"arguments":piece}})
    };
    let more = |index: usize, piece: &str| json!({"index":index,"function":{"arguments":piece}});
    let city = r#"{"city":"Bay"}"#;
    let input = "+ low \"tide\"\n🌊";
    let one_by_one = [
        json!({"tool_calls":[start(0, "patch", &PATCH[..5])]}),
        json!({"content":"Mean"}),
        json!({"tool_calls":[start(1, "tides", "")]}),
        json!({"tool_calls":[more(1, &city[..9])]}),
        json!({"content":"while "}),
        json!({"tool_calls":[more(0, &PATCH[5..])]}),
        json!({"tool_calls":[more(1, &city[9..])]}),
        json!({"content":"🌊"}),
    ];
    // Both calls and the text go on in the same events.
    let together = [
        json!({"tool_calls":[start(0, "patch", &PATCH[..9])]}),
        json!({"content":"Meanwhile ","tool_calls":[start(1, "tides", &city[..3])]}),
        json!({"content":"🌊","tool_calls":[more(1, &city[3..]), more(0, &PATCH[9..])]}),
    ];
    let parts = [
        call("c0", "patch", input),
        text("Meanwhile 🌊"),
        call("c1", "tides", city),
    ];
    let mut wires = Vec::new();
    for stop in [Stop::Tools, Stop::Length] {
        for deltas in [one_by_one.as_slice(), &together] {
            wires.push((CHAT, stop, chat_stream(deltas, &reply([], stop))));
        }
        // Content blocks that are open at the same time.
        let sent = reply([], stop);
        let mut events = body_events(MESSAGES, &sent, Shape::Eager);
        let tool = |id: &str, name: &str| json!({"type":"tool_use","id":id,"name":name,"input":{}});
        let blocks = [
            tool("c0", "patch"),
            json!({"type":"text","text":""}),
            tool("c1", "tides"),
        ];
        for (index, block) in blocks.into_iter().enumerate() {
            events.push(json!({"type":"content_block_start","index":index,"content_block":block}));
        }
        let json = |piece: &str| json!({"type":"input_json_delta","partial_json":piece});
        let deltas = [
            (0, json(&PATCH[..5])),
            (1, json!({"type":"text_delta","text":"Meanwhile "})),
            (2, json(&city[..9])),
            (0, json(&PATCH[5..])),
            (1, json!({"type":"text_delta","text":"🌊"})),
            (2, json(&city[9..])),
        ];
        for (index, delta) in deltas {
            events.push(json!({"type":"content_block_delta","index":index,"delta":delta}));
        }
        for index in [2, 0, 1] {
            events.push(json!({"type":"content_block_stop","index":index}));
        }
        events.extend(terminal_events(MESSAGES, &sent));
        wires.push((MESSAGES, stop, sse(&events, Spelling::Named)));
    }
    for (upstream, stop, wire) in wires {
        let context = format!("{upstream:?} {stop:?}");
        let (run, collected) = deliver(pair(RESPONSES, upstream), &wire, &context);
        assert_eq!(run.error, None, "{context}");
        let seen = read_stream(RESPONSES, run.out.as_bytes());
        assert_eq!(
            (seen.parts.as_slice(), seen.stop),
            (parts.as_slice(), stop),
            "{context}"
        );
        let seen = read_whole(RESPONSES, &collected.unwrap());
        assert_eq!(
            (seen.parts.as_slice(), seen.stop),
            (parts.as_slice(), stop),
            "{context}"
        );
    }
}

/// Which events of a reasoning item carry its text.
#[derive(Clone, Copy, Debug)]
struct Repeats {
    /// The end of the text. The last delta is missing before it.
    text_done: bool,
    /// The finished item, here and in the last event.
    item: bool,
}

/// Reasoning before an answer, with events named `response.{kind}.*`.
fn reasoned(kind: &str, repeats: Repeats, stop: Stop) -> Vec<Value> {
    let event = |step: &str, field: &str, text: &str| {
        json!({"type":format!("response.{kind}.{step}"),"output_index":0,"item_id":"i0",
            "content_index":0,field:text})
    };
    let mut item = json!({"type":"reasoning","id":"i0","summary":[]});
    let sent = reply([thought(""), text("Low.")], stop);
    let mut events = events(RESPONSES, &sent, Shape::Deltas(2));
    let at = 1 + events
        .iter()
        .position(|event| event["type"] == "response.output_item.added")
        .unwrap();
    events[at - 1]["item"] = item.clone();
    let mut texts = vec![
        event("delta", "delta", "Look at "),
        event("delta", "delta", "the "),
    ];
    if repeats.text_done {
        texts.push(event("done", "text", "Look at the tide."));
    } else {
        texts.push(event("delta", "delta", "tide."));
    }
    if repeats.item {
        item["content"] = json!([{"type":"reasoning_text","text":"Look at the tide."}]);
    }
    item["encrypted_content"] = OPAQUE.into();
    events[at]["item"] = item.clone();
    let last = events.len() - 1;
    events[last]["response"]["output"][0] = item;
    events.splice(at..at, texts);
    events
}

/// Some providers shorten `response.reasoning_text.*` to `response.reasoning.*`.
#[test]
fn the_short_name_of_reasoning_events_means_the_same() {
    let kinds = ["reasoning_text", "reasoning"];
    let parts = [thought("Look at the tide."), text("Low.")];
    let all = [true, false].map(|text_done| [true, false].map(|item| Repeats { text_done, item }));
    for repeats in all.into_iter().flatten() {
        for spelling in SPELLINGS {
            let route = pair(MESSAGES, RESPONSES);
            let [long, short] = kinds.map(|kind| {
                let events = reasoned(kind, repeats, Stop::End);
                let wire = sse(&events, spelling);
                let run = convert_all_widths(route, &wire, kind);
                (run, bridges::collect_ample(route, &wire))
            });
            assert_eq!(short, long, "{repeats:?} {spelling:?}");
            let (run, body) = short;
            assert!(run.outcome.succeeded());
            assert_eq!(read_stream(MESSAGES, run.out.as_bytes()).parts, parts);
            assert_eq!(read_whole(MESSAGES, &body).parts, parts);
            assert_eq!(run.out.matches(OPAQUE).count(), 1);
            assert_eq!(body["content"][0]["signature"], OPAQUE);
        }

        // The text arrives with its own events, not with the finished item.
        let mut live = reasoned("reasoning", repeats, Stop::End);
        let done = |event: &Value| event["type"] == "response.output_item.done";
        live.truncate(live.iter().position(done).unwrap());
        for client in [CHAT, MESSAGES, GEMINI] {
            let wire = sse(&live, Spelling::Plain);
            let run = convert(handler(pair(client, RESPONSES)), &wire, usize::MAX);
            let texts = ["Look at ", "the ", "tide."].map(|text| run.out.matches(text).count());
            assert_eq!(texts, [1, 1, 1], "{client:?} {}", run.out);
        }

        // The client's own format is not rewritten.
        let native = pair(RESPONSES, RESPONSES);
        let wire = sse(&reasoned("reasoning", repeats, Stop::End), Spelling::Plain);
        let run = convert_all_widths(native, &wire, "native");
        assert_native(RESPONSES, &run.out, &wire);
    }
}

/// A collected native reply is built from the events if the last one leaves
/// the output empty. An unfinished item keeps the text that arrived.
#[test]
fn a_collected_reply_keeps_reasoning_with_the_short_name() {
    let native = pair(RESPONSES, RESPONSES);
    let repeats = Repeats {
        text_done: false,
        item: true,
    };
    let [long, short] = ["reasoning_text", "reasoning"].map(|kind| {
        let mut events = reasoned(kind, repeats, Stop::Length);
        let mut last = events.pop().unwrap();
        last["response"]["output"] = json!([]);
        let done = |event: &Value| event["type"] == "response.output_item.done";
        events.truncate(events.iter().position(done).unwrap());
        events.push(last);
        bridges::collect_ample(native, &sse(&events, Spelling::Plain))
    });
    assert_eq!(short, long);
    let content = json!([{"type":"reasoning_text","text":"Look at the tide."}]);
    assert_eq!(short["output"][0]["content"], content);
    assert_eq!(short["output"][0]["status"], "incomplete");
}

/// The short name is only known with text. Another value is no text, and the
/// limits of the usual name hold.
#[test]
fn the_short_name_brings_no_new_shapes_or_limits() {
    let repeats = Repeats {
        text_done: true,
        item: false,
    };
    let mut events = reasoned("reasoning", repeats, Stop::End);
    let first = |event: &Value| event["type"] == "response.reasoning.delta";
    let at = events.iter().position(first).unwrap();
    events[at]["delta"] = json!({"text":"Look at "});
    events.remove(at + 1);
    let wire = sse(&events, Spelling::Plain);
    let run = convert_all_widths(pair(MESSAGES, RESPONSES), &wire, "an object");
    let parts = [thought("Look at the tide."), text("Low.")];
    assert_eq!(read_stream(MESSAGES, run.out.as_bytes()).parts, parts);
    // The same in a native reply that is built from its events.
    let mut open = events.clone();
    let mut last = open.pop().unwrap();
    open.truncate(at + 1);
    last["type"] = "response.incomplete".into();
    last["response"]["status"] = "incomplete".into();
    last["response"]["output"] = json!([]);
    open.push(last);
    let wire = sse(&open, Spelling::Plain);
    let body = bridges::collect_ample(pair(RESPONSES, RESPONSES), &wire);
    assert_eq!(body["output"][0]["type"], "reasoning");
    assert_eq!(body["output"][0].get("content"), None);

    let long_text = "tide ".repeat(1 << 16);
    let [long, short] = ["reasoning_text", "reasoning"].map(|kind| {
        let mut events = reasoned(kind, repeats, Stop::End);
        let mut piece = events[at].clone();
        piece["delta"] = long_text.as_str().into();
        let pieces = std::iter::repeat_n(piece, 14);
        events.splice(at..at, pieces);
        let wire = sse(&events, Spelling::Plain);
        convert(handler(pair(CHAT, RESPONSES)), &wire, usize::MAX)
    });
    assert!(long.error.is_some() && !long.outcome.succeeded());
    assert_eq!(short, long);
}
