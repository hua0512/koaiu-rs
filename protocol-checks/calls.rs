//! Which call an event of a Responses stream or an entry of a Chat stream
//! belongs to, what its copies can add to it and when it is complete.
//!
//! Every stream here goes through all ways of conversion, which must agree.
use super::{bridges::collect_each_width, *};

const IDS: [&str; 2] = ["i_low", "i_high"];
const CALL_IDS: [&str; 2] = ["c_low", "c_high"];
const NAMES: [&str; 2] = ["low", "high"];
const TEXTS: [&str; 2] = [r#"{"tide":"11"}"#, r#"{"tide":"77"}"#];

/// Two tools of one kind.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Function,
    Custom,
}
use Kind::{Custom, Function};

impl Kind {
    fn item_type(self) -> &'static str {
        match self {
            Function => "function_call",
            Custom => "custom_tool_call",
        }
    }

    /// The field of an item that has the text of its call.
    fn field(self) -> &'static str {
        match self {
            Function => "arguments",
            Custom => "input",
        }
    }

    fn event(self, step: &str) -> String {
        match self {
            Function => format!("response.function_call_arguments.{step}"),
            Custom => format!("response.custom_tool_call_input.{step}"),
        }
    }

    /// The reply handler for a request with both tools.
    fn handler(self, pair: DialectPair) -> ResponseTranslator {
        let tools = NAMES.map(|name| match (self, pair.client) {
            (Function, CHAT) => json!({"type":"function","function":{"name":name}}),
            (Custom, CHAT) => json!({"type":"custom","custom":{"name":name}}),
            // Messages has no free-form tools.
            (_, MESSAGES) => json!({"name":name,"input_schema":{"type":"object"}}),
            (Function, _) => json!({"type":"function","name":name,"parameters":{"type":"object"}}),
            (Custom, _) => json!({"type":"custom","name":name}),
        });
        let mut body = json!({"model":"weather","tools":tools});
        match pair.client {
            RESPONSES => body["input"] = "hi".into(),
            _ => body["messages"] = json!([{"role":"user","content":"hi"}]),
        }
        if pair.client == MESSAGES {
            body["max_tokens"] = 64.into();
        }
        let body = Bytes::from(body.to_string());
        let (_, handler) = pair.request(&body).unwrap().into_parts();
        handler.with_options(koaiu_dialect::ResponseOptions::default().with_created_at(1))
    }

    /// The arguments of a function that carries the text of a call. A client
    /// can never run those of an unfinished one, also if the text looks whole
    /// or is empty.
    fn carried(self, text: &str, is_whole: bool) -> String {
        if self == Function {
            let text = match text {
                text if is_whole || !text.is_empty() && wire::is_cut_off(text) => text,
                "" => "{",
                text => text.strip_suffix('}').unwrap(),
            };
            return text.to_owned();
        }
        let whole = json!({ "input": text }).to_string();
        let end = if is_whole { "" } else { "\"}" };
        whole.strip_suffix(end).unwrap().to_owned()
    }
}

/// A call item with one of the two identities.
fn item(kind: Kind, place: usize, text: &str) -> Value {
    let mut item = json!({"type":kind.item_type(),"id":IDS[place],
        "call_id":CALL_IDS[place],"name":NAMES[place]});
    item[kind.field()] = text.into();
    item
}

fn with(mut value: Value, field: &str, new: impl Into<Value>) -> Value {
    value[field] = new.into();
    value
}

fn added(index: usize, item: &Value) -> Value {
    json!({"type":"response.output_item.added","output_index":index,"item":item})
}

fn done(index: usize, item: &Value) -> Value {
    json!({"type":"response.output_item.done","output_index":index,"item":item})
}

/// Name the item of an event by its index, its ID, both or not at all.
fn at(mut event: Value, index: Option<usize>, id: Option<&str>) -> Value {
    if let Some(index) = index {
        event["output_index"] = index.into();
    }
    if let Some(id) = id {
        event["item_id"] = id.into();
    }
    event
}

fn delta(kind: Kind, index: Option<usize>, id: Option<&str>, piece: &str) -> Value {
    at(json!({"type":kind.event("delta"),"delta":piece}), index, id)
}

fn text_done(kind: Kind, index: Option<usize>, id: Option<&str>, text: &str) -> Value {
    at(
        with(json!({"type":kind.event("done")}), kind.field(), text),
        index,
        id,
    )
}

fn last(status: &str, output: &[Value]) -> Value {
    let mut response = json!({"id":"r1","object":"response","created_at":1,"model":"weather",
        "status":status,"output":output});
    if status == "incomplete" {
        response["incomplete_details"] = json!({"reason":"max_output_tokens"});
    }
    json!({"type":format!("response.{status}"),"response":response})
}

fn completed() -> Value {
    last("completed", &[])
}

/// The call ID and the arguments of each call that a client got.
type Calls = Vec<(String, String)>;

fn chat_calls(out: &str) -> Calls {
    let mut calls = Calls::new();
    for event in payloads(out.as_bytes()) {
        let entries = event["choices"][0]["delta"]["tool_calls"].as_array();
        for entry in entries.into_iter().flatten() {
            let index = usize::try_from(entry["index"].as_u64().unwrap()).unwrap();
            if let Some(id) = entry["id"].as_str() {
                assert_eq!(index, calls.len(), "each call opens once");
                calls.push((id.to_owned(), String::new()));
            }
            let piece = entry["function"]["arguments"].as_str().unwrap_or_default();
            calls[index].1.push_str(piece);
        }
    }
    calls
}

fn whole_chat_calls(body: &Value) -> Calls {
    let calls = body["choices"][0]["message"]["tool_calls"].as_array();
    let calls = calls.into_iter().flatten();
    let text = |value: &Value| value.as_str().unwrap().to_owned();
    calls
        .map(|call| (text(&call["id"]), text(&call["function"]["arguments"])))
        .collect()
}

/// Convert the events of a Responses upstream for a Chat client. `Err` has
/// what the client already got when the stream failed.
fn chat_reply(kind: Kind, events: &[Value]) -> Result<Calls, Calls> {
    let context = format!("{kind:?} {events:#?}");
    let mut all = body_events(RESPONSES, &reply([], Stop::End), Shape::Eager);
    all.extend_from_slice(events);
    let wire = sse(&all, Spelling::Plain);
    let route = |client| DialectPair {
        client,
        upstream: RESPONSES,
    };
    let chat = || kind.handler(route(CHAT));
    let native = || kind.handler(route(RESPONSES));

    let run = convert_each_width(chat, &wire, &context);
    let calls = chat_calls(&run.out);
    let collected = collect_each_width(chat, &wire);
    assert_eq!(collected.is_some(), run.error.is_none(), "{context}");
    // The client's own format passes through, but a whole reply is built.
    let passed = convert_each_width(native, &wire, &context);
    assert_native(RESPONSES, &passed.out, &wire);
    let whole = collect_each_width(native, &wire);
    assert_eq!(whole.is_some(), run.error.is_none(), "{context}");

    let seen = read_stream(CHAT, run.out.as_bytes());
    let (Some(collected), Some(whole)) = (collected, whole) else {
        assert!(!run.outcome.succeeded(), "{context}");
        assert_eq!(seen.stop, Stop::Failed, "{context}");
        return Err(calls);
    };
    assert_ne!(seen.stop, Stop::Failed, "{context}");
    let items = whole["output"].as_array().unwrap().iter();
    let mut live = calls.clone();
    let items = items.filter_map(|item| {
        let text = item[kind.field()].as_str().unwrap_or_default();
        let is_whole = match item["status"].as_str() {
            Some("completed") => true,
            Some("incomplete") => false,
            // Without a status, the arguments of a function show their end.
            None if kind == Function && !wire::is_cut_off(text) => true,
            _ => whole["status"] == "completed",
        };
        let call_id = item["call_id"].as_str().unwrap();
        let is_misleading = text.is_empty() || !wire::is_cut_off(text);
        let text = kind.carried(text, is_whole);
        // Chat cannot say that this call is unfinished. What a live client
        // already has stays there, but no whole reply shows it.
        if kind == Function && !is_whole && is_misleading {
            live.retain(|(id, shown)| id != call_id || !text.starts_with(shown));
            return None;
        }
        // Chat has no complete call without arguments.
        let text = if text.is_empty() && is_whole {
            "{}"
        } else {
            &text
        };
        Some((call_id.to_owned(), text.to_owned()))
    });
    let expected: Calls = items.collect();
    assert_eq!(live, expected, "{context}");
    // The collected reply means the same when it is converted as a whole.
    let body = Bytes::from(whole.to_string());
    let synthetic = chat().sse_from_json(&body, 1 << 20).unwrap();
    assert_eq!(read_stream(CHAT, &synthetic).stop, seen.stop, "{context}");
    let synthetic = String::from_utf8(synthetic.to_vec()).unwrap();
    assert_eq!(chat_calls(&synthetic), expected, "{context}");
    let body = serde_json::from_slice(&chat().json(body).unwrap()).unwrap();
    for body in [body, collected] {
        assert_eq!(whole_chat_calls(&body), expected, "{context}");
        assert_eq!(read_whole(CHAT, &body).stop, seen.stop, "{context}");
    }
    Ok(calls)
}

fn calls(texts: &[(usize, String)]) -> Calls {
    let calls = texts.iter();
    calls
        .map(|(place, text)| (CALL_IDS[*place].to_owned(), text.clone()))
        .collect()
}

/// Both calls with all of their text.
fn both(kind: Kind) -> Calls {
    calls(&[0, 1].map(|place| (place, kind.carried(TEXTS[place], true))))
}

/// The start of two calls at the same time.
fn open(kind: Kind) -> Vec<Value> {
    [0, 1]
        .map(|place| added(place, &item(kind, place, "")))
        .to_vec()
}

/// An event names its call by the index, by the item ID or by both. A client
/// can run what it gets, so nothing of a contradiction may reach it, and what
/// came before stays as it is.
#[test]
fn an_event_that_contradicts_its_call_never_reaches_the_client() {
    for (kind, other) in [(Function, Custom), (Custom, Function)] {
        let [low, high] = [0, 1].map(|place| item(kind, place, TEXTS[place]));
        let (start, rest) = TEXTS[0].split_at(10);
        let conflicts = [
            // The index of one call with the ID of the other or of none.
            delta(kind, Some(0), Some(IDS[1]), rest),
            delta(kind, Some(1), Some(IDS[0]), rest),
            delta(kind, Some(0), Some("i_new"), rest),
            text_done(kind, Some(0), Some(IDS[1]), TEXTS[0]),
            text_done(kind, Some(0), Some("i_new"), TEXTS[0]),
            done(0, &high),
            done(1, &low),
            // No index and no ID, while two calls are open.
            delta(kind, None, None, rest),
            text_done(kind, None, None, TEXTS[0]),
            // A changed identity in a later copy.
            done(0, &with(low.clone(), "id", "i_new")),
            done(0, &with(low.clone(), "call_id", CALL_IDS[1])),
            done(0, &with(low.clone(), "call_id", "c_new")),
            done(0, &with(low.clone(), "name", NAMES[1])),
            done(0, &item(other, 0, TEXTS[0])),
            added(0, &with(low.clone(), "id", "i_new")),
            added(0, &with(low.clone(), "call_id", "c_new")),
            added(0, &with(low.clone(), "name", NAMES[1])),
            added(0, &high),
            // One ID in another place.
            added(2, &with(low.clone(), "call_id", "c_new")),
            added(2, &low),
            delta(kind, Some(2), Some(IDS[0]), rest),
            // The events of the other kind of call.
            delta(other, Some(0), Some(IDS[0]), rest),
            text_done(other, Some(0), Some(IDS[0]), TEXTS[0]),
            // The output of the last event.
            last(
                "completed",
                &[with(low.clone(), "id", IDS[1]), high.clone()],
            ),
            last(
                "completed",
                &[with(low.clone(), "call_id", "c_new"), high.clone()],
            ),
            last(
                "completed",
                &[with(low.clone(), "name", NAMES[1]), high.clone()],
            ),
            last(
                "incomplete",
                &[with(low.clone(), "id", "i_new"), high.clone()],
            ),
            // Another text.
            text_done(kind, Some(0), Some(IDS[0]), TEXTS[1]),
            done(0, &with(low.clone(), kind.field(), TEXTS[1])),
            last(
                "completed",
                &[with(low.clone(), kind.field(), TEXTS[1]), high.clone()],
            ),
        ];
        for conflict in conflicts {
            let mut events = open(kind);
            events.push(delta(kind, Some(0), Some(IDS[0]), start));
            events.push(conflict);
            // A stream that goes on as if nothing happened is not trusted.
            events.push(delta(kind, Some(0), Some(IDS[0]), rest));
            events.push(done(0, &low));
            events.push(done(1, &high));
            events.push(completed());
            // Free-form input arrives when it is whole.
            let shown = if kind == Function { start } else { "" };
            let expected = calls(&[(0, shown.to_owned()), (1, String::new())]);
            assert_eq!(chat_reply(kind, &events), Err(expected), "{events:#?}");
        }
    }
}

/// Providers repeat the event that opens an item. It opens no other call and
/// takes nothing back.
#[test]
fn a_repeated_start_is_the_same_call() {
    for kind in [Function, Custom] {
        let (start, rest) = TEXTS[0].split_at(8);
        let events = [
            added(1, &item(kind, 1, "")),
            delta(kind, Some(0), Some(IDS[0]), start),
            delta(kind, Some(0), Some(IDS[0]), rest),
            text_done(kind, Some(0), Some(IDS[0]), TEXTS[0]),
            done(0, &item(kind, 0, TEXTS[0])),
            done(1, &item(kind, 1, TEXTS[1])),
            completed(),
        ];
        // A start can also leave out what is known.
        let mut bare = added(0, &item(kind, 0, ""));
        for field in ["call_id", "name"] {
            bare["item"][field] = "".into();
        }
        let alone = [
            added(0, &item(kind, 0, "")),
            bare,
            delta(kind, Some(0), None, TEXTS[0]),
            completed(),
        ];
        let first = both(kind)[..1].to_vec();
        assert_eq!(chat_reply(kind, &alone), Ok(first));
        for at in 0..events.len() {
            for (text, index) in [("", Some(0)), ("", None), ("{}", Some(0))] {
                if (kind, text) == (Custom, "{}") {
                    continue;
                }
                let mut again = added(0, &item(kind, 0, text));
                if index.is_none() {
                    again["output_index"] = Value::Null;
                }
                let mut events = events.to_vec();
                events.splice(at..at, [again.clone(), again]);
                events.insert(0, added(0, &item(kind, 0, "")));
                assert_eq!(chat_reply(kind, &events), Ok(both(kind)), "{at} {text}");
            }
        }
    }
}

/// A start that is repeated after the end neither sends the text again nor
/// says anything about the end.
#[test]
fn a_start_after_the_end_adds_nothing() {
    for kind in [Function, Custom] {
        let start = added(0, &item(kind, 0, ""));
        let whole = calls(&[(0, kind.carried(TEXTS[0], true))]);
        let ends = [
            done(0, &item(kind, 0, TEXTS[0])),
            text_done(kind, Some(0), None, TEXTS[0]),
        ];
        for end in ends {
            let events = [start.clone(), end, start.clone(), completed()];
            assert_eq!(chat_reply(kind, &events), Ok(whole.clone()));
        }

        let broken = item(kind, 0, "");
        for (status, reply) in [("in_progress", "completed"), ("completed", "incomplete")] {
            let events = [
                done(0, &with(broken.clone(), "status", "incomplete")),
                done(0, &broken),
                added(0, &with(broken.clone(), "status", status)),
                last(reply, &[]),
            ];
            let open = calls(&[(0, kind.carried("", false))]);
            assert_eq!(chat_reply(kind, &events), Ok(open), "{status}");
        }
    }
}

/// Adjacent deltas can be equal, and each one of them counts.
#[test]
fn equal_deltas_are_all_part_of_the_text() {
    for kind in [Function, Custom] {
        for (index, id) in [
            (Some(0), Some(IDS[0])),
            (Some(0), None),
            (None, Some(IDS[0])),
        ] {
            let pieces = [r#"{"tide":""#, "1", "1", "1", "1", r#""}"#];
            let mut events = vec![added(0, &item(kind, 0, ""))];
            events.extend(pieces.map(|piece| delta(kind, index, id, piece)));
            events.push(completed());
            let text = kind.carried(&pieces.concat(), true);
            assert_eq!(chat_reply(kind, &events), Ok(calls(&[(0, text)])));
        }
    }
}

/// Any one name of a call is enough. Without a name, an event can only mean
/// the one call that is open.
#[test]
fn a_delta_needs_no_more_than_one_clear_name() {
    for kind in [Function, Custom] {
        for (by_index, by_id) in [(true, true), (true, false), (false, true)] {
            for order in [[0, 1], [1, 0]] {
                let mut events = open(kind);
                let halves = TEXTS.map(|text| text.split_at(9));
                for half in [halves.map(|half| half.0), halves.map(|half| half.1)] {
                    for place in order {
                        let index = by_index.then_some(place);
                        let id = by_id.then_some(IDS[place]);
                        events.push(delta(kind, index, id, half[place]));
                    }
                }
                events.push(completed());
                assert_eq!(chat_reply(kind, &events), Ok(both(kind)), "{order:?}");
            }
        }
        // An unknown ID does not mean the only open call, which has its own.
        let events = [
            added(0, &item(kind, 0, "")),
            delta(kind, None, Some("i_new"), TEXTS[0]),
            completed(),
        ];
        let empty = calls(&[(0, String::new())]);
        assert_eq!(chat_reply(kind, &events), Err(empty), "{kind:?}");
        let mut one_by_one = Vec::new();
        for place in [0, 1] {
            let (start, rest) = TEXTS[place].split_at(5);
            one_by_one.push(added(place, &item(kind, place, "")));
            one_by_one.push(delta(kind, None, None, start));
            one_by_one.push(delta(kind, None, None, rest));
            one_by_one.push(done(place, &item(kind, place, "")));
        }
        one_by_one.push(completed());
        assert_eq!(chat_reply(kind, &one_by_one), Ok(both(kind)));
        // The next call is the only one that is still open.
        let mut events = open(kind);
        events.push(done(1, &item(kind, 1, TEXTS[1])));
        events.push(delta(kind, None, None, TEXTS[0]));
        events.push(completed());
        assert_eq!(chat_reply(kind, &events), Ok(both(kind)));
        // Afterwards there is none.
        for index in [None, Some(0), Some(1)] {
            let mut events = events.clone();
            events.insert(4, done(0, &item(kind, 0, "")));
            events.insert(5, delta(kind, index, None, "x"));
            assert_eq!(chat_reply(kind, &events), Err(both(kind)), "{index:?}");
        }
    }
}

/// The places of a stream that can have the text of a call.
const PLACES: [&str; 5] = ["added", "delta", "text done", "item done", "last"];

/// A provider can leave the text of a call out in any place, or the whole
/// event. One copy is enough, and more of them add nothing.
#[test]
fn one_copy_of_a_call_is_enough() {
    for kind in [Function, Custom] {
        for copies in 1..1_u32 << PLACES.len() {
            for is_left_out in [false, true] {
                let has = PLACES.map(|place| {
                    let at = PLACES.iter().position(|other| *other == place).unwrap();
                    copies & (1 << at) != 0
                });
                let [in_added, in_delta, in_text, in_item, in_last] = has;
                let text = |has: bool| if has { TEXTS[0] } else { "" };
                let item = |has: bool| item(kind, 0, text(has));
                let mut events = vec![
                    (in_added, added(0, &item(in_added))),
                    (in_delta, delta(kind, Some(0), Some(IDS[0]), text(in_delta))),
                    (
                        in_text,
                        text_done(kind, Some(0), Some(IDS[0]), text(in_text)),
                    ),
                    (in_item, done(0, &item(in_item))),
                ];
                events.retain(|(has, _)| *has || !is_left_out);
                let mut events: Vec<_> = events.into_iter().map(|(_, event)| event).collect();
                let output = [item(in_last)];
                let output = if in_last || !is_left_out {
                    &output[..]
                } else {
                    &[]
                };
                events.push(last("completed", output));

                let whole = calls(&[(0, kind.carried(TEXTS[0], true))]);
                let expected = if is_left_out && !(in_added || in_item || in_last) {
                    // Arguments without a call have no name to run.
                    Err(Calls::new())
                } else if kind == Custom && in_added && in_delta && !(in_text || in_item || in_last)
                {
                    // Nothing shows whether the input was sent once or twice.
                    Err(calls(&[(0, String::new())]))
                } else {
                    Ok(whole)
                };
                let context = format!("{copies:05b} {is_left_out}");
                assert_eq!(chat_reply(kind, &events), expected, "{context}");
            }
        }
    }
}

/// The deltas can go on after the text that a call starts with or repeat it.
#[test]
fn deltas_repeat_or_continue_the_text_a_call_starts_with() {
    let run = |kind: Kind, start: &str, pieces: &[&str], copy: Option<&str>, end: &str| {
        let mut events = vec![added(0, &item(kind, 0, start))];
        let deltas = pieces.iter();
        events.extend(deltas.map(|piece| delta(kind, Some(0), Some(IDS[0]), piece)));
        events.extend(copy.map(|text| done(0, &item(kind, 0, text))));
        events.push(last(end, &[]));
        let calls = chat_reply(kind, &events).ok()?;
        let [(_, text)] = <[_; 1]>::try_from(calls).unwrap();
        Some(text)
    };
    let full = r#"{"tide":"11"}"#;
    for (start, pieces) in [
        (&full[..9], &[&full[9..]][..]),
        (&full[..9], &["1", "1", r#""}"#]),
        (&full[..9], &[full]),
        (&full[..9], &["{", &full[1..]]),
        (&full[..9], &[&full[..9], &full[9..]]),
        (full, &[]),
        (full, &[full]),
        (full, &["{", &full[1..]]),
        ("{}", &[full]),
        ("{", &[&full[1..]]),
    ] {
        for copy in [None, Some(""), Some(full)] {
            let context = format!("{start} {pieces:?} {copy:?}");
            let seen = run(Function, start, pieces, copy, "completed");
            assert_eq!(seen.as_deref(), Some(full), "{context}");
        }
    }
    // The start is evidence like any other text.
    for kind in [Function, Custom] {
        for copy in ["{", r#"{"tide":"7"}"#] {
            let seen = run(kind, &full[..10], &[], Some(copy), "completed");
            assert_eq!(seen, None, "{kind:?} {copy}");
        }
    }
    // A reply that was cut short keeps what is certain.
    let seen = run(Function, &full[..9], &["{"], None, "incomplete");
    assert_eq!(seen.as_deref(), Some(&full[..9]));

    let whole = |text: &str| Some(Custom.carried(text, true));
    // The text shows that it goes on.
    for copy in [None, Some(""), Some("ebb low")] {
        let seen = run(Custom, "ebb ", &["low"], copy, "completed");
        assert_eq!(seen, whole("ebb low"), "{copy:?}");
    }
    // Either reading is possible here, so a copy has to decide.
    for (copy, expected) in [("ebb ebb ", "ebb ebb "), ("ebb ", "ebb ")] {
        let seen = run(Custom, "ebb ", &["eb", "b "], Some(copy), "completed");
        assert_eq!(seen, whole(expected));
    }
    for copy in [None, Some("")] {
        assert_eq!(run(Custom, "ebb ", &["ebb "], copy, "completed"), None);
        assert_eq!(run(Custom, "ebb ", &["ebb"], copy, "completed"), None);
    }
    let seen = run(Custom, "ebb ", &["ebb "], None, "incomplete");
    assert_eq!(seen, Some(Custom.carried("ebb ", false)));
}

/// What ended cannot change any more. An empty copy only holds its place.
#[test]
fn a_finished_call_takes_no_other_text() {
    for kind in [Function, Custom] {
        let [low, high] = [0, 1].map(|place| item(kind, place, TEXTS[place]));
        let longer = format!("{} ", TEXTS[0]);
        let changed = with(low.clone(), kind.field(), longer.as_str());
        let empty = item(kind, 0, "");
        let start = [done(0, &low), done(1, &high)];
        for late in [
            delta(kind, Some(0), Some(IDS[0]), " "),
            delta(kind, None, Some(IDS[0]), TEXTS[0]),
            text_done(kind, Some(0), Some(IDS[0]), &longer),
            done(0, &changed),
            done(0, &with(low.clone(), "name", NAMES[1])),
            last("completed", &[changed.clone(), high.clone()]),
            last("incomplete", &[changed.clone(), high.clone()]),
        ] {
            let events = [&start[..], &[late, completed()]].concat();
            assert_eq!(chat_reply(kind, &events), Err(both(kind)), "{events:#?}");
        }
        // The text can end before its item does.
        let start = [added(0, &empty), text_done(kind, Some(0), None, TEXTS[0])];
        let whole = calls(&[(0, kind.carried(TEXTS[0], true))]);
        for late in [
            delta(kind, Some(0), Some(IDS[0]), " "),
            text_done(kind, Some(0), Some(IDS[0]), &longer),
            added(0, &with(low.clone(), kind.field(), TEXTS[1])),
            done(0, &changed),
        ] {
            let events = [&start[..], &[late, completed()]].concat();
            assert_eq!(chat_reply(kind, &events), Err(whole.clone()), "{events:#?}");
        }
        let start = [done(0, &low), done(1, &high)];
        for late in [
            delta(kind, Some(0), Some(IDS[0]), ""),
            text_done(kind, Some(0), Some(IDS[0]), ""),
            text_done(kind, Some(0), Some(IDS[0]), TEXTS[0]),
            done(0, &empty),
            done(0, &low),
            last("completed", &[empty.clone(), high.clone()]),
            last("completed", std::slice::from_ref(&low)),
            last("incomplete", &[with(empty.clone(), "status", "incomplete")]),
        ] {
            let mut events = [&start[..], &[late]].concat();
            if events[2].get("response").is_none() {
                events.push(completed());
            }
            assert_eq!(chat_reply(kind, &events), Ok(both(kind)), "{events:#?}");
        }
    }
}

/// An unfinished item can be done before the last event shows more of it. No
/// delta goes on with it.
#[test]
fn the_last_copy_can_have_more_of_an_unfinished_item() {
    let part = |kind, len: usize| with(item(kind, 0, &TEXTS[0][..len]), "status", "incomplete");
    for kind in [Function, Custom] {
        let start = [
            added(0, &item(kind, 0, "")),
            delta(kind, Some(0), Some(IDS[0]), &TEXTS[0][..4]),
            done(0, &part(kind, 6)),
        ];
        let run = |rest: &[Value]| chat_reply(kind, &[&start[..], rest].concat());
        let shown = |len: usize| calls(&[(0, kind.carried(&TEXTS[0][..len], false))]);
        assert_eq!(run(&[last("incomplete", &[])]), Ok(shown(6)));
        for len in [0, 6, 9] {
            let seen = run(&[last("incomplete", &[part(kind, len)])]);
            assert_eq!(seen, Ok(shown(len.max(6))), "{len}");
        }
        let whole = with(item(kind, 0, TEXTS[0]), "status", "completed");
        let expected = calls(&[(0, kind.carried(TEXTS[0], true))]);
        assert_eq!(run(&[last("incomplete", &[whole])]), Ok(expected));

        let prefix = if kind == Function { &TEXTS[0][..6] } else { "" };
        for late in [
            delta(kind, Some(0), Some(IDS[0]), &TEXTS[0][6..]),
            delta(kind, None, None, &TEXTS[0][6..]),
            last("incomplete", &[part(kind, 4)]),
        ] {
            let seen = run(&[late, completed()]);
            assert_eq!(seen, Err(calls(&[(0, prefix.to_owned())])));
        }
    }
}

/// An item that is done can still be in progress. Then the end of the reply
/// decides, even if the arguments of a function look complete.
#[test]
fn an_item_in_progress_is_only_complete_with_its_reply() {
    let start = &TEXTS[0][..9];
    for kind in [Function, Custom] {
        for text in [start, TEXTS[0]] {
            let item = with(item(kind, 0, text), "status", "in_progress");
            let events = |end| [done(0, &item), last(end, &[])];
            let seen = chat_reply(kind, &events("incomplete"));
            let expected = calls(&[(0, kind.carried(text, false))]);
            assert_eq!(seen, Ok(expected), "{text}");
        }
        let item = with(item(kind, 0, TEXTS[0]), "status", "in_progress");
        let seen = chat_reply(kind, &[done(0, &item), completed()]);
        assert_eq!(seen, Ok(calls(&[(0, kind.carried(TEXTS[0], true))])));
    }
    let item = with(item(Function, 0, start), "status", "in_progress");
    let seen = chat_reply(Function, &[done(0, &item), completed()]);
    // Nothing is repaired either.
    assert_eq!(seen, Ok(calls(&[(0, start.to_owned())])));
}

/// Neither the status nor the empty object of a start says how the call ends.
/// A done event does, and no later status takes it back.
#[test]
fn only_an_end_is_evidence_of_how_a_call_ended() {
    for kind in [Function, Custom] {
        let copy = |text: &str| item(kind, 0, text);
        let cut = |text: &str| with(copy(text), "status", "incomplete");
        let start = added(0, &cut(""));
        let text = delta(kind, Some(0), None, TEXTS[0]);
        let end = text_done(kind, Some(0), None, TEXTS[0]);
        let whole = calls(&[(0, kind.carried(TEXTS[0], true))]);
        for events in [
            vec![start.clone(), text.clone(), completed()],
            vec![start.clone(), end.clone(), last("incomplete", &[])],
            vec![start.clone(), end, last("completed", &[cut(TEXTS[0])])],
        ] {
            assert_eq!(chat_reply(kind, &events), Ok(whole.clone()));
        }
        // Without an end the last status counts, also for whole arguments.
        let events = [start, text, last("completed", &[cut(TEXTS[0])])];
        let expected = calls(&[(0, kind.carried(TEXTS[0], false))]);
        assert_eq!(chat_reply(kind, &events), Ok(expected));
    }
    for place in [json!("{}"), json!({})] {
        let start = added(0, &with(item(Function, 0, ""), "arguments", place));
        for (status, text) in [("completed", "{}"), ("incomplete", "{")] {
            let seen = chat_reply(Function, &[start.clone(), last(status, &[])]);
            assert_eq!(seen, Ok(calls(&[(0, text.to_owned())])), "{status}");
        }
    }
}

/// Arguments that arrive before their item already have its place, its ID and
/// its kind.
#[test]
fn arguments_before_their_item_bind_it() {
    for (kind, other) in [(Function, Custom), (Custom, Function)] {
        let early = delta(kind, Some(0), Some(IDS[0]), TEXTS[0]);
        let low = item(kind, 0, TEXTS[0]);
        let whole = calls(&[(0, kind.carried(TEXTS[0], true))]);
        for rest in [
            vec![added(0, &item(kind, 0, "")), completed()],
            vec![done(0, &low), completed()],
            vec![last("completed", std::slice::from_ref(&low))],
        ] {
            let events = [std::slice::from_ref(&early), &rest].concat();
            assert_eq!(chat_reply(kind, &events), Ok(whole.clone()));
        }
        let changed_id = with(low.clone(), "id", "i_new");
        let changed_kind = item(other, 0, TEXTS[0]);
        let changed_text = item(kind, 0, TEXTS[1]);
        for wrong in [changed_id, changed_kind, changed_text] {
            for rest in [
                vec![done(0, &wrong), completed()],
                vec![last("completed", std::slice::from_ref(&wrong))],
            ] {
                let events = [std::slice::from_ref(&early), &rest].concat();
                let seen = chat_reply(kind, &events).unwrap_err();
                let shown = |(_, text): &(String, String)| text != TEXTS[1];
                assert!(seen.iter().all(shown), "{events:#?}");
            }
        }
    }
}

/// The place and the ID of an item that is no call stay with that item.
#[test]
fn a_call_never_takes_over_another_item() {
    let message = json!({"type":"message","id":IDS[0],"role":"assistant",
        "content":[{"type":"output_text","text":"Low tide."}]});
    let thought = json!({"type":"reasoning","id":IDS[0],
        "summary":[{"type":"summary_text","text":"Check the tide."}]});
    let other = json!({"type":"weather_map","id":IDS[0]});
    let no_type = json!({"id":IDS[0]});
    for kind in [Function, Custom] {
        let call = item(kind, 0, TEXTS[0]);
        for first in [&message, &thought, &other, &no_type] {
            for start in [added(0, first), done(0, first)] {
                for rest in [
                    vec![added(0, &call), completed()],
                    vec![done(0, &call), completed()],
                    vec![last("completed", std::slice::from_ref(&call))],
                ] {
                    let events = [std::slice::from_ref(&start), &rest].concat();
                    let seen = chat_reply(kind, &events);
                    assert_eq!(seen, Err(Calls::new()), "{events:#?}");
                }
            }
        }
    }
}

/// A client can run a call when it ends. So the end comes with the first event
/// that shows a complete call with its text, and not with an earlier one.
#[test]
fn a_call_ends_with_the_event_that_shows_all_of_it() {
    let route = DialectPair {
        client: MESSAGES,
        upstream: RESPONSES,
    };
    let (low, high) = (0, 1);
    for kind in [Function, Custom] {
        let start = &TEXTS[low][..9];
        let copy = |text: &str| item(kind, low, text);
        let progress = |text: &str| with(copy(text), "status", "in_progress");
        let cut = |text: &str| with(copy(text), "status", "incomplete");
        let text = |text: &str| text_done(kind, Some(0), Some(IDS[low]), text);
        let whole = with(copy(TEXTS[low]), "status", "completed");
        let is_function = kind == Function;
        // The events after the start of the call, and which one ends it.
        let cases = [
            (vec![done(0, &copy(TEXTS[low]))], Some(0)),
            (vec![text(TEXTS[low]), done(0, &copy(""))], Some(1)),
            // An event without the text leaves it open.
            (vec![text(""), done(0, &copy(TEXTS[low]))], Some(1)),
            (vec![done(0, &copy("")), text(TEXTS[low])], None),
            (
                vec![done(0, &copy("")), done(0, &copy(TEXTS[low]))],
                Some(1),
            ),
            (vec![done(0, &copy(""))], None),
            // So does one that says that there is more.
            (vec![done(0, &progress(start))], None),
            (
                vec![done(0, &progress(start)), done(0, &copy(TEXTS[low]))],
                Some(1),
            ),
            (vec![done(0, &cut(start))], None),
            (vec![done(0, &progress(TEXTS[low]))], None),
            (vec![done(0, &cut(TEXTS[low]))], None),
            (
                vec![text(start), done(0, &copy(start))],
                (!is_function).then_some(1),
            ),
            (vec![done(0, &cut(start)), done(0, &whole)], Some(1)),
        ];
        for (events, end) in cases {
            let mut all = body_events(RESPONSES, &reply([], Stop::End), Shape::Eager);
            all.push(added(0, &copy("")));
            all.push(added(1, &item(kind, high, "")));
            for (at, event) in events.iter().enumerate() {
                all.push(event.clone());
                // The stream is still open.
                let wire = sse(&all, Spelling::Plain);
                let live = kind.handler(route).chunks().push(wire).bytes;
                let mut ends = payloads(&live);
                ends.retain(|event| event["type"] == "content_block_stop");
                let ends = ends.len();
                let expected = usize::from(end.is_some_and(|end| at >= end));
                assert_eq!(ends, expected, "{kind:?} {at} {events:#?}");
            }
            // Only the complete call has an end if the reply breaks off.
            all.push(last("incomplete", &[]));
            let wire = sse(&all, Spelling::Plain);
            let run = convert_each_width(|| kind.handler(route), &wire, "a cut reply");
            assert_eq!(run.error, None, "{events:#?}");
            assert_eq!(read_stream(MESSAGES, run.out.as_bytes()).stop, Stop::Length);
        }
    }
}

/// A text of an item: the type of the item, its list, the type of the parts in
/// it and the name of their events.
type TextShape = [&'static str; 4];
const SUMMARY: TextShape = [
    "reasoning",
    "summary",
    "summary_text",
    "reasoning_summary_text",
];
const RAW: TextShape = ["reasoning", "content", "reasoning_text", "reasoning_text"];
const ANSWER: TextShape = ["message", "content", "output_text", "output_text"];

fn text_part([_, _, part, _]: TextShape, text: &str) -> Value {
    json!({"type":part,"text":text})
}

fn text_item([kind, list, ..]: TextShape, place: usize, parts: Value) -> Value {
    let mut item = json!({"type":kind,"id":format!("i{place}")});
    if kind == "message" {
        item["role"] = "assistant".into();
    } else {
        item["summary"] = json!([]);
    }
    item[list] = parts;
    item
}

/// An event of a part. `step` is `delta` or `done`.
fn text_event([_, list, _, name]: TextShape, step: &str, part: usize, text: &str) -> Value {
    let mut event = json!({"type":format!("response.{name}.{step}"),"output_index":0,
        "item_id":"i0"});
    let index = if list == "summary" {
        "summary_index"
    } else {
        "content_index"
    };
    event[index] = part.into();
    event[if step == "delta" { "delta" } else { "text" }] = text.into();
    event
}

/// What another client sees of a text.
fn text_seen([kind, ..]: TextShape, shown: &str) -> Part {
    if kind == "message" {
        text(shown)
    } else {
        thought(shown)
    }
}

/// Reasoning and answers follow the same rule as calls: a later copy without
/// text does not take back what was streamed.
#[test]
fn a_finished_item_without_text_keeps_its_deltas() {
    for shape in [SUMMARY, RAW, ANSWER] {
        let list = shape[1];
        let part = |text: &str| json!([text_part(shape, text)]);
        for copy in [
            None,
            Some(json!([])),
            Some(part("")),
            Some(part("Slack water.")),
        ] {
            for is_repeated in [false, true] {
                let mut events = body_events(RESPONSES, &reply([], Stop::End), Shape::Eager);
                events.push(added(0, &text_item(shape, 0, json!([]))));
                events.push(text_event(shape, "delta", 0, "Slack "));
                events.push(text_event(shape, "done", 0, "Slack water."));
                let copied = copy.clone().map(|copy| text_item(shape, 0, copy));
                events.extend(copied.map(|item| done(0, &item)));
                let output = [text_item(shape, 0, copy.clone().unwrap_or(json!([])))];
                let output = if is_repeated { &output[..] } else { &[] };
                events.push(last("completed", output));
                let wire = sse(&events, Spelling::Plain);
                let context = format!("{shape:?} {copy:?} {is_repeated}");
                let native = DialectPair {
                    client: RESPONSES,
                    upstream: RESPONSES,
                };
                let whole = bridges::collect_ample(native, &wire);
                let shown = &whole["output"][0][list];
                assert_eq!(shown[0]["text"], "Slack water.", "{context}");
                assert_eq!(shown.as_array().unwrap().len(), 1, "{context}");
                assert_eq!(whole["output"].as_array().unwrap().len(), 1, "{context}");

                let route = DialectPair {
                    client: MESSAGES,
                    upstream: RESPONSES,
                };
                let run = convert_all_widths(route, &wire, &context);
                let expected = [text_seen(shape, "Slack water.")];
                let seen = read_stream(MESSAGES, run.out.as_bytes());
                assert_eq!(seen.parts, expected, "{context}");
                let body = bridges::collect_ample(route, &wire);
                assert_eq!(read_whole(MESSAGES, &body).parts, expected, "{context}");
            }
        }
    }
}

/// A finished thought can have the streamed text in its other list.
#[test]
fn a_thought_that_moves_to_another_list_is_not_doubled() {
    let route = DialectPair {
        client: RESPONSES,
        upstream: RESPONSES,
    };
    let part = |text: &str| json!([{"type":"summary_text","text":text}]);
    for (summary, is_kept) in [("Slack water.", false), ("Tides.", true)] {
        let item = json!({"type":"reasoning","id":"i0","summary":[]});
        let mut events = body_events(RESPONSES, &reply([], Stop::End), Shape::Eager);
        events.push(added(0, &item));
        events.push(
            json!({"type":"response.reasoning_text.delta","output_index":0,
            "item_id":"i0","content_index":0,"delta":"Slack water."}),
        );
        events.push(done(0, &with(item, "summary", part(summary))));
        events.push(completed());
        let whole = bridges::collect_ample(route, &sse(&events, Spelling::Plain));
        let item = &whole["output"][0];
        assert_eq!(item["summary"], part(summary));
        let content = item["content"][0]["text"].as_str();
        assert_eq!(content, is_kept.then_some("Slack water."), "{item}");
    }
}

/// The text of all deltas that a client got.
fn live_text(out: &str) -> String {
    let events = payloads(out.as_bytes());
    let texts = events.iter().filter_map(|event| {
        let mut texts = [
            "/choices/0/delta/reasoning_content",
            "/choices/0/delta/content",
            "/delta/thinking",
            "/delta/text",
            "/candidates/0/content/parts/0/text",
        ]
        .into_iter()
        .filter_map(|path| event.pointer(path)?.as_str());
        texts.next()
    });
    texts.collect()
}

/// The text that every client gets for the events of an item, and the item in
/// the collected native reply. `Err` has the text before the stream failed.
fn text_reply(
    shape: TextShape,
    events: &[Value],
    output: &[Value],
) -> Result<(String, Value), String> {
    let context = format!("{events:#?} {output:#?}");
    let mut all = body_events(RESPONSES, &reply([], Stop::End), Shape::Eager);
    all.push(added(0, &text_item(shape, 0, json!([]))));
    all.extend_from_slice(events);
    all.push(last("completed", output));
    let wire = sse(&all, Spelling::Plain);
    let route = |client| DialectPair {
        client,
        upstream: RESPONSES,
    };
    let native = convert_all_widths(route(RESPONSES), &wire, &context);
    assert_native(RESPONSES, &native.out, &wire);
    let native = collect_each_width(|| handler(route(RESPONSES)), &wire);
    let texts = [CHAT, MESSAGES, GEMINI].map(|client| {
        let context = format!("{client:?} {context}");
        let run = convert_all_widths(route(client), &wire, &context);
        let text = live_text(&run.out);
        let seen = read_stream(client, run.out.as_bytes());
        let collected = collect_each_width(|| handler(route(client)), &wire);
        assert_eq!(collected.is_some(), native.is_some(), "{context}");
        if let Some(collected) = collected {
            let expected = [text_seen(shape, &text)];
            assert_eq!(seen.parts, expected, "{context}");
            let collected = read_whole(client, &collected);
            assert_eq!(collected.parts, expected, "{context}");
        } else {
            assert_eq!(seen.stop, Stop::Failed, "{context}");
        }
        text
    });
    let [text, ..] = &texts;
    assert!(texts.iter().all(|other| other == text), "{context}");
    let text = text.clone();
    match native {
        Some(body) => Ok((text, body["output"][0].clone())),
        None => Err(text),
    }
}

/// A finished text has all of its deltas and can go on after them. Anything
/// else is a contradiction, wherever the text is repeated.
#[test]
fn a_finished_text_only_adds_to_its_deltas() {
    for shape in [SUMMARY, RAW, ANSWER] {
        let list = shape[1];
        let parts = |texts: &[&str]| -> Value {
            let parts = texts.iter().map(|text| text_part(shape, text));
            parts.collect()
        };
        let first = text_event(shape, "delta", 0, "Slack ");
        // The same text in the event of the part, in the finished item, in the
        // last event and there again after the item ended.
        let copies = |text: &str| {
            let item = text_item(shape, 0, parts(&[text]));
            let same = text_item(shape, 0, parts(&["Slack "]));
            [
                (vec![text_event(shape, "done", 0, text)], vec![]),
                (vec![done(0, &item)], vec![]),
                (vec![], vec![item.clone()]),
                (vec![done(0, &same)], vec![item.clone()]),
                (vec![done(0, &same), done(0, &item)], vec![]),
            ]
        };
        for text in ["High tide.", "Slack", "lack ", "slack water."] {
            for (events, output) in copies(text) {
                let events = [std::slice::from_ref(&first), &events[..]].concat();
                let got = text_reply(shape, &events, &output);
                assert_eq!(got, Err("Slack ".to_owned()), "{events:#?}");
            }
            // A finished item is like deltas for a later copy.
            let [_, _, _, (events, output), _] = copies(text);
            let got = text_reply(shape, &events, &output);
            assert_eq!(got, Err("Slack ".to_owned()), "{events:#?}");
        }
        for (text, expected) in [
            ("", "Slack "),
            ("Slack ", "Slack "),
            ("Slack water.", "Slack water."),
        ] {
            // What follows the end of an item is no part of this.
            for (events, output) in &copies(text)[..3] {
                let events = [std::slice::from_ref(&first), &events[..]].concat();
                let (seen, item) = text_reply(shape, &events, output).unwrap();
                assert_eq!(seen, expected, "{events:#?}");
                let shown = item[list].as_array().unwrap();
                assert_eq!(shown.len(), 1, "{item}");
                assert_eq!(shown[0]["text"], expected, "{item}");
            }
        }

        // The item that opens the text only holds its place.
        let opening = added(0, &text_item(shape, 0, parts(&["..."])));
        let end = done(0, &text_item(shape, 0, parts(&["Slack water."])));
        let (seen, item) = text_reply(shape, &[opening, end], &[]).unwrap();
        assert_eq!(seen, "Slack water.");
        assert_eq!(item[list][0]["text"], "Slack water.");

        // Each part only has to agree with itself.
        let both = [first.clone(), text_event(shape, "delta", 1, "High ")];
        let item = |texts: &[&str]| vec![done(0, &text_item(shape, 0, parts(texts)))];
        for ends in [
            vec![text_event(shape, "done", 1, "High tide.")],
            item(&["Slack ", "High tide."]),
            item(&["", "High tide."]),
        ] {
            let events = [&both[..], &ends].concat();
            let (seen, item) = text_reply(shape, &events, &[]).unwrap();
            assert_eq!(seen, "Slack High tide.", "{events:#?}");
            assert_eq!(item[list][0]["text"], "Slack ", "{item}");
            assert_eq!(item[list][1]["text"], "High tide.", "{item}");
        }
        for ends in [
            vec![text_event(shape, "done", 1, "Slack ")],
            item(&["High ", "Slack "]),
        ] {
            let events = [&both[..], &ends].concat();
            let got = text_reply(shape, &events, &[]);
            assert_eq!(got, Err("Slack High ".to_owned()), "{events:#?}");
        }
    }
}

#[test]
fn a_finished_refusal_only_adds_to_its_deltas() {
    let route = |client| DialectPair {
        client,
        upstream: RESPONSES,
    };
    let event = |step: &str, field: &str, text: &str| {
        json!({"type":format!("response.refusal.{step}"),"output_index":0,"item_id":"i0",
            "content_index":0,field:text})
    };
    let item = |text: &str| text_item(ANSWER, 0, json!([{"type":"refusal","refusal":text}]));
    for (text, is_same) in [("No, thanks.", true), ("", true), ("Yes.", false)] {
        for end in [event("done", "refusal", text), done(0, &item(text))] {
            let mut events = body_events(RESPONSES, &reply([], Stop::End), Shape::Eager);
            events.push(added(0, &text_item(ANSWER, 0, json!([]))));
            events.push(event("delta", "delta", "No, "));
            events.push(end);
            events.push(completed());
            let wire = sse(&events, Spelling::Plain);
            for client in [RESPONSES, CHAT] {
                let body = collect_each_width(|| handler(route(client)), &wire);
                assert_eq!(body.is_some(), is_same, "{client:?} {events:#?}");
                let shown = body.map(|body| match client {
                    CHAT => body["choices"][0]["message"]["refusal"].clone(),
                    _ => body["output"][0]["content"][0]["refusal"].clone(),
                });
                let expected = if text.is_empty() { "No, " } else { text };
                assert!(shown.is_none_or(|shown| shown == expected), "{client:?}");
            }
        }
    }
}

/// Without its index, an event can mean any part, but not a text that never
/// arrived. The finished item then shows where the parts end.
#[test]
fn reasoning_without_part_indices_is_no_contradiction() {
    for shape in [SUMMARY, RAW] {
        let event = |step: &str, text: &str| {
            let mut event = text_event(shape, step, 0, text);
            let fields = event.as_object_mut().unwrap();
            fields.retain(|name, _| !matches!(name.as_str(), "summary_index" | "content_index"));
            event
        };
        let streamed = [
            event("delta", "Slack "),
            event("done", "Slack water. "),
            event("delta", "High "),
            event("delta", "tide."),
            event("done", "High tide."),
        ];
        let parts = ["Slack water. ", "High tide."].map(|text| text_part(shape, text));
        let item = text_item(shape, 0, parts.to_vec().into());
        for (ends, output) in [
            (vec![], vec![]),
            (vec![done(0, &item)], vec![]),
            (vec![], vec![item.clone()]),
            (vec![done(0, &item)], vec![item.clone()]),
        ] {
            let events = [&streamed[..], &ends].concat();
            let (seen, shown) = text_reply(shape, &events, &output).unwrap();
            assert_eq!(seen, "Slack water. High tide.", "{events:#?}");
            if !(ends.is_empty() && output.is_empty()) {
                assert_eq!(shown[shape[1]], item[shape[1]], "{events:#?}");
            }
        }
        for text in ["Low tide.", "High tide. "] {
            let events = [&streamed[..], &[event("done", text)]].concat();
            let expected = Err("Slack water. High tide.".to_owned());
            assert_eq!(text_reply(shape, &events, &[]), expected, "{text}");
        }

        // Nothing tells two items apart that have no index and an unknown ID.
        let nameless = |mut event: Value, id: Option<&str>| {
            let fields = event.as_object_mut().unwrap();
            fields.remove("output_index");
            fields.remove("item_id");
            at(event, None, id)
        };
        let texts = ["Slack water. ", "High tide."];
        let items = [0, 1].map(|at| text_item(shape, at, json!([text_part(shape, texts[at])])));
        for (has_deltas, has_ends, has_items) in [
            (true, false, false),
            (true, true, false),
            (true, false, true),
            (true, true, true),
            (false, false, true),
        ] {
            let mut events = body_events(RESPONSES, &reply([], Stop::End), Shape::Eager);
            for (text, item) in texts.into_iter().zip(&items) {
                let event = |step: &str| {
                    let id = item["id"].as_str();
                    nameless(text_event(shape, step, 0, text), id)
                };
                events.extend(has_deltas.then(|| event("delta")));
                events.extend(has_ends.then(|| event("done")));
                events.extend(has_items.then(|| nameless(done(0, item), None)));
            }
            events.push(last("completed", &items));
            let wire = sse(&events, Spelling::Plain);
            for client in [CHAT, MESSAGES, GEMINI] {
                let route = DialectPair {
                    client,
                    upstream: RESPONSES,
                };
                let run = convert_all_widths(route, &wire, "nameless items");
                let seen = read_stream(client, run.out.as_bytes());
                assert_eq!(seen.stop, Stop::End, "{client:?} {events:#?}");
                if has_deltas && client == CHAT {
                    assert!(live_text(&run.out).starts_with(&texts.concat()));
                }
            }
        }
    }
}

/// The raw reasoning and its summary are two descriptions of one thought. One
/// is no copy of the other, even if it starts in the same way.
#[test]
fn raw_reasoning_and_its_summary_do_not_contradict_each_other() {
    for [shape, other] in [[SUMMARY, RAW], [RAW, SUMMARY]] {
        let first = text_event(shape, "delta", 0, "Slack ");
        let both = |shown: &str, also: &str| {
            let mut item = text_item(shape, 0, json!([text_part(shape, shown)]));
            item[other[1]] = json!([text_part(other, also)]);
            item
        };
        for also in ["High tide.", "Slack water.", "Slack "] {
            let done_event = text_event(other, "done", 0, also);
            let done_item = done(0, &both("Slack ", also));
            for end in [done_event, done_item] {
                let events = [first.clone(), end];
                let (seen, item) = text_reply(shape, &events, &[]).unwrap();
                // A client with one field gets what came as deltas.
                assert_eq!(seen, "Slack ", "{events:#?}");
                assert_eq!(item[shape[1]][0]["text"], "Slack ");
                assert_eq!(item[other[1]][0]["text"], also);
            }

            // If both have deltas, each has its own end.
            let events = [
                first.clone(),
                text_event(other, "delta", 0, also),
                text_event(shape, "done", 0, "Slack "),
                text_event(other, "done", 0, also),
                done(0, &both("Slack ", also)),
            ];
            let (seen, item) = text_reply(shape, &events, &[]).unwrap();
            assert_eq!(seen, format!("Slack {also}"), "{events:#?}");
            assert_eq!(item[shape[1]][0]["text"], "Slack ");
            assert_eq!(item[other[1]][0]["text"], also);
            let conflict = done(0, &both("Slack ", "Low tide."));
            let events = [&events[..2], &[conflict]].concat();
            assert!(text_reply(shape, &events, &[]).is_err(), "{events:#?}");
        }
    }

    // An item without any text in the streamed list has it in the other one.
    // It does not come back there with a late event.
    for [shape, other] in [[SUMMARY, RAW], [RAW, SUMMARY]] {
        let first = text_event(shape, "delta", 0, "Slack ");
        for (moved, late) in [("Slack water.", false), ("Slack ", false), ("Slack ", true)] {
            let item = text_item(other, 0, json!([text_part(other, moved)]));
            let mut events = vec![first.clone(), done(0, &item)];
            events.extend(late.then(|| text_event(shape, "done", 0, "Slack ")));
            let (seen, shown) = text_reply(shape, &events, &[]).unwrap();
            assert_eq!(seen, moved, "{events:#?}");
            assert_eq!(shown[other[1]][0]["text"], moved);
            let is_empty = shown[shape[1]].as_array().is_none_or(Vec::is_empty);
            assert_eq!(is_empty, moved == "Slack ", "{shown}");
        }
        // What the last event adds to a finished thought comes too late for a
        // live client.
        let [same, longer] = ["Slack ", "Slack water."]
            .map(|text| text_item(shape, 0, json!([text_part(shape, text)])));
        for (ends, output) in [
            (vec![done(0, &same)], vec![longer.clone()]),
            (vec![done(0, &same), done(0, &longer)], vec![]),
        ] {
            let events = [std::slice::from_ref(&first), &ends[..]].concat();
            let (seen, shown) = text_reply(shape, &events, &output).unwrap();
            assert_eq!(seen, "Slack ", "{events:#?}");
            assert_eq!(shown[shape[1]][0]["text"], "Slack water.");
        }
    }

    // Each list has its own index.
    let both = |step: &str, text: &str| with(text_event(RAW, step, 1, text), "summary_index", 0);
    let events = [
        text_event(RAW, "delta", 0, "Slack "),
        both("delta", "High "),
        both("done", "High tide."),
    ];
    let (seen, item) = text_reply(RAW, &events, &[]).unwrap();
    assert_eq!(seen, "Slack High tide.");
    assert_eq!(item["content"][1]["text"], "High tide.");

    // Without an index, the ID says which item an event belongs to.
    let nameless = |mut event: Value, id: &str| {
        event.as_object_mut().unwrap().remove("output_index");
        with(event, "item_id", id)
    };
    let events = [
        text_event(RAW, "delta", 0, "Slack "),
        added(1, &text_item(RAW, 1, json!([]))),
        nameless(text_event(RAW, "delta", 0, "High "), "i1"),
        nameless(text_event(RAW, "done", 0, "Slack water."), "i0"),
        nameless(text_event(RAW, "done", 0, "High tide."), "i1"),
        completed(),
    ];
    let mut all = body_events(RESPONSES, &reply([], Stop::End), Shape::Eager);
    all.push(added(0, &text_item(RAW, 0, json!([]))));
    all.extend(events);
    let wire = sse(&all, Spelling::Plain);
    let route = |client| DialectPair {
        client,
        upstream: RESPONSES,
    };
    let run = convert_all_widths(route(MESSAGES), &wire, "two thoughts");
    let expected = [thought("Slack water."), thought("High tide.")];
    assert_eq!(read_stream(MESSAGES, run.out.as_bytes()).parts, expected);
    let body = bridges::collect_ample(route(RESPONSES), &wire);
    assert_eq!(body["output"][0]["content"][0]["text"], "Slack water.");
    assert_eq!(body["output"][1]["content"][0]["text"], "High tide.");
}

/// A tool is its name and its namespace. A copy can leave the namespace out,
/// but it cannot change it.
#[test]
fn a_call_keeps_its_namespace() {
    for kind in [Function, Custom] {
        let (start, rest) = TEXTS[0].split_at(10);
        let low = item(kind, 0, TEXTS[0]);
        let of = |namespace: &str| with(low.clone(), "namespace", namespace);
        let opened = [
            added(0, &with(of("files"), kind.field(), "")),
            delta(kind, Some(0), Some(IDS[0]), start),
        ];
        let finished = |item: &Value| vec![done(0, item), completed()];
        for conflict in [
            vec![added(0, &with(of("db"), kind.field(), ""))],
            vec![with(
                text_done(kind, Some(0), Some(IDS[0]), TEXTS[0]),
                "namespace",
                "db",
            )],
            vec![done(0, &of("db"))],
            vec![last("completed", &[of("db")])],
            vec![last("incomplete", &[of("db")])],
        ] {
            let ends = finished(&of("files"));
            let events = [&opened[..], &conflict, &ends].concat();
            let shown = if kind == Function { start } else { "" };
            let expected = calls(&[(0, shown.to_owned())]);
            assert_eq!(chat_reply(kind, &events), Err(expected), "{events:#?}");
        }

        let nameless = with(low.clone(), "namespace", Value::Null);
        for copy in [&low, &nameless, &of(""), &of("files")] {
            for ends in [
                finished(copy),
                vec![last("completed", std::slice::from_ref(copy))],
                [&[added(0, copy)], &finished(copy)[..]].concat(),
            ] {
                let events = [
                    &opened[..],
                    &[delta(kind, Some(0), Some(IDS[0]), rest)],
                    &ends,
                ]
                .concat();
                let expected = calls(&[(0, kind.carried(TEXTS[0], true))]);
                assert_eq!(chat_reply(kind, &events), Ok(expected), "{events:#?}");
                let mut all = body_events(RESPONSES, &reply([], Stop::End), Shape::Eager);
                all.extend(events);
                let wire = sse(&all, Spelling::Plain);
                let mut native = Value::Null;
                for client in [RESPONSES, CHAT, MESSAGES, GEMINI] {
                    let route = DialectPair {
                        client,
                        upstream: RESPONSES,
                    };
                    let body = bridges::collect_ample(route, &wire);
                    if client == RESPONSES {
                        assert_eq!(body["output"][0]["namespace"], "files");
                        assert_eq!(body["output"][0]["name"], NAMES[0]);
                        native = body;
                    } else {
                        let names = called(&read_whole(client, &body).parts);
                        assert_eq!(names, ["files__low"], "{client:?}");
                        // Some providers send an object instead of its text.
                        let mut object = native.clone();
                        object["output"][0]["arguments"] = json!({"tide":"11"});
                        for body in [&native, &object] {
                            let body = Bytes::from(body.to_string());
                            let body = handler(route).json(body).unwrap();
                            let body = serde_json::from_slice(&body).unwrap();
                            let names = called(&read_whole(client, &body).parts);
                            assert_eq!(names, ["files__low"], "{client:?}");
                        }
                    }
                }
            }
        }
    }
}

/// The names of the called tools.
fn called(parts: &[Part]) -> Vec<String> {
    let names = parts.iter().map(|part| match part {
        Part::Call { name, .. } => name.clone(),
        other => panic!("not a call: {other:?}"),
    });
    names.collect()
}

/// Other formats have no namespaces. A tool has the same name in their replies
/// as in their requests, and a reply cannot give one name to two tools.
#[test]
fn tools_of_two_namespaces_stay_apart() {
    let tools = ["files", "db"].map(|namespace| {
        json!({"type":"namespace","name":namespace,"tools":[
            {"type":"function","name":"read","parameters":{"type":"object"}}]})
    });
    let request = json!({"model":"weather","input":"hi","tools":tools}).to_string();
    let request = Bytes::from(request);
    let tool = |place: usize, namespace: &str, name: &str| {
        let item = with(item(Function, place, TEXTS[place]), "name", name);
        match namespace {
            "" => item,
            namespace => with(item, "namespace", namespace),
        }
    };
    let streamed = |items: &[Value]| {
        let mut events = body_events(RESPONSES, &reply([], Stop::End), Shape::Eager);
        for (index, item) in items.iter().enumerate() {
            events.push(added(index, &with(item.clone(), "arguments", "")));
        }
        for (index, item) in items.iter().enumerate() {
            events.push(done(index, item));
        }
        events.push(last("completed", items));
        sse(&events, Spelling::Plain)
    };
    let items = [tool(0, "files", "read"), tool(1, "db", "read")];
    let body = Bytes::from(last("completed", &items)["response"].to_string());
    let shared = [tool(0, "files", "read"), tool(1, "", "files__read")];
    for client in [CHAT, MESSAGES, GEMINI] {
        let route = DialectPair {
            client,
            upstream: RESPONSES,
        };
        let back = DialectPair {
            client: RESPONSES,
            upstream: client,
        };
        let expected = ["files__read", "db__read"];
        let sent = back.request(&request).unwrap();
        let declared = std::str::from_utf8(sent.body()).unwrap().to_owned();
        assert!(expected.iter().all(|name| declared.contains(name)));
        let restore = sent.into_parts().1;

        let run = convert_all_widths(route, &streamed(&items), "two namespaces");
        assert_eq!(
            called(&read_stream(client, run.out.as_bytes()).parts),
            expected
        );
        let synthetic = handler(route).sse_from_json(&body, 1 << 20).unwrap();
        assert_eq!(called(&read_stream(client, &synthetic).parts), expected);
        let collected = bridges::collect_ample(route, &streamed(&items));
        assert_eq!(called(&read_whole(client, &collected).parts), expected);
        let whole = handler(route).json(body.clone()).unwrap();
        let shown = read_whole(client, &serde_json::from_slice(&whole).unwrap());
        assert_eq!(called(&shown.parts), expected);
        // The names lead back to the tools of the request.
        let restored = restore.json(whole).unwrap();
        let restored: Value = serde_json::from_slice(&restored).unwrap();
        for (item, original) in restored["output"].as_array().unwrap().iter().zip(&items) {
            for field in ["type", "call_id", "namespace", "name", "arguments"] {
                assert_eq!(item[field], original[field], "{client:?}");
            }
        }

        for items in [shared.clone(), {
            let [first, second] = shared.clone();
            [second, first]
        }] {
            let wire = streamed(&items);
            let run = convert_all_widths(route, &wire, "one name for two tools");
            let seen = read_stream(client, run.out.as_bytes());
            assert_eq!(seen.stop, Stop::Failed, "{client:?}");
            assert_eq!(collect_each_width(|| handler(route), &wire), None);
            let body = Bytes::from(last("completed", &items)["response"].to_string());
            assert!(handler(route).json(body.clone()).is_err());
            assert!(handler(route).sse_from_json(&body, 1 << 20).is_err());
        }

        // A client keeps the name that it has if the namespace comes later.
        // Then another namespace cannot use the same name.
        let plain = [tool(0, "", "read"), tool(1, "", "read")];
        let opened = [0, 1].map(|at| added(at, &with(plain[at].clone(), "arguments", "")));
        for ((second, is_clear), order) in [("files", true), ("", true), ("db", false)]
            .into_iter()
            .flat_map(|case| [[0, 1, 2], [0, 2, 1]].map(|order| (case, order)))
        {
            // Both calls open first, or one ends before the other starts.
            let [first, next] = &opened;
            let steps = [first.clone(), next.clone(), done(0, &items[0])];
            let mut events = body_events(RESPONSES, &reply([], Stop::End), Shape::Eager);
            events.extend(order.map(|step| steps[step].clone()));
            events.push(done(1, &tool(1, second, "read")));
            events.push(completed());
            let run = convert_all_widths(route, &sse(&events, Spelling::Plain), second);
            let seen = read_stream(client, run.out.as_bytes());
            assert_eq!(seen.stop != Stop::Failed, is_clear, "{client:?} {second}");
            if is_clear {
                assert_eq!(called(&seen.parts), ["read", "read"]);
            }
        }
    }
    // The search for tools is no tool of a namespace.
    let search = json!({"type":"tool_search_call","id":"i_low","call_id":"c_low",
        "namespace":"files","arguments":{"query":"tide"},"status":"completed"});
    let route = DialectPair {
        client: CHAT,
        upstream: RESPONSES,
    };
    let body = bridges::collect_ample(route, &streamed(std::slice::from_ref(&search)));
    let whole = Bytes::from(last("completed", &[search])["response"].to_string());
    let whole = serde_json::from_slice(&handler(route).json(whole).unwrap()).unwrap();
    for body in [body, whole] {
        assert_eq!(called(&read_whole(CHAT, &body).parts), ["tool_search"]);
    }
    // Responses itself has a place for all of them.
    let native = DialectPair {
        client: RESPONSES,
        upstream: RESPONSES,
    };
    for items in [items, shared] {
        let body = bridges::collect_ample(native, &streamed(&items));
        assert_eq!(body["output"], json!(items));
    }
}

/// An entry of `tool_calls` in a Chat stream.
fn entry(kind: Kind, index: Option<usize>, id: &str, name: &str, text: &str) -> Value {
    let mut entry = json!({});
    if let Some(index) = index {
        entry["index"] = index.into();
    }
    if !id.is_empty() {
        entry["id"] = id.into();
    }
    let key = if kind == Function {
        "function"
    } else {
        "custom"
    };
    entry[key] = json!({});
    entry[key][kind.field()] = text.into();
    if !name.is_empty() {
        entry["type"] = key.into();
        entry[key]["name"] = name.into();
    }
    entry
}

/// The items of a Responses client for the entries of a Chat stream, and all
/// events. `None` if the stream failed.
fn responses_reply(kind: Kind, entries: &[Value], stop: Stop) -> (Option<Value>, Vec<Value>) {
    let deltas: Vec<_> = entries
        .iter()
        .map(|entry| json!({"tool_calls":[entry]}))
        .collect();
    let wire = chat_stream(&deltas, &reply([], stop));
    let route = |client| DialectPair {
        client,
        upstream: CHAT,
    };
    let context = format!("{kind:?} {stop:?} {entries:#?}");
    let run = convert_each_width(|| kind.handler(route(RESPONSES)), &wire, &context);
    let seen = read_stream(RESPONSES, run.out.as_bytes());
    let events = payloads(run.out.as_bytes());
    let collected = collect_each_width(|| kind.handler(route(RESPONSES)), &wire);
    let native = collect_each_width(|| kind.handler(route(CHAT)), &wire);
    assert_eq!(collected.is_some(), run.error.is_none(), "{context}");
    assert_eq!(collected.is_some(), native.is_some(), "{context}");
    let Some(collected) = collected else {
        assert_eq!(seen.stop, Stop::Failed, "{context}");
        return (None, events);
    };
    assert_eq!(seen.stop, stop, "{context}");
    let output = &events.last().unwrap()["response"]["output"];
    assert_eq!(collected["output"], *output, "{context}");
    let native = native.unwrap()["choices"][0]["message"]["tool_calls"].clone();
    let ids = |list: &Value, field: &str| -> Vec<Value> {
        let list = list.as_array().unwrap().iter();
        list.map(|call| call[field].clone()).collect()
    };
    let mut known = Vec::new();
    for (id, call_id) in ids(&native, "id").into_iter().zip(ids(output, "call_id")) {
        // A client needs another ID for a second call with the same one.
        assert_eq!(id != call_id, known.contains(&id), "{context}");
        known.push(id);
    }
    (Some(output.clone()), events)
}

/// The text and the status of each item.
fn texts(kind: Kind, output: &Value) -> Vec<(&str, &str)> {
    let items = output.as_array().unwrap().iter();
    items
        .map(|item| {
            assert_eq!(item["type"], kind.item_type());
            let field = |name: &str| item[name].as_str().unwrap();
            (field(kind.field()), field("status"))
        })
        .collect()
}

/// Chat names a call by its index, and its ID and name come once. A repeated
/// one has to be the same.
#[test]
fn parallel_chat_calls_keep_their_identity() {
    for (kind, other) in [(Function, Custom), (Custom, Function)] {
        let start = |place: usize, text: &str| {
            entry(kind, Some(place), CALL_IDS[place], NAMES[place], text)
        };
        let halves = TEXTS.map(|text| text.split_at(9));
        let open = [start(0, halves[0].0), start(1, halves[1].0)];
        let whole = [(TEXTS[0], "completed"), (TEXTS[1], "completed")];
        // Without an index an ID is enough, in any order.
        for indices in [[Some(0), Some(1)], [None, None]] {
            for order in [[0, 1], [1, 0]] {
                for (id, name) in [(false, false), (true, false), (true, true)] {
                    if indices[0].is_none() && (!id || name) {
                        continue;
                    }
                    let rest = order.map(|place| {
                        let id = if id { CALL_IDS[place] } else { "" };
                        let name = if name { NAMES[place] } else { "" };
                        entry(kind, indices[place], id, name, halves[place].1)
                    });
                    let entries = [&open[..], &rest].concat();
                    let (output, _) = responses_reply(kind, &entries, Stop::Tools);
                    assert_eq!(texts(kind, &output.unwrap()), whole);
                }
            }
        }
        // One call needs no name at all.
        let alone = [open[0].clone(), entry(kind, None, "", "", halves[0].1)];
        let (output, _) = responses_reply(kind, &alone, Stop::Tools);
        assert_eq!(texts(kind, &output.unwrap()), whole[..1]);

        let rest = halves[0].1;
        for conflict in [
            entry(kind, Some(0), CALL_IDS[1], "", rest),
            entry(kind, Some(0), "c_new", "", rest),
            entry(kind, Some(0), "", NAMES[1], rest),
            entry(kind, Some(0), CALL_IDS[0], NAMES[1], rest),
            entry(kind, Some(2), CALL_IDS[0], "", rest),
            entry(kind, None, "", "", rest),
            entry(other, Some(0), CALL_IDS[0], NAMES[0], rest),
        ] {
            let entries = [
                &open[..],
                &[conflict, start(0, rest), start(1, halves[1].1)],
            ]
            .concat();
            let (output, events) = responses_reply(kind, &entries, Stop::Tools);
            assert_eq!(output, None, "{entries:#?}");
            let mut sent = [String::new(), String::new()];
            for event in &events {
                if event["type"] == kind.event("delta") {
                    let index = usize::try_from(event["output_index"].as_u64().unwrap()).unwrap();
                    sent[index].push_str(event["delta"].as_str().unwrap());
                }
                let ends = ["response.output_item.done".to_owned(), kind.event("done")];
                assert!(!ends.iter().any(|end| event["type"] == **end), "{event}");
            }
            let shown = match kind {
                Function => halves.map(|half| half.0),
                Custom => ["", ""],
            };
            assert_eq!(sent, shown, "{entries:#?}");
        }
    }
}

/// Some upstreams give several calls the same ID. Then only the index or the
/// one call with an ID says where arguments belong.
#[test]
fn an_id_that_two_calls_share_names_neither() {
    let halves = TEXTS.map(|text| text.split_at(9));
    let whole = [(TEXTS[0], "completed"), (TEXTS[1], "completed")];
    for kind in [Function, Custom] {
        let start =
            |place: usize, id: &str| entry(kind, Some(place), id, NAMES[place], halves[place].0);
        let sent = |events: &[Value]| {
            let mut sent = [String::new(), String::new()];
            for event in events {
                assert_ne!(event["type"], "response.output_item.done");
                if event["type"] == kind.event("delta") {
                    let index = usize::try_from(event["output_index"].as_u64().unwrap()).unwrap();
                    sent[index].push_str(event["delta"].as_str().unwrap());
                }
            }
            sent
        };
        let shown = match kind {
            Function => halves.map(|half| half.0),
            Custom => ["", ""],
        };

        // Both have an ID of their own, the second one also from later on.
        let own = [start(0, CALL_IDS[0]), start(1, CALL_IDS[1])];
        for order in [[0, 1], [1, 0]] {
            let rest = order.map(|place| entry(kind, None, CALL_IDS[place], "", halves[place].1));
            let (output, _) = responses_reply(kind, &[&own[..], &rest].concat(), Stop::Tools);
            assert_eq!(texts(kind, &output.unwrap()), whole);
        }

        // Both have the same. An index is still enough, and equal pieces count.
        let shared = [start(0, CALL_IDS[0]), start(1, CALL_IDS[0])];
        for id in ["", CALL_IDS[0]] {
            let pieces = [r#"{"tide":""#, "1", "1", r#""}"#];
            let mut entries: Vec<_> = [0, 1]
                .map(|place| entry(kind, Some(place), CALL_IDS[0], NAMES[place], ""))
                .into();
            for piece in pieces {
                entries.extend([1, 0].map(|place| entry(kind, Some(place), id, "", piece)));
            }
            let (output, _) = responses_reply(kind, &entries, Stop::Tools);
            let text = pieces.concat();
            let expected = [(&*text, "completed"), (&*text, "completed")];
            assert_eq!(texts(kind, &output.unwrap()), expected);
        }
        let unclear = entry(kind, None, CALL_IDS[0], "", halves[1].1);
        let rest = [0, 1].map(|place| entry(kind, Some(place), "", "", halves[place].1));
        let entries = [&shared[..], &[unclear], &rest].concat();
        let (output, events) = responses_reply(kind, &entries, Stop::Tools);
        assert_eq!(output, None);
        assert_eq!(sent(&events), shown);

        // An index that is no index is not the same as none.
        for wrong in [json!(-1), json!(0.5), json!("0"), json!(true), json!([0])] {
            let mut late = entry(kind, None, CALL_IDS[0], "", halves[0].1);
            late["index"] = wrong.clone();
            let entries = [&own[..], &[late], &rest].concat();
            let (output, events) = responses_reply(kind, &entries, Stop::Tools);
            assert_eq!(output, None, "{wrong}");
            assert_eq!(sent(&events), shown, "{wrong}");
            let first = with(start(0, CALL_IDS[0]), "index", wrong);
            assert_eq!(responses_reply(kind, &[first], Stop::Tools).0, None);
        }
        let none = with(start(0, CALL_IDS[0]), "index", Value::Null);
        let rest = entry(kind, None, CALL_IDS[0], "", halves[0].1);
        let (output, _) = responses_reply(kind, &[none, rest], Stop::Tools);
        assert_eq!(texts(kind, &output.unwrap()), whole[..1]);
    }
}

/// Only Responses can say that a call with whole arguments is unfinished. So
/// no other format may show it as a call that a client can run. A live client
/// can only have what came before the stream said so.
#[test]
fn whole_arguments_do_not_complete_an_unfinished_call() {
    let text = TEXTS[0];
    let (start, rest) = text.split_at(9);
    let copy = |status: &str, text: &str| match status {
        "" => item(Function, 0, text),
        status => with(item(Function, 0, text), "status", status),
    };
    let piece = |text: &str| delta(Function, Some(0), Some(IDS[0]), text);
    let opened = |status: &str| vec![added(0, &copy(status, "")), piece(start), piece(rest)];
    let running = opened("in_progress");
    let and = |events: &[Value], event: Value| [events, &[event]].concat();
    let cut = done(0, &copy("incomplete", text));
    let shown = || vec![copy("incomplete", text)];
    let ended = text_done(Function, Some(0), Some(IDS[0]), text);
    let partly = vec![added(0, &copy("in_progress", "")), piece(start)];
    // The events, the output of the last one, whether the call is complete in
    // a cut and in a completed reply, and what a live client has if it is not:
    // no call at all, or its first arguments.
    let cases = [
        (vec![], shown(), [false, false], None),
        (vec![], vec![copy("in_progress", text)], [false, true], None),
        (vec![], vec![copy("", text)], [true, true], None),
        (vec![], vec![copy("completed", text)], [true, true], None),
        (
            and(&running, cut.clone()),
            vec![],
            [false, false],
            Some(text),
        ),
        (
            and(&running, cut.clone()),
            shown(),
            [false, false],
            Some(text),
        ),
        (
            and(&running, done(0, &copy("in_progress", text))),
            vec![],
            [false, true],
            Some(text),
        ),
        (running.clone(), vec![], [false, true], Some(text)),
        (opened(""), vec![], [true, true], None),
        // What says that the call is incomplete brings no more of it.
        (
            and(&partly, cut.clone()),
            vec![],
            [false, false],
            Some(start),
        ),
        (
            and(&partly, cut.clone()),
            shown(),
            [false, false],
            Some(start),
        ),
        (
            and(&partly[..1], cut.clone()),
            vec![],
            [false, false],
            Some(""),
        ),
        (vec![cut.clone()], vec![], [false, false], None),
        // Something before or after it showed the end.
        (and(&running, ended), shown(), [true, true], None),
        (
            and(&running, done(0, &copy("completed", text))),
            shown(),
            [true, true],
            None,
        ),
        (
            and(
                &and(&partly, cut.clone()),
                done(0, &copy("completed", text)),
            ),
            vec![],
            [true, true],
            None,
        ),
    ];
    let native = DialectPair {
        client: RESPONSES,
        upstream: RESPONSES,
    };
    for (events, output, is_whole, left) in cases {
        for (status, is_whole) in ["incomplete", "completed"].into_iter().zip(is_whole) {
            let mut all = body_events(RESPONSES, &reply([], Stop::End), Shape::Eager);
            all.extend_from_slice(&events);
            all.push(last(status, &output));
            let wire = sse(&all, Spelling::Plain);
            let context = format!("{status} {events:#?} {output:#?}");
            assert_native(
                RESPONSES,
                &convert_all_widths(native, &wire, &context).out,
                &wire,
            );
            let body = bridges::collect_ample(native, &wire);
            let shown = &body["output"][0];
            assert_eq!(shown["arguments"], text, "{context}");
            let body = Bytes::from(body.to_string());
            let synthetic = handler(native).sse_from_json(&body, 1 << 20).unwrap();
            let ends = payloads(&synthetic);
            let ends = ends
                .iter()
                .filter(|event| event["type"].as_str().unwrap().ends_with(".done"));
            assert_eq!(ends.count(), if is_whole { 2 } else { 0 }, "{context}");

            let stop = match (status, is_whole) {
                ("incomplete", _) => Stop::Length,
                (_, true) => Stop::Tools,
                (_, false) => Stop::End,
            };
            let parts = if is_whole {
                vec![call(CALL_IDS[0], NAMES[0], text)]
            } else {
                Vec::new()
            };
            for client in [CHAT, MESSAGES, GEMINI] {
                let context = format!("{client:?} {context}");
                let route = DialectPair {
                    client,
                    upstream: RESPONSES,
                };
                let json = handler(route).json(body.clone()).unwrap();
                let json = serde_json::from_slice(&json).unwrap();
                for body in [json, bridges::collect_ample(route, &wire)] {
                    let seen = read_whole(client, &body);
                    assert_eq!((&seen.parts, seen.stop), (&parts, stop), "{context}");
                }
                let synthetic = handler(route).sse_from_json(&body, 1 << 20).unwrap();
                let seen = read_stream(client, &synthetic);
                assert_eq!((&seen.parts, seen.stop), (&parts, stop), "{context}");

                let run = convert_all_widths(route, &wire, &context);
                assert_eq!(run.error, None, "{context}");
                let live = |out: &str| {
                    let events = payloads(out.as_bytes());
                    let pieces = events.iter().filter_map(|event| {
                        let chat =
                            event.pointer("/choices/0/delta/tool_calls/0/function/arguments");
                        chat.or(event.pointer("/delta/partial_json"))?.as_str()
                    });
                    pieces.collect::<String>()
                };
                let left = if is_whole { Some(text) } else { left };
                let is_left = left.is_some();
                let is_shown = if client == GEMINI {
                    is_whole
                } else {
                    let left = left.map(|left| Function.carried(left, client != CHAT || is_whole));
                    assert_eq!(live(&run.out), left.unwrap_or_default(), "{context}");
                    is_left
                };
                assert_eq!(run.out.contains(NAMES[0]), is_shown, "{context}");
                if client == MESSAGES {
                    // The arguments of this tool wait for the end of the call.
                    let wire = str::from_utf8(&wire).unwrap().replace(NAMES[0], "Read");
                    let run = convert_all_widths(route, &wire.into(), &context);
                    let left = left.filter(|left| is_whole || *left != text);
                    assert_eq!(live(&run.out), left.unwrap_or_default(), "{context}");
                }
                let seen = read_stream(client, run.out.as_bytes());
                assert_eq!(seen.stop, stop, "{context}");
                if client == GEMINI {
                    assert_eq!(seen.parts, parts, "{context}");
                }
            }
        }
    }
}

/// A client can run a call when its item is done, whatever its status says.
/// So an unfinished call has no such event and is only in the last one.
#[test]
fn an_unfinished_call_is_never_dispatched() {
    // Two calls go on in turns. A function shows its end, free-form input
    // does not.
    for kind in [Function, Custom] {
        let start = |place: usize, text: &str| {
            entry(kind, Some(place), CALL_IDS[place], NAMES[place], text)
        };
        let entries = [
            start(0, &TEXTS[0][..9]),
            start(1, &TEXTS[1][..9]),
            entry(kind, Some(0), "", "", &TEXTS[0][9..]),
        ];
        for stop in [Stop::Length, Stop::Filter] {
            let (output, events) = responses_reply(kind, &entries, stop);
            let output = output.unwrap();
            let is_whole = kind == Function;
            let first = if is_whole { "completed" } else { "incomplete" };
            let expected = [(TEXTS[0], first), (&TEXTS[1][..9], "incomplete")];
            assert_eq!(texts(kind, &output), expected);
            let count = |name: &str| events.iter().filter(|event| event["type"] == name).count();
            let whole = usize::from(is_whole);
            assert_eq!(count("response.output_item.done"), whole);
            assert_eq!(count(&kind.event("done")), whole);
            assert_eq!(count("response.output_item.added"), 2);
        }
    }

    // The same in a stream that is made from a whole reply, also if the reply
    // is already in the client's format.
    for kind in [Function, Custom] {
        let native = DialectPair {
            client: RESPONSES,
            upstream: RESPONSES,
        };
        let cut = &TEXTS[1][..9];
        for (status, is_whole) in [
            (Some("completed"), true),
            (Some("incomplete"), false),
            (Some("in_progress"), false),
            (None, false),
        ] {
            let mut second = item(kind, 1, if is_whole { TEXTS[1] } else { cut });
            if let Some(status) = status {
                second["status"] = status.into();
            }
            let first = with(item(kind, 0, TEXTS[0]), "status", "completed");
            let body = last("incomplete", &[first, second])["response"].take();
            let body = Bytes::from(body.to_string());
            let out = kind.handler(native).sse_from_json(&body, 1 << 20).unwrap();
            let events = payloads(&out);
            let ends = ["response.output_item.done".to_owned(), kind.event("done")];
            let ended: Vec<_> = events
                .iter()
                .filter(|event| ends.iter().any(|end| event["type"] == **end))
                .map(|event| event["output_index"].as_u64().unwrap())
                .collect();
            let expected: &[u64] = if is_whole { &[0, 0, 1, 1] } else { &[0, 0] };
            assert_eq!(ended, expected, "{kind:?} {status:?}");
            let sent = events
                .iter()
                .filter(|event| event["type"] == kind.event("delta") && event["output_index"] == 1);
            let sent: String = sent.map(|event| event["delta"].as_str().unwrap()).collect();
            let expected = if is_whole { TEXTS[1] } else { cut };
            assert_eq!(sent, expected, "{kind:?} {status:?}");
            let shown = &events.last().unwrap()["response"]["output"][1];
            assert_eq!(shown[kind.field()], expected, "{kind:?} {status:?}");
        }
    }
}

/// A call of a stream that fails has no end either.
#[test]
fn a_failure_ends_no_open_call() {
    let cut = &TEXTS[0][..9];
    let object = Custom.carried(cut, false);
    // Messages has no free-form calls of its own.
    for (upstream, kind, sent) in [
        (CHAT, Function, cut),
        (CHAT, Custom, cut),
        (MESSAGES, Function, cut),
        (MESSAGES, Custom, &object),
    ] {
        let route = DialectPair {
            client: RESPONSES,
            upstream,
        };
        let mut events = body_events(upstream, &reply([], Stop::End), Shape::Eager);
        if upstream == CHAT {
            let mut event = events[0].clone();
            let entry = entry(kind, Some(0), CALL_IDS[0], NAMES[0], sent);
            event["choices"][0]["delta"] = json!({"tool_calls":[entry]});
            events.push(event);
        } else {
            let sent = [call(CALL_IDS[0], NAMES[0], sent)];
            let mut block = body_events(MESSAGES, &reply(sent, Stop::Tools), Shape::Deltas(4));
            block.retain(|event| event["type"] != "content_block_stop");
            events = block;
        }
        events.push(failure_event(upstream));
        let wire = sse(&events, Spelling::Named);
        let context = format!("{upstream:?} {kind:?}");
        let run = convert_each_width(|| kind.handler(route), &wire, &context);
        let seen = read_stream(RESPONSES, run.out.as_bytes());
        assert_eq!(seen.stop, Stop::Failed, "{context}");
        let last = payloads(run.out.as_bytes()).pop().unwrap();
        assert_eq!(last["type"], "response.failed", "{context}");
        let expected = [(cut, "incomplete")];
        assert_eq!(
            texts(kind, &last["response"]["output"]),
            expected,
            "{context}"
        );
        assert!(!run.out.contains(".done\""), "{context} {}", run.out);
    }
}

/// The input that a Responses client gets from the function that stands for
/// its free-form tool, with its status. `None` if the reply failed.
fn unwrapped(arguments: Option<&Value>, stop: Stop) -> Option<(String, String)> {
    let mut entry = entry(Function, Some(0), CALL_IDS[0], NAMES[0], "");
    let function = entry["function"].as_object_mut().unwrap();
    function.remove("arguments");
    if let Some(arguments) = arguments {
        function.insert("arguments".into(), arguments.clone());
    }
    let route = DialectPair {
        client: RESPONSES,
        upstream: CHAT,
    };
    let wire = chat_stream(&[json!({"tool_calls":[entry]})], &reply([], stop));
    let context = format!("{stop:?} {arguments:?}");
    let run = convert_each_width(|| Custom.handler(route), &wire, &context);
    let mut body = whole(CHAT, &reply([], stop));
    body["choices"][0]["message"]["tool_calls"] = json!([entry]);
    let body = Bytes::from(body.to_string());
    let synthetic = Custom.handler(route).sse_from_json(&body, 1 << 20);
    let body = Custom.handler(route).json(body);
    let collected = collect_each_width(|| Custom.handler(route), &wire);
    assert_eq!(collected.is_some(), run.error.is_none(), "{context}");
    assert_eq!(collected.is_some(), body.is_ok(), "{context}");
    assert_eq!(collected.is_some(), synthetic.is_ok(), "{context}");
    let seen = read_stream(RESPONSES, run.out.as_bytes());
    let Some(collected) = collected else {
        // The error does not show the text.
        let (_, message) = run.error.unwrap();
        assert!(message.contains("malformed object"), "{message}");
        assert!(
            !run.out.contains("tide") && !message.contains("tide"),
            "{context}"
        );
        assert_eq!(seen.stop, Stop::Failed, "{context}");
        return None;
    };
    assert_eq!(seen.stop, stop, "{context}");
    let streamed = payloads(run.out.as_bytes()).pop().unwrap()["response"]["output"].take();
    assert_eq!(collected["output"], streamed, "{context}");
    let synthetic = synthetic.unwrap();
    assert_eq!(read_stream(RESPONSES, &synthetic).stop, stop, "{context}");
    let last = payloads(&synthetic).pop().unwrap();
    let body: Value = serde_json::from_slice(&body.unwrap()).unwrap();
    assert_eq!(last["response"]["output"], body["output"], "{context}");
    let [only] = texts(Custom, &streamed)[..] else {
        panic!("{context}");
    };
    assert_eq!(texts(Custom, &body["output"]), [only], "{context}");
    Some((only.0.to_owned(), only.1.to_owned()))
}

/// A free-form tool becomes a function with the member `input` for upstreams
/// without such tools. An object that has this member and is broken is not
/// repaired, and it is no text that a client could run.
#[test]
fn a_broken_object_around_an_input_is_not_an_input() {
    // The object, and the certain start of its input if the reply is cut.
    for (object, start) in [
        // A line break that is not escaped, with and without the end.
        ("{\"input\":\"+ tide\n+ low", "+ tide"),
        ("{\"input\":\"+ tide\n+ low\"}", "+ tide"),
        // Escapes that JSON does not have or that have no end.
        (r#"{"input":"tide \q"}"#, "tide "),
        (r#"{"input":"tide \x41"}"#, "tide "),
        (r#"{"input":"tide \u12"}"#, "tide "),
        (r#"{"input":"tide \ud83c"}"#, "tide "),
        (r#"{"input":"tide \ud83c\u0041"}"#, "tide "),
        (r#"{"input":"tide \"#, "tide "),
        (r#"{"input":"tide \ud83c\udf"#, "tide "),
        (r#"{"input":"tide \ud83c\udf0a"#, "tide 🌊"),
        // Parts of the object are missing or too much.
        (r#"{"input":"tide""#, "tide"),
        (r#"{"input":"tide"} {"input":"low"}"#, "tide"),
        (r#"{"input":"tide"}}"#, "tide"),
        (r#"{"input":"tide",}"#, "tide"),
        (r#"{"input":tide}"#, ""),
        (r#"{"input""#, ""),
        (r#"{"inp"#, ""),
        ("{", ""),
        // No single text.
        (r#"{"input":"tide","input":"low"}"#, ""),
        (r#"{"input":"tide","input":"tide"}"#, ""),
        (r#"{"input":"tide","\u0069nput":"low"}"#, ""),
        (r#"{"input":"tide","input":"lo"#, ""),
        (r#"{"input":["tide"]}"#, ""),
        (r#"{"input":{"input":"tide"}}"#, ""),
        (r#"{"input":null}"#, ""),
        (r#"{"input":7}"#, ""),
    ] {
        let object = json!(object);
        assert_eq!(unwrapped(Some(&object), Stop::Tools), None, "{object}");
        for stop in [Stop::Length, Stop::Filter] {
            let seen = unwrapped(Some(&object), stop);
            let expected = (start.to_owned(), "incomplete".to_owned());
            assert_eq!(seen, Some(expected), "{object}");
        }
    }
}

/// Blanks are no arguments. The object follows what a client already has.
#[test]
fn blank_arguments_of_a_function_become_an_object() {
    for pieces in [&[""][..], &[" "], &["\n", " "]] {
        let start = entry(Function, Some(0), CALL_IDS[0], NAMES[0], "");
        let rest = pieces
            .iter()
            .map(|piece| entry(Function, Some(0), "", "", piece));
        let entries: Vec<_> = [start].into_iter().chain(rest).collect();
        let (output, _) = responses_reply(Function, &entries, Stop::Tools);
        let output = output.unwrap();
        let expected = format!("{}{{}}", pieces.concat());
        assert_eq!(texts(Function, &output), [(&*expected, "completed")]);
    }
}

/// An input is either the text in the object or all of the arguments. Both
/// arrive exactly, and no arguments are no text.
#[test]
fn a_free_form_input_is_exact() {
    let texts = [
        "    if tide {\n\t    low();\n    }\n\n",
        " \r\n",
        "{\"input\":\"tide\"}",
        "{}",
        "\\n \\ud83c \"tide\" 🌊\u{0}\u{7f}\u{2028}",
        "",
    ];
    for text in texts {
        let object = json!({ "input": text });
        let spaced = format!(
            " {{ \"note\" : [\"input\", {{\"input\":1}}] ,\n \"input\" : {} }}\n",
            object["input"]
        );
        for arguments in [json!(object.to_string()), object, json!(spaced)] {
            let seen = unwrapped(Some(&arguments), Stop::Tools);
            let expected = (text.to_owned(), "completed".to_owned());
            assert_eq!(seen, Some(expected), "{arguments}");
        }
    }
    // Text that is no object with an input is the input itself.
    for text in [
        texts[0],
        texts[1],
        "{ tide }",
        "{ tide",
        "{\"input\", \"tide\"}",
        "{\"tide\":\"low\"}",
        "{\"tide\": low }",
        "[{\"input\":\"tide\"}]",
        "\"tide\"",
        "null",
    ] {
        let seen = unwrapped(Some(&json!(text)), Stop::Tools);
        assert_eq!(seen, Some((text.to_owned(), "completed".to_owned())));
    }
    // A function without arguments is an empty input, not an object.
    for none in [
        None,
        Some(json!(null)),
        Some(json!("")),
        Some(json!("{}")),
        Some(json!({})),
    ] {
        let seen = unwrapped(none.as_ref(), Stop::Tools);
        assert_eq!(
            seen,
            Some((String::new(), "completed".to_owned())),
            "{none:?}"
        );
        // In a stream, an empty object only opens the arguments.
        let none = none.filter(|none| !none.is_object());
        let seen = unwrapped(none.as_ref(), Stop::Length);
        assert_eq!(seen.unwrap().0, "", "{none:?}");
    }
    // An upstream with free-form tools sends the input itself, which can look
    // like the object.
    for text in texts {
        let entries = [entry(Custom, Some(0), CALL_IDS[0], NAMES[0], text)];
        let (output, _) = responses_reply(Custom, &entries, Stop::Tools);
        assert_eq!(self::texts(Custom, &output.unwrap()), [(text, "completed")]);
        let events = [done(0, &item(Custom, 0, text)), completed()];
        let expected = calls(&[(0, json!({ "input": text }).to_string())]);
        assert_eq!(chat_reply(Custom, &events), Ok(expected));
    }
}
