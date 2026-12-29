//! Cited sources and searches, in whole and in streamed replies. A citation is
//! read by the rules of the client's format, so a wrong position quotes wrong
//! text.
use super::{bridges::collect_ample as collect, *};

const PAGE: &str = "http://page";

fn cite(url: &str, start: usize, end: usize) -> Value {
    json!({"type":"url_citation","url":url,"title":url,"start_index":start,"end_index":end})
}

fn output_text(text: &str, annotations: Value) -> Value {
    json!({"type":"output_text","text":text,"annotations":annotations})
}

fn message(id: &str, content: Value) -> Value {
    json!({"type":"message","id":id,"role":"assistant","status":"completed","content":content})
}

fn search() -> Value {
    json!({"type":"web_search_call","id":"ws1","status":"completed","action":{"type":"search",
        "query":"rain","queries":["rain"],"sources":[{"type":"url","url":"http://uncited"}]}})
}

/// A page visit has no structured form outside Responses.
fn page_visit() -> Value {
    json!({"type":"web_search_call","id":"ws2","status":"completed",
        "action":{"type":"open_page","url":PAGE}})
}

fn responses_reply(output: Value) -> Value {
    json!({"id":"r1","object":"response","created_at":1,"status":"completed","model":"weather",
        "output":output,"usage":{"input_tokens":3,"output_tokens":4,"total_tokens":7}})
}

/// Sources in several parts of two messages, with characters of two to four
/// bytes before them and a refusal in between.
fn cited_reply() -> Value {
    responses_reply(json!([
        search(),
        message(
            "m1",
            json!([
                output_text("é𝄞 one, ", json!([cite("http://a", 3, 6)])),
                output_text("ü two ", json!([cite("http://b", 2, 5)])),
                {"type":"refusal","refusal":"nö 🌊 "},
                output_text("ñ six", json!([cite("http://c", 2, 5), cite("http://a", 0, 1)])),
            ]),
        ),
        message(
            "m2",
            json!([output_text("🌊 ten", json!([cite("http://d", 2, 5)]))])
        ),
    ]))
}

const QUOTES: [(&str, &str); 5] = [
    ("http://a", "one"),
    ("http://b", "two"),
    ("http://c", "six"),
    ("http://a", "ñ"),
    ("http://d", "ten"),
];

fn chars(text: &str, range: &Value) -> String {
    let index = |key: &str| usize::try_from(range[key].as_u64().unwrap()).unwrap();
    let (start, end) = (index("start_index"), index("end_index"));
    text.chars().skip(start).take(end - start).collect()
}

fn all(value: &Value) -> impl Iterator<Item = &Value> {
    value.as_array().into_iter().flatten()
}

fn string(value: &Value) -> String {
    value.as_str().unwrap().to_owned()
}

/// Every citation of a whole reply as its source and the text it is for.
fn quotes(client: Dialect, body: &Value) -> Vec<(String, String)> {
    match client {
        CHAT => {
            let message = &body["choices"][0]["message"];
            let content = message["content"].as_str().unwrap();
            all(&message["annotations"])
                .map(|entry| &entry["url_citation"])
                .map(|citation| (string(&citation["url"]), chars(content, citation)))
                .collect()
        }
        RESPONSES => all(&body["output"])
            .flat_map(|item| all(&item["content"]))
            .flat_map(|part| all(&part["annotations"]).map(move |entry| (part, entry)))
            .map(|(part, entry)| {
                let text = part["text"].as_str().unwrap();
                (string(&entry["url"]), chars(text, entry))
            })
            .collect(),
        MESSAGES => all(&body["content"])
            .flat_map(|block| {
                let cited = all(&block["citations"]).peekable();
                assert!(block["type"] != "text" || block["text"] != "", "{body}");
                cited
            })
            .map(|citation| (string(&citation["url"]), string(&citation["cited_text"])))
            .collect(),
        _ => {
            let candidate = &body["candidates"][0];
            let metadata = &candidate["groundingMetadata"];
            let parts = &candidate["content"]["parts"];
            let whole: String = all(parts)
                .filter_map(|part| part["text"].as_str())
                .collect();
            all(&metadata["groundingSupports"])
                .map(|support| {
                    let segment = &support["segment"];
                    let index =
                        |key: &str| usize::try_from(segment[key].as_u64().unwrap()).unwrap();
                    let text = match segment.get("partIndex") {
                        Some(_) => parts[index("partIndex")]["text"].as_str().unwrap(),
                        None => &whole,
                    };
                    let chunk = support["groundingChunkIndices"][0].as_u64().unwrap();
                    let chunk = &metadata["groundingChunks"][usize::try_from(chunk).unwrap()];
                    let quote = &text[index("startIndex")..index("endIndex")];
                    (string(&chunk["web"]["uri"]), quote.to_owned())
                })
                .collect()
        }
    }
}

fn owned(quotes: &[(&str, &str)]) -> Vec<(String, String)> {
    let owned = |(url, quote): &(&str, &str)| ((*url).to_owned(), (*quote).to_owned());
    quotes.iter().map(owned).collect()
}

fn stream(pair: DialectPair, wire: &Bytes) -> Bytes {
    let run = convert_all_widths(pair, wire, "citations");
    assert!(run.outcome.succeeded());
    run.out.into()
}

fn native(dialect: Dialect) -> DialectPair {
    DialectPair {
        client: dialect,
        upstream: dialect,
    }
}

/// The same reply from the upstream as a stream.
fn streamed(upstream: Dialect, body: &Value) -> Bytes {
    let reply = handler(native(upstream));
    reply
        .sse_from_json(body.to_string().as_bytes(), 1 << 20)
        .unwrap()
}

/// The reply that a client sees in each combination of JSON and SSE.
fn forms(pair: DialectPair, body: &Value, wire: &Bytes) -> [(&'static str, Value); 4] {
    let json = handler(pair).json(body.to_string().into()).unwrap();
    let unfolded = handler(pair)
        .sse_from_json(body.to_string().as_bytes(), 1 << 20)
        .unwrap();
    let client = native(pair.client);
    [
        ("json", serde_json::from_slice(&json).unwrap()),
        ("unfolded", collect(client, &unfolded)),
        ("collected", collect(pair, wire)),
        ("streamed", collect(client, &stream(pair, wire))),
    ]
}

fn clients_of(upstream: Dialect) -> impl Iterator<Item = DialectPair> {
    TEXT.into_iter()
        .filter(move |client| *client != upstream)
        .map(move |client| DialectPair { client, upstream })
}

/// Rewrite a stream event by event. `None` leaves an event out.
fn edit(wire: &Bytes, change: impl Fn(Value) -> Option<Value>) -> Bytes {
    let events: Vec<_> = payloads(wire).into_iter().filter_map(change).collect();
    sse(&events, Spelling::Named)
}

fn without_annotations(mut value: Value) -> Value {
    match &mut value {
        Value::Object(fields) => {
            if let Some(list) = fields.get_mut("annotations") {
                *list = json!([]);
            }
            for field in fields.values_mut() {
                *field = without_annotations(field.take());
            }
        }
        Value::Array(list) => {
            for item in list {
                *item = without_annotations(item.take());
            }
        }
        _ => {}
    }
    value
}

#[test]
fn citations_quote_the_same_text_in_every_form() {
    let body = cited_reply();
    let complete = streamed(RESPONSES, &body);
    let is_live = |event: &Value| event["type"] == "response.output_text.annotation.added";
    // Providers report sources as events, in the finished item, or both.
    let only_live = edit(&complete, |event| Some(without_annotations(event)));
    let only_done = edit(&complete, |event| (!is_live(&event)).then_some(event));
    assert_ne!(only_live, complete);
    assert_ne!(only_done, complete);
    for wire in [&complete, &only_live, &only_done] {
        for pair in clients_of(RESPONSES) {
            for (form, seen) in forms(pair, &body, wire) {
                let quotes = quotes(pair.client, &seen);
                assert_eq!(quotes, owned(&QUOTES), "{pair:?} {form} {seen}");
            }
        }
    }
}

#[test]
fn citations_from_chat_and_gemini_keep_their_text() {
    let content = "é𝄞 one, ü two";
    let chat = json!({"id":"r1","object":"chat.completion","created":1,"model":"weather",
        "choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant",
            "content":content,"annotations":[
                {"type":"url_citation","url_citation":
                    {"url":"http://a","title":"A","start_index":3,"end_index":6}},
                {"type":"url_citation","url_citation":
                    {"url":"http://b","title":"B","start_index":10,"end_index":13}}]}}]});
    let support = |part: usize, start: usize, end: usize, chunk: usize| {
        json!({"segment":{"partIndex":part,"startIndex":start,"endIndex":end},
            "groundingChunkIndices":[chunk]})
    };
    let gemini = json!({"responseId":"r1","modelVersion":"weather","candidates":[{"index":0,
        "finishReason":"STOP","content":{"role":"model","parts":[{"text":"é𝄞 one, "},
            {"text":"ü two"}]},
        "groundingMetadata":{"webSearchQueries":["rain"],"groundingChunks":[
                {"web":{"uri":"http://a","title":"A"}},{"web":{"uri":"http://b","title":"B"}}],
            "groundingSupports":[support(0, 7, 10, 0), support(1, 3, 6, 1)]}}]});
    for (upstream, body) in [(CHAT, chat), (GEMINI, gemini)] {
        let wire = streamed(upstream, &body);
        for pair in clients_of(upstream) {
            for (form, seen) in forms(pair, &body, &wire) {
                // Messages cites only the results of a search it has seen.
                let sources_in_text = seen.to_string().contains("[A](http://a)");
                if pair.client == MESSAGES && sources_in_text {
                    assert!(quotes(pair.client, &seen).is_empty());
                    assert!(upstream == CHAT || form == "unfolded", "{seen}");
                    continue;
                }
                let expected = owned(&[("http://a", "one"), ("http://b", "two")]);
                assert_eq!(
                    quotes(pair.client, &seen),
                    expected,
                    "{pair:?} {form} {seen}"
                );
            }
        }
    }
}

/// Gemini reports a search after the answer. Text that was already sent can
/// not be cited any more, so its sources follow as links.
#[test]
fn sources_that_arrive_after_the_text_become_links() {
    let chunk = |candidate: Value| json!({"responseId":"r1","modelVersion":"weather","candidates":[candidate]});
    let part = |text: &str| json!({"index":0,"content":{"role":"model","parts":[{"text":text}]}});
    let mut last = part("");
    last["finishReason"] = json!("STOP");
    last["groundingMetadata"] = json!({"webSearchQueries":["rain"],
        "groundingChunks":[{"web":{"uri":"http://a","title":"A"}}],
        "groundingSupports":[{"segment":{"startIndex":7,"endIndex":10},
            "groundingChunkIndices":[0]}]});
    let events = [chunk(part("é𝄞 o")), chunk(part("ne")), chunk(last)];
    let wire = sse(&events, Spelling::Plain);
    for pair in clients_of(GEMINI) {
        let seen = collect(native(pair.client), &stream(pair, &wire));
        if pair.client != MESSAGES {
            assert_eq!(quotes(pair.client, &seen), owned(&[("http://a", "one")]));
            continue;
        }
        let kinds: Vec<_> = all(&seen["content"]).map(|b| string(&b["type"])).collect();
        assert_eq!(kinds, ["text", "server_tool_use", "web_search_tool_result"]);
        assert_eq!(seen["content"][0]["text"], "é𝄞 one\n\n[A](http://a)");
        let whole = collect(pair, &wire);
        assert_eq!(quotes(MESSAGES, &whole), owned(&[("http://a", "one")]));
    }
}

/// A source that is only named after its message ended still arrives, and no
/// empty text block is made for it.
#[test]
fn a_source_named_after_its_message_is_not_lost() {
    let body = responses_reply(json!([
        search(),
        message(
            "m1",
            json!([output_text("é one", json!([cite("http://a", 2, 5)]))])
        ),
    ]));
    let wire = edit(&streamed(RESPONSES, &body), |event| {
        match event["type"].as_str().unwrap() {
            "response.output_text.annotation.added" => None,
            "response.completed" => Some(event),
            _ => Some(without_annotations(event)),
        }
    });
    for pair in clients_of(RESPONSES) {
        let seen = collect(native(pair.client), &stream(pair, &wire));
        let quotes = quotes(pair.client, &seen);
        if pair.client == MESSAGES {
            assert_eq!(quotes, []);
            assert_eq!(seen["content"][3]["text"], "\n\n[http://a](http://a)");
        } else {
            assert_eq!(quotes, owned(&[("http://a", "one")]), "{seen}");
        }
    }
}

/// Messages citations have no positions in the answer, and none are made up.
#[test]
fn unknown_positions_stay_unknown() {
    let body = json!({"id":"r1","type":"message","role":"assistant","model":"weather",
        "stop_reason":"end_turn","stop_sequence":null,
        "usage":{"input_tokens":1,"output_tokens":2},"content":[{"type":"text","text":"é one",
            "citations":[{"type":"web_search_result_location","url":"http://a","title":"A",
                "encrypted_index":"i","cited_text":"rain"}]}]});
    let wire = streamed(MESSAGES, &body);
    for pair in clients_of(MESSAGES) {
        for (form, seen) in forms(pair, &body, &wire) {
            let seen = seen.to_string();
            assert!(seen.contains("http://a"), "{pair:?} {form} {seen}");
            for key in ["start_index", "end_index", "groundingSupports"] {
                assert!(!seen.contains(key), "{pair:?} {form} {seen}");
            }
        }
    }
}

#[test]
fn a_search_reads_the_same_in_every_form() {
    let answer = r#"{"sky":"grau 🌧"}"#;
    let body = responses_reply(json!([
        search(),
        page_visit(),
        message("m1", json!([output_text(answer, json!([]))])),
        {"type":"function_call","id":"fc1","call_id":"c1","name":"forecast",
            "arguments":"{\"city\":\"Bay\"}","status":"completed"},
    ]));
    let wire = streamed(RESPONSES, &body);
    let visit = format!("[Opened web page: {PAGE}]");
    for pair in clients_of(RESPONSES) {
        for (form, seen) in forms(pair, &body, &wire) {
            let context = format!("{pair:?} {form} {seen}");
            match pair.client {
                CHAT => {
                    // A format that the client asked for stays intact.
                    let message = &seen["choices"][0]["message"];
                    assert_eq!(message["content"], answer, "{context}");
                    assert_eq!(message["tool_calls"][0]["id"], "c1", "{context}");
                }
                MESSAGES => {
                    let content = &seen["content"];
                    assert_eq!(content[0]["input"], json!({"query":"rain"}), "{context}");
                    assert_eq!(content[1]["tool_use_id"], content[0]["id"], "{context}");
                    assert_eq!(
                        content[1]["content"][0]["url"], "http://uncited",
                        "{context}"
                    );
                    assert_eq!(content[2]["text"], *visit, "{context}");
                    assert_eq!(content[3]["text"], answer, "{context}");
                    assert_eq!(content[4]["id"], "c1", "{context}");
                    // Opening a page is not a search.
                    let count = &seen["usage"]["server_tool_use"]["web_search_requests"];
                    assert_eq!(*count, 1, "{context}");
                }
                _ => {
                    let candidate = &seen["candidates"][0];
                    let sources = json!({"webSearchQueries":["rain"],"groundingChunks":[
                        {"web":{"uri":"http://uncited","title":"http://uncited"}}]});
                    assert_eq!(candidate["groundingMetadata"], sources, "{context}");
                    let parts = &candidate["content"]["parts"];
                    let text = all(parts).filter_map(|part| part["text"].as_str());
                    let text: String = text.collect();
                    assert_eq!(text, format!("{visit}{answer}"), "{context}");
                }
            }
        }
    }
}

const ANSWER: &str = r#"{"sky":"grau 🌧","wind":3}"#;

/// Two searches at once, one that fails and one that the reply does not wait
/// for, around an answer in JSON that has a citation inside.
fn messages_reply() -> Value {
    let search = |id: &str, query: &str| {
        json!({"type":"server_tool_use","id":id,"name":"web_search",
            "input":{"query":query}})
    };
    let result = |id: &str, content: Value| json!({"type":"web_search_tool_result","tool_use_id":id,"content":content});
    let page = |url: &str| {
        json!({"type":"web_search_result","url":url,"title":url,"encrypted_content":"secret",
            "page_age":null})
    };
    let (start, rest) = ANSWER.split_at(8);
    let (cited, end) = rest.split_at(rest.find("🌧").unwrap() + "🌧".len());
    json!({"id":"r1","type":"message","role":"assistant","model":"weather",
    "stop_reason":"tool_use","stop_sequence":null,
    "usage":{"input_tokens":3,"output_tokens":4,
        "server_tool_use":{"web_search_requests":3}},
    "content":[
        search("srvtoolu_a", "rain"),
        search("srvtoolu_b", "wind"),
        result("srvtoolu_b", json!([page("http://b")])),
        result("srvtoolu_a", json!([page("http://a"), page("http://uncited"),
            page("http://a")])),
        {"type":"text","text":start},
        {"type":"text","text":cited,"citations":[{"type":"web_search_result_location",
            "url":"http://a","title":"http://a","encrypted_index":"i","cited_text":"grau"}]},
        {"type":"text","text":end},
        search("srvtoolu_c", "snow"),
        result("srvtoolu_c", json!({"type":"web_search_tool_result_error",
            "error_code":"max_uses_exceeded"})),
        {"type":"tool_use","id":"c1","name":"forecast","input":{"city":"Bay"}},
        search("srvtoolu_d", "hail"),
    ]})
}

/// Write the input of tools in pieces, like the provider does.
fn with_split_inputs(wire: &Bytes) -> Bytes {
    let mut events = Vec::new();
    for event in payloads(wire) {
        let Some(input) = event["delta"]["partial_json"].as_str() else {
            events.push(event);
            continue;
        };
        let (start, end) = input.split_at(input.len() / 2);
        for part in [start, end] {
            let mut event = event.clone();
            event["delta"]["partial_json"] = json!(part);
            events.push(event);
        }
    }
    sse(&events, Spelling::Named)
}

#[test]
fn messages_searches_stay_out_of_a_json_answer() {
    let body = messages_reply();
    let wire = with_split_inputs(&streamed(MESSAGES, &body));
    for pair in clients_of(MESSAGES) {
        for (form, seen) in forms(pair, &body, &wire) {
            let context = format!("{pair:?} {form} {seen}");
            assert!(!context.contains("[Web search"), "{context}");
            assert!(!context.contains("secret"), "{context}");
            match pair.client {
                CHAT => {
                    let message = &seen["choices"][0]["message"];
                    assert_eq!(message["content"], ANSWER, "{context}");
                    let calls = &message["tool_calls"];
                    assert_eq!(calls.as_array().unwrap().len(), 1, "{context}");
                    assert_eq!(calls[0]["id"], "c1", "{context}");
                    let sources = all(&message["annotations"]);
                    let sources = sources.map(|entry| &entry["url_citation"]["url"]);
                    assert_eq!(sources.collect::<Vec<_>>(), ["http://a"], "{context}");
                }
                RESPONSES => {
                    let search = |id: &str, status: &str, query: &str, urls: &[&str]| {
                        let sources = urls.iter().map(|url| json!({"type":"url","url":url}));
                        json!({"type":"web_search_call","id":id,"status":status,
                            "action":{"type":"search","query":query,"queries":[query],
                                "sources":sources.collect::<Vec<_>>()}})
                    };
                    let output = &seen["output"];
                    let searches = all(output).filter(|item| item["type"] == "web_search_call");
                    let expected = [
                        search("ws_srvtoolu_b", "completed", "wind", &["http://b"]),
                        search(
                            "ws_srvtoolu_a",
                            "completed",
                            "rain",
                            &["http://a", "http://uncited"],
                        ),
                        search("ws_srvtoolu_c", "failed", "snow", &[]),
                        search("ws_srvtoolu_d", "failed", "hail", &[]),
                    ];
                    assert_eq!(searches.cloned().collect::<Vec<_>>(), expected, "{context}");
                    let kinds: Vec<_> = all(output).map(|item| string(&item["type"])).collect();
                    let (search, text) = ("web_search_call", "message");
                    let expected = [search, search, text, text, text, search];
                    assert_eq!(kinds[..6], expected, "{context}");
                    assert_eq!(kinds[6..], ["function_call", search], "{context}");
                    let parts = all(output).flat_map(|item| all(&item["content"]));
                    let parts: Vec<_> = parts.collect();
                    let text: String = parts.iter().map(|part| string(&part["text"])).collect();
                    assert_eq!(text, ANSWER, "{context}");
                    let source = &parts[1]["annotations"][0]["url"];
                    assert_eq!(source, "http://a", "{context}");
                }
                _ => {
                    let candidate = &seen["candidates"][0];
                    let parts = &candidate["content"]["parts"];
                    let text = all(parts).filter_map(|part| part["text"].as_str());
                    assert_eq!(text.collect::<String>(), ANSWER, "{context}");
                    let calls = all(parts).filter_map(|part| part.get("functionCall"));
                    let calls: Vec<_> = calls.map(|call| &call["id"]).collect();
                    assert_eq!(calls, ["c1"], "{context}");
                    let metadata = &candidate["groundingMetadata"];
                    let queries = json!(["wind", "rain", "snow", "hail"]);
                    assert_eq!(metadata["webSearchQueries"], queries, "{context}");
                    let chunks = all(&metadata["groundingChunks"]);
                    let chunks: Vec<_> = chunks.map(|chunk| &chunk["web"]["uri"]).collect();
                    let expected = ["http://b", "http://a", "http://uncited"];
                    assert_eq!(chunks, expected, "{context}");
                }
            }
        }
    }
}

/// The reply can end while the model still writes the query.
#[test]
fn a_search_that_is_cut_off_is_a_partial_stop() {
    let events = |stop: &str, query: &str, is_marked: bool| {
        let mut events = [
            json!({"type":"message_start","message":{"id":"r1","type":"message",
                "role":"assistant","model":"weather","content":[],
                "usage":{"input_tokens":3,"output_tokens":0}}}),
            json!({"type":"content_block_start","index":0,"content_block":
                {"type":"server_tool_use","id":"srvtoolu_a","name":"web_search","input":{}}}),
            json!({"type":"content_block_delta","index":0,"delta":
                {"type":"input_json_delta","partial_json":query}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"message_delta","delta":{"stop_reason":stop},
                "usage":{"output_tokens":4}}),
            json!({"type":"message_stop"}),
        ];
        if is_marked {
            events[3]["incomplete"] = true.into();
        }
        sse(&events, Spelling::Named)
    };
    let cut = r#"{"query":"ra"#;
    for pair in clients_of(MESSAGES) {
        let wire = events("max_tokens", cut, false);
        let seen = collect(native(pair.client), &stream(pair, &wire));
        assert!(!seen.to_string().contains("[Web search"), "{seen}");
        if pair.client == RESPONSES {
            assert_eq!(seen["output"][0]["status"], "failed", "{seen}");
        }
        // Without such a reason the input is broken.
        let wire = events("end_turn", cut, false);
        let run = convert_all_widths(pair, &wire, "a broken query");
        assert!(run.error.is_some() && !run.outcome.succeeded());
        // The provider can also say it of the search alone.
        let wire = events("end_turn", cut, true);
        let run = convert_all_widths(pair, &wire, "an unfinished query");
        assert!(run.error.is_none() && run.outcome.succeeded());
    }
    // Even with a whole query it is not one of the complete blocks.
    for query in [cut, r#"{"query":"rain"}"#] {
        let wire = events("end_turn", query, true);
        let kept = collect(native(MESSAGES), &wire);
        assert_eq!(kept["content"], json!([]), "{kept}");
        let block = &kept["incomplete_content"][0];
        assert_eq!(block["type"], "server_tool_use", "{kept}");
        assert_eq!(block["partial_json"], query, "{kept}");
        // The stream made from it means the same as the first one.
        let body = kept.to_string();
        let again = handler(native(MESSAGES)).sse_from_json(body.as_bytes(), 1 << 20);
        let again = again.unwrap();
        for pair in clients_of(MESSAGES) {
            let [first, again] = [&wire, &again].map(|wire| bridges::collect_ample(pair, wire));
            assert_eq!(first, again, "{pair:?}");
        }
    }
}

/// What the library writes as a search has to convert again when the client
/// sends it back, or the conversation ends after one turn.
#[test]
fn a_search_does_not_end_the_conversation() {
    let gemini = json!({"responseId":"r1","modelVersion":"weather","candidates":[{"index":0,
        "finishReason":"STOP","content":{"role":"model","parts":[{"text":ANSWER},
            {"functionCall":{"id":"c1","name":"forecast","args":{"city":"Bay"}}}]},
        "groundingMetadata":{"webSearchQueries":["rain"],"groundingChunks":[
            {"web":{"uri":"http://a","title":"http://a"}}]}}]});
    for (upstream, body) in [(MESSAGES, messages_reply()), (GEMINI, gemini)] {
        let wire = streamed(upstream, &body);
        let pair = DialectPair {
            client: RESPONSES,
            upstream,
        };
        for (form, seen) in forms(pair, &body, &wire) {
            let mut input = vec![json!({"role":"user","content":"hi"})];
            input.extend(all(&seen["output"]).cloned());
            input.push(json!({"type":"function_call_output","call_id":"c1","output":"3"}));
            let next = json!({"model":"weather","input":input});
            let facts = koaiu_dialect::web_search::text_request_facts(RESPONSES, &next).unwrap();
            assert_eq!(facts.native_dialect, None);
            for target in clients_of(RESPONSES).map(|pair| pair.client) {
                let pair = DialectPair {
                    client: RESPONSES,
                    upstream: target,
                };
                let sent = pair.request(&next.to_string().into()).unwrap();
                let sent = String::from_utf8(sent.body().to_vec()).unwrap();
                let search = "[Web search: rain]\\n- [http://a](http://a)";
                assert_eq!(sent.matches(search).count(), 1, "{form} {sent}");
                // The result stays the last word, wherever the search was named.
                let body: Value = serde_json::from_str(&sent).unwrap();
                let turns = all(body.get("messages").unwrap_or(&body["contents"]));
                let role = if target == CHAT { "tool" } else { "user" };
                assert_eq!(turns.last().unwrap()["role"], role, "{form} {sent}");
                assert_eq!(
                    sent.contains("[Web search without a result: snow]"),
                    upstream == MESSAGES
                );
            }
        }
    }
    // Only the provider knows what the model read on a page.
    let next = json!({"model":"weather","input":[{"role":"user","content":"hi"}, page_visit()]});
    let facts = koaiu_dialect::web_search::text_request_facts(RESPONSES, &next).unwrap();
    assert_eq!(facts.native_dialect, Some(RESPONSES));
    for upstream in [CHAT, MESSAGES, GEMINI] {
        let pair = DialectPair {
            client: RESPONSES,
            upstream,
        };
        let error = pair.request(&next.to_string().into()).unwrap_err();
        assert_eq!(error.diagnostic(RESPONSES, upstream).path, "/input/1");
    }
}

/// The other direction has a native form for a failure as well.
#[test]
fn a_failed_search_is_not_an_empty_one() {
    let mut failed = search();
    failed["status"] = json!("failed");
    failed["action"]["sources"] = json!([]);
    let body = responses_reply(json!([failed]));
    let pair = DialectPair {
        client: MESSAGES,
        upstream: RESPONSES,
    };
    for (form, seen) in forms(pair, &body, &streamed(RESPONSES, &body)) {
        let expected = json!({"type":"web_search_tool_result_error","error_code":"unavailable"});
        assert_eq!(seen["content"][1]["content"], expected, "{form} {seen}");
    }
}
