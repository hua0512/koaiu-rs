//! One reply described without a protocol, with a writer and a strict reader
//! for each text format. The readers reject output that breaks its protocol.
use bytes::Bytes;
use koaiu_dialect::{Dialect, DialectPair, ResponseOptions, ResponseTranslator};
use serde_json::{Map, Value, json};

pub const CHAT: Dialect = Dialect::OpenAiChatCompletions;
pub const RESPONSES: Dialect = Dialect::OpenAiResponses;
pub const MESSAGES: Dialect = Dialect::AnthropicMessages;
pub const GEMINI: Dialect = Dialect::GeminiGenerateContent;
pub const TEXT: [Dialect; 4] = [CHAT, RESPONSES, MESSAGES, GEMINI];
const CREATED: u64 = 1_750_000_000;

pub fn pairs() -> impl Iterator<Item = DialectPair> {
    TEXT.into_iter()
        .flat_map(|client| TEXT.map(|upstream| DialectPair { client, upstream }))
}

#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Thought(String),
    Text(String),
    Call {
        id: String,
        name: String,
        arguments: String,
    },
}

pub fn thought(text: &str) -> Part {
    Part::Thought(text.into())
}

pub fn text(text: &str) -> Part {
    Part::Text(text.into())
}

pub fn call(id: &str, name: &str, arguments: &str) -> Part {
    Part::Call {
        id: id.into(),
        name: name.into(),
        arguments: arguments.into(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stop {
    End,
    Tools,
    Length,
    Filter,
    /// The reply says that it failed.
    Failed,
}

/// Input and output are inclusive of the cached and reasoning tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Usage {
    pub input: u64,
    pub cached: u64,
    pub output: u64,
    pub reasoning: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Reply {
    pub id: String,
    pub model: String,
    pub parts: Vec<Part>,
    pub stop: Stop,
    pub usage: Option<Usage>,
}

pub fn reply(parts: impl Into<Vec<Part>>, stop: Stop) -> Reply {
    Reply {
        id: "r1".into(),
        model: "weather".into(),
        parts: parts.into(),
        stop,
        usage: Some(Usage {
            input: 20,
            cached: 5,
            output: 9,
            reasoning: 0,
        }),
    }
}

/// The tools exist in the request so that their names can be restored.
fn request(client: Dialect) -> Bytes {
    let schema = json!({"type":"object","properties":{
        "city":{"type":"string"},"days":{"type":"integer"},"path":{"type":"string"}}});
    let names = ["forecast", "tides", "Read"];
    let body = match client {
        CHAT => json!({"model":"weather","messages":[{"role":"user","content":"hi"}],
            "tools":names.map(|name| json!({"type":"function",
                "function":{"name":name,"parameters":schema}}))}),
        RESPONSES => json!({"model":"weather","input":"hi","tools":names.map(|name|
            json!({"type":"function","name":name,"parameters":schema}))}),
        MESSAGES => json!({"model":"weather","max_tokens":64,
            "messages":[{"role":"user","content":"hi"}],
            "tools":names.map(|name| json!({"name":name,"input_schema":schema}))}),
        _ => json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}],
            "tools":[{"functionDeclarations":names.map(|name|
                json!({"name":name,"parameters":schema}))}]}),
    };
    Bytes::from(body.to_string())
}

/// The single-use reply handler for a request with tools.
pub fn handler(pair: DialectPair) -> ResponseTranslator {
    let options = koaiu_dialect::RequestOptions::default().with_model("weather");
    let sent = pair
        .request_with_options(&request(pair.client), &options)
        .unwrap();
    let options = ResponseOptions::default().with_created_at(CREATED);
    sent.into_parts().1.with_options(options)
}

/// Whether the reply ended inside these arguments.
pub fn is_cut_off(arguments: &str) -> bool {
    serde_json::from_str::<Value>(arguments).is_err()
}

/// Whole Messages replies leave the input of an unfinished call empty.
fn arguments_value(arguments: &str) -> Value {
    serde_json::from_str(arguments).unwrap_or(json!({}))
}

fn stop_name(dialect: Dialect, stop: Stop) -> &'static str {
    let names = match dialect {
        CHAT => ["stop", "tool_calls", "length", "content_filter"],
        MESSAGES => ["end_turn", "tool_use", "max_tokens", "refusal"],
        GEMINI => ["STOP", "STOP", "MAX_TOKENS", "SAFETY"],
        _ => ["completed", "completed", "incomplete", "incomplete"],
    };
    names[stop as usize]
}

fn usage_value(dialect: Dialect, usage: Usage) -> Value {
    let Usage {
        input,
        cached,
        output,
        reasoning,
    } = usage;
    match dialect {
        CHAT => json!({"prompt_tokens":input,"completion_tokens":output,
            "total_tokens":input+output,"prompt_tokens_details":{"cached_tokens":cached},
            "completion_tokens_details":{"reasoning_tokens":reasoning}}),
        RESPONSES => json!({"input_tokens":input,"output_tokens":output,
            "total_tokens":input+output,"input_tokens_details":{"cached_tokens":cached},
            "output_tokens_details":{"reasoning_tokens":reasoning}}),
        MESSAGES => json!({"input_tokens":input-cached,"output_tokens":output,
            "cache_read_input_tokens":cached,"cache_creation_input_tokens":0}),
        _ => json!({"promptTokenCount":input,"cachedContentTokenCount":cached,
            "candidatesTokenCount":output-reasoning,"thoughtsTokenCount":reasoning,
            "totalTokenCount":input+output}),
    }
}

/// Finished output item, block or part in the given format.
fn part_value(dialect: Dialect, index: usize, part: &Part) -> Value {
    match (dialect, part) {
        (RESPONSES, Part::Thought(text)) => json!({"type":"reasoning","id":format!("i{index}"),
            "summary":[{"type":"summary_text","text":text}]}),
        (RESPONSES, Part::Text(text)) => json!({"type":"message","id":format!("i{index}"),
            "role":"assistant","status":"completed",
            "content":[{"type":"output_text","text":text,"annotations":[]}]}),
        (
            RESPONSES,
            Part::Call {
                id,
                name,
                arguments,
            },
        ) => json!({"type":"function_call",
            "id":format!("i{index}"),"call_id":id,"name":name,"arguments":arguments,
            "status":if is_cut_off(arguments) { "incomplete" } else { "completed" }}),
        (MESSAGES, Part::Thought(text)) => {
            json!({"type":"thinking","thinking":text,"signature":""})
        }
        (MESSAGES, Part::Text(text)) => json!({"type":"text","text":text}),
        (
            MESSAGES,
            Part::Call {
                id,
                name,
                arguments,
            },
        ) => json!({"type":"tool_use","id":id,
            "name":name,"input":arguments_value(arguments)}),
        (GEMINI, Part::Thought(text)) => json!({"text":text,"thought":true}),
        (GEMINI, Part::Text(text)) => json!({"text":text}),
        (
            GEMINI,
            Part::Call {
                id,
                name,
                arguments,
            },
        ) => json!({"functionCall":{"id":id,
            "name":name,"args":arguments_value(arguments)}}),
        _ => unreachable!("Chat has no output items"),
    }
}

/// GenerateContent has no form for an unfinished call in a whole reply.
fn is_cut_off_call(part: &Part) -> bool {
    matches!(part, Part::Call { arguments, .. } if is_cut_off(arguments))
}

/// The complete JSON body an upstream would send.
pub fn whole(dialect: Dialect, reply: &Reply) -> Value {
    let Reply {
        id, model, stop, ..
    } = reply;
    let reason = stop_name(dialect, *stop);
    let items: Vec<Value> = if dialect == CHAT {
        Vec::new()
    } else {
        let parts = reply.parts.iter().enumerate();
        parts
            .filter(|(_, part)| dialect != GEMINI || !is_cut_off_call(part))
            .map(|(i, part)| part_value(dialect, i, part))
            .collect()
    };
    let mut body = match dialect {
        CHAT => {
            let mut message = json!({"role":"assistant","content":null});
            let mut append = |field: &str, text: &str| {
                let old = message[field].as_str().unwrap_or_default().to_owned();
                message[field] = (old + text).into();
            };
            for part in &reply.parts {
                match part {
                    Part::Thought(text) => append("reasoning_content", text),
                    Part::Text(text) => append("content", text),
                    Part::Call { .. } => {}
                }
            }
            let calls: Vec<_> = reply
                .parts
                .iter()
                .filter_map(|part| match part {
                    Part::Call {
                        id,
                        name,
                        arguments,
                    } => Some(json!({"id":id,"type":"function",
                        "function":{"name":name,"arguments":arguments}})),
                    _ => None,
                })
                .collect();
            if !calls.is_empty() {
                message["tool_calls"] = calls.into();
            }
            json!({"id":id,"object":"chat.completion","created":CREATED,"model":model,
                "choices":[{"index":0,"message":message,"finish_reason":reason}]})
        }
        RESPONSES => json!({"id":id,"object":"response","created_at":CREATED,"model":model,
            "status":reason,"output":items}),
        MESSAGES => json!({"id":id,"type":"message","role":"assistant","model":model,
            "content":items,"stop_reason":reason,"stop_sequence":null}),
        _ => json!({"responseId":id,"modelVersion":model,"candidates":[{"index":0,
            "content":{"role":"model","parts":items},"finishReason":reason}]}),
    };
    if dialect == RESPONSES && reason == "incomplete" {
        let filtered = *stop == Stop::Filter;
        body["incomplete_details"] = json!({"reason":
            if filtered { "content_filter" } else { "max_output_tokens" }});
    }
    if let Some(usage) = reply.usage {
        let field = if dialect == GEMINI {
            "usageMetadata"
        } else {
            "usage"
        };
        body[field] = usage_value(dialect, usage);
    }
    body
}

/// Equivalent ways for a provider to send the same reply.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    /// Deltas of this many characters. Consecutive calls take turns.
    Deltas(usize),
    /// Each part arrives complete, without deltas where the format allows it.
    Eager,
    /// Responses sends its output only in the terminal event. The other
    /// formats have no such event, so this is the same as `Eager` for them.
    Late,
}

fn pieces(text: &str, shape: Shape) -> Vec<String> {
    let size = match shape {
        Shape::Deltas(size) => size,
        Shape::Eager | Shape::Late => usize::MAX,
    };
    let chars: Vec<char> = text.chars().collect();
    chars.chunks(size).map(|c| c.iter().collect()).collect()
}

/// Groups of parts that a provider sends at the same time.
fn groups(parts: &[Part]) -> Vec<Vec<(usize, &Part)>> {
    let mut groups: Vec<Vec<(usize, &Part)>> = Vec::new();
    for entry in parts.iter().enumerate() {
        let is_call = |part: &Part| matches!(part, Part::Call { .. });
        match groups.last_mut() {
            Some(group) if is_call(entry.1) && is_call(group[0].1) => group.push(entry),
            _ => groups.push(vec![entry]),
        }
    }
    groups
}

fn content(part: &Part) -> &str {
    match part {
        Part::Thought(text) | Part::Text(text) => text,
        Part::Call { arguments, .. } => arguments,
    }
}

/// Deltas of a group in the order they arrive.
fn turns(group: &[(usize, &Part)], shape: Shape) -> Vec<(usize, String)> {
    let queues: Vec<_> = group
        .iter()
        .map(|(index, part)| (*index, pieces(content(part), shape)))
        .collect();
    let longest = queues.iter().map(|(_, q)| q.len()).max().unwrap_or(0);
    (0..longest)
        .flat_map(|turn| {
            queues
                .iter()
                .filter_map(move |(index, q)| Some((*index, q.get(turn)?.clone())))
        })
        .collect()
}

/// The events of a reply up to its terminal. `Value::Null` is `[DONE]`.
pub fn body_events(dialect: Dialect, reply: &Reply, shape: Shape) -> Vec<Value> {
    let Reply { id, model, .. } = reply;
    let eager = !matches!(shape, Shape::Deltas(_));
    let mut events = Vec::new();
    match dialect {
        CHAT => {
            let chunk = |delta: Value| {
                json!({"id":id,"object":"chat.completion.chunk","created":CREATED,"model":model,
                    "choices":[{"index":0,"delta":delta,"finish_reason":null}]})
            };
            events.push(chunk(json!({"role":"assistant","content":""})));
            let mut order = Vec::new();
            for group in groups(&reply.parts) {
                for (index, part) in &group {
                    if let Part::Call {
                        id,
                        name,
                        arguments,
                    } = part
                    {
                        order.push(*index);
                        let sent = if eager { arguments.as_str() } else { "" };
                        events.push(chunk(json!({"tool_calls":[{"index":order.len()-1,"id":id,
                            "type":"function","function":{"name":name,"arguments":sent}}]})));
                    }
                }
                for (index, piece) in turns(&group, shape) {
                    match &reply.parts[index] {
                        Part::Thought(_) => events.push(chunk(json!({"reasoning_content":piece}))),
                        Part::Text(_) => events.push(chunk(json!({"content":piece}))),
                        Part::Call { .. } if eager => {}
                        Part::Call { .. } => {
                            let slot = order.iter().position(|i| *i == index);
                            events.push(chunk(json!({"tool_calls":[{"index":slot,
                                "function":{"arguments":piece}}]})));
                        }
                    }
                }
            }
        }
        RESPONSES => {
            events.push(
                json!({"type":"response.created","response":{"id":id,"object":"response",
                "created_at":CREATED,"model":model,"status":"in_progress","output":[]}}),
            );
            if matches!(shape, Shape::Late) {
                return events;
            }
            for group in groups(&reply.parts) {
                for (index, part) in &group {
                    let mut item = part_value(RESPONSES, *index, part);
                    let field = match part {
                        Part::Thought(_) => "summary",
                        Part::Text(_) => "content",
                        Part::Call { .. } => "arguments",
                    };
                    item[field] = match part {
                        Part::Call { .. } => json!(""),
                        _ => json!([]),
                    };
                    item["status"] = "in_progress".into();
                    events.push(json!({"type":"response.output_item.added",
                        "output_index":index,"item":item}));
                }
                for (index, piece) in turns(&group, shape) {
                    if eager {
                        break;
                    }
                    let (kind, field) = match &reply.parts[index] {
                        Part::Thought(_) => ("reasoning_summary_text", "summary_index"),
                        Part::Text(_) => ("output_text", "content_index"),
                        Part::Call { .. } => ("function_call_arguments", ""),
                    };
                    let mut event = json!({"type":format!("response.{kind}.delta"),
                        "output_index":index,"item_id":format!("i{index}"),"delta":piece});
                    if !field.is_empty() {
                        event[field] = 0.into();
                    }
                    events.push(event);
                }
                // Later calls can finish first.
                for (index, part) in group.iter().rev() {
                    events.push(
                        json!({"type":"response.output_item.done","output_index":index,
                        "item":part_value(RESPONSES, *index, part)}),
                    );
                }
            }
        }
        MESSAGES => {
            let mut message = json!({"id":id,"type":"message","role":"assistant",
                "model":model,"content":[],"stop_reason":null});
            if let Some(usage) = reply.usage {
                message["usage"] = usage_value(MESSAGES, usage);
                message["usage"]["output_tokens"] = 0.into();
            }
            events.push(json!({"type":"message_start","message":message}));
            for group in groups(&reply.parts) {
                for (index, part) in &group {
                    let mut block = part_value(MESSAGES, *index, part);
                    match part {
                        _ if eager => {}
                        Part::Thought(_) => block["thinking"] = "".into(),
                        Part::Text(_) => block["text"] = "".into(),
                        Part::Call { .. } => block["input"] = json!({}),
                    }
                    events.push(json!({"type":"content_block_start","index":index,
                        "content_block":block}));
                }
                for (index, piece) in turns(&group, shape) {
                    if eager {
                        break;
                    }
                    let (kind, field) = match &reply.parts[index] {
                        Part::Thought(_) => ("thinking_delta", "thinking"),
                        Part::Text(_) => ("text_delta", "text"),
                        Part::Call { .. } => ("input_json_delta", "partial_json"),
                    };
                    let mut delta = json!({"type":kind});
                    delta[field] = piece.into();
                    events.push(json!({"type":"content_block_delta","index":index,"delta":delta}));
                }
                for (index, _) in group.iter().rev() {
                    events.push(json!({"type":"content_block_stop","index":index}));
                }
            }
        }
        _ => {
            for (index, part) in reply.parts.iter().enumerate() {
                if let Part::Call {
                    id: call_id,
                    name,
                    arguments,
                } = part
                    && is_cut_off(arguments)
                {
                    events.push(json!({"responseId":id,"modelVersion":model,"candidates":[{
                        "index":0,"content":{"role":"model","parts":[{"functionCall":{
                            "id":call_id,"name":name,"willContinue":true,"partialArgs":[{
                                "jsonPath":"$.city","stringValue":"B","willContinue":true}]}}]}}]}));
                    continue;
                }
                let sent = match part {
                    Part::Call { .. } => vec![part.clone()],
                    Part::Text(t) => pieces(t, shape).into_iter().map(Part::Text).collect(),
                    Part::Thought(t) => pieces(t, shape).into_iter().map(Part::Thought).collect(),
                };
                for part in sent {
                    events.push(json!({"responseId":id,"modelVersion":model,"candidates":[{
                        "index":0,"content":{"role":"model",
                            "parts":[part_value(GEMINI, index, &part)]}}]}));
                }
            }
        }
    }
    events
}

/// The events that end a reply.
pub fn terminal_events(dialect: Dialect, reply: &Reply) -> Vec<Value> {
    let Reply {
        id, model, stop, ..
    } = reply;
    let reason = stop_name(dialect, *stop);
    match dialect {
        CHAT => {
            let chunk = |choices: Value| {
                json!({"id":id,"object":"chat.completion.chunk","created":CREATED,"model":model,
                    "choices":choices})
            };
            let mut events = vec![chunk(
                json!([{"index":0,"delta":{},"finish_reason":reason}]),
            )];
            if let Some(usage) = reply.usage {
                let mut last = chunk(json!([]));
                last["usage"] = usage_value(CHAT, usage);
                events.push(last);
            }
            events.push(Value::Null);
            events
        }
        RESPONSES => vec![json!({"type":format!("response.{reason}"),
            "response":whole(RESPONSES, reply)})],
        MESSAGES => {
            let mut delta = json!({"type":"message_delta",
                "delta":{"stop_reason":reason,"stop_sequence":null}});
            if let Some(usage) = reply.usage {
                delta["usage"] = json!({"output_tokens":usage.output});
            }
            vec![delta, json!({"type":"message_stop"})]
        }
        _ => {
            let mut last = json!({"responseId":id,"modelVersion":model,"candidates":[{
                "index":0,"content":{"role":"model","parts":[]},"finishReason":reason}]});
            if let Some(usage) = reply.usage {
                last["usageMetadata"] = usage_value(GEMINI, usage);
            }
            vec![last]
        }
    }
}

pub fn events(dialect: Dialect, reply: &Reply, shape: Shape) -> Vec<Value> {
    let mut events = body_events(dialect, reply, shape);
    events.extend(terminal_events(dialect, reply));
    events
}

/// Equivalent SSE spellings of the same events.
#[derive(Clone, Copy, Debug)]
pub enum Spelling {
    /// `data: {..}` with LF.
    Plain,
    /// Named events, CRLF and no space after the colon.
    Named,
    /// Comments between events, extra fields and payloads over several lines.
    Spread,
    /// A blank line that does not end like the line before it. Relays that
    /// write only one of the two cause this.
    Mixed,
}

pub const SPELLINGS: [Spelling; 4] = [
    Spelling::Plain,
    Spelling::Named,
    Spelling::Spread,
    Spelling::Mixed,
];

pub fn sse(events: &[Value], spelling: Spelling) -> Bytes {
    let mut out = String::new();
    for (at, event) in events.iter().enumerate() {
        let data = match event {
            Value::Null => "[DONE]".to_owned(),
            event => event.to_string(),
        };
        let name = event["type"].as_str();
        match spelling {
            Spelling::Plain => out.push_str(&format!("data: {data}\n\n")),
            Spelling::Mixed => {
                let (line, blank) = [("\n", "\r\n"), ("\r\n", "\n")][at % 2];
                out.push_str(&format!("data: {data}{line}{blank}"));
            }
            Spelling::Named => {
                if let Some(name) = name {
                    out.push_str(&format!("event:{name}\r\n"));
                }
                out.push_str(&format!("data:{data}\r\n\r\n"));
            }
            Spelling::Spread => {
                out.push_str(": waiting\n\nid: 7\nretry: 10\n");
                if event.is_null() {
                    out.push_str("data: [DONE]\n\n");
                    continue;
                }
                for line in serde_json::to_string_pretty(event).unwrap().lines() {
                    out.push_str(&format!("data: {line}\n"));
                }
                out.push('\n');
            }
        }
    }
    out.into()
}

fn read_usage(dialect: Dialect, usage: &Value) -> Option<Usage> {
    if usage.is_null() {
        return None;
    }
    let count = |path: &str| usage.pointer(path).and_then(Value::as_u64);
    let total = |path: &str| count(path).unwrap_or_else(|| panic!("no {path} in {usage}"));
    let or_zero = |path: &str| count(path).unwrap_or(0);
    let seen = match dialect {
        CHAT => Usage {
            input: total("/prompt_tokens"),
            cached: or_zero("/prompt_tokens_details/cached_tokens"),
            output: total("/completion_tokens"),
            reasoning: or_zero("/completion_tokens_details/reasoning_tokens"),
        },
        RESPONSES => Usage {
            input: total("/input_tokens"),
            cached: or_zero("/input_tokens_details/cached_tokens"),
            output: total("/output_tokens"),
            reasoning: or_zero("/output_tokens_details/reasoning_tokens"),
        },
        MESSAGES => {
            let cached = or_zero("/cache_read_input_tokens");
            Usage {
                input: total("/input_tokens") + cached + or_zero("/cache_creation_input_tokens"),
                cached,
                output: total("/output_tokens"),
                reasoning: 0,
            }
        }
        _ => Usage {
            input: total("/promptTokenCount"),
            cached: or_zero("/cachedContentTokenCount"),
            output: or_zero("/candidatesTokenCount") + or_zero("/thoughtsTokenCount"),
            reasoning: or_zero("/thoughtsTokenCount"),
        },
    };
    Some(seen)
}

fn read_stop(dialect: Dialect, reason: &str, has_calls: bool) -> Stop {
    match (dialect, reason) {
        (CHAT, "stop") | (MESSAGES, "end_turn") => Stop::End,
        (CHAT, "tool_calls") | (MESSAGES, "tool_use") => Stop::Tools,
        // These formats show tool use only through the calls themselves.
        (GEMINI, "STOP") | (RESPONSES, "completed") => {
            if has_calls {
                Stop::Tools
            } else {
                Stop::End
            }
        }
        (CHAT, "length") | (MESSAGES, "max_tokens") | (GEMINI, "MAX_TOKENS") => Stop::Length,
        (RESPONSES, "max_output_tokens") => Stop::Length,
        (CHAT | RESPONSES, "content_filter") | (MESSAGES, "refusal") | (GEMINI, "SAFETY") => {
            Stop::Filter
        }
        (CHAT, "error") | (RESPONSES, "failed") | (GEMINI, "OTHER") => Stop::Failed,
        other => panic!("unexpected stop {other:?}"),
    }
}

fn str_of(value: &Value) -> String {
    value
        .as_str()
        .unwrap_or_else(|| panic!("expected a string, got {value}"))
        .to_owned()
}

/// Read a complete client reply.
pub fn read_whole(dialect: Dialect, body: &Value) -> Reply {
    let mut parts = Vec::new();
    let reason;
    let (id, model, usage);
    match dialect {
        CHAT => {
            let choice = &body["choices"][0];
            let message = &choice["message"];
            if let Some(text) = message["reasoning_content"].as_str() {
                parts.push(thought(text));
            }
            if let Some(content) = message["content"].as_str().filter(|t| !t.is_empty()) {
                parts.push(text(content));
            }
            for entry in message["tool_calls"].as_array().into_iter().flatten() {
                assert_eq!(entry["type"], "function");
                parts.push(call(
                    &str_of(&entry["id"]),
                    &str_of(&entry["function"]["name"]),
                    &str_of(&entry["function"]["arguments"]),
                ));
            }
            reason = str_of(&choice["finish_reason"]);
            (id, model, usage) = (&body["id"], &body["model"], &body["usage"]);
        }
        RESPONSES => {
            for item in body["output"].as_array().unwrap() {
                match item["type"].as_str().unwrap() {
                    "reasoning" => {
                        let texts = item["summary"].as_array().unwrap().iter();
                        parts.push(Part::Thought(texts.map(|p| str_of(&p["text"])).collect()));
                    }
                    "message" => {
                        let texts = item["content"].as_array().unwrap().iter();
                        parts.push(Part::Text(texts.map(|p| str_of(&p["text"])).collect()));
                    }
                    "function_call" => {
                        let arguments = str_of(&item["arguments"]);
                        let cut_off = item["status"] == "incomplete";
                        assert!(cut_off || !is_cut_off(&arguments), "{item}");
                        parts.push(call(
                            &str_of(&item["call_id"]),
                            &str_of(&item["name"]),
                            &arguments,
                        ));
                    }
                    "custom_tool_call" => parts.push(call(
                        &str_of(&item["call_id"]),
                        &str_of(&item["name"]),
                        &str_of(&item["input"]),
                    )),
                    other => panic!("unexpected item {other}"),
                }
            }
            reason = match body["incomplete_details"]["reason"].as_str() {
                Some(reason) => {
                    assert_eq!(body["status"], "incomplete");
                    reason.to_owned()
                }
                None => str_of(&body["status"]),
            };
            (id, model, usage) = (&body["id"], &body["model"], &body["usage"]);
        }
        MESSAGES => {
            if body["type"] == "error" {
                return failed();
            }
            for block in body["content"].as_array().unwrap() {
                parts.push(match block["type"].as_str().unwrap() {
                    "thinking" => thought(&str_of(&block["thinking"])),
                    "text" => text(&str_of(&block["text"])),
                    "tool_use" => {
                        // Unfinished arguments of a stream stay text.
                        let input = &block["input"];
                        let arguments = input.as_str().map(str::to_owned);
                        call(
                            &str_of(&block["id"]),
                            &str_of(&block["name"]),
                            &arguments.unwrap_or_else(|| input.to_string()),
                        )
                    }
                    other => panic!("unexpected block {other}"),
                });
            }
            reason = str_of(&body["stop_reason"]);
            (id, model, usage) = (&body["id"], &body["model"], &body["usage"]);
        }
        _ => {
            if !body["error"].is_null() {
                return failed();
            }
            let candidate = &body["candidates"][0];
            for part in candidate["content"]["parts"].as_array().unwrap() {
                parts.push(read_gemini_part(part));
            }
            reason = str_of(&candidate["finishReason"]);
            (id, model, usage) = (
                &body["responseId"],
                &body["modelVersion"],
                &body["usageMetadata"],
            );
        }
    }
    let has_calls = parts.iter().any(|part| matches!(part, Part::Call { .. }));
    Reply {
        id: str_of(id),
        model: str_of(model),
        stop: read_stop(dialect, &reason, has_calls),
        parts,
        usage: read_usage(dialect, usage),
    }
}

/// A reply that carries no more than its failure.
fn failed() -> Reply {
    Reply {
        id: String::new(),
        model: String::new(),
        parts: Vec::new(),
        stop: Stop::Failed,
        usage: None,
    }
}

fn read_gemini_part(part: &Value) -> Part {
    if let Some(entry) = part.get("functionCall") {
        let arguments = entry.get("args").cloned().unwrap_or(json!({}));
        return call(
            &str_of(&entry["id"]),
            &str_of(&entry["name"]),
            &arguments.to_string(),
        );
    }
    let content = str_of(&part["text"]);
    if part["thought"] == true {
        Part::Thought(content)
    } else {
        Part::Text(content)
    }
}

/// The payloads of an SSE body. `Value::Null` is `[DONE]`.
pub fn payloads(wire: &[u8]) -> Vec<Value> {
    let wire = std::str::from_utf8(wire).unwrap();
    assert!(
        wire.is_empty() || wire.ends_with("\n\n"),
        "unfinished frame"
    );
    let mut events = Vec::new();
    for frame in wire.split("\n\n") {
        let field = |name| {
            frame
                .lines()
                .find_map(move |line: &str| line.strip_prefix(name))
        };
        let Some(data) = field("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            events.push(Value::Null);
            continue;
        }
        let event: Value = serde_json::from_str(data).unwrap();
        if let Some(name) = field("event: ") {
            // Chat has no event types. Its errors are named by convention.
            assert!(event["type"] == name || (name == "error" && !event["error"].is_null()));
        }
        events.push(event);
    }
    events
}

/// Append to the open part, or start one.
fn grow(parts: &mut Vec<Part>, next: Part) {
    match (parts.last_mut(), &next) {
        (Some(Part::Thought(old)), Part::Thought(new))
        | (Some(Part::Text(old)), Part::Text(new)) => {
            old.push_str(new);
        }
        _ => parts.push(next),
    }
}

/// Like [`read_stream`], for a provider that says of single calls that it did
/// not finish them. They stay open even if the reply ends normally.
pub fn read_marked_stream(dialect: Dialect, wire: &[u8]) -> Reply {
    match dialect {
        RESPONSES => read_responses_stream(&payloads(wire), true),
        _ => read_stream(dialect, wire),
    }
}

/// Read a client stream and check its protocol. A stream without a terminal
/// is read as failed.
pub fn read_stream(dialect: Dialect, wire: &[u8]) -> Reply {
    let events = payloads(wire);
    match dialect {
        CHAT => read_chat_stream(&events),
        RESPONSES => read_responses_stream(&events, false),
        MESSAGES => read_messages_stream(&events),
        _ => {
            let mut whole = json!({"candidates":[{"content":{"parts":[]}}]});
            let mut parts = Vec::new();
            for event in &events {
                assert!(
                    whole["candidates"][0]["finishReason"].is_null(),
                    "output after the end"
                );
                if !event["error"].is_null() {
                    return failed();
                }
                let candidate = &event["candidates"][0];
                let sent = candidate["content"]["parts"].as_array();
                for part in sent.into_iter().flatten() {
                    grow(&mut parts, read_gemini_part(part));
                }
                for field in ["responseId", "modelVersion", "usageMetadata"] {
                    if let Some(value) = event.get(field) {
                        whole[field] = value.clone();
                    }
                }
                whole["candidates"][0]["finishReason"] = candidate["finishReason"].clone();
            }
            if whole["candidates"][0]["finishReason"].is_null() {
                return failed();
            }
            Reply {
                parts: parts.clone(),
                stop: read_stop(
                    GEMINI,
                    whole["candidates"][0]["finishReason"].as_str().unwrap(),
                    parts.iter().any(|part| matches!(part, Part::Call { .. })),
                ),
                ..read_whole(GEMINI, &whole)
            }
        }
    }
}

fn read_chat_stream(events: &[Value]) -> Reply {
    let mut message = json!({"role":"assistant"});
    let mut calls: Vec<Value> = Vec::new();
    let mut whole = json!({});
    let mut reason = Value::Null;
    for (at, event) in events.iter().enumerate() {
        if event.is_null() {
            assert_eq!(at + 1, events.len(), "output after [DONE]");
            assert!(!reason.is_null(), "[DONE] without a finish reason");
            message["tool_calls"] = calls.into();
            whole["choices"] = json!([{"index":0,"message":message,"finish_reason":reason}]);
            return read_whole(CHAT, &whole);
        }
        if !event["error"].is_null() || !event["choices"][0]["error"].is_null() {
            return failed();
        }
        for field in ["id", "model", "usage"] {
            if let Some(value) = event.get(field).filter(|v| !v.is_null()) {
                whole[field] = value.clone();
            }
        }
        for choice in event["choices"].as_array().unwrap() {
            assert!(reason.is_null(), "output after the finish reason");
            let delta = &choice["delta"];
            for field in ["content", "reasoning_content"] {
                if let Some(piece) = delta[field].as_str() {
                    let old = message[field].as_str().unwrap_or_default().to_owned();
                    message[field] = (old + piece).into();
                }
            }
            for entry in delta["tool_calls"].as_array().into_iter().flatten() {
                let index = usize::try_from(entry["index"].as_u64().unwrap()).unwrap();
                if index == calls.len() {
                    assert!(entry["id"].is_string() && entry["function"]["name"].is_string());
                    calls.push(entry.clone());
                    continue;
                }
                let old = str_of(&calls[index]["function"]["arguments"]);
                let piece = str_of(&entry["function"]["arguments"]);
                calls[index]["function"]["arguments"] = (old + &piece).into();
            }
            reason = choice["finish_reason"].clone();
        }
    }
    failed()
}

/// An output item of a stream, with what its deltas brought.
struct StreamedItem {
    value: Value,
    sent: String,
    /// The event that ends the arguments of a call has arrived.
    has_ended: bool,
    is_done: bool,
}

impl StreamedItem {
    /// Check the last copy of the item against its events. A client can run a
    /// call as soon as it is done, so only a finished one ever is. A call that
    /// broke off is only in the last event, with the text of its deltas.
    fn assert_last(&self, last: &Value, is_done: bool) {
        for key in ["type", "id", "call_id", "name", "namespace"] {
            assert_eq!(self.value[key], last[key], "{key}");
        }
        let content = match last["type"].as_str().unwrap() {
            "function_call" => &last["arguments"],
            "custom_tool_call" => &last["input"],
            "message" => &last["content"][0]["text"],
            _ => &last["summary"][0]["text"],
        };
        assert_eq!(self.sent, content.as_str().unwrap_or_default(), "{last}");
        let is_call = last.get("call_id").is_some();
        assert!(is_call || is_done, "an open item: {last}");
        if is_call {
            let status = if is_done { "completed" } else { "incomplete" };
            assert_eq!(last["status"], status, "{last}");
            assert_eq!(self.has_ended, is_done, "{last}");
        }
    }
}

/// The last event repeats the items in the order of their indices. A reply
/// that `can_leave_open` a call can be complete without it.
fn assert_output(items: &[StreamedItem], response: &Value, can_leave_open: bool) {
    let output = response["output"].as_array().unwrap();
    assert_eq!(items.len(), output.len(), "{response}");
    for (item, last) in items.iter().zip(output) {
        if item.is_done {
            assert_eq!(item.value, *last);
        } else {
            let is_whole = response["status"] == "completed";
            assert!(can_leave_open || !is_whole, "an open item: {last}");
            item.assert_last(last, false);
        }
    }
}

fn read_responses_stream(events: &[Value], can_leave_open: bool) -> Reply {
    let mut items: Vec<StreamedItem> = Vec::new();
    for (at, event) in events.iter().enumerate() {
        let kind = event["type"].as_str().unwrap();
        if at == 0 && kind != "error" {
            assert_eq!(kind, "response.created");
        }
        if let Some(number) = event.get("sequence_number") {
            assert_eq!(number.as_u64().unwrap(), at as u64);
        }
        let index = event["output_index"]
            .as_u64()
            .map(|i| usize::try_from(i).unwrap());
        // Deltas and the end of arguments always name their item. Other
        // events can.
        let must_name_item = matches!(
            kind,
            "response.output_text.delta"
                | "response.reasoning_summary_text.delta"
                | "response.function_call_arguments.delta"
                | "response.function_call_arguments.done"
                | "response.custom_tool_call_input.delta"
                | "response.custom_tool_call_input.done"
        );
        if must_name_item || event.get("item_id").is_some() {
            let item = &items[index.unwrap()];
            assert!(!item.is_done, "no event after the item ends");
            assert!(event["item_id"].is_string(), "{event}");
            assert_eq!(item.value["id"], event["item_id"], "{event}");
        }
        match kind {
            "response.output_item.added" => {
                assert_eq!(index, Some(items.len()), "items open in order");
                items.push(StreamedItem {
                    value: event["item"].clone(),
                    sent: String::new(),
                    has_ended: false,
                    is_done: false,
                });
            }
            "response.output_item.done" => {
                let item = &mut items[index.unwrap()];
                let value = &event["item"];
                assert!(!item.is_done, "an item ends once");
                item.assert_last(value, true);
                item.is_done = true;
                item.value = value.clone();
            }
            "response.output_text.delta"
            | "response.reasoning_summary_text.delta"
            | "response.function_call_arguments.delta"
            | "response.custom_tool_call_input.delta" => {
                let item = &mut items[index.unwrap()];
                assert!(!item.has_ended, "no delta after the arguments end");
                item.sent.push_str(event["delta"].as_str().unwrap());
            }
            "response.output_text.done" | "response.reasoning_summary_text.done" => {
                assert_eq!(event["text"], items[index.unwrap()].sent);
            }
            "response.function_call_arguments.done" | "response.custom_tool_call_input.done" => {
                let item = &mut items[index.unwrap()];
                assert!(!item.has_ended, "arguments end once");
                item.has_ended = true;
                let is_custom = item.value["type"] == "custom_tool_call";
                let field = if is_custom { "input" } else { "arguments" };
                assert_eq!(event[field], item.sent, "deltas add up to the arguments");
                for key in ["call_id", "name"] {
                    if let Some(value) = event.get(key) {
                        assert_eq!(item.value[key], *value, "{event}");
                    }
                }
            }
            "response.failed" => {
                assert_eq!(at + 1, events.len(), "output after the terminal");
                let response = &event["response"];
                if response.get("output").is_some() {
                    assert_output(&items, response, can_leave_open);
                }
                return failed();
            }
            "error" => return failed(),
            "response.completed" | "response.incomplete" => {
                assert_eq!(at + 1, events.len(), "output after the terminal");
                let response = &event["response"];
                assert_eq!(kind, format!("response.{}", str_of(&response["status"])));
                assert_output(&items, response, can_leave_open);
                return read_whole(RESPONSES, response);
            }
            _ => {}
        }
    }
    failed()
}

fn read_messages_stream(events: &[Value]) -> Reply {
    let mut message = Value::Null;
    let mut blocks: Vec<(Value, String, bool)> = Vec::new();
    for (at, event) in events.iter().enumerate() {
        let index = event["index"].as_u64().map(|i| usize::try_from(i).unwrap());
        match event["type"].as_str().unwrap() {
            "message_start" => {
                assert_eq!(at, 0);
                message = event["message"].clone();
            }
            "content_block_start" => {
                assert_eq!(index, Some(blocks.len()), "blocks open in order");
                blocks.push((event["content_block"].clone(), String::new(), false));
            }
            "content_block_delta" => {
                let (_, sent, done) = &mut blocks[index.unwrap()];
                assert!(!*done, "no delta after the block ends");
                let delta = event["delta"].as_object().unwrap();
                for (field, value) in delta {
                    if ["text", "thinking", "partial_json"].contains(&field.as_str()) {
                        sent.push_str(value.as_str().unwrap());
                    }
                }
            }
            "content_block_stop" => {
                let (_, _, done) = &mut blocks[index.unwrap()];
                assert!(!std::mem::replace(done, true), "a block ends once");
            }
            "message_delta" => {
                assert!(blocks.iter().all(|(_, _, done)| *done), "an open block");
                message["stop_reason"] = event["delta"]["stop_reason"].clone();
                if let Some(counts) = event["usage"].as_object() {
                    let old = message["usage"].as_object().cloned();
                    let mut usage: Map<_, _> = old.unwrap_or_default();
                    usage.extend(counts.clone());
                    message["usage"] = usage.into();
                }
            }
            "message_stop" => {
                assert_eq!(at + 1, events.len(), "output after the terminal");
                let mut content = Vec::new();
                for (mut block, sent, _) in blocks {
                    match block["type"].as_str().unwrap() {
                        "text" => block["text"] = sent.into(),
                        "thinking" => block["thinking"] = sent.into(),
                        _ if sent.is_empty() => {}
                        _ => block["input"] = serde_json::from_str(&sent).unwrap_or(sent.into()),
                    }
                    content.push(block);
                }
                message["content"] = content.into();
                return read_whole(MESSAGES, &message);
            }
            "error" => return failed(),
            "ping" => {}
            other => panic!("unexpected event {other}"),
        }
    }
    failed()
}

/// Reports a failure of the provider in the middle of a stream.
pub fn failure_event(dialect: Dialect) -> Value {
    match dialect {
        CHAT => json!({"error":{"message":"down","type":"server_error","code":"busy"}}),
        RESPONSES => json!({"type":"response.failed","response":{"id":"r1","status":"failed",
            "error":{"code":"server_error","message":"down"}}}),
        MESSAGES => json!({"type":"error","error":{"type":"overloaded_error","message":"down"}}),
        _ => json!({"error":{"code":503,"message":"down","status":"UNAVAILABLE"}}),
    }
}
