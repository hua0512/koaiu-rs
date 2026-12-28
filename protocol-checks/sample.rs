//! Two weather stations expose a function with the same local name.
use bytes::Bytes;
use koaiu_dialect::{DialectPair, ResponseOptions, ResponseTranslator};
use koaiu_protocol::Dialect;
use serde_json::{Value, json};

pub const CREATED_AT: u64 = 1_750_000_000;
pub const STATIONS: [&str; 2] = ["ridge", "bay"];
pub const PAIR: DialectPair = DialectPair {
    client: Dialect::OpenAiResponses,
    upstream: Dialect::AnthropicMessages,
};

pub struct Forecast {
    pub request: Bytes,
    pub message: Bytes,
    pub events: Bytes,
}

impl Forecast {
    pub fn new() -> Self {
        let request = json!({
            "model":"weather", "input":"Compare the two readings.",
            "tools": STATIONS.map(|station| json!({
                "type":"namespace", "name":station,
                "tools":[{"type":"function", "name":"read",
                    "parameters":{"type":"object", "properties":{"unit":{"type":"string"}}}}]
            }))
        });
        let request = Bytes::from(request.to_string());
        let outbound = PAIR.request(&request).unwrap().into_body();
        let tools = &serde_json::from_slice::<Value>(&outbound).unwrap()["tools"];
        assert_ne!(tools[0]["name"], tools[1]["name"]);

        let mut message = json!({"id":"daily", "model":"weather", "role":"assistant",
            "type":"message", "usage":{"input_tokens":5,"output_tokens":0}, "content":[]});
        let mut events = String::new();
        let mut send = |v: Value| {
            events.push_str(&format!(
                "event: {}\ndata: {v}\n\n",
                v["type"].as_str().unwrap()
            ));
        };
        send(json!({"type":"message_start", "message":message}));
        for (i, station) in STATIONS.iter().enumerate() {
            let mut tool = json!({"type":"tool_use", "name":tools[i]["name"],
                "id":format!("sensor_{station}"), "input":{}});
            send(json!({"type":"content_block_start", "index":i, "content_block":tool}));
            let unit = ["°C", "°F"][i];
            tool["input"] = json!({"unit":unit});
            message["content"].as_array_mut().unwrap().push(tool);
        }
        for (i, part) in [
            (0, "{\"unit\""),
            (1, "{\"unit\":"),
            (0, ":\"°C\"}"),
            (1, "\"°F\"}"),
        ] {
            send(json!({"type":"content_block_delta", "index":i,
                "delta":{"type":"input_json_delta", "partial_json":part}}));
        }
        for i in [1, 0] {
            send(json!({"type":"content_block_stop", "index":i}));
        }
        send(
            json!({"type":"message_delta", "delta":{"stop_reason":"tool_use"},
            "usage":{"output_tokens":9}}),
        );
        send(json!({"type":"message_stop"}));
        message["stop_reason"] = "tool_use".into();
        message["usage"]["output_tokens"] = 9.into();
        Self {
            request,
            message: message.to_string().into(),
            events: events.into(),
        }
    }

    pub fn reply(&self) -> ResponseTranslator {
        // Keep independently converted JSON and stream results comparable
        // even when a benchmark spans several wall-clock seconds.
        let (_, reply) = PAIR.request(&self.request).unwrap().into_parts();
        reply.with_options(ResponseOptions::default().with_created_at(CREATED_AT))
    }

    pub fn stream(&self, width: usize) -> Vec<u8> {
        let mut decoder = self.reply().chunks();
        let mut output = Vec::new();
        for start in (0..self.events.len()).step_by(width) {
            let part = decoder.push(
                self.events
                    .slice(start..(start + width).min(self.events.len())),
            );
            assert!(part.error.is_none());
            output.extend(part.bytes);
        }
        let tail = decoder.finish();
        assert!(tail.error.is_none());
        output.extend(tail.bytes);
        output
    }
}
