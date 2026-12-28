//! Continue Responses conversations with an upstream that does not store them.
//!
//! The client sends `previous_response_id` and only what is new. This host
//! keeps the rest. The upstream here is a set of fixed replies.
use std::{
    collections::{HashMap, HashSet},
    error::Error,
};

use bytes::Bytes;
use koaiu_dialect::{
    Dialect, Failure, FailureKind,
    dialects::responses::{HistoryError, ResponsesHistory, analyze_tool_output_continuation},
    reasoning::{ReplayTrust, RequestReplay},
};
use serde_json::{Value, json};

/// A response belongs to the account that received it. Nobody else can
/// continue it, even with the right ID.
#[derive(Default)]
struct Store(HashMap<(&'static str, String), ResponsesHistory>);

impl Store {
    /// Turn the client's request into one that needs no stored response.
    fn prepare(&self, account: &'static str, mut request: Value) -> Result<Value, Failure> {
        let refuse = |message: String| Failure::new(FailureKind::InvalidRequest, message);
        if let Some(id) = request.get("previous_response_id").and_then(Value::as_str) {
            let history = self.0.get(&(account, id.to_owned()));
            let history = history.ok_or_else(|| refuse("unknown previous response".to_owned()))?;
            // A copy, because another request can continue here as well. A
            // host that reads from a database already has its own.
            let applied = history.clone().apply(&mut request);
            applied.map_err(|error| refuse(error.to_string()))?;
        }
        // Each tool result needs its call, now that all of them are inline.
        analyze_tool_output_continuation(&request)
            .validate_inline()
            .map_err(|error| refuse(error.to_string()))?;
        Ok(request)
    }

    /// Remember a finished turn. `request` is the one that was sent.
    fn finish(&mut self, account: &'static str, request: &Value, reply: &Value) {
        match ResponsesHistory::record(request, reply) {
            Ok(history) => {
                let id = history.response_id().to_owned();
                self.0.insert((account, id), history);
            }
            // The client got its answer. Only a next turn is not possible.
            Err(HistoryError::Failed(failure)) => println!("the turn failed: {failure:?}"),
            Err(error) => println!("not continued: {error}"),
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut store = Store::default();
    let tools = json!([{"type":"function","name":"clock","parameters":{"type":"object"}}]);

    let first = json!({"model":"demo","input":"What is the time?","tools":tools});
    let first = store.prepare("alice", first).map_err(|_| "refused")?;
    // The last event of a stream works like a whole reply. This one hit its
    // limit inside of the second call.
    let reply = json!({"type":"response.incomplete","response":{"id":"resp_1",
        "status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[
            {"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"sealed"},
            {"type":"function_call","id":"fc_1","call_id":"call_1","name":"clock",
                "arguments":"{\"zone\":\"UTC\"}","status":"completed"},
            {"type":"function_call","id":"fc_2","call_id":"call_2","name":"clock",
                "arguments":"{\"zo","status":"incomplete"}]}});
    store.finish("alice", &first, &reply);

    let answer = |id: &str| {
        json!({"model":"demo","previous_response_id":"resp_1","tools":tools,
            "reasoning":{"effort":"low"},"input":[
                {"type":"function_call_output","call_id":id,"output":"noon"}]})
    };
    let second = store
        .prepare("alice", answer("call_1"))
        .map_err(|_| "refused")?;
    let items = second["input"].as_array().ok_or("no input")?;
    let kinds: Vec<_> = items.iter().map(|item| &item["type"]).collect();
    assert_eq!(
        kinds,
        [
            "message",
            "reasoning",
            "function_call",
            "function_call_output"
        ]
    );
    // The controls are those of the second request.
    assert_eq!(second["reasoning"]["effort"], "low");

    // Nobody can answer the call that never arrived, and nobody but Alice
    // can continue her conversation.
    assert!(store.prepare("alice", answer("call_2")).is_err());
    assert!(store.prepare("bob", answer("call_1")).is_err());

    // Encrypted items only work with the account that issued them. Another
    // one gets the conversation without them.
    let body = Bytes::from(second.to_string());
    let mut replay = RequestReplay::read(&body, Dialect::OpenAiResponses)?;
    let issued_here = HashSet::<String>::new();
    let is_ours = |material: koaiu_dialect::reasoning::ReplayMaterialRef<'_>| {
        serde_json::to_string(&material).is_ok_and(|record| issued_here.contains(&record))
    };
    assert_eq!(replay.clean(ReplayTrust::new(is_ours))?.removed, 1);

    let reply = json!({"id":"resp_2","status":"completed","output":[
        {"type":"message","id":"msg_1","role":"assistant","status":"completed",
            "content":[{"type":"output_text","text":"It is noon.","annotations":[]}]}]});
    store.finish("alice", &second, &reply);
    let third = json!({"model":"demo","previous_response_id":"resp_2","input":"Thanks!"});
    let third = store.prepare("alice", third).map_err(|_| "refused")?;
    assert_eq!(third["input"].as_array().map(Vec::len), Some(6));
    Ok(())
}
