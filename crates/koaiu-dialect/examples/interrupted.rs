//! Go on with a conversation that broke off while tools were running.
//!
//! The library reports what a converted request leaves out and what it
//! repairs. The host decides if that is good enough.
use std::error::Error;

use bytes::Bytes;
use koaiu_dialect::{
    Dialect, DialectPair, RequestOptions, RequestTranslation,
    diagnostics::{Omission, Repair},
};
use serde_json::{Value, json};

const TO_MESSAGES: DialectPair = DialectPair {
    client: Dialect::OpenAiResponses,
    upstream: Dialect::AnthropicMessages,
};

/// This host wants the model to know about each call it made. A tool may have
/// done its work even if its result was lost, so nothing here runs it again.
fn prepare(body: &Bytes) -> Result<RequestTranslation, Box<dyn Error>> {
    let sent = TO_MESSAGES.request(body)?;
    let lost = sent.omissions().unwrap_or_default();
    if !lost
        .iter()
        .any(|lost| matches!(lost, Omission::UnansweredCalls(_)))
    {
        return Ok(sent);
    }
    // Start again from the client's bytes. This request has its own report.
    let options = RequestOptions::default().mark_unanswered_calls();
    Ok(TO_MESSAGES.request_with_options(body, &options)?)
}

fn main() -> Result<(), Box<dyn Error>> {
    let call = |id: &str, city: &str| {
        json!({"type":"function_call","call_id":id,"name":"book_hotel",
            "arguments":json!({"city":city}).to_string()})
    };
    // The user wrote before the first result came. The second never did.
    let body = json!({"model":"m","input":[
        {"role":"user","content":"Book both hotels."},
        call("c1", "Oslo"),
        call("c2", "Rome"),
        {"role":"user","content":"Any news?"},
        {"type":"function_call_output","call_id":"c1","output":"booked"}]});
    let sent = prepare(&body.to_string().into())?;

    // Counts only, so they are safe to log.
    assert_eq!(sent.omissions(), Some(&[][..]));
    assert_eq!(
        sent.repairs(),
        Some(&[Repair::MovedResults(1), Repair::MarkedCalls(1)][..])
    );

    let sent: Value = serde_json::from_slice(sent.body())?;
    let turn = &sent["messages"][2]["content"];
    assert_eq!(turn[0]["content"], "booked");
    assert_eq!(turn[1]["tool_use_id"], "c2");
    assert_eq!(turn[1]["is_error"], true);
    assert_eq!(turn[2]["text"], "Any news?");
    Ok(())
}
