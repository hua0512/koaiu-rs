//! Try one request with two accounts, each with its own trusted history.
//!
//! The library states facts. The host owns the records of what it issued, the
//! choice of account and the decision to try again.
use std::{collections::HashSet, error::Error, ops::ControlFlow};

use bytes::Bytes;
use koaiu_dialect::{
    Dialect, DialectPair, RequestOptions, ResponseTranslator,
    reasoning::{ReplayMaterialRef, ReplayTrust, RequestReplay, visit_response_replay_materials},
    terminal::{Failure, FailureKind},
};

const PAIR: DialectPair = DialectPair {
    client: Dialect::AnthropicMessages,
    upstream: Dialect::AnthropicMessages,
};

struct Account {
    /// What this account issued to this client.
    issued: HashSet<String>,
    status: u16,
    reply: &'static str,
}

/// The serialized form is the same in replies and requests. A real host stores
/// a digest of it, together with the account and the client it was issued to.
fn record(material: &ReplayMaterialRef<'_>) -> String {
    serde_json::to_string(material).expect("materials serialize")
}

/// Read an earlier reply of an account.
fn issued(reply: &str) -> Result<HashSet<String>, Box<dyn Error>> {
    let reply = serde_json::from_str(reply)?;
    let mut records = HashSet::new();
    let _ = visit_response_replay_materials(&reply, PAIR.upstream, &mut |material| {
        Ok(material.visit_opaque_materials(|material| {
            records.insert(record(&material));
            ControlFlow::<()>::Continue(())
        }))
    })?;
    Ok(records)
}

/// Start each attempt from the client's bytes. What was removed for one
/// account can be exactly what the next one needs.
fn prepare(body: &Bytes, account: &Account) -> Result<(Bytes, ResponseTranslator), Box<dyn Error>> {
    let mut replay = RequestReplay::read(body, PAIR.client)?;
    // Compare the whole record. The client controls every part of it.
    let issued_here = |material: ReplayMaterialRef<'_>| account.issued.contains(&record(&material));
    replay.clean(ReplayTrust::new(issued_here))?;
    let sent = PAIR.request_with_options(replay, &RequestOptions::default())?;
    Ok(sent.into_parts())
}

/// The host's policy. Another host can decide differently on the same facts.
fn try_next_account(kind: FailureKind) -> bool {
    matches!(
        kind,
        FailureKind::Billing | FailureKind::RateLimit | FailureKind::Overloaded
    )
}

fn main() -> Result<(), Box<dyn Error>> {
    let body = Bytes::from_static(
        br#"{"model":"m","max_tokens":64,"messages":[
            {"role":"user","content":"hi"},
            {"role":"assistant","content":[
                {"type":"thinking","thinking":"greet","signature":"from-second"},
                {"type":"text","text":"hello"}]},
            {"role":"user","content":"go on"}]}"#,
    );
    let accounts = [
        Account {
            issued: issued(
                r#"{"content":[{"type":"thinking","thinking":"a","signature":"from-first"}]}"#,
            )?,
            status: 400,
            reply: r#"{"type":"error","error":{"type":"billing_error","message":"add credit"}}"#,
        },
        Account {
            issued: issued(
                r#"{"content":[{"type":"thinking","thinking":"greet","signature":"from-second"}]}"#,
            )?,
            status: 200,
            reply: r#"{"id":"msg_1","type":"message","role":"assistant","model":"m",
                "content":[{"type":"text","text":"done"}],"stop_reason":"end_turn",
                "usage":{"input_tokens":9,"output_tokens":1}}"#,
        },
    ];

    let mut sent = Vec::new();
    let mut delivered = None;
    for account in &accounts {
        let (outbound, reply) = prepare(&body, account)?;
        sent.push(outbound);
        if account.status == 200 {
            delivered = Some(reply.json(Bytes::from_static(account.reply.as_bytes()))?);
            break;
        }
        let failure = Failure::from_http(PAIR.upstream, account.status, account.reply.as_bytes());
        if !try_next_account(failure.kind) {
            break;
        }
    }

    assert!(!std::str::from_utf8(&sent[0])?.contains("from-second"));
    // The second account issued the signature, so it gets the original bytes.
    assert_eq!(sent[1].as_ptr(), body.as_ptr());
    assert!(delivered.is_some());
    Ok(())
}
