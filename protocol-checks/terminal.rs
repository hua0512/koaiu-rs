//! What an upstream says about failures and the end of a reply.
use bytes::Bytes;
use koaiu_dialect::{
    Dialect, DialectPair, RequestOptions,
    dialects::responses::terminal::{ResponsesOutput, responses_item_has_output},
    terminal::{Failure, FailureKind, Terminal},
    translate::{CollectLimits, ReplyError, SourceOutcome},
};
use serde_json::{Value, json};

const CHAT: Dialect = Dialect::OpenAiChatCompletions;
const RESPONSES: Dialect = Dialect::OpenAiResponses;
const MESSAGES: Dialect = Dialect::AnthropicMessages;
const GEMINI: Dialect = Dialect::GeminiGenerateContent;
const TEXT: [Dialect; 4] = [CHAT, RESPONSES, MESSAGES, GEMINI];

fn openai(status: u16, code: &str) -> Failure {
    let body = json!({"error":{"message":"m","type":"t","code":code}});
    Failure::from_http(RESPONSES, status, body.to_string().as_bytes())
}

#[test]
fn a_named_cause_wins_over_a_shared_status() {
    use FailureKind as Kind;
    for (status, code, kind) in [
        (429, "insufficient_quota", Kind::Billing),
        (429, "api_key_spend_limit_exceeded", Kind::Billing),
        (400, "organization_spend_limit_exceeded", Kind::Billing),
        (429, "tool_rate_limit_exceeded", Kind::ToolRateLimit),
        (429, "rate_limit_exceeded", Kind::RateLimit),
        (429, "slow_down", Kind::Overloaded),
        (429, "unheard_of", Kind::RateLimit),
        (500, "server_is_overloaded", Kind::Overloaded),
        (500, "unheard_of", Kind::Internal),
        (400, "content_policy_violation", Kind::ContentPolicy),
        (400, "cyber_policy", Kind::ContentPolicy),
        (400, "invalid_encrypted_content", Kind::UnusableReplay),
        (400, "context_length_exceeded", Kind::InvalidRequest),
        (400, "unheard_of", Kind::InvalidRequest),
        (401, "invalid_api_key", Kind::Authentication),
        // Some providers send errors with a success status.
        (200, "invalid_api_key", Kind::Authentication),
        (200, "inference_hook_denied", Kind::InvalidRequest),
        (200, "model_not_found", Kind::NotFound),
        (200, "unheard_of", Kind::Internal),
    ] {
        let failure = openai(status, code);
        assert_eq!(failure.kind, kind, "{status} {code}");
        assert_eq!(failure.code.as_deref(), Some(code));
        assert_eq!(failure.status, (status != 200).then_some(status));
        assert!((400..600).contains(&failure.http_status()));
    }
    assert_eq!(
        FailureKind::from_code(" TOOL_RATE_LIMIT_EXCEEDED "),
        Some(Kind::ToolRateLimit)
    );
    for code in [
        "RECITATION",
        "IMAGE_SAFETY",
        "response_incomplete:BLOCKLIST",
    ] {
        assert_eq!(FailureKind::from_code(code), Some(Kind::ContentPolicy));
    }
    assert_eq!(FailureKind::from_code("unheard_of"), None);
    assert_eq!(FailureKind::from_code(""), None);
}

#[test]
fn each_format_names_its_failures_in_its_own_field() {
    let read = |dialect, status, body: Value| {
        Failure::from_http(dialect, status, body.to_string().as_bytes())
    };
    let failure = read(
        MESSAGES,
        529,
        json!({"type":"error","error":{"type":"overloaded_error","message":"busy"}}),
    );
    assert_eq!(failure.kind, FailureKind::Overloaded);
    assert_eq!(failure.code.as_deref(), Some("overloaded_error"));
    assert_eq!(failure.message.as_deref(), Some("busy"));

    // Without an HTTP status, the one inside the error counts.
    let failure = read(
        GEMINI,
        200,
        json!([{"error":{"code":503,"status":"UNAVAILABLE","message":"busy"}}]),
    );
    assert_eq!(
        (failure.kind, failure.status),
        (FailureKind::Overloaded, Some(503))
    );
    assert_eq!(failure.code.as_deref(), Some("UNAVAILABLE"));

    let refusal = json!({"error":{"code":400,"status":"INVALID_ARGUMENT",
        "message":"Invalid thought signature in part 3"}});
    assert_eq!(read(GEMINI, 400, refusal).kind, FailureKind::UnusableReplay);

    // Overload can be visible only in the message.
    let shed = json!({"error":{"message":"The servers are currently overloaded."}});
    assert_eq!(read(CHAT, 500, shed.clone()).kind, FailureKind::Overloaded);
    assert_eq!(read(CHAT, 400, shed).kind, FailureKind::InvalidRequest);

    // A proxy can answer without any JSON.
    let failure = Failure::from_http(CHAT, 502, b"<html>secret</html>");
    assert_eq!(
        (failure.kind, failure.status),
        (FailureKind::Internal, Some(502))
    );
    assert!(failure.code.is_none() && failure.message.is_none());

    let long = read(
        CHAT,
        400,
        json!({"error":{"message":"é".repeat(5000),"code":"é".repeat(99)}}),
    );
    assert_eq!(long.message.as_ref().unwrap().len(), 4096);
    assert_eq!(long.code.as_ref().unwrap().len(), 128);
    assert!(!format!("{long:?}").contains('é'));
}

#[test]
fn terminals_separate_complete_partial_and_failed_replies() {
    let partial = |reason: &str, filtered| {
        let reason = reason.to_owned();
        Some(Terminal::Incomplete { reason, filtered })
    };
    let chat = |reason: &str| json!({"choices":[{"index":0,"delta":{},"finish_reason":reason}]});
    let messages = |reason: &str| json!({"type":"message_delta","delta":{"stop_reason":reason}});
    let gemini = |reason: &str| json!({"candidates":[{"finishReason":reason}]});
    let incomplete = |reason: &str| {
        json!({"type":"response.incomplete","response":{"status":"incomplete",
            "incomplete_details":{"reason":reason}}})
    };
    for (dialect, value, expected) in [
        (CHAT, chat("stop"), Some(Terminal::Completed)),
        (CHAT, chat("tool_calls"), Some(Terminal::Completed)),
        (CHAT, chat("length"), partial("length", false)),
        (
            CHAT,
            chat("content_filter"),
            partial("content_filter", true),
        ),
        (
            CHAT,
            json!({"choices":[{"delta":{"content":"x"},"finish_reason":null}]}),
            None,
        ),
        (
            CHAT,
            json!({"choices":[{"finish_reason":"stop"},{"finish_reason":"length"}]}),
            partial("length", false),
        ),
        (MESSAGES, messages("end_turn"), Some(Terminal::Completed)),
        (MESSAGES, messages("pause_turn"), Some(Terminal::Completed)),
        (
            MESSAGES,
            messages("max_tokens"),
            partial("max_tokens", false),
        ),
        (MESSAGES, messages("refusal"), partial("refusal", true)),
        (
            MESSAGES,
            json!({"type":"message","stop_reason":"end_turn"}),
            Some(Terminal::Completed),
        ),
        (
            MESSAGES,
            json!({"type":"message_start","message":{"stop_reason":null}}),
            None,
        ),
        (
            RESPONSES,
            json!({"type":"response.completed","response":{}}),
            Some(Terminal::Completed),
        ),
        (
            RESPONSES,
            json!({"object":"response","status":"completed"}),
            Some(Terminal::Completed),
        ),
        (
            RESPONSES,
            incomplete("max_output_tokens"),
            partial("max_output_tokens", false),
        ),
        (
            RESPONSES,
            incomplete("content_filter"),
            partial("content_filter", true),
        ),
        (
            RESPONSES,
            json!({"type":"response.in_progress","response":{"status":"in_progress"}}),
            None,
        ),
        // A finished item does not finish the reply.
        (
            RESPONSES,
            json!({"type":"response.output_item.done",
            "item":{"type":"message","status":"completed"}}),
            None,
        ),
        (GEMINI, gemini("STOP"), Some(Terminal::Completed)),
        (GEMINI, gemini("MAX_TOKENS"), partial("MAX_TOKENS", false)),
        (
            GEMINI,
            json!({"response":gemini("SAFETY")}),
            partial("SAFETY", true),
        ),
        (
            GEMINI,
            json!({"promptFeedback":{"blockReason":"OTHER"}}),
            partial("OTHER", true),
        ),
        (GEMINI, gemini("FINISH_REASON_UNSPECIFIED"), None),
        (GEMINI, json!({"candidates":[{"content":{}}]}), None),
    ] {
        assert_eq!(Terminal::read(dialect, &value), expected, "{value}");
    }

    let failed = |dialect, value: Value| match Terminal::read(dialect, &value) {
        Some(Terminal::Failed(failure)) => (failure.kind, failure.code),
        other => panic!("{value}: {other:?}"),
    };
    let named = |kind, code: &str| (kind, Some(code.to_owned()));
    assert_eq!(
        failed(
            RESPONSES,
            json!({"type":"response.failed","response":{"status":"failed",
            "error":{"code":"rate_limit_exceeded","message":"m"}}})
        ),
        named(FailureKind::RateLimit, "rate_limit_exceeded")
    );
    assert_eq!(
        failed(RESPONSES, json!({"object":"response","status":"cancelled"})).0,
        FailureKind::Cancelled
    );
    assert_eq!(
        failed(
            CHAT,
            json!({"choices":[{"finish_reason":"error",
            "error":{"code":"insufficient_quota","message":"m"}}]})
        ),
        named(FailureKind::Billing, "insufficient_quota")
    );
    assert_eq!(
        failed(
            MESSAGES,
            json!({"type":"error","error":{"type":"overloaded_error"}})
        ),
        named(FailureKind::Overloaded, "overloaded_error")
    );
    assert_eq!(
        failed(GEMINI, gemini("MALFORMED_FUNCTION_CALL")),
        named(FailureKind::Internal, "MALFORMED_FUNCTION_CALL")
    );
}

#[test]
fn a_completed_response_can_be_refused_or_empty() {
    let read = |output: Value| {
        for item in output.as_array().unwrap() {
            if responses_item_has_output(item) {
                assert_ne!(
                    ResponsesOutput::read(&json!({"output":[item]})),
                    ResponsesOutput::Empty
                );
            }
        }
        ResponsesOutput::read(&json!({"type":"response.completed",
            "response":{"status":"completed","output":output}}))
    };
    let message = |part: Value| json!([{"type":"message","content":[part]}]);
    assert_eq!(read(json!([])), ResponsesOutput::Empty);
    assert_eq!(read(json!([{"type":"reasoning"}])), ResponsesOutput::Empty);
    let blank = json!({"type":"output_text","text":" "});
    assert_eq!(read(message(blank)), ResponsesOutput::Empty);
    let text = json!({"type":"output_text","text":"a"});
    assert_eq!(read(message(text)), ResponsesOutput::Usable);
    assert_eq!(
        read(json!([{"type":"function_call"}])),
        ResponsesOutput::Usable
    );
    let refusal = json!({"type":"refusal","refusal":"no"});
    assert_eq!(read(message(refusal)), ResponsesOutput::Refused);
}

/// A host that converts a stream learns the cause without reading it again.
#[test]
fn converted_streams_and_replies_report_the_same_failure() {
    let event = |upstream| match upstream {
        CHAT => json!({"error":{"message":"m","type":"tokens","code":"insufficient_quota"}}),
        RESPONSES => json!({"type":"response.failed","response":{"status":"failed",
            "error":{"code":"insufficient_quota","message":"m"}}}),
        MESSAGES => json!({"type":"error","error":{"type":"billing_error","message":"m"}}),
        _ => json!({"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"m"}}),
    };
    for client in TEXT {
        for upstream in TEXT {
            let request = match client {
                RESPONSES => json!({"model":"m","input":"hi"}),
                GEMINI => json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}]}),
                _ => json!({"model":"m","max_tokens":9,
                    "messages":[{"role":"user","content":"hi"}]}),
            };
            let reply = || {
                let pair = DialectPair { client, upstream };
                let options = RequestOptions::default().with_model("m");
                let sent = pair.request_with_options(request.clone(), &options);
                sent.unwrap().into_parts().1
            };
            let context = format!("{client:?} {upstream:?}");
            let wire = Bytes::from(format!("data: {}\n\n", event(upstream)));
            let Some(Terminal::Failed(expected)) = Terminal::read(upstream, &event(upstream))
            else {
                panic!("{context}");
            };
            let mut chunks = reply().chunks();
            assert!(chunks.failure().is_none());
            let _ = chunks.push(wire.clone());
            let end = chunks.finish();
            // Native Messages and GenerateContent streams are not inspected.
            if client == upstream && [MESSAGES, GEMINI].contains(&client) {
                assert_eq!(end.outcome.source, SourceOutcome::Unverified, "{context}");
                assert_eq!(chunks.failure(), None);
            } else {
                assert_eq!(end.outcome.source, SourceOutcome::Failed, "{context}");
                assert_eq!(chunks.failure(), Some(&expected), "{context}");
            }

            let mut whole = reply().collect(CollectLimits {
                wire_bytes: 1 << 16,
                reply_bytes: 1 << 16,
            });
            assert!(whole.push(wire).is_break(), "{context}");
            let Err(ReplyError::Failed { failure, .. }) = whole.finish() else {
                panic!("{context}");
            };
            assert_eq!(*failure, expected, "{context}");
        }
    }
}

/// A type and a status can contradict each other. A failure in either one
/// wins, and only a status that agrees or is missing lets a type end a reply.
#[test]
fn a_responses_type_and_status_end_a_reply_only_together() {
    // C completed, I incomplete, F failed, X cancelled, - has not ended.
    let grid = [
        (Some("response.completed"), "CCCIFXX----"),
        (Some("response.done"), "CCCIFXX----"),
        (Some("response.incomplete"), "IIIIFXX----"),
        (Some("response.failed"), "FFFFFXXFFFF"),
        (Some("response.cancelled"), "XXXXFXXXXXX"),
        (Some("response.canceled"), "XXXXFXXXXXX"),
        (Some("response.created"), "----FXX----"),
        (Some("response.queued"), "----FXX----"),
        (Some("response.in_progress"), "----FXX----"),
        // A whole reply has no type.
        (None, "--CIFXX----"),
    ];
    let statuses = [
        None,
        Some(json!(null)),
        Some(json!("completed")),
        Some(json!("incomplete")),
        Some(json!("failed")),
        Some(json!("cancelled")),
        Some(json!("canceled")),
        Some(json!("in_progress")),
        Some(json!("queued")),
        Some(json!("paused")),
        Some(json!(7)),
    ];
    for (kind, expected) in grid {
        for (status, expected) in statuses.iter().zip(expected.chars()) {
            let mut value = json!({"id":"r","error":null,"output":[{"type":"message",
                "role":"assistant","content":[{"type":"output_text","text":"x"}]}]});
            if let Some(status) = status {
                value["status"] = status.clone();
            }
            if let Some(kind) = kind {
                value = json!({"type":kind,"response":value});
            }
            let end = match Terminal::read(RESPONSES, &value) {
                None => '-',
                Some(Terminal::Completed) => 'C',
                Some(Terminal::Incomplete { .. }) => 'I',
                Some(Terminal::Failed(failure)) if failure.kind == FailureKind::Cancelled => 'X',
                Some(Terminal::Failed(_)) => 'F',
                Some(_) => '?',
            };
            assert_eq!(end, expected, "{kind:?} {status:?}");
        }
    }

    // An error says more than a missing status, but not more than one.
    let mut event = json!({"type":"response.done","response":{"id":"r","output":[],
        "error":{"code":"server_error","message":"m"}}});
    let Some(Terminal::Failed(failure)) = Terminal::read(RESPONSES, &event) else {
        panic!("not a failure");
    };
    assert_eq!(failure.code.as_deref(), Some("server_error"));
    event["response"]["status"] = json!("completed");
    assert_eq!(Terminal::read(RESPONSES, &event), Some(Terminal::Completed));
    // An item has a status of its own.
    for status in ["completed", "incomplete"] {
        let item = json!({"type":"message","status":status});
        let event = json!({"type":"response.output_item.done","item":item});
        assert_eq!(Terminal::read(RESPONSES, &item), None);
        assert_eq!(Terminal::read(RESPONSES, &event), None);
    }
}

/// Some services leave an error detail in a reply that they completed.
#[test]
fn an_error_detail_does_not_override_an_explicit_event() {
    let example = json!({"type":"response.completed","response":{
        "error":{"code":"ignored_detail"},
        "output":[{"type":"image_generation_call","result":"AA=="}]}});
    assert_eq!(
        Terminal::read(RESPONSES, &example),
        Some(Terminal::Completed)
    );

    // C completed, I incomplete, F failed, X cancelled, - has not ended.
    for (kind, status, expected) in [
        ("response.completed", None, 'C'),
        ("response.completed", Some("completed"), 'C'),
        ("response.incomplete", None, 'I'),
        ("response.created", None, '-'),
        ("response.in_progress", None, '-'),
        ("response.queued", None, '-'),
        ("response.completed", Some("queued"), '-'),
        ("response.completed", Some("in_progress"), '-'),
        // Here nothing else says how the reply ended.
        ("response.done", None, 'F'),
        ("response.completed", Some("paused"), 'F'),
        ("response.failed", None, 'F'),
        ("response.completed", Some("failed"), 'F'),
        ("response.cancelled", None, 'X'),
        ("response.canceled", None, 'X'),
        ("response.completed", Some("cancelled"), 'X'),
        ("response.completed", Some("canceled"), 'X'),
    ] {
        let mut event = example.clone();
        event["type"] = json!(kind);
        event["response"]["status"] = json!(status);
        let end = match Terminal::read(RESPONSES, &event) {
            None => '-',
            Some(Terminal::Completed) => 'C',
            Some(Terminal::Incomplete { .. }) => 'I',
            Some(Terminal::Failed(failure)) if failure.kind == FailureKind::Cancelled => 'X',
            Some(Terminal::Failed(_)) => 'F',
            Some(_) => '?',
        };
        assert_eq!(end, expected, "{kind} {status:?}");
    }
    // An error next to the response is more than a detail in it.
    let event = json!({"type":"response.created","error":{"code":"server_error"},"response":{}});
    assert!(matches!(
        Terminal::read(RESPONSES, &event),
        Some(Terminal::Failed(_))
    ));
}
