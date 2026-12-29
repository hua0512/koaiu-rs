//! A host checks the replay state of a request against its own records.
use std::{collections::HashMap, ops::ControlFlow};

use bytes::Bytes;
use koaiu_dialect::{
    Dialect, DialectError, DialectPair, RequestOptions,
    reasoning::{
        ReplayCleaning, ReplayMaterialRef, ReplayTrust, RequestReplay, UnrecoverableReason,
        chat_text_sig_detail_ref, encode_chat_signed_id_inline, encode_chat_signed_id_ref,
        encode_gemini_signature, encode_replay, gemini_sig_key,
    },
    translate::RequestInput,
};
use serde_json::{Value, json};

const CHAT: Dialect = Dialect::OpenAiChatCompletions;
const RESPONSES: Dialect = Dialect::OpenAiResponses;
const MESSAGES: Dialect = Dialect::AnthropicMessages;
const GEMINI: Dialect = Dialect::GeminiGenerateContent;
const SENTINEL: &str = "skip_thought_signature_validator";

/// The host's records: every material that is exactly this value.
fn is_ours(material: ReplayMaterialRef<'_>) -> bool {
    let material = material.into_value();
    let fields = ["signature", "data", "encrypted_content"];
    let mut values = fields.iter().filter_map(|field| material.get(field));
    values.next().is_some_and(|value| value == "ours") && values.next().is_none()
}

/// Clean one body, and check what must hold for every body.
fn cleaned(dialect: Dialect, body: &Value) -> (Value, usize) {
    let wire = Bytes::from(body.to_string());
    let mut replay = RequestReplay::read(&wire, dialect).unwrap();
    let report = replay.clean(ReplayTrust::new(is_ours)).unwrap();
    // Nothing foreign is left, and a second pass has nothing to do.
    let left = replay.visit(|material| {
        assert!(is_ours(material));
        ControlFlow::<()>::Continue(())
    });
    assert!(left.unwrap().is_continue());
    let again = replay.clean(ReplayTrust::new(is_ours)).unwrap();
    assert!(!again.changed && again.removed == 0);
    let out = match replay.into() {
        RequestInput::Wire(out) => {
            assert!(!report.changed);
            assert_eq!(out.as_ptr(), wire.as_ptr(), "the original bytes");
            body.clone()
        }
        RequestInput::Parsed(out) => {
            assert!(report.changed);
            out
        }
    };
    (out, report.removed)
}

#[test]
fn messages_lose_foreign_blocks_and_keep_the_rest() {
    let theirs = encode_gemini_signature("theirs");
    let ours = encode_gemini_signature("ours");
    let call = |signature: &str| {
        json!({"type":"tool_use","id":"c","name":"f","input":{"a":1},
            "thought_signature":signature})
    };
    let mixed = encode_replay(&json!([
        {"type":"reasoning.encrypted","data":"ours"},
        {"type":"reasoning.encrypted","data":"theirs"}]));
    let body = json!({"messages":[{"role":"assistant","content":[
        {"type":"thinking","thinking":"a","signature":"ours"},
        {"type":"thinking","thinking":"b","signature":"theirs"},
        {"type":"thinking","thinking":"c","signature":mixed},
        {"type":"thinking","thinking":"d","signature":"koaiu-gemini-v1:broken"},
        {"type":"redacted_thinking","data":"theirs"},
        {"type":"text","text":"theirs"},
        call(&theirs), call(&ours)]},
        {"role":"assistant","content":[{"type":"thinking","thinking":"e","signature":"theirs"}]}]});
    let mut bare = call("");
    bare.as_object_mut().unwrap().remove("thought_signature");
    let (out, removed) = cleaned(MESSAGES, &body);
    assert_eq!(removed, 6);
    assert_eq!(
        out,
        json!({"messages":[{"role":"assistant","content":[
            {"type":"thinking","thinking":"a","signature":"ours"},
            {"type":"text","text":"theirs"}, bare, call(&ours)]},
            {"role":"assistant","content":[
                {"type":"text","text":"(assistant content removed)"}]}]})
    );
}

/// A client can send this field directly instead of an encoded carrier.
#[test]
fn explicit_details_are_checked_in_every_format() {
    let details = json!([{"type":"reasoning.text","text":"plain"},
        {"type":"reasoning.encrypted","data":"theirs"},
        {"type":"reasoning.encrypted","data":"ours"}]);
    let kept = json!([{"type":"reasoning.text","text":"plain"},
        {"type":"reasoning.encrypted","data":"ours"}]);
    let wrap = |dialect, details: &Value| match dialect {
        CHAT => json!({"messages":[{"role":"assistant","content":"x",
            "reasoning_details":details}]}),
        RESPONSES => json!({"input":[{"type":"reasoning","summary":[],
            "reasoning_details":details}]}),
        _ => json!({"messages":[{"role":"assistant","content":[
            {"type":"thinking","thinking":"plain","reasoning_details":details}]}]}),
    };
    for dialect in [CHAT, RESPONSES, MESSAGES] {
        let (out, removed) = cleaned(dialect, &wrap(dialect, &details));
        assert_eq!((out, removed), (wrap(dialect, &kept), 1), "{dialect:?}");
    }
}

/// Chat clients receive Gemini text signatures in a form of their own. The
/// other formats can carry it too, and it needs the same proof there.
#[test]
fn chat_text_signatures_are_checked_in_every_carrier() {
    let plain = json!({"type":"reasoning.text","text":"plain"});
    let inline = |signature: &str| {
        json!({"type":"reasoning.encrypted","format":"google-gemini-v1","index":0,
            "data":encode_chat_signed_id_inline("", signature)})
    };
    let stored = chat_text_sig_detail_ref(&gemini_sig_key("theirs"), 0);
    // An array goes into the explicit field, an encoded one into the carrier.
    let wrap = |dialect, details: Value| {
        let user = json!({"role":"user","content":"hi"});
        let (mut item, carrier) = match dialect {
            RESPONSES => (
                json!({"type":"reasoning","summary":[]}),
                "encrypted_content",
            ),
            _ => (json!({"type":"thinking","thinking":"plain"}), "signature"),
        };
        let field = if details.is_array() {
            "reasoning_details"
        } else {
            carrier
        };
        item[field] = details;
        match dialect {
            RESPONSES => json!({"model":"m","input":[user, item, user]}),
            _ => json!({"model":"m","max_tokens":9,"messages":[user,
                {"role":"assistant","content":[item, {"type":"text","text":"x"}]}, user]}),
        }
    };
    let foreign = json!([
        plain,
        inline("theirs"),
        stored,
        inline("ours"),
        inline(SENTINEL)
    ]);
    let kept = json!([plain, inline("ours"), inline(SENTINEL)]);
    for dialect in [RESPONSES, MESSAGES] {
        // An entry can go alone. An encoded carrier only goes as a whole.
        assert_eq!(
            cleaned(dialect, &wrap(dialect, foreign.clone())),
            (wrap(dialect, kept.clone()), 2)
        );
        let accepted = wrap(dialect, encode_replay(&kept).into());
        assert_eq!(cleaned(dialect, &accepted), (accepted, 0));
        for details in [json!([inline("theirs")]), json!([stored]), foreign.clone()] {
            for body in [
                wrap(dialect, details.clone()),
                wrap(dialect, encode_replay(&details).into()),
            ] {
                let mut replay = RequestReplay::read(body, dialect).unwrap();
                assert!(replay.clean(ReplayTrust::none()).unwrap().removed > 0);
                let RequestInput::Parsed(out) = replay.into() else {
                    panic!("the body changed");
                };
                assert!(!out.to_string().contains("koaiu-reasoning"));
                for upstream in [CHAT, RESPONSES, MESSAGES, GEMINI] {
                    let pair = DialectPair {
                        client: dialect,
                        upstream,
                    };
                    let options = RequestOptions::default().strip_foreign_reasoning();
                    let sent = pair.request_with_options(out.clone(), &options).unwrap();
                    let sent = std::str::from_utf8(sent.body()).unwrap();
                    for entry in [inline("theirs"), inline("ours"), stored.clone()] {
                        let data = entry["data"].as_str().unwrap();
                        assert!(!sent.contains(data), "{dialect:?} to {upstream:?}");
                    }
                }
            }
        }
    }

    // A host finds the same record, whichever format brings it back.
    let details = json!([plain, inline("theirs"), stored]);
    let chat = json!({"messages":[{"role":"assistant","content":"x",
        "reasoning_details":details}]});
    let records = [
        json!({"type":"gemini_signature","signature":"theirs"}),
        json!({"type":"gemini_signature_key","key":gemini_sig_key("theirs")}),
    ];
    for (dialect, body) in [
        (CHAT, chat),
        (RESPONSES, wrap(RESPONSES, details.clone())),
        (MESSAGES, wrap(MESSAGES, encode_replay(&details).into())),
    ] {
        let mut seen = Vec::new();
        let replay = RequestReplay::read(body, dialect).unwrap();
        let visited = replay.visit(|material| {
            assert_eq!(material.dialect(), GEMINI);
            seen.push(material.into_value());
            ControlFlow::<()>::Continue(())
        });
        assert!(visited.unwrap().is_continue());
        assert_eq!(seen, records, "{dialect:?}");
    }
}

#[test]
fn gemini_calls_follow_the_first_call_rule() {
    let call = |id: &str, signature: Option<&str>| {
        let mut part = json!({"functionCall":{"id":id,"name":"f","args":{"a":1}}});
        if let Some(signature) = signature {
            part["thoughtSignature"] = signature.into();
        }
        part
    };
    let turn = |parts: Value| json!({"contents":[{"role":"model","parts":parts}]});
    let cases = [
        // A foreign signature on the first call becomes the bypass marker.
        (
            json!([call("1", Some("theirs")), call("2", None)]),
            json!([call("1", Some(SENTINEL)), call("2", None)]),
            1,
        ),
        // Parallel calls after it lose signatures of their own.
        (
            json!([call("1", None), call("2", Some("theirs"))]),
            json!([call("1", Some(SENTINEL)), call("2", None)]),
            1,
        ),
        // A trusted first call stays signed.
        (
            json!([call("1", Some("ours")), call("2", Some("theirs"))]),
            json!([call("1", Some("ours")), call("2", None)]),
            1,
        ),
        // Text stays without its signature. An empty thought goes.
        (
            json!([{"text":"","thought":true,"thoughtSignature":"theirs"},
                {"text":"hi","thoughtSignature":"theirs"}]),
            json!([{"text":"hi"}]),
            2,
        ),
        // The bypass marker is Google's own and needs no proof.
        (
            json!([call("1", Some(SENTINEL))]),
            json!([call("1", Some(SENTINEL))]),
            0,
        ),
    ];
    for (sent, expected, count) in cases {
        assert_eq!(
            cleaned(GEMINI, &turn(sent.clone())),
            (turn(expected.clone()), count)
        );
        let wrapped = json!({"request":turn(sent)});
        assert_eq!(
            cleaned(GEMINI, &wrapped),
            (json!({"request":turn(expected)}), count)
        );
    }
}

#[test]
fn responses_keep_summaries_links_and_readable_items() {
    let body = json!({"input":[
        {"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"plain"}],
            "encrypted_content":"theirs"},
        {"type":"reasoning","id":"rs_2","summary":[],"encrypted_content":"theirs"},
        {"type":"reasoning","id":"rs_3","summary":[],"encrypted_content":"ours"},
        {"type":"function_call","id":"fc_1","status":"completed","call_id":"c1","name":"f",
            "arguments":"{}","thought_signature":encode_gemini_signature("theirs")},
        {"type":"function_call_output","call_id":"c1",
            "output":[{"type":"encrypted_content","encrypted_content":"theirs"}]},
        {"type":"compaction","summary":"plain","encrypted_content":"theirs"},
        {"type":"item_reference","id":"rs_3"}]});
    let (mut out, removed) = cleaned(RESPONSES, &body);
    assert_eq!(removed, 5);
    let mut expected = json!([
        {"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"plain"}]},
        {"type":"reasoning","id":"rs_3","summary":[],"encrypted_content":"ours"},
        {"type":"function_call","id":"fc_1","status":"completed","call_id":"c1","name":"f",
            "arguments":"{}"},
        {"type":"function_call_output","call_id":"c1","output":""},
        {"type":"compaction","summary":"plain"},
        {"type":"item_reference","id":"rs_3"}]);
    assert_eq!(out["input"], expected);

    // Item IDs are a separate choice and need no replay field to be present.
    let mut replay = RequestReplay::read(out.take(), RESPONSES).unwrap();
    assert_eq!(replay.drop_item_ids().unwrap(), 3);
    let RequestInput::Parsed(out) = replay.into() else {
        panic!("the body changed");
    };
    for item in expected.as_array_mut().unwrap() {
        if item["type"] != "item_reference" {
            item.as_object_mut().unwrap().remove("id");
        }
        item.as_object_mut().unwrap().remove("status");
    }
    assert_eq!(out["input"], expected);

    // Without its status, an unfinished call would look complete.
    let call = |kind: &str| json!({"type":kind,"call_id":"c1","name":"f","status":"incomplete"});
    let input = json!([
        call("function_call"),
        call("custom_tool_call"),
        call("message")
    ]);
    let mut replay = RequestReplay::read(json!({"input":input}), RESPONSES).unwrap();
    assert_eq!(replay.drop_item_ids().unwrap(), 1);
    let RequestInput::Parsed(out) = replay.into() else {
        panic!("the body changed");
    };
    let status = [0, 1, 2].map(|index| out["input"][index].get("status").is_some());
    assert_eq!(status, [true, true, false]);
}

#[test]
fn unrecoverable_history_changes_nothing_and_names_the_material() {
    let body = json!({"input":[
        {"type":"reasoning","summary":[],"encrypted_content":"theirs"},
        {"type":"compaction","encrypted_content":"theirs too"},
        {"type":"message","role":"user","content":"hi"}]});
    let wire = Bytes::from(body.to_string());
    let mut replay = RequestReplay::read(&wire, RESPONSES).unwrap();
    // The host can find the issuer before it chooses an upstream.
    let required = replay.visit_required(|material| ControlFlow::Break(material.into_value()));
    let ControlFlow::Break(required) = required else {
        panic!("the compaction is required");
    };
    assert_eq!(required["encrypted_content"], "theirs too");

    let mut asked = 0;
    let error = replay
        .clean(ReplayTrust::new(|_| {
            asked += 1;
            false
        }))
        .unwrap_err();
    assert_eq!(asked, 1);
    assert_eq!(error.reason(), UnrecoverableReason::Compaction);
    let material = error.material().unwrap();
    assert_eq!(material.dialect(), RESPONSES);
    assert_eq!(material.into_value(), required);
    assert!(!format!("{error:?} {error}").contains("theirs"));

    // The same request can still go to the issuer, byte for byte.
    assert!(replay.clean(ReplayTrust::new(|_| true)).is_ok());
    let RequestInput::Wire(out) = replay.into() else {
        panic!("an accepted body keeps its bytes");
    };
    assert_eq!(out.as_ptr(), wire.as_ptr());

    let malformed = json!({"input":[
        {"type":"compaction","encrypted_content":"koaiu-reasoning-v1:broken"}]});
    let mut replay = RequestReplay::read(malformed, RESPONSES).unwrap();
    let error = replay.clean(ReplayTrust::new(|_| true)).unwrap_err();
    assert!(error.material().is_none());
}

#[test]
fn chat_references_need_a_signature_of_the_same_signer() {
    let keys = [gemini_sig_key("ours"), gemini_sig_key("theirs")];
    let signed = keys
        .each_ref()
        .map(|key| encode_chat_signed_id_ref("call", key));
    let body = json!({"messages":[
        {"role":"assistant","content":null,"tool_calls":[
            {"id":signed[0],"type":"function","function":{"name":"f","arguments":"{}"}},
            {"id":signed[1],"type":"function","function":{"name":"g","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":signed[1],"content":"done"}]});
    let mut replay = RequestReplay::read(body.clone(), CHAT).unwrap();
    assert_eq!(replay.gemini_signature_keys(), [&keys[1][..], &keys[0][..]]);
    let resolved = HashMap::from([(keys[0].clone(), "ours".to_owned())]);
    let trust = ReplayTrust::none().with_gemini_signatures(&resolved);
    assert_eq!(replay.clean(trust).unwrap().removed, 2);
    let RequestInput::Parsed(out) = replay.into() else {
        panic!("the body changed");
    };
    assert_eq!(
        out["messages"][0]["tool_calls"][0]["id"],
        signed[0].as_str()
    );
    // Chat reads the first ID as `call`, so the second needs another one.
    assert_eq!(out["messages"][0]["tool_calls"][1]["id"], "call_2");
    assert_eq!(out["messages"][1]["tool_call_id"], "call_2");
}

/// The convenience path must not depend on a parse for ordinary requests,
/// and must not miss a field because of how it is spelled.
#[test]
fn only_possible_replay_fields_cost_a_parse() {
    // Not JSON, so any parse would fail.
    for dialect in [CHAT, RESPONSES, MESSAGES, GEMINI] {
        for body in ["", "{ordinary text \\u003c", "{caf\\u00e9"] {
            let wire = Bytes::from_static(body.as_bytes());
            let mut replay = RequestReplay::read(&wire, dialect).unwrap();
            let report = replay.clean(ReplayTrust::none()).unwrap();
            assert_eq!(report, ReplayCleaning::default());
            assert!(matches!(replay.into(), RequestInput::Wire(out) if out == body));
        }
    }
    for name in ["signature", "\\u0073ignature", "signatur\\u0065"] {
        let text = format!(
            r#"{{"messages":[{{"role":"assistant","content":[
                {{"type":"thinking","thinking":"a","{name}":"theirs"}},
                {{"type":"text","text":"b"}}]}}]}}"#
        );
        let wire = Bytes::from(text.clone());
        let mut replay = RequestReplay::read(&wire, MESSAGES).unwrap();
        let report = replay.clean(ReplayTrust::none()).unwrap();
        assert_eq!(report.removed, 1, "{name}");

        let broken = Bytes::from(text + "]");
        let error = RequestReplay::read(&broken, MESSAGES).err().unwrap();
        assert!(matches!(error, DialectError::InvalidJson(_)));
    }
}

/// Parsers disagree about repeated keys. Whatever was checked must be what the
/// upstream receives, however the client hides the other value.
#[test]
fn a_repeated_key_cannot_hide_a_signature() {
    let signed = encode_chat_signed_id_ref("call", &gemini_sig_key("theirs"));
    let block = |fields: &str| {
        format!(r#"{{"messages":[{{"role":"assistant","content":[{{{fields}}}]}}]}}"#)
    };
    let thinking = r#""type":"thinking","thinking":"a","#;
    let bodies = [
        block(&format!(
            r#"{thinking}"signature":"theirs","signature":"ours""#
        )),
        block(&format!(
            r#"{thinking}"\u0073ignature":"theirs","signature":"ours""#
        )),
        block(r#""type":"redacted_thinking","data":"theirs","type":"text","text":"a","data":"b""#),
        block(&format!(
            r#""type":"tool_use","id":"{signed}","id":"call","name":"f","input":{{}}"#
        )),
        format!(
            r#"{{"messages":[{{"role":"assistant","content":[
                {{{thinking}"signature":"theirs"}}]}}],"messages":[]}}"#
        ),
    ];
    for body in bodies {
        let wire = Bytes::from(body);
        let mut replay = RequestReplay::read(&wire, MESSAGES).unwrap();
        let report = replay.clean(ReplayTrust::new(is_ours)).unwrap();
        assert_eq!((report.removed, report.changed), (0, true));
        let RequestInput::Parsed(out) = replay.into() else {
            panic!("the original bytes are ambiguous: {wire:?}");
        };
        assert_eq!(out, serde_json::from_slice::<Value>(&wire).unwrap());
        let out = out.to_string();
        assert!(!out.contains("theirs") && !out.contains(&signed), "{out}");
    }

    // Repeated keys that cannot hold replay state keep the original bytes.
    let ours = encode_gemini_signature("ours");
    for body in [
        block(&format!(
            r#""type":"tool_use","id":"c","name":"f","input":{{"a":1,"a":2}},
                "thought_signature":"{ours}""#
        )),
        r#"{"tools":[{"input_schema":{"a":1,"a":2}}],"signature":"a"}"#.to_owned(),
        r#"{"system":"a","system":"b"}"#.to_owned(),
    ] {
        let wire = Bytes::from(body);
        let mut replay = RequestReplay::read(&wire, MESSAGES).unwrap();
        let report = replay.clean(ReplayTrust::new(is_ours)).unwrap();
        assert_eq!(report, ReplayCleaning::default(), "{wire:?}");
        assert!(matches!(replay.into(), RequestInput::Wire(out) if out.as_ptr() == wire.as_ptr()));
    }
}

/// The check for repeated keys must not read any value differently.
#[test]
fn a_changed_body_keeps_every_other_value() {
    let wire = Bytes::from_static(
        br#"{"n":[0,-0,-1,1.5,-2.5e-3,1e2,18446744073709551615,-9223372036854775808,
            123456789012345678901234567890,true,false,null],"z":{},
            "a":[[],{"\u00e9\n":"\ud83d\ude00"}],
            "messages":[{"role":"assistant","content":[
            {"type":"redacted_thinking","data":"theirs"},{"type":"text","text":"x"}]}]}"#,
    );
    let mut expected: Value = serde_json::from_slice(&wire).unwrap();
    let content = &mut expected["messages"][0]["content"];
    content.as_array_mut().unwrap().remove(0);
    let mut replay = RequestReplay::read(&wire, MESSAGES).unwrap();
    assert_eq!(replay.clean(ReplayTrust::none()).unwrap().removed, 1);
    let RequestInput::Parsed(out) = replay.into() else {
        panic!("the body changed");
    };
    assert_eq!(out.to_string(), expected.to_string());
}

/// The result goes straight into a conversion, for any pair.
#[test]
fn a_checked_request_converts_without_another_step() {
    let body = Bytes::from(
        json!({"model":"m","max_tokens":9,"messages":[
            {"role":"user","content":"hi"},
            {"role":"assistant","content":[
                {"type":"thinking","thinking":"a","signature":"theirs"},
                {"type":"text","text":"hello"}]},
            {"role":"user","content":"go on"}]})
        .to_string(),
    );
    for upstream in [CHAT, RESPONSES, MESSAGES, GEMINI] {
        let pair = DialectPair {
            client: MESSAGES,
            upstream,
        };
        // Strict conversion rejects the signature that it cannot carry.
        let strict = pair.request(&body);
        assert_eq!(strict.is_ok(), upstream == MESSAGES, "{upstream:?}");
        let mut replay = RequestReplay::read(&body, MESSAGES).unwrap();
        replay.clean(ReplayTrust::none()).unwrap();
        let sent = pair
            .request_with_options(replay, &RequestOptions::default())
            .unwrap();
        let sent = std::str::from_utf8(sent.body()).unwrap();
        assert!(sent.contains("hello") && !sent.contains("theirs"));
    }
}
