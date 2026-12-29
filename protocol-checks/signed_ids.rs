//! Call IDs that carry a Gemini signature, in every format that can hold one.
use std::{
    collections::{BTreeSet, HashMap},
    ops::ControlFlow,
};

use bytes::Bytes;
use koaiu_dialect::{
    Dialect, DialectPair, RequestOptions,
    diagnostics::{ConversionCode, Omission},
    reasoning::{
        ReplayCleaning, ReplayMaterialRef, ReplayTrust, RequestReplay, UnrecoverableReason,
        encode_chat_signed_id_inline as inline, encode_chat_signed_id_ref, gemini_sig_key,
        rewrite_chat_gemini_signatures_for_passthrough, visit_response_replay_materials,
    },
    translate::RequestInput,
};
use serde_json::{Value, json};

const CHAT: Dialect = Dialect::OpenAiChatCompletions;
const RESPONSES: Dialect = Dialect::OpenAiResponses;
const MESSAGES: Dialect = Dialect::AnthropicMessages;
const GEMINI: Dialect = Dialect::GeminiGenerateContent;
const ALL: [Dialect; 4] = [CHAT, RESPONSES, MESSAGES, GEMINI];

fn stored(id: &str, signature: &str) -> String {
    encode_chat_signed_id_ref(id, &gemini_sig_key(signature))
}

fn is_ours(material: ReplayMaterialRef<'_>) -> bool {
    match material {
        ReplayMaterialRef::GeminiSignature(signature) => signature == "ours",
        ReplayMaterialRef::GeminiSignatureKey(key) => key == gemini_sig_key("ours"),
        _ => false,
    }
}

/// One step of a history, by its ID.
#[derive(Clone, Copy, Debug)]
enum Step<'a> {
    Call(&'a str),
    Result(&'a str),
}
use Step::{Call, Result as Reply};

fn history(dialect: Dialect, steps: &[Step<'_>]) -> Value {
    let turns = steps.iter().map(|step| match (dialect, *step) {
        (CHAT, Call(id)) => json!({"role":"assistant","content":null,"tool_calls":[
            {"id":id,"type":"function","function":{"name":"f","arguments":"{}"}}]}),
        (CHAT, Reply(id)) => json!({"role":"tool","tool_call_id":id,"content":"done"}),
        (RESPONSES, Call(id)) => json!({"type":"function_call","id":format!("fc_{id}"),
            "call_id":id,"name":"f","arguments":"{}"}),
        (RESPONSES, Reply(id)) => json!({"type":"function_call_output","call_id":id,
            "output":"done"}),
        (MESSAGES, Call(id)) => json!({"role":"assistant","content":[
            {"type":"tool_use","id":id,"name":"f","input":{}}]}),
        (MESSAGES, Reply(id)) => json!({"role":"user","content":[
            {"type":"tool_result","tool_use_id":id,"content":"done"}]}),
        (_, Call(id)) => json!({"role":"model","parts":[
            {"functionCall":{"id":id,"name":"f","args":{}}}]}),
        (_, Reply(id)) => json!({"role":"user","parts":[
            {"functionResponse":{"id":id,"name":"f","response":{"result":"done"}}}]}),
    });
    let turns: Vec<_> = turns.collect();
    match dialect {
        CHAT => json!({"model":"m","messages":turns}),
        RESPONSES => json!({"model":"m","input":turns}),
        MESSAGES => json!({"model":"m","max_tokens":9,"messages":turns}),
        _ => json!({"contents":turns}),
    }
}

/// The IDs of calls and results, in wire order.
fn ids(dialect: Dialect, body: &Value) -> Vec<String> {
    fn collect(value: &Value, dialect: Dialect, out: &mut Vec<String>) {
        let fields: &[&str] = match dialect {
            CHAT => &["/id", "/tool_call_id"],
            RESPONSES => &["/call_id"],
            MESSAGES => &["/id", "/tool_use_id"],
            _ => &["/functionCall/id", "/functionResponse/id"],
        };
        for id in fields.iter().filter_map(|field| value.pointer(field)) {
            out.push(id.as_str().unwrap().to_owned());
        }
        let nested = value.as_array().into_iter().flatten();
        let fields = value.as_object().into_iter().flat_map(|map| map.values());
        for value in nested.chain(fields) {
            collect(value, dialect, out);
        }
    }
    let mut out = Vec::new();
    collect(body, dialect, &mut out);
    out
}

struct Cleaned {
    body: Value,
    report: ReplayCleaning,
}

fn clean(
    dialect: Dialect,
    body: &Value,
    trust: ReplayTrust<'_>,
) -> Result<Cleaned, UnrecoverableReason> {
    let wire = Bytes::from(body.to_string());
    let mut replay = RequestReplay::read(&wire, dialect).unwrap();
    let result = replay.clean(trust);
    let out = match RequestInput::from(replay) {
        RequestInput::Wire(out) => {
            assert_eq!(out.as_ptr(), wire.as_ptr());
            body.clone()
        }
        RequestInput::Parsed(out) => out,
    };
    match result {
        Ok(report) => {
            assert_eq!(report.changed, out != *body);
            Ok(Cleaned { body: out, report })
        }
        Err(error) => {
            assert_eq!(out, *body, "an error changes nothing");
            Err(error.reason())
        }
    }
}

fn materials(dialect: Dialect, body: &Value) -> Vec<Value> {
    let wire = Bytes::from(body.to_string());
    let replay = RequestReplay::read(&wire, dialect).unwrap();
    let mut seen = Vec::new();
    let _ = replay
        .visit(|material| {
            seen.push(material.into_value());
            ControlFlow::<()>::Continue(())
        })
        .unwrap();
    seen
}

/// Only the exact form that Chat encoders write is a signature.
#[test]
fn ordinary_ids_stay_as_they_are() {
    let key = gemini_sig_key("theirs");
    let ordinary = [
        "call_0".to_owned(),
        "call__tsunami".to_owned(),
        "call__ts".to_owned(),
        "call__ts4_".to_owned(),
        // Nothing comes before the mark.
        "__ts4__ours".to_owned(),
        // Cut off by a client, so the length is wrong.
        inline("call", "a longer signature")[..20].to_owned(),
        format!("call__tsk15__{key}"),
        format!("call__tsk__{key}"),
        "call__ts4__o!rs".to_owned(),
    ];
    for dialect in ALL {
        for id in &ordinary {
            // The item ID puts a prefix before the mark.
            if dialect == RESPONSES && id.starts_with("__") {
                continue;
            }
            let body = history(dialect, &[Call(id), Reply(id)]);
            assert!(materials(dialect, &body).is_empty(), "{dialect:?} {id}");
            let out = clean(dialect, &body, ReplayTrust::none()).unwrap();
            assert_eq!(out.report, ReplayCleaning::default(), "{dialect:?} {id}");
            // They also stay next to an ID that changes.
            let theirs = inline("other", "theirs");
            let steps = [Call(id), Reply(id), Call(&theirs), Reply(&theirs)];
            let out = clean(dialect, &history(dialect, &steps), ReplayTrust::none()).unwrap();
            assert_eq!(ids(dialect, &out.body), [id, id, "other", "other"]);
        }
    }
}

#[test]
fn foreign_signatures_leave_ids_and_trusted_ones_stay() {
    let signed = [
        inline("a", "theirs"),
        stored("b", "theirs"),
        inline("c", "ours"),
        stored("d", "ours"),
        inline("e", "skip_thought_signature_validator"),
    ];
    let steps: Vec<_> = signed.iter().flat_map(|id| [Call(id), Reply(id)]).collect();
    let expected = [
        &"a".to_owned(),
        &"b".to_owned(),
        &signed[2],
        &signed[3],
        &signed[4],
    ];
    let expected: Vec<_> = expected.iter().flat_map(|id| [*id, *id]).collect();
    let known = HashMap::from([(gemini_sig_key("ours"), "ours".to_owned())]);
    for dialect in ALL {
        let body = history(dialect, &steps);
        let seen = materials(dialect, &body);
        for record in [
            json!({"type":"gemini_signature","signature":"theirs"}),
            json!({"type":"gemini_signature_key","key":gemini_sig_key("theirs")}),
            json!({"type":"gemini_signature","signature":"ours"}),
            json!({"type":"gemini_signature_key","key":gemini_sig_key("ours")}),
        ] {
            assert!(seen.contains(&record), "{dialect:?} {record}");
        }
        // Accepted by the host's own test or by the keys it resolved.
        for trust in [
            ReplayTrust::new(is_ours),
            ReplayTrust::none().with_gemini_signatures(&known),
        ] {
            let out = clean(dialect, &body, trust).unwrap();
            assert_eq!(
                ids(dialect, &out.body).iter().collect::<Vec<_>>(),
                expected,
                "{dialect:?}"
            );
            assert!(materials(dialect, &out.body).iter().all(|material| {
                is_ours(ReplayMaterialRef::GeminiSignature(
                    material["signature"].as_str().unwrap_or_default(),
                )) || material["key"] == gemini_sig_key("ours")
            }));
        }
        let replay = RequestReplay::read(body.clone(), dialect).unwrap();
        let keys = replay.gemini_signature_keys();
        assert_eq!(keys, [gemini_sig_key("ours"), gemini_sig_key("theirs")]);
        assert_eq!(
            clean(dialect, &body, ReplayTrust::new(|_| true))
                .unwrap()
                .body,
            body
        );
    }
}

/// Replies that name no IDs are numbered from zero each time, so a history can
/// hold the same call ID with several signatures.
#[test]
fn distinct_ids_never_become_one() {
    let turns = [
        inline("call_0", "first"),
        stored("call_0", "second"),
        "call_0_2".to_owned(),
        inline("call_0", "third"),
    ];
    let steps: Vec<_> = turns.iter().flat_map(|id| [Call(id), Reply(id)]).collect();
    for dialect in ALL {
        let out = clean(dialect, &history(dialect, &steps), ReplayTrust::none()).unwrap();
        let expected = ["call_0", "call_0_3", "call_0_2", "call_0_4"];
        let expected: Vec<_> = expected.iter().flat_map(|id| [*id, *id]).collect();
        assert_eq!(ids(dialect, &out.body), expected, "{dialect:?}");
        // A client sends the history again with one more turn.
        for turns in [2, 4] {
            let out = clean(
                dialect,
                &history(dialect, &steps[..turns]),
                ReplayTrust::none(),
            );
            let out = ids(dialect, &out.unwrap().body);
            assert_eq!(out[..2], expected[..2]);
        }
    }
    // The rewrite for a native Chat upstream moves the signature to its field.
    let mut body = history(CHAT, &steps);
    let known = HashMap::from([(gemini_sig_key("second"), "second".to_owned())]);
    let report = rewrite_chat_gemini_signatures_for_passthrough(&mut body, &known);
    assert_eq!((report.stripped, report.restored), (4, 2));
    let out: BTreeSet<_> = ids(CHAT, &body).into_iter().collect();
    assert_eq!(out.len(), 4);
    assert_eq!(
        body["messages"][2]["tool_calls"][0]["extra_content"]["google"]["thought_signature"],
        "second"
    );
}

#[test]
fn an_unresolved_link_is_an_error_and_changes_nothing() {
    let theirs = inline("lost", "theirs");
    let other = inline("other", "theirs");
    for dialect in ALL {
        let body = history(dialect, &[Call(&other), Reply(&other), Reply(&theirs)]);
        let wire = Bytes::from(body.to_string());
        let mut replay = RequestReplay::read(&wire, dialect).unwrap();
        // The host can find out before it chooses an upstream.
        let required = replay.visit_required(|material| ControlFlow::Break(material.into_value()));
        let record = json!({"type":"gemini_signature","signature":"theirs"});
        assert_eq!(required, ControlFlow::Break(record.clone()));
        let error = replay.clean(ReplayTrust::none()).unwrap_err();
        assert_eq!(error.reason(), UnrecoverableReason::UnresolvedId);
        assert_eq!(error.material().unwrap().into_value(), record);
        let shown = format!("{error} {error:?}");
        assert!(!shown.contains("theirs") && !shown.contains("lost") && !shown.contains("__ts"));
        let RequestInput::Wire(out) = replay.into() else {
            panic!("the original bytes");
        };
        assert_eq!(out.as_ptr(), wire.as_ptr());
        assert!(clean(dialect, &body, ReplayTrust::new(|_| true)).is_ok());
        // Without a signature it is the upstream's business.
        let body = history(dialect, &[Call(&other), Reply(&other), Reply("lost")]);
        assert!(clean(dialect, &body, ReplayTrust::none()).is_ok());
    }
    // An item that only the provider has.
    for reference in [
        json!({"type":"item_reference","id":theirs}),
        json!({"id":theirs}),
    ] {
        let body = json!({"model":"m","input":[reference]});
        let result = clean(RESPONSES, &body, ReplayTrust::none());
        assert_eq!(result.err(), Some(UnrecoverableReason::UnresolvedId));
    }
}

/// A call and its result can be signed differently. Chat reads such IDs
/// without the signature. The other formats compare them as they are.
#[test]
fn links_with_different_signatures() {
    let ours = inline("a", "ours");
    let theirs = inline("a", "theirs");
    let cases = [
        // The call keeps its trusted ID, and the result follows it.
        (Call(&ours), Reply(&theirs), Ok([&ours[..], &ours[..]])),
        (Call(&theirs), Reply(&ours), Ok(["a", "a"])),
        (Call(&theirs), Reply("a"), Ok(["a", "a"])),
        (Call("a"), Reply(&theirs), Ok(["a", "a"])),
        (Call(&ours), Reply("a"), Ok([&ours[..], "a"])),
    ];
    for (call, reply, expected) in cases {
        let out = clean(
            CHAT,
            &history(CHAT, &[call, reply]),
            ReplayTrust::new(is_ours),
        );
        let out = out.map(|out| ids(CHAT, &out.body));
        assert_eq!(
            out,
            expected.map(|ids: [&str; 2]| ids.map(str::to_owned).to_vec())
        );
    }
    // Two calls are open, and the result fits both.
    let open = [Call(&ours), Call(&theirs), Reply("a")];
    let result = clean(CHAT, &history(CHAT, &open), ReplayTrust::new(is_ours));
    assert_eq!(result.err(), Some(UnrecoverableReason::UnresolvedId));
    // One after the other is clear.
    let turns = [Call(&theirs), Reply("a"), Call(&ours), Reply("a")];
    let out = clean(CHAT, &history(CHAT, &turns), ReplayTrust::new(is_ours)).unwrap();
    assert_eq!(ids(CHAT, &out.body), ["a_2", "a_2", &ours, "a"]);

    for dialect in [RESPONSES, MESSAGES, GEMINI] {
        let result = clean(
            dialect,
            &history(dialect, &[Call(&ours), Reply(&theirs)]),
            ReplayTrust::new(is_ours),
        );
        assert_eq!(result.err(), Some(UnrecoverableReason::UnresolvedId));
        // A result that belonged to nothing must not gain a call.
        let steps = [Call(&theirs), Reply("a")];
        let out = clean(dialect, &history(dialect, &steps), ReplayTrust::none()).unwrap();
        assert_eq!(ids(dialect, &out.body), ["a_2", "a"], "{dialect:?}");
    }
}

/// IDs outside of calls and results that name the same thing.
#[test]
fn other_links_follow() {
    let signed = inline("call_0", "theirs");
    let item = format!("fc_{signed}");
    let body = json!({"input":[
        {"type":"function_call","id":item,"call_id":signed,"name":"f","arguments":"{}"},
        {"type":"item_reference","id":item},
        {"type":"custom_tool_call_output","call_id":signed,"output":"done"}]});
    let out = clean(RESPONSES, &body, ReplayTrust::none()).unwrap();
    assert_eq!(
        out.body,
        json!({"input":[
            {"type":"function_call","id":"fc_call_0","call_id":"call_0","name":"f",
                "arguments":"{}"},
            {"type":"item_reference","id":"fc_call_0"},
            {"type":"custom_tool_call_output","call_id":"call_0","output":"done"}]})
    );
    assert_eq!(out.report.removed, 4);

    let body = |id: &str| {
        json!({"messages":[{"role":"assistant","content":[
            {"type":"server_tool_use","id":id,"name":"code_execution","input":{}},
            {"type":"tool_use","id":"call_1","name":"f","input":{"id":signed},
                "caller":{"type":"code_execution_20250825","tool_id":id}},
            {"type":"code_execution_tool_result","tool_use_id":id,"content":[]},
            {"type":"text","text":signed}]}]})
    };
    // Arguments and text only look the same.
    let out = clean(MESSAGES, &body(&signed), ReplayTrust::none()).unwrap();
    assert_eq!(out.body, body("call_0"));

    let body = |id: &str| {
        json!({"request":{"contents":[{"role":"model","parts":[
            {"function_call":{"id":id,"name":"f","args":{}}}]},
            {"role":"user","parts":[{"function_response":{"id":id,"name":"f"}}]}]}})
    };
    let out = clean(GEMINI, &body(&signed), ReplayTrust::none()).unwrap();
    assert_eq!(out.body, body("call_0"));
}

/// A host records what a reply issues, in the format of either side, and finds
/// the same record when it comes back.
#[test]
fn replies_show_what_requests_bring_back() {
    for signed in [inline("a", "ours"), stored("a", "ours")] {
        let replies = [
            (
                CHAT,
                json!({"choices":[{"message":{"tool_calls":[{"id":signed}]}}]}),
            ),
            (
                CHAT,
                json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":signed}]}}]}),
            ),
            (
                RESPONSES,
                json!({"output":[{"type":"function_call","call_id":signed}]}),
            ),
            (
                RESPONSES,
                json!({"item":{"type":"function_call","call_id":signed}}),
            ),
            (
                MESSAGES,
                json!({"content":[{"type":"tool_use","id":signed}]}),
            ),
            (
                MESSAGES,
                json!({"content_block":{"type":"tool_use","id":signed}}),
            ),
            (
                GEMINI,
                json!({"candidates":[{"content":{"parts":[
                {"functionCall":{"id":signed}}]}}]}),
            ),
        ];
        for (dialect, reply) in replies {
            let mut issued = Vec::new();
            let _ = visit_response_replay_materials(&reply, dialect, &mut |material| {
                Ok(material.visit_opaque_materials(|material| {
                    issued.push(material.into_value());
                    ControlFlow::<()>::Continue(())
                }))
            })
            .unwrap();
            assert_eq!(issued.len(), 1, "{dialect:?} {reply}");
            for client in ALL {
                let body = history(client, &[Call(&signed), Reply(&signed)]);
                let trust = ReplayTrust::new(|material| issued.contains(&material.into_value()));
                assert_eq!(clean(client, &body, trust).unwrap().report.removed, 0);
            }
        }
    }
}

/// What an upstream gets for a body that the host did not clean.
fn sent(client: Dialect, upstream: Dialect, body: &Value) -> koaiu_dialect::Result<Value> {
    let options = RequestOptions::default()
        .with_model("m")
        .omit_unusable_signatures();
    let pair = DialectPair { client, upstream };
    let sent = pair.request_with_options(body.clone(), &options)?;
    Ok(serde_json::from_slice(sent.body()).unwrap())
}

/// Conversion alone takes the signature off Chat IDs, so it has to keep the
/// calls apart like cleaning does.
#[test]
fn chat_calls_stay_apart_without_cleaning() {
    let first = inline("call_0", "first");
    let second = inline("call_0", "second");
    let parallel = |results: [&str; 2]| {
        let call =
            |id: &str| json!({"id":id,"type":"function","function":{"name":"f","arguments":"{}"}});
        let result = |id: &str| json!({"role":"tool","tool_call_id":id,"content":id});
        json!({"model":"m","messages":[
            {"role":"assistant","content":null,"tool_calls":[call(&first), call(&second)]},
            result(results[0]), result(results[1])]})
    };
    let cases = [
        // One call in each of two rounds.
        (
            history(
                CHAT,
                &[Call(&first), Reply(&first), Call(&second), Reply(&second)],
            ),
            ["call_0", "call_0", "call_0_2", "call_0_2"],
        ),
        // Two calls in one round, with the results the other way around.
        (
            parallel([&second, &first]),
            ["call_0", "call_0_2", "call_0_2", "call_0"],
        ),
        // The client signs only one of two IDs. The ordinary one stays.
        (
            history(
                CHAT,
                &[Call(&first), Reply(&first), Call("call_0"), Reply("call_0")],
            ),
            ["call_0_2", "call_0_2", "call_0", "call_0"],
        ),
        // A result without the signature belongs to the call that waits.
        (
            history(
                CHAT,
                &[
                    Call("call_0"),
                    Reply("call_0"),
                    Call(&first),
                    Reply("call_0"),
                ],
            ),
            ["call_0", "call_0", "call_0_2", "call_0_2"],
        ),
    ];
    for upstream in [RESPONSES, MESSAGES, GEMINI] {
        for (body, expected) in &cases {
            let out = sent(CHAT, upstream, body).unwrap();
            let mut out = ids(upstream, &out);
            // Messages and Gemini get results in the order of their calls.
            if upstream != RESPONSES && *body == cases[1].0 {
                out.swap(2, 3);
            }
            assert_eq!(out, *expected, "{upstream:?}");
        }
        // Which call did the client mean? The answer must not be a guess.
        let error = sent(CHAT, upstream, &parallel(["call_0", "call_0"])).unwrap_err();
        let shown = format!("{error} {error:?}");
        let diagnostic = error.diagnostic(CHAT, upstream);
        assert_eq!(diagnostic.code, ConversionCode::UnresolvedHistory);
        assert_eq!(diagnostic.path, "/messages/1/tool_call_id");
        assert!(
            !shown.contains("call_0") && !shown.contains("__ts"),
            "{shown}"
        );
        // A result of a call that is not there.
        let lost = [Call(&first), Reply(&first), Reply(&second)];
        let error = sent(CHAT, upstream, &history(CHAT, &lost)).unwrap_err();
        assert_eq!(
            error.diagnostic(CHAT, upstream).path,
            "/messages/2/tool_call_id"
        );
    }
    // Each result and each signature stays with its own call.
    let out = sent(CHAT, MESSAGES, &cases[1].0).unwrap();
    let results = &out["messages"][1]["content"];
    assert_eq!(results[1]["tool_use_id"], "call_0_2");
    assert!(results[1].to_string().contains(&second));
    let out = sent(CHAT, GEMINI, &cases[0].0).unwrap();
    for (turn, signature, id) in [(0, "first", "call_0"), (2, "second", "call_0_2")] {
        let part = &out["contents"][turn]["parts"][0];
        assert_eq!(part["thoughtSignature"], signature);
        assert_eq!(part["functionCall"]["id"], id);
    }
}

/// A lost or repeated result is no reason to refuse a history, only because
/// some IDs in it carry a signature.
#[test]
fn signed_calls_do_not_need_a_perfect_history() {
    let signed = inline("a", "ours");
    let options = RequestOptions::default()
        .with_model("m")
        .omit_unusable_signatures();
    for (steps, expected, omission) in [
        (
            vec![Call(&signed), Reply("lost"), Reply(&signed)],
            ["a", "a"],
            Omission::UnmatchedResults(1),
        ),
        (
            vec![Reply(&signed), Call(&signed), Reply(&signed)],
            ["a", "a"],
            Omission::UnmatchedResults(1),
        ),
        (
            vec![Call(&signed), Reply(&signed), Reply(&signed)],
            ["a", "a"],
            Omission::RepeatedResults(1),
        ),
        // The client took the signature off both of them.
        (
            vec![Call(&signed), Reply("a"), Reply("a")],
            ["a", "a"],
            Omission::RepeatedResults(1),
        ),
    ] {
        for upstream in [RESPONSES, MESSAGES, GEMINI] {
            let pair = DialectPair {
                client: CHAT,
                upstream,
            };
            let sent = pair
                .request_with_options(history(CHAT, &steps), &options)
                .unwrap();
            assert_eq!(sent.omissions(), Some(&[omission][..]), "{pair:?}");
            assert_eq!(sent.repairs(), Some(&[][..]), "{pair:?}");
            let body = serde_json::from_slice(sent.body()).unwrap();
            assert_eq!(ids(upstream, &body), expected, "{pair:?} {steps:?}");
        }
    }
}

/// Random histories against the rules, without knowing how names are chosen.
#[test]
fn links_survive_in_random_histories() {
    let mut state = 7_u64;
    let mut random = move |below: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 33) as usize % below
    };
    let mut changed = 0;
    for round in 0..150 {
        let mut calls = Vec::<String>::new();
        for _ in 0..1 + random(6) {
            let own = ["a", "a_2", "b", "call__tsunami"][random(4)];
            let id = match random(5) {
                0 => own.to_owned(),
                1 => inline(own, "ours"),
                2 => inline(own, "theirs"),
                3 => inline(own, "elsewhere"),
                _ => stored(own, "theirs"),
            };
            if !calls.contains(&id) {
                calls.push(id);
            }
        }
        let steps: Vec<_> = calls.iter().flat_map(|id| [Call(id), Reply(id)]).collect();
        for dialect in ALL {
            let body = history(dialect, &steps);
            let out = clean(dialect, &body, ReplayTrust::new(is_ours)).unwrap();
            changed += usize::from(out.report.changed);
            let new = ids(dialect, &out.body);
            for (pair, before) in new.chunks(2).zip(&calls) {
                assert_eq!(pair[0], pair[1], "round {round} {dialect:?} {calls:?}");
                let is_foreign = materials(dialect, &history(dialect, &[Call(before)]))
                    .iter()
                    .any(|material| material["signature"] != "ours");
                assert!(is_foreign || pair[0] == *before);
            }
            let distinct: BTreeSet<_> = new.iter().collect();
            assert_eq!(distinct.len(), calls.len(), "{dialect:?} {calls:?} {new:?}");
            let again = clean(dialect, &out.body, ReplayTrust::new(is_ours)).unwrap();
            assert!(!again.report.changed);

            // Every upstream receives the same calls with the same links.
            let none = clean(dialect, &body, ReplayTrust::none()).unwrap().body;
            for upstream in ALL.into_iter().filter(|upstream| *upstream != dialect) {
                let cleaned = sent(dialect, upstream, &none).unwrap();
                assert!(materials(upstream, &cleaned).is_empty());
                let cleaned = ids(upstream, &cleaned);
                assert_eq!(cleaned.len(), 2 * calls.len());
                assert!(cleaned.chunks(2).all(|pair| pair[0] == pair[1]));
                assert_eq!(cleaned.iter().collect::<BTreeSet<_>>().len(), calls.len());
                // Chat IDs lose their signatures even if the host cleans nothing.
                if dialect == CHAT {
                    let uncleaned = sent(CHAT, upstream, &body).unwrap();
                    assert_eq!(ids(upstream, &uncleaned), cleaned, "{upstream:?} {calls:?}");
                }
            }
        }
    }
    assert!(changed > 400, "{changed}");
}
