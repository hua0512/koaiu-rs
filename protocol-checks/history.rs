//! Continue a Responses conversation without a stored response.
use std::slice::from_ref;

use bytes::Bytes;
use koaiu_dialect::{
    Dialect, DialectPair, RequestOptions,
    diagnostics::ConversionCode,
    dialects::responses::{
        HistoryError, ResponsesHistory, ResponsesReasoningUpdate, analyze_tool_output_continuation,
        effective_responses_tools,
    },
    terminal::{Failure, FailureKind, Terminal},
    translate::ResponsesTerminalOutputNormalizer,
};
use koaiu_protocol::ReasoningEffort;
use serde_json::{Value, json};

fn text(id: &str, text: &str) -> Value {
    json!({"type":"message","id":id,"role":"assistant","status":"completed",
        "content":[{"type":"output_text","text":text,"annotations":[]}]})
}

fn call(id: &str, arguments: &str) -> Value {
    json!({"type":"function_call","id":format!("fc_{id}"),"call_id":id,"name":"clock",
        "arguments":arguments,"status":"completed"})
}

fn result(id: &str) -> Value {
    json!({"type":"function_call_output","call_id":id,"output":"noon"})
}

fn reasoning(id: &str) -> Value {
    json!({"type":"reasoning","id":id,"summary":[],"encrypted_content":"PRIVATE"})
}

fn completed(output: Value) -> Value {
    json!({"id":"resp_1","object":"response","status":"completed","output":output})
}

fn cut_short(output: Value) -> Value {
    json!({"id":"resp_1","object":"response","status":"incomplete","output":output,
        "incomplete_details":{"reason":"max_output_tokens"}})
}

fn asked() -> Value {
    json!({"model":"m","input":[{"role":"user","content":"hi"}]})
}

/// What the reply adds to the history.
fn kept(reply: &Value) -> Vec<Value> {
    let history = ResponsesHistory::record(&asked(), reply).unwrap();
    history.items()[1..].to_vec()
}

#[test]
fn a_following_request_repeats_all_items_in_order_and_keeps_its_own_controls() {
    let input = json!([
        {"type":"additional_tools","role":"developer","tools":[
            {"type":"function","name":"clock","parameters":{"type":"object"}}]},
        {"type":"configuration_update","reasoning":{"effort":"high"}},
        {"role":"user","content":[{"type":"input_image","image_url":"data:x","detail":"low"}]},
        {"type":"item_reference","id":"msg_0"},
        {"type":"from_the_future","payload":{"b":1,"a":[null]}},
    ]);
    let request = json!({"model":"old","instructions":"old","store":false,"tools":[],
        "reasoning":{"effort":"low"},"tool_choice":"required","input":input});
    let output = json!([
        reasoning("rs_1"),
        {"type":"custom_tool_call","id":"ctc_1","call_id":"call_2","name":"edit",
            "namespace":"files","input":"*** Begin"},
        call("call_1", "{ \"zone\" : \"UTC\" }"),
        {"type":"compaction","id":"cmp_1","encrypted_content":"x"},
        text("msg_1", "wait"),
    ]);
    let history = ResponsesHistory::record(&request, &completed(output.clone())).unwrap();
    assert_eq!(history.response_id(), "resp_1");

    let new = json!([
        {"type":"custom_tool_call_output","call_id":"call_2","output":"done"},
        result("call_1"),
        {"type":"configuration_update","reasoning":{"effort":"medium"}},
    ]);
    let mut next = json!({"model":"new","previous_response_id":"resp_1","input":new,
        "instructions":"new","reasoning":{"summary":"auto"},"max_output_tokens":9});
    history.apply(&mut next).unwrap();

    let all = [&input, &output, &new].map(|items| items.as_array().unwrap().clone());
    let expected = json!({"model":"new","input":all.concat(),
        "instructions":"new","reasoning":{"summary":"auto"},"max_output_tokens":9});
    // Compare the text, because the order of fields matters to prompt caches.
    assert_eq!(next.to_string(), expected.to_string());

    analyze_tool_output_continuation(&next)
        .validate_inline()
        .unwrap();
    // The settings in the input work as if the provider had stored them.
    assert_eq!(effective_responses_tools(&next).unwrap().len(), 1);
    assert_eq!(
        ResponsesReasoningUpdate::active(&next),
        ResponsesReasoningUpdate::Set(ReasoningEffort::Medium)
    );
}

#[test]
fn the_last_event_of_a_stream_gives_the_same_history_as_the_whole_reply() {
    let output = json!([text("msg_1", "hello")]);
    let whole = ResponsesHistory::record(&asked(), &completed(output.clone())).unwrap();
    for kind in ["response.completed", "response.done"] {
        let event = json!({"type":kind,"sequence_number":9,"response":completed(output.clone())});
        assert_eq!(ResponsesHistory::record(&asked(), &event).unwrap(), whole);
    }
    let event = json!({"type":"response.incomplete","response":cut_short(output)});
    assert_eq!(ResponsesHistory::record(&asked(), &event).unwrap(), whole);
}

#[test]
fn text_input_becomes_a_user_message_on_both_sides() {
    let request = json!({"model":"m","input":"one"});
    let reply = completed(json!([text("msg_1", "two")]));
    let history = ResponsesHistory::record(&request, &reply).unwrap();
    let mut next = json!({"previous_response_id":"resp_1","input":"three"});
    history.apply(&mut next).unwrap();
    let user = |text: &str| json!({"type":"message","role":"user","content":text});
    assert_eq!(
        next,
        json!({"input":[user("one"), text("msg_1", "two"), user("three")]})
    );

    // Either side can have no input at all.
    for empty in [json!({"model":"m"}), json!({"model":"m","input":null})] {
        let history = ResponsesHistory::record(&empty, &reply).unwrap();
        assert_eq!(history.items().len(), 1);
        let mut next = empty.clone();
        next["previous_response_id"] = json!("resp_1");
        history.apply(&mut next).unwrap();
        assert_eq!(next["input"], json!([text("msg_1", "two")]));
    }
}

#[test]
fn a_conversation_grows_turn_by_turn_and_can_split() {
    let reply = |id: &str, output: Value| {
        let mut reply = completed(output);
        reply["id"] = json!(id);
        reply
    };
    let first = reply("resp_1", json!([call("a", "{}"), call("b", "{}")]));
    let first = ResponsesHistory::record(&asked(), &first).unwrap();

    let next = json!({"previous_response_id":"resp_1","input":[result("a"), result("b")]});
    let (mut left, mut right) = (next.clone(), next);
    right["input"] = json!([result("b"), result("a")]);
    first.clone().apply(&mut left).unwrap();
    first.clone().apply(&mut right).unwrap();
    assert_eq!(left["input"].as_array().unwrap().len(), 5);
    assert_eq!(right["input"][3], result("b"));

    let second = reply("resp_2", json!([text("msg_2", "noon")]));
    let second = ResponsesHistory::record(&left, &second).unwrap();
    assert_eq!(second.items().len(), 6);
    assert_eq!(second.items()[..5], *left["input"].as_array().unwrap());
    // The older one did not change.
    assert_eq!(first.items().len(), 3);

    let (id, items) = second.clone().into_parts();
    assert_eq!(ResponsesHistory::from_parts(id, items).unwrap(), second);
}

#[test]
fn a_stored_history_needs_an_id_and_real_items() {
    let restore = |id: &str, item: Value| ResponsesHistory::from_parts(id.to_owned(), vec![item]);
    for id in ["", " ", "\t\n"] {
        let error = restore(id, text("msg_1", "x")).unwrap_err();
        assert_eq!(error, HistoryError::MissingResponseId);
    }
    let error = restore("resp_1", json!("text")).unwrap_err();
    assert_eq!(error, HistoryError::Malformed("items"));
    assert!(restore("resp_1", text("msg_1", "x")).is_ok());
}

/// Some services leave out the status of the last event.
#[test]
fn a_last_event_without_a_status_does_not_hide_an_unfinished_call() {
    let message = text("msg_1", "wait");
    let mut open = call("b", "{\"zone\":");
    open.as_object_mut().unwrap().remove("status");
    let done = |output: Value, details: Value| {
        json!({"type":"response.done","response":
            {"id":"resp_1","output":output,"incomplete_details":details}})
    };
    let limit = json!({"reason":"max_output_tokens"});

    let event = done(json!([message, open]), limit.clone());
    assert_eq!(kept(&event), from_ref(&message));
    let end = Terminal::read(Dialect::OpenAiResponses, &event);
    assert!(
        matches!(end, Some(Terminal::Incomplete { reason, .. }) if reason == "max_output_tokens")
    );
    // Even without the reason, the call itself shows that it is not whole.
    let event = done(json!([message, open]), json!(null));
    assert_eq!(kept(&event), from_ref(&message));
    let end = Terminal::read(Dialect::OpenAiResponses, &event);
    assert_eq!(end, Some(Terminal::Completed));
    // Free text at the end is only in doubt if the reply was cut short.
    let edit = json!({"type":"custom_tool_call","call_id":"c","name":"edit","input":"*** Beg"});
    assert_eq!(
        kept(&done(json!([message, edit]), limit)),
        from_ref(&message)
    );
    assert_eq!(
        kept(&done(json!([message, edit]), json!(null))),
        [message.clone(), edit]
    );
    // An explicit status counts more than the details.
    let mut event = done(
        json!([message, open]),
        json!({"reason":"max_output_tokens"}),
    );
    event["response"]["status"] = json!("completed");
    assert_eq!(kept(&event), [message, open]);
}

#[test]
fn only_a_finished_reply_with_output_is_recorded() {
    let record = |reply: Value| ResponsesHistory::record(&asked(), &reply).unwrap_err();
    let output = json!([text("msg_1", "PRIVATE")]);
    for running in [
        json!({"id":"resp_1","status":"in_progress","output":output}),
        json!({"id":"resp_1","status":"queued","output":[]}),
        json!({"type":"response.in_progress","response":{"id":"resp_1","status":"in_progress"}}),
        json!({"type":"response.output_item.done","output_index":0,"item":output[0]}),
        json!({}),
        json!(null),
    ] {
        assert_eq!(
            record(running.clone()),
            HistoryError::Unfinished,
            "{running}"
        );
    }

    let failed = json!({"type":"response.failed","response":{"id":"resp_1","status":"failed",
        "output":output,"error":{"code":"server_error","message":"PRIVATE"}}});
    let HistoryError::Failed(failure) = record(failed.clone()) else {
        panic!("not a failure");
    };
    assert_eq!(failure.code.as_deref(), Some("server_error"));
    let error = record(failed);
    assert!(!format!("{error} {error:?}").contains("PRIVATE"));
    for failed in [
        json!({"type":"error","code":"rate_limit_exceeded","message":"x"}),
        json!({"id":"resp_1","status":"cancelled","output":output}),
    ] {
        assert!(matches!(record(failed), HistoryError::Failed(_)));
    }

    for empty in [
        completed(json!([])),
        completed(json!(null)),
        completed(json!([reasoning("rs_1")])),
        cut_short(json!([])),
    ] {
        assert_eq!(record(empty), HistoryError::NoOutput);
    }
    for id in [json!(null), json!(""), json!(" \n"), json!(7)] {
        let mut reply = completed(output.clone());
        reply["id"] = id;
        assert_eq!(record(reply), HistoryError::MissingResponseId);
    }
    for bad in [json!({}), json!(["text"])] {
        assert_eq!(record(completed(bad)), HistoryError::Malformed("output"));
    }
    // A refusal is an answer.
    let refusal = json!([{"type":"message","id":"msg_1","role":"assistant",
        "content":[{"type":"refusal","refusal":"no"}]}]);
    assert_eq!(
        kept(&completed(refusal.clone())),
        *refusal.as_array().unwrap()
    );
}

/// The output is whole in all of these, so only the end can be the reason.
#[test]
fn a_last_event_that_contradicts_its_status_creates_no_history() {
    let record = |kind: &str, status: &str| {
        let mut reply = completed(json!([text("msg_1", "x")]));
        reply["status"] = json!(status);
        let event = json!({"type":kind,"response":reply});
        ResponsesHistory::record(&json!({"input":"hello"}), &event)
    };
    for (kind, status) in [
        ("response.done", "queued"),
        ("response.done", "in_progress"),
        ("response.done", "paused"),
        ("response.completed", "in_progress"),
        ("response.completed", "queued"),
        ("response.incomplete", "in_progress"),
        ("response.incomplete", "paused"),
        ("response.in_progress", "completed"),
        ("response.in_progress", "incomplete"),
        ("response.queued", "incomplete"),
    ] {
        let result = record(kind, status);
        assert_eq!(result, Err(HistoryError::Unfinished), "{kind} {status}");
    }
    for (kind, status) in [
        ("response.failed", "incomplete"),
        ("response.failed", "completed"),
        ("response.failed", "in_progress"),
        ("response.cancelled", "completed"),
        ("response.canceled", "completed"),
        ("response.cancelled", "incomplete"),
        ("response.canceled", "queued"),
        ("response.completed", "failed"),
        ("response.done", "cancelled"),
        ("response.done", "canceled"),
        ("response.incomplete", "failed"),
    ] {
        let result = record(kind, status);
        assert!(
            matches!(result, Err(HistoryError::Failed(_))),
            "{kind} {status}: {result:?}"
        );
    }
    for (kind, status) in [
        ("response.completed", "completed"),
        ("response.done", "completed"),
        ("response.done", "incomplete"),
        ("response.completed", "incomplete"),
        ("response.incomplete", "incomplete"),
        ("response.incomplete", "completed"),
    ] {
        assert_eq!(record(kind, status).unwrap().items().len(), 2);
    }
}

/// The API takes arguments back only as JSON text.
#[test]
fn an_interrupted_reply_repeats_a_function_call_only_with_whole_arguments() {
    let message = text("msg_1", "wait");
    let edit = json!({"type":"custom_tool_call","call_id":"c","name":"edit","input":"",
        "status":"completed"});
    let search = json!({"type":"tool_search_call","call_id":"t","status":"completed",
        "arguments":{"query":"x"}});
    let valid = call("ok", "{\"zone\":\"UTC\"}");
    let with = |arguments: Value, status: Option<&str>| {
        let mut item = call("bad", "");
        item["arguments"] = arguments;
        match status {
            Some(status) => item["status"] = json!(status),
            None => drop(item.as_object_mut().unwrap().remove("status")),
        }
        item
    };
    for arguments in [
        json!({}),
        json!({"zone":"UTC"}),
        json!([]),
        json!(7),
        json!(true),
        json!(null),
        json!(""),
        json!("  "),
        json!("{\"zone\":"),
        json!("{} {}"),
        json!("zone"),
    ] {
        for status in [Some("completed"), None] {
            let bad = with(arguments.clone(), status);
            let output = json!([message, bad]);
            for reply in [
                cut_short(output.clone()),
                json!({"type":"response.incomplete","response":cut_short(output.clone())}),
                json!({"type":"response.done","response":{"id":"resp_1","output":output,
                    "incomplete_details":{"reason":"max_output_tokens"}}}),
            ] {
                assert_eq!(kept(&reply), from_ref(&message), "{bad}");
            }
            // It is not the last item, and everything around it stays.
            let output = json!([message, bad, valid, edit, bad, search]);
            assert_eq!(
                kept(&cut_short(output)),
                [message.clone(), valid.clone(), edit.clone(), search.clone()],
                "{bad}"
            );
            // A completed reply stays as the provider sent it.
            assert_eq!(
                kept(&completed(json!([message, bad]))),
                [message.clone(), bad]
            );
        }
    }
}

#[test]
fn a_request_with_context_elsewhere_is_not_recorded() {
    let reply = completed(json!([text("msg_1", "x")]));
    for (field, value) in [
        ("previous_response_id", json!("resp_0")),
        ("conversation", json!("conv_1")),
        ("conversation", json!({"id":"conv_1"})),
    ] {
        let mut request = asked();
        request[field] = value;
        let error = ResponsesHistory::record(&request, &reply).unwrap_err();
        assert_eq!(error, HistoryError::RemoteContext);
        request[field] = Value::Null;
        assert!(ResponsesHistory::record(&request, &reply).is_ok());
    }
    for (request, field) in [
        (json!([]), "request"),
        (json!({"input":{"role":"user"}}), "input"),
        (json!({"input":["hi"]}), "input"),
    ] {
        let error = ResponsesHistory::record(&request, &reply).unwrap_err();
        assert_eq!(error, HistoryError::Malformed(field));
    }
}

#[test]
fn a_reply_that_was_cut_short_continues_without_its_unfinished_calls() {
    let with = |mut item: Value, field: &str, value: Value| {
        item[field] = value;
        item
    };
    let without = |mut item: Value, field: &str| {
        item.as_object_mut().unwrap().remove(field);
        item
    };
    let edit = |status: Value| {
        json!({"type":"custom_tool_call","call_id":"c","name":"edit",
        "input":"*** Beg","status":status})
    };
    let partial = with(text("msg_1", "hal"), "status", json!("incomplete"));
    let done = call("a", "{\"x\":1}");

    // Each of these is the last item after a finished call.
    for cut in [
        with(call("b", "{\"x\":1}"), "status", json!("incomplete")),
        with(call("b", "{}"), "status", json!("in_progress")),
        call("b", "{\"x\":"),
        without(call("b", "{\"x\":"), "status"),
        without(call("b", ""), "status"),
        call("b", ""),
        edit(json!("incomplete")),
        without(edit(json!(null)), "status"),
        json!({"type":"web_search_call","id":"ws_1","status":"searching"}),
        json!({"type":"shell_call","call_id":"s","action":{},"status":"in_progress"}),
        json!({"type":"mcp_call","id":"mcp_1","name":"n","arguments":"{\"q"}),
    ] {
        let reply = cut_short(json!([reasoning("rs_1"), done, reasoning("rs_2"), cut]));
        assert_eq!(kept(&reply), [reasoning("rs_1"), done.clone()], "{cut}");
        // The provider vouches for a reply that it completed, except for a
        // call that says otherwise.
        let is_marked = cut["status"] == "incomplete";
        let whole = kept(&completed(json!([cut])));
        assert_eq!(
            whole.as_slice(),
            if is_marked { &[] } else { from_ref(&cut) }
        );
    }
    for finished in [
        without(call("b", "{}"), "status"),
        edit(json!("completed")),
        json!({"type":"web_search_call","id":"ws_1","status":"failed"}),
        json!({"type":"tool_search_call","call_id":"t","status":"completed","arguments":{}}),
        partial.clone(),
    ] {
        let reply = cut_short(json!([done, finished]));
        assert_eq!(kept(&reply), [done.clone(), finished]);
    }
    // A call without arguments was never finished, wherever it is.
    let bare = without(call("b", ""), "arguments");
    for bare in [
        bare.clone(),
        without(bare.clone(), "status"),
        with(bare, "arguments", json!(null)),
    ] {
        assert_eq!(kept(&cut_short(json!([bare, partial]))), from_ref(&partial));
        assert_eq!(
            kept(&cut_short(json!([partial, bare, done]))),
            [partial.clone(), done.clone()]
        );
    }
    // A later item proves that free text ended.
    let free = without(edit(json!(null)), "status");
    assert_eq!(kept(&cut_short(json!([free, partial]))), [free, partial]);

    // Nothing of the reply is left, but the question is.
    let cut = call("b", "{");
    let reply = cut_short(json!([reasoning("rs_1"), cut]));
    let history = ResponsesHistory::record(&asked(), &reply).unwrap();
    assert_eq!(history.items(), asked()["input"].as_array().unwrap());
    // Reasoning in the request itself is not touched.
    let request = json!({"input":[reasoning("rs_0")]});
    let history = ResponsesHistory::record(&request, &reply).unwrap();
    assert_eq!(history.items(), [reasoning("rs_0")]);

    // A result for a call that was left out is an error later on.
    let mut next = json!({"previous_response_id":"resp_1","input":[result("b")]});
    history.apply(&mut next).unwrap();
    assert!(
        analyze_tool_output_continuation(&next)
            .validate_inline()
            .is_err()
    );
}

/// A completed reply can contain a call that its provider did not finish. Its
/// arguments can still be complete JSON, so only the status tells.
#[test]
fn a_completed_reply_loses_only_calls_that_say_they_are_incomplete() {
    let with_status = |mut item: Value, status: Value| {
        item["status"] = status;
        item
    };
    let without_status = |mut item: Value| {
        item.as_object_mut().unwrap().remove("status");
        item
    };
    let custom = json!({"type":"custom_tool_call","id":"ctc_1","call_id":"c","name":"edit",
        "input":"ls"});
    let done = call("ok", "{\"x\":1}");
    let odd = call("odd", "{\"x\":");
    let wait = text("msg_1", "wait");
    let [first, second] = ["rs_1", "rs_2"].map(reasoning);
    let is_kept = |output: &[&Value], expected: &[&Value]| {
        let seen = kept(&completed(json!(output)));
        let expected: Vec<_> = expected.iter().copied().cloned().collect();
        assert_eq!(seen, expected, "{output:?}");
    };
    for item in [call("a", "{\"x\":1}"), call("a", "{}"), custom.clone()] {
        let cut = &with_status(item.clone(), json!("incomplete"));
        // Reasoning goes only if it led to nothing else.
        is_kept(&[&first, cut], &[]);
        is_kept(&[&first, cut, &done], &[&first, &done]);
        is_kept(&[&first, &done, cut], &[&first, &done]);
        is_kept(&[&first, cut, &wait], &[&first, &wait]);
        is_kept(&[&first, cut, &second, &done], &[&second, &done]);
        is_kept(&[&first, &done, &second, cut], &[&first, &done]);
        is_kept(&[&first, &second, cut], &[]);
        is_kept(&[&first, cut, cut, &second], &[&second]);
        // A reply that was cut short treats it the same.
        let short = cut_short(json!([first, cut, second, done]));
        assert_eq!(kept(&short), [second.clone(), done.clone()]);
        // The provider vouches for all other calls.
        is_kept(&[cut, &odd, &done], &[&odd, &done]);
        for other in [
            without_status(item.clone()),
            with_status(item.clone(), json!(null)),
            with_status(item.clone(), json!("in_progress")),
            with_status(item.clone(), json!("failed")),
            with_status(item, json!({"incomplete":true})),
        ] {
            is_kept(&[&first, &other], &[&first, &other]);
        }
    }
    // The client does not answer these, or nothing is known about them.
    for kind in ["code_interpreter_call", "from_the_future", "message"] {
        let item = json!({"type":kind,"id":"x","call_id":"c","status":"incomplete",
            "content":[{"type":"output_text","text":"hal","annotations":[]}]});
        is_kept(&[&first, &item, &second], &[&first, &item, &second]);
    }
}

/// Some upstreams use the same IDs in every reply. The item of an incomplete
/// call then has to stay, or its result would answer the other call.
#[test]
fn a_result_for_an_incomplete_call_never_answers_another_one() {
    let mut cut = call("a", "{\"x\":2}");
    cut["status"] = json!("incomplete");
    let user = json!({"role":"user","content":"hi"});
    let whole = call("a", "{\"x\":1}");
    for (input, output) in [
        (json!([user, whole, user]), json!([cut])),
        (json!([user, whole, result("a")]), json!([cut])),
        (json!([user]), json!([whole, cut])),
    ] {
        for reply in [completed(output.clone()), cut_short(output.clone())] {
            let request = json!({"model":"m","input":input});
            let history = ResponsesHistory::record(&request, &reply).unwrap();
            assert_eq!(history.items().last(), Some(&cut));
            let (id, items) = history.into_parts();
            let history = ResponsesHistory::from_parts(id, items).unwrap();
            let mut next = json!({"previous_response_id":"resp_1","input":[result("a")]});
            history.apply(&mut next).unwrap();
            let seen = analyze_tool_output_continuation(&next).validate_inline();
            assert!(seen.is_err(), "{next}");
        }
    }
}

/// Only the end of the reply shows that such a call is unfinished, and the
/// history does not have it. So the call gets the status that says it.
#[test]
fn a_partial_call_with_a_reused_id_takes_no_result_from_another_one() {
    let user = json!({"role":"user","content":"hi"});
    let whole = call("a", "{\"x\":1}");
    let done = call("b", "{}");
    let partial = |fields: Value| {
        let mut item = json!({"type":"function_call","call_id":"a","name":"tides","extra":[1]});
        let fields = fields.as_object().unwrap().clone();
        item.as_object_mut().unwrap().extend(fields);
        item
    };
    let answer = |id: &str, output: &str| {
        let mut item = result(id);
        item["output"] = json!(output);
        item
    };
    for cut in [
        partial(json!({"arguments":"{\"y\":"})),
        partial(json!({"arguments":"{\"y\":","status":"completed"})),
        partial(json!({"arguments":"{\"y\":2}","status":"in_progress"})),
        partial(json!({"arguments":""})),
        partial(json!({})),
        partial(json!({"type":"custom_tool_call","input":"six"})),
    ] {
        let mut marked = cut.clone();
        marked["status"] = json!("incomplete");
        for (input, output, is_same_turn) in [
            (json!([user, whole, user]), json!([done, cut]), false),
            (
                json!([user, whole, result("a"), user]),
                json!([done, cut]),
                false,
            ),
            (json!([user]), json!([whole, done, cut]), true),
        ] {
            let request = json!({"model":"m","input":input});
            let history = ResponsesHistory::record(&request, &cut_short(output)).unwrap();
            let (id, items) = history.into_parts();
            assert_eq!(items[items.len() - 2..], [done.clone(), marked.clone()]);
            for (late, is_valid) in [(json!([]), true), (json!([answer("a", "late")]), false)] {
                let mut new = vec![answer("b", "early")];
                new.extend(late.as_array().unwrap().iter().cloned());
                new.push(user.clone());
                let mut next = json!({"model":"m","previous_response_id":"resp_1","input":new});
                let history = ResponsesHistory::from_parts(id.clone(), items.clone()).unwrap();
                history.apply(&mut next).unwrap();
                let seen = analyze_tool_output_continuation(&next).validate_inline();
                assert_eq!(seen.is_ok(), is_valid, "{next}");

                let body = Bytes::from(next.to_string());
                for upstream in [
                    Dialect::OpenAiChatCompletions,
                    Dialect::AnthropicMessages,
                    Dialect::GeminiGenerateContent,
                ] {
                    let pair = DialectPair {
                        client: Dialect::OpenAiResponses,
                        upstream,
                    };
                    let options = RequestOptions::default().with_model("m");
                    let sent = pair.request_with_options(&body, &options);
                    // Two calls of one turn have the ID, so nothing is sent.
                    if is_same_turn && !is_valid {
                        let error = sent.unwrap_err();
                        let code = error.diagnostic(pair.client, upstream).code;
                        assert_eq!(code, ConversionCode::UnresolvedHistory);
                        continue;
                    }
                    let sent = sent.unwrap();
                    let text = std::str::from_utf8(sent.body()).unwrap();
                    assert!(!text.contains("late") && !text.contains("tides"), "{text}");
                    assert!(text.contains("early"), "{text}");
                    // The other call keeps the result that it had.
                    let is_answered = input.to_string().contains("noon");
                    assert_eq!(text.contains("noon"), is_answered, "{text}");
                }
            }
        }
        // Without another call to protect, nothing of it stays.
        let request = json!({"input":[user, marked, user]});
        let history = ResponsesHistory::record(&request, &cut_short(json!([cut]))).unwrap();
        assert_eq!(history.items(), request["input"].as_array().unwrap());
        // The provider vouches for a reply that it completed.
        let request = json!({"input":[user, whole, user]});
        let history = ResponsesHistory::record(&request, &completed(json!([cut]))).unwrap();
        assert_eq!(history.items().last(), Some(&cut));
    }
}

/// The same check for items that the client sent, or that were stored before.
#[test]
fn only_a_call_that_is_not_incomplete_has_a_result() {
    let custom = |mut item: Value| {
        item["type"] = json!("custom_tool_call");
        item
    };
    let status = |id: &str, status: &str| {
        let mut item = call(id, "{}");
        item["status"] = json!(status);
        item
    };
    let cut = |id: &str| status(id, "incomplete");
    let bare = json!({"type":"function_call","call_id":"a","name":"clock","arguments":"{}"});
    let mut failed = result("a");
    failed["output"] = json!("the tool failed");
    let custom_result = json!({"type":"custom_tool_call_output","call_id":"a","output":"noon"});
    for (input, is_valid) in [
        (json!([bare, result("a")]), true),
        (json!([bare, failed]), true),
        (json!([status("a", "in_progress"), result("a")]), true),
        (json!([status("a", "failed"), failed]), true),
        (json!([cut("a"), call("b", "{}"), result("b")]), true),
        (json!([cut("a"), {"role":"user","content":"go on"}]), true),
        (json!([cut("a"), result("a")]), false),
        (json!([cut("a"), failed]), false),
        (json!([custom(cut("a")), custom_result]), false),
        (
            json!([cut("a"), call("b", "{}"), result("b"), result("a")]),
            false,
        ),
        // The latest call with the ID counts.
        (json!([bare, result("a"), cut("a"), result("a")]), false),
        (json!([cut("a"), bare, result("a")]), true),
    ] {
        let seen = analyze_tool_output_continuation(&json!({"input":input})).validate_inline();
        assert_eq!(seen.is_ok(), is_valid, "{input}");
    }
}

#[test]
fn a_request_that_does_not_fit_stays_unchanged() {
    let reply = completed(json!([text("msg_1", "x")]));
    let history = ResponsesHistory::record(&asked(), &reply).unwrap();
    let new = json!([{"role":"user","content":"more"}]);
    for (request, error) in [
        (json!({"input":new}), HistoryError::NotContinued),
        (
            json!({"input":new,"previous_response_id":" "}),
            HistoryError::NotContinued,
        ),
        (
            json!({"input":new,"previous_response_id":null}),
            HistoryError::NotContinued,
        ),
        (
            json!({"input":new,"previous_response_id":""}),
            HistoryError::NotContinued,
        ),
        (
            json!({"input":new,"previous_response_id":"resp_2"}),
            HistoryError::OtherResponse,
        ),
        // IDs are compared as they are.
        (
            json!({"input":new,"previous_response_id":"resp_1 "}),
            HistoryError::OtherResponse,
        ),
        (
            json!({"input":new,"previous_response_id":["resp_1"]}),
            HistoryError::Malformed("previous_response_id"),
        ),
        (
            json!({"input":new,"previous_response_id":"resp_1","conversation":"conv_1"}),
            HistoryError::RemoteContext,
        ),
        (
            json!({"input":{"role":"user"},"previous_response_id":"resp_1"}),
            HistoryError::Malformed("input"),
        ),
        (
            json!({"input":[new[0], 1],"previous_response_id":"resp_1"}),
            HistoryError::Malformed("input"),
        ),
        (json!([]), HistoryError::Malformed("request")),
    ] {
        let mut next = request.clone();
        assert_eq!(history.clone().apply(&mut next), Err(error));
        assert_eq!(next.to_string(), request.to_string());
    }
}

#[test]
fn output_that_was_only_streamed_is_put_back_or_reported() {
    let item = text("msg_1", "hello");
    let added = json!({"type":"response.output_item.added","output_index":1,
        "item":call("a", "")});
    let done = |index: u32, item: &Value| {
        json!({"type":"response.output_item.done",
        "output_index":index,"item":item})
    };
    let end = json!({"type":"response.completed","response":completed(json!([]))});
    let record = |events: &[Value]| {
        let mut output = ResponsesTerminalOutputNormalizer::default();
        let mut last = Value::Null;
        for event in events {
            last = event.clone();
            output.observe(&mut last);
        }
        ResponsesHistory::record(&asked(), &last)
    };
    let error = ResponsesHistory::record(&asked(), &end).unwrap_err();
    assert_eq!(error, HistoryError::NoOutput);

    let events = [done(0, &item), done(1, &call("a", "{}")), end.clone()];
    assert_eq!(
        record(&events).unwrap().items()[1..],
        [item.clone(), call("a", "{}")]
    );
    // The provider says that it stopped inside of the call.
    let cut = json!({"type":"response.done","response":{"id":"resp_1",
        "incomplete_details":{"reason":"max_output_tokens"}}});
    let events = [done(0, &item), added.clone(), cut];
    assert_eq!(record(&events).unwrap().items()[1..], *from_ref(&item));
    // The call never ended, so the message alone would hide that it is gone.
    assert_eq!(
        record(&[done(0, &item), added, end]),
        Err(HistoryError::NoOutput)
    );
}

#[test]
fn debug_shows_no_content() {
    let request = json!({"input":"PRIVATE"});
    let reply = completed(json!([text("PRIVATE", "PRIVATE")]));
    let history = ResponsesHistory::record(&request, &reply).unwrap();
    let debug = format!("{history:?}");
    assert!(
        !debug.contains("PRIVATE") && !debug.contains("resp_1"),
        "{debug}"
    );

    let error = HistoryError::Failed(Box::new(Failure::new(FailureKind::Internal, "PRIVATE")));
    assert!(!format!("{error} {error:?}").contains("PRIVATE"));
}
