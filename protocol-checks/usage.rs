//! What a native reply says about its tokens, and what follows from it.
use koaiu_dialect::{
    Dialect,
    usage::{Count, Counter, TokenUsage, Usage, UsageError},
};
use serde_json::{Value, json};

const CHAT: Dialect = Dialect::OpenAiChatCompletions;
const RESPONSES: Dialect = Dialect::OpenAiResponses;
const MESSAGES: Dialect = Dialect::AnthropicMessages;
const GEMINI: Dialect = Dialect::GeminiGenerateContent;
const TEXT: [Dialect; 4] = [CHAT, RESPONSES, MESSAGES, GEMINI];

/// A whole completed reply with this usage.
fn reply(upstream: Dialect, usage: Value) -> Value {
    match upstream {
        CHAT => json!({"id":"c","choices":[{"index":0,"finish_reason":"stop",
            "message":{"role":"assistant","content":"PRIVATE"}}],"usage":usage}),
        RESPONSES => json!({"id":"r","status":"completed","output":[],"usage":usage}),
        MESSAGES => json!({"id":"m","type":"message","stop_reason":"end_turn",
            "content":[{"type":"text","text":"PRIVATE"}],"usage":usage}),
        _ => json!({"candidates":[{"index":0,"finishReason":"STOP",
            "content":{"parts":[{"text":"PRIVATE"}]}}],"usageMetadata":usage}),
    }
}

fn read(upstream: Dialect, usage: Value) -> Usage {
    Usage::read(upstream, &reply(upstream, usage))
}

fn observe(upstream: Dialect, events: &[Value]) -> Usage {
    let mut usage = Usage::new(upstream);
    for event in events {
        usage.observe(event);
    }
    usage
}

fn assert_counts(usage: &Usage, expected: &[(Counter, u64)]) {
    for (counter, count) in expected {
        assert_eq!(usage.count(*counter), Count::Reported(*count), "{counter}");
    }
}

/// The field names of the input, output, cache read and total count.
fn names(upstream: Dialect) -> [&'static str; 2] {
    match upstream {
        CHAT => ["prompt_tokens", "completion_tokens"],
        GEMINI => ["promptTokenCount", "candidatesTokenCount"],
        _ => ["input_tokens", "output_tokens"],
    }
}

#[test]
fn every_format_reports_the_same_reply_with_the_same_counts() {
    let replies = [
        (
            CHAT,
            json!({"prompt_tokens":100,"completion_tokens":30,"total_tokens":130,
                "prompt_tokens_details":{"cached_tokens":60,"image_tokens":20,"audio_tokens":3},
                "completion_tokens_details":{"reasoning_tokens":10}}),
        ),
        (
            RESPONSES,
            json!({"input_tokens":100,"output_tokens":30,"total_tokens":130,
                "input_tokens_details":{"cached_tokens":60,"image_tokens":20,"audio_tokens":3},
                "output_tokens_details":{"reasoning_tokens":10}}),
        ),
        (
            GEMINI,
            json!({"promptTokenCount":90,"toolUsePromptTokenCount":10,"totalTokenCount":130,
                "candidatesTokenCount":20,"thoughtsTokenCount":10,"cachedContentTokenCount":60,
                "promptTokensDetails":[{"modality":"TEXT","tokenCount":67},
                    {"modality":"IMAGE","tokenCount":20},{"modality":"AUDIO","tokenCount":3}]}),
        ),
    ];
    for (upstream, counts) in replies {
        let usage = read(upstream, counts);
        assert_counts(
            &usage,
            &[
                (Counter::Input, 100),
                (Counter::CacheRead, 60),
                (Counter::InputImages, 20),
                (Counter::InputAudio, 3),
                (Counter::Output, 30),
                (Counter::Reasoning, 10),
                (Counter::Total, 130),
            ],
        );
        assert!(usage.is_final(), "{upstream:?}");
        let tokens = usage.tokens().unwrap();
        assert_eq!(tokens.input().total(), 100);
        assert_eq!(tokens.input().cache_read(), 60);
        assert_eq!(tokens.input().uncached(), 40);
        assert_eq!(tokens.reasoning(), Some(10));
        // Nobody said how many of the images were cached.
        assert_eq!(
            (tokens.input_images(), tokens.cached_images()),
            (None, None)
        );
        assert_eq!(tokens.total(), 130);
    }

    // Messages reports three parts of the input that do not overlap.
    let usage = read(
        MESSAGES,
        json!({"input_tokens":10,"cache_read_input_tokens":60,"cache_creation_input_tokens":30,
            "cache_creation":{"ephemeral_5m_input_tokens":25,"ephemeral_1h_input_tokens":5},
            "output_tokens":30}),
    );
    assert_counts(
        &usage,
        &[
            (Counter::Input, 100),
            (Counter::CacheRead, 60),
            (Counter::CacheWrite, 30),
            (Counter::CacheWrite5m, 25),
            (Counter::CacheWrite1h, 5),
            (Counter::Output, 30),
        ],
    );
    assert_eq!(usage.count(Counter::Total), Count::Missing);
    let input = usage.tokens().unwrap().input();
    assert_eq!(
        (input.uncached(), input.cache_read(), input.cache_creation()),
        (10, 60, 30)
    );
}

#[test]
fn missing_zero_and_invalid_counts_stay_apart() {
    for upstream in TEXT {
        let [input, output] = names(upstream);
        let none = read(upstream, Value::Null);
        assert_eq!(none.count(Counter::Input), Count::Missing);
        assert_eq!(none.tokens(), Err(UsageError::Missing(Counter::Input)));
        assert!(!none.is_final());

        let zero = read(upstream, json!({input:0,output:0}));
        assert_eq!(zero.count(Counter::Output), Count::Reported(0));
        assert_eq!(zero.count(Counter::CacheRead), Count::Missing);
        assert_eq!(zero.tokens().unwrap().total(), 0);
        assert!(zero.is_final());

        // Null is no report. It is not an invalid one either.
        let half = read(upstream, json!({input:7,output:null}));
        assert_eq!(half.count(Counter::Output), Count::Missing);
        assert_eq!(half.tokens(), Err(UsageError::Missing(Counter::Output)));

        for bad in [
            json!("5"),
            json!(-1),
            json!(1.5),
            json!([]),
            json!(u64::MAX),
        ] {
            let usage = read(upstream, json!({input:7,output:bad}));
            assert_eq!(usage.count(Counter::Output), Count::Invalid, "{bad}");
            assert_eq!(usage.count(Counter::Input), Count::Reported(7));
            assert_eq!(usage.tokens(), Err(UsageError::Invalid(Counter::Output)));
        }
        for bad in [json!([]), json!("none"), json!(3)] {
            let usage = read(upstream, bad);
            assert_eq!(usage.count(Counter::Input), Count::Invalid);
            assert!(!usage.is_final());
        }
    }
    // Other formats have no counts that this module knows.
    let usage = Usage::read(
        Dialect::OpenAiDecisions,
        &json!({"usage":{"input_tokens":1}}),
    );
    assert_eq!(usage.count(Counter::Input), Count::Missing);
}

#[test]
fn a_repeated_report_replaces_counts_and_a_sparse_one_keeps_them() {
    let chunk = |usage: Value| json!({"choices":[{"index":0,"delta":{}}],"usage":usage});
    let mut usage = observe(
        CHAT,
        &[
            chunk(
                json!({"prompt_tokens":10,"completion_tokens":1,"total_tokens":11,
                "prompt_tokens_details":{"cached_tokens":4}}),
            ),
            chunk(json!({"completion_tokens":5})),
        ],
    );
    assert_counts(
        &usage,
        &[
            (Counter::Input, 10),
            (Counter::CacheRead, 4),
            (Counter::Output, 5),
        ],
    );
    // The total was for the first report only.
    assert_eq!(usage.count(Counter::Total), Count::Missing);
    assert_eq!(usage.tokens().unwrap().total(), 15);

    // A later report repairs an invalid one, and the reverse is an error.
    usage.observe(&chunk(json!({"completion_tokens":"6"})));
    assert_eq!(usage.count(Counter::Output), Count::Invalid);
    usage.observe(&chunk(json!({"completion_tokens":6,
        "prompt_tokens_details":{"cached_tokens":0}})));
    assert_eq!(usage.count(Counter::Output), Count::Reported(6));
    assert_eq!(usage.count(Counter::CacheRead), Count::Reported(0));
    assert_eq!(usage.tokens().unwrap().input().uncached(), 10);

    // A sparse report also leaves the parts of a sum alone.
    let candidate = json!([{"index":0,"content":{"parts":[{"text":"x"}]}}]);
    let usage = observe(
        GEMINI,
        &[
            json!({"candidates":candidate,"usageMetadata":{"promptTokenCount":8,
                "toolUsePromptTokenCount":2,"thoughtsTokenCount":4,"totalTokenCount":14}}),
            json!({"candidates":candidate,"usageMetadata":{"candidatesTokenCount":3}}),
        ],
    );
    assert_counts(
        &usage,
        &[
            (Counter::Input, 10),
            (Counter::Output, 7),
            (Counter::Reasoning, 4),
        ],
    );
    assert_eq!(usage.count(Counter::Total), Count::Missing);
}

#[test]
fn counts_are_final_only_with_the_end_of_the_reply() {
    // Messages opens with a placeholder for the output.
    let start = json!({"type":"message_start","message":{"id":"m",
        "usage":{"input_tokens":5,"output_tokens":1}}});
    let text = json!({"type":"content_block_delta","index":0,
        "delta":{"type":"text_delta","text":"PRIVATE"}});
    let end = |usage| {
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},
        "usage":usage})
    };
    let stop = json!({"type":"message_stop"});
    let cut = observe(MESSAGES, &[start.clone(), text.clone()]);
    assert_eq!(cut.tokens().unwrap().output(), 1);
    assert!(!cut.is_final());
    let events = [
        start.clone(),
        text.clone(),
        end(json!({"output_tokens":9})),
        stop.clone(),
    ];
    let whole = observe(MESSAGES, &events);
    assert_eq!(whole.tokens().unwrap().output(), 9);
    assert!(whole.is_final());
    // An end without an output count leaves the placeholder.
    let events = [start, text, end(json!({"input_tokens":5})), stop];
    assert!(!observe(MESSAGES, &events).is_final());

    // Chat sends its counts after the last choice ended, or with each chunk.
    let chunk = |index: u32, finish: Value| {
        json!({"choices":[{"index":index,"delta":{},
        "finish_reason":finish}],"usage":{"prompt_tokens":3,"completion_tokens":2}})
    };
    let trailer = json!({"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":4}});
    let mut usage = observe(CHAT, &[chunk(0, json!(null)), chunk(1, json!(null))]);
    usage.observe(&chunk(0, json!("stop")));
    assert!(!usage.is_final());
    usage.observe(&json!({"choices":[{"index":1,"delta":{},"finish_reason":"length"}]}));
    assert!(!usage.is_final());
    usage.observe(&trailer);
    assert!(usage.is_final());
    assert_eq!(usage.count(Counter::Output), Count::Reported(4));
    // Another choice opens the reply again.
    usage.observe(&json!({"choices":[{"index":2,"delta":{"content":"x"}}]}));
    assert!(!usage.is_final());

    // GenerateContent can add counts after the last candidate ended.
    let frame = |finish: Value, count: u64| {
        json!({"candidates":[{"index":0,
        "finishReason":finish,"content":{"parts":[{"text":"x"}]}}],
        "usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":count}})
    };
    let mut usage = observe(GEMINI, &[frame(Value::Null, 1)]);
    assert!(!usage.is_final());
    usage.observe(&json!({"response":frame(json!("STOP"), 2)}));
    assert!(usage.is_final());
    usage.observe(&json!({"usageMetadata":{"candidatesTokenCount":3}}));
    assert!(usage.is_final());
    assert_eq!(usage.count(Counter::Output), Count::Reported(3));

    // Responses can repeat the counts of a reply that is still running.
    let event = |kind: &str, status: &str| {
        json!({"type":kind,"response":{"status":status,
        "usage":{"input_tokens":1,"output_tokens":1}}})
    };
    let mut usage = observe(RESPONSES, &[event("response.in_progress", "in_progress")]);
    assert!(!usage.is_final());
    usage.observe(&event("response.incomplete", "incomplete"));
    assert!(usage.is_final());
}

#[test]
fn a_failed_reply_can_still_report_what_it_used() {
    let usage = observe(
        RESPONSES,
        &[
            json!({"type":"response.failed","response":{"status":"failed",
            "error":{"code":"server_error","message":"PRIVATE"},
            "usage":{"input_tokens":12,"output_tokens":3,"total_tokens":15}}}),
        ],
    );
    assert!(usage.is_final());
    assert_eq!(usage.tokens().unwrap().total(), 15);

    // Without counts, nothing says that a failure was free.
    for (upstream, event) in [
        (
            RESPONSES,
            json!({"type":"error","code":"server_error","message":"x"}),
        ),
        (
            MESSAGES,
            json!({"type":"error","error":{"type":"overloaded_error","message":"x"}}),
        ),
        (CHAT, json!({"error":{"code":"server_error","message":"x"}})),
        (
            GEMINI,
            json!({"error":{"code":503,"status":"UNAVAILABLE","message":"x"}}),
        ),
    ] {
        let usage = observe(upstream, &[event]);
        assert!(!usage.is_final());
        assert_eq!(usage.tokens(), Err(UsageError::Missing(Counter::Input)));
    }
}

/// An event that says the reply still runs does not make its counts final.
#[test]
fn counts_in_a_contradictory_last_event_are_not_final() {
    let event = |kind: &str, status: &str| {
        json!({"type":kind,"response":{"status":status,
            "usage":{"input_tokens":12,"output_tokens":3,"total_tokens":15}}})
    };
    for (kind, status, is_final) in [
        ("response.done", "queued", false),
        ("response.completed", "in_progress", false),
        ("response.completed", "paused", false),
        ("response.done", "completed", true),
        ("response.failed", "incomplete", true),
        ("response.done", "canceled", true),
    ] {
        let usage = observe(RESPONSES, &[event(kind, status)]);
        assert_eq!(usage.is_final(), is_final, "{kind} {status}");
        assert_eq!(usage.tokens().unwrap().total(), 15, "{kind} {status}");
    }
}

#[test]
fn an_omitted_google_count_is_zero_only_with_a_second_sign() {
    let missing = Err(UsageError::Missing(Counter::Output));
    let zero = |usage: &Usage| usage.tokens().map(|tokens| tokens.output());

    // The text needs a count.
    let usage = read(GEMINI, json!({"promptTokenCount":8}));
    assert_eq!(usage.count(Counter::Output), Count::Missing);
    assert_eq!(zero(&usage), missing);
    // The provider's total covers the prompt only.
    let usage = read(GEMINI, json!({"promptTokenCount":8,"totalTokenCount":8}));
    assert_eq!(usage.count(Counter::Output), Count::Missing);
    assert_eq!(zero(&usage), Ok(0));
    let usage = read(GEMINI, json!({"promptTokenCount":8,"totalTokenCount":9}));
    assert_eq!(zero(&usage), missing);

    // A blocked prompt has no output, but only once the block is known.
    let counts = json!({"usageMetadata":{"promptTokenCount":8}});
    let mut usage = observe(GEMINI, &[counts]);
    assert_eq!(zero(&usage), missing);
    usage.observe(&json!({"promptFeedback":{"blockReason":"SAFETY"},
        "usageMetadata":{"promptTokenCount":8}}));
    assert_eq!(zero(&usage), Ok(0));
    assert!(usage.is_final());

    // No other format leaves zeros out.
    let usage = read(CHAT, json!({"prompt_tokens":8,"total_tokens":8}));
    assert_eq!(zero(&usage), missing);
}

#[test]
fn both_spellings_of_google_counts_are_read_once() {
    let usage = read(
        GEMINI,
        json!({"prompt_token_count":10,"candidatesTokenCount":6,"candidates_token_count":6,
            "candidatesTokensDetails":[{"modality":"IMAGE","tokenCount":4}],
            "candidates_tokens_details":[{"modality":"IMAGE","tokenCount":4}],
            "cached_content_token_count":5,
            "promptTokensDetails":[{"modality":"IMAGE","tokenCount":3}],
            "toolUsePromptTokensDetails":[{"modality":"IMAGE","tokenCount":1}],
            "cacheTokensDetails":[{"modality":"IMAGE","tokenCount":2}]}),
    );
    assert_counts(
        &usage,
        &[
            (Counter::Input, 10),
            (Counter::Output, 6),
            (Counter::OutputImages, 4),
            (Counter::InputImages, 4),
            (Counter::CachedImages, 2),
        ],
    );
    let usage = read(
        GEMINI,
        json!({"prompt_tokens_details":[{"modality":"IMAGE","token_count":3},
            {"modality":"IMAGE","token_count":2},{"modality":"AUDIO"}],
            "candidates_tokens_details":[{"modality":"IMAGE","token_count":"4"}]}),
    );
    assert_counts(
        &usage,
        &[(Counter::InputImages, 5), (Counter::InputAudio, 0)],
    );
    assert_eq!(usage.count(Counter::OutputImages), Count::Invalid);
    assert_eq!(usage.count(Counter::CachedImages), Count::Missing);
    // An invalid copy makes the count doubtful.
    let usage = read(
        GEMINI,
        json!({"promptTokenCount":10,"prompt_token_count":"ten","candidatesTokenCount":6}),
    );
    assert_eq!(usage.count(Counter::Input), Count::Invalid);
    let tokens = Usage::read(
        GEMINI,
        &json!({"usage_metadata":{"promptTokenCount":2,"candidatesTokenCount":1}}),
    );
    assert_eq!(tokens.tokens().unwrap().total(), 3);
}

#[test]
fn images_are_part_of_their_bucket() {
    let tokens = |details: Value| {
        read(
            RESPONSES,
            json!({"input_tokens":100,"output_tokens":50,"input_tokens_details":details,
                "output_tokens_details":{"image_tokens":40,"audio_tokens":2}}),
        )
        .tokens()
        .unwrap()
    };
    // Without cache reads, all images are outside of the cache.
    let all = tokens(json!({"image_tokens":30}));
    assert_eq!((all.input_images(), all.cached_images()), (Some(30), None));
    assert_eq!(all.output_images(), Some(40));
    assert_eq!(all.total(), 150);
    let none = tokens(json!({}));
    assert_eq!(none.input_images(), None);

    let google = |cached: u64| {
        read(
            GEMINI,
            json!({"promptTokenCount":100,"candidatesTokenCount":5,"cachedContentTokenCount":50,
                "promptTokensDetails":[{"modality":"IMAGE","tokenCount":30}],
                "cacheTokensDetails":[{"modality":"IMAGE","tokenCount":cached}]}),
        )
        .tokens()
    };
    let split = google(20).unwrap();
    assert_eq!(
        (split.input_images(), split.cached_images()),
        (Some(10), Some(20))
    );
    let error = UsageError::Contradictory(Counter::InputImages);
    assert_eq!(google(31), Err(error));
    let error = UsageError::Contradictory(Counter::CachedImages);
    assert_eq!(google(51), Err(error));
}

#[test]
fn cache_lifetimes_add_up_only_if_both_are_known() {
    let chat = |details: Value| {
        read(
            CHAT,
            json!({"prompt_tokens":100,"completion_tokens":1,"prompt_tokens_details":details}),
        )
    };
    let both = chat(json!({"cache_write_tokens_details":
        {"ttl_30m_tokens":20,"ttl_12h_tokens":0}}));
    assert_eq!(both.count(Counter::CacheWrite), Count::Reported(20));
    let tokens = both.tokens().unwrap();
    assert_eq!(
        (tokens.input().uncached(), tokens.input().cache_creation()),
        (80, 20)
    );

    let one = chat(json!({"cache_write_tokens_details":{"ttl_30m_tokens":20}}));
    assert_eq!(one.count(Counter::CacheWrite), Count::Missing);
    assert_eq!(one.tokens(), Err(UsageError::Missing(Counter::CacheWrite)));

    let more = chat(json!({"cache_write_tokens":10,
        "cache_write_tokens_details":{"ttl_30m_tokens":20}}));
    assert_eq!(
        more.tokens(),
        Err(UsageError::Contradictory(Counter::CacheWrite))
    );
    let less = chat(json!({"cache_write_tokens":30,
        "cache_write_tokens_details":{"ttl_30m_tokens":20}}));
    assert_eq!(less.tokens().unwrap().input().cache_creation(), 30);

    // Messages can leave the sum out too.
    let usage = read(
        MESSAGES,
        json!({"input_tokens":1,"output_tokens":1,
            "cache_creation":{"ephemeral_1h_input_tokens":7}}),
    );
    assert_eq!(usage.tokens().unwrap().input().cache_creation(), 7);
}

#[test]
fn compatible_services_can_name_the_cache_in_their_own_way() {
    let usage = read(
        CHAT,
        json!({"prompt_tokens":50,"completion_tokens":1,"prompt_cache_hit_tokens":30}),
    );
    assert_eq!(usage.count(Counter::CacheRead), Count::Reported(30));
    // The input of these includes the cache, unlike the native one.
    for counts in [
        json!({"prompt_tokens":50,"output_tokens":1,"cached_tokens":30}),
        json!({"prompt_cache_hit_tokens":30,"prompt_cache_miss_tokens":20,"output_tokens":1}),
    ] {
        let usage = read(MESSAGES, counts);
        assert_counts(&usage, &[(Counter::Input, 50), (Counter::CacheRead, 30)]);
        assert_eq!(usage.tokens().unwrap().input().uncached(), 20);
    }
}

#[test]
fn counts_that_contradict_each_other_have_no_sum() {
    let chat = |counts: Value| read(CHAT, counts).tokens();
    let contradictory = |counter| Err(UsageError::Contradictory(counter));
    assert_eq!(
        chat(json!({"prompt_tokens":5,"completion_tokens":1,
            "prompt_tokens_details":{"cached_tokens":6}})),
        contradictory(Counter::CacheRead)
    );
    assert_eq!(
        chat(json!({"prompt_tokens":5,"completion_tokens":1,
            "prompt_tokens_details":{"cached_tokens":3,"cache_write_tokens":3}})),
        contradictory(Counter::CacheWrite)
    );
    // This service counts reasoning next to the output, not in it.
    let counts = json!({"prompt_tokens":5,"completion_tokens":1,"total_tokens":13,
        "completion_tokens_details":{"reasoning_tokens":7}});
    let usage = read(CHAT, counts);
    assert_eq!(usage.tokens(), contradictory(Counter::Reasoning));
    // The evidence is still there for a rule of your own.
    assert_counts(&usage, &[(Counter::Reasoning, 7), (Counter::Total, 13)]);
    assert_eq!(
        chat(json!({"prompt_tokens":5,"completion_tokens":1,"total_tokens":7})),
        contradictory(Counter::Total)
    );
    // Large counts are garbage, but they never overflow.
    let most = i64::MAX as u64;
    let usage = read(CHAT, json!({"prompt_tokens":most,"completion_tokens":most}));
    assert_eq!(usage.tokens().unwrap().total(), most * 2);
    let usage = read(
        MESSAGES,
        json!({"input_tokens":most,"cache_read_input_tokens":most,"output_tokens":1}),
    );
    assert_eq!(usage.tokens(), Err(UsageError::Invalid(Counter::Input)));
}

#[test]
fn debug_and_errors_show_counts_but_no_content() {
    for upstream in TEXT {
        let [input, output] = names(upstream);
        let usage = read(upstream, json!({input:7,output:"PRIVATE","PRIVATE":1}));
        let text = format!("{usage:?} {}", usage.tokens().unwrap_err());
        assert!(!text.contains("PRIVATE"), "{text}");
        assert!(text.contains("Input: Reported(7)"), "{text}");
        assert!(text.contains("Output: Invalid"), "{text}");
        assert!(!text.contains("CacheRead"), "{text}");
    }
    let error = UsageError::Contradictory(Counter::CacheWrite).to_string();
    assert_eq!(
        error,
        "the reported cache write tokens contradict the other counts"
    );
}

#[test]
fn generated_images_never_exceed_the_output() {
    let input = koaiu_dialect::usage::InputTokens::from_inclusive(4, 0, 0);
    let tokens = TokenUsage::new(input, 5).unwrap();
    assert_eq!(tokens.output_images(), None);
    assert_eq!(tokens.with_output_images(Some(3)).output_images(), Some(3));
    assert_eq!(tokens.with_output_images(Some(9)).output_images(), Some(5));
    assert_eq!(tokens.with_output_images(Some(3)).total(), 9);
}

/// Conversions read the same table of fields.
#[test]
fn a_streamed_reply_keeps_the_cache_lifetimes_of_a_whole_one() {
    use bytes::Bytes;
    use koaiu_dialect::DialectPair;

    let pair = DialectPair {
        client: MESSAGES,
        upstream: RESPONSES,
    };
    let response = json!({"id":"r","object":"response","created_at":1,"model":"m",
        "status":"completed","output":[{"id":"o","type":"message","role":"assistant",
            "status":"completed",
            "content":[{"type":"output_text","text":"x","annotations":[]}]}],
        "usage":{"input_tokens":9,"output_tokens":1,"cache_creation_input_tokens":5,
            "input_tokens_details":{"cache_write_tokens":null},
            "cache_creation":{"ephemeral_5m_input_tokens":2,"ephemeral_1h_input_tokens":3}}});
    let prepare = |stream: bool| {
        let request = json!({"model":"m","max_tokens":9,"stream":stream,
            "messages":[{"role":"user","content":"x"}]});
        let request = Bytes::from(request.to_string());
        pair.request(&request).unwrap().into_parts().1
    };
    let whole = prepare(false).json_value(response.clone()).unwrap();
    // A null count does not hide the one in the other field.
    let expected = json!({"input_tokens":4,"output_tokens":1,"cache_creation_input_tokens":5,
        "cache_creation":{"ephemeral_5m_input_tokens":2,"ephemeral_1h_input_tokens":3}});
    assert_eq!(whole["usage"], expected);

    let event = json!({"type":"response.completed","response":response});
    let mut chunks = prepare(true).chunks();
    let mut bytes = chunks
        .push(Bytes::from(format!("data: {event}\n\n")))
        .bytes
        .to_vec();
    bytes.extend_from_slice(&chunks.finish().bytes);
    let text = String::from_utf8(bytes).unwrap();
    let data = text.lines().filter_map(|line| line.strip_prefix("data: "));
    let mut events = data.map(|data| serde_json::from_str::<Value>(data).unwrap());
    let last = events.rfind(|event| event["type"] == "message_delta");
    let last = last.unwrap();
    for (field, count) in expected.as_object().unwrap() {
        assert_eq!(last["usage"][field], *count, "{field}");
    }
}

/// Each frame is decoded once, for the counts and for the conversion.
#[cfg(feature = "async-stream")]
#[test]
fn an_async_conversion_and_its_counts_share_the_decoded_frames() {
    use bytes::Bytes;
    use futures::{StreamExt, stream};
    use koaiu_dialect::{DialectPair, sse::WireSseFrame};

    let message = json!({"type":"message","id":"i","role":"assistant","status":"completed",
        "content":[{"type":"output_text","text":"x","annotations":[]}]});
    let streams = [
        (
            CHAT,
            vec![
                json!({"id":"a","model":"m","choices":[{"index":0,"delta":{"content":"x"}}]}),
                json!({"id":"a","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                json!({"id":"a","choices":[],
                    "usage":{"prompt_tokens":3,"completion_tokens":4}}),
            ],
        ),
        (
            RESPONSES,
            vec![
                json!({"type":"response.completed","response":{"id":"a","model":"m",
                "status":"completed","output":[message],
                "usage":{"input_tokens":3,"output_tokens":4}}}),
            ],
        ),
        (
            GEMINI,
            vec![
                json!({"responseId":"a","modelVersion":"m","candidates":[{"index":0,
                    "finishReason":"STOP","content":{"role":"model","parts":[{"text":"x"}]}}],
                    "usageMetadata":{"promptTokenCount":3,"totalTokenCount":3}}),
                json!({"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":4,
                    "totalTokenCount":7}}),
            ],
        ),
    ];
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    for (upstream, events) in streams {
        let pair = DialectPair {
            client: MESSAGES,
            upstream,
        };
        let request = json!({"model":"m","max_tokens":9,"stream":true,
            "messages":[{"role":"user","content":"x"}]});
        let request = Bytes::from(request.to_string());
        let reply = pair.request(&request).unwrap().into_parts().1;

        let mut wire: Vec<_> = events
            .iter()
            .map(|event| format!("data: {event}\n\n"))
            .collect();
        if upstream == CHAT {
            wire.push("data: [DONE]\n\n".to_owned());
        }
        let frames = wire
            .into_iter()
            .map(|frame| WireSseFrame::parse(frame.into()));
        let mut usage = Usage::new(upstream);
        let source = stream::iter(frames.map(Ok::<_, ()>)).inspect(|frame| {
            let Ok(WireSseFrame::Decoded(frame)) = frame else {
                panic!("{upstream:?}");
            };
            for event in &frame.events {
                usage.observe(&event.data);
            }
        });
        runtime.block_on(async {
            let mut converted = std::pin::pin!(reply.frame_stream(source));
            while let Some(part) = converted.next().await {
                part.unwrap();
            }
            assert!(converted.outcome().succeeded(), "{upstream:?}");
        });
        assert!(usage.is_final(), "{upstream:?}");
        assert_eq!(usage.tokens().unwrap().total(), 7, "{upstream:?}");
    }
}
