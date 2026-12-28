use koaiu_protocol::{InputTokens, ReasoningEffort, TokenUsage};

fn main() {
    let effort = ReasoningEffort::from_request_str("extra-high");
    assert_eq!(effort, Some(ReasoningEffort::Xhigh));
    assert_eq!(ReasoningEffort::from_request_str("unknown"), None);

    let input = InputTokens::from_inclusive(100, 25, 10);
    assert_eq!(input.uncached(), 65);
    let usage = TokenUsage::new(input, 20).unwrap().with_reasoning(Some(4));
    assert_eq!(usage.total(), 120);
    assert!(InputTokens::from_buckets(u64::MAX, 1, 0).is_none());
}
