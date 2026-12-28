//! Bound the visible answer without terminating the upstream usage stream.
use std::sync::Arc;

use crate::{
    Result,
    ir::{
        IrOutputItem, IrOutputPart, IrResponse, IrStopReason,
        stream::{IrStreamEvent, OutboundStream},
    },
};

#[derive(Debug)]
pub(super) struct StopFilter {
    sequences: Arc<[String]>,
    pending: String,
    matched: Option<usize>,
    slot: Option<usize>,
}

impl StopFilter {
    pub(super) fn new(sequences: Arc<[String]>) -> Self {
        Self {
            sequences,
            pending: String::new(),
            matched: None,
            slot: None,
        }
    }

    /// The first complete delimiter wins independently of transport chunking.
    /// Keep only a suffix that can still become a delimiter on the next delta.
    fn consume(&mut self, text: &mut String) {
        if self.matched.is_some() {
            text.clear();
            return;
        }
        if !self.pending.is_empty() {
            text.insert_str(0, &self.pending);
            self.pending.clear();
        }
        if let Some((_, start, index)) = self
            .sequences
            .iter()
            .enumerate()
            .filter_map(|(i, stop)| {
                text.find(stop.as_str())
                    .map(|pos| (pos + stop.len(), pos, i))
            })
            .min()
        {
            text.truncate(start);
            self.matched = Some(index);
        } else {
            // Validation bounds the number and length of the requested sequences.
            let keep = self
                .sequences
                .iter()
                .map(|stop| {
                    let max = text.len().min(stop.len() - 1);
                    (1..=max)
                        .rev()
                        .find(|&n| text.as_bytes().ends_with(&stop.as_bytes()[..n]))
                        .unwrap_or(0)
                })
                .max()
                .unwrap_or(0);
            let visible = text.len() - keep;
            self.pending.push_str(&text[visible..]);
            text.truncate(visible);
        }
    }

    pub(super) fn apply(mut self, response: &mut IrResponse) {
        let mut last_text = None;
        for item in &mut response.outputs {
            if let IrOutputItem::Message { parts } = item {
                for part in parts {
                    if let IrOutputPart::Text {
                        text,
                        annotations,
                        logprobs,
                    } = part
                    {
                        self.consume(text);
                        last_text = Some(text);
                        if self.matched.is_some() {
                            annotations.clear();
                            *logprobs = None;
                        }
                    }
                }
            }
        }
        if let Some(text) = last_text {
            text.push_str(&self.pending);
        }
        if let Some(index) = self.matched
            && matches!(
                response.stop_reason,
                IrStopReason::EndTurn | IrStopReason::MaxTokens
            )
        {
            response.stop_reason = IrStopReason::EndTurn;
            response.stop_sequence = Some(self.sequences[index].clone());
        }
    }

    fn flush(&mut self, outbound: &mut OutboundStream, out: &mut Vec<u8>) -> Result<()> {
        if let Some(slot) = self.slot.take()
            && !self.pending.is_empty()
        {
            outbound.push_into(
                IrStreamEvent::TextDelta {
                    slot,
                    text: std::mem::take(&mut self.pending),
                    logprobs: None,
                },
                out,
            )?;
        }
        Ok(())
    }

    pub(super) fn push(
        &mut self,
        mut event: IrStreamEvent,
        outbound: &mut OutboundStream,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        use IrStreamEvent as Event;
        match &mut event {
            Event::TextDelta {
                slot,
                text,
                logprobs,
            } => {
                self.slot = Some(*slot);
                self.consume(text);
                if text.is_empty() {
                    return Ok(());
                }
                // Provider token boundaries no longer correspond to projected chunks.
                *logprobs = None;
            }
            Event::TextStart { .. } | Event::TextAnnotation { .. } if self.matched.is_some() => {
                return Ok(());
            }
            // The next message can complete a delimiter. The outbound finish
            // closes a still-open block after flushing an unmatched prefix.
            Event::TextDone { slot, .. }
                if self.slot == Some(*slot) && !self.pending.is_empty() =>
            {
                return Ok(());
            }
            Event::Finish { reason } => {
                self.flush(outbound, out)?;
                if let Some(index) = self.matched
                    && matches!(reason, IrStopReason::EndTurn | IrStopReason::MaxTokens)
                {
                    *reason = IrStopReason::EndTurn;
                    if let OutboundStream::Anthropic(stream) = outbound {
                        stream.matched_stop = Some(self.sequences[index].clone());
                    }
                }
            }
            // Never scan hidden reasoning, tool arguments, or refusal text.
            // Terminal failures and all native usage still reach the caller.
            _ => {}
        }
        outbound.push_into(event, out)
    }
}
