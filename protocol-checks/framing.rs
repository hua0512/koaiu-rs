//! Where one SSE frame ends and the next one starts.
use std::ops::Range;

use koaiu_dialect::sse::{RawSseFrame, SseDecodeError, SseDecoder, WireSseFrame};

use super::*;

const LINE_ENDS: [&str; 2] = ["\n", "\r\n"];

/// Every pair of an end for the data line and one for the blank line.
fn ends() -> impl Iterator<Item = (&'static str, &'static str)> {
    let pair = |line| LINE_ENDS.map(|blank| (line, blank));
    LINE_ENDS.into_iter().flat_map(pair)
}

fn frame(city: &str, (line, blank): (&str, &str)) -> String {
    format!("event: tide{line}data: {{\"city\":\"{city}\"}}{line}{blank}")
}

type Read = Result<RawSseFrame, SseDecodeError>;

/// Read with each entry point. The last two share a chunk that has it all.
fn readers() -> [fn(&mut SseDecoder, &Bytes) -> Vec<Read>; 3] {
    [
        |decoder, chunk| decoder.push(chunk),
        |decoder, chunk| decoder.push_filtered_bytes(chunk, |_| true),
        |decoder, chunk| {
            let mut chunk = chunk.clone();
            let mut frames = Vec::new();
            while let Some(frame) = decoder.next_wire(&mut chunk) {
                frames.push(match frame {
                    WireSseFrame::Decoded(frame) => Ok(frame),
                    WireSseFrame::Malformed { error, .. } => Err(error),
                    WireSseFrame::Raw(_) => panic!("the frame was to be decoded"),
                });
            }
            assert!(chunk.is_empty());
            frames
        },
    ]
}

fn address(bytes: &[u8]) -> Range<*const u8> {
    bytes.as_ptr_range()
}

/// A frame arrives with the last byte of its blank line, not before and not
/// with the next frame, wherever the transport splits the stream.
#[test]
fn a_blank_line_ends_a_frame_for_every_mix_of_line_ends() {
    for first in ends() {
        for second in ends() {
            let frames = [frame("Zürich", first), frame("Bay", second)];
            let wire = Bytes::from(frames.concat());
            let ends = [frames[0].len(), wire.len()];
            for (reader, read) in readers().into_iter().enumerate() {
                for split in 0..=wire.len() {
                    let context = format!("{first:?} {second:?} {reader} {split}");
                    let mut decoder = SseDecoder::new(wire.len());
                    let mut seen = Vec::new();
                    for part in [0..split, split..wire.len()] {
                        let chunk = wire.slice(part.clone());
                        for frame in read(&mut decoder, &chunk) {
                            let frame = frame.unwrap();
                            let start = ends[..seen.len()].last().copied().unwrap_or(0);
                            let is_shared = address(&chunk).contains(&frame.raw.as_ptr());
                            let is_whole = part.start <= start;
                            assert_eq!(is_shared, reader > 0 && is_whole, "{context}");
                            seen.push(frame);
                        }
                        let ended = ends.iter().filter(|end| **end <= part.end).count();
                        assert_eq!(seen.len(), ended, "{context}");
                    }
                    for ((frame, sent), city) in seen.iter().zip(&frames).zip(["Zürich", "Bay"]) {
                        assert_eq!(frame.raw, sent.as_bytes(), "{context}");
                        assert_eq!(frame.events.len(), 1, "{context}");
                        assert_eq!(frame.events[0].event.as_deref(), Some("tide"));
                        assert_eq!(frame.events[0].data, json!({"city":city}));
                    }
                    assert!(decoder.take_remainder().is_empty(), "{context}");
                }
                // One byte at a time.
                let mut decoder = SseDecoder::new(wire.len());
                for at in 0..wire.len() {
                    let seen = read(&mut decoder, &wire.slice(at..=at));
                    let is_end = ends.contains(&(at + 1));
                    assert_eq!(seen.len(), usize::from(is_end), "{first:?} {second:?} {at}");
                }
            }
        }
    }
}

/// The limit counts the blank line. A longer frame is an error of its own, and
/// the frames before and after it still arrive.
#[test]
fn a_frame_limit_counts_every_kind_of_blank_line() {
    for end in ends() {
        let [before, long, after] = ["Bay", "Zürich", "Ord"].map(|city| frame(city, end));
        let wire = Bytes::from([before.as_str(), &long, &after].concat());
        for (reader, read) in readers().into_iter().enumerate() {
            for split in 0..=wire.len() {
                let context = format!("{end:?} {reader} {split}");
                // With the lowest limit the blank line comes after the error.
                for (over, fits) in [(0, true), (1, false), (3, false)] {
                    let limit = long.len() - over;
                    let mut decoder = SseDecoder::new(limit);
                    let mut seen = Vec::new();
                    for part in [0..split, split..wire.len()] {
                        seen.extend(read(&mut decoder, &wire.slice(part)));
                    }
                    let seen: Vec<_> = seen.into_iter().map(|read| read.map(|f| f.raw)).collect();
                    let too_large = Err(SseDecodeError::FrameTooLarge { max_bytes: limit });
                    let long = if fits {
                        Ok(long.clone().into())
                    } else {
                        too_large
                    };
                    let expected = [Ok(before.clone().into()), long, Ok(after.clone().into())];
                    assert_eq!(seen, expected, "{context} {limit}");
                }
            }
            // Nothing beyond the limit is kept, also if no blank line comes.
            let mut decoder = SseDecoder::new(long.len() - 1);
            let mut errors = 0;
            for _ in 0..50 {
                let endless = long.trim_end().replace(end.0, " ") + end.0;
                errors += read(&mut decoder, &endless.into()).len();
            }
            assert_eq!(errors, 1, "{end:?} {reader}");
            assert!(decoder.has_pending_data());
            assert!(decoder.take_remainder().len() < long.len());
        }
    }
}

/// A live client gets each event when it is complete, in a native stream with
/// its own bytes.
#[test]
fn a_client_does_not_wait_for_the_next_frame() {
    let sent = reply([text("High tide at nine.")], Stop::End);
    for upstream in TEXT {
        for (line, blank) in ends() {
            let events = events(upstream, &sent, Shape::Deltas(4));
            let native = DialectPair {
                client: upstream,
                upstream,
            };
            let mut native = handler(native).chunks();
            for event in events.iter().filter(|event| !event.is_null()) {
                let frame = format!("data: {event}{line}{blank}");
                let (start, last) = frame.split_at(frame.len() - 1);
                let step = native.push(Bytes::copy_from_slice(start.as_bytes()));
                assert_eq!((step.bytes.len(), step.error.is_none()), (0, true));
                let step = native.push(Bytes::copy_from_slice(last.as_bytes()));
                assert_eq!(
                    step.bytes,
                    frame.as_bytes(),
                    "{upstream:?} {line:?} {blank:?}"
                );
            }
        }
    }
}
