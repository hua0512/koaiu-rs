//! Positions of annotations when the text of several parts is joined.
//!
//! An annotation counts the characters of its own part. A receiving format can
//! have one text for all parts, and its positions count from the start of that.

use serde_json::{Map, Value};

/// Changes between parts that are remembered for one text. Positions are
/// removed after more changes, because they could no longer be exact.
const MAX_STRETCHES: usize = 4096;

/// The lengths of parts that are joined in the order of arrival.
#[derive(Debug)]
pub(crate) struct JoinedText<K> {
    chars: usize,
    stretches: Vec<Stretch<K>>,
    overflowed: bool,
}

/// Text of one part without text of another part in between.
#[derive(Debug)]
struct Stretch<K> {
    part: K,
    part_start: usize,
    joined_start: usize,
    chars: usize,
}

impl<K> Default for JoinedText<K> {
    fn default() -> Self {
        Self {
            chars: 0,
            stretches: Vec::new(),
            overflowed: false,
        }
    }
}

impl<K: Copy + PartialEq> JoinedText<K> {
    fn last_stretch(&self, part: K) -> Option<&Stretch<K>> {
        self.stretches.iter().rev().find(|seen| seen.part == part)
    }

    pub(crate) fn push(&mut self, part: K, text: &str) {
        let chars = text.chars().count();
        if chars == 0 {
            return;
        }
        let joined_start = self.chars;
        self.chars += chars;
        if let Some(last) = self.stretches.last_mut().filter(|last| last.part == part) {
            last.chars += chars;
        } else if self.stretches.len() < MAX_STRETCHES {
            let part_start = self
                .last_stretch(part)
                .map_or(0, |seen| seen.part_start + seen.chars);
            self.stretches.push(Stretch {
                part,
                part_start,
                joined_start,
                chars,
            });
        } else {
            self.overflowed = true;
        }
    }

    /// The joined position of one character. Text that has not arrived yet is
    /// expected to continue its part.
    fn position(&self, part: K, char_index: usize) -> Option<usize> {
        if self.overflowed {
            return None;
        }
        let stretch = self
            .stretches
            .iter()
            .rev()
            .find(|seen| seen.part == part && seen.part_start <= char_index);
        match stretch {
            Some(seen) => (char_index - seen.part_start).checked_add(seen.joined_start),
            None => char_index.checked_add(self.chars),
        }
    }

    /// Let the range of an annotation of one part count in the joined text.
    pub(crate) fn place(&self, part: K, annotation: &mut Value) {
        move_range(annotation, |char_index| self.position(part, char_index));
    }
}

/// Let the range of an annotation count from an earlier start of its text.
pub(crate) fn shift_range(annotation: &mut Value, chars_before: usize) {
    move_range(annotation, |char_index| {
        char_index.checked_add(chars_before)
    });
}

/// Let the range of an annotation count from a later start of its text.
pub(crate) fn shift_range_back(annotation: &mut Value, chars_before: usize) {
    move_range(annotation, |char_index| {
        char_index.checked_sub(chars_before)
    });
}

/// Move both ends of a range. A position that is not known is removed.
fn move_range(annotation: &mut Value, position: impl Fn(usize) -> Option<usize>) {
    let Some(citation) = citation_mut(annotation) else {
        return;
    };
    for (key, after) in [("start_index", 0), ("end_index", 1)] {
        let Some(index) = index(citation, key) else {
            continue;
        };
        // The end is one after the last character, which can be followed by
        // text of another part.
        let after = after.min(index);
        match position(index - after).and_then(|at| at.checked_add(after)) {
            Some(moved) => citation.insert(key.to_owned(), moved.into()),
            None => citation.shift_remove(key),
        };
    }
}

/// The first character of an annotation and the one after the last.
pub(crate) fn char_range(annotation: &Value) -> Option<(usize, usize)> {
    let citation = annotation.get("url_citation").unwrap_or(annotation);
    let citation = citation.as_object()?;
    let range = (
        index(citation, "start_index")?,
        index(citation, "end_index")?,
    );
    (range.0 < range.1).then_some(range)
}

fn index(citation: &Map<String, Value>, key: &str) -> Option<usize> {
    usize::try_from(citation.get(key)?.as_u64()?).ok()
}

/// Chat nests the fields of a citation in `url_citation`.
fn citation_mut(annotation: &mut Value) -> Option<&mut Map<String, Value>> {
    let is_nested = annotation.get("url_citation").is_some_and(Value::is_object);
    if is_nested {
        annotation.get_mut("url_citation")?.as_object_mut()
    } else {
        annotation.as_object_mut()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn placed(text: &JoinedText<u8>, part: u8, start: usize, end: usize) -> Value {
        let mut annotation = json!({"start_index": start, "end_index": end});
        text.place(part, &mut annotation);
        json!([annotation["start_index"], annotation["end_index"]])
    }

    #[test]
    fn positions_follow_their_part() {
        let mut text = JoinedText::default();
        assert_eq!(placed(&text, 0, 1, 2), json!([1, 2]));
        for (part, piece) in [(0, "é𝄞"), (0, "ab"), (1, "ü c"), (0, "xy"), (1, "d")] {
            text.push(part, piece);
        }
        // Joined: é𝄞ab ü c xy d
        assert_eq!(placed(&text, 0, 0, 4), json!([0, 4]));
        assert_eq!(placed(&text, 0, 4, 6), json!([7, 9]));
        assert_eq!(placed(&text, 1, 0, 3), json!([4, 7]));
        assert_eq!(placed(&text, 1, 2, 4), json!([6, 10]));
        assert_eq!(placed(&text, 1, 3, 4), json!([9, 10]));
        // Text that is still to come.
        assert_eq!(placed(&text, 1, 4, 5), json!([10, 11]));
        assert_eq!(placed(&text, 2, 0, 2), json!([10, 12]));
    }

    #[test]
    fn unknown_positions_are_removed() {
        let mut text = JoinedText::default();
        for turn in 0..=MAX_STRETCHES {
            text.push(turn % 2, "a");
        }
        let mut annotation = json!({"type": "url_citation", "url_citation": {
            "url": "u", "start_index": 0, "end_index": 1, "title": "t"}});
        text.place(0, &mut annotation);
        assert_eq!(
            annotation.to_string(),
            r#"{"type":"url_citation","url_citation":{"url":"u","title":"t"}}"#
        );
    }
}
