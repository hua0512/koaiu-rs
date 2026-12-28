//! Symmetric per-dialect wire types, Neutral IR codecs, and dialect-native helpers.

pub mod anthropic;
pub(crate) mod chat;
pub mod gemini;
pub mod responses;

/// `#[serde(default)]` only covers a missing field. Many SDKs and relays write
/// a field that is not set as `null`.
fn null_as_default<'de, D, T>(input: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de> + Default,
{
    Ok(<Option<T> as serde::Deserialize>::deserialize(input)?.unwrap_or_default())
}
