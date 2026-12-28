//! The embedded models.dev snapshot.

use std::borrow::{Borrow, Cow};
use std::cell::OnceCell;
use std::collections::HashMap;
use std::sync::OnceLock;

use serde::Deserialize;

use crate::facts::{Capabilities, EffortLevels, Modalities, present};
use crate::identity::{self, Name};

/// An entry and the name it has in the catalog.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Listing<'s> {
    pub(crate) id: &'s str,
    pub(crate) facts: &'s Capabilities,
}

/// What the catalog has for one name.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Listings<'s> {
    /// From the service itself.
    pub(crate) provider: Option<Listing<'s>>,
    /// From any service that uses the name.
    pub(crate) catalog: Option<Listing<'s>>,
    /// Under a related name. Only set if the others are not.
    pub(crate) related: Option<Listing<'s>>,
}

/// Borrows from the embedded file unless the name has escapes.
#[derive(Clone, Debug, Deserialize, Eq, Hash, PartialEq)]
struct Key<'a>(#[serde(borrow)] Cow<'a, str>);

impl Borrow<str> for Key<'_> {
    fn borrow(&self) -> &str {
        &self.0
    }
}

/// An entry in the file. In a provider's table it lists the differences from
/// the entry of the same name in `models`. There `null` means that this
/// provider does not state the field.
#[derive(Deserialize)]
struct Entry {
    #[serde(default, deserialize_with = "present::value")]
    context: Option<Option<u64>>,
    #[serde(default, deserialize_with = "present::value")]
    input_limit: Option<Option<u64>>,
    #[serde(default, deserialize_with = "present::value")]
    output: Option<Option<u64>>,
    #[serde(default, deserialize_with = "present::modalities")]
    input: Option<Option<Modalities>>,
    #[serde(default, deserialize_with = "present::value")]
    tools: Option<Option<bool>>,
    #[serde(default, deserialize_with = "present::value")]
    structured_output: Option<Option<bool>>,
    #[serde(default, deserialize_with = "present::value")]
    reasoning: Option<Option<bool>>,
    #[serde(default, deserialize_with = "present::efforts")]
    efforts: Option<Option<EffortLevels>>,
}

impl Entry {
    fn over(self, base: Capabilities) -> Capabilities {
        let limit = |own: Option<Option<u64>>, base| {
            own.map_or(base, |limit| {
                limit.filter(|tokens| (1..=100_000_000).contains(tokens))
            })
        };
        Capabilities {
            context_window: limit(self.context, base.context_window),
            max_input_tokens: limit(self.input_limit, base.max_input_tokens),
            max_output_tokens: limit(self.output, base.max_output_tokens),
            input: self.input.unwrap_or(base.input),
            tools: self.tools.unwrap_or(base.tools),
            structured_output: self.structured_output.unwrap_or(base.structured_output),
            reasoning: self.reasoning.unwrap_or(base.reasoning),
            reasoning_efforts: self.efforts.unwrap_or(base.reasoning_efforts),
        }
    }
}

#[derive(Deserialize)]
struct File<'a> {
    #[serde(borrow)]
    models: HashMap<Key<'a>, Entry>,
    #[serde(borrow)]
    providers: HashMap<Key<'a>, HashMap<Key<'a>, Entry>>,
}

/// A name to look for. Its common spelling is only needed if the name itself is
/// not listed, and then for every table.
struct Wanted<'q> {
    id: &'q str,
    spelling: OnceCell<Cow<'q, str>>,
}

impl<'q> Wanted<'q> {
    fn new(id: &'q str) -> Self {
        let spelling = OnceCell::new();
        Self { id, spelling }
    }
}

#[derive(Default)]
struct Table<'a> {
    entries: HashMap<Key<'a>, Capabilities>,
    /// Names by their common spelling, if it is another one.
    spellings: HashMap<Box<str>, Key<'a>>,
}

impl<'a> Table<'a> {
    fn new(entries: HashMap<Key<'a>, Capabilities>) -> Self {
        let mut spellings: HashMap<Box<str>, Key<'a>> = HashMap::new();
        for key in entries.keys() {
            if let Cow::Owned(spelling) = identity::spelling(&key.0) {
                // The name in lowercase represents the others.
                let rank = |key: &Key<'_>| {
                    (
                        key.0.bytes().any(|b| b.is_ascii_uppercase()),
                        key.0.clone().into_owned(),
                    )
                };
                let other = spellings.get(&*spelling);
                if other.is_none_or(|other| rank(key) < rank(other)) {
                    spellings.insert(spelling.into(), key.clone());
                }
            }
        }
        Self { entries, spellings }
    }

    fn get(&self, id: &str) -> Option<Listing<'_>> {
        let (key, facts) = self.entries.get_key_value(id)?;
        Some(Listing { id: &key.0, facts })
    }

    /// The entry with this name. Case does not matter, and neither does `-`
    /// for `.` in a version. The spelling as given wins, then the lowercase one.
    fn find(&self, wanted: &Wanted<'_>) -> Option<Listing<'_>> {
        let id = wanted.id;
        if id.is_empty() {
            return None;
        }
        if let Some(found) = self.get(id) {
            return Some(found);
        }
        let spelling = &**wanted
            .spelling
            .get_or_init(|| identity::spelling(wanted.id));
        if id.bytes().any(|byte| byte.is_ascii_uppercase())
            && let Some(found) = self.get(&id.to_ascii_lowercase())
        {
            return Some(found);
        }
        (spelling != id)
            .then(|| self.get(spelling))
            .flatten()
            .or_else(|| self.get(&self.spellings.get(spelling)?.0))
    }

    fn find_first(&self, wanted: &[Option<Wanted<'_>>]) -> Option<Listing<'_>> {
        wanted.iter().flatten().find_map(|wanted| self.find(wanted))
    }
}

pub(crate) struct Snapshot<'a> {
    models: Table<'a>,
    providers: HashMap<Key<'a>, Table<'a>>,
}

impl<'a> Snapshot<'a> {
    pub(crate) fn parse(json: &'a str) -> serde_json::Result<Self> {
        let file: File<'a> = serde_json::from_str(json)?;
        let models: HashMap<_, _> = file
            .models
            .into_iter()
            .map(|(id, entry)| (id, entry.over(Capabilities::default())))
            .collect();
        let providers = file
            .providers
            .into_iter()
            .map(|(provider, entries)| {
                let entries = entries
                    .into_iter()
                    .map(|(id, entry)| {
                        let base = models.get(&id).copied().unwrap_or_default();
                        (id, entry.over(base))
                    })
                    .collect();
                (provider, Table::new(entries))
            })
            .collect();
        Ok(Self {
            models: Table::new(models),
            providers,
        })
    }

    /// Every listed name, with an empty provider for the common entries.
    #[cfg(test)]
    pub(crate) fn names(&self) -> impl Iterator<Item = (&str, &str)> {
        let common = self.models.entries.keys().map(|id| ("", &*id.0));
        common.chain(
            self.providers.iter().flat_map(|(provider, table)| {
                table.entries.keys().map(|id| (&*provider.0, &*id.0))
            }),
        )
    }

    fn provider(&self, name: &str) -> Option<&Table<'a>> {
        let name = name.trim();
        self.providers.get(name).or_else(|| {
            self.providers
                .get(name.to_ascii_lowercase().as_str())
                .or_else(|| self.providers.get(identity::service_slug(name)?))
        })
    }

    /// Look a name up at one service.
    pub(crate) fn lookup(&self, provider: &str, name: &Name<'_>) -> Listings<'_> {
        let table = self.provider(provider);
        let other = (name.at_service != name.id).then_some(name.at_service);
        let wanted = [Some(name.id), other].map(|id| id.map(Wanted::new));
        let mut found = Listings {
            provider: table.and_then(|table| table.find_first(&wanted)),
            catalog: self.models.find_first(&wanted),
            related: None,
        };
        if found.provider.is_none() && found.catalog.is_none() {
            let mut last = "";
            found.related = name.related().find_map(|id| {
                if std::mem::replace(&mut last, id) == id {
                    return None;
                }
                let wanted = Wanted::new(id);
                table
                    .and_then(|table| table.find(&wanted))
                    .or_else(|| self.models.find(&wanted))
            });
        }
        found
    }
}

/// The embedded file. The first call reads it.
pub(crate) fn snapshot() -> &'static Snapshot<'static> {
    static SNAPSHOT: OnceLock<Snapshot<'static>> = OnceLock::new();
    SNAPSHOT.get_or_init(|| {
        Snapshot::parse(include_str!("../data/models_dev_capabilities.json"))
            .expect("the embedded models.dev snapshot is valid")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_provider_entry_lists_only_what_differs() {
        let snapshot = Snapshot::parse(
            r#"{"source": "models.dev", "models": {
                "m-1": {"context": 100, "output": 0, "input": ["text"], "tools": true,
                        "reasoning": true, "efforts": ["low", "high"]},
                "odd": {"efforts": ["turbo"], "input": ["smell"], "context": 100000001},
                "empty": {"efforts": [], "input": []},
                "caf\u00e9": {"tools": true}
            }, "providers": {"shop": {
                "m-1": {"context": 50, "input_limit": 40, "tools": null, "efforts": ["max", "turbo"]},
                "own": {"tools": false},
                "M-2": {}
            }}}"#,
        )
        .unwrap();
        let find = |provider: &str, id| snapshot.lookup(provider, &Name::new(provider, id));
        let shop = find("shop", "m-1");
        let (base, own) = (*shop.catalog.unwrap().facts, *shop.provider.unwrap().facts);
        assert_eq!(base.max_output_tokens, None);
        assert_eq!(
            own,
            Capabilities {
                context_window: Some(50),
                max_input_tokens: Some(40),
                tools: None,
                reasoning_efforts: EffortLevels::from_labels(["max"]),
                ..base
            }
        );
        assert_eq!(find("shop", "own").catalog, None);
        assert_eq!(find("SHOP ", "m-2").provider.unwrap().id, "M-2");
        assert_eq!(find("other", "m-1").provider, None);

        // Unknown names say nothing. An empty list says that there is nothing.
        assert_eq!(
            *find("", "odd").catalog.unwrap().facts,
            Capabilities::default()
        );
        let empty = find("", "empty").catalog.unwrap().facts;
        assert_eq!(empty.reasoning_efforts, Some(EffortLevels::default()));
        assert_eq!(empty.input, Some(Modalities::default()));
        assert!(find("", "caf\u{e9}").catalog.is_some());
    }

    #[test]
    fn the_closest_name_wins() {
        let entry = r#"{"tools": true}"#;
        let ids = [
            "Kimi-K3",
            "kimi-k3",
            "glm-5.3",
            "GLM-5-3",
            "MiniMax-M4",
            "a/kimi-k3",
            "kimi-k3:web",
        ];
        let models: Vec<_> = ids.iter().map(|id| format!(r#""{id}": {entry}"#)).collect();
        let json = format!(
            r#"{{"models": {{{}}}, "providers": {{"moonshotai": {{"kimi-k3": {{}}}}}}}}"#,
            models.join(",")
        );
        let snapshot = Snapshot::parse(&json).unwrap();
        for (provider, id, listed, related) in [
            ("", "Kimi-K3", Some("Kimi-K3"), None),
            ("", "KIMI-K3", Some("kimi-k3"), None),
            ("", "GLM-5.3", Some("glm-5.3"), None),
            ("", "glm-5-3", Some("glm-5.3"), None),
            ("", "minimax-m4", Some("MiniMax-M4"), None),
            ("", "kimi-k3[1m]", Some("kimi-k3"), None),
            ("", "openrouter/kimi-k3", None, Some("kimi-k3")),
            ("", "kimi-k3:web", Some("kimi-k3:web"), None),
            ("", "kimi-k3:free", None, Some("kimi-k3")),
            (
                "",
                "moonshotai/kimi-k3-20261001:free",
                None,
                Some("kimi-k3"),
            ),
            ("moonshotai", "moonshotai/kimi-k3", Some("kimi-k3"), None),
            ("moonshotai", "openrouter/kimi-k3", None, Some("kimi-k3")),
            // Similar is not the same.
            ("", "a/glm-5.3", None, None),
            ("", "kimi-k30", None, None),
            ("", "kimi-k3-turbo", None, None),
            ("", "kimi-k3-latest", None, None),
            ("", "glm-5.30", None, None),
            ("", "", None, None),
        ] {
            let found = snapshot.lookup(provider, &Name::new(provider, id));
            let id_of = |listing: Option<Listing<'_>>| listing.map(|listing| listing.id.to_owned());
            assert_eq!(id_of(found.catalog).as_deref(), listed, "{provider} {id}");
            assert_eq!(id_of(found.related).as_deref(), related, "{provider} {id}");
            let own = provider == "moonshotai" && id == "moonshotai/kimi-k3";
            assert_eq!(found.provider.is_some(), own, "{provider} {id}");
        }
    }

    /// The catalog itself has to show that a prefix only names a service.
    #[test]
    fn known_channels_offer_models_under_their_usual_names() {
        let models = &snapshot().models;
        let mut names: HashMap<&str, [usize; 2]> = HashMap::new();
        for key in models.entries.keys() {
            if let Some((prefix, rest)) = key.0.split_once('/')
                && identity::is_channel(prefix)
            {
                let model = rest.rsplit('/').next().unwrap();
                let model = model.split(':').next().unwrap();
                let count = names.entry(prefix).or_default();
                count[0] += 1;
                count[1] += usize::from(models.find(&Wanted::new(model)).is_some());
            }
        }
        assert!(names.len() > 15, "{names:?}");
        for (prefix, [all, usual]) in names {
            assert!(
                all < 5 || usual * 4 >= all * 3,
                "{prefix}: {usual} of {all}"
            );
        }
    }
}
