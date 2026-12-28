//! Runs the Rust code of the root README as documentation tests.

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
