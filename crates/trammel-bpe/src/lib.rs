//! Byte-level BPE vocabulary radix trie and hierarchical bitset masking engine.

#![forbid(unsafe_code)]

pub mod bitset;
pub mod byteset;
pub mod synthetic;
pub mod trie;

pub use bitset::VocabBitset;
pub use byteset::{
    ByteSet, CLASS_ALPHA_NUM_UNDER, CLASS_ALPHA_UNDER, CLASS_DIGIT, CLASS_HEX, CLASS_JSON_STR_SAFE,
    CLASS_LOWER_IDENT, CLASS_PRINTABLE_NO_NL, CLASS_WHITESPACE, NUM_CLASSES, byte_class_mask,
};
pub use trie::{PrefixMatcher, VocabTrie};
