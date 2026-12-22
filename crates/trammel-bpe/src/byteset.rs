//! 256-bit byte set and precomputed lexical byte-class flags.

/// Compact 256-bit set representing a subset of all byte values `0..=255`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ByteSet(pub [u64; 4]);

impl ByteSet {
    /// Empty byte set.
    pub const EMPTY: Self = Self([0; 4]);
    /// Byte set containing all 256 byte values.
    pub const FULL: Self = Self([!0u64; 4]);

    /// Constructs a singleton byte set containing only `byte`.
    #[inline]
    #[must_use]
    pub const fn single(byte: u8) -> Self {
        let mut s = [0u64; 4];
        s[(byte >> 6) as usize] = 1u64 << (byte & 63);
        Self(s)
    }

    /// Constructs a byte set containing every byte in the inclusive range `[lo, hi]`.
    #[inline]
    #[must_use]
    pub fn range(lo: u8, hi: u8) -> Self {
        let mut set = Self::EMPTY;
        if lo > hi {
            return set;
        }
        let mut b = lo;
        loop {
            set.insert(b);
            if b == hi {
                break;
            }
            b += 1;
        }
        set
    }

    /// Inserts `byte` into the set.
    #[inline]
    pub fn insert(&mut self, byte: u8) {
        self.0[(byte >> 6) as usize] |= 1u64 << (byte & 63);
    }

    /// Returns true if `byte` is present.
    #[inline]
    #[must_use]
    pub const fn contains(&self, byte: u8) -> bool {
        (self.0[(byte >> 6) as usize] & (1u64 << (byte & 63))) != 0
    }

    /// Bitwise union with `other`.
    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self([
            self.0[0] | other.0[0],
            self.0[1] | other.0[1],
            self.0[2] | other.0[2],
            self.0[3] | other.0[3],
        ])
    }

    /// Bitwise intersection with `other`.
    #[inline]
    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        Self([
            self.0[0] & other.0[0],
            self.0[1] & other.0[1],
            self.0[2] & other.0[2],
            self.0[3] & other.0[3],
        ])
    }

    /// Returns true if no bytes are set.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    /// Returns the number of bytes present in the set.
    #[inline]
    #[must_use]
    pub const fn count(&self) -> u32 {
        self.0[0].count_ones()
            + self.0[1].count_ones()
            + self.0[2].count_ones()
            + self.0[3].count_ones()
    }

    /// Iterates over all set bytes in ascending order.
    #[inline]
    pub fn for_each_byte(&self, mut f: impl FnMut(u8)) {
        for (chunk_idx, &word) in self.0.iter().enumerate() {
            let mut w = word;
            let base = (chunk_idx as u8) * 64;
            while w != 0 {
                let bit = w.trailing_zeros() as u8;
                f(base + bit);
                w &= w - 1;
            }
        }
    }
}

/// Number of precomputed byte classes tracked per trie node.
pub const NUM_CLASSES: usize = 8;

/// `[A-Za-z0-9_]`
pub const CLASS_ALPHA_NUM_UNDER: u16 = 1 << 0;
/// `[A-Za-z_]`
pub const CLASS_ALPHA_UNDER: u16 = 1 << 1;
/// `[0-9]`
pub const CLASS_DIGIT: u16 = 1 << 2;
/// `' ' | '\t' | '\r' | '\n'`
pub const CLASS_WHITESPACE: u16 = 1 << 3;
/// Printable ASCII `0x20..=0x7e` excluding `"` and `\`.
pub const CLASS_JSON_STR_SAFE: u16 = 1 << 4;
/// Printable ASCII `0x20..=0x7e`.
pub const CLASS_PRINTABLE_NO_NL: u16 = 1 << 5;
/// `[a-z0-9_]`
pub const CLASS_LOWER_IDENT: u16 = 1 << 6;
/// `[0-9a-fA-F]`
pub const CLASS_HEX: u16 = 1 << 7;

/// Returns the bitmask of precomputed byte classes containing `byte`.
#[inline]
#[must_use]
pub const fn byte_class_mask(byte: u8) -> u16 {
    let mut mask = 0u16;
    let is_lower = byte >= b'a' && byte <= b'z';
    let is_upper = byte >= b'A' && byte <= b'Z';
    let is_digit = byte >= b'0' && byte <= b'9';
    let is_under = byte == b'_';

    if is_lower || is_upper || is_digit || is_under {
        mask |= CLASS_ALPHA_NUM_UNDER;
    }
    if is_lower || is_upper || is_under {
        mask |= CLASS_ALPHA_UNDER;
    }
    if is_digit {
        mask |= CLASS_DIGIT;
    }
    if byte == b' ' || byte == b'\t' || byte == b'\r' || byte == b'\n' {
        mask |= CLASS_WHITESPACE;
    }
    if byte >= 0x20 && byte <= 0x7e {
        mask |= CLASS_PRINTABLE_NO_NL;
        if byte != b'"' && byte != b'\\' {
            mask |= CLASS_JSON_STR_SAFE;
        }
    }
    if is_lower || is_digit || is_under {
        mask |= CLASS_LOWER_IDENT;
    }
    if is_digit || (byte >= b'a' && byte <= b'f') || (byte >= b'A' && byte <= b'F') {
        mask |= CLASS_HEX;
    }
    mask
}
