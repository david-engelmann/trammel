//! Two-level hierarchical `u64` vocabulary bitset matching the packed `i32` ABI.

/// Packed vocabulary bitset backed by `u64` words plus a level-1 summary bitset.
///
/// Bit `t & 63` of `words[t >> 6]` corresponds to token ID `t`. When exported to the
/// XGrammar / vLLM / SGLang packed `int32` layout, bit `t & 31` of word `t >> 5` is set
/// iff token `t` is permitted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VocabBitset {
    vocab_size: usize,
    words: Vec<u64>,
    summary: Vec<u64>,
}

impl VocabBitset {
    /// Creates an empty (all-zero) bitset sized for `vocab_size` tokens.
    #[must_use]
    pub fn new(vocab_size: usize) -> Self {
        let num_words = vocab_size.div_ceil(64);
        let num_summary = num_words.div_ceil(64);
        Self {
            vocab_size,
            words: vec![0u64; num_words],
            summary: vec![0u64; num_summary],
        }
    }

    /// Returns the vocabulary size this bitset represents.
    #[inline]
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Returns the underlying `u64` word slice.
    #[inline]
    #[must_use]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Returns the mutable `u64` word slice. Call `rebuild_summary` after direct writes.
    #[inline]
    pub fn words_mut(&mut self) -> &mut [u64] {
        &mut self.words
    }

    /// Returns the required number of packed `i32` words (`ceil(vocab_size / 32)`).
    #[inline]
    #[must_use]
    pub fn packed_i32_len(&self) -> usize {
        self.vocab_size.div_ceil(32)
    }

    /// Clears all bits to zero.
    #[inline]
    pub fn clear_all(&mut self) {
        self.words.fill(0);
        self.summary.fill(0);
    }

    /// Clears only words currently marked non-zero in the summary layer.
    #[inline]
    pub fn clear_fast(&mut self) {
        for (s_idx, s_word) in self.summary.iter_mut().enumerate() {
            let mut m = *s_word;
            if m == 0 {
                continue;
            }
            let base = s_idx * 64;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                self.words[base + bit] = 0;
                m &= m - 1;
            }
            *s_word = 0;
        }
    }

    /// Sets the bit for `token_id`.
    #[inline]
    pub fn set(&mut self, token_id: u32) {
        let idx = token_id as usize;
        if idx >= self.vocab_size {
            return;
        }
        let w = idx >> 6;
        self.words[w] |= 1u64 << (idx & 63);
        self.summary[w >> 6] |= 1u64 << (w & 63);
    }

    /// Sets multiple bits inside one `u64` word.
    #[inline]
    pub fn or_word(&mut self, word_idx: usize, bits: u64) {
        if bits == 0 || word_idx >= self.words.len() {
            return;
        }
        self.words[word_idx] |= bits;
        self.summary[word_idx >> 6] |= 1u64 << (word_idx & 63);
    }

    /// ORs a full dense `u64` slice into this bitset.
    #[inline]
    pub fn or_assign_slice(&mut self, other: &[u64]) {
        let len = self.words.len().min(other.len());
        for (idx, (dst, &src)) in self.words[..len].iter_mut().zip(&other[..len]).enumerate() {
            if src != 0 {
                *dst |= src;
                self.summary[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
    }

    /// ORs a dense `u64` slice directly without updating `summary` (call `rebuild_summary`).
    #[inline]
    pub fn or_assign_slice_raw(&mut self, other: &[u64]) {
        let len = self.words.len().min(other.len());
        for (dst, &src) in self.words[..len].iter_mut().zip(&other[..len]) {
            *dst |= src;
        }
    }

    /// Recomputes the level-1 summary bitset from `words`.
    #[inline]
    pub fn rebuild_summary(&mut self) {
        self.summary.fill(0);
        for (idx, &w) in self.words.iter().enumerate() {
            if w != 0 {
                self.summary[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
    }

    /// Tests whether `token_id` is set.
    #[inline]
    #[must_use]
    pub fn get(&self, token_id: u32) -> bool {
        let idx = token_id as usize;
        if idx >= self.vocab_size {
            return false;
        }
        (self.words[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Counts the total number of allowed tokens.
    #[inline]
    #[must_use]
    pub fn count_ones(&self) -> u32 {
        self.words.iter().map(|w| w.count_ones()).sum()
    }

    /// Masks off any padding bits beyond `vocab_size`.
    #[inline]
    pub fn mask_tail(&mut self) {
        let rem = self.vocab_size & 63;
        if rem != 0
            && let Some(last) = self.words.last_mut()
        {
            *last &= (1u64 << rem) - 1;
        }
    }

    /// Copies bits into a packed `i32` output slice matching XGrammar / vLLM / SGLang ABI.
    ///
    /// Returns the number of `i32` words written (`ceil(vocab_size / 32)`).
    #[inline]
    pub fn write_packed_i32(&self, out: &mut [i32]) -> usize {
        let needed = self.packed_i32_len();
        assert!(
            out.len() >= needed,
            "bitmask buffer too small: need {needed} i32 words, got {}",
            out.len()
        );
        let mut out_idx = 0usize;
        for &w in &self.words {
            out[out_idx] = (w & 0xffff_ffff) as u32 as i32;
            out_idx += 1;
            if out_idx < needed {
                out[out_idx] = (w >> 32) as u32 as i32;
                out_idx += 1;
            }
        }
        needed
    }

    /// Reads bits from a packed `i32` slice into a `VocabBitset`.
    #[must_use]
    pub fn from_packed_i32(vocab_size: usize, packed: &[i32]) -> Self {
        let mut bs = Self::new(vocab_size);
        let needed = bs.packed_i32_len();
        assert!(packed.len() >= needed, "packed slice shorter than required");
        for (i, word) in bs.words.iter_mut().enumerate() {
            let lo = u64::from(packed[i * 2] as u32);
            let hi = if i * 2 + 1 < needed {
                u64::from(packed[i * 2 + 1] as u32) << 32
            } else {
                0
            };
            *word = lo | hi;
        }
        bs.mask_tail();
        bs.rebuild_summary();
        bs
    }

    /// Invokes `f(token_id)` for every set token ID in ascending order.
    pub fn for_each_set(&self, mut f: impl FnMut(u32)) {
        for (s_idx, &s_word) in self.summary.iter().enumerate() {
            let mut sm = s_word;
            let w_base = s_idx * 64;
            while sm != 0 {
                let s_bit = sm.trailing_zeros() as usize;
                let w_idx = w_base + s_bit;
                let mut w = self.words[w_idx];
                let t_base = (w_idx as u32) * 64;
                while w != 0 {
                    let bit = w.trailing_zeros();
                    f(t_base + bit);
                    w &= w - 1;
                }
                sm &= sm - 1;
            }
        }
    }
}

/// Directly writes a raw `u64` word slice into packed `i32` output words.
#[inline]
pub fn copy_words_to_packed_i32(vocab_size: usize, words: &[u64], out: &mut [i32]) -> usize {
    let needed = vocab_size.div_ceil(32);
    assert!(out.len() >= needed, "bitmask buffer too small");
    let mut out_idx = 0usize;
    for &w in words {
        out[out_idx] = (w & 0xffff_ffff) as u32 as i32;
        out_idx += 1;
        if out_idx < needed {
            out[out_idx] = (w >> 32) as u32 as i32;
            out_idx += 1;
        }
    }
    needed
}

/// Tests whether `token_id` is allowed in a packed `i32` bitmask buffer.
#[inline]
#[must_use]
pub fn packed_i32_get(packed: &[i32], token_id: u32) -> bool {
    let w = (token_id >> 5) as usize;
    let b = token_id & 31;
    ((packed[w] as u32) & (1u32 << b)) != 0
}
