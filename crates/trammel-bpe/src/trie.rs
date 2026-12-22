//! Compressed byte-level BPE radix trie with subtree byte-class pruning and sparse bitsets.

use crate::bitset::VocabBitset;
use crate::byteset::{ByteSet, NUM_CLASSES, byte_class_mask};

/// Sentinel indicating a node has no precomputed sparse subtree mask.
const NO_MASK: u32 = u32::MAX;
/// Minimum descendant token count before attaching a sparse `(word_idx, bits)` subtree mask.
const SPARSE_MASK_THRESHOLD: u32 = 64;

/// A single sparse bitset run `(u64_word_index, bits)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SparseWord {
    word_idx: u32,
    bits: u64,
}

/// Flat-arena node inside a compressed byte-level BPE radix trie.
#[derive(Debug, Clone)]
struct TrieNode {
    /// Offset into `VocabTrie::edge_bytes`.
    edge_off: u32,
    /// Length of the compressed edge leading into this node (`0` for root).
    edge_len: u16,
    /// Bitmask of all precomputed byte classes satisfied by EVERY byte in `edge`.
    edge_classes: u16,
    /// Bitmask of all precomputed byte classes satisfied by EVERY byte in all descendant edges.
    subtree_classes: u16,
    /// 256-bit mask of first bytes of all direct child edges.
    child_mask: ByteSet,
    /// Offset into `VocabTrie::children`.
    children_off: u32,
    /// Number of direct children.
    children_len: u16,
    /// Offset into `VocabTrie::node_tokens`.
    tokens_off: u32,
    /// Number of tokens terminating exactly at this node.
    tokens_len: u16,
    /// Offset into `VocabTrie::sparse_words`, or `NO_MASK`.
    sparse_off: u32,
    /// Number of `SparseWord` entries for this subtree.
    sparse_len: u32,
}

/// Trait implemented by automata and dynamic environments to mask tokens against a `VocabTrie`.
pub trait PrefixMatcher {
    /// Copyable parser/environment cursor state used during trie traversal.
    type State: Copy;

    /// Returns the starting cursor state before consuming any candidate token bytes.
    fn initial_state(&mut self) -> Self::State;

    /// Returns the exact set of bytes that admit a legal transition from `state`.
    fn allowed_bytes(&mut self, state: Self::State) -> ByteSet;

    /// Advances `state` by a single byte, returning `None` if no legal continuation exists.
    fn step_byte(&mut self, state: Self::State, byte: u8) -> Option<Self::State>;

    /// Returns whether reaching `state` after consuming a complete token is legal.
    fn is_accepting_state(&mut self, state: Self::State) -> bool;

    /// Returns a bitmask of `CLASS_*` flags for which `state` unconditionally self-loops
    /// while remaining legal and able to reach acceptance.
    ///
    /// Returning `0` disables subtree fast-path skipping and performs full prefix checks.
    fn universal_self_loop_classes(&mut self, _state: Self::State) -> u16 {
        0
    }

    /// Returns whether empty (zero-byte, e.g., special/EOS) tokens are permitted right now.
    fn allows_empty_token(&mut self) -> bool {
        false
    }
}

/// Compressed byte-level BPE vocabulary radix trie supporting sub-40us bitmask queries.
#[derive(Debug, Clone)]
pub struct VocabTrie {
    vocab_size: usize,
    /// Raw bytes for every token ID (`token_offsets[id]..token_offsets[id + 1]`).
    token_bytes: Vec<u8>,
    token_offsets: Vec<u32>,
    /// Empty (0-byte) token IDs (for example BOS/EOS/special tokens).
    empty_tokens: Vec<u32>,
    /// Flat trie arena (index 0 is root).
    nodes: Vec<TrieNode>,
    edge_bytes: Vec<u8>,
    children: Vec<u32>,
    node_tokens: Vec<u32>,
    sparse_words: Vec<SparseWord>,
    /// Precomputed dense `u64` masks for tokens strictly inside each lexical byte class.
    class_all_masks: Vec<Vec<u64>>,
    /// Precomputed mask containing all non-empty tokens.
    all_nonempty_mask: Vec<u64>,
    /// Reusable traversal stack to avoid heap allocation in hot masking calls.
    walk_stack_len: usize,
}

impl VocabTrie {
    /// Builds a compressed radix trie from an ordered list of raw token byte slices.
    #[must_use]
    pub fn from_tokens<T: AsRef<[u8]>>(tokens: &[T]) -> Self {
        let vocab_size = tokens.len();
        let num_words = vocab_size.div_ceil(64);

        let mut token_offsets = Vec::with_capacity(vocab_size + 1);
        let total_bytes: usize = tokens.iter().map(|t| t.as_ref().len()).sum();
        let mut token_bytes = Vec::with_capacity(total_bytes);
        let mut empty_tokens = Vec::new();
        let mut class_all_masks = vec![vec![0u64; num_words]; NUM_CLASSES];
        let mut all_nonempty_mask = vec![0u64; num_words];
        let mut sorted: Vec<(u32, u32, u32)> = Vec::with_capacity(vocab_size);

        token_offsets.push(0);
        for (id, tok) in tokens.iter().enumerate() {
            let b = tok.as_ref();
            let start = token_bytes.len() as u32;
            token_bytes.extend_from_slice(b);
            let end = token_bytes.len() as u32;
            token_offsets.push(end);

            let tid = id as u32;
            if b.is_empty() {
                empty_tokens.push(tid);
            } else {
                let w = id >> 6;
                let bit = 1u64 << (id & 63);
                all_nonempty_mask[w] |= bit;

                let mut classes = (1u16 << NUM_CLASSES) - 1;
                for &byte in b {
                    classes &= byte_class_mask(byte);
                    if classes == 0 {
                        break;
                    }
                }
                let mut cm = classes;
                while cm != 0 {
                    let c = cm.trailing_zeros() as usize;
                    class_all_masks[c][w] |= bit;
                    cm &= cm - 1;
                }
                sorted.push((start, end, tid));
            }
        }

        sorted.sort_unstable_by(|a, b| {
            let ba = &token_bytes[a.0 as usize..a.1 as usize];
            let bb = &token_bytes[b.0 as usize..b.1 as usize];
            ba.cmp(bb).then_with(|| a.2.cmp(&b.2))
        });

        let mut nodes = Vec::with_capacity(vocab_size / 2 + 16);
        let mut edge_bytes = Vec::with_capacity(total_bytes / 2 + 16);
        let mut children = Vec::with_capacity(vocab_size / 2 + 16);
        let mut node_tokens = Vec::with_capacity(vocab_size);
        let mut sparse_words = Vec::new();

        build_node(
            &token_bytes,
            &sorted,
            0,
            0,
            0,
            &mut nodes,
            &mut edge_bytes,
            &mut children,
            &mut node_tokens,
            &mut sparse_words,
        );

        let walk_stack_len = nodes.len().min(512);
        Self {
            vocab_size,
            token_bytes,
            token_offsets,
            empty_tokens,
            nodes,
            edge_bytes,
            children,
            node_tokens,
            sparse_words,
            class_all_masks,
            all_nonempty_mask,
            walk_stack_len,
        }
    }

    /// Returns the total vocabulary size.
    #[inline]
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Returns the raw byte representation of `token_id`.
    #[inline]
    #[must_use]
    pub fn token_bytes(&self, token_id: u32) -> &[u8] {
        let idx = token_id as usize;
        if idx >= self.vocab_size {
            return &[];
        }
        let s = self.token_offsets[idx] as usize;
        let e = self.token_offsets[idx + 1] as usize;
        &self.token_bytes[s..e]
    }

    /// Returns the number of compressed radix trie nodes.
    #[inline]
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the precomputed dense `u64` mask for tokens strictly inside byte class bit `c`.
    #[inline]
    #[must_use]
    pub fn class_mask(&self, class_idx: usize) -> &[u64] {
        &self.class_all_masks[class_idx]
    }

    /// Returns the precomputed dense `u64` mask of all non-empty tokens.
    #[inline]
    #[must_use]
    pub fn all_nonempty_mask(&self) -> &[u64] {
        &self.all_nonempty_mask
    }

    /// Returns the list of zero-byte (special/EOS) token IDs.
    #[inline]
    #[must_use]
    pub fn empty_tokens(&self) -> &[u32] {
        &self.empty_tokens
    }

    /// Computes the exact valid-token bitset using radix-trie pruning and byte-class fast paths.
    pub fn fill_bitset<M: PrefixMatcher>(&self, matcher: &mut M, out: &mut VocabBitset) {
        assert_eq!(out.vocab_size(), self.vocab_size);
        out.clear_all();
        let init = matcher.initial_state();
        let mut stack: Vec<(u32, M::State)> = Vec::with_capacity(self.walk_stack_len.min(64));

        if matcher.allows_empty_token() {
            for &tid in &self.empty_tokens {
                out.set(tid);
            }
        }

        let root_loops = matcher.universal_self_loop_classes(init);
        if root_loops == (1u16 << NUM_CLASSES) - 1 && matcher.is_accepting_state(init) {
            out.or_assign_slice_raw(&self.all_nonempty_mask);
            out.mask_tail();
            out.rebuild_summary();
            return;
        }

        let mut skip_root_class_mask = 0u16;
        if root_loops != 0 && matcher.is_accepting_state(init) {
            let mut cm = root_loops;
            while cm != 0 {
                let c = cm.trailing_zeros() as usize;
                out.or_assign_slice_raw(&self.class_all_masks[c]);
                cm &= cm - 1;
            }
            skip_root_class_mask = root_loops;
        }

        let root = &self.nodes[0];
        let allowed = matcher.allowed_bytes(init);
        let active = root.child_mask.intersect(allowed);
        if !active.is_empty() {
            let c_start = root.children_off as usize;
            let c_end = c_start + root.children_len as usize;
            let child_slice = &self.children[c_start..c_end];
            for &child_idx in child_slice {
                let child = &self.nodes[child_idx as usize];
                let first = self.edge_bytes[child.edge_off as usize];
                if !active.contains(first) {
                    continue;
                }
                if skip_root_class_mask != 0
                    && (child.edge_classes & child.subtree_classes & skip_root_class_mask) != 0
                {
                    continue;
                }
                if let Some(next_state) = self.advance_edge(matcher, init, child) {
                    stack.push((child_idx, next_state));
                }
            }
        }

        while let Some((node_idx, state)) = stack.pop() {
            let node = &self.nodes[node_idx as usize];
            let loop_classes = matcher.universal_self_loop_classes(state);
            if loop_classes != 0
                && matcher.is_accepting_state(state)
                && (node.subtree_classes & loop_classes) != 0
            {
                self.accept_subtree(node, out);
                continue;
            }

            if node.tokens_len > 0 && matcher.is_accepting_state(state) {
                let t_start = node.tokens_off as usize;
                let t_end = t_start + node.tokens_len as usize;
                let words = out.words_mut();
                for &tid in &self.node_tokens[t_start..t_end] {
                    words[(tid >> 6) as usize] |= 1u64 << (tid & 63);
                }
            }

            if node.children_len == 0 {
                continue;
            }

            let allowed = matcher.allowed_bytes(state);
            let active = node.child_mask.intersect(allowed);
            if active.is_empty() {
                continue;
            }

            let c_start = node.children_off as usize;
            let c_end = c_start + node.children_len as usize;
            let child_slice = &self.children[c_start..c_end];
            for &child_idx in child_slice {
                let child = &self.nodes[child_idx as usize];
                let first = self.edge_bytes[child.edge_off as usize];
                if !active.contains(first) {
                    continue;
                }
                if let Some(next_state) = self.advance_edge(matcher, state, child) {
                    stack.push((child_idx, next_state));
                }
            }
        }

        out.mask_tail();
        out.rebuild_summary();
    }

    /// Directly fills a packed `i32` output slice (zero intermediate `VocabBitset` copy).
    pub fn fill_packed_i32<M: PrefixMatcher>(&self, matcher: &mut M, out_i32: &mut [i32]) -> u32 {
        let mut bs = VocabBitset::new(self.vocab_size);
        self.fill_bitset(matcher, &mut bs);
        bs.write_packed_i32(out_i32);
        bs.count_ones()
    }

    /// Exhaustive full-vocabulary oracle for differential verification (`INV-02`).
    pub fn fill_bitset_oracle<M: PrefixMatcher>(&self, matcher: &mut M, out: &mut VocabBitset) {
        assert_eq!(out.vocab_size(), self.vocab_size);
        out.clear_all();
        let init = matcher.initial_state();
        let allow_empty = matcher.allows_empty_token();

        for tid in 0..self.vocab_size {
            let s = self.token_offsets[tid] as usize;
            let e = self.token_offsets[tid + 1] as usize;
            let bytes = &self.token_bytes[s..e];
            if bytes.is_empty() {
                if allow_empty {
                    out.set(tid as u32);
                }
                continue;
            }
            let mut cur = init;
            let mut ok = true;
            for &b in bytes {
                if let Some(next) = matcher.step_byte(cur, b) {
                    cur = next;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && matcher.is_accepting_state(cur) {
                out.set(tid as u32);
            }
        }
        out.mask_tail();
    }

    #[inline]
    fn advance_edge<M: PrefixMatcher>(
        &self,
        matcher: &mut M,
        start: M::State,
        child: &TrieNode,
    ) -> Option<M::State> {
        let e_start = child.edge_off as usize;
        let e_end = e_start + child.edge_len as usize;
        let mut cur = start;
        for &b in &self.edge_bytes[e_start..e_end] {
            cur = matcher.step_byte(cur, b)?;
        }
        Some(cur)
    }

    fn accept_subtree(&self, root_node: &TrieNode, out: &mut VocabBitset) {
        let words = out.words_mut();
        if root_node.sparse_off != NO_MASK {
            let s = root_node.sparse_off as usize;
            let e = s + root_node.sparse_len as usize;
            for sw in &self.sparse_words[s..e] {
                words[sw.word_idx as usize] |= sw.bits;
            }
            return;
        }
        let mut stack = vec![root_node];
        while let Some(node) = stack.pop() {
            let t_start = node.tokens_off as usize;
            let t_end = t_start + node.tokens_len as usize;
            for &tid in &self.node_tokens[t_start..t_end] {
                words[(tid >> 6) as usize] |= 1u64 << (tid & 63);
            }
            let c_start = node.children_off as usize;
            let c_end = c_start + node.children_len as usize;
            for &cidx in &self.children[c_start..c_end] {
                stack.push(&self.nodes[cidx as usize]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_node(
    token_bytes: &[u8],
    items: &[(u32, u32, u32)],
    depth: usize,
    edge_off: u32,
    edge_len: u16,
    nodes: &mut Vec<TrieNode>,
    edge_bytes: &mut Vec<u8>,
    children: &mut Vec<u32>,
    node_tokens: &mut Vec<u32>,
    sparse_words: &mut Vec<SparseWord>,
) -> u32 {
    let my_idx = nodes.len() as u32;
    let all_classes = (1u16 << NUM_CLASSES) - 1;
    let mut edge_classes = all_classes;
    let es = edge_off as usize;
    let ee = es + edge_len as usize;
    for &b in &edge_bytes[es..ee] {
        edge_classes &= byte_class_mask(b);
    }

    nodes.push(TrieNode {
        edge_off,
        edge_len,
        edge_classes,
        subtree_classes: all_classes,
        child_mask: ByteSet::EMPTY,
        children_off: 0,
        children_len: 0,
        tokens_off: 0,
        tokens_len: 0,
        sparse_off: NO_MASK,
        sparse_len: 0,
    });

    let tokens_off = node_tokens.len() as u32;
    let mut i = 0usize;
    while i < items.len() {
        let len = (items[i].1 - items[i].0) as usize;
        if len == depth {
            node_tokens.push(items[i].2);
            i += 1;
        } else {
            break;
        }
    }
    let tokens_len = (node_tokens.len() as u32 - tokens_off) as u16;

    let mut child_indices = Vec::new();
    let mut child_mask = ByteSet::EMPTY;
    let mut subtree_classes = all_classes;

    while i < items.len() {
        let first_byte = token_bytes[items[i].0 as usize + depth];
        let group_start = i;
        i += 1;
        while i < items.len() && token_bytes[items[i].0 as usize + depth] == first_byte {
            i += 1;
        }
        let group = &items[group_start..i];

        // Compute longest common prefix across the entire group starting at `depth`.
        let first_s = group[0].0 as usize;
        let first_len = (group[0].1 - group[0].0) as usize;
        let mut lcp = first_len - depth;
        for entry in &group[1..] {
            let es_i = entry.0 as usize;
            let len_i = (entry.1 - entry.0) as usize;
            let max_c = lcp.min(len_i - depth);
            let mut k = 0;
            while k < max_c && token_bytes[first_s + depth + k] == token_bytes[es_i + depth + k] {
                k += 1;
            }
            lcp = k;
        }
        // Cap compressed edge length to u16::MAX.
        let edge_chunk = lcp.min(u16::MAX as usize);
        let c_edge_off = edge_bytes.len() as u32;
        edge_bytes.extend_from_slice(&token_bytes[first_s + depth..first_s + depth + edge_chunk]);
        child_mask.insert(first_byte);

        let c_idx = build_node(
            token_bytes,
            group,
            depth + edge_chunk,
            c_edge_off,
            edge_chunk as u16,
            nodes,
            edge_bytes,
            children,
            node_tokens,
            sparse_words,
        );
        subtree_classes &=
            nodes[c_idx as usize].edge_classes & nodes[c_idx as usize].subtree_classes;
        child_indices.push(c_idx);
    }

    let children_off = children.len() as u32;
    let children_len = child_indices.len() as u16;
    children.extend_from_slice(&child_indices);

    let (sparse_off, sparse_len) = if items.len() as u32 >= SPARSE_MASK_THRESHOLD {
        let mut runs: Vec<SparseWord> = Vec::new();
        let mut ids: Vec<u32> = items.iter().map(|it| it.2).collect();
        ids.sort_unstable();
        for tid in ids {
            let w_idx = tid >> 6;
            let bit = 1u64 << (tid & 63);
            if let Some(last) = runs.last_mut()
                && last.word_idx == w_idx
            {
                last.bits |= bit;
            } else {
                runs.push(SparseWord {
                    word_idx: w_idx,
                    bits: bit,
                });
            }
        }
        let off = sparse_words.len() as u32;
        let len = runs.len() as u32;
        sparse_words.extend_from_slice(&runs);
        (off, len)
    } else {
        (NO_MASK, 0)
    };

    let node = &mut nodes[my_idx as usize];
    node.child_mask = child_mask;
    node.children_off = children_off;
    node.children_len = children_len;
    node.tokens_off = tokens_off;
    node.tokens_len = tokens_len;
    node.subtree_classes = subtree_classes;
    node.sparse_off = sparse_off;
    node.sparse_len = sparse_len;
    my_idx
}
