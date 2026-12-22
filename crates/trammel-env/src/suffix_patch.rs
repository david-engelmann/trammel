//! Linear-time Suffix Automaton and `SuffixAutomatonFileEnv` (`INV-03`).

use trammel_bpe::ByteSet;

use crate::trail::{BranchId, TrailArena};

/// Boundary semantics governing when a `SEARCH` block may terminate and jump forward.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchBoundaryMode {
    /// Whole-line `SEARCH` hunk: matches start at a line boundary and once `endpos`
    /// cardinality reaches 1, bytes through the end of the current line (including `\n`)
    /// are deterministically forced.
    WholeLineSearch,
    /// Exact anchored span extending to EOF: once `endpos` cardinality reaches 1, all
    /// remaining bytes to the end of the file are emitted in a single jump-forward.
    ExactAnchoredToEnd,
    /// Arbitrary substring match without forced line boundaries (tracks `endpos` only).
    AnySubstring,
}

#[derive(Debug, Clone)]
struct SamState {
    len: u32,
    link: i32,
    /// Number of end positions in the `endpos` equivalence class.
    endpos_count: u32,
    /// 1-based end offset of the first occurrence in the indexed buffer.
    first_endpos: u32,
    /// Compact outgoing edge list sorted by byte value.
    edges: Vec<(u8, u32)>,
    /// 256-bit mask matching `edges` for fast intersection with the BPE radix trie.
    edge_mask: ByteSet,
}

impl SamState {
    fn new(len: u32, link: i32) -> Self {
        Self {
            len,
            link,
            endpos_count: 0,
            first_endpos: 0,
            edges: Vec::new(),
            edge_mask: ByteSet::EMPTY,
        }
    }

    #[inline]
    fn get_edge(&self, byte: u8) -> Option<u32> {
        if !self.edge_mask.contains(byte) {
            return None;
        }
        for &(b, target) in &self.edges {
            if b == byte {
                return Some(target);
            }
        }
        None
    }

    #[inline]
    fn set_edge(&mut self, byte: u8, target: u32) {
        if self.edge_mask.contains(byte) {
            for entry in &mut self.edges {
                if entry.0 == byte {
                    entry.1 = target;
                    return;
                }
            }
        }
        self.edge_mask.insert(byte);
        self.edges.push((byte, target));
    }
}

/// Linear-time Blumer et al. (1985) Suffix Automaton over raw byte buffers.
///
/// Guarantees at most `2|T| - 1` states and `3|T| - 4` transitions for `|T| >= 2`.
#[derive(Debug, Clone)]
pub struct SuffixAutomaton {
    text: Vec<u8>,
    states: Vec<SamState>,
    /// Precomputed next newline (inclusive) or EOF index for each byte position `0..=text.len()`.
    next_line_end: Vec<usize>,
    /// Offset where actual file bytes begin inside `text` (1 if prefixed with virtual `\n`).
    content_offset: usize,
}

impl SuffixAutomaton {
    /// Builds a Suffix Automaton indexing `content`.
    ///
    /// When `prepend_line_sentinel` is true, a virtual `\n` is prepended so whole-line
    /// matches can uniformly require starting at the sentinel state transition `b'\n'`.
    #[must_use]
    pub fn build(content: &[u8], prepend_line_sentinel: bool) -> Self {
        let content_offset = usize::from(prepend_line_sentinel);
        let mut text = Vec::with_capacity(content.len() + content_offset);
        if prepend_line_sentinel {
            text.push(b'\n');
        }
        text.extend_from_slice(content);

        let max_states = (text.len() * 2).max(2) + 1;
        let mut states = Vec::with_capacity(max_states);
        let mut is_clone = Vec::with_capacity(max_states);

        states.push(SamState::new(0, -1));
        is_clone.push(false);
        let mut last = 0usize;

        for (i, &ch) in text.iter().enumerate() {
            let cur = states.len();
            let mut cur_state = SamState::new(states[last].len + 1, 0);
            cur_state.endpos_count = 1;
            cur_state.first_endpos = (i + 1) as u32;
            states.push(cur_state);
            is_clone.push(false);

            let mut p = last as i32;
            while p != -1 && states[p as usize].get_edge(ch).is_none() {
                states[p as usize].set_edge(ch, cur as u32);
                p = states[p as usize].link;
            }

            if p == -1 {
                states[cur].link = 0;
            } else {
                let q = states[p as usize].get_edge(ch).expect("edge checked above") as usize;
                if states[p as usize].len + 1 == states[q].len {
                    states[cur].link = q as i32;
                } else {
                    let clone_idx = states.len();
                    let mut cloned = SamState::new(states[p as usize].len + 1, states[q].link);
                    cloned.edges = states[q].edges.clone();
                    cloned.edge_mask = states[q].edge_mask;
                    cloned.endpos_count = 0;
                    cloned.first_endpos = states[q].first_endpos;
                    states.push(cloned);
                    is_clone.push(true);

                    let mut pp = p;
                    while pp != -1 && states[pp as usize].get_edge(ch) == Some(q as u32) {
                        states[pp as usize].set_edge(ch, clone_idx as u32);
                        pp = states[pp as usize].link;
                    }
                    states[q].link = clone_idx as i32;
                    states[cur].link = clone_idx as i32;
                }
            }
            last = cur;
        }

        // Accumulate exact `endpos` cardinalities in reverse topological order (by state `len`).
        let max_len = text.len();
        let mut counts = vec![0usize; max_len + 1];
        for st in &states {
            counts[st.len as usize] += 1;
        }
        for i in 1..counts.len() {
            counts[i] += counts[i - 1];
        }
        let mut order = vec![0u32; states.len()];
        for (idx, st) in states.iter().enumerate() {
            let l = st.len as usize;
            counts[l] -= 1;
            order[counts[l]] = idx as u32;
        }
        for &s_idx in order.iter().rev() {
            let link = states[s_idx as usize].link;
            if link > 0 {
                let add = states[s_idx as usize].endpos_count;
                let fp = states[s_idx as usize].first_endpos;
                let parent = &mut states[link as usize];
                parent.endpos_count += add;
                if parent.first_endpos == 0 || (fp != 0 && fp < parent.first_endpos) {
                    parent.first_endpos = fp;
                }
            }
        }

        // Sort outgoing edges for deterministic iteration.
        for st in &mut states {
            st.edges.sort_unstable_by_key(|e| e.0);
        }

        // Precompute next line-end (index immediately after `\n`, or `text.len()`).
        let mut next_line_end = vec![text.len(); text.len() + 1];
        let mut cur_end = text.len();
        for idx in (0..text.len()).rev() {
            if text[idx] == b'\n' {
                cur_end = idx + 1;
            }
            next_line_end[idx] = cur_end;
        }
        next_line_end[text.len()] = text.len();

        let _ = is_clone;
        Self {
            text,
            states,
            next_line_end,
            content_offset,
        }
    }

    /// Returns the number of automaton states.
    #[inline]
    #[must_use]
    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    /// Returns the total number of transition edges across all states.
    #[must_use]
    pub fn transition_count(&self) -> usize {
        self.states.iter().map(|s| s.edges.len()).sum()
    }

    /// Returns the indexed file content (without any prepended line sentinel).
    #[inline]
    #[must_use]
    pub fn content(&self) -> &[u8] {
        &self.text[self.content_offset..]
    }

    /// Returns the initial root state index (`0`).
    #[inline]
    #[must_use]
    pub fn root_state(&self) -> u32 {
        0
    }

    /// Transitions from `state` on `byte`, returning `None` if no substring extends by `byte`.
    #[inline]
    #[must_use]
    pub fn step(&self, state: u32, byte: u8) -> Option<u32> {
        self.states.get(state as usize)?.get_edge(byte)
    }

    /// Returns the exact bitset of valid outgoing bytes from `state`.
    #[inline]
    #[must_use]
    pub fn allowed_bytes(&self, state: u32) -> ByteSet {
        self.states
            .get(state as usize)
            .map_or(ByteSet::EMPTY, |s| s.edge_mask)
    }

    /// Returns the `endpos` cardinality of `state` (`0` for root).
    #[inline]
    #[must_use]
    pub fn endpos_count(&self, state: u32) -> u32 {
        self.states
            .get(state as usize)
            .map_or(0, |s| s.endpos_count)
    }

    /// Returns the 0-based byte end offset inside the original file content if unique.
    #[inline]
    #[must_use]
    pub fn unique_endpos_offset(&self, state: u32) -> Option<usize> {
        let st = self.states.get(state as usize)?;
        if st.endpos_count != 1 {
            return None;
        }
        let end = st.first_endpos as usize;
        end.checked_sub(self.content_offset)
    }

    /// Returns true if a query ending in `state` of length `matched_len` ends on a line boundary
    /// or EOF inside the indexed buffer.
    #[inline]
    #[must_use]
    pub fn at_line_boundary(&self, state: u32) -> bool {
        let Some(st) = self.states.get(state as usize) else {
            return false;
        };
        if st.endpos_count == 0 {
            return false;
        }
        let end = st.first_endpos as usize;
        end == self.text.len() || (end > 0 && self.text[end - 1] == b'\n')
    }

    /// Computes the deterministic multi-token jump-forward byte slice once `endpos` cardinality is 1.
    #[must_use]
    pub fn jump_forward_bytes(
        &self,
        state: u32,
        matched_len: usize,
        mode: PatchBoundaryMode,
    ) -> Option<&[u8]> {
        if matched_len == 0 || mode == PatchBoundaryMode::AnySubstring {
            return None;
        }
        let st = self.states.get(state as usize)?;
        if st.endpos_count != 1 {
            return None;
        }
        let end = st.first_endpos as usize;
        if end >= self.text.len() {
            return None;
        }
        match mode {
            PatchBoundaryMode::WholeLineSearch => {
                // If already right after a newline, the caller may legally emit the hunk terminator.
                if end > self.content_offset && self.text[end - 1] == b'\n' {
                    return None;
                }
                let line_end = self.next_line_end[end];
                if line_end > end {
                    Some(&self.text[end..line_end])
                } else {
                    None
                }
            }
            PatchBoundaryMode::ExactAnchoredToEnd => Some(&self.text[end..self.text.len()]),
            PatchBoundaryMode::AnySubstring => None,
        }
    }

    /// Returns true if the given byte sequence appears in the indexed file (respecting sentinel).
    #[must_use]
    pub fn contains_bytes(&self, query: &[u8], whole_line_start: bool) -> bool {
        let mut s = 0u32;
        if whole_line_start {
            match self.step(s, b'\n') {
                Some(ns) => s = ns,
                None => return false,
            }
        }
        for &b in query {
            match self.step(s, b) {
                Some(ns) => s = ns,
                None => return false,
            }
        }
        true
    }
}

/// Active phase of a `SuffixAutomatonFileEnv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchPhase {
    /// Outside any `SEARCH`/`REPLACE` hunk.
    Idle,
    /// Actively matching `SEARCH` hunk bytes inside the target file's Suffix Automaton.
    InSearch,
    /// Actively emitting `REPLACE` hunk bytes.
    InReplace,
}

#[derive(Debug, Clone, Copy)]
struct PatchState {
    phase: PatchPhase,
    active_file: usize,
    sam_state: u32,
    matched_len: u32,
    mode: PatchBoundaryMode,
}

#[derive(Debug, Clone, Copy)]
enum PatchOp {
    Transition { prev: PatchState, next: PatchState },
}

/// Undo-trail-backed multi-file Suffix Automaton patch environment.
#[derive(Debug, Clone)]
pub struct SuffixAutomatonFileEnv {
    files: Vec<(String, SuffixAutomaton)>,
    state: PatchState,
    trail: TrailArena<PatchOp>,
    /// Tracks whether the active `SEARCH` hunk has committed at least one byte.
    line_sentinel_active: bool,
}

impl SuffixAutomatonFileEnv {
    /// Creates a new `SuffixAutomatonFileEnv` indexing the supplied `(path, content)` pairs.
    #[must_use]
    pub fn new(files: &[(String, String)], mode: PatchBoundaryMode) -> Self {
        let use_sentinel = mode == PatchBoundaryMode::WholeLineSearch;
        let built: Vec<(String, SuffixAutomaton)> = files
            .iter()
            .map(|(p, c)| {
                (
                    p.clone(),
                    SuffixAutomaton::build(c.as_bytes(), use_sentinel),
                )
            })
            .collect();
        let initial = PatchState {
            phase: PatchPhase::Idle,
            active_file: 0,
            sam_state: 0,
            matched_len: 0,
            mode,
        };
        let trail = TrailArena::with_capacity(
            4096,
            64,
            PatchOp::Transition {
                prev: initial,
                next: initial,
            },
        );
        Self {
            files: built,
            state: initial,
            trail,
            line_sentinel_active: use_sentinel,
        }
    }

    /// Returns the number of indexed workspace files.
    #[inline]
    #[must_use]
    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    /// Returns the Suffix Automaton for `file_idx`.
    #[inline]
    #[must_use]
    pub fn automaton(&self, file_idx: usize) -> Option<&SuffixAutomaton> {
        self.files.get(file_idx).map(|(_, sam)| sam)
    }

    /// Returns the file path for `file_idx`.
    #[inline]
    #[must_use]
    pub fn file_path(&self, file_idx: usize) -> Option<&str> {
        self.files.get(file_idx).map(|(p, _)| p.as_str())
    }

    /// Returns the active phase (`Idle`, `InSearch`, `InReplace`).
    #[inline]
    #[must_use]
    pub fn phase(&self) -> PatchPhase {
        self.state.phase
    }

    /// Returns the active SAM state index.
    #[inline]
    #[must_use]
    pub fn sam_state(&self) -> u32 {
        self.state.sam_state
    }

    /// Returns the number of matched `SEARCH` bytes so far.
    #[inline]
    #[must_use]
    pub fn matched_len(&self) -> usize {
        self.state.matched_len as usize
    }

    /// Returns the active boundary mode.
    #[inline]
    #[must_use]
    pub fn mode(&self) -> PatchBoundaryMode {
        self.state.mode
    }

    /// Returns the active `endpos` cardinality inside the active file's Suffix Automaton.
    #[must_use]
    pub fn endpos_count(&self) -> u32 {
        if self.state.phase != PatchPhase::InSearch {
            return 0;
        }
        self.files
            .get(self.state.active_file)
            .map_or(0, |(_, sam)| sam.endpos_count(self.state.sam_state))
    }

    /// Returns the unique 0-based byte end offset in the active file if `endpos` cardinality is 1.
    #[must_use]
    pub fn unique_endpos_offset(&self) -> Option<usize> {
        if self.state.phase != PatchPhase::InSearch {
            return None;
        }
        self.files
            .get(self.state.active_file)
            .and_then(|(_, sam)| sam.unique_endpos_offset(self.state.sam_state))
    }

    /// Enters `SEARCH` mode on `file_idx`, recording the previous state onto the undo trail.
    pub fn enter_search(&mut self, file_idx: usize, mode: PatchBoundaryMode) -> bool {
        if file_idx >= self.files.len() {
            return false;
        }
        let prev = self.state;
        let mut sam_state = 0u32;
        if self.line_sentinel_active && mode == PatchBoundaryMode::WholeLineSearch {
            sam_state = self.files[file_idx].1.step(0, b'\n').unwrap_or(0);
        }
        let next = PatchState {
            phase: PatchPhase::InSearch,
            active_file: file_idx,
            sam_state,
            matched_len: 0,
            mode,
        };
        self.trail.push(PatchOp::Transition { prev, next }, true);
        self.state = next;
        true
    }

    /// Advances the active `SEARCH` hunk by a single byte if present in the Suffix Automaton.
    pub fn advance_search_byte(&mut self, byte: u8, mark_step: bool) -> bool {
        if self.state.phase != PatchPhase::InSearch {
            return false;
        }
        let Some((_, sam)) = self.files.get(self.state.active_file) else {
            return false;
        };
        let Some(next) = sam.step(self.state.sam_state, byte) else {
            return false;
        };
        let prev = self.state;
        let next_state = PatchState {
            sam_state: next,
            matched_len: prev.matched_len + 1,
            ..prev
        };
        self.trail.push(
            PatchOp::Transition {
                prev,
                next: next_state,
            },
            mark_step,
        );
        self.state = next_state;
        true
    }

    /// Checks whether `byte` can legally extend the current `SEARCH` state without mutating state.
    #[inline]
    #[must_use]
    pub fn peek_search_byte(&self, sam_state: u32, byte: u8) -> Option<u32> {
        let (_, sam) = self.files.get(self.state.active_file)?;
        sam.step(sam_state, byte)
    }

    /// Returns the exact set of legal next bytes from `sam_state` inside the active file.
    #[inline]
    #[must_use]
    pub fn allowed_search_bytes(&self, sam_state: u32) -> ByteSet {
        self.files
            .get(self.state.active_file)
            .map_or(ByteSet::EMPTY, |(_, sam)| sam.allowed_bytes(sam_state))
    }

    /// Returns true if the current `SEARCH` state is legally closeable with `=======\n`.
    #[must_use]
    pub fn can_close_search(&self) -> bool {
        if self.state.phase != PatchPhase::InSearch || self.state.matched_len == 0 {
            return false;
        }
        let Some((_, sam)) = self.files.get(self.state.active_file) else {
            return false;
        };
        match self.state.mode {
            PatchBoundaryMode::WholeLineSearch => sam.at_line_boundary(self.state.sam_state),
            PatchBoundaryMode::ExactAnchoredToEnd => {
                sam.unique_endpos_offset(self.state.sam_state) == Some(sam.content().len())
            }
            PatchBoundaryMode::AnySubstring => true,
        }
    }

    /// Exits `SEARCH` mode back to `Idle`.
    pub fn exit_search(&mut self) {
        let prev = self.state;
        let next = PatchState {
            phase: PatchPhase::Idle,
            ..prev
        };
        self.trail.push(PatchOp::Transition { prev, next }, true);
        self.state = next;
    }

    /// Enters `REPLACE` mode on `file_idx`.
    pub fn enter_replace(&mut self, file_idx: usize) -> bool {
        if file_idx >= self.files.len() {
            return false;
        }
        let prev = self.state;
        let next = PatchState {
            phase: PatchPhase::InReplace,
            active_file: file_idx,
            ..prev
        };
        self.trail.push(PatchOp::Transition { prev, next }, true);
        self.state = next;
        true
    }

    /// Exits `REPLACE` mode back to `Idle`.
    pub fn exit_replace(&mut self) {
        let prev = self.state;
        let next = PatchState {
            phase: PatchPhase::Idle,
            ..prev
        };
        self.trail.push(PatchOp::Transition { prev, next }, true);
        self.state = next;
    }

    /// Emits deterministic multi-token jump-forward bytes once active `endpos` cardinality is 1.
    #[must_use]
    pub fn find_jump_forward_bytes(&self) -> Option<&[u8]> {
        if self.state.phase != PatchPhase::InSearch {
            return None;
        }
        let (_, sam) = self.files.get(self.state.active_file)?;
        sam.jump_forward_bytes(
            self.state.sam_state,
            self.state.matched_len as usize,
            self.state.mode,
        )
    }

    /// Forks the environment in `O(1)` using the undo trail.
    #[inline]
    pub fn fork(&mut self) -> BranchId {
        self.trail.fork()
    }

    /// Rolls back `steps` logical mutations in `O(1)` per mutation.
    pub fn rollback(&mut self, steps: usize) -> usize {
        let state = &mut self.state;
        self.trail.rollback_steps(steps, |op| match *op {
            PatchOp::Transition { prev, .. } => *state = prev,
        })
    }

    /// Switches speculative branch via the trail's LCA traversal.
    pub fn switch_branch(&mut self, branch: BranchId) -> bool {
        let state = &mut self.state;
        self.trail.switch_branch(branch, |op, is_redo| match *op {
            PatchOp::Transition { prev, next } => {
                *state = if is_redo { next } else { prev };
            }
        })
    }

    /// Returns a snapshot of the current patch cursor state for external branch replay.
    #[inline]
    #[must_use]
    pub fn snapshot(&self) -> (PatchPhase, usize, u32, u32, PatchBoundaryMode) {
        (
            self.state.phase,
            self.state.active_file,
            self.state.sam_state,
            self.state.matched_len,
            self.state.mode,
        )
    }

    /// Restores a previously captured patch cursor snapshot.
    #[inline]
    pub fn restore_snapshot(&mut self, snap: (PatchPhase, usize, u32, u32, PatchBoundaryMode)) {
        self.state = PatchState {
            phase: snap.0,
            active_file: snap.1,
            sam_state: snap.2,
            matched_len: snap.3,
            mode: snap.4,
        };
    }

    /// Resets the environment to its initial idle state.
    pub fn reset(&mut self) {
        self.trail.reset();
        self.state = PatchState {
            phase: PatchPhase::Idle,
            active_file: 0,
            sam_state: 0,
            matched_len: 0,
            mode: self.state.mode,
        };
    }
}
