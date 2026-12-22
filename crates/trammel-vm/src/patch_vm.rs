//! `PatchVm`: Suffix-Automaton `SEARCH`/`REPLACE` hunk constrained decoder (`INV-02`, `INV-03`, `INV-04`).

use trammel_bpe::{
    ByteSet, CLASS_PRINTABLE_NO_NL, CLASS_WHITESPACE, PrefixMatcher, VocabBitset, VocabTrie,
};
use trammel_env::{BranchId, PatchBoundaryMode, SuffixAutomatonFileEnv, TrailArena};

const SEARCH_OPEN: &[u8] = b"<<<<<<< SEARCH\n";
const SEARCH_CLOSE: &[u8] = b"=======\n";
const REPLACE_CLOSE: &[u8] = b">>>>>>> REPLACE\n";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    SearchOpen {
        pos: u8,
    },
    SearchBody {
        close_pos: u8,
        sam_state: u32,
        matched_len: u32,
    },
    ReplaceBody {
        close_pos: u8,
    },
    Done,
}

#[derive(Debug, Clone, Copy)]
enum TrailOp {
    Step { prev: Phase, next: Phase },
}

/// Constrained decoder enforcing exact byte-valid `SEARCH`/`REPLACE` code patches
/// via a linear-time Suffix Automaton with unique-`endpos` jump-forward.
#[derive(Debug, Clone)]
pub struct PatchVm {
    env: SuffixAutomatonFileEnv,
    file_idx: usize,
    phase: Phase,
    trail: TrailArena<TrailOp>,
    mode: PatchBoundaryMode,
}

impl PatchVm {
    /// Creates a `PatchVm` targeting `file_idx` inside the indexed workspace files.
    #[must_use]
    pub fn new(files: &[(String, String)], file_idx: usize, mode: PatchBoundaryMode) -> Self {
        let mut env = SuffixAutomatonFileEnv::new(files, mode);
        env.enter_search(file_idx, mode);
        let init = Phase::SearchOpen { pos: 0 };
        let trail = TrailArena::with_capacity(
            8192,
            64,
            TrailOp::Step {
                prev: init,
                next: init,
            },
        );
        Self {
            env,
            file_idx,
            phase: init,
            trail,
            mode,
        }
    }

    /// Returns the underlying `SuffixAutomatonFileEnv`.
    #[inline]
    #[must_use]
    pub fn env(&self) -> &SuffixAutomatonFileEnv {
        &self.env
    }

    /// Returns true once `>>>>>>> REPLACE\n` has been accepted.
    #[inline]
    #[must_use]
    pub fn is_terminated(&self) -> bool {
        self.phase == Phase::Done
    }

    /// Returns active `endpos` cardinality inside `SEARCH` mode (`0` outside `SEARCH`).
    #[must_use]
    pub fn endpos_count(&self) -> u32 {
        match self.phase {
            Phase::SearchBody { sam_state, .. } => self
                .env
                .automaton(self.file_idx)
                .map_or(0, |sam| sam.endpos_count(sam_state)),
            _ => 0,
        }
    }

    /// Returns the unique 0-based byte end offset if `endpos` cardinality is 1.
    #[must_use]
    pub fn unique_endpos_offset(&self) -> Option<usize> {
        match self.phase {
            Phase::SearchBody { sam_state, .. } => self
                .env
                .automaton(self.file_idx)
                .and_then(|sam| sam.unique_endpos_offset(sam_state)),
            _ => None,
        }
    }

    /// Returns a human-readable phase label for diagnostics and the WASM debugger.
    #[must_use]
    pub fn phase_label(&self) -> &'static str {
        match self.phase {
            Phase::SearchOpen { .. } => "SEARCH_OPEN",
            Phase::SearchBody { close_pos: 0, .. } => "SEARCH_BODY",
            Phase::SearchBody { .. } => "SEARCH_CLOSING",
            Phase::ReplaceBody { close_pos: 0 } => "REPLACE_BODY",
            Phase::ReplaceBody { .. } => "REPLACE_CLOSING",
            Phase::Done => "DONE",
        }
    }

    /// Advances the VM by one byte, failing if the byte violates the active grammar/SAM.
    pub fn accept_byte(&mut self, byte: u8, mark_step: bool) -> bool {
        let Some(next) = self.step_phase(self.phase, byte) else {
            return false;
        };
        let prev = self.phase;
        self.trail.push(TrailOp::Step { prev, next }, mark_step);
        self.phase = next;
        true
    }

    /// Advances the VM by an entire token byte slice atomically (rolling back on error).
    pub fn accept_bytes(&mut self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return self.is_terminated();
        }
        let mut cur = self.phase;
        for &b in bytes {
            let Some(next) = self.step_phase(cur, b) else {
                return false;
            };
            cur = next;
        }
        let prev = self.phase;
        self.trail.push(TrailOp::Step { prev, next: cur }, true);
        self.phase = cur;
        true
    }

    /// Returns the deterministic jump-forward byte sequence if uniquely forced right now.
    #[must_use]
    pub fn find_jump_forward_bytes(&self) -> Option<Vec<u8>> {
        match self.phase {
            Phase::SearchOpen { pos } => Some(SEARCH_OPEN[pos as usize..].to_vec()),
            Phase::SearchBody {
                close_pos,
                sam_state,
                matched_len,
            } => {
                if close_pos > 0 {
                    return Some(SEARCH_CLOSE[close_pos as usize..].to_vec());
                }
                let sam = self.env.automaton(self.file_idx)?;
                sam.jump_forward_bytes(sam_state, matched_len as usize, self.mode)
                    .map(<[u8]>::to_vec)
            }
            Phase::ReplaceBody { close_pos } if close_pos > 0 => {
                Some(REPLACE_CLOSE[close_pos as usize..].to_vec())
            }
            _ => None,
        }
    }

    /// Fills `out` with the exact bitset of legally continuable vocabulary tokens.
    pub fn fill_bitset(&self, trie: &VocabTrie, out: &mut VocabBitset) {
        let mut matcher = PatchMatcher { vm: self };
        trie.fill_bitset(&mut matcher, out);
    }

    /// Fills `out` using the brute-force full-vocabulary oracle (for `INV-02` testing).
    pub fn fill_bitset_oracle(&self, trie: &VocabTrie, out: &mut VocabBitset) {
        let mut matcher = PatchMatcher { vm: self };
        trie.fill_bitset_oracle(&mut matcher, out);
    }

    /// Forks the VM cursor in `O(1)`.
    #[inline]
    pub fn fork(&mut self) -> BranchId {
        self.trail.fork()
    }

    /// Rolls back `steps` committed tokens/steps in `O(1)` per step.
    pub fn rollback(&mut self, steps: usize) -> usize {
        let phase = &mut self.phase;
        self.trail.rollback_steps(steps, |op| match *op {
            TrailOp::Step { prev, .. } => *phase = prev,
        })
    }

    /// Switches to a forked branch via LCA undo/redo traversal.
    pub fn switch_branch(&mut self, branch: BranchId) -> bool {
        let phase = &mut self.phase;
        self.trail.switch_branch(branch, |op, is_redo| match *op {
            TrailOp::Step { prev, next } => {
                *phase = if is_redo { next } else { prev };
            }
        })
    }

    /// Resets the VM back to the beginning of the patch hunk.
    pub fn reset(&mut self) {
        self.trail.reset();
        self.phase = Phase::SearchOpen { pos: 0 };
    }

    #[inline]
    fn can_close_search(&self, sam_state: u32, matched_len: u32) -> bool {
        if matched_len == 0 {
            return false;
        }
        let Some(sam) = self.env.automaton(self.file_idx) else {
            return false;
        };
        match self.mode {
            PatchBoundaryMode::WholeLineSearch => sam.at_line_boundary(sam_state),
            PatchBoundaryMode::ExactAnchoredToEnd => {
                sam.unique_endpos_offset(sam_state) == Some(sam.content().len())
            }
            PatchBoundaryMode::AnySubstring => true,
        }
    }

    #[inline]
    fn step_phase(&self, phase: Phase, byte: u8) -> Option<Phase> {
        match phase {
            Phase::SearchOpen { pos } => {
                if byte == SEARCH_OPEN[pos as usize] {
                    let next_pos = pos + 1;
                    if next_pos as usize == SEARCH_OPEN.len() {
                        Some(Phase::SearchBody {
                            close_pos: 0,
                            sam_state: self.env.sam_state(),
                            matched_len: 0,
                        })
                    } else {
                        Some(Phase::SearchOpen { pos: next_pos })
                    }
                } else {
                    None
                }
            }
            Phase::SearchBody {
                close_pos,
                sam_state,
                matched_len,
            } => {
                if close_pos > 0 {
                    if byte == SEARCH_CLOSE[close_pos as usize] {
                        let next_close = close_pos + 1;
                        if next_close as usize == SEARCH_CLOSE.len() {
                            return Some(Phase::ReplaceBody { close_pos: 0 });
                        }
                        return Some(Phase::SearchBody {
                            close_pos: next_close,
                            sam_state,
                            matched_len,
                        });
                    }
                    return None;
                }

                // Closing separator is allowed once the matched prefix satisfies boundary rules.
                if byte == SEARCH_CLOSE[0] && self.can_close_search(sam_state, matched_len) {
                    return Some(Phase::SearchBody {
                        close_pos: 1,
                        sam_state,
                        matched_len,
                    });
                }

                let next_sam = self.env.peek_search_byte(sam_state, byte)?;
                Some(Phase::SearchBody {
                    close_pos: 0,
                    sam_state: next_sam,
                    matched_len: matched_len + 1,
                })
            }
            Phase::ReplaceBody { close_pos } => {
                if close_pos > 0 && byte == REPLACE_CLOSE[close_pos as usize] {
                    let next_close = close_pos + 1;
                    if next_close as usize == REPLACE_CLOSE.len() {
                        return Some(Phase::Done);
                    }
                    return Some(Phase::ReplaceBody {
                        close_pos: next_close,
                    });
                }
                if byte == REPLACE_CLOSE[0] {
                    return Some(Phase::ReplaceBody { close_pos: 1 });
                }
                if (0x20..=0x7e).contains(&byte) || matches!(byte, b'\n' | b'\r' | b'\t') {
                    return Some(Phase::ReplaceBody { close_pos: 0 });
                }
                None
            }
            Phase::Done => None,
        }
    }

    #[inline]
    fn allowed_bytes(&self, phase: Phase) -> ByteSet {
        match phase {
            Phase::SearchOpen { pos } => ByteSet::single(SEARCH_OPEN[pos as usize]),
            Phase::SearchBody {
                close_pos,
                sam_state,
                matched_len,
            } => {
                if close_pos > 0 {
                    return ByteSet::single(SEARCH_CLOSE[close_pos as usize]);
                }
                let mut set = self.env.allowed_search_bytes(sam_state);
                if self.can_close_search(sam_state, matched_len) {
                    set.insert(SEARCH_CLOSE[0]);
                }
                set
            }
            Phase::ReplaceBody { close_pos } => {
                let mut set = ByteSet::range(0x20, 0x7e);
                set.insert(b'\n');
                set.insert(b'\r');
                set.insert(b'\t');
                let _ = close_pos;
                set
            }
            Phase::Done => ByteSet::EMPTY,
        }
    }
}

struct PatchMatcher<'a> {
    vm: &'a PatchVm,
}

impl PrefixMatcher for PatchMatcher<'_> {
    type State = Phase;

    #[inline]
    fn initial_state(&mut self) -> Self::State {
        self.vm.phase
    }

    #[inline]
    fn allowed_bytes(&mut self, state: Self::State) -> ByteSet {
        self.vm.allowed_bytes(state)
    }

    #[inline]
    fn step_byte(&mut self, state: Self::State, byte: u8) -> Option<Self::State> {
        self.vm.step_phase(state, byte)
    }

    #[inline]
    fn is_accepting_state(&mut self, _state: Self::State) -> bool {
        true
    }

    #[inline]
    fn universal_self_loop_classes(&mut self, state: Self::State) -> u16 {
        // In REPLACE body at close_pos == 0, any printable byte except '>' (which starts
        // the closing marker) loops straight back to ReplaceBody { close_pos: 0 }.
        // Note: '>' is inside CLASS_PRINTABLE_NO_NL, so only pure whitespace is strictly
        // self-looping without entering the closing-marker prefix.
        match state {
            Phase::ReplaceBody { close_pos: 0 } => CLASS_WHITESPACE,
            _ => {
                let _ = CLASS_PRINTABLE_NO_NL;
                0
            }
        }
    }

    #[inline]
    fn allows_empty_token(&mut self) -> bool {
        self.vm.is_terminated()
    }
}
