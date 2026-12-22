//! `SymbolVm`: polyglot receiver-type member access constrained decoder.

use trammel_bpe::{ByteSet, PrefixMatcher, VocabBitset, VocabTrie};
use trammel_env::{BranchId, SymbolScopeEnv, TrailArena, TypeSpec};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SymPhase {
    Receiver { len: u8 },
    Member,
    CallClose { pos: u8 },
    Done,
}

#[derive(Debug, Clone)]
enum SymTrailOp {
    Step {
        prev: SymPhase,
        prev_recv: String,
        prev_mem: String,
    },
}

/// Enforces `receiver.member();` where `receiver` is in lexical scope and `member` exists on its type.
#[derive(Debug, Clone)]
pub struct SymbolVm {
    env: SymbolScopeEnv,
    phase: SymPhase,
    receiver: String,
    member: String,
    trail: TrailArena<SymTrailOp>,
}

impl SymbolVm {
    /// Creates a `SymbolVm` over the supplied type definitions.
    #[must_use]
    pub fn new(types: Vec<TypeSpec>) -> Self {
        let env = SymbolScopeEnv::new(types);
        let init = SymPhase::Receiver { len: 0 };
        let trail = TrailArena::with_capacity(
            512,
            32,
            SymTrailOp::Step {
                prev: init,
                prev_recv: String::new(),
                prev_mem: String::new(),
            },
        );
        Self {
            env,
            phase: init,
            receiver: String::new(),
            member: String::new(),
            trail,
        }
    }

    /// Binds a symbol in the active lexical scope.
    pub fn bind_symbol(&mut self, name: impl Into<String>, type_id: u32) -> bool {
        self.env.bind_symbol(name, type_id)
    }

    /// Returns the underlying `SymbolScopeEnv`.
    #[inline]
    #[must_use]
    pub fn env(&self) -> &SymbolScopeEnv {
        &self.env
    }

    /// Returns true once `();` has been accepted.
    #[inline]
    #[must_use]
    pub fn is_terminated(&self) -> bool {
        self.phase == SymPhase::Done
    }

    /// Advances the VM by one token byte sequence.
    pub fn accept_bytes(&mut self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return self.is_terminated();
        }
        let prev_phase = self.phase;
        let prev_recv = self.receiver.clone();
        let prev_mem = self.member.clone();

        let mut phase = self.phase;
        let mut recv = self.receiver.clone();
        let mut mem = self.member.clone();

        for &b in bytes {
            match phase {
                SymPhase::Receiver { len } => {
                    if b == b'.' && self.env.resolve_symbol(&recv).is_some() {
                        mem.clear();
                        phase = SymPhase::Member;
                    } else if len < 32 && (b.is_ascii_alphanumeric() || b == b'_') {
                        recv.push(b as char);
                        phase = SymPhase::Receiver { len: len + 1 };
                    } else {
                        return false;
                    }
                }
                SymPhase::Member => {
                    if b == b'(' && self.env.resolve_member(&recv, &mem).is_some() {
                        phase = SymPhase::CallClose { pos: 0 };
                    } else if b.is_ascii_alphanumeric() || b == b'_' {
                        mem.push(b as char);
                    } else {
                        return false;
                    }
                }
                SymPhase::CallClose { pos } => {
                    const CLOSE: &[u8] = b");";
                    if b == CLOSE[pos as usize] {
                        phase = if pos == 0 {
                            SymPhase::CallClose { pos: 1 }
                        } else {
                            SymPhase::Done
                        };
                    } else {
                        return false;
                    }
                }
                SymPhase::Done => return false,
            }
        }

        self.phase = phase;
        self.receiver = recv;
        self.member = mem;
        self.trail.push(
            SymTrailOp::Step {
                prev: prev_phase,
                prev_recv,
                prev_mem,
            },
            true,
        );
        true
    }

    /// Fills `out` with valid next tokens.
    pub fn fill_bitset(&self, trie: &VocabTrie, out: &mut VocabBitset) {
        let mut m = SymMatcher { vm: self };
        trie.fill_bitset(&mut m, out);
    }

    /// Forks the VM in `O(1)`.
    #[inline]
    pub fn fork(&mut self) -> BranchId {
        self.trail.fork()
    }

    /// Rolls back `steps` committed tokens.
    pub fn rollback(&mut self, steps: usize) -> usize {
        let phase = &mut self.phase;
        let recv = &mut self.receiver;
        let mem = &mut self.member;
        self.trail.rollback_steps(steps, |op| match op {
            SymTrailOp::Step {
                prev,
                prev_recv,
                prev_mem,
                ..
            } => {
                *phase = *prev;
                recv.clone_from(prev_recv);
                mem.clone_from(prev_mem);
            }
        })
    }
}

struct SymMatcher<'a> {
    vm: &'a SymbolVm,
}

impl PrefixMatcher for SymMatcher<'_> {
    type State = (SymPhase, usize);

    fn initial_state(&mut self) -> Self::State {
        (self.vm.phase, self.vm.member.len())
    }

    fn allowed_bytes(&mut self, state: Self::State) -> ByteSet {
        match state.0 {
            SymPhase::Receiver { .. } => {
                let mut s = ByteSet::EMPTY;
                let pref = self.vm.receiver.as_bytes();
                for name in self.vm.env.visible_symbols(None) {
                    let nb = name.as_bytes();
                    if nb.starts_with(pref) {
                        if nb.len() == pref.len() {
                            s.insert(b'.');
                        } else {
                            s.insert(nb[pref.len()]);
                        }
                    }
                }
                s
            }
            SymPhase::Member => {
                let mut s = ByteSet::EMPTY;
                let pref = self.vm.member.as_bytes();
                for name in self.vm.env.legal_members(&self.vm.receiver, None) {
                    let nb = name.as_bytes();
                    if nb.starts_with(pref) {
                        if nb.len() == pref.len() {
                            s.insert(b'(');
                        } else {
                            s.insert(nb[pref.len()]);
                        }
                    }
                }
                s
            }
            SymPhase::CallClose { pos } => ByteSet::single(b");"[pos as usize]),
            SymPhase::Done => ByteSet::EMPTY,
        }
    }

    fn step_byte(&mut self, state: Self::State, byte: u8) -> Option<Self::State> {
        match state.0 {
            SymPhase::Receiver { len } => {
                if byte == b'.' && self.vm.env.resolve_symbol(&self.vm.receiver).is_some() {
                    Some((SymPhase::Member, 0))
                } else if len < 32 && (byte.is_ascii_alphanumeric() || byte == b'_') {
                    Some((SymPhase::Receiver { len: len + 1 }, state.1))
                } else {
                    None
                }
            }
            SymPhase::Member => {
                if byte == b'(' && state.1 > 0 {
                    Some((SymPhase::CallClose { pos: 0 }, state.1))
                } else if byte.is_ascii_alphanumeric() || byte == b'_' {
                    Some((SymPhase::Member, state.1 + 1))
                } else {
                    None
                }
            }
            SymPhase::CallClose { pos } => {
                if byte == b");"[pos as usize] {
                    Some((
                        if pos == 0 {
                            SymPhase::CallClose { pos: 1 }
                        } else {
                            SymPhase::Done
                        },
                        state.1,
                    ))
                } else {
                    None
                }
            }
            SymPhase::Done => None,
        }
    }

    fn is_accepting_state(&mut self, _state: Self::State) -> bool {
        true
    }

    fn allows_empty_token(&mut self) -> bool {
        self.vm.is_terminated()
    }
}
