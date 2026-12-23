//! `SymbolVm`: polyglot receiver-type member access constrained decoder.

use trammel_bpe::{ByteSet, PrefixMatcher, VocabBitset, VocabTrie};
use trammel_env::{BranchId, SymbolScopeEnv, TrailArena, TypeSpec};

#[derive(Debug, Clone)]
struct SymTrieNode {
    mask: ByteSet,
    edges: Vec<(u8, u32)>,
    terminal: Option<u32>,
}

/// Compact prefix trie mapping identifiers (symbols or members) to a dense type ID.
#[derive(Debug, Clone, Default)]
struct SymTrie {
    nodes: Vec<SymTrieNode>,
}

impl SymTrie {
    fn from_entries(entries: &[(String, u32)]) -> Self {
        let mut nodes = vec![SymTrieNode {
            mask: ByteSet::EMPTY,
            edges: Vec::new(),
            terminal: None,
        }];
        for (word, id_val) in entries {
            let mut cur = 0usize;
            for &b in word.as_bytes() {
                let next = nodes[cur]
                    .edges
                    .iter()
                    .find(|&&(eb, _)| eb == b)
                    .map(|&(_, id)| id as usize);
                if let Some(n) = next {
                    cur = n;
                } else {
                    let id = nodes.len() as u32;
                    nodes.push(SymTrieNode {
                        mask: ByteSet::EMPTY,
                        edges: Vec::new(),
                        terminal: None,
                    });
                    nodes[cur].mask.insert(b);
                    nodes[cur].edges.push((b, id));
                    cur = id as usize;
                }
            }
            nodes[cur].terminal = Some(*id_val);
        }
        Self { nodes }
    }

    #[inline]
    fn allowed(&self, st: u32) -> ByteSet {
        self.nodes
            .get(st as usize)
            .map_or(ByteSet::EMPTY, |n| n.mask)
    }

    #[inline]
    fn step(&self, st: u32, byte: u8) -> Option<u32> {
        let node = self.nodes.get(st as usize)?;
        if !node.mask.contains(byte) {
            return None;
        }
        node.edges
            .iter()
            .find(|&&(b, _)| b == byte)
            .map(|&(_, n)| n)
    }

    #[inline]
    fn terminal(&self, st: u32) -> Option<u32> {
        self.nodes.get(st as usize).and_then(|n| n.terminal)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SymPhase {
    Receiver { trie_st: u32 },
    Member { type_id: u32, trie_st: u32 },
    CallClose { pos: u8 },
    Done,
}

#[derive(Debug, Clone)]
enum SymTrailOp {
    Step { prev: SymPhase },
}

/// Enforces `receiver.member();` where `receiver` is in lexical scope and `member` exists on its type.
#[derive(Debug, Clone)]
pub struct SymbolVm {
    env: SymbolScopeEnv,
    sym_trie: SymTrie,
    member_tries: Vec<SymTrie>,
    phase: SymPhase,
    trail: TrailArena<SymTrailOp>,
}

impl SymbolVm {
    /// Creates a `SymbolVm` over the supplied type definitions.
    #[must_use]
    pub fn new(types: Vec<TypeSpec>) -> Self {
        let member_tries: Vec<SymTrie> = types
            .iter()
            .map(|ty| {
                let entries: Vec<(String, u32)> = ty
                    .members
                    .iter()
                    .map(|m| (m.name.clone(), m.type_id))
                    .collect();
                SymTrie::from_entries(&entries)
            })
            .collect();
        let env = SymbolScopeEnv::new(types);
        let init = SymPhase::Receiver { trie_st: 0 };
        let trail = TrailArena::with_capacity(512, 32, SymTrailOp::Step { prev: init });
        Self {
            env,
            sym_trie: SymTrie::default(),
            member_tries,
            phase: init,
            trail,
        }
    }

    fn rebuild_sym_trie(&mut self) {
        let entries: Vec<(String, u32)> = self
            .env
            .visible_symbols(None)
            .into_iter()
            .filter_map(|name| {
                self.env
                    .resolve_symbol(name)
                    .map(|tid| (name.to_owned(), tid))
            })
            .collect();
        self.sym_trie = SymTrie::from_entries(&entries);
    }

    /// Binds a symbol in the active lexical scope.
    pub fn bind_symbol(&mut self, name: impl Into<String>, type_id: u32) -> bool {
        let ok = self.env.bind_symbol(name, type_id);
        if ok {
            self.rebuild_sym_trie();
        }
        ok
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

    #[inline]
    fn step_pure(&self, phase: SymPhase, byte: u8) -> Option<SymPhase> {
        match phase {
            SymPhase::Receiver { trie_st } => {
                if byte == b'.'
                    && let Some(type_id) = self.sym_trie.terminal(trie_st)
                {
                    return Some(SymPhase::Member {
                        type_id,
                        trie_st: 0,
                    });
                }
                let next = self.sym_trie.step(trie_st, byte)?;
                Some(SymPhase::Receiver { trie_st: next })
            }
            SymPhase::Member { type_id, trie_st } => {
                let mtrie = self.member_tries.get(type_id as usize)?;
                if byte == b'(' && mtrie.terminal(trie_st).is_some() {
                    return Some(SymPhase::CallClose { pos: 0 });
                }
                let next = mtrie.step(trie_st, byte)?;
                Some(SymPhase::Member {
                    type_id,
                    trie_st: next,
                })
            }
            SymPhase::CallClose { pos } => {
                if byte == b");"[pos as usize] {
                    Some(if pos == 0 {
                        SymPhase::CallClose { pos: 1 }
                    } else {
                        SymPhase::Done
                    })
                } else {
                    None
                }
            }
            SymPhase::Done => None,
        }
    }

    /// Advances the VM by one token byte sequence.
    pub fn accept_bytes(&mut self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return self.is_terminated();
        }
        let mut phase = self.phase;
        for &b in bytes {
            let Some(next) = self.step_pure(phase, b) else {
                return false;
            };
            phase = next;
        }
        let prev = self.phase;
        self.phase = phase;
        self.trail.push(SymTrailOp::Step { prev }, true);
        true
    }

    /// Fills `out` with valid next tokens.
    pub fn fill_bitset(&self, trie: &VocabTrie, out: &mut VocabBitset) {
        let mut m = SymMatcher { vm: self };
        trie.fill_bitset(&mut m, out);
    }

    /// Fills `out` using the brute-force full-vocabulary oracle (for `INV-02` testing).
    pub fn fill_bitset_oracle(&self, trie: &VocabTrie, out: &mut VocabBitset) {
        let mut m = SymMatcher { vm: self };
        trie.fill_bitset_oracle(&mut m, out);
    }

    /// Forks the VM in `O(1)`.
    #[inline]
    pub fn fork(&mut self) -> BranchId {
        self.trail.fork()
    }

    /// Rolls back `steps` committed tokens.
    pub fn rollback(&mut self, steps: usize) -> usize {
        let phase = &mut self.phase;
        let undone = self.trail.rollback_steps(steps, |op| match *op {
            SymTrailOp::Step { prev } => *phase = prev,
        });
        if undone > 0 {
            self.rebuild_sym_trie();
        }
        undone
    }
}

struct SymMatcher<'a> {
    vm: &'a SymbolVm,
}

impl PrefixMatcher for SymMatcher<'_> {
    type State = SymPhase;

    #[inline]
    fn initial_state(&mut self) -> Self::State {
        self.vm.phase
    }

    fn allowed_bytes(&mut self, state: Self::State) -> ByteSet {
        match state {
            SymPhase::Receiver { trie_st } => {
                let mut s = self.vm.sym_trie.allowed(trie_st);
                if self.vm.sym_trie.terminal(trie_st).is_some() {
                    s.insert(b'.');
                }
                s
            }
            SymPhase::Member { type_id, trie_st } => {
                let Some(mtrie) = self.vm.member_tries.get(type_id as usize) else {
                    return ByteSet::EMPTY;
                };
                let mut s = mtrie.allowed(trie_st);
                if mtrie.terminal(trie_st).is_some() {
                    s.insert(b'(');
                }
                s
            }
            SymPhase::CallClose { pos } => ByteSet::single(b");"[pos as usize]),
            SymPhase::Done => ByteSet::EMPTY,
        }
    }

    #[inline]
    fn step_byte(&mut self, state: Self::State, byte: u8) -> Option<Self::State> {
        self.vm.step_pure(state, byte)
    }

    #[inline]
    fn is_accepting_state(&mut self, _state: Self::State) -> bool {
        true
    }

    #[inline]
    fn allows_empty_token(&mut self) -> bool {
        self.vm.is_terminated()
    }
}
