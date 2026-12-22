//! Generic TrammelIR v1 pushdown attribute-automaton executor.

use trammel_bpe::{ByteSet, PrefixMatcher, VocabBitset, VocabTrie};
use trammel_ir::{IrModule, StateKind, Transition};

/// Lightweight executor over any CRC32C-verified `TrammelIR v1` bytecode module.
#[derive(Debug, Clone)]
pub struct IrVm {
    module: IrModule,
    active_state: u32,
    lit_offset: usize,
    active_lit_str: Option<u32>,
    call_stack: Vec<u32>,
    history: Vec<(u32, usize, Option<u32>, Vec<u32>)>,
}

impl IrVm {
    /// Creates an `IrVm` starting at `module.start_state`.
    #[must_use]
    pub fn new(module: IrModule) -> Self {
        let start = module.start_state;
        Self {
            module,
            active_state: start,
            lit_offset: 0,
            active_lit_str: None,
            call_stack: Vec::new(),
            history: Vec::new(),
        }
    }

    /// Returns a reference to the loaded `IrModule`.
    #[inline]
    #[must_use]
    pub fn module(&self) -> &IrModule {
        &self.module
    }

    /// Returns true if the active state is an `Accept` state with an empty return stack.
    #[must_use]
    pub fn is_terminated(&self) -> bool {
        self.active_lit_str.is_none()
            && self.call_stack.is_empty()
            && self
                .module
                .states
                .get(self.active_state as usize)
                .is_some_and(|s| s.kind == StateKind::Accept)
    }

    /// Advances the VM through epsilon/effect transitions until consuming input or terminating.
    fn settle(&self, mut state: u32, stack: &mut Vec<u32>) -> u32 {
        for _ in 0..32 {
            let Some(st) = self.module.states.get(state as usize) else {
                break;
            };
            if let Some(target) = st.transitions.iter().find_map(|tr| match *tr {
                Transition::Epsilon { target } => Some(target),
                _ => None,
            }) && st.transitions.len() == 1
            {
                state = target;
                continue;
            }
            if st.transitions.len() == 1
                && let Transition::Return = st.transitions[0]
                && let Some(ret) = stack.pop()
            {
                state = ret;
                continue;
            }
            break;
        }
        state
    }

    /// Consumes a byte slice if valid from the active PDA configuration.
    pub fn accept_bytes(&mut self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return self.is_terminated();
        }
        let prev = (
            self.active_state,
            self.lit_offset,
            self.active_lit_str,
            self.call_stack.clone(),
        );
        let mut st = self.active_state;
        let mut lit_off = self.lit_offset;
        let mut lit_str = self.active_lit_str;
        let mut stack = self.call_stack.clone();

        for &b in bytes {
            st = self.settle(st, &mut stack);
            if let Some(sid) = lit_str {
                let s = self.module.string(sid).unwrap_or("").as_bytes();
                if lit_off >= s.len() || s[lit_off] != b {
                    return false;
                }
                lit_off += 1;
                if lit_off == s.len() {
                    let target = self.module.states[st as usize].transitions.iter().find_map(
                        |tr| match *tr {
                            Transition::Literal { str_id, target } if str_id == sid => Some(target),
                            _ => None,
                        },
                    );
                    let Some(next) = target else {
                        return false;
                    };
                    st = next;
                    lit_off = 0;
                    lit_str = None;
                }
                continue;
            }
            let Some(next_cfg) = self.step_from_state(st, &mut stack, b) else {
                return false;
            };
            st = next_cfg.0;
            lit_str = next_cfg.1;
            lit_off = next_cfg.2;
        }

        self.active_state = st;
        self.lit_offset = lit_off;
        self.active_lit_str = lit_str;
        self.call_stack = stack;
        self.history.push(prev);
        true
    }

    fn step_from_state(
        &self,
        state: u32,
        stack: &mut Vec<u32>,
        byte: u8,
    ) -> Option<(u32, Option<u32>, usize)> {
        let st = self.module.states.get(state as usize)?;
        for tr in &st.transitions {
            match *tr {
                Transition::ByteRange { lo, hi, target } => {
                    if byte >= lo && byte <= hi {
                        return Some((target, None, 0));
                    }
                }
                Transition::Literal { str_id, target } => {
                    let s = self.module.string(str_id)?.as_bytes();
                    if s.first() == Some(&byte) {
                        if s.len() == 1 {
                            return Some((target, None, 0));
                        }
                        return Some((state, Some(str_id), 1));
                    }
                }
                Transition::Call {
                    callee,
                    return_state,
                } => {
                    stack.push(return_state);
                    if let Some(res) = self.step_from_state(callee, stack, byte) {
                        return Some(res);
                    }
                    stack.pop();
                }
                Transition::Epsilon { target } | Transition::Effect { target, .. } => {
                    if let Some(res) = self.step_from_state(target, stack, byte) {
                        return Some(res);
                    }
                }
                Transition::Return => {
                    if let Some(ret) = stack.pop() {
                        if let Some(res) = self.step_from_state(ret, stack, byte) {
                            return Some(res);
                        }
                        stack.push(ret);
                    }
                }
                Transition::EnvGuard { .. } => {}
            }
        }
        None
    }

    /// Rolls back `steps` accepted chunks.
    pub fn rollback(&mut self, steps: usize) -> usize {
        let mut undone = 0usize;
        while undone < steps {
            let Some((st, lo, ls, stack)) = self.history.pop() else {
                break;
            };
            self.active_state = st;
            self.lit_offset = lo;
            self.active_lit_str = ls;
            self.call_stack = stack;
            undone += 1;
        }
        undone
    }

    /// Fills `out` with legal next tokens according to the loaded `IrModule`.
    pub fn fill_bitset(&self, trie: &VocabTrie, out: &mut VocabBitset) {
        let mut m = IrMatcher { vm: self };
        trie.fill_bitset(&mut m, out);
    }

    fn allowed_from(&self, state: u32, lit_str: Option<u32>, lit_off: usize, depth: u8) -> ByteSet {
        if depth > 16 {
            return ByteSet::EMPTY;
        }
        if let Some(sid) = lit_str {
            let s = self.module.string(sid).unwrap_or("").as_bytes();
            return s
                .get(lit_off)
                .map_or(ByteSet::EMPTY, |&b| ByteSet::single(b));
        }
        let Some(st) = self.module.states.get(state as usize) else {
            return ByteSet::EMPTY;
        };
        let mut set = ByteSet::EMPTY;
        for tr in &st.transitions {
            match *tr {
                Transition::ByteRange { lo, hi, .. } => {
                    set = set.union(ByteSet::range(lo, hi));
                }
                Transition::Literal { str_id, .. } => {
                    if let Some(&b) = self
                        .module
                        .string(str_id)
                        .and_then(|s| s.as_bytes().first())
                    {
                        set.insert(b);
                    }
                }
                Transition::Call { callee, .. } => {
                    set = set.union(self.allowed_from(callee, None, 0, depth + 1));
                }
                Transition::Epsilon { target } | Transition::Effect { target, .. } => {
                    set = set.union(self.allowed_from(target, None, 0, depth + 1));
                }
                Transition::Return | Transition::EnvGuard { .. } => {}
            }
        }
        set
    }
}

#[derive(Debug, Clone, Copy)]
struct IrCursor {
    state: u32,
    lit_str: Option<u32>,
    lit_off: usize,
}

struct IrMatcher<'a> {
    vm: &'a IrVm,
}

impl PrefixMatcher for IrMatcher<'_> {
    type State = IrCursor;

    fn initial_state(&mut self) -> Self::State {
        IrCursor {
            state: self.vm.active_state,
            lit_str: self.vm.active_lit_str,
            lit_off: self.vm.lit_offset,
        }
    }

    fn allowed_bytes(&mut self, state: Self::State) -> ByteSet {
        self.vm
            .allowed_from(state.state, state.lit_str, state.lit_off, 0)
    }

    fn step_byte(&mut self, state: Self::State, byte: u8) -> Option<Self::State> {
        if let Some(sid) = state.lit_str {
            let s = self.vm.module.string(sid)?.as_bytes();
            if state.lit_off >= s.len() || s[state.lit_off] != byte {
                return None;
            }
            let n_off = state.lit_off + 1;
            if n_off == s.len() {
                let target = self.vm.module.states[state.state as usize]
                    .transitions
                    .iter()
                    .find_map(|tr| match *tr {
                        Transition::Literal { str_id, target } if str_id == sid => Some(target),
                        _ => None,
                    })?;
                return Some(IrCursor {
                    state: target,
                    lit_str: None,
                    lit_off: 0,
                });
            }
            return Some(IrCursor {
                state: state.state,
                lit_str: Some(sid),
                lit_off: n_off,
            });
        }
        let mut dummy_stack = self.vm.call_stack.clone();
        let (ns, ls, lo) = self
            .vm
            .step_from_state(state.state, &mut dummy_stack, byte)?;
        Some(IrCursor {
            state: ns,
            lit_str: ls,
            lit_off: lo,
        })
    }

    fn is_accepting_state(&mut self, _state: Self::State) -> bool {
        true
    }

    fn allows_empty_token(&mut self) -> bool {
        self.vm.is_terminated()
    }
}
