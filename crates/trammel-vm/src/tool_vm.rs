//! `ToolVm`: dependent MCP/SDK tool-call JSON decoder supporting 1,000+ tools.

use trammel_bpe::{ByteSet, CLASS_DIGIT, PrefixMatcher, VocabBitset, VocabTrie};
use trammel_env::{BranchId, ToolSpec, TrailArena, TypedToolCatalogEnv};
use trammel_ir::DataType;

const LIT_OPEN_TOOL: &[u8] = b"{\"tool\": \"";
const LIT_OPEN_ARGS: &[u8] = b"\", \"arguments\": {";
const LIT_CLOSE_OBJ: &[u8] = b"}}";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolPhase {
    OpenTool { pos: u8 },
    ToolName { trie_st: u32 },
    OpenArgs { pos: u8 },
    ArgEntryOrClose,
    ArgKey { trie_st: u32 },
    ArgColon { pos: u8, param_idx: u16 },
    ArgValInt { started: bool, param_idx: u16 },
    ArgValStr { started: bool, param_idx: u16 },
    ArgValBool { choice: u8, pos: u8, param_idx: u16 },
    ArgSepOrClose,
    Done,
}

#[derive(Debug, Clone)]
enum ToolTrailOp {
    Step { prev: ToolPhase },
}

/// Constrained JSON decoder over 1,000+ dependent MCP/SDK tools with handle preconditions.
#[derive(Debug, Clone)]
pub struct ToolVm {
    env: TypedToolCatalogEnv,
    phase: ToolPhase,
    current_key: String,
    trail: TrailArena<ToolTrailOp>,
}

impl ToolVm {
    /// Creates a `ToolVm` from resolved `ToolSpec` definitions.
    #[must_use]
    pub fn new(tools: Vec<ToolSpec>, num_types: usize) -> Self {
        let env = TypedToolCatalogEnv::new(tools, num_types);
        let init = ToolPhase::OpenTool { pos: 0 };
        let trail = TrailArena::with_capacity(4096, 64, ToolTrailOp::Step { prev: init });
        Self {
            env,
            phase: init,
            current_key: String::new(),
            trail,
        }
    }

    /// Returns the underlying `TypedToolCatalogEnv`.
    #[inline]
    #[must_use]
    pub fn env(&self) -> &TypedToolCatalogEnv {
        &self.env
    }

    /// Grants a capability handle so dependent tools requiring `type_id` become eligible.
    pub fn bind_handle(&mut self, type_id: u32) -> bool {
        self.env.bind_handle(type_id)
    }

    /// Returns true once the tool call object is closed cleanly.
    #[inline]
    #[must_use]
    pub fn is_terminated(&self) -> bool {
        self.phase == ToolPhase::Done
    }

    /// Returns deterministic jump-forward bytes when fixed JSON framing is forced.
    #[must_use]
    pub fn find_jump_forward_bytes(&self) -> Option<Vec<u8>> {
        match self.phase {
            ToolPhase::OpenTool { pos } => Some(LIT_OPEN_TOOL[pos as usize..].to_vec()),
            ToolPhase::OpenArgs { pos } => Some(LIT_OPEN_ARGS[pos as usize..].to_vec()),
            _ => None,
        }
    }

    /// Advances the VM by one token byte slice.
    pub fn accept_bytes(&mut self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return self.is_terminated();
        }
        let mut phase = self.phase;
        let mut env_next = self.env.clone();
        let mut key_buf = self.current_key.clone();

        for &b in bytes {
            let Some(np) = self.step_mut(phase, b, &mut env_next, &mut key_buf) else {
                return false;
            };
            phase = np;
        }
        let prev = self.phase;
        self.phase = phase;
        self.env = env_next;
        self.current_key = key_buf;
        self.trail.push(ToolTrailOp::Step { prev }, true);
        true
    }

    /// Fills `out` with the exact legal vocabulary token bitset.
    pub fn fill_bitset(&self, trie: &VocabTrie, out: &mut VocabBitset) {
        let mut matcher = ToolMatcher { vm: self };
        trie.fill_bitset(&mut matcher, out);
    }

    /// Fills `out` using the brute-force full-vocabulary oracle (for `INV-02` testing).
    pub fn fill_bitset_oracle(&self, trie: &VocabTrie, out: &mut VocabBitset) {
        let mut matcher = ToolMatcher { vm: self };
        trie.fill_bitset_oracle(&mut matcher, out);
    }

    /// Forks the VM cursor in `O(1)`.
    #[inline]
    pub fn fork(&mut self) -> BranchId {
        self.trail.fork()
    }

    /// Rolls back `steps` committed tokens.
    pub fn rollback(&mut self, steps: usize) -> usize {
        let phase = &mut self.phase;
        self.trail.rollback_steps(steps, |op| match *op {
            ToolTrailOp::Step { prev, .. } => *phase = prev,
        })
    }

    /// Resets back to the beginning of a new tool call (preserving bound handles).
    pub fn reset_call(&mut self) {
        self.trail.reset();
        self.phase = ToolPhase::OpenTool { pos: 0 };
        self.current_key.clear();
    }

    fn param_type(&self, param_idx: u16) -> DataType {
        let Some(tid) = self.env.active_tool() else {
            return DataType::Any;
        };
        self.env
            .tool(tid)
            .and_then(|t| t.params.get(param_idx as usize))
            .map_or(DataType::Any, |p| p.data_type)
    }

    fn step_pure(&self, phase: ToolPhase, byte: u8) -> Option<ToolPhase> {
        match phase {
            ToolPhase::OpenTool { pos } => {
                if byte == LIT_OPEN_TOOL[pos as usize] {
                    let np = pos + 1;
                    if np as usize == LIT_OPEN_TOOL.len() {
                        Some(ToolPhase::ToolName {
                            trie_st: self.env.name_trie_root(),
                        })
                    } else {
                        Some(ToolPhase::OpenTool { pos: np })
                    }
                } else {
                    None
                }
            }
            ToolPhase::ToolName { trie_st } => {
                if byte == b'"' && self.env.eligible_tool_at(trie_st).is_some() {
                    return Some(ToolPhase::OpenArgs { pos: 1 });
                }
                let next = self.env.name_trie_step(trie_st, byte)?;
                Some(ToolPhase::ToolName { trie_st: next })
            }
            ToolPhase::OpenArgs { pos } => {
                if byte == LIT_OPEN_ARGS[pos as usize] {
                    let np = pos + 1;
                    if np as usize == LIT_OPEN_ARGS.len() {
                        Some(ToolPhase::ArgEntryOrClose)
                    } else {
                        Some(ToolPhase::OpenArgs { pos: np })
                    }
                } else {
                    None
                }
            }
            ToolPhase::ArgEntryOrClose => {
                if byte == b'"' && !self.env.remaining_param_keys().is_empty() {
                    Some(ToolPhase::ArgKey { trie_st: 0 })
                } else if byte == b'}' && self.env.can_close_tool_call() {
                    Some(ToolPhase::Done)
                } else {
                    None
                }
            }
            ToolPhase::ArgKey { .. } => {
                if byte == b'"' {
                    Some(ToolPhase::ArgColon {
                        pos: 0,
                        param_idx: 0,
                    })
                } else if byte.is_ascii_alphanumeric() || byte == b'_' {
                    Some(phase)
                } else {
                    None
                }
            }
            ToolPhase::ArgColon { pos, param_idx } => {
                const COLON: &[u8] = b": ";
                if byte == COLON[pos as usize] {
                    if pos == 0 {
                        Some(ToolPhase::ArgColon { pos: 1, param_idx })
                    } else {
                        Some(match self.param_type(param_idx) {
                            DataType::Int64 | DataType::Float64 => ToolPhase::ArgValInt {
                                started: false,
                                param_idx,
                            },
                            DataType::Bool => ToolPhase::ArgValBool {
                                choice: 0,
                                pos: 0,
                                param_idx,
                            },
                            _ => ToolPhase::ArgValStr {
                                started: false,
                                param_idx,
                            },
                        })
                    }
                } else {
                    None
                }
            }
            ToolPhase::ArgValInt { started, param_idx } => {
                if byte.is_ascii_digit() {
                    Some(ToolPhase::ArgValInt {
                        started: true,
                        param_idx,
                    })
                } else if started && byte == b',' {
                    Some(ToolPhase::ArgEntryOrClose)
                } else if started && byte == b'}' {
                    Some(ToolPhase::ArgSepOrClose)
                } else {
                    None
                }
            }
            ToolPhase::ArgValStr { started, param_idx } => {
                if !started {
                    (byte == b'"').then_some(ToolPhase::ArgValStr {
                        started: true,
                        param_idx,
                    })
                } else if byte == b'"' {
                    Some(ToolPhase::ArgSepOrClose)
                } else if (0x20..=0x7e).contains(&byte) && byte != b'\\' {
                    Some(ToolPhase::ArgValStr {
                        started: true,
                        param_idx,
                    })
                } else {
                    None
                }
            }
            ToolPhase::ArgValBool {
                choice,
                pos,
                param_idx,
            } => match choice {
                0 if byte == b't' => Some(ToolPhase::ArgValBool {
                    choice: 1,
                    pos: 1,
                    param_idx,
                }),
                0 if byte == b'f' => Some(ToolPhase::ArgValBool {
                    choice: 2,
                    pos: 1,
                    param_idx,
                }),
                1 if byte == b"true"[pos as usize] => {
                    if pos == 3 {
                        Some(ToolPhase::ArgSepOrClose)
                    } else {
                        Some(ToolPhase::ArgValBool {
                            choice: 1,
                            pos: pos + 1,
                            param_idx,
                        })
                    }
                }
                2 if byte == b"false"[pos as usize] => {
                    if pos == 4 {
                        Some(ToolPhase::ArgSepOrClose)
                    } else {
                        Some(ToolPhase::ArgValBool {
                            choice: 2,
                            pos: pos + 1,
                            param_idx,
                        })
                    }
                }
                _ => None,
            },
            ToolPhase::ArgSepOrClose => {
                if byte == b',' {
                    Some(ToolPhase::ArgEntryOrClose)
                } else if byte == b'}' {
                    let _ = LIT_CLOSE_OBJ;
                    Some(ToolPhase::Done)
                } else {
                    None
                }
            }
            ToolPhase::Done => None,
        }
    }

    fn step_mut(
        &self,
        phase: ToolPhase,
        byte: u8,
        env: &mut TypedToolCatalogEnv,
        key_buf: &mut String,
    ) -> Option<ToolPhase> {
        if let ToolPhase::ToolName { trie_st } = phase
            && byte == b'"'
        {
            let tid = env.eligible_tool_at(trie_st)?;
            if env.select_tool(tid) {
                return Some(ToolPhase::OpenArgs { pos: 1 });
            }
            return None;
        }
        if let ToolPhase::ArgKey { .. } = phase {
            if byte == b'"' {
                let tid = env.active_tool()?;
                let pidx = env
                    .tool(tid)?
                    .params
                    .iter()
                    .position(|p| p.name == *key_buf)? as u16;
                env.emit_param(key_buf)?;
                key_buf.clear();
                return Some(ToolPhase::ArgColon {
                    pos: 0,
                    param_idx: pidx,
                });
            }
            if byte.is_ascii_alphanumeric() || byte == b'_' {
                key_buf.push(byte as char);
                return Some(phase);
            }
            return None;
        }
        if let ToolPhase::ArgSepOrClose = phase
            && byte == b'}'
            && env.can_close_tool_call()
        {
            env.finish_tool_call();
            return Some(ToolPhase::Done);
        }
        self.step_pure(phase, byte)
    }
}

struct ToolMatcher<'a> {
    vm: &'a ToolVm,
}

impl PrefixMatcher for ToolMatcher<'_> {
    type State = ToolPhase;

    #[inline]
    fn initial_state(&mut self) -> Self::State {
        self.vm.phase
    }

    fn allowed_bytes(&mut self, state: Self::State) -> ByteSet {
        match state {
            ToolPhase::OpenTool { pos } => ByteSet::single(LIT_OPEN_TOOL[pos as usize]),
            ToolPhase::ToolName { trie_st } => {
                let mut s = self.vm.env.name_trie_allowed_bytes(trie_st);
                if self.vm.env.eligible_tool_at(trie_st).is_some() {
                    s.insert(b'"');
                }
                s
            }
            ToolPhase::OpenArgs { pos } => ByteSet::single(LIT_OPEN_ARGS[pos as usize]),
            ToolPhase::ArgEntryOrClose => {
                let mut s = ByteSet::EMPTY;
                if !self.vm.env.remaining_param_keys().is_empty() {
                    s.insert(b'"');
                }
                if self.vm.env.can_close_tool_call() {
                    s.insert(b'}');
                }
                s
            }
            ToolPhase::ArgKey { .. } => {
                let mut s = ByteSet::range(b'a', b'z')
                    .union(ByteSet::range(b'A', b'Z'))
                    .union(ByteSet::range(b'0', b'9'));
                s.insert(b'_');
                s.insert(b'"');
                s
            }
            ToolPhase::ArgColon { pos, .. } => ByteSet::single(b": "[pos as usize]),
            ToolPhase::ArgValInt { started, .. } => {
                let mut s = ByteSet::range(b'0', b'9');
                if started {
                    s.insert(b',');
                    s.insert(b'}');
                }
                s
            }
            ToolPhase::ArgValStr { started, .. } => {
                if !started {
                    ByteSet::single(b'"')
                } else {
                    ByteSet::range(0x20, 0x7e)
                }
            }
            ToolPhase::ArgValBool { choice, pos, .. } => match choice {
                0 => {
                    let mut s = ByteSet::single(b't');
                    s.insert(b'f');
                    s
                }
                1 => ByteSet::single(b"true"[pos as usize]),
                2 => ByteSet::single(b"false"[pos as usize]),
                _ => ByteSet::EMPTY,
            },
            ToolPhase::ArgSepOrClose => {
                let mut s = ByteSet::single(b',');
                s.insert(b'}');
                s
            }
            ToolPhase::Done => ByteSet::EMPTY,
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
    fn universal_self_loop_classes(&mut self, state: Self::State) -> u16 {
        match state {
            ToolPhase::ArgValInt { started: true, .. } => CLASS_DIGIT,
            _ => 0,
        }
    }

    #[inline]
    fn allows_empty_token(&mut self) -> bool {
        self.vm.is_terminated()
    }
}
