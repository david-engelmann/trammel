//! `ToolVm`: dependent MCP/SDK tool-call JSON decoder supporting 1,000+ tools.

use trammel_bpe::{ByteSet, CLASS_DIGIT, PrefixMatcher, VocabBitset, VocabTrie};
use trammel_env::{BranchId, ToolSpec, TrailArena, TypedToolCatalogEnv};
use trammel_ir::DataType;

const LIT_OPEN_TOOL: &[u8] = b"{\"tool\": \"";
const LIT_OPEN_ARGS: &[u8] = b"\", \"arguments\": {";

#[derive(Debug, Clone)]
struct ParamTrieNode {
    mask: ByteSet,
    edges: Vec<(u8, u32)>,
    terminal: Option<u16>,
}

/// Compact prefix trie over active parameter keys or closed enum string values.
#[derive(Debug, Clone, Default)]
struct ParamTrie {
    nodes: Vec<ParamTrieNode>,
}

impl ParamTrie {
    fn from_entries(entries: &[(String, u16)]) -> Self {
        let mut nodes = vec![ParamTrieNode {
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
                    nodes.push(ParamTrieNode {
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
    fn terminal(&self, st: u32) -> Option<u16> {
        self.nodes.get(st as usize).and_then(|n| n.terminal)
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.nodes.len() <= 1 && self.nodes.first().is_none_or(|n| n.terminal.is_none())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolPhase {
    OpenTool {
        pos: u8,
    },
    ToolName {
        trie_st: u32,
    },
    OpenArgs {
        pos: u8,
    },
    ArgEntryOrClose,
    ArgKey {
        trie_st: u32,
    },
    ArgColon {
        pos: u8,
        param_idx: u16,
    },
    ArgValInt {
        started: bool,
        param_idx: u16,
    },
    ArgValStr {
        started: bool,
        param_idx: u16,
    },
    ArgValEnum {
        started: bool,
        trie_st: u32,
        param_idx: u16,
    },
    ArgValBool {
        choice: u8,
        pos: u8,
        param_idx: u16,
    },
    ArgSepOrClose,
    OuterClose,
    Done,
}

#[derive(Debug, Clone)]
enum ToolTrailOp {
    Step {
        prev_phase: ToolPhase,
        prev_env: TypedToolCatalogEnv,
        prev_param_trie: ParamTrie,
        prev_enum_tries: Vec<Option<ParamTrie>>,
        prev_key: String,
    },
}

/// Constrained JSON decoder over 1,000+ dependent MCP/SDK tools with handle preconditions.
#[derive(Debug, Clone)]
pub struct ToolVm {
    env: TypedToolCatalogEnv,
    phase: ToolPhase,
    param_trie: ParamTrie,
    enum_tries: Vec<Option<ParamTrie>>,
    current_key: String,
    trail: TrailArena<ToolTrailOp>,
}

impl ToolVm {
    /// Creates a `ToolVm` from resolved `ToolSpec` definitions.
    #[must_use]
    pub fn new(tools: Vec<ToolSpec>, num_types: usize) -> Self {
        let env = TypedToolCatalogEnv::new(tools, num_types);
        let init = ToolPhase::OpenTool { pos: 0 };
        let trail = TrailArena::with_capacity(
            4096,
            64,
            ToolTrailOp::Step {
                prev_phase: init,
                prev_env: env.clone(),
                prev_param_trie: ParamTrie::default(),
                prev_enum_tries: Vec::new(),
                prev_key: String::new(),
            },
        );
        Self {
            env,
            phase: init,
            param_trie: ParamTrie::default(),
            enum_tries: Vec::new(),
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

    fn build_param_trie(env: &TypedToolCatalogEnv) -> ParamTrie {
        let Some(tid) = env.active_tool() else {
            return ParamTrie::default();
        };
        let Some(tool) = env.tool(tid) else {
            return ParamTrie::default();
        };
        let remaining = env.remaining_param_keys();
        let entries: Vec<(String, u16)> = tool
            .params
            .iter()
            .enumerate()
            .filter(|(_, p)| remaining.contains(&p.name.as_str()))
            .map(|(i, p)| (p.name.clone(), i as u16))
            .collect();
        ParamTrie::from_entries(&entries)
    }

    fn build_enum_tries(env: &TypedToolCatalogEnv) -> Vec<Option<ParamTrie>> {
        let Some(tid) = env.active_tool() else {
            return Vec::new();
        };
        let Some(tool) = env.tool(tid) else {
            return Vec::new();
        };
        tool.params
            .iter()
            .map(|p| {
                if p.enum_values.is_empty() {
                    None
                } else {
                    let entries: Vec<(String, u16)> = p
                        .enum_values
                        .iter()
                        .enumerate()
                        .map(|(i, v)| (v.clone(), i as u16))
                        .collect();
                    Some(ParamTrie::from_entries(&entries))
                }
            })
            .collect()
    }

    /// Advances the VM by one token byte slice.
    pub fn accept_bytes(&mut self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return self.is_terminated();
        }
        let mut phase = self.phase;
        let mut env_next = self.env.clone();
        let mut param_trie = self.param_trie.clone();
        let mut enum_tries = self.enum_tries.clone();
        let mut key_buf = self.current_key.clone();

        for &b in bytes {
            let Some(np) = self.step_mut(
                phase,
                b,
                &mut env_next,
                &mut param_trie,
                &mut enum_tries,
                &mut key_buf,
            ) else {
                return false;
            };
            phase = np;
        }
        let prev_phase = self.phase;
        let prev_env = std::mem::replace(&mut self.env, env_next);
        let prev_param_trie = std::mem::replace(&mut self.param_trie, param_trie);
        let prev_enum_tries = std::mem::replace(&mut self.enum_tries, enum_tries);
        let prev_key = std::mem::replace(&mut self.current_key, key_buf);
        self.phase = phase;
        self.trail.push(
            ToolTrailOp::Step {
                prev_phase,
                prev_env,
                prev_param_trie,
                prev_enum_tries,
                prev_key,
            },
            true,
        );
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

    /// Rolls back `steps` committed tokens, restoring tool selection, emitted parameters,
    /// parameter tries, and bound handles.
    pub fn rollback(&mut self, steps: usize) -> usize {
        let phase = &mut self.phase;
        let env = &mut self.env;
        let param_trie = &mut self.param_trie;
        let enum_tries = &mut self.enum_tries;
        let current_key = &mut self.current_key;
        self.trail.rollback_steps(steps, |op| match op {
            ToolTrailOp::Step {
                prev_phase,
                prev_env,
                prev_param_trie,
                prev_enum_tries,
                prev_key,
            } => {
                *phase = *prev_phase;
                env.clone_from(prev_env);
                param_trie.clone_from(prev_param_trie);
                enum_tries.clone_from(prev_enum_tries);
                current_key.clone_from(prev_key);
            }
        })
    }

    /// Resets back to the beginning of a new tool call (preserving bound handles).
    pub fn reset_call(&mut self) {
        self.trail.reset();
        self.phase = ToolPhase::OpenTool { pos: 0 };
        self.param_trie = ParamTrie::default();
        self.enum_tries.clear();
        self.current_key.clear();
    }

    fn param_type(env: &TypedToolCatalogEnv, param_idx: u16) -> DataType {
        let Some(tid) = env.active_tool() else {
            return DataType::Any;
        };
        env.tool(tid)
            .and_then(|t| t.params.get(param_idx as usize))
            .map_or(DataType::Any, |p| p.data_type)
    }

    fn start_value_phase(
        env: &TypedToolCatalogEnv,
        enum_tries: &[Option<ParamTrie>],
        param_idx: u16,
    ) -> ToolPhase {
        if enum_tries
            .get(param_idx as usize)
            .is_some_and(Option::is_some)
        {
            return ToolPhase::ArgValEnum {
                started: false,
                trie_st: 0,
                param_idx,
            };
        }
        match Self::param_type(env, param_idx) {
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
        }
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
                if byte == b' ' {
                    Some(ToolPhase::ArgEntryOrClose)
                } else if byte == b'"' && !self.param_trie.is_empty() {
                    Some(ToolPhase::ArgKey { trie_st: 0 })
                } else if byte == b'}' && self.env.can_close_tool_call() {
                    Some(ToolPhase::OuterClose)
                } else {
                    None
                }
            }
            ToolPhase::ArgKey { trie_st } => {
                if byte == b'"' {
                    let pidx = self.param_trie.terminal(trie_st)?;
                    return Some(ToolPhase::ArgColon {
                        pos: 0,
                        param_idx: pidx,
                    });
                }
                let next = self.param_trie.step(trie_st, byte)?;
                Some(ToolPhase::ArgKey { trie_st: next })
            }
            ToolPhase::ArgColon { pos, param_idx } => {
                const COLON: &[u8] = b": ";
                if byte == COLON[pos as usize] {
                    if pos == 0 {
                        Some(ToolPhase::ArgColon { pos: 1, param_idx })
                    } else {
                        Some(Self::start_value_phase(
                            &self.env,
                            &self.enum_tries,
                            param_idx,
                        ))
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
                } else if started && byte == b',' && !self.param_trie.is_empty() {
                    Some(ToolPhase::ArgEntryOrClose)
                } else if started && byte == b'}' && self.env.can_close_tool_call() {
                    Some(ToolPhase::OuterClose)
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
            ToolPhase::ArgValEnum {
                started,
                trie_st,
                param_idx,
            } => {
                let etrie = self.enum_tries.get(param_idx as usize)?.as_ref()?;
                if !started {
                    (byte == b'"').then_some(ToolPhase::ArgValEnum {
                        started: true,
                        trie_st: 0,
                        param_idx,
                    })
                } else if byte == b'"' && etrie.terminal(trie_st).is_some() {
                    Some(ToolPhase::ArgSepOrClose)
                } else {
                    let next = etrie.step(trie_st, byte)?;
                    Some(ToolPhase::ArgValEnum {
                        started: true,
                        trie_st: next,
                        param_idx,
                    })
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
                if byte == b',' && !self.param_trie.is_empty() {
                    Some(ToolPhase::ArgEntryOrClose)
                } else if byte == b'}' && self.env.can_close_tool_call() {
                    Some(ToolPhase::OuterClose)
                } else {
                    None
                }
            }
            ToolPhase::OuterClose => (byte == b'}').then_some(ToolPhase::Done),
            ToolPhase::Done => None,
        }
    }

    fn step_mut(
        &self,
        phase: ToolPhase,
        byte: u8,
        env: &mut TypedToolCatalogEnv,
        param_trie: &mut ParamTrie,
        enum_tries: &mut Vec<Option<ParamTrie>>,
        key_buf: &mut String,
    ) -> Option<ToolPhase> {
        match phase {
            ToolPhase::ToolName { trie_st } if byte == b'"' => {
                let tid = env.eligible_tool_at(trie_st)?;
                if env.select_tool(tid) {
                    *param_trie = Self::build_param_trie(env);
                    *enum_tries = Self::build_enum_tries(env);
                    key_buf.clear();
                    return Some(ToolPhase::OpenArgs { pos: 1 });
                }
                None
            }
            ToolPhase::ArgEntryOrClose => {
                if byte == b' ' {
                    Some(ToolPhase::ArgEntryOrClose)
                } else if byte == b'"' && !param_trie.is_empty() {
                    key_buf.clear();
                    Some(ToolPhase::ArgKey { trie_st: 0 })
                } else if byte == b'}' && env.can_close_tool_call() {
                    Some(ToolPhase::OuterClose)
                } else {
                    None
                }
            }
            ToolPhase::ArgKey { trie_st } => {
                if byte == b'"' {
                    let pidx = param_trie.terminal(trie_st)?;
                    env.emit_param(key_buf)?;
                    key_buf.clear();
                    *param_trie = Self::build_param_trie(env);
                    return Some(ToolPhase::ArgColon {
                        pos: 0,
                        param_idx: pidx,
                    });
                }
                let next = param_trie.step(trie_st, byte)?;
                key_buf.push(byte as char);
                Some(ToolPhase::ArgKey { trie_st: next })
            }
            ToolPhase::ArgColon { pos, param_idx } => {
                const COLON: &[u8] = b": ";
                if byte == COLON[pos as usize] {
                    if pos == 0 {
                        Some(ToolPhase::ArgColon { pos: 1, param_idx })
                    } else {
                        Some(Self::start_value_phase(env, enum_tries, param_idx))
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
                } else if started && byte == b',' && !param_trie.is_empty() {
                    Some(ToolPhase::ArgEntryOrClose)
                } else if started && byte == b'}' && env.can_close_tool_call() {
                    Some(ToolPhase::OuterClose)
                } else {
                    None
                }
            }
            ToolPhase::ArgValEnum {
                started,
                trie_st,
                param_idx,
            } => {
                let etrie = enum_tries.get(param_idx as usize)?.as_ref()?;
                if !started {
                    (byte == b'"').then_some(ToolPhase::ArgValEnum {
                        started: true,
                        trie_st: 0,
                        param_idx,
                    })
                } else if byte == b'"' && etrie.terminal(trie_st).is_some() {
                    Some(ToolPhase::ArgSepOrClose)
                } else {
                    let next = etrie.step(trie_st, byte)?;
                    Some(ToolPhase::ArgValEnum {
                        started: true,
                        trie_st: next,
                        param_idx,
                    })
                }
            }
            ToolPhase::ArgSepOrClose => {
                if byte == b',' && !param_trie.is_empty() {
                    Some(ToolPhase::ArgEntryOrClose)
                } else if byte == b'}' && env.can_close_tool_call() {
                    Some(ToolPhase::OuterClose)
                } else {
                    None
                }
            }
            ToolPhase::OuterClose => {
                if byte == b'}' {
                    env.finish_tool_call();
                    *param_trie = ParamTrie::default();
                    enum_tries.clear();
                    return Some(ToolPhase::Done);
                }
                None
            }
            _ => self.step_pure(phase, byte),
        }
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
                let mut s = ByteSet::single(b' ');
                if !self.vm.param_trie.is_empty() {
                    s.insert(b'"');
                }
                if self.vm.env.can_close_tool_call() {
                    s.insert(b'}');
                }
                s
            }
            ToolPhase::ArgKey { trie_st } => {
                let mut s = self.vm.param_trie.allowed(trie_st);
                if self.vm.param_trie.terminal(trie_st).is_some() {
                    s.insert(b'"');
                }
                s
            }
            ToolPhase::ArgColon { pos, .. } => ByteSet::single(b": "[pos as usize]),
            ToolPhase::ArgValInt { started, .. } => {
                let mut s = ByteSet::range(b'0', b'9');
                if started {
                    if !self.vm.param_trie.is_empty() {
                        s.insert(b',');
                    }
                    if self.vm.env.can_close_tool_call() {
                        s.insert(b'}');
                    }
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
            ToolPhase::ArgValEnum {
                started,
                trie_st,
                param_idx,
            } => {
                if !started {
                    return ByteSet::single(b'"');
                }
                let Some(Some(etrie)) = self.vm.enum_tries.get(param_idx as usize) else {
                    return ByteSet::EMPTY;
                };
                let mut s = etrie.allowed(trie_st);
                if etrie.terminal(trie_st).is_some() {
                    s.insert(b'"');
                }
                s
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
                let mut s = ByteSet::EMPTY;
                if !self.vm.param_trie.is_empty() {
                    s.insert(b',');
                }
                if self.vm.env.can_close_tool_call() {
                    s.insert(b'}');
                }
                s
            }
            ToolPhase::OuterClose => ByteSet::single(b'}'),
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
