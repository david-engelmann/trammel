//! Undo-trail-backed typed catalog environment supporting 1,000+ dependent MCP/SDK tools.

use trammel_bpe::ByteSet;
use trammel_ir::{DataType, IrModule, NO_ID, ToolDef};

use crate::trail::{BranchId, TrailArena};

/// Resolved parameter specification for a tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolParamSpec {
    /// Parameter key name.
    pub name: String,
    /// Logical value type.
    pub data_type: DataType,
    /// Whether this parameter must be emitted before closing the call object.
    pub required: bool,
    /// Dependent handle/type ID (`NO_ID` if unconstrained).
    pub ref_type_id: u32,
    /// Closed enum values if non-empty.
    pub enum_values: Vec<String>,
}

/// Resolved tool catalog entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolSpec {
    /// Dense tool ID.
    pub tool_id: u32,
    /// Tool name identifier.
    pub name: String,
    /// Type ID produced by invoking this tool (for example a capability handle).
    pub return_type_id: u32,
    /// Handle type ID that must already be in scope before this tool is selectable (`NO_ID` if none).
    pub required_handle_type_id: u32,
    /// Ordered parameter list.
    pub params: Vec<ToolParamSpec>,
}

#[derive(Debug, Clone)]
struct PrefixNode {
    mask: ByteSet,
    edges: Vec<(u8, u32)>,
    tool_id: Option<u32>,
}

#[derive(Debug, Clone)]
enum ToolOp {
    SelectTool {
        prev_tool: Option<u32>,
    },
    ClearTool {
        prev_tool: Option<u32>,
        prev_emitted: Vec<bool>,
    },
    EmitParam {
        param_idx: usize,
    },
    BindHandle {
        type_id: u32,
    },
}

/// Fast prefix-indexed catalog of 1,000+ dependent MCP/SDK tools with undo-trail state.
#[derive(Debug, Clone)]
pub struct TypedToolCatalogEnv {
    tools: Vec<ToolSpec>,
    name_trie: Vec<PrefixNode>,
    active_tool: Option<u32>,
    emitted_params: Vec<bool>,
    /// Counts of currently bound capability handles keyed by `type_id`.
    handle_counts: Vec<u32>,
    trail: TrailArena<ToolOp>,
}

impl TypedToolCatalogEnv {
    /// Builds a `TypedToolCatalogEnv` from a `TrammelIR v1` module.
    #[must_use]
    pub fn from_ir(module: &IrModule) -> Self {
        let specs: Vec<ToolSpec> = module
            .tools
            .iter()
            .map(|t| tool_spec_from_ir(module, t))
            .collect();
        let max_type = module.types.len();
        Self::new(specs, max_type)
    }

    /// Builds a `TypedToolCatalogEnv` from resolved `ToolSpec` definitions.
    #[must_use]
    pub fn new(tools: Vec<ToolSpec>, num_types: usize) -> Self {
        let mut name_trie = vec![PrefixNode {
            mask: ByteSet::EMPTY,
            edges: Vec::new(),
            tool_id: None,
        }];
        let mut max_params = 0usize;
        let mut max_handle = num_types;

        for tool in &tools {
            max_params = max_params.max(tool.params.len());
            if tool.return_type_id != NO_ID {
                max_handle = max_handle.max(tool.return_type_id as usize + 1);
            }
            if tool.required_handle_type_id != NO_ID {
                max_handle = max_handle.max(tool.required_handle_type_id as usize + 1);
            }

            let mut cur = 0usize;
            for &b in tool.name.as_bytes() {
                let next = name_trie[cur]
                    .edges
                    .iter()
                    .find(|&&(eb, _)| eb == b)
                    .map(|&(_, idx)| idx as usize);
                if let Some(n) = next {
                    cur = n;
                } else {
                    let idx = name_trie.len() as u32;
                    name_trie.push(PrefixNode {
                        mask: ByteSet::EMPTY,
                        edges: Vec::new(),
                        tool_id: None,
                    });
                    name_trie[cur].mask.insert(b);
                    name_trie[cur].edges.push((b, idx));
                    cur = idx as usize;
                }
            }
            name_trie[cur].tool_id = Some(tool.tool_id);
        }

        Self {
            tools,
            name_trie,
            active_tool: None,
            emitted_params: vec![false; max_params],
            handle_counts: vec![0u32; max_handle],
            trail: TrailArena::with_capacity(2048, 64, ToolOp::SelectTool { prev_tool: None }),
        }
    }

    /// Returns the total number of registered tools.
    #[inline]
    #[must_use]
    pub fn tool_count(&self) -> usize {
        self.tools.len()
    }

    /// Returns the tool definition for `tool_id`.
    #[inline]
    #[must_use]
    pub fn tool(&self, tool_id: u32) -> Option<&ToolSpec> {
        self.tools.get(tool_id as usize)
    }

    /// Returns the currently selected tool ID.
    #[inline]
    #[must_use]
    pub fn active_tool(&self) -> Option<u32> {
        self.active_tool
    }

    /// Returns the root state index of the tool-name prefix trie.
    #[inline]
    #[must_use]
    pub fn name_trie_root(&self) -> u32 {
        0
    }

    /// Returns the legal outgoing bytes from `trie_state` inside the tool-name prefix trie.
    #[inline]
    #[must_use]
    pub fn name_trie_allowed_bytes(&self, trie_state: u32) -> ByteSet {
        self.name_trie
            .get(trie_state as usize)
            .map_or(ByteSet::EMPTY, |n| n.mask)
    }

    /// Steps the tool-name prefix trie by one byte.
    #[inline]
    #[must_use]
    pub fn name_trie_step(&self, trie_state: u32, byte: u8) -> Option<u32> {
        let node = self.name_trie.get(trie_state as usize)?;
        if !node.mask.contains(byte) {
            return None;
        }
        node.edges
            .iter()
            .find(|&&(b, _)| b == byte)
            .map(|&(_, next)| next)
    }

    /// Returns the tool ID terminating at `trie_state` if eligible under currently bound handles.
    #[must_use]
    pub fn eligible_tool_at(&self, trie_state: u32) -> Option<u32> {
        let tid = self.name_trie.get(trie_state as usize)?.tool_id?;
        if self.is_tool_eligible(tid) {
            Some(tid)
        } else {
            None
        }
    }

    /// Returns true if all dependent handle preconditions for `tool_id` are currently satisfied.
    #[inline]
    #[must_use]
    pub fn is_tool_eligible(&self, tool_id: u32) -> bool {
        let Some(tool) = self.tools.get(tool_id as usize) else {
            return false;
        };
        if tool.required_handle_type_id == NO_ID {
            return true;
        }
        self.handle_counts
            .get(tool.required_handle_type_id as usize)
            .is_some_and(|&c| c > 0)
    }

    /// Returns all currently eligible tool names.
    #[must_use]
    pub fn eligible_tool_names(&self) -> Vec<&str> {
        self.tools
            .iter()
            .filter(|t| self.is_tool_eligible(t.tool_id))
            .map(|t| t.name.as_str())
            .collect()
    }

    /// Marks a capability handle type as bound in the current session.
    pub fn bind_handle(&mut self, type_id: u32) -> bool {
        if type_id == NO_ID {
            return false;
        }
        let idx = type_id as usize;
        if idx >= self.handle_counts.len() {
            return false;
        }
        self.handle_counts[idx] += 1;
        self.trail.push(ToolOp::BindHandle { type_id }, true);
        true
    }

    /// Selects a tool by name if it exists and satisfies dependent handle requirements.
    pub fn select_tool_by_name(&mut self, name: &str) -> bool {
        let mut cur = 0u32;
        for &b in name.as_bytes() {
            let Some(next) = self.name_trie_step(cur, b) else {
                return false;
            };
            cur = next;
        }
        let Some(tid) = self.eligible_tool_at(cur) else {
            return false;
        };
        self.select_tool(tid)
    }

    /// Selects an eligible tool by dense ID.
    pub fn select_tool(&mut self, tool_id: u32) -> bool {
        if !self.is_tool_eligible(tool_id) {
            return false;
        }
        let prev_tool = self.active_tool;
        self.active_tool = Some(tool_id);
        let param_len = self.tools[tool_id as usize].params.len();
        for flag in &mut self.emitted_params[..param_len] {
            *flag = false;
        }
        self.trail.push(ToolOp::SelectTool { prev_tool }, true);
        true
    }

    /// Returns un-emitted parameter keys legal for the currently active tool.
    #[must_use]
    pub fn remaining_param_keys(&self) -> Vec<&str> {
        let Some(tid) = self.active_tool else {
            return Vec::new();
        };
        let tool = &self.tools[tid as usize];
        tool.params
            .iter()
            .enumerate()
            .filter(|(i, _)| !self.emitted_params[*i])
            .map(|(_, p)| p.name.as_str())
            .collect()
    }

    /// Marks parameter `name` as emitted for the active tool.
    pub fn emit_param(&mut self, name: &str) -> Option<&ToolParamSpec> {
        let tid = self.active_tool?;
        let param_idx = self.tools[tid as usize]
            .params
            .iter()
            .position(|p| p.name == name)?;
        if self.emitted_params[param_idx] {
            return None;
        }
        self.emitted_params[param_idx] = true;
        self.trail.push(ToolOp::EmitParam { param_idx }, true);
        Some(&self.tools[tid as usize].params[param_idx])
    }

    /// Returns true if all required parameters of the active tool have been emitted.
    #[must_use]
    pub fn can_close_tool_call(&self) -> bool {
        let Some(tid) = self.active_tool else {
            return false;
        };
        self.tools[tid as usize]
            .params
            .iter()
            .enumerate()
            .all(|(i, p)| !p.required || self.emitted_params[i])
    }

    /// Completes the active tool invocation and binds its return handle if any.
    pub fn finish_tool_call(&mut self) -> bool {
        if !self.can_close_tool_call() {
            return false;
        }
        let tid = self.active_tool.expect("checked");
        let ret_ty = self.tools[tid as usize].return_type_id;
        let prev_emitted = self.emitted_params.clone();
        self.trail.push(
            ToolOp::ClearTool {
                prev_tool: Some(tid),
                prev_emitted,
            },
            true,
        );
        self.active_tool = None;
        if ret_ty != NO_ID && (ret_ty as usize) < self.handle_counts.len() {
            self.handle_counts[ret_ty as usize] += 1;
            self.trail
                .push(ToolOp::BindHandle { type_id: ret_ty }, false);
        }
        true
    }

    /// Forks the tool environment in `O(1)`.
    #[inline]
    pub fn fork(&mut self) -> BranchId {
        self.trail.fork()
    }

    /// Rolls back `steps` tool-catalog mutations.
    pub fn rollback(&mut self, steps: usize) -> usize {
        let active_tool = &mut self.active_tool;
        let emitted = &mut self.emitted_params;
        let handles = &mut self.handle_counts;
        self.trail.rollback_steps(steps, |op| match op {
            ToolOp::SelectTool { prev_tool } => {
                *active_tool = *prev_tool;
            }
            ToolOp::ClearTool {
                prev_tool,
                prev_emitted,
            } => {
                *active_tool = *prev_tool;
                emitted.copy_from_slice(prev_emitted);
            }
            ToolOp::EmitParam { param_idx } => {
                emitted[*param_idx] = false;
            }
            ToolOp::BindHandle { type_id } => {
                handles[*type_id as usize] = handles[*type_id as usize].saturating_sub(1);
            }
        })
    }

    /// Resets the environment to its initial empty session state.
    pub fn reset(&mut self) {
        self.trail.reset();
        self.active_tool = None;
        self.emitted_params.fill(false);
        self.handle_counts.fill(0);
    }
}

fn tool_spec_from_ir(module: &IrModule, t: &ToolDef) -> ToolSpec {
    let name = module.string(t.name_str).unwrap_or("").to_owned();
    let params = t
        .params
        .iter()
        .map(|p| ToolParamSpec {
            name: module.string(p.name_str).unwrap_or("").to_owned(),
            data_type: p.data_type,
            required: p.required,
            ref_type_id: p.ref_type_id,
            enum_values: p
                .enum_values
                .iter()
                .filter_map(|&ev| module.string(ev).map(str::to_owned))
                .collect(),
        })
        .collect();
    ToolSpec {
        tool_id: t.tool_id,
        name,
        return_type_id: t.return_type_id,
        required_handle_type_id: t.required_handle_type_id,
        params,
    }
}
