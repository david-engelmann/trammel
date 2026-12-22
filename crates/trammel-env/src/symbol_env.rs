//! Undo-trail-backed polyglot module and receiver-type symbol scope environment.

use trammel_ir::{IrModule, MemberKind, NO_ID, TypeDef, TypeKind};

use crate::trail::{BranchId, TrailArena};

/// Resolved member definition on a type or module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemberSpec {
    /// Field or method identifier.
    pub name: String,
    /// Value type ID (for fields) or return type ID (for methods).
    pub type_id: u32,
    /// Field vs. method tag.
    pub kind: MemberKind,
    /// Ordered parameter type IDs for methods.
    pub param_type_ids: Vec<u32>,
}

/// Resolved type or module specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeSpec {
    /// Dense type ID.
    pub type_id: u32,
    /// Type or module name.
    pub name: String,
    /// Structural kind.
    pub kind: TypeKind,
    /// Exposed fields and methods.
    pub members: Vec<MemberSpec>,
}

#[derive(Debug, Clone)]
enum SymOp {
    PushScope,
    PopScope { bindings: Vec<(String, u32)> },
    Bind { scope_idx: usize, prev_len: usize },
}

/// Lexical scope and receiver-type member tracker supporting `O(1)` undo-trail rollback and fork.
#[derive(Debug, Clone)]
pub struct SymbolScopeEnv {
    types: Vec<TypeSpec>,
    scopes: Vec<Vec<(String, u32)>>,
    trail: TrailArena<SymOp>,
}

impl SymbolScopeEnv {
    /// Builds a `SymbolScopeEnv` from a `TrammelIR v1` module.
    #[must_use]
    pub fn from_ir(module: &IrModule) -> Self {
        let types: Vec<TypeSpec> = module
            .types
            .iter()
            .map(|t| type_spec_from_ir(module, t))
            .collect();
        Self::new(types)
    }

    /// Builds a `SymbolScopeEnv` from resolved `TypeSpec` definitions.
    #[must_use]
    pub fn new(types: Vec<TypeSpec>) -> Self {
        Self {
            types,
            scopes: vec![Vec::new()],
            trail: TrailArena::with_capacity(1024, 64, SymOp::PushScope),
        }
    }

    /// Pushes a nested lexical scope.
    pub fn push_scope(&mut self) {
        self.scopes.push(Vec::new());
        self.trail.push(SymOp::PushScope, true);
    }

    /// Pops the innermost lexical scope.
    pub fn pop_scope(&mut self) -> bool {
        if self.scopes.len() <= 1 {
            return false;
        }
        let bindings = self.scopes.pop().expect("len > 1 checked");
        self.trail.push(SymOp::PopScope { bindings }, true);
        true
    }

    /// Binds a symbol identifier to `type_id` in the innermost lexical scope.
    pub fn bind_symbol(&mut self, name: impl Into<String>, type_id: u32) -> bool {
        if (type_id as usize) >= self.types.len() {
            return false;
        }
        let scope_idx = self.scopes.len() - 1;
        let prev_len = self.scopes[scope_idx].len();
        self.scopes[scope_idx].push((name.into(), type_id));
        self.trail.push(
            SymOp::Bind {
                scope_idx,
                prev_len,
            },
            true,
        );
        true
    }

    /// Resolves a symbol identifier to its bound `type_id` (innermost binding wins).
    #[must_use]
    pub fn resolve_symbol(&self, name: &str) -> Option<u32> {
        for scope in self.scopes.iter().rev() {
            for (sym, tid) in scope.iter().rev() {
                if sym == name {
                    return Some(*tid);
                }
            }
        }
        None
    }

    /// Lists all visible symbols, optionally filtered by `expected_type_id`.
    #[must_use]
    pub fn visible_symbols(&self, expected_type_id: Option<u32>) -> Vec<&str> {
        let mut out = Vec::new();
        for scope in self.scopes.iter().rev() {
            for (sym, tid) in scope.iter().rev() {
                if expected_type_id.is_some_and(|exp| exp != NO_ID && exp != *tid) {
                    continue;
                }
                let s = sym.as_str();
                if !out.contains(&s) {
                    out.push(s);
                }
            }
        }
        out
    }

    /// Lists legal fields and methods on `receiver`'s type, optionally filtered by result type.
    #[must_use]
    pub fn legal_members(&self, receiver: &str, expected_type_id: Option<u32>) -> Vec<&str> {
        let Some(tid) = self.resolve_symbol(receiver) else {
            return Vec::new();
        };
        let Some(ty) = self.types.get(tid as usize) else {
            return Vec::new();
        };
        ty.members
            .iter()
            .filter(|m| expected_type_id.is_none_or(|exp| exp == NO_ID || exp == m.type_id))
            .map(|m| m.name.as_str())
            .collect()
    }

    /// Validates `receiver.member` and returns the member's type ID if legal.
    #[must_use]
    pub fn resolve_member(&self, receiver: &str, member: &str) -> Option<u32> {
        let tid = self.resolve_symbol(receiver)?;
        let ty = self.types.get(tid as usize)?;
        ty.members
            .iter()
            .find(|m| m.name == member)
            .map(|m| m.type_id)
    }

    /// Forks the symbol scope environment in `O(1)`.
    #[inline]
    pub fn fork(&mut self) -> BranchId {
        self.trail.fork()
    }

    /// Rolls back `steps` symbol-scope mutations.
    pub fn rollback(&mut self, steps: usize) -> usize {
        let scopes = &mut self.scopes;
        self.trail.rollback_steps(steps, |op| match op {
            SymOp::PushScope => {
                scopes.pop();
            }
            SymOp::PopScope { bindings } => {
                scopes.push(bindings.clone());
            }
            SymOp::Bind {
                scope_idx,
                prev_len,
            } => {
                scopes[*scope_idx].truncate(*prev_len);
            }
        })
    }

    /// Resets back to a single empty global scope.
    pub fn reset(&mut self) {
        self.trail.reset();
        self.scopes.clear();
        self.scopes.push(Vec::new());
    }
}

fn type_spec_from_ir(module: &IrModule, ty: &TypeDef) -> TypeSpec {
    let name = module.string(ty.name_str).unwrap_or("").to_owned();
    let members = ty
        .members
        .iter()
        .map(|m| MemberSpec {
            name: module.string(m.name_str).unwrap_or("").to_owned(),
            type_id: m.type_id,
            kind: m.kind,
            param_type_ids: m.param_type_ids.clone(),
        })
        .collect();
    TypeSpec {
        type_id: ty.type_id,
        name,
        kind: ty.kind,
        members,
    }
}
