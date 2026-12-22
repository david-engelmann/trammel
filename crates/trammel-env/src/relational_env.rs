//! Undo-trail-backed SQL `SELECT`/`JOIN`/`CTE` alias and column-typing environment.

use trammel_ir::{DataType, IrModule, TableDef};

use crate::trail::{BranchId, TrailArena};

/// Column schema entry in a base table or dynamic CTE.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnSchema {
    /// Column name identifier.
    pub name: String,
    /// Logical data type.
    pub data_type: DataType,
    /// Whether NULL values are permitted.
    pub nullable: bool,
}

/// Table or CTE schema entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableSchema {
    /// Table or CTE identifier.
    pub name: String,
    /// Ordered column list.
    pub columns: Vec<ColumnSchema>,
}

#[derive(Debug, Clone)]
enum SqlOp {
    PushScope,
    PopScope {
        aliases: Vec<(String, usize)>,
        ctes: Vec<usize>,
    },
    BindAlias {
        scope_idx: usize,
        prev_len: usize,
    },
    DefineCte {
        scope_idx: usize,
        prev_cte_len: usize,
        table_idx: usize,
    },
    BindTableRef {
        scope_idx: usize,
        prev_len: usize,
    },
}

#[derive(Debug, Clone)]
struct QueryScope {
    /// Tables bound in FROM/JOIN (indices into `all_tables`).
    bound_tables: Vec<usize>,
    /// Explicit aliases `(alias_name, table_idx)`.
    aliases: Vec<(String, usize)>,
    /// CTE table indices declared within this scope.
    ctes: Vec<usize>,
}

/// Dynamic SQL schema scope engine enforcing alias resolution, CTE visibility, and column typing.
#[derive(Debug, Clone)]
pub struct RelationalSchemaEnv {
    base_table_count: usize,
    all_tables: Vec<TableSchema>,
    scopes: Vec<QueryScope>,
    trail: TrailArena<SqlOp>,
}

impl RelationalSchemaEnv {
    /// Builds a `RelationalSchemaEnv` from table definitions in a `TrammelIR v1` module.
    #[must_use]
    pub fn from_ir(module: &IrModule) -> Self {
        let tables: Vec<TableSchema> = module
            .tables
            .iter()
            .map(|t| table_schema_from_ir(module, t))
            .collect();
        Self::new(tables)
    }

    /// Builds a `RelationalSchemaEnv` from resolved `TableSchema` definitions.
    #[must_use]
    pub fn new(tables: Vec<TableSchema>) -> Self {
        let base_table_count = tables.len();
        Self {
            base_table_count,
            all_tables: tables,
            scopes: vec![QueryScope {
                bound_tables: Vec::new(),
                aliases: Vec::new(),
                ctes: Vec::new(),
            }],
            trail: TrailArena::with_capacity(1024, 64, SqlOp::PushScope),
        }
    }

    /// Pushes a nested subquery or CTE lexical scope onto the stack (`O(1)`).
    pub fn push_scope(&mut self) {
        self.scopes.push(QueryScope {
            bound_tables: Vec::new(),
            aliases: Vec::new(),
            ctes: Vec::new(),
        });
        self.trail.push(SqlOp::PushScope, true);
    }

    /// Pops the innermost query scope and records its entries on the undo trail.
    pub fn pop_scope(&mut self) -> bool {
        if self.scopes.len() <= 1 {
            return false;
        }
        let popped = self.scopes.pop().expect("len > 1 checked");
        self.trail.push(
            SqlOp::PopScope {
                aliases: popped.aliases,
                ctes: popped.ctes,
            },
            true,
        );
        true
    }

    /// Looks up a base table or currently visible CTE by name (innermost CTE shadows outer).
    #[must_use]
    pub fn find_table_index(&self, name: &str) -> Option<usize> {
        for scope in self.scopes.iter().rev() {
            for &cte_idx in scope.ctes.iter().rev() {
                if self.all_tables[cte_idx].name == name {
                    return Some(cte_idx);
                }
            }
        }
        (0..self.base_table_count).find(|&i| self.all_tables[i].name == name)
    }

    /// Declares a dynamic CTE (`WITH name AS (...)`) visible inside the active query scope.
    pub fn define_cte(&mut self, name: impl Into<String>, columns: Vec<ColumnSchema>) -> usize {
        let table_idx = self.all_tables.len();
        self.all_tables.push(TableSchema {
            name: name.into(),
            columns,
        });
        let scope_idx = self.scopes.len() - 1;
        let prev_cte_len = self.scopes[scope_idx].ctes.len();
        self.scopes[scope_idx].ctes.push(table_idx);
        self.trail.push(
            SqlOp::DefineCte {
                scope_idx,
                prev_cte_len,
                table_idx,
            },
            true,
        );
        table_idx
    }

    /// Binds a table or CTE into the active `FROM`/`JOIN` clause with an optional alias.
    pub fn bind_table(&mut self, table_name: &str, alias: Option<&str>) -> bool {
        let Some(table_idx) = self.find_table_index(table_name) else {
            return false;
        };
        let scope_idx = self.scopes.len() - 1;
        let prev_tbl_len = self.scopes[scope_idx].bound_tables.len();
        self.scopes[scope_idx].bound_tables.push(table_idx);
        self.trail.push(
            SqlOp::BindTableRef {
                scope_idx,
                prev_len: prev_tbl_len,
            },
            true,
        );

        let effective_alias = alias.unwrap_or(table_name);
        let prev_alias_len = self.scopes[scope_idx].aliases.len();
        self.scopes[scope_idx]
            .aliases
            .push((effective_alias.to_owned(), table_idx));
        self.trail.push(
            SqlOp::BindAlias {
                scope_idx,
                prev_len: prev_alias_len,
            },
            false,
        );
        true
    }

    /// Lists all visible table and CTE names available in `FROM`/`JOIN`.
    #[must_use]
    pub fn visible_table_names(&self) -> Vec<&str> {
        let mut out = Vec::new();
        for scope in self.scopes.iter().rev() {
            for &cte_idx in scope.ctes.iter().rev() {
                let n = self.all_tables[cte_idx].name.as_str();
                if !out.contains(&n) {
                    out.push(n);
                }
            }
        }
        for t in &self.all_tables[..self.base_table_count] {
            let n = t.name.as_str();
            if !out.contains(&n) {
                out.push(n);
            }
        }
        out
    }

    /// Resolves an alias to its bound table index (searching innermost scope outward).
    #[must_use]
    pub fn resolve_alias(&self, alias: &str) -> Option<usize> {
        for scope in self.scopes.iter().rev() {
            for (name, tbl_idx) in scope.aliases.iter().rev() {
                if name == alias {
                    return Some(*tbl_idx);
                }
            }
        }
        None
    }

    /// Lists all currently active alias names in scope.
    #[must_use]
    pub fn visible_aliases(&self) -> Vec<&str> {
        let mut out = Vec::new();
        for scope in self.scopes.iter().rev() {
            for (name, _) in scope.aliases.iter().rev() {
                let s = name.as_str();
                if !out.contains(&s) {
                    out.push(s);
                }
            }
        }
        out
    }

    /// Returns the logical type of a qualified (`alias.col`) or unqualified column in scope.
    #[must_use]
    pub fn resolve_column_type(&self, alias: Option<&str>, column: &str) -> Option<DataType> {
        if let Some(a) = alias {
            let tbl_idx = self.resolve_alias(a)?;
            return self.all_tables[tbl_idx]
                .columns
                .iter()
                .find(|c| c.name == column)
                .map(|c| c.data_type);
        }
        for scope in self.scopes.iter().rev() {
            for &tbl_idx in scope.bound_tables.iter().rev() {
                if let Some(col) = self.all_tables[tbl_idx]
                    .columns
                    .iter()
                    .find(|c| c.name == column)
                {
                    return Some(col.data_type);
                }
            }
        }
        None
    }

    /// Returns all legal column references (optionally filtered by alias and compatible type).
    #[must_use]
    pub fn legal_columns(&self, alias: Option<&str>, expected: Option<DataType>) -> Vec<String> {
        let mut out = Vec::new();
        let compat = |dt: DataType| expected.is_none_or(|exp| exp.is_compatible_with(dt));

        if let Some(a) = alias {
            if let Some(tbl_idx) = self.resolve_alias(a) {
                for col in &self.all_tables[tbl_idx].columns {
                    if compat(col.data_type) {
                        out.push(format!("{a}.{}", col.name));
                    }
                }
            }
            return out;
        }

        for scope in self.scopes.iter().rev() {
            for (a_name, tbl_idx) in scope.aliases.iter().rev() {
                for col in &self.all_tables[*tbl_idx].columns {
                    if compat(col.data_type) {
                        let q = format!("{a_name}.{}", col.name);
                        if !out.contains(&q) {
                            out.push(q);
                        }
                        if !out.contains(&col.name) {
                            out.push(col.name.clone());
                        }
                    }
                }
            }
        }
        out
    }

    /// Returns true if the column reference is valid and type-compatible in the current scope.
    #[must_use]
    pub fn is_valid_column(
        &self,
        alias: Option<&str>,
        column: &str,
        expected: Option<DataType>,
    ) -> bool {
        let Some(dt) = self.resolve_column_type(alias, column) else {
            return false;
        };
        expected.is_none_or(|exp| exp.is_compatible_with(dt))
    }

    /// Returns the number of nested query scopes currently active.
    #[inline]
    #[must_use]
    pub fn scope_depth(&self) -> usize {
        self.scopes.len()
    }

    /// Forks the SQL scope state in `O(1)`.
    #[inline]
    pub fn fork(&mut self) -> BranchId {
        self.trail.fork()
    }

    /// Rolls back `steps` SQL scope mutations via the undo trail.
    pub fn rollback(&mut self, steps: usize) -> usize {
        let scopes = &mut self.scopes;
        let all_tables = &mut self.all_tables;
        self.trail.rollback_steps(steps, |op| match op {
            SqlOp::PushScope => {
                scopes.pop();
            }
            SqlOp::PopScope { aliases, ctes } => {
                let bound_tables = aliases.iter().map(|(_, idx)| *idx).collect();
                scopes.push(QueryScope {
                    bound_tables,
                    aliases: aliases.clone(),
                    ctes: ctes.clone(),
                });
            }
            SqlOp::BindAlias {
                scope_idx,
                prev_len,
            } => {
                scopes[*scope_idx].aliases.truncate(*prev_len);
            }
            SqlOp::BindTableRef {
                scope_idx,
                prev_len,
            } => {
                scopes[*scope_idx].bound_tables.truncate(*prev_len);
            }
            SqlOp::DefineCte {
                scope_idx,
                prev_cte_len,
                table_idx,
            } => {
                scopes[*scope_idx].ctes.truncate(*prev_cte_len);
                if all_tables.len() > *table_idx {
                    all_tables.truncate(*table_idx);
                }
            }
        })
    }

    /// Resets scopes back to initial base catalog state.
    pub fn reset(&mut self) {
        self.trail.reset();
        self.all_tables.truncate(self.base_table_count);
        self.scopes.clear();
        self.scopes.push(QueryScope {
            bound_tables: Vec::new(),
            aliases: Vec::new(),
            ctes: Vec::new(),
        });
    }
}

fn table_schema_from_ir(module: &IrModule, tbl: &TableDef) -> TableSchema {
    let name = module.string(tbl.name_str).unwrap_or("").to_owned();
    let columns = tbl
        .columns
        .iter()
        .map(|c| ColumnSchema {
            name: module.string(c.name_str).unwrap_or("").to_owned(),
            data_type: c.data_type,
            nullable: c.nullable,
        })
        .collect();
    TableSchema { name, columns }
}
