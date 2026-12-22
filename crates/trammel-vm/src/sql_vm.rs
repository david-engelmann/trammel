//! `SqlVm`: dynamic SQL `SELECT`/`FROM`/`JOIN`/`WHERE` alias and column-typing decoder.

use trammel_bpe::{ByteSet, CLASS_DIGIT, PrefixMatcher, VocabBitset, VocabTrie};
use trammel_env::{BranchId, RelationalSchemaEnv, TableSchema, TrailArena};
use trammel_ir::DataType;

#[derive(Debug, Clone)]
struct WordTrieNode {
    mask: ByteSet,
    edges: Vec<(u8, u32)>,
    terminal: Option<DataType>,
}

/// Compact prefix trie over dynamic string candidates valid at the current SQL slot.
#[derive(Debug, Clone, Default)]
struct WordTrie {
    nodes: Vec<WordTrieNode>,
}

impl WordTrie {
    fn from_typed_words(words: &[(String, DataType)]) -> Self {
        let mut nodes = vec![WordTrieNode {
            mask: ByteSet::EMPTY,
            edges: Vec::new(),
            terminal: None,
        }];
        for (w, dt) in words {
            let mut cur = 0usize;
            for &b in w.as_bytes() {
                let next = nodes[cur]
                    .edges
                    .iter()
                    .find(|&&(eb, _)| eb == b)
                    .map(|&(_, id)| id as usize);
                if let Some(n) = next {
                    cur = n;
                } else {
                    let id = nodes.len() as u32;
                    nodes.push(WordTrieNode {
                        mask: ByteSet::EMPTY,
                        edges: Vec::new(),
                        terminal: None,
                    });
                    nodes[cur].mask.insert(b);
                    nodes[cur].edges.push((b, id));
                    cur = id as usize;
                }
            }
            nodes[cur].terminal = Some(*dt);
        }
        Self { nodes }
    }

    fn from_words<S: AsRef<str>>(words: &[S]) -> Self {
        let typed: Vec<(String, DataType)> = words
            .iter()
            .map(|w| (w.as_ref().to_owned(), DataType::Any))
            .collect();
        Self::from_typed_words(&typed)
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
    fn terminal_type(&self, st: u32) -> Option<DataType> {
        self.nodes.get(st as usize).and_then(|n| n.terminal)
    }

    #[inline]
    fn is_terminal(&self, st: u32) -> bool {
        self.terminal_type(st).is_some()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SqlPhase {
    Literal {
        id: u8,
        pos: u8,
    },
    FromTable {
        trie_st: u32,
        after_space: bool,
    },
    JoinOrWhere {
        pos: u8,
    },
    JoinTable {
        trie_st: u32,
    },
    AliasStart,
    AliasBody {
        len: u8,
    },
    WhereCol {
        trie_st: u32,
        col_type: Option<DataType>,
    },
    WhereOp {
        col_type: DataType,
    },
    WhereIntVal {
        started: bool,
    },
    WhereTextVal {
        started: bool,
    },
    WhereBoolVal {
        choice: u8,
        pos: u8,
    },
    SelectCol {
        trie_st: u32,
    },
    Done,
}

#[derive(Debug, Clone)]
struct SqlSnapshot {
    phase: SqlPhase,
    current_table: String,
    current_ident: String,
    bound_table_count: usize,
    pending_alias_for_join: bool,
    selected_col_type: Option<DataType>,
}

#[derive(Debug, Clone)]
enum SqlTrailOp {
    Step {
        prev: SqlSnapshot,
        prev_env: RelationalSchemaEnv,
        prev_col_trie: WordTrie,
        prev_col_types: Vec<(String, DataType)>,
    },
}

const LIT_FROM: &[u8] = b"FROM ";
const LIT_JOIN: &[u8] = b" JOIN ";
const LIT_WHERE: &[u8] = b" WHERE ";
const LIT_SELECT: &[u8] = b" SELECT ";
const LIT_AS: &[u8] = b" AS ";
const LIT_TRUE: &[u8] = b"true";
const LIT_FALSE: &[u8] = b"false";

/// Dynamic SQL decoder enforcing table binding, alias resolution, and type-safe `WHERE` clauses.
///
/// Uses pipe/FROM-first SQL order (`FROM orders AS o JOIN users AS u WHERE o.amount > 100 SELECT o.id;`)
/// so every identifier and comparison literal in `SELECT` and `WHERE` is constrained by aliases bound
/// earlier in the same single left-to-right decode pass.
#[derive(Debug, Clone)]
pub struct SqlVm {
    env: RelationalSchemaEnv,
    table_trie: WordTrie,
    col_trie: WordTrie,
    col_types: Vec<(String, DataType)>,
    snap: SqlSnapshot,
    trail: TrailArena<SqlTrailOp>,
}

impl SqlVm {
    /// Creates a `SqlVm` over the supplied resolved table schemas.
    #[must_use]
    pub fn new(tables: Vec<TableSchema>) -> Self {
        let env = RelationalSchemaEnv::new(tables);
        let t_names: Vec<String> = env
            .visible_table_names()
            .into_iter()
            .map(str::to_owned)
            .collect();
        let table_trie = WordTrie::from_words(&t_names);
        let init = SqlSnapshot {
            phase: SqlPhase::Literal { id: 0, pos: 0 },
            current_table: String::new(),
            current_ident: String::new(),
            bound_table_count: 0,
            pending_alias_for_join: false,
            selected_col_type: None,
        };
        let trail = TrailArena::with_capacity(
            2048,
            64,
            SqlTrailOp::Step {
                prev: init.clone(),
                prev_env: env.clone(),
                prev_col_trie: WordTrie::default(),
                prev_col_types: Vec::new(),
            },
        );
        Self {
            env,
            table_trie,
            col_trie: WordTrie::default(),
            col_types: Vec::new(),
            snap: init,
            trail,
        }
    }

    /// Returns the underlying `RelationalSchemaEnv`.
    #[inline]
    #[must_use]
    pub fn env(&self) -> &RelationalSchemaEnv {
        &self.env
    }

    /// Returns true once the trailing `;` has been accepted.
    #[inline]
    #[must_use]
    pub fn is_terminated(&self) -> bool {
        self.snap.phase == SqlPhase::Done
    }

    /// Returns a human-readable phase label for diagnostics.
    #[must_use]
    pub fn phase_label(&self) -> &'static str {
        match self.snap.phase {
            SqlPhase::Literal { id: 0, .. } => "FROM_KW",
            SqlPhase::FromTable { .. } => "FROM_TABLE",
            SqlPhase::JoinTable { .. } => "JOIN_TABLE",
            SqlPhase::AliasStart | SqlPhase::AliasBody { .. } => "ALIAS_BIND",
            SqlPhase::JoinOrWhere { .. } => "CLAUSE_SELECT",
            SqlPhase::WhereCol { .. } => "WHERE_COLUMN",
            SqlPhase::WhereOp { .. } => "WHERE_OP",
            SqlPhase::WhereIntVal { .. } => "WHERE_NUM",
            SqlPhase::WhereTextVal { .. } => "WHERE_TEXT",
            SqlPhase::WhereBoolVal { .. } => "WHERE_BOOL",
            SqlPhase::SelectCol { .. } => "SELECT_COLUMN",
            SqlPhase::Literal { .. } => "KEYWORD",
            SqlPhase::Done => "DONE",
        }
    }

    /// Returns deterministic jump-forward bytes when a keyword literal is forced.
    #[must_use]
    pub fn find_jump_forward_bytes(&self) -> Option<Vec<u8>> {
        match self.snap.phase {
            SqlPhase::Literal { id, pos } => {
                let lit = literal_bytes(id)?;
                Some(lit[pos as usize..].to_vec())
            }
            SqlPhase::WhereBoolVal { choice: 1, pos } => Some(LIT_TRUE[pos as usize..].to_vec()),
            SqlPhase::WhereBoolVal { choice: 2, pos } => Some(LIT_FALSE[pos as usize..].to_vec()),
            _ => None,
        }
    }

    /// Advances the SQL VM by one token byte sequence.
    pub fn accept_bytes(&mut self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return self.is_terminated();
        }
        let mut cursor = self.snap.clone();
        let mut env_copy = self.env.clone();
        let mut col_trie = self.col_trie.clone();
        let mut col_types = self.col_types.clone();

        for &b in bytes {
            if !self.step_commit(&mut cursor, &mut env_copy, &mut col_trie, &mut col_types, b) {
                return false;
            }
        }
        let prev_env = self.env.clone();
        let prev_col_trie = self.col_trie.clone();
        let prev_col_types = self.col_types.clone();
        let prev = std::mem::replace(&mut self.snap, cursor);
        self.env = env_copy;
        self.col_trie = col_trie;
        self.col_types = col_types;
        self.trail.push(
            SqlTrailOp::Step {
                prev,
                prev_env,
                prev_col_trie,
                prev_col_types,
            },
            true,
        );
        true
    }

    /// Fills `out` with the exact bitset of legally continuable vocabulary tokens.
    pub fn fill_bitset(&self, trie: &VocabTrie, out: &mut VocabBitset) {
        let mut matcher = SqlMatcher { vm: self };
        trie.fill_bitset(&mut matcher, out);
    }

    /// Fills `out` using the brute-force full-vocabulary oracle (for `INV-02` testing).
    pub fn fill_bitset_oracle(&self, trie: &VocabTrie, out: &mut VocabBitset) {
        let mut matcher = SqlMatcher { vm: self };
        trie.fill_bitset_oracle(&mut matcher, out);
    }

    /// Forks the SQL VM in `O(1)`.
    #[inline]
    pub fn fork(&mut self) -> BranchId {
        self.trail.fork()
    }

    /// Rolls back `steps` committed tokens.
    pub fn rollback(&mut self, steps: usize) -> usize {
        let snap = &mut self.snap;
        let env = &mut self.env;
        let col_trie = &mut self.col_trie;
        let col_types = &mut self.col_types;
        self.trail.rollback_steps(steps, |op| match op {
            SqlTrailOp::Step {
                prev,
                prev_env,
                prev_col_trie,
                prev_col_types,
            } => {
                *snap = prev.clone();
                env.clone_from(prev_env);
                col_trie.clone_from(prev_col_trie);
                col_types.clone_from(prev_col_types);
            }
        })
    }

    /// Resets the VM to the initial `FROM ` prompt.
    pub fn reset(&mut self) {
        self.trail.reset();
        self.env.reset();
        self.col_trie = WordTrie::default();
        self.col_types.clear();
        self.snap = SqlSnapshot {
            phase: SqlPhase::Literal { id: 0, pos: 0 },
            current_table: String::new(),
            current_ident: String::new(),
            bound_table_count: 0,
            pending_alias_for_join: false,
            selected_col_type: None,
        };
    }

    fn rebuild_col_trie(env: &RelationalSchemaEnv) -> (WordTrie, Vec<(String, DataType)>) {
        let cols = env.legal_columns(None, None);
        let mut types = Vec::with_capacity(cols.len());
        for c in &cols {
            let dt = if let Some((a, name)) = c.split_once('.') {
                env.resolve_column_type(Some(a), name)
            } else {
                env.resolve_column_type(None, c)
            };
            types.push((c.clone(), dt.unwrap_or(DataType::Any)));
        }
        (WordTrie::from_typed_words(&types), types)
    }

    fn step_commit(
        &self,
        snap: &mut SqlSnapshot,
        env: &mut RelationalSchemaEnv,
        col_trie: &mut WordTrie,
        col_types: &mut Vec<(String, DataType)>,
        byte: u8,
    ) -> bool {
        match snap.phase {
            SqlPhase::Literal { id, pos } => {
                let Some(lit) = literal_bytes(id) else {
                    return false;
                };
                if byte != lit[pos as usize] {
                    return false;
                }
                let npos = pos + 1;
                if npos as usize == lit.len() {
                    snap.phase = match id {
                        0 => {
                            snap.current_table.clear();
                            SqlPhase::FromTable {
                                trie_st: 0,
                                after_space: false,
                            }
                        }
                        1 => {
                            snap.current_table.clear();
                            SqlPhase::JoinTable { trie_st: 0 }
                        }
                        2 => {
                            let (t, ty) = Self::rebuild_col_trie(env);
                            *col_trie = t;
                            *col_types = ty;
                            snap.current_ident.clear();
                            SqlPhase::WhereCol {
                                trie_st: 0,
                                col_type: None,
                            }
                        }
                        3 => {
                            let (t, ty) = Self::rebuild_col_trie(env);
                            *col_trie = t;
                            *col_types = ty;
                            snap.current_ident.clear();
                            SqlPhase::SelectCol { trie_st: 0 }
                        }
                        4 => {
                            snap.current_ident.clear();
                            SqlPhase::AliasStart
                        }
                        _ => SqlPhase::Done,
                    };
                } else {
                    snap.phase = SqlPhase::Literal { id, pos: npos };
                }
                true
            }
            SqlPhase::FromTable { trie_st, .. } => {
                if byte == b' ' && self.table_trie.is_terminal(trie_st) {
                    env.bind_table(&snap.current_table, None);
                    snap.bound_table_count += 1;
                    let (t, ty) = Self::rebuild_col_trie(env);
                    *col_trie = t;
                    *col_types = ty;
                    snap.phase = SqlPhase::JoinOrWhere { pos: 0 };
                    return true;
                }
                let Some(next) = self.table_trie.step(trie_st, byte) else {
                    return false;
                };
                snap.current_table.push(byte as char);
                snap.phase = SqlPhase::FromTable {
                    trie_st: next,
                    after_space: false,
                };
                true
            }
            SqlPhase::JoinTable { trie_st } => {
                if byte == b' ' && self.table_trie.is_terminal(trie_st) {
                    snap.pending_alias_for_join = true;
                    snap.current_ident.clear();
                    snap.phase = SqlPhase::Literal { id: 4, pos: 1 };
                    return true;
                }
                let Some(next) = self.table_trie.step(trie_st, byte) else {
                    return false;
                };
                snap.current_table.push(byte as char);
                snap.phase = SqlPhase::JoinTable { trie_st: next };
                true
            }
            SqlPhase::AliasStart => {
                if byte.is_ascii_alphabetic() || byte == b'_' {
                    snap.current_ident.push(byte as char);
                    snap.phase = SqlPhase::AliasBody { len: 1 };
                    true
                } else {
                    false
                }
            }
            SqlPhase::AliasBody { len } => {
                if byte == b' ' {
                    env.bind_table(&snap.current_table, Some(&snap.current_ident));
                    snap.bound_table_count += 1;
                    let (t, ty) = Self::rebuild_col_trie(env);
                    *col_trie = t;
                    *col_types = ty;
                    snap.phase = SqlPhase::JoinOrWhere { pos: 0 };
                    return true;
                }
                if len < 16 && (byte.is_ascii_alphanumeric() || byte == b'_') {
                    snap.current_ident.push(byte as char);
                    snap.phase = SqlPhase::AliasBody { len: len + 1 };
                    true
                } else {
                    false
                }
            }
            SqlPhase::JoinOrWhere { .. } => {
                if byte == b'A' {
                    snap.current_ident.clear();
                    snap.phase = SqlPhase::Literal { id: 4, pos: 2 };
                    true
                } else if byte == b'J' {
                    snap.phase = SqlPhase::Literal { id: 1, pos: 2 };
                    true
                } else if byte == b'W' {
                    snap.phase = SqlPhase::Literal { id: 2, pos: 2 };
                    true
                } else if byte == b'S' {
                    snap.phase = SqlPhase::Literal { id: 3, pos: 2 };
                    true
                } else {
                    false
                }
            }
            SqlPhase::WhereCol { trie_st, .. } => {
                if byte == b' ' && col_trie.is_terminal(trie_st) {
                    let dt = col_types
                        .iter()
                        .find(|(n, _)| n == &snap.current_ident)
                        .map_or(DataType::Any, |(_, dt)| *dt);
                    snap.selected_col_type = Some(dt);
                    snap.phase = SqlPhase::WhereOp { col_type: dt };
                    return true;
                }
                let Some(next) = col_trie.step(trie_st, byte) else {
                    return false;
                };
                snap.current_ident.push(byte as char);
                snap.phase = SqlPhase::WhereCol {
                    trie_st: next,
                    col_type: None,
                };
                true
            }
            SqlPhase::WhereOp { col_type } => match (col_type, byte) {
                (DataType::Int64 | DataType::Float64, b'=' | b'>' | b'<') => {
                    snap.phase = SqlPhase::WhereIntVal { started: false };
                    true
                }
                (DataType::Text, b'=') => {
                    snap.phase = SqlPhase::WhereTextVal { started: false };
                    true
                }
                (DataType::Bool, b'=') => {
                    snap.phase = SqlPhase::WhereBoolVal { choice: 0, pos: 0 };
                    true
                }
                (_, b'=') => {
                    snap.phase = SqlPhase::WhereIntVal { started: false };
                    true
                }
                _ => false,
            },
            SqlPhase::WhereIntVal { started } => {
                if !started && byte == b' ' {
                    return true;
                }
                if byte.is_ascii_digit() {
                    snap.phase = SqlPhase::WhereIntVal { started: true };
                    return true;
                }
                if started && byte == b';' {
                    snap.phase = SqlPhase::Done;
                    return true;
                }
                if started && byte == b' ' {
                    snap.phase = SqlPhase::Literal { id: 3, pos: 1 };
                    return true;
                }
                false
            }
            SqlPhase::WhereTextVal { started } => {
                if !started {
                    if byte == b' ' {
                        return true;
                    }
                    if byte == b'\'' {
                        snap.phase = SqlPhase::WhereTextVal { started: true };
                        return true;
                    }
                    return false;
                }
                if byte == b'\'' {
                    snap.phase = SqlPhase::Literal { id: 3, pos: 0 };
                    return true;
                }
                (0x20..=0x7e).contains(&byte)
            }
            SqlPhase::WhereBoolVal { choice, pos } => {
                if choice == 0 {
                    if byte == b' ' {
                        return true;
                    }
                    if byte == b't' {
                        snap.phase = SqlPhase::WhereBoolVal { choice: 1, pos: 1 };
                        return true;
                    }
                    if byte == b'f' {
                        snap.phase = SqlPhase::WhereBoolVal { choice: 2, pos: 1 };
                        return true;
                    }
                    return false;
                }
                let word = if choice == 1 { LIT_TRUE } else { LIT_FALSE };
                if byte == word[pos as usize] {
                    let npos = pos + 1;
                    if npos as usize == word.len() {
                        snap.phase = SqlPhase::Literal { id: 3, pos: 0 };
                    } else {
                        snap.phase = SqlPhase::WhereBoolVal { choice, pos: npos };
                    }
                    return true;
                }
                false
            }
            SqlPhase::SelectCol { trie_st } => {
                if byte == b';' && col_trie.is_terminal(trie_st) {
                    snap.phase = SqlPhase::Done;
                    return true;
                }
                let Some(next) = col_trie.step(trie_st, byte) else {
                    return false;
                };
                snap.current_ident.push(byte as char);
                snap.phase = SqlPhase::SelectCol { trie_st: next };
                true
            }
            SqlPhase::Done => false,
        }
    }
}

fn literal_bytes(id: u8) -> Option<&'static [u8]> {
    match id {
        0 => Some(LIT_FROM),
        1 => Some(LIT_JOIN),
        2 => Some(LIT_WHERE),
        3 => Some(LIT_SELECT),
        4 => Some(LIT_AS),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy)]
struct Cursor {
    phase: SqlPhase,
}

struct SqlMatcher<'a> {
    vm: &'a SqlVm,
}

impl PrefixMatcher for SqlMatcher<'_> {
    type State = Cursor;

    #[inline]
    fn initial_state(&mut self) -> Self::State {
        Cursor {
            phase: self.vm.snap.phase,
        }
    }

    fn allowed_bytes(&mut self, state: Self::State) -> ByteSet {
        match state.phase {
            SqlPhase::Literal { id, pos } => {
                literal_bytes(id).map_or(ByteSet::EMPTY, |lit| ByteSet::single(lit[pos as usize]))
            }
            SqlPhase::FromTable { trie_st, .. } | SqlPhase::JoinTable { trie_st } => {
                let mut s = self.vm.table_trie.allowed(trie_st);
                if self.vm.table_trie.is_terminal(trie_st) {
                    s.insert(b' ');
                }
                s
            }
            SqlPhase::AliasStart => {
                let mut s = ByteSet::range(b'a', b'z').union(ByteSet::range(b'A', b'Z'));
                s.insert(b'_');
                s
            }
            SqlPhase::AliasBody { len } => {
                let mut s = ByteSet::single(b' ');
                if len < 16 {
                    s = s
                        .union(ByteSet::range(b'a', b'z'))
                        .union(ByteSet::range(b'A', b'Z'))
                        .union(ByteSet::range(b'0', b'9'));
                    s.insert(b'_');
                }
                s
            }
            SqlPhase::JoinOrWhere { .. } => {
                let mut s = ByteSet::EMPTY;
                s.insert(b'A');
                s.insert(b'J');
                s.insert(b'W');
                s.insert(b'S');
                s
            }
            SqlPhase::WhereCol { trie_st, .. } => {
                let mut s = self.vm.col_trie.allowed(trie_st);
                if self.vm.col_trie.is_terminal(trie_st) {
                    s.insert(b' ');
                }
                s
            }
            SqlPhase::WhereOp { col_type } => {
                let mut s = ByteSet::single(b'=');
                if matches!(col_type, DataType::Int64 | DataType::Float64) {
                    s.insert(b'>');
                    s.insert(b'<');
                }
                s
            }
            SqlPhase::WhereIntVal { started } => {
                let mut s = ByteSet::range(b'0', b'9');
                if !started {
                    s.insert(b' ');
                } else {
                    s.insert(b' ');
                    s.insert(b';');
                }
                s
            }
            SqlPhase::WhereTextVal { started } => {
                if !started {
                    let mut s = ByteSet::single(b' ');
                    s.insert(b'\'');
                    s
                } else {
                    ByteSet::range(0x20, 0x7e)
                }
            }
            SqlPhase::WhereBoolVal { choice, pos } => match choice {
                0 => {
                    let mut s = ByteSet::single(b' ');
                    s.insert(b't');
                    s.insert(b'f');
                    s
                }
                1 => ByteSet::single(LIT_TRUE[pos as usize]),
                2 => ByteSet::single(LIT_FALSE[pos as usize]),
                _ => ByteSet::EMPTY,
            },
            SqlPhase::SelectCol { trie_st } => {
                let mut s = self.vm.col_trie.allowed(trie_st);
                if self.vm.col_trie.is_terminal(trie_st) {
                    s.insert(b';');
                }
                s
            }
            SqlPhase::Done => ByteSet::EMPTY,
        }
    }

    fn step_byte(&mut self, state: Self::State, byte: u8) -> Option<Self::State> {
        let next = match state.phase {
            SqlPhase::Literal { id, pos } => {
                let lit = literal_bytes(id)?;
                if byte != lit[pos as usize] {
                    return None;
                }
                let npos = pos + 1;
                if npos as usize == lit.len() {
                    match id {
                        0 => SqlPhase::FromTable {
                            trie_st: 0,
                            after_space: false,
                        },
                        1 => SqlPhase::JoinTable { trie_st: 0 },
                        2 => SqlPhase::WhereCol {
                            trie_st: 0,
                            col_type: None,
                        },
                        3 => SqlPhase::SelectCol { trie_st: 0 },
                        4 => SqlPhase::AliasStart,
                        _ => SqlPhase::Done,
                    }
                } else {
                    SqlPhase::Literal { id, pos: npos }
                }
            }
            SqlPhase::FromTable { trie_st, .. } => {
                if byte == b' ' && self.vm.table_trie.is_terminal(trie_st) {
                    SqlPhase::JoinOrWhere { pos: 0 }
                } else {
                    let n = self.vm.table_trie.step(trie_st, byte)?;
                    SqlPhase::FromTable {
                        trie_st: n,
                        after_space: false,
                    }
                }
            }
            SqlPhase::JoinTable { trie_st } => {
                if byte == b' ' && self.vm.table_trie.is_terminal(trie_st) {
                    SqlPhase::Literal { id: 4, pos: 1 }
                } else {
                    let n = self.vm.table_trie.step(trie_st, byte)?;
                    SqlPhase::JoinTable { trie_st: n }
                }
            }
            SqlPhase::AliasStart => {
                if byte.is_ascii_alphabetic() || byte == b'_' {
                    SqlPhase::AliasBody { len: 1 }
                } else {
                    return None;
                }
            }
            SqlPhase::AliasBody { len } => {
                if byte == b' ' {
                    SqlPhase::JoinOrWhere { pos: 0 }
                } else if len < 16 && (byte.is_ascii_alphanumeric() || byte == b'_') {
                    SqlPhase::AliasBody { len: len + 1 }
                } else {
                    return None;
                }
            }
            SqlPhase::JoinOrWhere { .. } => match byte {
                b'A' => SqlPhase::Literal { id: 4, pos: 2 },
                b'J' => SqlPhase::Literal { id: 1, pos: 2 },
                b'W' => SqlPhase::Literal { id: 2, pos: 2 },
                b'S' => SqlPhase::Literal { id: 3, pos: 2 },
                _ => return None,
            },
            SqlPhase::WhereCol { trie_st, .. } => {
                if byte == b' '
                    && let Some(dt) = self.vm.col_trie.terminal_type(trie_st)
                {
                    SqlPhase::WhereOp { col_type: dt }
                } else {
                    let n = self.vm.col_trie.step(trie_st, byte)?;
                    SqlPhase::WhereCol {
                        trie_st: n,
                        col_type: None,
                    }
                }
            }
            SqlPhase::WhereOp { col_type } => match (col_type, byte) {
                (DataType::Int64 | DataType::Float64, b'=' | b'>' | b'<') => {
                    SqlPhase::WhereIntVal { started: false }
                }
                (DataType::Text, b'=') => SqlPhase::WhereTextVal { started: false },
                (DataType::Bool, b'=') => SqlPhase::WhereBoolVal { choice: 0, pos: 0 },
                (_, b'=') => SqlPhase::WhereIntVal { started: false },
                _ => return None,
            },
            SqlPhase::WhereIntVal { started } => {
                if !started && byte == b' ' {
                    SqlPhase::WhereIntVal { started: false }
                } else if byte.is_ascii_digit() {
                    SqlPhase::WhereIntVal { started: true }
                } else if started && byte == b';' {
                    SqlPhase::Done
                } else if started && byte == b' ' {
                    SqlPhase::Literal { id: 3, pos: 1 }
                } else {
                    return None;
                }
            }
            SqlPhase::WhereTextVal { started } => {
                if !started {
                    if byte == b' ' {
                        SqlPhase::WhereTextVal { started: false }
                    } else if byte == b'\'' {
                        SqlPhase::WhereTextVal { started: true }
                    } else {
                        return None;
                    }
                } else if byte == b'\'' {
                    SqlPhase::Literal { id: 3, pos: 0 }
                } else if (0x20..=0x7e).contains(&byte) {
                    SqlPhase::WhereTextVal { started: true }
                } else {
                    return None;
                }
            }
            SqlPhase::WhereBoolVal { choice, pos } => match choice {
                0 if byte == b' ' => SqlPhase::WhereBoolVal { choice: 0, pos: 0 },
                0 if byte == b't' => SqlPhase::WhereBoolVal { choice: 1, pos: 1 },
                0 if byte == b'f' => SqlPhase::WhereBoolVal { choice: 2, pos: 1 },
                1 if byte == LIT_TRUE[pos as usize] => {
                    if pos as usize + 1 == LIT_TRUE.len() {
                        SqlPhase::Literal { id: 3, pos: 0 }
                    } else {
                        SqlPhase::WhereBoolVal {
                            choice: 1,
                            pos: pos + 1,
                        }
                    }
                }
                2 if byte == LIT_FALSE[pos as usize] => {
                    if pos as usize + 1 == LIT_FALSE.len() {
                        SqlPhase::Literal { id: 3, pos: 0 }
                    } else {
                        SqlPhase::WhereBoolVal {
                            choice: 2,
                            pos: pos + 1,
                        }
                    }
                }
                _ => return None,
            },
            SqlPhase::SelectCol { trie_st } => {
                if byte == b';' && self.vm.col_trie.is_terminal(trie_st) {
                    SqlPhase::Done
                } else {
                    let n = self.vm.col_trie.step(trie_st, byte)?;
                    SqlPhase::SelectCol { trie_st: n }
                }
            }
            SqlPhase::Done => return None,
        };
        Some(Cursor { phase: next })
    }

    #[inline]
    fn is_accepting_state(&mut self, _state: Self::State) -> bool {
        true
    }

    #[inline]
    fn universal_self_loop_classes(&mut self, state: Self::State) -> u16 {
        match state.phase {
            SqlPhase::WhereIntVal { started: true } => CLASS_DIGIT,
            _ => 0,
        }
    }

    #[inline]
    fn allows_empty_token(&mut self) -> bool {
        self.vm.is_terminated()
    }
}
