//! Zero-allocation persistent version-tree undo trail (`INV-04`).

/// Opaque handle representing a forked speculative branch in a `TrailArena`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BranchId(pub u32);

#[derive(Debug, Clone)]
struct TrailNode<Op> {
    parent: u32,
    depth: u32,
    is_step_boundary: bool,
    op: Op,
}

#[derive(Debug, Clone, Copy)]
struct BranchEntry {
    head: u32,
    step_count: u32,
}

/// Sentinel root node index representing an empty trail.
const ROOT_NODE: u32 = 0;

/// Persistent version-tree undo trail supporting zero-allocation `O(1)` mutations,
/// `O(1)` `fork()`, `rollback(k)`, and LCA-based speculative branch switching.
///
/// Pre-reserving capacity via `with_capacity` ensures steady-state decode steps,
/// forks, and rollbacks perform zero heap allocations.
#[derive(Debug, Clone)]
pub struct TrailArena<Op> {
    nodes: Vec<TrailNode<Op>>,
    branches: Vec<BranchEntry>,
    active_branch: BranchId,
    redo_scratch: Vec<u32>,
}

impl<Op: Clone> TrailArena<Op> {
    /// Creates a new trail arena with preallocated capacity for `op_cap` mutations and `branch_cap` forks.
    #[must_use]
    pub fn with_capacity(op_cap: usize, branch_cap: usize, root_sentinel: Op) -> Self {
        let mut nodes = Vec::with_capacity(op_cap.saturating_add(1));
        nodes.push(TrailNode {
            parent: ROOT_NODE,
            depth: 0,
            is_step_boundary: true,
            op: root_sentinel,
        });
        let mut branches = Vec::with_capacity(branch_cap.max(1));
        branches.push(BranchEntry {
            head: ROOT_NODE,
            step_count: 0,
        });
        Self {
            nodes,
            branches,
            active_branch: BranchId(0),
            redo_scratch: Vec::with_capacity(64),
        }
    }

    /// Returns the currently active branch handle.
    #[inline]
    #[must_use]
    pub fn active_branch(&self) -> BranchId {
        self.active_branch
    }

    /// Returns the total mutation depth on the active branch.
    #[inline]
    #[must_use]
    pub fn current_depth(&self) -> u32 {
        let head = self.branches[self.active_branch.0 as usize].head;
        self.nodes[head as usize].depth
    }

    /// Returns the number of committed logical steps on the active branch.
    #[inline]
    #[must_use]
    pub fn step_count(&self) -> u32 {
        self.branches[self.active_branch.0 as usize].step_count
    }

    /// Returns the total number of trail nodes recorded across all live branches.
    #[inline]
    #[must_use]
    pub fn total_nodes(&self) -> usize {
        self.nodes.len() - 1
    }

    /// Returns the number of live branches (including the root branch `BranchId(0)`).
    #[inline]
    #[must_use]
    pub fn branch_count(&self) -> usize {
        self.branches.len()
    }

    /// Records a single reversible mutation onto the active branch in `O(1)`.
    #[inline]
    pub fn push(&mut self, op: Op, is_step_boundary: bool) {
        let b = &mut self.branches[self.active_branch.0 as usize];
        let parent = b.head;
        let depth = self.nodes[parent as usize].depth + 1;
        let idx = self.nodes.len() as u32;
        self.nodes.push(TrailNode {
            parent,
            depth,
            is_step_boundary,
            op,
        });
        b.head = idx;
        if is_step_boundary {
            b.step_count += 1;
        }
    }

    /// Forks the active branch in `O(1)` without copying any environment state.
    #[inline]
    pub fn fork(&mut self) -> BranchId {
        let cur = self.branches[self.active_branch.0 as usize];
        let id = BranchId(self.branches.len() as u32);
        self.branches.push(cur);
        id
    }

    /// Rolls back `steps` logical step boundaries on the active branch, invoking `undo` in reverse order.
    ///
    /// Returns the actual number of logical steps rolled back (clamped to `step_count()`).
    pub fn rollback_steps(&mut self, steps: usize, mut undo: impl FnMut(&Op)) -> usize {
        if steps == 0 {
            return 0;
        }
        let b = &mut self.branches[self.active_branch.0 as usize];
        let target_steps = steps.min(b.step_count as usize);
        let mut undone_steps = 0usize;
        let mut cur = b.head;
        while cur != ROOT_NODE && undone_steps < target_steps {
            let node = &self.nodes[cur as usize];
            undo(&node.op);
            if node.is_step_boundary {
                undone_steps += 1;
            }
            cur = node.parent;
        }
        b.head = cur;
        b.step_count -= undone_steps as u32;
        undone_steps
    }

    /// Switches active state to `target` by walking to the lowest common ancestor,
    /// invoking `apply(op, false)` to undo mutations on the current branch and
    /// `apply(op, true)` to replay mutations onto `target`.
    pub fn switch_branch(&mut self, target: BranchId, mut apply: impl FnMut(&Op, bool)) -> bool {
        let t_idx = target.0 as usize;
        if t_idx >= self.branches.len() {
            return false;
        }
        if target == self.active_branch {
            return true;
        }
        let mut a = self.branches[self.active_branch.0 as usize].head;
        let mut b = self.branches[t_idx].head;
        self.redo_scratch.clear();

        while self.nodes[a as usize].depth > self.nodes[b as usize].depth {
            let node = &self.nodes[a as usize];
            apply(&node.op, false);
            a = node.parent;
        }
        while self.nodes[b as usize].depth > self.nodes[a as usize].depth {
            self.redo_scratch.push(b);
            b = self.nodes[b as usize].parent;
        }
        while a != b {
            apply(&self.nodes[a as usize].op, false);
            a = self.nodes[a as usize].parent;
            self.redo_scratch.push(b);
            b = self.nodes[b as usize].parent;
        }
        while let Some(node_idx) = self.redo_scratch.pop() {
            apply(&self.nodes[node_idx as usize].op, true);
        }
        self.active_branch = target;
        true
    }

    /// Clears all recorded history back to an empty root branch (reusing allocated buffers).
    pub fn reset(&mut self) {
        self.nodes.truncate(1);
        self.branches.clear();
        self.branches.push(BranchEntry {
            head: ROOT_NODE,
            step_count: 0,
        });
        self.active_branch = BranchId(0);
        self.redo_scratch.clear();
    }
}
