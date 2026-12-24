# Theory — `trammel`

This document formalizes the three mathematical mechanisms underpinning `trammel`:

1. **Linear-time Suffix Automaton `endpos` equivalence classes and unique-`endpos` multi-token jump-forward (`INV-03`).**
2. **Quotient probability distortion under context-sensitive logit masking (`trammel.step_trace.v1`).**
3. **Multi-terminal BPE prefix soundness with byte-class radix-trie pruning (`INV-02`) and persistent undo-trail complexity (`INV-04`).**

---

## 1. Suffix Automaton & Unique-`endpos` Jump-Forward

Let $T \in \Sigma^n$ be an indexed workspace file buffer over the byte alphabet $\Sigma = \{0,\dots,255\}$. Following Blumer et al. (1985), *The Smallest Automaton Recognizing the Subwords of a Text* (Theoretical Computer Science, 40:31–55), the minimal partial deterministic finite automaton (DAWG / Suffix Automaton) $\mathcal{A}(T)$ recognizing all substrings of $T$ satisfies:

- **State bound:** $|Q| \le 2n - 1$ (for $n \ge 2$).
- **Transition bound:** $|\delta| \le 3n - 4$ (for $n \ge 2$).
- **Construction time:** $O(n)$ online time via suffix-link propagation and state cloning.

### 1.1 `endpos` Equivalence Classes

For any non-empty substring $w$ of $T$, define:

$$\operatorname{endpos}_T(w) = \{ i \in \{1,\dots,n\} \mid T[i - |w| \dots i) = w \}.$$

Each state $q \in Q$ represents a maximal equivalence class of substrings sharing the same $\operatorname{endpos}$ set. After online construction, we compute $|\operatorname{endpos}_T(q)|$ and $p^*(q) = \min \operatorname{endpos}_T(q)$ in a single reverse topological pass over states ordered by $\operatorname{len}(q)$ (counting sort in $O(|Q|)$ time):

1. Every non-cloned state created at text index $i$ starts with count $1$ and $p^* = i + 1$.
2. Every cloned state starts with count $0$.
3. Processing states in strictly decreasing $\operatorname{len}(q)$ order, add `endpos_count[q]` into `endpos_count[link[q]]`.

### 1.2 Whole-Line `SEARCH` Sentinel Reduction

To guarantee that a `SEARCH` hunk matches complete lines starting at a line boundary (including line 0), `SuffixAutomatonFileEnv` in `WholeLineSearch` mode indexes:

$$\widehat{T} = \texttt{"\textbackslash n"} \cdot T.$$

Entering `SEARCH` initializes the automaton at state $\delta(q_0, \texttt{'\textbackslash n'})$. Therefore, a prefix $w$ is accepted iff $w$ occurs in $T$ immediately after either the start of the file or an existing newline byte, and $|\operatorname{endpos}_{\widehat{T}}(q)|$ counts **only** line-aligned occurrences.

### 1.3 Unique-`endpos` Jump-Forward Theorem

**Proposition (Deterministic Jump-Forward Optimality).** Suppose the active `SEARCH` cursor has consumed non-empty prefix $w$ reaching state $q$ with $|\operatorname{endpos}_{\widehat{T}}(q)| = 1$ and unique ending offset $p = p^*(q)$.

- **Mode `ExactAnchoredToEnd`:** If the hunk must extend to EOF, the suffix $\widehat{T}[p \dots |\widehat{T}|)$ is the *unique* legal continuation; emitting it in one jump-forward step strictly preserves exact language membership while reducing all remaining decode steps to $1$.
- **Mode `WholeLineSearch`:** Let $\ell(p)$ be the smallest index $\ge p$ immediately after a newline (or $|\widehat{T}|$). If $\widehat{T}[p-1] \ne \texttt{'\textbackslash n'}$, then no hunk terminator (`=======\n`) is legal prior to $\ell(p)$, so $\widehat{T}[p \dots \ell(p))$ is the *unique* longest forced continuation before the next line boundary. Once $\widehat{T}[p-1] = \texttt{'\textbackslash n'}$, closing the hunk and advancing to the next line are both legal, so jump-forward stops exactly at the boundary.

*Proof sketch.* Any alternative byte $b \ne \widehat{T}[p]$ yields $\operatorname{endpos}_{\widehat{T}}(w \cdot b) = \emptyset$, violating exact file match. In `WholeLineSearch`, stopping before $\ell(p)$ would end the hunk mid-line, violating whole-line alignment. Thus the emitted string is both sound (never rejects a valid completion) and maximal before the next genuine branch point. $\square$

---

## 2. Quotient Probability Distortion

Let $P(t \mid x_{<k})$ be the base model's next-token softmax distribution over vocabulary $V$ at decode step $k$, and let $V_k \subseteq V$ be the unmasked legal token set produced by `trammel`.

Define the **valid partition function** (surviving mass):

$$Z_{\text{valid}}^{(k)} = \sum_{t \in V_k} P(t \mid x_{<k}) \in (0, 1].$$

The **pruned probability mass** recorded in `trammel.step_trace.v1` is:

$$m_k = 1 - Z_{\text{valid}}^{(k)}.$$

The constrained (quotient) sampling distribution is $P_k^{\text{valid}}(t) = P(t \mid x_{<k}) / Z_{\text{valid}}^{(k)}$ for $t \in V_k$ and $0$ otherwise. Its exact Kullback–Leibler divergence from the unconstrained base distribution satisfies:

$$D_{\text{KL}}\!\left(P_k^{\text{valid}} \,\|\, P(\cdot \mid x_{<k})\right) = \sum_{t \in V_k} P_k^{\text{valid}}(t) \log \frac{1}{Z_{\text{valid}}^{(k)}} = -\log Z_{\text{valid}}^{(k)} = -\log(1 - m_k).$$

Numerically, `compute_pruned_prob_mass` computes $Z_{\text{valid}}^{(k)}$ in IEEE-754 `f64` using max-shift log-sum-exp so extreme logits do not overflow or underflow:

```
M = max_{t in V, finite} logit[t]
Z_valid = sum_{t in V_k} exp(logit[t] - M) / sum_{t in V} exp(logit[t] - M)
pruned_mass = clamp(1 - Z_valid, 0, 1)
```

### Diagnostic Interpretation

- Low $m_k$ with small $|V_k|$ indicates alignment between the model's prior and the active binding rule (context constraints are sharpening valid token selection).
- Repeatedly high $m_k$ (e.g., $m_k > 0.99$, $D_{\text{KL}} > 4.6\text{ nats}$) at non-boilerplate slots signals **prompt–schema mismatch**: the model assigns nearly all mass to identifiers, columns, or file lines absent from the live environment. Recording $(k, t_k, |V_k|, m_k, j_k, \tau_k)$ in `trammel.step_trace.v1` enables empirical analysis across real GPU decoders — validated on an NVIDIA Tesla T4 against `Qwen/Qwen2.5-Coder-0.5B-Instruct` in [`notebooks/trammel_colab_gpu_validation.ipynb`](../notebooks/trammel_colab_gpu_validation.ipynb) (`mean m_k = 0.354`, `max m_k = 0.708`, `23 -> 4` decode steps), with a 12-prompt aligned-vs-mismatched study staged in [`notebooks/trammel_colab_distortion_study.ipynb`](../notebooks/trammel_colab_distortion_study.ipynb).

---

## 3. BPE Multi-Terminal Prefix Soundness (`INV-02`)

For a byte-level BPE vocabulary $V \subset \Sigma^*$, token $t \in V$ is permitted at VM configuration $c$ iff:

- If $|t| = 0$ (special/EOS tokens), $c$ is currently terminated/accepting.
- If $|t| > 0$, feeding every byte of $t$ sequentially from $c$ follows valid transitions and ends in a live accepting configuration $c'$.

### Soundness of Byte-Class Subtree Skipping

Each node $u$ in `VocabTrie` stores two precomputed 8-bit masks:

- `edge_classes(u)`: classes $C$ such that **every** byte on the compressed edge entering $u$ belongs to $C$.
- `subtree_classes(u)`: classes $C$ such that **every** byte on all edges strictly beneath $u$ belongs to $C$.

If a matcher state $s$ reports class $C$ in `universal_self_loop_classes(s)`, it guarantees that:
1. $s$ is accepting/live, and
2. for every byte $b \in C$, $\delta(s, b) = s$ with zero side effects or stack mutations.

Therefore, by induction on edge length, any subtree rooted at $u$ with $C \in \text{subtree\_classes}(u)$ stays strictly inside $s$ for every descendant token, so bulk-ORing its precomputed sparse `(word_idx, bits)` mask sets the *exact* same bits as traversing every token byte-by-byte.

For `PatchVm::ReplaceBody` at `close_pos == 0`, note that `'>'` enters `close_pos = 1` (the `>>>>>>> REPLACE\n` closing prefix), so `CLASS_PRINTABLE_NO_NL` is intentionally *not* advertised as a self-loop class; only `CLASS_WHITESPACE` (which excludes `'>'`) is advertised. This guarantees exact agreement with the brute-force oracle verified in `inv02_bpe_multi_terminal_prefix_soundness_5000_splits`.

---

## 4. Persistent Version-Tree Undo Trail (`INV-04`)

`TrailArena<Op>` stores mutations in a pre-reserved flat vector of nodes `(parent, depth, is_step_boundary, op)` and branches `(head, step_count)`:

- `push(op, boundary)`: appends one node at `nodes.len()` and updates `branch.head` in $O(1)$ time with zero heap allocation once capacity is reserved.
- `fork()`: appends a copy of the 8-byte `BranchEntry` cursor in $O(1)$ time without cloning symbol tables, SQL scopes, or suffix automata.
- `rollback_steps(k)`: walks `parent` pointers back across `k` step boundaries, invoking `undo` in reverse mutation order ($O(1)$ per undone mutation).
- `switch_branch(target)`: advances the deeper pointer up to the lowest common ancestor (LCA) of the active and target branches, undoes mutations along `(active -> LCA)`, and replays mutations along `(LCA -> target)` in $O(\text{branch distance})$ time.

---

## References

- Blumer, A., Blumer, J., Haussler, D., Ehrenfeucht, A., Chen, M.-T., & Seiferas, J. (1985). *The smallest automaton recognizing the subwords of a text.* Theoretical Computer Science, 40, 31–55.
- Dong, Y., Ruan, C. F., Cai, Y., Lai, R., Xu, Z., Zhao, Y., & Chen, T. (2024). *XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models.* [arXiv:2411.15100](https://arxiv.org/abs/2411.15100).
- `llguidance` technical documentation, Guidance-AI: <https://github.com/guidance-ai/llguidance>.
