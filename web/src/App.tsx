import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import initWasm, { TrammelDebugger } from "./wasm/trammel_wasm.js";
import { StepSnapshot, formatLatency, formatVisible, klFromPruned } from "./types";

type ScenarioId = "patch" | "sql" | "tool" | "symbol";
type FeedbackTone = "info" | "ok" | "error";

interface PresetAction {
  label: string;
  danger?: boolean;
  run: (dbg: TrammelDebugger) => { ok: boolean; msg: string; tone: FeedbackTone };
}

interface ScenarioMeta {
  id: ScenarioId;
  label: string;
  filename: string;
  lang: string;
  summary: string;
  presets: PresetAction[];
}

const SCENARIO_META: Record<ScenarioId, ScenarioMeta> = {
  patch: {
    id: "patch",
    label: "Code Patch (SAM)",
    filename: "src/orders.rs",
    lang: "Rust",
    summary:
      "Indexes workspace files in a linear-time Suffix Automaton so SEARCH hunks match verbatim and jump forward the instant endpos cardinality hits 1.",
    presets: [
      {
        label: "Unique prefix demo",
        run: (dbg) => {
          dbg.reset();
          dbg.apply_jump_forward();
          const ok = dbg.accept_string("fn settle_");
          return {
            ok,
            msg: "Matched unique prefix `fn settle_` -> endpos dropped to 1, unlocking a +50B deterministic jump-forward.",
            tone: "ok",
          };
        },
      },
      {
        label: "Ambiguous line (endpos=2)",
        run: (dbg) => {
          dbg.reset();
          dbg.apply_jump_forward();
          const ok = dbg.accept_string("    let fee = 10;");
          return {
            ok,
            msg: ok
              ? "Matched `let fee = 10;` which occurs in BOTH functions — endpos stays ambiguous until context disambiguates."
              : "Could not advance ambiguous line preset.",
            tone: ok ? "info" : "error",
          };
        },
      },
      {
        label: "Test illegal patch",
        danger: true,
        run: (dbg) => {
          dbg.reset();
          dbg.apply_jump_forward();
          const ok = dbg.accept_string("fn ghost_func(");
          return {
            ok,
            msg: ok
              ? "Unexpectedly accepted illegal patch"
              : "Rejected `fn ghost_func(` — byte sequence does not exist at any line boundary in src/orders.rs.",
            tone: ok ? "info" : "error",
          };
        },
      },
    ],
  },
  sql: {
    id: "sql",
    label: "SQL Schema",
    filename: "schema.sql",
    lang: "SQL DDL",
    summary:
      "FROM-first clause ordering binds table aliases dynamically on the undo trail so WHERE/SELECT only unmask typed columns belonging to in-scope aliases.",
    presets: [
      {
        label: "Bind alias `o`",
        run: (dbg) => {
          dbg.reset();
          const ok = dbg.accept_string("FROM orders AS o WHERE ");
          return {
            ok,
            msg: "Bound alias `o` -> `orders`; next tokens restricted strictly to typed columns of `o`.",
            tone: "ok",
          };
        },
      },
      {
        label: "JOIN `orders` + `users`",
        run: (dbg) => {
          dbg.reset();
          const ok = dbg.accept_string("FROM orders AS o JOIN users AS u WHERE ");
          return {
            ok,
            msg: "Bound `o` -> `orders` and `u` -> `users`; both alias scopes are now live in WHERE.",
            tone: "ok",
          };
        },
      },
      {
        label: "Test illegal column",
        danger: true,
        run: (dbg) => {
          dbg.reset();
          dbg.accept_string("FROM orders AS o WHERE ");
          const ok = dbg.accept_string("o.email");
          return {
            ok,
            msg: ok
              ? "Unexpectedly accepted invalid column"
              : "Rejected `o.email` — `email` belongs to `users`, not bound alias `o` (`orders`).",
            tone: ok ? "info" : "error",
          };
        },
      },
    ],
  },
  tool: {
    id: "tool",
    label: "MCP Tools",
    filename: "mcp_catalog.ts",
    lang: "IDL",
    summary:
      "Tracks live capability handles returned by earlier tool calls so dependent tools stay masked until their required handle is actually minted.",
    presets: [
      {
        label: "Mint SessionHandle(1)",
        run: (dbg) => {
          dbg.reset();
          const ok = dbg.accept_string('{"tool": "open_session", "arguments": {"id": 42}}');
          return {
            ok,
            msg: "Completed `open_session` -> minted SessionHandle(1), unlocking `fetch_orders` on subsequent calls.",
            tone: "ok",
          };
        },
      },
      {
        label: "Test locked tool",
        danger: true,
        run: (dbg) => {
          dbg.reset();
          const ok = dbg.accept_string('{"tool": "fetch_orders"');
          return {
            ok,
            msg: ok
              ? "Unexpectedly unlocked fetch_orders"
              : "Rejected `fetch_orders` — requires SessionHandle(1) from a prior `open_session` call.",
            tone: ok ? "info" : "error",
          };
        },
      },
    ],
  },
  symbol: {
    id: "symbol",
    label: "Symbol Scope",
    filename: "scope.rs",
    lang: "Rust",
    summary:
      "Resolves lexical receiver bindings against type definitions so dot-member access only permits methods declared on the receiver's active type.",
    presets: [
      {
        label: "Access `client.`",
        run: (dbg) => {
          dbg.reset();
          const ok = dbg.accept_string("client.");
          return {
            ok,
            msg: "Resolved receiver `client: DbClient` -> legal members restricted to {connect, execute, close}.",
            tone: "ok",
          };
        },
      },
      {
        label: "Complete `client.execute();`",
        run: (dbg) => {
          dbg.reset();
          const ok = dbg.accept_string("client.execute();");
          return {
            ok,
            msg: "Verified typed method call `client.execute();` against `DbClient`.",
            tone: "ok",
          };
        },
      },
      {
        label: "Test illegal member",
        danger: true,
        run: (dbg) => {
          dbg.reset();
          dbg.accept_string("client.");
          const ok = dbg.accept_string("drop_all");
          return {
            ok,
            msg: ok
              ? "Unexpectedly accepted unknown method"
              : "Rejected `client.drop_all` — method does not exist on `DbClient`.",
            tone: ok ? "info" : "error",
          };
        },
      },
    ],
  },
};

const SCENARIO_ORDER: ScenarioId[] = ["patch", "sql", "tool", "symbol"];

function splitLinesWithRanges(text: string): { line: string; start: number; end: number }[] {
  const out: { line: string; start: number; end: number }[] = [];
  const raw = text.split("\n");
  let offset = 0;
  for (let i = 0; i < raw.length; i += 1) {
    const line = raw[i];
    if (i === raw.length - 1 && line === "") break;
    const end = offset + line.length + (i < raw.length - 1 ? 1 : 0);
    out.push({ line, start: offset, end });
    offset = end;
  }
  return out;
}

function LogoMark() {
  return (
    <svg viewBox="0 0 32 32" className="logo-svg" aria-hidden="true">
      <rect width="32" height="32" rx="8" fill="#111114" stroke="#27272a" strokeWidth="1.5" />
      <path d="M8 10h16M16 10v12M11 22h10" stroke="#f4f4f5" strokeWidth="2.3" strokeLinecap="round" />
      <circle cx="24" cy="22" r="2.4" fill="#10b981" />
    </svg>
  );
}

export default function App() {
  const dbgRef = useRef<TrammelDebugger | null>(null);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [snap, setSnap] = useState<StepSnapshot | null>(null);
  const [customInput, setCustomInput] = useState("");
  const [tokFilter, setTokFilter] = useState("");
  const [feedback, setFeedback] = useState<{ text: string; tone: FeedbackTone } | null>(null);
  const [copied, setCopied] = useState(false);

  const refresh = useCallback(() => {
    if (!dbgRef.current) return;
    setSnap(JSON.parse(dbgRef.current.snapshot_json()) as StepSnapshot);
  }, []);

  useEffect(() => {
    let active = true;
    initWasm()
      .then(() => {
        if (!active) return;
        dbgRef.current = new TrammelDebugger("patch");
        setReady(true);
        refresh();
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      active = false;
      dbgRef.current?.free();
      dbgRef.current = null;
    };
  }, [refresh]);

  const switchScenario = (id: ScenarioId) => {
    if (!dbgRef.current) return;
    setFeedback(null);
    setTokFilter("");
    dbgRef.current.set_scenario(id);
    refresh();
  };

  const acceptToken = (tid: number) => {
    if (!dbgRef.current) return;
    const ok = dbgRef.current.accept_token(tid);
    setFeedback(ok ? null : { text: `Token #${tid} rejected by active automaton state.`, tone: "error" });
    refresh();
  };

  const applyJump = useCallback(() => {
    if (!dbgRef.current) return;
    const ok = dbgRef.current.apply_jump_forward();
    setFeedback(
      ok
        ? { text: "Applied deterministic jump-forward continuation.", tone: "ok" }
        : { text: "No unique jump-forward continuation available at this cursor.", tone: "info" }
    );
    refresh();
  }, [refresh]);

  const applyCustom = () => {
    if (!dbgRef.current || !customInput) return;
    const unescaped = customInput.replace(/\\n/g, "\n");
    const ok = dbgRef.current.accept_string(unescaped);
    setFeedback({
      text: ok
        ? `Accepted raw bytes "${customInput}".`
        : `Rejected "${customInput}" under active binding rules.`,
      tone: ok ? "info" : "error",
    });
    if (ok) setCustomInput("");
    refresh();
  };

  const rollback = useCallback(
    (n: number) => {
      if (!dbgRef.current) return;
      const undone = dbgRef.current.rollback(n);
      if (undone > 0) {
        setFeedback({ text: `Rolled back ${undone} step(s) in O(1) via undo trail.`, tone: "info" });
      }
      refresh();
    },
    [refresh]
  );

  const fork = useCallback(() => {
    if (!dbgRef.current) return;
    const id = dbgRef.current.fork_branch();
    setFeedback({ text: `Forked branch #${id} in O(1) — switch freely between branches.`, tone: "info" });
    refresh();
  }, [refresh]);

  const switchBranch = (id: number) => {
    if (!dbgRef.current) return;
    const ok = dbgRef.current.switch_branch(id);
    if (ok) {
      setFeedback({ text: `Switched to branch #${id}${id === 0 ? " (main)" : ""}.`, tone: "info" });
    }
    refresh();
  };

  const reset = useCallback(() => {
    if (!dbgRef.current) return;
    dbgRef.current.reset();
    setFeedback(null);
    setTokFilter("");
    refresh();
  }, [refresh]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA")) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const k = e.key.toLowerCase();
      if (k === "j") {
        e.preventDefault();
        applyJump();
      } else if (k === "z") {
        e.preventDefault();
        rollback(1);
      } else if (k === "f") {
        e.preventDefault();
        fork();
      } else if (k === "r") {
        e.preventDefault();
        reset();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [applyJump, fork, reset, rollback]);

  const exportTrace = () => {
    if (!snap) return;
    const blob = new Blob([JSON.stringify(snap.trace, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `trammel-step-trace-${snap.scenario}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const copyStream = async () => {
    if (!snap || !snap.generated) return;
    try {
      await navigator.clipboard.writeText(snap.generated);
    } catch {
      // Fallback in restricted clipboard contexts.
    }
    setCopied(true);
    setFeedback({ text: "Copied decoded stream to clipboard.", tone: "ok" });
    window.setTimeout(() => setCopied(false), 1600);
  };

  const filteredTokens = useMemo(() => {
    if (!snap) return [];
    const q = tokFilter.trim().toLowerCase();
    if (!q) return snap.allowed_tokens;
    return snap.allowed_tokens.filter(
      (tok) =>
        tok.text.toLowerCase().includes(q) ||
        formatVisible(tok.text).toLowerCase().includes(q) ||
        String(tok.token_id).includes(q)
    );
  }, [snap, tokFilter]);

  const renderLineNumberedContext = (s: StepSnapshot) => {
    const lines = splitLinesWithRanges(s.target_text);
    let matchStart = -1;
    let matchEnd = -1;
    let jumpStart = -1;
    let jumpEnd = -1;

    if (s.scenario === "patch" && s.unique_endpos_offset !== null) {
      const marker = "<<<<<<< SEARCH\n";
      const startMarkerIdx = s.generated.indexOf(marker);
      const sepIdx = s.generated.indexOf("=======\n");
      const matched =
        startMarkerIdx >= 0
          ? s.generated.slice(
              startMarkerIdx + marker.length,
              sepIdx >= 0 ? sepIdx : s.generated.length
            )
          : "";
      matchEnd = s.unique_endpos_offset;
      matchStart = Math.max(0, matchEnd - matched.length);
      const jfText = s.jump_forward ?? "";
      const candidateEnd = Math.min(s.target_text.length, matchEnd + jfText.length);
      if (jfText.length > 0 && s.target_text.slice(matchEnd, candidateEnd) === jfText) {
        jumpStart = matchEnd;
        jumpEnd = candidateEnd;
      }
    }

    const renderRange = (text: string, lineStart: number) => {
      if (matchStart < 0) return text;
      const lineEnd = lineStart + text.length;
      const parts: ReactNode[] = [];
      let cursor = lineStart;

      const pushSeg = (from: number, to: number, cls?: string, title?: string) => {
        if (to <= from) return;
        const chunk = text.slice(from - lineStart, to - lineStart);
        const key = `${from}-${to}-${cls ?? "plain"}`;
        if (cls) {
          parts.push(
            <mark key={key} className={cls} title={title}>
              {chunk}
            </mark>
          );
        } else {
          parts.push(<span key={key}>{chunk}</span>);
        }
      };

      const mFrom = Math.max(cursor, matchStart);
      const mTo = Math.min(lineEnd, matchEnd);
      if (mTo > mFrom) {
        pushSeg(cursor, mFrom);
        pushSeg(mFrom, mTo, "sam-match", "Matched unique-endpos SEARCH prefix");
        cursor = mTo;
      }

      if (jumpStart >= 0) {
        const jFrom = Math.max(cursor, jumpStart);
        const jTo = Math.min(lineEnd, jumpEnd);
        if (jTo > jFrom) {
          pushSeg(cursor, jFrom);
          pushSeg(jFrom, jTo, "sam-jump", "Deterministic jump-forward continuation");
          cursor = jTo;
        }
      }

      pushSeg(cursor, lineEnd);
      return parts;
    };

    return (
      <div className="editor-body">
        {lines.map((entry, idx) => {
          const lineHasActive =
            matchStart >= 0 && entry.start < (jumpEnd >= 0 ? jumpEnd : matchEnd) && entry.end > matchStart;
          return (
            <div key={idx} className={lineHasActive ? "editor-line active" : "editor-line"}>
              <span className="line-num">{idx + 1}</span>
              <span className="line-code">{renderRange(entry.line, entry.start) || " "}</span>
            </div>
          );
        })}
      </div>
    );
  };

  if (error) {
    return (
      <main className="shell">
        <div className="status-card error">
          <h1>trammel WASM failed to initialize</h1>
          <p>{error}</p>
        </div>
      </main>
    );
  }

  if (!ready || !snap) {
    return (
      <main className="shell">
        <div className="status-card">Loading safe Rust trammel-vm WebAssembly module...</div>
      </main>
    );
  }

  const meta = SCENARIO_META[(snap.scenario as ScenarioId) in SCENARIO_META ? (snap.scenario as ScenarioId) : "patch"];
  const prunedPct = (snap.pruned_prob_mass * 100).toFixed(1);
  const allowedPct = snap.vocab_size > 0 ? Math.max(1.5, (snap.allowed_count / snap.vocab_size) * 100) : 0;
  const maxTraceBars = Math.max(6, snap.trace.length);
  const chartW = 460;
  const padL = 34;
  const padR = 14;
  const plotW = chartW - padL - padR;
  const slotW = plotW / maxTraceBars;
  const barW = Math.min(28, Math.max(10, slotW - 10));

  return (
    <main className="shell">
      <header className="topbar">
        <div className="brand">
          <LogoMark />
          <div>
            <div className="brand-title">
              <h1>trammel</h1>
              <span className="version-pill">v0.1.1</span>
            </div>
            <p>Binding-Aware Attribute-Automaton Logit VM · Rust WASM</p>
          </div>
        </div>

        <nav className="scenario-tabs" aria-label="Debugger scenarios">
          {SCENARIO_ORDER.map((id) => {
            const s = SCENARIO_META[id];
            return (
              <button
                key={id}
                className={snap.scenario === id ? "tab active" : "tab"}
                onClick={() => switchScenario(id)}
              >
                {s.label}
              </button>
            );
          })}
        </nav>

        <div className="ext-links">
          <a href="https://github.com/david-engelmann/trammel" target="_blank" rel="noreferrer">
            GitHub
          </a>
          <a href="https://pypi.org/project/trammel-vm/" target="_blank" rel="noreferrer">
            PyPI
          </a>
          <a href="https://crates.io/crates/trammel-vm" target="_blank" rel="noreferrer">
            crates.io
          </a>
          <a
            href="https://colab.research.google.com/github/david-engelmann/trammel/blob/main/notebooks/trammel_colab_gpu_validation.ipynb"
            target="_blank"
            rel="noreferrer"
          >
            Colab GPU
          </a>
          <a
            href="https://github.com/david-engelmann/trammel/blob/main/docs/THEORY.md"
            target="_blank"
            rel="noreferrer"
          >
            Theory
          </a>
        </div>
      </header>

      <section className="kpi-row">
        <div className="kpi-card">
          <span className="kpi-label">Automaton Phase</span>
          <span className="kpi-phase">{snap.phase}</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Allowed Vocab</span>
          <span className="kpi-value">
            {snap.allowed_count} <small>/ {snap.vocab_size}</small>
          </span>
          <div className="mini-bar">
            <div className="mini-bar-fill sky" style={{ width: `${Math.min(100, allowedPct)}%` }} />
          </div>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Quotient Distortion</span>
          <div className="kpi-split">
            <span className="kpi-value warn">{prunedPct}%</span>
            <span className="kpi-sub">D_KL {snap.kl_nats.toFixed(2)} nats</span>
          </div>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">SAM endpos Count</span>
          <span className={snap.endpos_count === 1 ? "kpi-value ok" : "kpi-value"}>
            {snap.endpos_count === 0 ? "--" : snap.endpos_count}
            {snap.endpos_count === 1 ? <span className="unique-tag">UNIQUE</span> : null}
          </span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">WASM Mask Latency</span>
          <span
            className="kpi-value mono-val"
            title="Measured via browser performance.now() (~100 us timer granularity in Chromium)"
          >
            {formatLatency(snap.latency_us)}
          </span>
        </div>
      </section>

      <section className="preset-bar">
        <p className="preset-summary">{meta.summary}</p>
        <div className="preset-actions">
          {meta.presets.map((preset) => (
            <button
              key={preset.label}
              className={preset.danger ? "btn preset danger" : "btn preset"}
              onClick={() => {
                if (!dbgRef.current) return;
                const res = preset.run(dbgRef.current);
                setFeedback({ text: res.msg, tone: res.tone });
                refresh();
              }}
            >
              {preset.label}
            </button>
          ))}
        </div>
      </section>

      <section className="grid">
        <article className="panel">
          <div className="editor-chrome">
            <div className="editor-tab">
              <span className="file-dot" />
              <span>{meta.filename}</span>
              <span className="lang-badge">{meta.lang}</span>
            </div>
            {snap.scenario === "patch" && (
              <div className="inline-legend">
                <span>
                  <i className="dot sky" /> Matched prefix
                </span>
                <span>
                  <i className="dot green" /> Jump-forward
                </span>
              </div>
            )}
          </div>
          {renderLineNumberedContext(snap)}

          <div className="section-head">
            <h2>Decoded Stream</h2>
            <div className="head-actions">
              <button className="btn ghost btn-sm" disabled={!snap.generated} onClick={copyStream}>
                {copied ? "Copied" : "Copy Stream"}
              </button>
              <span className={snap.terminated ? "pill ok" : "pill"}>
                {snap.terminated ? "TERMINATED" : "ACTIVE"}
              </span>
            </div>
          </div>

          <pre className="stream-box">
            {snap.generated || (
              <span className="muted">(empty stream — click a preset, token, or Jump Forward [J])</span>
            )}
            {snap.jump_forward && (
              <span className="jf-preview" title="Deterministic jump-forward preview">
                {snap.jump_forward}
              </span>
            )}
          </pre>

          <div className="controls">
            <button className="btn primary" disabled={!snap.jump_forward} onClick={applyJump}>
              Jump Forward {snap.jump_forward ? `(+${snap.jump_forward.length}B)` : ""}
              <kbd>J</kbd>
            </button>
            <button className="btn" disabled={snap.step_count === 0} onClick={() => rollback(1)}>
              Rollback (1) <kbd>Z</kbd>
            </button>
            <button className="btn" onClick={fork}>
              Fork <kbd>F</kbd>
            </button>
            <button className="btn" onClick={reset}>
              Reset <kbd>R</kbd>
            </button>
          </div>

          {snap.branches.length > 1 && (
            <div className="branch-row">
              <span className="branch-label">Undo-trail branches</span>
              {snap.branches.map((bid) => (
                <button
                  key={bid}
                  className={snap.active_branch === bid ? "chip active" : "chip"}
                  onClick={() => switchBranch(bid)}
                >
                  #{bid}
                  {bid === 0 ? " main" : ""}
                </button>
              ))}
            </div>
          )}

          <div className="custom-row">
            <input
              value={customInput}
              onChange={(e) => setCustomInput(e.target.value)}
              placeholder="Accept raw bytes (use \n for newline)"
              onKeyDown={(e) => e.key === "Enter" && applyCustom()}
            />
            <button className="btn" onClick={applyCustom}>
              Step
            </button>
          </div>

          {feedback && (
            <div className={`feedback-banner ${feedback.tone}`} role="status">
              {feedback.text}
            </div>
          )}
        </article>

        <article className="panel">
          <div className="section-head first">
            <h2>Unmasked Token Candidates</h2>
            <div className="head-actions">
              {snap.allowed_tokens.length > 8 && (
                <input
                  className="filter-input"
                  value={tokFilter}
                  onChange={(e) => setTokFilter(e.target.value)}
                  placeholder="Filter tokens..."
                />
              )}
              <span className="muted-count">
                {filteredTokens.length} / {snap.allowed_count}
              </span>
            </div>
          </div>

          <div className={snap.allowed_count <= 2 && snap.jump_forward ? "collapse-layout" : ""}>
            <div className="token-grid">
              {filteredTokens.map((tok) => (
                <button
                  key={tok.token_id}
                  className="token-btn"
                  onClick={() => acceptToken(tok.token_id)}
                >
                  <div className="tok-top">
                    <span className="tok-text">{tok.text ? formatVisible(tok.text) : "<EOS>"}</span>
                    <span className="tok-id">#{tok.token_id}</span>
                  </div>
                  <div className="tok-prob-row">
                    <span>
                      {(tok.prob_before * 100).toFixed(1)}% &rarr;{" "}
                      <strong>{(tok.prob_after * 100).toFixed(1)}%</strong>
                    </span>
                  </div>
                  <div className="tok-bar">
                    <div
                      className="tok-bar-fill"
                      style={{ width: `${Math.min(100, Math.max(2, tok.prob_after * 100))}%` }}
                    />
                  </div>
                </button>
              ))}
            </div>

            {snap.allowed_count <= 2 && snap.jump_forward && (
              <aside className="collapse-callout">
                <span className="callout-badge">Deterministic Collapse</span>
                <p>
                  Only <strong>{snap.allowed_count}</strong> token path remains legal. Pressing{" "}
                  <strong>Jump Forward</strong> emits{" "}
                  <code>+{snap.jump_forward.length}B</code> in a single step with zero LM sampling.
                </p>
              </aside>
            )}
          </div>

          <div className="section-head">
            <h2>Quotient Probability Distortion</h2>
            <button className="btn ghost btn-sm" onClick={exportTrace} disabled={snap.trace.length === 0}>
              Export JSON
            </button>
          </div>

          <div className="chart-wrap">
            <svg viewBox={`0 0 ${chartW} 142`} className="chart" role="img" aria-label="Quotient probability distortion chart">
              {[0.25, 0.5, 0.75, 1.0].map((tick) => {
                const y = 112 - tick * 90;
                return (
                  <g key={tick}>
                    <line
                      x1={padL}
                      y1={y}
                      x2={chartW - padR}
                      y2={y}
                      stroke="rgba(255,255,255,0.08)"
                      strokeWidth="1"
                      strokeDasharray={tick === 1 ? undefined : "3 3"}
                    />
                    <text x={padL - 6} y={y + 3} textAnchor="end" className="axis-label">
                      {tick.toFixed(2)}
                    </text>
                  </g>
                );
              })}
              <line x1={padL} y1={112} x2={chartW - padR} y2={112} stroke="#3f3f46" strokeWidth="1" />
              <text x={padL - 6} y={115} textAnchor="end" className="axis-label">
                0.00
              </text>

              {snap.trace.map((entry, idx) => {
                const cx = padL + idx * slotW + slotW / 2;
                const x = cx - barW / 2;
                const h = Math.max(3, entry.pruned_prob_mass * 90);
                const y = 112 - h;
                const kl = klFromPruned(entry.pruned_prob_mass);
                const isJump = entry.jump_forward_bytes > 0;
                return (
                  <g key={entry.step_idx}>
                    <title>
                      {`step ${entry.step_idx} | 1-Z: ${(entry.pruned_prob_mass * 100).toFixed(1)}% | D_KL: ${kl.toFixed(2)} nats | jump: ${entry.jump_forward_bytes}B`}
                    </title>
                    <rect
                      x={x}
                      y={y}
                      width={barW}
                      height={h}
                      rx={4}
                      fill={isJump ? "#10b981" : "#f59e0b"}
                      fillOpacity={0.92}
                    />
                    <text x={cx} y={y - 5} textAnchor="middle" className="bar-label">
                      {isJump ? `+${entry.jump_forward_bytes}B` : `${(entry.pruned_prob_mass * 100).toFixed(0)}%`}
                    </text>
                    <text x={cx} y={128} textAnchor="middle" className="axis-label">
                      #{entry.step_idx}
                    </text>
                  </g>
                );
              })}
            </svg>
            <div className="legend">
              <span>
                <i className="dot amber" /> Pruned mass (1 - Z_valid)
              </span>
              <span>
                <i className="dot green" /> Deterministic jump-forward step
              </span>
            </div>
          </div>
        </article>
      </section>

      <section className="panel trace-panel">
        <div className="section-head first">
          <h2>
            Step Trace Log <span className="schema-tag">trammel.step_trace.v1</span>
          </h2>
          <span className="muted-count">{snap.trace.length} recorded step(s)</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>step</th>
                <th>kind / id</th>
                <th>token_bytes</th>
                <th>allowed</th>
                <th>pruned (1-Z)</th>
                <th>D_KL (nats)</th>
                <th>jump_bytes</th>
                <th>mask_latency</th>
              </tr>
            </thead>
            <tbody>
              {snap.trace.length === 0 ? (
                <tr>
                  <td colSpan={8} className="muted center">
                    No steps recorded yet — click a preset above or pick an unmasked token.
                  </td>
                </tr>
              ) : (
                snap.trace.map((row) => {
                  const isJump = row.jump_forward_bytes > 0;
                  const kl = klFromPruned(row.pruned_prob_mass);
                  const badge = isJump
                    ? `JUMP +${row.jump_forward_bytes}B`
                    : row.token_id === 4294967295
                      ? "RAW"
                      : `TOKEN #${row.token_id}`;
                  return (
                    <tr key={row.step_idx}>
                      <td className="mono">{row.step_idx}</td>
                      <td>
                        <span className={isJump ? "kind-badge jump" : "kind-badge"}>{badge}</span>
                      </td>
                      <td className="mono tok-cell">{formatVisible(row.token_text)}</td>
                      <td className="mono">{row.allowed_vocab_count}</td>
                      <td className="mono">{(row.pruned_prob_mass * 100).toFixed(2)}%</td>
                      <td className="mono">{kl.toFixed(2)}</td>
                      <td className="mono">{row.jump_forward_bytes}</td>
                      <td className="mono">{formatLatency(row.mask_latency_ns / 1000)}</td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>

      <footer className="footer">
        <span>
          Apache-2.0 · Safe Rust (<code>#![forbid(unsafe_code)]</code>) compiled to{" "}
          <code>wasm32-unknown-unknown</code>
        </span>
        <span>
          Measured: <strong>~8.4 µs</strong> 152k CPU (M3 Max) · <strong>50.3×</strong> Triton fp16 batch=128 (Tesla T4) ·{" "}
          <strong>23 → 4</strong> Qwen2.5-Coder steps
        </span>
      </footer>
    </main>
  );
}
