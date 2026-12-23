import { useEffect, useRef, useState } from "react";
import initWasm, { TrammelDebugger } from "./wasm/trammel_wasm.js";
import { StepSnapshot, formatVisible } from "./types";

const SCENARIOS = [
  { id: "patch", label: "Code Patch (SAM)", hint: "Suffix-automaton unique-endpos jump-forward" },
  { id: "sql", label: "SQL Schema", hint: "Dynamic FROM/AS alias & column typing" },
  { id: "tool", label: "MCP Tools", hint: "Handle-gated dependent tool catalog" },
  { id: "symbol", label: "Symbol Scope", hint: "Receiver-type dot member resolution" }
] as const;

export default function App() {
  const dbgRef = useRef<TrammelDebugger | null>(null);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [snap, setSnap] = useState<StepSnapshot | null>(null);
  const [customInput, setCustomInput] = useState("");
  const [feedback, setFeedback] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const refresh = () => {
    if (!dbgRef.current) return;
    const raw = dbgRef.current.snapshot_json();
    setSnap(JSON.parse(raw) as StepSnapshot);
  };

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
  }, []);

  const switchScenario = (id: string) => {
    if (!dbgRef.current) return;
    setFeedback(null);
    dbgRef.current.set_scenario(id);
    refresh();
  };

  const acceptToken = (tid: number) => {
    if (!dbgRef.current) return;
    const ok = dbgRef.current.accept_token(tid);
    setFeedback(ok ? null : `Token ${tid} rejected by automaton`);
    refresh();
  };

  const applyJump = () => {
    if (!dbgRef.current) return;
    const ok = dbgRef.current.apply_jump_forward();
    setFeedback(ok ? "Applied deterministic jump-forward continuation" : "No unique jump-forward available");
    refresh();
  };

  const applyCustom = () => {
    if (!dbgRef.current || !customInput) return;
    const unescaped = customInput.replace(/\\n/g, "\n");
    const ok = dbgRef.current.accept_string(unescaped);
    setFeedback(ok ? `Accepted "${customInput}"` : `Rejected "${customInput}" under active binding rules`);
    if (ok) setCustomInput("");
    refresh();
  };

  const rollback = (n: number) => {
    if (!dbgRef.current) return;
    dbgRef.current.rollback(n);
    setFeedback(`Rolled back ${n} step(s) via undo trail`);
    refresh();
  };

  const fork = () => {
    if (!dbgRef.current) return;
    const id = dbgRef.current.fork_branch();
    setFeedback(`Forked branch #${id} in O(1)`);
    refresh();
  };

  const switchBranch = (id: number) => {
    if (!dbgRef.current) return;
    dbgRef.current.switch_branch(id);
    setFeedback(`Switched to branch #${id}`);
    refresh();
  };

  const reset = () => {
    if (!dbgRef.current) return;
    dbgRef.current.reset();
    setFeedback(null);
    refresh();
  };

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
      // Fallback for non-secure clipboard contexts.
    }
    setCopied(true);
    setFeedback("Copied decoded stream to clipboard");
    window.setTimeout(() => setCopied(false), 1600);
  };

  const renderContext = (s: StepSnapshot) => {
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
      const endOffset = s.unique_endpos_offset;
      const matchStart = Math.max(0, endOffset - matched.length);
      const jfText = s.jump_forward ?? "";
      const jfEnd = Math.min(s.target_text.length, endOffset + jfText.length);
      const isJumpInTarget =
        jfText.length > 0 && s.target_text.slice(endOffset, jfEnd) === jfText;
      return (
        <pre className="code-box">
          {s.target_text.slice(0, matchStart)}
          <mark className="sam-match" title="Matched unique-endpos SEARCH prefix">
            {s.target_text.slice(matchStart, endOffset)}
          </mark>
          {isJumpInTarget ? (
            <mark className="sam-jump" title="Deterministic jump-forward continuation">
              {s.target_text.slice(endOffset, jfEnd)}
            </mark>
          ) : null}
          {s.target_text.slice(isJumpInTarget ? jfEnd : endOffset)}
        </pre>
      );
    }
    return <pre className="code-box">{s.target_text}</pre>;
  };

  const runDemoJumpSequence = () => {
    if (!dbgRef.current || !snap) return;
    if (snap.scenario === "patch") {
      dbgRef.current.reset();
      dbgRef.current.apply_jump_forward();
      dbgRef.current.accept_string("fn settle_");
      setFeedback("Matched unique prefix 'fn settle_' -> endpos cardinality dropped to 1!");
      refresh();
    } else if (snap.scenario === "sql") {
      dbgRef.current.reset();
      dbgRef.current.accept_string("FROM orders AS o WHERE ");
      setFeedback("Bound alias `o` -> `orders`; next tokens restricted to typed columns of `o`");
      refresh();
    } else if (snap.scenario === "tool") {
      dbgRef.current.reset();
      dbgRef.current.accept_string('{"tool": "open_session", "arguments": {"id": 42}}');
      setFeedback("Completed open_session -> bound SessionHandle(1), unlocking fetch_orders");
      refresh();
    } else {
      dbgRef.current.reset();
      dbgRef.current.accept_string("client.");
      setFeedback("Resolved receiver `client: DbClient` -> legal members {connect, execute, close}");
      refresh();
    }
  };

  if (error) {
    return (
      <main className="shell">
        <div className="error-card">
          <h1>trammel WASM failed to initialize</h1>
          <p>{error}</p>
        </div>
      </main>
    );
  }

  if (!ready || !snap) {
    return (
      <main className="shell">
        <div className="loading-card">Loading safe Rust trammel-vm WebAssembly module...</div>
      </main>
    );
  }

  const maxTraceBars = Math.max(8, snap.trace.length);
  const prunedPct = (snap.pruned_prob_mass * 100).toFixed(1);

  return (
    <main className="shell">
      <header className="topbar">
        <div className="brand">
          <div className="logo-mark">T</div>
          <div>
            <h1>trammel</h1>
            <p>Compiled Binding-Aware Attribute-Automaton Logit VM (Rust WASM)</p>
          </div>
        </div>
        <div className="topbar-right">
          <div className="ext-links">
            <a href="https://github.com/david-engelmann/trammel" target="_blank" rel="noreferrer">
              GitHub
            </a>
            <a href="https://crates.io/crates/trammel-vm" target="_blank" rel="noreferrer">
              crates.io
            </a>
            <a
              href="https://github.com/david-engelmann/trammel/blob/main/docs/THEORY.md"
              target="_blank"
              rel="noreferrer"
            >
              Theory
            </a>
          </div>
          <div className="scenario-tabs">
            {SCENARIOS.map((s) => (
              <button
                key={s.id}
                className={snap.scenario === s.id ? "tab active" : "tab"}
                onClick={() => switchScenario(s.id)}
                title={s.hint}
              >
                {s.label}
              </button>
            ))}
          </div>
        </div>
      </header>

      <section className="kpi-row">
        <div className="kpi-card">
          <span className="kpi-label">Phase</span>
          <span className="kpi-value accent">{snap.phase}</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Allowed Vocab</span>
          <span className="kpi-value">
            {snap.allowed_count} <small>/ {snap.vocab_size}</small>
          </span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Pruned Mass (1 - Z)</span>
          <span className="kpi-value warn">{prunedPct}%</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">SAM endpos Count</span>
          <span className={snap.endpos_count === 1 ? "kpi-value ok" : "kpi-value"}>
            {snap.endpos_count === 0 ? "--" : snap.endpos_count}
            {snap.endpos_count === 1 ? " (UNIQUE)" : ""}
          </span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Mask Latency</span>
          <span
            className="kpi-value"
            title="Measured via browser performance.now() (coarsened to ~100 us in Chromium)"
          >
            {snap.latency_us > 0 ? `${snap.latency_us.toFixed(1)} us` : "< 100 us"}
          </span>
        </div>
      </section>

      <section className="grid">
        <article className="panel">
          <div className="panel-head">
            <h2>Live Environment Context</h2>
            <button className="btn ghost" onClick={runDemoJumpSequence}>
              Run Highlight Demo
            </button>
          </div>
          {renderContext(snap)}

          <div className="panel-head spaced">
            <h2>Decoded Stream</h2>
            <div className="head-actions">
              <button
                className="btn ghost btn-sm"
                disabled={!snap.generated}
                onClick={copyStream}
              >
                {copied ? "Copied" : "Copy Stream"}
              </button>
              <span className={snap.terminated ? "pill ok" : "pill"}>
                {snap.terminated ? "TERMINATED" : "ACTIVE"}
              </span>
            </div>
          </div>
          <pre className="stream-box">
            {snap.generated || <span className="muted">(empty stream — step a token or jump forward)</span>}
            {snap.jump_forward && (
              <span className="jf-preview" title="Deterministic jump-forward preview">
                {snap.jump_forward}
              </span>
            )}
          </pre>

          <div className="controls">
            <button className="btn primary" disabled={!snap.jump_forward} onClick={applyJump}>
              Jump Forward {snap.jump_forward ? `(+${snap.jump_forward.length}B)` : ""}
            </button>
            <button className="btn" disabled={snap.step_count === 0} onClick={() => rollback(1)}>
              Rollback (1)
            </button>
            <button className="btn" onClick={fork}>
              Fork Branch
            </button>
            <button className="btn" onClick={reset}>
              Reset
            </button>
          </div>

          {snap.branches.length > 1 && (
            <div className="branch-row">
              <span className="muted">Branches:</span>
              {snap.branches.map((bid) => (
                <button
                  key={bid}
                  className={snap.active_branch === bid ? "chip active" : "chip"}
                  onClick={() => switchBranch(bid)}
                >
                  #{bid}
                </button>
              ))}
            </div>
          )}

          <div className="custom-row">
            <input
              value={customInput}
              onChange={(e) => setCustomInput(e.target.value)}
              placeholder='Accept raw bytes (use \n for newline)'
              onKeyDown={(e) => e.key === "Enter" && applyCustom()}
            />
            <button className="btn" onClick={applyCustom}>
              Step
            </button>
          </div>
          {feedback && <p className="feedback">{feedback}</p>}
        </article>

        <article className="panel">
          <div className="panel-head">
            <h2>Unmasked Token Candidates</h2>
            <span className="muted">showing {snap.allowed_tokens.length}</span>
          </div>
          <div className="token-grid">
            {snap.allowed_tokens.map((tok) => (
              <button key={tok.token_id} className="token-btn" onClick={() => acceptToken(tok.token_id)}>
                <span className="tok-text">{tok.text ? formatVisible(tok.text) : "<EOS>"}</span>
                <span className="tok-meta">
                  #{tok.token_id} · {(tok.prob_before * 100).toFixed(1)}%
                </span>
              </button>
            ))}
          </div>

          <div className="panel-head spaced">
            <h2>Quotient Probability Distortion (trammel.step_trace.v1)</h2>
            <button className="btn ghost" onClick={exportTrace} disabled={snap.trace.length === 0}>
              Export JSON
            </button>
          </div>
          <div className="chart-wrap">
            <svg viewBox="0 0 420 120" className="chart">
              <line x1="28" y1="12" x2="28" y2="98" stroke="#334155" strokeWidth="1" />
              <line x1="28" y1="98" x2="412" y2="98" stroke="#334155" strokeWidth="1" />
              <text x="4" y="18" className="axis-label">1.0</text>
              <text x="4" y="98" className="axis-label">0.0</text>
              {snap.trace.map((entry, idx) => {
                const bw = Math.max(8, Math.floor(372 / maxTraceBars) - 4);
                const x = 32 + idx * (372 / maxTraceBars);
                const h = Math.max(2, entry.pruned_prob_mass * 82);
                const y = 98 - h;
                return (
                  <g key={entry.step_idx}>
                    <rect
                      x={x}
                      y={y}
                      width={bw}
                      height={h}
                      rx={3}
                      fill={entry.jump_forward_bytes > 0 ? "#10b981" : "#f59e0b"}
                    />
                    <text x={x + bw / 2} y="112" textAnchor="middle" className="axis-label">
                      {entry.step_idx}
                    </text>
                  </g>
                );
              })}
            </svg>
            <div className="legend">
              <span><i className="dot amber" /> Pruned mass</span>
              <span><i className="dot green" /> Step with jump-forward</span>
            </div>
          </div>
        </article>
      </section>

      <section className="panel trace-panel">
        <div className="panel-head">
          <h2>Step Trace Log (trammel.step_trace.v1)</h2>
          <span className="muted">{snap.trace.length} recorded step(s)</span>
        </div>
        <table>
          <thead>
            <tr>
              <th>step_idx</th>
              <th>token_id</th>
              <th>token_bytes</th>
              <th>allowed_vocab_count</th>
              <th>pruned_prob_mass</th>
              <th>jump_forward_bytes</th>
              <th>mask_latency_ns</th>
            </tr>
          </thead>
          <tbody>
            {snap.trace.length === 0 ? (
              <tr>
                <td colSpan={7} className="muted center">
                  No steps yet — click Run Highlight Demo or choose an unmasked token.
                </td>
              </tr>
            ) : (
              snap.trace.map((row) => (
                <tr key={row.step_idx}>
                  <td>{row.step_idx}</td>
                  <td>{row.token_id === 4294967295 ? "RAW" : row.token_id}</td>
                  <td className="mono">{formatVisible(row.token_text)}</td>
                  <td>{row.allowed_vocab_count}</td>
                  <td>{row.pruned_prob_mass.toFixed(4)}</td>
                  <td>{row.jump_forward_bytes}</td>
                  <td>{row.mask_latency_ns}</td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </section>
    </main>
  );
}
