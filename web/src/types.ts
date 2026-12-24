export interface TokenOption {
  token_id: number;
  text: string;
  prob_before: number;
  prob_after: number;
}

export interface TraceEntry {
  step_idx: number;
  token_id: number;
  token_text: string;
  allowed_vocab_count: number;
  pruned_prob_mass: number;
  jump_forward_bytes: number;
  mask_latency_ns: number;
}

export interface StepSnapshot {
  scenario: string;
  phase: string;
  generated: string;
  allowed_count: number;
  vocab_size: number;
  endpos_count: number;
  unique_endpos_offset: number | null;
  jump_forward: string | null;
  terminated: boolean;
  pruned_prob_mass: number;
  kl_nats: number;
  latency_us: number;
  step_count: number;
  active_branch: number;
  branches: number[];
  allowed_tokens: TokenOption[];
  trace: TraceEntry[];
  target_text: string;
}

export function formatVisible(text: string): string {
  return text.replace(/\n/g, "\\n").replace(/\t/g, "\\t").replace(/ /g, "\u00b7");
}

export function formatLatency(latencyUs: number): string {
  return latencyUs > 0 ? `${latencyUs.toFixed(1)} us` : "< 100 us";
}

export function klFromPruned(pruned: number): number {
  const z = 1 - pruned;
  return z > 1e-12 ? -Math.log(z) : 27.63;
}
