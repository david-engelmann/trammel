export interface TokenOption {
  token_id: number;
  text: string;
  prob_before: number;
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
