## Summary

- What changed and why?

## Invariant Checklist

- [ ] `./scripts/verify_gate.sh` passes locally
- [ ] Pure Rust VM crates keep `#![forbid(unsafe_code)]`
- [ ] ASCII-only source invariant preserved in `.rs`/`.ml`/`.mli`
- [ ] Relevant `CONTRACT.md` invariants updated in `docs/INVARIANTS.md`
- [ ] Any deviations or GPU-pending claims are labeled honestly in `docs/DEVIATIONS.md`
