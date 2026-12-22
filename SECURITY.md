# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please report security issues privately through GitHub Security Advisories for
[`david-engelmann/trammel`](https://github.com/david-engelmann/trammel/security/advisories/new).
Do not open public issues for undisclosed vulnerabilities.

We aim to acknowledge reports within 72 hours and provide a remediation plan or
patched release as quickly as possible.

## Security Design Properties

- Core VM crates (`trammel-ir`, `trammel-bpe`, `trammel-env`, `trammel-vm`) compile with `#![forbid(unsafe_code)]`.
- All `TrammelIR v1` bytecode buffers verify a trailing Castagnoli CRC32C checksum and structural bounds before execution.
- `cargo deny check licenses advisories sources` runs in CI and inside `./scripts/verify_gate.sh`.
