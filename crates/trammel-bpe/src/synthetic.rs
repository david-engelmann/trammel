//! Deterministic synthetic 152,064-token BPE vocabulary generator for tests and benchmarks.

/// Default Qwen2.5-scale vocabulary size (152,064 tokens).
pub const DEFAULT_LARGE_VOCAB_SIZE: usize = 152_064;

/// Generates a deterministic synthetic byte-level BPE vocabulary mimicking real LLM tokenizers.
///
/// Includes:
/// - 16 zero-byte special/control tokens (including EOS)
/// - All 256 single-byte fallback tokens
/// - Code, SQL, JSON, punctuation, whitespace, numeric, and patch marker tokens
/// - Subword prefixes/suffixes across ASCII identifiers and multi-byte UTF-8 sequences
#[must_use]
pub fn generate_synthetic_vocab(size: usize) -> Vec<Vec<u8>> {
    let mut vocab = Vec::with_capacity(size);

    // Special empty tokens (representing EOS/BOS/PAD control slots).
    let special_count = size.min(16);
    for _ in 0..special_count {
        vocab.push(Vec::new());
    }

    // All 256 single-byte fallback tokens.
    for b in 0u8..=255 {
        if vocab.len() >= size {
            return vocab;
        }
        vocab.push(vec![b]);
    }

    // High-frequency programming, SQL, JSON, and patch-hunk tokens.
    let seed_tokens: &[&[u8]] = &[
        b"SELECT",
        b"SELECT ",
        b" SELECT ",
        b"FROM",
        b"FROM ",
        b" FROM ",
        b"WHERE",
        b"WHERE ",
        b"JOIN",
        b"JOIN ",
        b"INNER ",
        b"LEFT ",
        b"ON ",
        b"AS ",
        b"WITH ",
        b"AND ",
        b"OR ",
        b"GROUP BY ",
        b"ORDER BY ",
        b"LIMIT ",
        b"LIMIT",
        b"orders",
        b"users",
        b"events",
        b"accounts",
        b"order_id",
        b"user_id",
        b"amount",
        b"created_at",
        b"status",
        b"email",
        b"<<<<<<< SEARCH\n",
        b"=======\n",
        b">>>>>>> REPLACE\n",
        b"pub fn ",
        b"fn ",
        b"let ",
        b"mut ",
        b"return ",
        b"struct ",
        b"impl ",
        b"match ",
        b"for ",
        b"while ",
        b"if ",
        b"else ",
        b"def ",
        b"class ",
        b"import ",
        b"const ",
        b"async ",
        b"await ",
        b"true",
        b"false",
        b"null",
        b"\": \"",
        b"\", \"",
        b"\":",
        b"\": ",
        b"\n    ",
        b"\n        ",
        b"  ",
        b"    ",
        b"->",
        b"=>",
        b"::",
        b"==",
        b"!=",
        b"<=",
        b">=",
        b"&&",
        b"||",
        b"()",
        b"{}",
        b"[]",
        b"\");\n",
        b"tool",
        b"arguments",
        b"fetch_",
        b"list_",
        b"create_",
        b"update_",
        b"delete_",
        b"get_",
        b"handle",
        b"session_id",
        b"cursor",
        b"limit",
        b"query",
        b"filter",
        b".len()",
        b".iter()",
        b".map(",
        b".unwrap()",
        b"Result<",
        b"Option<",
        b"Vec<",
        b"String",
        b"self.",
        b"o.",
        b"u.",
    ];
    for &tok in seed_tokens {
        if vocab.len() >= size {
            return vocab;
        }
        vocab.push(tok.to_vec());
    }

    // Deterministic subword fragments covering varied lengths and prefixes.
    let prefixes: &[&[u8]] = &[
        b"", b" ", b"\n", b".", b"_", b"\"", b"(", b", ", b": ", b"/", b"-", b"get_", b"set_",
        b"is_", b"to_", b"sql_", b"db_", b"mcp_", b"req_", b"res_", b"ctx_", b"val_", b"id_",
    ];
    let syllables: &[&[u8]] = &[
        b"an", b"ar", b"at", b"be", b"ch", b"co", b"de", b"ed", b"en", b"er", b"es", b"ex", b"fi",
        b"in", b"is", b"it", b"le", b"li", b"lo", b"ma", b"me", b"ne", b"no", b"on", b"or", b"pa",
        b"pr", b"re", b"ro", b"se", b"si", b"st", b"ta", b"te", b"th", b"ti", b"to", b"tr", b"un",
        b"va", b"ve", b"wi", b"0", b"1", b"2", b"3", b"4", b"5", b"6", b"7", b"8", b"9", b"A",
        b"B", b"C", b"D", b"E", b"F", b"G", b"H", b"I", b"M", b"N", b"P", b"R", b"S", b"T", b"U",
        b"V",
    ];
    let suffixes: &[&[u8]] = &[
        b"", b"_", b"(", b")", b":", b",", b";", b"\"", b"\n", b" ", b"s", b"ed", b"ing", b"er",
        b"id", b"0", b"1", b"2", b"=", b".",
    ];

    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    while vocab.len() < size {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let p = prefixes[((state >> 16) as usize) % prefixes.len()];
        let s1 = syllables[((state >> 24) as usize) % syllables.len()];
        let s2 = syllables[((state >> 32) as usize) % syllables.len()];
        let s3_flag = (state >> 40) & 3;
        let suf = suffixes[((state >> 44) as usize) % suffixes.len()];
        let mut tok = Vec::with_capacity(p.len() + 8 + suf.len());
        tok.extend_from_slice(p);
        tok.extend_from_slice(s1);
        if s3_flag != 0 {
            tok.extend_from_slice(s2);
        }
        if s3_flag == 3 {
            let s3 = syllables[((state >> 50) as usize) % syllables.len()];
            tok.extend_from_slice(s3);
        }
        tok.extend_from_slice(suf);
        vocab.push(tok);
    }

    vocab
}
