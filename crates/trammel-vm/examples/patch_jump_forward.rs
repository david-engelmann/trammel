//! Runnable example demonstrating Suffix-Automaton unique-`endpos` jump-forward,
//! undo-trail `rollback(1)`, and exact quotient probability distortion.

use std::sync::Arc;

use trammel_bpe::VocabTrie;
use trammel_env::PatchBoundaryMode;
use trammel_vm::{TrammelVm, compute_pruned_prob_mass};

fn main() {
    let file_body = "\
fn process_order(order_id: u64) -> u64 {
    let fee = 10;
    order_id + fee
}

fn settle_order_unique(order_id: u64, amount: u64) -> u64 {
    let fee = 10;
    let net = amount.saturating_sub(fee);
    order_id ^ net
}
";

    let mut vocab: Vec<Vec<u8>> = vec![Vec::new()];
    for b in 0u8..=127 {
        vocab.push(vec![b]);
    }
    let trie = Arc::new(VocabTrie::from_tokens(&vocab));
    let files = vec![("src/orders.rs".to_owned(), file_body.to_owned())];
    let mut vm = TrammelVm::patch(
        Arc::clone(&trie),
        &files,
        0,
        PatchBoundaryMode::WholeLineSearch,
    );

    // 1. Opening marker is deterministic.
    let open = vm
        .find_jump_forward_string()
        .expect("opening marker is deterministic");
    println!("Jump 1 (opening marker, {}B): {:?}", open.len(), open);
    vm.accept_string(&open).expect("accept open marker");

    // 2. Shared line appears twice -> endpos cardinality is 2, no jump-forward yet.
    vm.accept_string("    let fee = 10;")
        .expect("accept shared line");
    println!(
        "After shared line: endpos_count={}, jump_forward={:?}",
        vm.endpos_count(),
        vm.find_jump_forward_string()
    );

    // 3. Roll back the shared line in O(1) via undo trail and match the unique anchor.
    assert_eq!(vm.rollback(1), 1);
    vm.accept_string("fn settle_")
        .expect("accept unique prefix");
    let jf = vm
        .find_jump_forward_string()
        .expect("unique endpos emits forced remainder of line");
    println!(
        "After unique prefix: endpos_count={}, unique_offset={:?}",
        vm.endpos_count(),
        vm.unique_endpos_offset()
    );
    println!("Jump 2 (unique-endpos line tail, {}B): {:?}", jf.len(), jf);

    // 4. Inspect bitmask cardinality and pruned probability mass under uniform logits.
    let mut mask = vec![0i32; vm.bitmask_i32_len()];
    let stats = vm.fill_next_token_bitmask(&mut mask).expect("fill bitmask");
    let logits = vec![0.0f32; vm.vocab_size()];
    let (z_valid, pruned) = compute_pruned_prob_mass(&logits, &mask);
    println!(
        "Bitmask: allowed={}/{}, z_valid={:.6}, pruned_prob_mass={:.6}",
        stats.allowed_vocab_count,
        vm.vocab_size(),
        z_valid,
        pruned
    );
}
