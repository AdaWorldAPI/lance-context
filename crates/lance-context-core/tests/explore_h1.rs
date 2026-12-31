//! H1 of the exploration harness: branch thoughts, judge them with one
//! evaluator (NARS truth from evidence) into a register of CE64 words over W,
//! and refuse a verdict whose thought is gone or whose W0 is not this cycle's.
#![cfg(feature = "explore")]

use lance_context_core::exploration::{
    nars_evidence, truth_from_evidence, JudgeRefusal, Reason, Verdict, Verdicts,
};
use lance_graph_contract::alpha::{AlphaAddr, AlphaAllocation};
use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};
use lance_graph_contract::exploration::NarsTruth;
use lance_graph_thought_git::slots::{Eviction, Slot, SlotPool};
use lance_graph_thought_git::spaces::{row_bytes, Placement, ThoughtTables, SLOT};

const NARS: u32 = 7;
const W0_VERSION: u64 = 1;
/// The evidence byte: slot 5, byte 3 of a row.
const AT: usize = 5 * SLOT + 3;

fn base(n: u32) -> Vec<NodeRow> {
    (0..n)
        .map(|i| {
            let mut value = [0u8; 480];
            for (k, b) in value.iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(31).wrapping_add(k as u8);
            }
            NodeRow {
                key: NodeGuid::mint_for(TailVariant::V3, 0x0C0C_0000, 1, 2, 3, 4, 0x22, i + 1),
                edges: EdgeBlock::default(),
                value,
            }
        })
        .collect()
}

/// Set the evidence byte of `r` to `value`.
fn with(r: &NodeRow, value: u8) -> [u8; 512] {
    let mut b = row_bytes(r);
    b[AT] = value;
    b
}

/// A changed evidence byte that is even supports, odd contradicts; an
/// unchanged row is no evidence.
fn evidence(w0: &[u8; 512], row: &[u8; 512]) -> Option<bool> {
    (w0[AT] != row[AT]).then(|| row[AT].is_multiple_of(2))
}

fn lookup(w0: &[NodeRow]) -> impl Fn(AlphaAddr) -> Option<[u8; 512]> + '_ {
    move |addr| w0.iter().find(|r| r.key == addr).map(row_bytes)
}

fn addrs(w0: &[NodeRow]) -> Vec<AlphaAddr> {
    w0.iter().map(|r| r.key).collect()
}

/// FAILS IF: the counts do not become f = w⁺/w, c = w/(w+1), or an
/// unchanged thought is given a truth instead of "no evidence".
#[test]
fn a_thought_is_judged_by_its_evidence() {
    let w0 = base(4);
    let alloc = AlphaAllocation::over(&w0);
    let mut tt = ThoughtTables::over(&alloc, 1);
    let mut pool = SlotPool::new(Eviction::Fifo);
    let (t, _) = pool.branch(1, None).unwrap();
    let (quiet, _) = pool.branch(2, None).unwrap();
    for s in [t, quiet] {
        let table = tt.open_table().unwrap();
        tt.place(s, Placement::Table(table)).unwrap();
    }
    // Two supporting changes (even), one contradicting (odd), one row left alone.
    tt.write(t, w0[0].key, 1, &with(&w0[0], 0x40)).unwrap();
    tt.write(t, w0[1].key, 1, &with(&w0[1], 0x42)).unwrap();
    tt.write(t, w0[2].key, 1, &with(&w0[2], 0x41)).unwrap();

    let (verdict, _) = nars_evidence(&tt, lookup(&w0), t, &addrs(&w0), None, evidence);
    let Verdict::Truth {
        frequency,
        confidence,
    } = verdict
    else {
        panic!("{verdict:?}");
    };
    assert!((frequency - 2.0 / 3.0).abs() < 1e-6, "{frequency}");
    assert!((confidence - 0.75).abs() < 1e-6, "{confidence}");

    let (silent, _) = nars_evidence(&tt, lookup(&w0), quiet, &addrs(&w0), None, evidence);
    assert_eq!(silent, Verdict::Refused(Reason::NoEvidence));

    let unplaced = Slot {
        index: 9,
        generation: 0,
    };
    let (refused, _) = nars_evidence(&tt, lookup(&w0), unplaced, &addrs(&w0), None, evidence);
    assert_eq!(refused, Verdict::Refused(Reason::Unreadable));
}

/// FAILS IF: a prior is ignored, or revision moves frequency the wrong way.
#[test]
fn a_prior_is_fused_by_revision() {
    let evidence = truth_from_evidence(1, 3).unwrap();
    let prior = NarsTruth::new(1.0, 0.5);
    let fused = prior.revision(&evidence);
    assert!(fused.frequency > evidence.frequency && fused.frequency < prior.frequency);
    assert!(fused.confidence > evidence.confidence);
    assert!(truth_from_evidence(0, 0).is_none());
    assert!(truth_from_evidence(4, 3).is_none());
}

/// FAILS IF: a judgement is read after its slot was freed and reused, or a
/// judgement is lost while its thought is still live.
#[test]
fn a_judgement_dies_with_its_thought() {
    let w0 = base(4);
    let alloc = AlphaAllocation::over(&w0);
    let mut tt = ThoughtTables::over(&alloc, 1);
    let mut pool = SlotPool::new(Eviction::Fifo);
    let (old, _) = pool.branch(1, None).unwrap();
    let table = tt.open_table().unwrap();
    tt.place(old, Placement::Table(table)).unwrap();
    tt.write(old, w0[0].key, 1, &with(&w0[0], 0x40)).unwrap();

    let mut book = Verdicts::over(W0_VERSION, NARS);
    let (verdict, _) = nars_evidence(&tt, lookup(&w0), old, &addrs(&w0), None, evidence);
    book.record(old, W0_VERSION, verdict).unwrap();
    // Live: the verdict reads back.
    assert!(matches!(book.read(&pool, old), Ok(Verdict::Truth { .. })));

    // The thought is discarded and its slot reused by a new thought.
    tt.discard(old).unwrap();
    pool.free(old).unwrap();
    let (new, _) = pool.branch(2, None).unwrap();
    assert_eq!(new.index, old.index, "the slot is reused");
    assert_ne!(new.generation, old.generation);

    assert_eq!(book.read(&pool, old), Err(JudgeRefusal::StaleThought(old)));
    // The new thought at the same W has no verdict yet: the old generation's
    // word is not its verdict.
    assert_eq!(book.read(&pool, new), Err(JudgeRefusal::Missing));
}

/// FAILS IF: a verdict made against another W0 enters this cycle.
#[test]
fn a_verdict_against_another_w0_is_refused() {
    let mut book = Verdicts::over(W0_VERSION, NARS);
    let slot = Slot {
        index: 1,
        generation: 0,
    };
    assert_eq!(
        book.record(slot, W0_VERSION + 1, Verdict::Refused(Reason::NoEvidence)),
        Err(JudgeRefusal::OtherW0 {
            judged: W0_VERSION + 1,
            current: W0_VERSION
        })
    );
    assert_eq!(book.judged(), 0);
}
