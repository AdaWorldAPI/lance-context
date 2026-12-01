//! H2 of the exploration harness: one evaluator's verdicts are a register of
//! CE64 words over W. Certification decides; ACT-R only orders the
//! uncertified hypotheses. A register judged against another W0, or holding
//! a thought that is gone, is refused whole.
#![cfg(feature = "explore")]

use lance_context_core::exploration::{
    nars_evidence, snapshot, JudgeRefusal, Reason, SelectRefusal, Selection, Verdict, Verdicts,
};
use lance_graph_act_r::{witness_matches, Refusal as ActRefusal};
use lance_graph_contract::alpha::{AlphaAddr, AlphaAllocation};
use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};
use lance_graph_contract::epistemic_state5::Certification3;
use lance_graph_thought_git::slots::{Eviction, Slot, SlotPool};
use lance_graph_thought_git::spaces::{row_bytes, Placement, ThoughtTables, SLOT};

const NARS: u32 = 7;
const W0_VERSION: u64 = 1;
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

fn with(r: &NodeRow, value: u8) -> [u8; 512] {
    let mut b = row_bytes(r);
    b[AT] = value;
    b
}

fn evidence(w0: &[u8; 512], row: &[u8; 512]) -> Option<bool> {
    (w0[AT] != row[AT]).then(|| row[AT].is_multiple_of(2))
}

/// Three thoughts judged by NARS over one W0, at W 1, 2 and 3:
/// - W1: three supporting changes, f = 1, c = 0.75, expectation 0.875;
/// - W2: two supporting, one contradicting, expectation 0.625;
/// - W3: two contradicting, expectation below one half (ineligible).
struct Cycle {
    pool: SlotPool,
    book: Verdicts,
    slots: [Slot; 3],
}

fn cycle(w0: &[NodeRow]) -> Cycle {
    let alloc = AlphaAllocation::over(w0);
    let mut tt = ThoughtTables::over(&alloc, 1);
    let mut pool = SlotPool::new(Eviction::Fifo);
    let plan: [&[(usize, u8)]; 3] = [
        &[(0, 0x40), (1, 0x42), (2, 0x44)],
        &[(0, 0x40), (1, 0x42), (2, 0x41)],
        &[(0, 0x41), (1, 0x43)],
    ];
    let addrs: Vec<AlphaAddr> = w0.iter().map(|r| r.key).collect();
    let lookup = |addr: AlphaAddr| w0.iter().find(|r| r.key == addr).map(row_bytes);
    let mut book = Verdicts::over(W0_VERSION, NARS);
    let mut slots = [Slot {
        index: 0,
        generation: 0,
    }; 3];
    for (k, writes) in plan.into_iter().enumerate() {
        let (slot, _) = pool.branch(k as u32, None).unwrap();
        let table = tt.open_table().unwrap();
        tt.place(slot, Placement::Table(table)).unwrap();
        for &(row, v) in writes {
            tt.write(slot, w0[row].key, 1, &with(&w0[row], v)).unwrap();
        }
        let (verdict, _) = nars_evidence(&tt, lookup, slot, &addrs, None, evidence);
        book.record(slot, W0_VERSION, verdict).unwrap();
        slots[k] = slot;
    }
    Cycle { pool, book, slots }
}

/// FAILS IF: the word does not carry the thought's W, or the truth is not
/// the evidence's within the register's 1/255 quantization.
#[test]
fn each_verdict_is_a_ce64_word_at_its_w() {
    let w0 = base(4);
    let c = cycle(&w0);
    assert_eq!(c.book.judged(), 0b1110);
    for (k, &slot) in c.slots.iter().enumerate() {
        let word = c.book.word(slot.index).unwrap();
        assert_eq!(word.w_slot(), slot.index, "lane {k}");
    }
    let Verdict::Truth {
        frequency,
        confidence,
    } = c.book.read(&c.pool, c.slots[0]).unwrap()
    else {
        panic!("a truth");
    };
    assert!((frequency - 1.0).abs() <= 1.0 / 255.0, "{frequency}");
    assert!((confidence - 0.75).abs() <= 1.0 / 255.0, "{confidence}");
    // Absent is not zero: an unjudged lane has no word at all.
    assert_eq!(c.book.word(4), None);
}

/// FAILS IF: with nothing certified, ACT-R does not name the hypothesis with
/// the highest expectation, or names an ineligible one.
#[test]
fn nothing_certified_names_the_hypothesis_to_verify_next() {
    let w0 = base(4);
    let c = cycle(&w0);
    let Selection::VerifyNext(decision) = c
        .book
        .select(&c.pool, Certification3::Causes, W0_VERSION)
        .unwrap()
    else {
        panic!("nothing is certified yet");
    };
    assert_eq!(decision.lane, c.slots[0].index);
    // A proposal names its W0 and nothing more: the gate re-checks it.
    assert!(witness_matches(&decision, snapshot(W0_VERSION)));
    assert!(!witness_matches(&decision, snapshot(W0_VERSION + 1)));
}

/// FAILS IF: a certified thought is not the decision, or a ranking overrides
/// certification (W2 has the lower expectation and is still the one chosen).
#[test]
fn certification_replaces_the_ranking() {
    let w0 = base(4);
    let mut c = cycle(&w0);
    c.book
        .certify(&c.pool, c.slots[1], Certification3::Causes)
        .unwrap();
    assert_eq!(
        c.book.certified(Certification3::Causes),
        1 << c.slots[1].index
    );
    assert_eq!(
        c.book
            .select(&c.pool, Certification3::Causes, W0_VERSION)
            .unwrap(),
        Selection::Certified(c.slots[1].index)
    );
    // Certification changed only bits 61-63: truth and W are the same word.
    let word = c.book.word(c.slots[1].index).unwrap();
    assert_eq!(word.w_slot(), c.slots[1].index);
    assert!((word.confidence() - 0.75).abs() <= 1.0 / 255.0);
    // At another level nothing is certified.
    assert_eq!(c.book.certified(Certification3::Supports), 0);
}

/// FAILS IF: two certified thoughts are ranked instead of reported.
#[test]
fn two_certified_thoughts_are_a_contradiction() {
    let w0 = base(4);
    let mut c = cycle(&w0);
    for &s in &c.slots[..2] {
        c.book.certify(&c.pool, s, Certification3::Causes).unwrap();
    }
    let both = (1 << c.slots[0].index) | (1 << c.slots[1].index);
    assert_eq!(
        c.book
            .select(&c.pool, Certification3::Causes, W0_VERSION)
            .unwrap(),
        Selection::Contradiction(both)
    );
}

/// FAILS IF: a refusal can be certified.
#[test]
fn a_refusal_has_nothing_to_certify() {
    let mut pool = SlotPool::new(Eviction::Fifo);
    let (slot, _) = pool.branch(1, None).unwrap();
    let mut book = Verdicts::over(W0_VERSION, NARS);
    book.record(slot, W0_VERSION, Verdict::Refused(Reason::NoEvidence))
        .unwrap();
    assert_eq!(
        book.certify(&pool, slot, Certification3::Causes),
        Err(JudgeRefusal::NothingToCertify)
    );
    assert_eq!(book.certified(Certification3::Open), 0);
}

/// FAILS IF: a register judged against W0 v1 is arbitrated at W0 v2.
#[test]
fn a_register_judged_against_another_w0_is_refused() {
    let w0 = base(4);
    let c = cycle(&w0);
    let refused = c
        .book
        .select(&c.pool, Certification3::Causes, W0_VERSION + 1);
    assert!(
        matches!(
            refused,
            Err(SelectRefusal::Arbitration(
                ActRefusal::StaleCandidate { .. }
            ))
        ),
        "{refused:?}"
    );
}

/// FAILS IF: a lane whose slot was reused still enters the selection.
#[test]
fn a_reused_slot_refuses_the_register() {
    let w0 = base(4);
    let mut c = cycle(&w0);
    let gone = c.slots[1];
    c.pool.free(gone).unwrap();
    c.pool.branch(999, None).unwrap();
    assert_eq!(
        c.book.select(&c.pool, Certification3::Causes, W0_VERSION),
        Err(SelectRefusal::Stale(gone))
    );
}

/// FAILS IF: ACT-R names a hypothesis when none is eligible.
#[test]
fn no_eligible_hypothesis_names_nothing() {
    let mut pool = SlotPool::new(Eviction::Fifo);
    let (slot, _) = pool.branch(1, None).unwrap();
    let mut book = Verdicts::over(W0_VERSION, NARS);
    book.record(
        slot,
        W0_VERSION,
        Verdict::Truth {
            frequency: 0.0,
            confidence: 0.6,
        },
    )
    .unwrap();
    assert_eq!(
        book.select(&pool, Certification3::Causes, W0_VERSION),
        Err(SelectRefusal::Arbitration(ActRefusal::NoEligibleProduction))
    );
}

/// FAILS IF: slot index 0 (W0) is accepted as a thought.
#[test]
fn w0_is_never_a_thought_lane() {
    let mut book = Verdicts::over(W0_VERSION, NARS);
    let w0 = Slot {
        index: 0,
        generation: 0,
    };
    assert_eq!(
        book.record(w0, W0_VERSION, Verdict::Refused(Reason::NoEvidence)),
        Err(JudgeRefusal::NotALane(w0))
    );
}
