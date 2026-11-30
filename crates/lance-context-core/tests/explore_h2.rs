//! H2 of the exploration harness: judged thoughts become ACT-R candidates,
//! ACT-R proposes one, and a batch judged against another W0 is refused
//! whole. A proposal is never an admission.
#![cfg(feature = "explore")]

use lance_context_core::exploration::{
    candidates, nars_evidence, propose, snapshot, JudgeRefusal, JudgementKey, Judgements,
    ProposeRefusal, ThoughtEventId,
};
use lance_graph_act_r::{witness_matches, Refusal as ActRefusal};
use lance_graph_contract::alpha::{AlphaAddr, AlphaAllocation};
use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};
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

/// Three thoughts judged by NARS over one W0:
/// - thought 101: three supporting changes, f = 1, c = 0.75, expectation 0.875;
/// - thought 102: two supporting, one contradicting, expectation 0.625;
/// - thought 103: two contradicting, expectation below one half (ineligible).
struct Cycle {
    pool: SlotPool,
    book: Judgements,
    thoughts: Vec<(Slot, ThoughtEventId)>,
}

fn cycle(w0: &[NodeRow]) -> Cycle {
    let alloc = AlphaAllocation::over(w0);
    let mut tt = ThoughtTables::over(&alloc, 1);
    let mut pool = SlotPool::new(Eviction::Fifo);
    let plan: [(u32, &[(usize, u8)]); 3] = [
        (101, &[(0, 0x40), (1, 0x42), (2, 0x44)]),
        (102, &[(0, 0x40), (1, 0x42), (2, 0x41)]),
        (103, &[(0, 0x41), (1, 0x43)]),
    ];
    let mut thoughts = Vec::new();
    for (number, writes) in plan {
        let (slot, _) = pool.branch(number, None).unwrap();
        let table = tt.open_table().unwrap();
        tt.place(slot, Placement::Table(table)).unwrap();
        for &(row, v) in writes {
            tt.write(slot, w0[row].key, 1, &with(&w0[row], v)).unwrap();
        }
        thoughts.push((
            slot,
            ThoughtEventId {
                w0_version: W0_VERSION,
                thought: number,
            },
        ));
    }
    let addrs: Vec<AlphaAddr> = w0.iter().map(|r| r.key).collect();
    let lookup = |addr: AlphaAddr| w0.iter().find(|r| r.key == addr).map(row_bytes);
    let mut book = Judgements::over(W0_VERSION);
    for &(slot, _) in &thoughts {
        let key = JudgementKey {
            thought: slot,
            w0_version: W0_VERSION,
            evaluator: NARS,
        };
        book.record(nars_evidence(&tt, lookup, key, &addrs, None, evidence))
            .unwrap();
    }
    Cycle {
        pool,
        book,
        thoughts,
    }
}

/// FAILS IF: ACT-R does not choose the thought with the highest expectation,
/// an ineligible thought is chosen, or the decision maps to the wrong thought.
#[test]
fn the_best_judged_thought_is_proposed() {
    let w0 = base(4);
    let c = cycle(&w0);
    let batch = candidates(&c.book, &c.pool, NARS, &c.thoughts).unwrap();
    assert_eq!(
        batch.iter().map(|b| b.eligible).collect::<Vec<_>>(),
        [true, true, false]
    );
    assert!(
        (batch[0].utility - 0.875).abs() < 1e-6,
        "{}",
        batch[0].utility
    );
    assert!(
        (batch[1].utility - 0.625).abs() < 1e-6,
        "{}",
        batch[1].utility
    );

    let (decision, chosen) = propose(&c.book, &c.pool, NARS, &c.thoughts, W0_VERSION).unwrap();
    assert_eq!(chosen.thought, 101);
    assert_eq!(chosen.rollout_id(), "thought:1:101");
    // A proposal names its W0 and nothing more: the gate re-checks it.
    assert!(witness_matches(&decision, snapshot(W0_VERSION)));
    assert!(!witness_matches(&decision, snapshot(W0_VERSION + 1)));
}

/// FAILS IF: a batch judged against W0 v1 is arbitrated at W0 v2.
#[test]
fn a_batch_judged_against_another_w0_is_refused() {
    let w0 = base(4);
    let c = cycle(&w0);
    let refused = propose(&c.book, &c.pool, NARS, &c.thoughts, W0_VERSION + 1);
    assert!(
        matches!(
            refused,
            Err(ProposeRefusal::Arbitration(
                ActRefusal::StaleCandidate { .. }
            ))
        ),
        "{refused:?}"
    );
}

/// FAILS IF: a thought whose slot was reused still enters the batch.
#[test]
fn a_reused_slot_refuses_the_batch() {
    let w0 = base(4);
    let mut c = cycle(&w0);
    let (gone, _) = c.thoughts[1];
    c.pool.free(gone).unwrap();
    c.pool.branch(999, None).unwrap();
    assert_eq!(
        propose(&c.book, &c.pool, NARS, &c.thoughts, W0_VERSION),
        Err(ProposeRefusal::Judge(JudgeRefusal::StaleThought(gone)))
    );
}

/// FAILS IF: ACT-R proposes when no thought is eligible.
#[test]
fn no_eligible_thought_proposes_nothing() {
    let w0 = base(4);
    let c = cycle(&w0);
    let only_bad = &c.thoughts[2..];
    assert_eq!(
        propose(&c.book, &c.pool, NARS, only_bad, W0_VERSION).map(|(_, e)| e),
        Err(ProposeRefusal::Arbitration(
            ActRefusal::NoEligibleProduction
        ))
    );
}
