//! P-LOOP: one exploration cycle, in memory, hot side to cold record and back.
//!
//! Hot side: three resident thoughts over one W0 (lance-graph-thought-git),
//! two evaluators judging each thought by reading it in place, their
//! disagreement as an xlog cube, ACT-R arbitration, the gate's witness check,
//! and an in-memory land (the chosen thought's rows become the next W0).
//!
//! Cold side: the cycle written as one GRPO group of rollout rows, read back
//! through `rollout_lanes`: one plane for the group, lanes read in place,
//! the same cube for the disagreement. No DataFusion, no JSON.
//!
//! The falsifier: the cold read must answer what the hot side computed.
#![cfg(feature = "explore")]

use chrono::{TimeZone, Utc};
use lance_context_core::rollout_lanes::{disagreements, Grade, RolloutLanes};
use lance_context_core::{RolloutRecord, ROLE_ASSISTANT, ROLE_GRADE};
use lance_graph_act_r::{
    arbitrate, witness_matches, Lanes, Refusal as ActRefusal, Snapshot, LANES,
};
use lance_graph_contract::alpha::AlphaAllocation;
use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};
use lance_graph_thought_git::slots::{Eviction, Slot, SlotPool};
use lance_graph_thought_git::spaces::{row_bytes, Placement, ThoughtTables, SLOT};

const E1: u32 = 101;
const E2: u32 = 102;
const ACCEPT: f32 = 1.0;
const REJECT: f32 = -0.5;
/// The decision's group key: one sealed W0 and its question.
const DECISION: &str = "w0-v1";
const W0_VERSION: u64 = 1;

/// The cold record's key for the thought at W `w`, landed from the W0 at
/// `W0_VERSION`. A thought has no id of its own: on the hot side it is its W
/// coordinate. This spelling exists only at the wire, because the cold
/// record's upstream schema keys a rollout by a string.
fn landed_key(w: u8) -> String {
    format!("w0-v{W0_VERSION}/w{w}")
}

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

fn thought(index: u8) -> Slot {
    Slot {
        index,
        generation: 0,
    }
}

fn changed(r: &NodeRow, slot: usize, x: u8) -> [u8; 512] {
    let mut b = row_bytes(r);
    b[slot * SLOT + 3] ^= x;
    b
}

/// E1 accepts a thought whose change on row 1 keeps the byte even, and a
/// thought that leaves row 1 alone. E2 accepts only a thought that leaves
/// row 1 alone. Both read the thought in place through `ThoughtTables::read`.
fn e1(tt: &ThoughtTables<'_>, w0: &[NodeRow], t: Slot) -> bool {
    let row = tt.read(t, w0[1].key).unwrap();
    row == row_bytes(&w0[1]) || row[5 * SLOT + 3].is_multiple_of(2)
}

fn e2(tt: &ThoughtTables<'_>, w0: &[NodeRow], t: Slot) -> bool {
    tt.read(t, w0[1].key).unwrap() == row_bytes(&w0[1])
}

fn grade(
    problem: &str,
    rollout: &str,
    seq: i32,
    grader: Option<&str>,
    reward: f32,
) -> RolloutRecord {
    RolloutRecord {
        id: format!("{problem}/{rollout}/{seq}"),
        rollout_id: rollout.to_owned(),
        problem_id: problem.to_owned(),
        dataset: None,
        sequence_order: seq,
        role: if grader.is_some() {
            ROLE_GRADE
        } else {
            ROLE_ASSISTANT
        }
        .to_owned(),
        created_at: Utc.timestamp_micros(1_700_000_000_000_000).unwrap(),
        content: None,
        content_type: "text/plain".to_owned(),
        model_input_string: None,
        model_output_string: None,
        rationale: None,
        problem_text: None,
        user_metadata: None,
        input_tokens: None,
        output_tokens: None,
        num_input_tokens: None,
        num_output_tokens: None,
        output_logprobs: None,
        input_logprobs: None,
        ref_logprobs: None,
        loss_mask: None,
        advantage: None,
        reward: Some(reward),
        raw_reward: None,
        grader_id: grader.map(str::to_owned),
        score: None,
        include_in_training: None,
        exclude_reason: None,
        policy_version: None,
        relationships: Vec::new(),
        binary_payload: None,
        payload_size: None,
        payload_checksum: None,
        artifact_type: None,
        metadata: None,
    }
}

/// The hot side's verdicts: (thought index, evaluator, accepted).
struct Hot {
    verdicts: Vec<(u8, u32, bool)>,
    chosen: u8,
}

fn reward_of(accepted: bool) -> f32 {
    if accepted {
        ACCEPT
    } else {
        REJECT
    }
}

/// (thought, evaluator) pairs, one relation of the cube.
type Pairs = Vec<(u32, u32)>;

fn split(verdicts: &[(u32, u32, bool)]) -> (Pairs, Pairs) {
    let pick = |want: bool| {
        verdicts
            .iter()
            .filter(|v| v.2 == want)
            .map(|&(t, e, _)| (t, e))
            .collect()
    };
    (pick(true), pick(false))
}

/// One hot cycle. Thought 1 is accepted by E1 and rejected by E2 (the
/// planted disagreement); thought 2 is accepted by both; thought 3 is
/// rejected by both.
fn hot_cycle(w0: &[NodeRow], tt: &mut ThoughtTables<'_>) -> Hot {
    for i in 1..=3u8 {
        let table = tt.open_table().unwrap();
        tt.place(thought(i), Placement::Table(table)).unwrap();
    }
    tt.write(thought(1), w0[1].key, 1, &changed(&w0[1], 5, 0x02))
        .unwrap();
    tt.write(thought(2), w0[2].key, 1, &changed(&w0[2], 6, 0x10))
        .unwrap();
    tt.write(thought(3), w0[1].key, 1, &changed(&w0[1], 5, 0x01))
        .unwrap();

    let mut verdicts = Vec::new();
    for i in 1..=3u8 {
        verdicts.push((i, E1, e1(tt, w0, thought(i))));
        verdicts.push((i, E2, e2(tt, w0, thought(i))));
    }
    // Planted, so the probe can fail: if the fixture stops disagreeing, the
    // disagreement assertions below no longer test anything.
    assert!(verdicts.contains(&(1, E1, true)) && verdicts.contains(&(1, E2, false)));

    // ACT-R proposes among the thoughts every evaluator accepted.
    let now = Snapshot {
        thought_address: 1,
        witness_version: 1,
    };
    // One lane per thought, at its W: the candidates are a mask over W.
    let mut utility = [0f32; LANES];
    let activation = [0f32; LANES];
    let (mut present, mut eligible) = (0u64, 0u64);
    for i in 1..=3u8 {
        let mine = || verdicts.iter().filter(|v| v.0 == i).map(|v| v.2);
        present |= 1 << i;
        if mine().all(|a| a) {
            eligible |= 1 << i;
        }
        utility[usize::from(i)] = mine().map(reward_of).sum();
    }
    let decision = arbitrate(
        now,
        &Lanes {
            present,
            eligible,
            evaluated_at: now,
            evaluated: present,
            utility: &utility,
            activation: &activation,
        },
    )
    .unwrap();
    // The gate: the proposal must still refer to the W0 it was judged on.
    assert!(witness_matches(&decision, now));
    let moved = Snapshot {
        thought_address: 1,
        witness_version: 2,
    };
    assert!(
        !witness_matches(&decision, moved),
        "a moved W0 must not admit the proposal"
    );
    let chosen = decision.lane;
    Hot { verdicts, chosen }
}

#[test]
fn one_cycle_reads_back_cold_as_it_was_computed_hot() {
    let w0 = base(4);
    let alloc = AlphaAllocation::over(&w0);
    let mut tt = ThoughtTables::over(&alloc, 1);
    // The slot pool issues the slots the cycle's thoughts live in.
    let mut pool = SlotPool::new(Eviction::Fifo);
    for i in 1..=3u8 {
        let (slot, _) = pool.branch(100 + u32::from(i), None).unwrap();
        assert_eq!(slot, thought(i));
    }
    let hot = hot_cycle(&w0, &mut tt);
    assert_eq!(
        hot.chosen, 2,
        "only thought 2 is accepted by both evaluators"
    );

    // Land in memory: the chosen thought's rows become the next W0. The
    // prediction error is what the next W0 reads differently from the
    // thought; for an in-memory land it must be nothing.
    let mut next_w0 = w0.clone();
    for r in next_w0.iter_mut() {
        let b = tt.read(thought(hot.chosen), r.key).unwrap();
        r.edges.as_bytes_mut().copy_from_slice(&b[16..32]);
        r.value.copy_from_slice(&b[32..512]);
    }
    let prediction_error: u32 = next_w0
        .iter()
        .map(|r| {
            let t = tt.read(thought(hot.chosen), r.key).unwrap();
            (0..32)
                .filter(|s| row_bytes(r)[s * SLOT..(s + 1) * SLOT] != t[s * SLOT..(s + 1) * SLOT])
                .count() as u32
        })
        .sum();
    assert_eq!(prediction_error, 0);
    assert_ne!(
        row_bytes(&next_w0[2]),
        row_bytes(&w0[2]),
        "the land changed W0"
    );

    // Hot disagreement, through the cube.
    let hot_v: Vec<(u32, u32, bool)> = hot
        .verdicts
        .iter()
        .map(|&(t, e, a)| (u32::from(t), e, a))
        .collect();
    let (acc, rej) = split(&hot_v);
    let hot_disagree = disagreements(&acc, &rej, E1, E2).unwrap();
    assert_eq!(hot_disagree, [1]);

    // Write the cycle as one GRPO group, plus an older decision the group
    // read must leave out.
    let name = landed_key;
    let mut records = Vec::new();
    for &(t, e, a) in &hot.verdicts {
        records.push(grade(
            DECISION,
            &name(t),
            1,
            Some(&format!("e{e}")),
            reward_of(a),
        ));
    }
    records.push(grade(
        DECISION,
        &name(hot.chosen),
        2,
        None,
        prediction_error as f32,
    ));
    records.push(grade("w0-v0", "t9", 1, Some("e101"), ACCEPT));
    records.push(grade("w0-v0", "t9", 1, Some("e102"), REJECT));
    let lanes = RolloutLanes::land("rollouts", &records).unwrap();

    // Cold read: the group, then the same cube over the table's own codes.
    let group = lanes.group(DECISION).unwrap();
    assert_eq!(group.len(), 7, "six grades and the land row");
    assert!(
        group.len() < lanes.len(),
        "the group read must exclude the other decision"
    );
    let codes = group.verdict_codes();
    let mut graders: Vec<u32> = codes.iter().map(|c| c.1).collect();
    graders.sort_unstable();
    graders.dedup();
    assert_eq!(graders.len(), 2);
    // Thoughts keep their codes; evaluators move to a disjoint range.
    let cold_v: Vec<(u32, u32, bool)> = codes
        .iter()
        .map(|&(t, e, r)| (t, 1000 + e, r > 0))
        .collect();
    let (acc, rej) = split(&cold_v);
    let cold_disagree: Vec<String> =
        disagreements(&acc, &rej, 1000 + graders[0], 1000 + graders[1])
            .unwrap()
            .into_iter()
            .map(|c| group.rollout_of(c).unwrap())
            .collect();
    assert_eq!(cold_disagree, [name(1)], "cold disagreement equals hot");

    // Every hot verdict reads back with its reward, cell for cell.
    let grades = group.grades();
    for &(t, e, a) in &hot.verdicts {
        let want = Grade {
            rollout_id: name(t),
            grader_id: Some(format!("e{e}")),
            sequence_order: 1,
            reward_milli: Some((reward_of(a) * 1000.0) as i32),
        };
        assert!(grades.contains(&want), "missing {want:?}");
    }
    assert!(grades.contains(&Grade {
        rollout_id: name(hot.chosen),
        grader_id: None,
        sequence_order: 2,
        reward_milli: Some(0),
    }));

    // The cold record was written at land time, under the W0 it was judged
    // on. Reusing W1 for a new thought does not move a record onto it:
    // thought 1 is discarded, W1 goes to a new thought under a new
    // generation, and the record still holds what was landed.
    tt.discard(thought(1)).unwrap();
    pool.free(thought(1)).unwrap();
    let (reused, _) = pool.branch(200, None).unwrap();
    assert_eq!(reused.index, 1, "the slot is reused");
    assert_ne!(reused, thought(1), "under a new generation");
    assert_eq!(
        lanes
            .group(DECISION)
            .unwrap()
            .grades()
            .iter()
            .filter(|g| g.rollout_id == name(1))
            .count(),
        2,
        "the record still holds thought 1's two grades"
    );
}

/// FAILS IF: the disagreement fires when the evaluators agree.
#[test]
fn identical_verdicts_give_no_disagreement() {
    let v = [
        (1, E1, true),
        (1, E2, true),
        (2, E1, false),
        (2, E2, false),
        (3, E1, true),
        (3, E2, true),
    ];
    let (acc, rej) = split(&v);
    assert!(disagreements(&acc, &rej, E1, E2).unwrap().is_empty());
}

/// FAILS IF: ACT-R accepts a candidate judged against another W0.
#[test]
fn a_candidate_judged_on_another_w0_refuses_the_batch() {
    let now = Snapshot {
        thought_address: 1,
        witness_version: 2,
    };
    let mut utility = [0f32; LANES];
    utility[2] = 2.0;
    let activation = [0f32; LANES];
    let stale = Lanes {
        present: 1 << 2,
        eligible: 1 << 2,
        evaluated_at: Snapshot {
            thought_address: 1,
            witness_version: 1,
        },
        evaluated: 1 << 2,
        utility: &utility,
        activation: &activation,
    };
    assert_eq!(
        arbitrate(now, &stale),
        Err(ActRefusal::StaleCandidate { lane: 2 })
    );
}

/// FAILS IF: a group key is more than a name: one that spells code selects
/// nothing but the rows that carry exactly it.
#[test]
fn a_group_key_that_spells_code_is_only_a_name() {
    let odd = "p\" { abort }\n.x = .key\nif .p == \"p";
    let lanes = |problem| RolloutLanes::land("r", &[grade(problem, "t1", 1, Some("e1"), ACCEPT)]);
    let plain = lanes("p").unwrap();
    assert_eq!(plain.group("p").unwrap().len(), 1);
    assert_eq!(plain.group("q").unwrap().len(), 0);
    assert_eq!(plain.group(odd).unwrap().len(), 0);
    assert_eq!(lanes(odd).unwrap().group(odd).unwrap().len(), 1);
}
