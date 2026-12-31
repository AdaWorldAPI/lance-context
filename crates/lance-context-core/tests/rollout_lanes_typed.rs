//! `rollout_lanes` lands typed register lanes: every column is declared, the
//! numbers are placed from their values and the text is borrowed, so nothing
//! is detected from text or rendered to text and parsed back.
#![cfg(feature = "lanes")]

use chrono::{TimeZone, Utc};
use lance_context_core::rollout_lanes::{Grade, RolloutLanes};
use lance_context_core::{RolloutRecord, RolloutStore, ROLE_ASSISTANT, ROLE_GRADE};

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

/// FAILS IF: a column is detected from text instead of declared.
#[test]
fn every_column_is_declared() {
    let lanes = RolloutLanes::land("r", &[grade("p", "t1", 1, Some("e1"), 1.0)]).unwrap();
    assert!(lanes.is_declared());
}

/// FAILS IF: a text id that looks like a number is read as a number. Under
/// detection an all-digit rollout column becomes an integer lane and "007"
/// comes back as "7"; declared as text it comes back exactly.
#[test]
fn a_numeric_looking_id_stays_text() {
    let records = [
        grade("p", "007", 1, Some("010"), 0.25),
        grade("p", "42", 2, Some("011"), -0.5),
    ];
    let lanes = RolloutLanes::land("r", &records).unwrap();
    let grades = lanes.group("p").unwrap().grades();
    assert_eq!(
        grades,
        vec![
            Grade {
                rollout_id: "007".to_owned(),
                grader_id: Some("010".to_owned()),
                sequence_order: 1,
                reward_milli: Some(250),
            },
            Grade {
                rollout_id: "42".to_owned(),
                grader_id: Some("011".to_owned()),
                sequence_order: 2,
                reward_milli: Some(-500),
            },
        ]
    );
}

/// FAILS IF: an absent grader or reward reads as a value, or a present
/// zero reward reads as absent.
#[test]
fn absent_is_not_zero() {
    let records = [grade("p", "a", 1, None, 0.0), {
        let mut r = grade("p", "b", 2, Some("e"), 0.0);
        r.reward = None;
        r
    }];
    let lanes = RolloutLanes::land("r", &records).unwrap();
    let grades = lanes.group("p").unwrap().grades();
    assert_eq!(grades[0].grader_id, None);
    assert_eq!(grades[0].reward_milli, Some(0));
    assert_eq!(grades[1].grader_id.as_deref(), Some("e"));
    assert_eq!(grades[1].reward_milli, None);
}

/// A small generator, so a failure can be repeated from its seed.
struct Dice(u64);

impl Dice {
    fn roll(&mut self, sides: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (self.0 >> 33) % sides
    }
}

/// `n` rows over four problems, some without a grader or a reward.
fn random(dice: &mut Dice, n: usize) -> Vec<RolloutRecord> {
    let row = |i, dice: &mut Dice| {
        let problem = format!("p{}", dice.roll(4));
        let rollout = format!("t{}", dice.roll(9));
        let grader = (dice.roll(4) > 0).then(|| format!("e{}", dice.roll(3)));
        let reward = dice.roll(2001) as f32 / 1000.0 - 1.0;
        let mut r = grade(
            &problem,
            &rollout,
            dice.roll(5) as i32,
            grader.as_deref(),
            reward,
        );
        r.id = format!("r{i}");
        r.reward = r.reward.filter(|_| dice.roll(4) > 0);
        r
    };
    (0..n).map(|i| row(i, dice)).collect()
}

/// What a loop over the records says a group's grades are.
fn by_hand(records: &[RolloutRecord], problem: &str) -> Vec<Grade> {
    let of = records.iter().filter(|r| r.problem_id == problem);
    of.map(|r| Grade {
        rollout_id: r.rollout_id.clone(),
        grader_id: r.grader_id.clone(),
        sequence_order: r.sequence_order,
        reward_milli: r.reward.map(|v| (v * 1000.0).round() as i32),
    })
    .collect()
}

/// FAILS IF: a group is another set of rows, in another order or with other
/// cells than a loop over the records finds. The sizes lie around the ends of
/// a plane's words.
#[test]
fn a_group_is_what_a_loop_over_the_records_finds() {
    let mut dice = Dice(7);
    for n in [0, 1, 63, 64, 65, 128, 300] {
        let records = random(&mut dice, n);
        let lanes = RolloutLanes::land("r", &records).unwrap();
        for problem in ["p0", "p1", "p2", "p3", "nobody"] {
            let group = lanes.group(problem).unwrap();
            let want = by_hand(&records, problem);
            assert_eq!(group.grades(), want, "{n} rows, {problem}");
            assert_eq!(
                (group.len(), group.is_empty()),
                (want.len(), want.is_empty())
            );
            let graded = |g: &&Grade| g.grader_id.is_some() && g.reward_milli.is_some();
            assert_eq!(
                group.verdict_codes().len(),
                want.iter().filter(graded).count()
            );
        }
    }
}

/// FAILS IF: lanes landed from the store's columns differ from lanes landed
/// from its records, in a row, its order or a cell, also where a later write
/// replaced a row.
#[tokio::test]
async fn lanes_from_columns_are_the_lanes_from_records() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("rollouts.lance");
    let store = RolloutStore::open(uri.to_str().unwrap()).await.unwrap();
    let mut dice = Dice(11);
    assert!(store.lanes("r").await.unwrap().is_empty());
    let mut records = random(&mut dice, 150);
    store.add(&records).await.unwrap();
    store.flush().await.unwrap();
    // A second write replaces every third row and adds twenty.
    let mut later = random(&mut dice, 170);
    later.retain(|r| {
        r.id[1..]
            .parse::<usize>()
            .is_ok_and(|i| i >= 150 || i % 3 == 0)
    });
    store.add(&later).await.unwrap();
    store.flush().await.unwrap();
    for new in later {
        match records.iter_mut().find(|r| r.id == new.id) {
            Some(old) => *old = new,
            None => records.push(new),
        }
    }
    let lanes = store.lanes("r").await.unwrap();
    let listed = store.list(None, None).await.unwrap();
    assert_eq!((lanes.len(), listed.len()), (170, 170));
    for problem in ["p0", "p1", "p2", "p3"] {
        let grades = lanes.group(problem).unwrap().grades();
        assert_eq!(grades, by_hand(&listed, problem));
        let mut sorted = (grades, by_hand(&records, problem));
        let key = |g: &Grade| format!("{g:?}");
        sorted.0.sort_by_key(key);
        sorted.1.sort_by_key(key);
        assert_eq!(sorted.0, sorted.1, "and both are what was written");
    }
}
