//! `rollout_lanes` lands typed register lanes: every column is declared, the
//! numbers are placed from their values and the text is borrowed, so nothing
//! is detected from text or rendered to text and parsed back.
#![cfg(feature = "lanes")]

use chrono::{TimeZone, Utc};
use lance_context_core::rollout_lanes::{Grade, RolloutLanes};
use lance_context_core::{RolloutRecord, ROLE_ASSISTANT, ROLE_GRADE};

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
