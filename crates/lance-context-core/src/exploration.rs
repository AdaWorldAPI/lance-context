//! The exploration harness, H1: judgements over resident thoughts
//! (feature `explore`).
//!
//! An evaluator reads a thought where it lives (`ThoughtTables::read`) and
//! writes a [`Judgement`]: a verdict keyed to the thought's slot, the slot's
//! generation, and the W0 version the thought was branched over. It never
//! writes state and never holds row bytes.
//!
//! A judgement outlives nothing it was made against. [`Judgements::read`]
//! refuses one whose slot was freed and reused since (the generation moved,
//! thought-git's `SlotPool` says `Stale`), and [`Judgements::record`]
//! refuses one made against another W0. This is the rule ACT-R's
//! `StaleCandidate` applies to a whole batch.
//!
//! A slot is not a thought's identity: a slot is reused once its thought is
//! freed. [`ThoughtEventId`] is the durable identity the cold record keeps;
//! slot and generation stay on the hot side.
//!
//! H2 bridges judgements to ACT-R: [`candidates`] turns one evaluator's
//! verdicts into ACT-R candidates evaluated at the cycle's W0, and
//! [`propose`] arbitrates them at the current W0. A batch judged against
//! another W0 is refused whole (ACT-R's `StaleCandidate`).
//!
//! H1 has one evaluator, [`nars_evidence`]: NARS truth from evidence counts,
//! `f = w⁺ / w`, `c = w / (w + 1)`, fused with `NarsTruth::revision`. The
//! syllogism truth functions (deduction, induction, abduction) live in
//! `lance-graph-planner`, which a git consumer cannot resolve yet (its `p64`
//! path leaves the checkout); they arrive with that crate.

use std::time::Instant;

use lance_graph_act_r::{arbitrate, Candidate, Decision, Refusal as ActRefusal, Snapshot};
use lance_graph_contract::alpha::AlphaAddr;
use lance_graph_contract::exploration::NarsTruth;
use lance_graph_thought_git::slots::{Slot, SlotPool};
use lance_graph_thought_git::spaces::ThoughtTables;

/// The durable identity of a thought: the W0 version it was branched over
/// and the caller's thought number. Unlike a [`Slot`], it survives the slot
/// being freed and reused; the cold record keys a thought by it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ThoughtEventId {
    pub w0_version: u64,
    pub thought: u32,
}

impl ThoughtEventId {
    /// The durable identity of the thought now in `slot`: its thought number
    /// as the pool holds it, never the slot index.
    ///
    /// # Errors
    /// [`JudgeRefusal::StaleThought`] when the slot no longer holds that thought.
    pub fn of(pool: &SlotPool, slot: Slot, w0_version: u64) -> Result<Self, JudgeRefusal> {
        let thought = pool
            .thought(slot)
            .map_err(|_| JudgeRefusal::StaleThought(slot))?;
        Ok(Self {
            w0_version,
            thought,
        })
    }

    /// The rollout id the cold record stores for this thought.
    #[must_use]
    pub fn rollout_id(&self) -> String {
        format!("thought:{}:{}", self.w0_version, self.thought)
    }
}

/// An evaluator's id. Ids are the caller's; the harness only compares them.
pub type EvaluatorId = u32;

/// What a judgement is about: one thought in one slot generation, branched
/// over one W0 version, judged by one evaluator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct JudgementKey {
    pub thought: Slot,
    pub w0_version: u64,
    pub evaluator: EvaluatorId,
}

/// Why an evaluator gave no answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// The thought could not be read (unplaced, or an address outside W0).
    Unreadable,
    /// The thought carries no evidence the evaluator can count.
    NoEvidence,
}

/// An evaluator's answer. H1 carries the variants its one evaluator gives;
/// the others in the harness plan (`Equivalent`, `Derives`, `Utility`,
/// `Touches`) arrive with the evaluators that give them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Verdict {
    /// NARS truth: frequency and confidence.
    Truth { frequency: f32, confidence: f32 },
    /// The evaluator declined, and says why.
    Refused(Reason),
}

/// One evaluator's verdict on one thought.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Judgement {
    pub key: JudgementKey,
    pub verdict: Verdict,
    /// Wall time the evaluator took, for the per-thought budget.
    pub cost_ns: u64,
}

/// Why a judgement was not recorded or not read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JudgeRefusal {
    /// The judgement was made against another W0 than this cycle's.
    OtherW0 { judged: u64, current: u64 },
    /// The slot was freed or reused since the judgement was made.
    StaleThought(Slot),
    /// No judgement by this evaluator for this thought.
    Missing,
}

/// The judgements of one exploration cycle, resident. Nothing here is
/// persisted; the cold record does that.
#[derive(Debug, Clone)]
pub struct Judgements {
    w0_version: u64,
    entries: Vec<Judgement>,
}

impl Judgements {
    /// An empty cycle over the W0 at `w0_version`.
    #[must_use]
    pub fn over(w0_version: u64) -> Self {
        Self {
            w0_version,
            entries: Vec::new(),
        }
    }

    /// The W0 version this cycle judges against.
    #[must_use]
    pub fn w0_version(&self) -> u64 {
        self.w0_version
    }

    /// Record a judgement. A later judgement by the same evaluator on the
    /// same thought replaces the earlier one.
    ///
    /// # Errors
    /// [`JudgeRefusal::OtherW0`] when it was made against another W0.
    pub fn record(&mut self, j: Judgement) -> Result<(), JudgeRefusal> {
        if j.key.w0_version != self.w0_version {
            return Err(JudgeRefusal::OtherW0 {
                judged: j.key.w0_version,
                current: self.w0_version,
            });
        }
        self.entries.retain(|e| e.key != j.key);
        self.entries.push(j);
        Ok(())
    }

    /// The verdict of `evaluator` on the thought in `slot`, if that thought
    /// is still the one in the slot.
    ///
    /// # Errors
    /// [`JudgeRefusal::StaleThought`] when `pool` no longer holds `slot`
    /// under its generation; [`JudgeRefusal::Missing`] when no such
    /// judgement was recorded.
    pub fn read(
        &self,
        pool: &SlotPool,
        slot: Slot,
        evaluator: EvaluatorId,
    ) -> Result<Verdict, JudgeRefusal> {
        pool.thought(slot)
            .map_err(|_| JudgeRefusal::StaleThought(slot))?;
        let key = JudgementKey {
            thought: slot,
            w0_version: self.w0_version,
            evaluator,
        };
        self.entries
            .iter()
            .find(|e| e.key == key)
            .map(|e| e.verdict)
            .ok_or(JudgeRefusal::Missing)
    }

    /// The number of judgements recorded.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when nothing is recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// NARS truth from evidence counts: `w⁺` positive out of `w` counted,
/// `f = w⁺ / w`, `c = w / (w + 1)` (evidential horizon 1). `None` for no
/// evidence.
#[must_use]
pub fn truth_from_evidence(positive: u32, total: u32) -> Option<NarsTruth> {
    if total == 0 || positive > total {
        return None;
    }
    let (p, w) = (positive as f32, total as f32);
    Some(NarsTruth::new(p / w, w / (w + 1.0)))
}

/// The H1 NARS evaluator. For each address in `addrs`, `evidence` reads the
/// W0 row and the thought's row and answers `Some(true)` (supports),
/// `Some(false)` (contradicts) or `None` (no evidence). The counts become a
/// NARS truth; when `prior` is given it is fused in by revision.
///
/// The thought is read through `ThoughtTables::read`, the merge on read over
/// the borrowed W0; nothing of it is kept.
pub fn nars_evidence(
    tt: &ThoughtTables<'_>,
    base: impl Fn(AlphaAddr) -> Option<[u8; 512]>,
    key: JudgementKey,
    addrs: &[AlphaAddr],
    prior: Option<NarsTruth>,
    evidence: impl Fn(&[u8; 512], &[u8; 512]) -> Option<bool>,
) -> Judgement {
    let started = Instant::now();
    let mut counts = Some((0u32, 0u32));
    for &addr in addrs {
        let (Ok(row), Some(w0)) = (tt.read(key.thought, addr), base(addr)) else {
            counts = None;
            break;
        };
        if let (Some(e), Some((pos, tot))) = (evidence(&w0, &row), counts.as_mut()) {
            *tot += 1;
            *pos += u32::from(e);
        }
    }
    let verdict = match counts {
        None => Verdict::Refused(Reason::Unreadable),
        Some((pos, tot)) => match truth_from_evidence(pos, tot) {
            None => Verdict::Refused(Reason::NoEvidence),
            Some(t) => {
                let t = prior.map_or(t, |p| p.revision(&t));
                Verdict::Truth {
                    frequency: t.frequency,
                    confidence: t.confidence,
                }
            }
        },
    };
    Judgement {
        key,
        verdict,
        cost_ns: u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
    }
}

/// The address ACT-R snapshots name: thought 0, the W0 every thought of the
/// cycle is branched over.
pub const W0_ADDRESS: u128 = 0;

/// The ACT-R snapshot of the W0 at `w0_version`.
#[must_use]
pub fn snapshot(w0_version: u64) -> Snapshot {
    Snapshot {
        thought_address: W0_ADDRESS,
        witness_version: w0_version,
    }
}

/// Why no proposal came out of a cycle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProposeRefusal {
    /// A judgement could not be read (stale thought, or missing).
    Judge(JudgeRefusal),
    /// ACT-R refused the batch (stale candidate, no eligible thought, bad score).
    Arbitration(ActRefusal),
}

/// One ACT-R candidate per thought, from `evaluator`'s verdicts, evaluated at
/// the cycle's W0. A thought is eligible when its verdict is a truth whose
/// expectation is above one half; its utility is that expectation and its
/// activation the confidence. The rule id is the thought number.
///
/// # Errors
/// The first [`JudgeRefusal`] of a thought whose judgement cannot be read.
pub fn candidates(
    book: &Judgements,
    pool: &SlotPool,
    evaluator: EvaluatorId,
    thoughts: &[(Slot, ThoughtEventId)],
) -> Result<Vec<Candidate>, JudgeRefusal> {
    let at = snapshot(book.w0_version());
    thoughts
        .iter()
        .map(|&(slot, event)| {
            let verdict = book.read(pool, slot, evaluator)?;
            let (eligible, utility, activation) = match verdict {
                Verdict::Truth {
                    frequency,
                    confidence,
                } => {
                    let e = NarsTruth::new(frequency, confidence).expectation();
                    (e > 0.5, e, confidence)
                }
                Verdict::Refused(_) => (false, 0.0, 0.0),
            };
            Ok(Candidate {
                rule_id: u64::from(event.thought),
                eligible,
                utility,
                activation,
                evaluated_at: at,
            })
        })
        .collect()
}

/// Arbitrate the cycle's thoughts at the W0 that is current now. The
/// decision is a proposal, never an admission: the gate decides.
///
/// # Errors
/// [`ProposeRefusal::Judge`] for an unreadable judgement;
/// [`ProposeRefusal::Arbitration`] when ACT-R refuses, including every
/// candidate of a batch judged against another W0 than `current_w0`.
pub fn propose(
    book: &Judgements,
    pool: &SlotPool,
    evaluator: EvaluatorId,
    thoughts: &[(Slot, ThoughtEventId)],
    current_w0: u64,
) -> Result<(Decision, ThoughtEventId), ProposeRefusal> {
    let batch = candidates(book, pool, evaluator, thoughts).map_err(ProposeRefusal::Judge)?;
    let decision = arbitrate(snapshot(current_w0), &batch).map_err(ProposeRefusal::Arbitration)?;
    let event = thoughts
        .iter()
        .map(|&(_, e)| e)
        .find(|e| u64::from(e.thought) == decision.rule_id)
        .ok_or(ProposeRefusal::Arbitration(
            ActRefusal::NoEligibleProduction,
        ))?;
    Ok((decision, event))
}
