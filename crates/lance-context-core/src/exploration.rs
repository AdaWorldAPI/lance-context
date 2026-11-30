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
//! H1 has one evaluator, [`nars_evidence`]: NARS truth from evidence counts,
//! `f = w⁺ / w`, `c = w / (w + 1)`, fused with `NarsTruth::revision`. The
//! syllogism truth functions (deduction, induction, abduction) live in
//! `lance-graph-planner`, which a git consumer cannot resolve yet (its `p64`
//! path leaves the checkout); they arrive with that crate.

use std::time::Instant;

use lance_graph_contract::alpha::AlphaAddr;
use lance_graph_contract::exploration::NarsTruth;
use lance_graph_thought_git::slots::{Slot, SlotPool};
use lance_graph_thought_git::spaces::ThoughtTables;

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
