//! The exploration harness over the register (feature `explore`).
//!
//! A thought has no spelled id. Its identity is its W coordinate, the 6 W
//! bits of the CausalEdge64 it runs in: 0 is W0 (the givens), 1..=63 the
//! resident thoughts. One evaluator's verdicts are a register over W, in the
//! #2160 shape `identity[index].key : identity[index].value`: index `w` is the
//! thought, and the value at `w` is one CE64 word carrying
//!
//! - the W bits (53-58) of the thought it is about,
//! - the NARS truth (frequency 24-31, confidence 32-39),
//! - the epistemic state (59-63): topology, and the certification (61-63).
//!
//! Presence is a mask over the register (`judged`), so an unjudged lane is
//! absent, never a zero verdict. A set of thoughts is a selection over the
//! register: a `u64` over W, read in place, never a list of tuples.
//!
//! **Certification replaces argmax.** Deciding is an epistemic transition:
//! verification promotes the certification bits of the verdict it confirmed
//! ([`Verdicts::certify`]). Selecting is an ABI filter, `(word & care) ==
//! pattern`, over the register ([`Verdicts::filter`],
//! [`Verdicts::certified`]): the certified thought is the one that passes,
//! and two certified thoughts at one level are a contradiction, never a
//! ranking. ACT-R arbitration remains only where nothing is certified yet, to
//! order which hypothesis to verify next ([`Verdicts::select`]).
//!
//! A verdict outlives nothing it was made against: [`Verdicts::read`] refuses
//! a lane whose slot was freed or reused since (the generation moved), and
//! [`Verdicts::record`] refuses a verdict made against another W0.
//!
//! The one evaluator is [`nars_evidence`]: NARS truth from evidence counts,
//! `f = w⁺ / w`, `c = w / (w + 1)`, fused with `NarsTruth::revision`. The
//! register quantizes truth to the CE64 byte fields (1/255).

use std::time::Instant;

use causal_edge::edge::CausalEdge64;
use causal_edge::layout::{SPARE_MASK, SPARE_SHIFT};
use lance_graph_act_r::{arbitrate, Decision, Lanes, Refusal as ActRefusal, Snapshot};
use lance_graph_contract::alpha::AlphaAddr;
use lance_graph_contract::epistemic_state5::{Certification3, Epi5Gen, EpistemicState5, Topology2};
use lance_graph_contract::exploration::NarsTruth;
use lance_graph_thought_git::slots::{Slot, SlotPool};
use lance_graph_thought_git::spaces::ThoughtTables;

/// W lanes: the 6-bit W coordinate.
pub const LANES: usize = 64;

/// An evaluator's id. Ids are the caller's; one register holds one
/// evaluator's verdicts.
pub type EvaluatorId = u32;

/// Why an evaluator gave no answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// The thought could not be read (unplaced, or an address outside W0).
    Unreadable,
    /// The thought carries no evidence the evaluator can count.
    NoEvidence,
}

/// An evaluator's answer for one thought.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Verdict {
    /// NARS truth: frequency and confidence.
    Truth { frequency: f32, confidence: f32 },
    /// The evaluator declined, and says why.
    Refused(Reason),
}

/// Why a verdict was not recorded, read or certified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JudgeRefusal {
    /// The verdict was made against another W0 than this register's.
    OtherW0 { judged: u64, current: u64 },
    /// The slot was freed or reused since the verdict was made.
    StaleThought(Slot),
    /// No verdict at this lane.
    Missing,
    /// The lane holds a refusal, which has no truth to certify.
    NothingToCertify,
    /// The slot index is no W lane (0 is W0, never a thought).
    NotALane(Slot),
}

/// The epistemic code a fresh verdict is written with: certification `Open`,
/// topology `Unknown`.
fn open_code() -> u8 {
    EpistemicState5::new(Epi5Gen::V1, Topology2::Unknown, Certification3::Open).raw()
}

/// One evaluator's verdicts over the W dimension of one W0: a register of
/// CE64 words indexed by W, with a presence mask. Nothing here is persisted.
#[derive(Debug, Clone)]
pub struct Verdicts {
    w0_version: u64,
    evaluator: EvaluatorId,
    /// The register: `edges[w]` is the verdict on the thought at W `w`.
    edges: [CausalEdge64; LANES],
    /// Presence: bit `w` set when lane `w` holds a verdict.
    judged: u64,
    /// Bit `w` set when lane `w`'s verdict is a refusal (`Unreadable`).
    unreadable: u64,
    /// Bit `w` set when lane `w`'s verdict is a refusal (`NoEvidence`).
    no_evidence: u64,
    /// The slot generation each lane's verdict was made under.
    generation: [u32; LANES],
}

impl Verdicts {
    /// An empty register for `evaluator` over the W0 at `w0_version`.
    #[must_use]
    pub fn over(w0_version: u64, evaluator: EvaluatorId) -> Self {
        Self {
            w0_version,
            evaluator,
            edges: [CausalEdge64::ZERO; LANES],
            judged: 0,
            unreadable: 0,
            no_evidence: 0,
            generation: [0; LANES],
        }
    }

    /// The W0 version this register judges against.
    #[must_use]
    pub fn w0_version(&self) -> u64 {
        self.w0_version
    }

    /// The evaluator whose verdicts these are.
    #[must_use]
    pub fn evaluator(&self) -> EvaluatorId {
        self.evaluator
    }

    /// Presence over W: the lanes holding a verdict.
    #[must_use]
    pub fn judged(&self) -> u64 {
        self.judged
    }

    /// The CE64 word at lane `w`, or `None` when the lane holds no verdict.
    #[must_use]
    pub fn word(&self, w: u8) -> Option<CausalEdge64> {
        let w = usize::from(w);
        (w < LANES && self.judged >> w & 1 == 1).then(|| self.edges[w])
    }

    fn lane(slot: Slot) -> Result<usize, JudgeRefusal> {
        let w = usize::from(slot.index);
        if w == 0 || w >= LANES {
            return Err(JudgeRefusal::NotALane(slot));
        }
        Ok(w)
    }

    /// Record `verdict` on the thought in `slot`, made against `w0_version`.
    /// A later verdict on the same lane replaces the earlier one and starts
    /// it again at certification `Open`.
    ///
    /// # Errors
    /// [`JudgeRefusal::OtherW0`] when it was made against another W0;
    /// [`JudgeRefusal::NotALane`] for slot index 0 or past the last lane.
    pub fn record(
        &mut self,
        slot: Slot,
        w0_version: u64,
        verdict: Verdict,
    ) -> Result<(), JudgeRefusal> {
        if w0_version != self.w0_version {
            return Err(JudgeRefusal::OtherW0 {
                judged: w0_version,
                current: self.w0_version,
            });
        }
        let w = Self::lane(slot)?;
        let bit = 1u64 << w;
        let mut e = CausalEdge64::ZERO
            .with_w_slot(slot.index)
            .with_epistemic_raw5(open_code());
        self.unreadable &= !bit;
        self.no_evidence &= !bit;
        match verdict {
            Verdict::Truth {
                frequency,
                confidence,
            } => {
                e.set_frequency(frequency);
                e.set_confidence(confidence);
            }
            Verdict::Refused(Reason::Unreadable) => self.unreadable |= bit,
            Verdict::Refused(Reason::NoEvidence) => self.no_evidence |= bit,
        }
        self.edges[w] = e;
        self.judged |= bit;
        self.generation[w] = slot.generation;
        Ok(())
    }

    /// Check that `slot` is still the thought lane `w`'s verdict was made on.
    fn fresh(&self, pool: &SlotPool, slot: Slot) -> Result<usize, JudgeRefusal> {
        let w = Self::lane(slot)?;
        pool.thought(slot)
            .map_err(|_| JudgeRefusal::StaleThought(slot))?;
        // A verdict made under an older generation of this lane belongs to a
        // thought that is gone: the live thought has none yet.
        if self.judged >> w & 1 == 0 || self.generation[w] != slot.generation {
            return Err(JudgeRefusal::Missing);
        }
        Ok(w)
    }

    /// The verdict on the thought in `slot`, if that thought is still the one
    /// in the slot.
    ///
    /// # Errors
    /// [`JudgeRefusal::StaleThought`] when `pool` no longer holds `slot`
    /// under its generation, or the verdict was made under another
    /// generation; [`JudgeRefusal::Missing`] when the lane holds no verdict.
    pub fn read(&self, pool: &SlotPool, slot: Slot) -> Result<Verdict, JudgeRefusal> {
        let w = self.fresh(pool, slot)?;
        let bit = 1u64 << w;
        Ok(if self.unreadable & bit != 0 {
            Verdict::Refused(Reason::Unreadable)
        } else if self.no_evidence & bit != 0 {
            Verdict::Refused(Reason::NoEvidence)
        } else {
            Verdict::Truth {
                frequency: self.edges[w].frequency(),
                confidence: self.edges[w].confidence(),
            }
        })
    }

    /// Promote the certification of the thought in `slot` to `to`: the
    /// epistemic transition verification makes. Only the certification bits
    /// (61-63) change; the truth and W bits stay.
    ///
    /// # Errors
    /// As [`read`](Self::read), and [`JudgeRefusal::NothingToCertify`] for a
    /// lane whose verdict is a refusal.
    pub fn certify(
        &mut self,
        pool: &SlotPool,
        slot: Slot,
        to: Certification3,
    ) -> Result<(), JudgeRefusal> {
        let w = self.fresh(pool, slot)?;
        if (self.unreadable | self.no_evidence) >> w & 1 == 1 {
            return Err(JudgeRefusal::NothingToCertify);
        }
        let e = self.edges[w].0;
        self.edges[w] = CausalEdge64((e & !SPARE_MASK) | (u64::from(to.code()) << SPARE_SHIFT));
        Ok(())
    }

    /// The ABI filter over the register: bit `w` set where lane `w` holds a
    /// truth verdict and `(word & care) == pattern`. Read in place; nothing
    /// is decoded or allocated.
    #[must_use]
    pub fn filter(&self, pattern: u64, care: u64) -> u64 {
        let mut out = 0u64;
        let mut rest = self.judged & !(self.unreadable | self.no_evidence);
        while rest != 0 {
            let w = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            if self.edges[w].0 & care == pattern {
                out |= 1 << w;
            }
        }
        out
    }

    /// The thoughts certified at exactly `level`: one [`filter`](Self::filter)
    /// on the certification bits.
    #[must_use]
    pub fn certified(&self, level: Certification3) -> u64 {
        self.filter(u64::from(level.code()) << SPARE_SHIFT, SPARE_MASK)
    }

    /// Decide at certification `level`, at the W0 that is current now.
    ///
    /// - One thought certified at `level`: that thought ([`Selection::Certified`]).
    /// - Several: a contradiction, never a ranking ([`Selection::Contradiction`]).
    /// - None: ACT-R orders the uncertified hypotheses, to say which to
    ///   verify next ([`Selection::VerifyNext`]). A hypothesis is eligible
    ///   when its expectation is above one half; its utility is the
    ///   expectation and its activation the confidence.
    ///
    /// Every judged lane must still hold the thought its verdict was made on
    /// (`pool` at the recorded generation); otherwise the whole register is
    /// refused, as ACT-R refuses a stale batch.
    ///
    /// # Errors
    /// [`SelectRefusal::Stale`] for the lowest lane whose thought is gone;
    /// [`SelectRefusal::Arbitration`] when ACT-R refuses the uncertified
    /// batch, including a register judged against another W0 than
    /// `current_w0`.
    pub fn select(
        &self,
        pool: &SlotPool,
        level: Certification3,
        current_w0: u64,
    ) -> Result<Selection, SelectRefusal> {
        let mut rest = self.judged;
        while rest != 0 {
            let w = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            let slot = Slot {
                index: w as u8,
                generation: self.generation[w],
            };
            if pool.thought(slot).is_err() {
                return Err(SelectRefusal::Stale(slot));
            }
        }
        let certified = self.certified(level);
        match certified.count_ones() {
            1 => return Ok(Selection::Certified(certified.trailing_zeros() as u8)),
            0 => {}
            _ => return Ok(Selection::Contradiction(certified)),
        }
        let truths = self.judged & !(self.unreadable | self.no_evidence);
        let mut utility = [0f32; LANES];
        let mut activation = [0f32; LANES];
        let mut eligible = 0u64;
        let mut rest = truths;
        while rest != 0 {
            let w = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            let e = self.edges[w];
            let x = NarsTruth::new(e.frequency(), e.confidence()).expectation();
            utility[w] = x;
            activation[w] = e.confidence();
            if x > 0.5 {
                eligible |= 1 << w;
            }
        }
        let decision = arbitrate(
            snapshot(current_w0),
            &Lanes {
                present: self.judged,
                eligible,
                evaluated_at: snapshot(self.w0_version),
                evaluated: self.judged,
                utility: &utility,
                activation: &activation,
            },
        )
        .map_err(SelectRefusal::Arbitration)?;
        Ok(Selection::VerifyNext(decision))
    }
}

/// Why [`Verdicts::select`] decided nothing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SelectRefusal {
    /// A judged lane's thought was freed or reused since its verdict.
    Stale(Slot),
    /// ACT-R refused the uncertified batch.
    Arbitration(ActRefusal),
}

/// What [`Verdicts::select`] decided.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Selection {
    /// Exactly one thought is certified at the level asked: its W lane.
    Certified(u8),
    /// More than one thought is certified at that level: their W lanes.
    Contradiction(u64),
    /// Nothing is certified; ACT-R names the hypothesis to verify next.
    VerifyNext(Decision),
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

/// The NARS evaluator. For each address in `addrs`, `evidence` reads the W0
/// row and the thought's row and answers `Some(true)` (supports),
/// `Some(false)` (contradicts) or `None` (no evidence). The counts become a
/// NARS truth; when `prior` is given it is fused in by revision. Returns the
/// verdict and the evaluator's wall time in nanoseconds.
///
/// The thought is read through `ThoughtTables::read`, the merge on read over
/// the borrowed W0; nothing of it is kept.
pub fn nars_evidence(
    tt: &ThoughtTables<'_>,
    base: impl Fn(AlphaAddr) -> Option<[u8; 512]>,
    thought: Slot,
    addrs: &[AlphaAddr],
    prior: Option<NarsTruth>,
    evidence: impl Fn(&[u8; 512], &[u8; 512]) -> Option<bool>,
) -> (Verdict, u64) {
    let started = Instant::now();
    let mut counts = Some((0u32, 0u32));
    for &addr in addrs {
        let (Ok(row), Some(w0)) = (tt.read(thought, addr), base(addr)) else {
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
    let cost_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    (verdict, cost_ns)
}

/// The address ACT-R snapshots name: W0, the base every thought of the cycle
/// is branched over.
pub const W0_ADDRESS: u128 = 0;

/// The ACT-R snapshot of the W0 at `w0_version`.
#[must_use]
pub fn snapshot(w0_version: u64) -> Snapshot {
    Snapshot {
        thought_address: W0_ADDRESS,
        witness_version: w0_version,
    }
}
