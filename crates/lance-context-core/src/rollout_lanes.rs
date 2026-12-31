//! Rollout reads in lance-graph's `identity[index]` shape (feature `lanes`).
//!
//! A rollout row is a position in an intake table, not an owned record: the
//! lanes are landed once, typed, and a read resolves positions and reads the
//! lanes it needs in place (lance-graph #2160). Every column is declared
//! before anything is landed, so nothing is detected from text: the key,
//! the sequence order and the reward land as signed 32-bit lanes from their
//! values (`Datum::Int`, never rendered to text), and the problem, rollout
//! and grader land as text-code lanes. A GRPO group is one plane: the
//! problem's name is resolved to its code once, and the rows that hold it fold
//! to one bit each. The group's cells are read where the lanes lie, under that
//! plane and the lane's own presence. Text cells are codes and are decoded only
//! when a caller asks for a [`Grade`], the one place a value is built.
//!
//! [`disagreements`] is the shared read algebra for verdicts: an xlog cube
//! over the accepted and the rejected (thought, evaluator) pairs, answering
//! which thoughts one evaluator accepted and another rejected with a join and
//! its terminal, never with a row set.
//!
//! No DataFusion scanner and no JSON are on this path. The test
//! `the_lanes_path_names_no_scanner_json_or_program_text` checks this module's own source.

use lance_graph_contract::pg_row::{AbsentAs, LaneEncoding, PgType};
use lance_graph_dt64::dr::{Frame, LocalMap, MapTable, Width};
use lance_graph_intake::{ColumnConfig, Datum, IntakeRefusal, ShapeConfig, Table};
use lance_graph_mask_risc::LaneRef;
use lance_graph_quack::bind::table;
use lance_graph_xlog::cube::{Cube, CubeRefusal};

use crate::RolloutRecord;

/// A lab classid for the rollout lanes. Not a minted concept: lance-context
/// mints nothing; a production class comes from the vocabulary.
pub const ROLLOUT_LANES_CLASS: u32 = 0x2B07_0C01;

const COLUMNS: [&str; 6] = ["key", "problem", "rollout", "seq", "grader", "reward"];

/// The scale of the reward lane: rewards are stored as signed thousandths,
/// because the register contract's lanes are integer lanes.
pub const REWARD_SCALE: f32 = 1000.0;

/// Why a lanes operation was refused.
#[derive(Debug, Clone, PartialEq)]
pub enum LanesRefusal {
    Intake(IntakeRefusal),
    Cube(CubeRefusal),
    /// A reward that is not finite or does not fit the thousandths lane.
    Reward(String),
    /// The landed table does not hold the expected lanes.
    Shape(&'static str),
}

impl From<IntakeRefusal> for LanesRefusal {
    fn from(e: IntakeRefusal) -> Self {
        Self::Intake(e)
    }
}

impl From<CubeRefusal> for LanesRefusal {
    fn from(e: CubeRefusal) -> Self {
        Self::Cube(e)
    }
}

/// Rollout rows landed as lanes.
pub struct RolloutLanes {
    table: Table,
}

impl std::fmt::Debug for RolloutLanes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RolloutLanes")
            .field("rows", &self.table.len())
            .finish()
    }
}

/// One grade row of a group, built only when a caller asks for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grade {
    pub rollout_id: String,
    pub grader_id: Option<String>,
    pub sequence_order: i32,
    /// Thousandths; `None` when the row carries no reward.
    pub reward_milli: Option<i32>,
}

fn milli(reward: f32) -> Result<i32, LanesRefusal> {
    let scaled = (reward * REWARD_SCALE).round();
    if !scaled.is_finite() || scaled < i32::MIN as f32 || scaled > i32::MAX as f32 {
        return Err(LanesRefusal::Reward(reward.to_string()));
    }
    Ok(scaled as i32)
}

/// The declared shape of every column: nothing is detected from text.
fn declared() -> ShapeConfig {
    let col = |ty, encoding| ColumnConfig {
        ty: Some(ty),
        encoding: Some(encoding),
        absent: Some(AbsentAs::Null),
    };
    let int = || col(PgType::Int4, LaneEncoding::Signed);
    let text = || col(PgType::Text, LaneEncoding::TextCode);
    let columns = [
        ("key", int()),
        ("problem", text()),
        ("rollout", text()),
        ("seq", int()),
        ("grader", text()),
        ("reward", int()),
    ]
    .into_iter()
    .map(|(name, c)| (name.to_owned(), c))
    .collect();
    ShapeConfig {
        columns,
        key: Some("key".to_owned()),
    }
}

/// What one rollout row lands, borrowed from whoever holds it.
#[derive(Clone, Copy)]
pub(crate) struct Landing<'a> {
    pub problem: &'a str,
    pub rollout: &'a str,
    pub seq: i32,
    pub grader: Option<&'a str>,
    pub reward: Option<f32>,
}

impl RolloutLanes {
    /// Land `records` as typed lanes. Row `i` gets key `i + 1`. Rows that lie
    /// in a store are landed from its columns instead
    /// ([`RolloutStore::lanes`](crate::RolloutStore::lanes)).
    pub fn land(name: &str, records: &[RolloutRecord]) -> Result<Self, LanesRefusal> {
        Self::land_rows(
            name,
            records.iter().map(|r| Landing {
                problem: &r.problem_id,
                rollout: &r.rollout_id,
                seq: r.sequence_order,
                grader: r.grader_id.as_deref(),
                reward: r.reward,
            }),
        )
    }

    /// The one landing: numbers are placed from their values and text is
    /// borrowed, so nothing is rendered to text and parsed back.
    pub(crate) fn land_rows<'a>(
        name: &str,
        rows: impl Iterator<Item = Landing<'a>>,
    ) -> Result<Self, LanesRefusal> {
        let cells = rows.enumerate().map(|(i, r)| {
            Ok(vec![
                Some(Datum::Int(i as i64 + 1)),
                Some(Datum::Text(r.problem)),
                Some(Datum::Text(r.rollout)),
                Some(Datum::Int(i64::from(r.seq))),
                r.grader.map(Datum::Text),
                r.reward
                    .map(milli)
                    .transpose()?
                    .map(|m| Datum::Int(i64::from(m))),
            ])
        });
        let cells = cells.collect::<Result<Vec<_>, LanesRefusal>>()?;
        let mut table = Table::from_rows(name, ROLLOUT_LANES_CLASS, &COLUMNS, &[], &declared())?;
        table.append_values(&cells)?;
        Ok(Self { table })
    }

    /// Whether every column was declared, so none was detected from text.
    pub fn is_declared(&self) -> bool {
        self.table
            .shape()
            .iter()
            .all(|c| c.verdict == lance_graph_intake::Verdict::Declared)
    }

    /// The number of live rows.
    pub fn len(&self) -> usize {
        self.table.len()
    }

    /// True when no row is live.
    pub fn is_empty(&self) -> bool {
        self.table.len() == 0
    }

    /// The rows of one GRPO group, in row order, as one plane over the lanes.
    /// A problem no row has gives an empty group.
    pub fn group(&self, problem_id: &str) -> Result<Group<'_>, LanesRefusal> {
        let ask = table(self.table.name()).where_eq("problem", problem_id);
        let plane = self.table.plane_bound(&self.table.bind(&ask)?)?;
        let w = self.table.witness();
        let mut lanes = w
            .binding
            .borrow_all_present(w.store, w.view, w.frames, w.source)
            .map_err(|_| LanesRefusal::Shape("group lanes"))?
            .map(|lane| lane.map(|(_, lane, present)| Cells { lane, present }))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| LanesRefusal::Shape("group lanes"))?
            .into_iter()
            .skip(2);
        let mut next = || lanes.next().ok_or(LanesRefusal::Shape("group lanes"));
        Ok(Group {
            table: &self.table,
            frame: self.table.frame(),
            plane,
            rollout: next()?,
            seq: next()?,
            grader: next()?,
            reward: next()?,
        })
    }
}

/// One lane with the plane that says where it holds a value.
struct Cells<'t> {
    lane: LaneRef<'t>,
    present: &'t [u64],
}

impl Cells<'_> {
    fn is_present(&self, at: usize) -> bool {
        self.present[at / 64] >> (at % 64) & 1 == 1
    }

    /// The text code at `at`, or `None` when the cell is absent.
    fn code(&self, at: usize) -> Option<u32> {
        match self.lane {
            LaneRef::U32(lane) if self.is_present(at) => Some(lane[at]),
            _ => None,
        }
    }

    fn number(&self, at: usize) -> Option<i32> {
        match self.lane {
            LaneRef::I32(lane) if self.is_present(at) => Some(lane[at]),
            _ => None,
        }
    }
}

/// One group: a bit for every row of the table, and the lanes it is read on.
/// Holds no values and no list of rows.
pub struct Group<'t> {
    table: &'t Table,
    frame: Frame,
    plane: Vec<u64>,
    rollout: Cells<'t>,
    seq: Cells<'t>,
    grader: Cells<'t>,
    reward: Cells<'t>,
}

impl Group<'_> {
    /// The number of rows in the group.
    pub fn len(&self) -> usize {
        self.plane.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// True when the group has no rows.
    pub fn is_empty(&self) -> bool {
        self.plane.iter().all(|&w| w == 0)
    }

    /// The group as bits: bit `p` is the row at position `p` of the table.
    pub fn plane(&self) -> &[u64] {
        &self.plane
    }

    /// The positions of the group's rows, ascending, read off the plane.
    fn positions(&self) -> impl Iterator<Item = usize> + '_ {
        self.plane.iter().enumerate().flat_map(|(i, &word)| {
            std::iter::successors((word != 0).then_some(word), |w| {
                let rest = w & (w - 1);
                (rest != 0).then_some(rest)
            })
            .map(move |w| i * 64 + w.trailing_zeros() as usize)
        })
    }

    /// (rollout code, grader code, reward thousandths) per row, as the
    /// table's own codes: the input to [`disagreements`] on the cold side.
    /// Rows without a grader or a reward are skipped; they carry no verdict.
    pub fn verdict_codes(&self) -> Vec<(u32, u32, i32)> {
        self.positions()
            .filter_map(|at| {
                Some((
                    self.rollout.code(at)?,
                    self.grader.code(at)?,
                    self.reward.number(at)?,
                ))
            })
            .collect()
    }

    fn text(&self, column: &str, code: u32) -> Option<String> {
        self.table.code_key_at(&self.frame, column, code)
    }

    /// Decode a rollout code through the table's code table, under the frame
    /// the group was read in.
    pub fn rollout_of(&self, code: u32) -> Option<String> {
        self.text("rollout", code)
    }

    /// Build the group's grades: the one place values are materialized.
    pub fn grades(&self) -> Vec<Grade> {
        self.positions()
            .map(|at| Grade {
                rollout_id: self
                    .rollout
                    .code(at)
                    .and_then(|code| self.text("rollout", code))
                    .unwrap_or_default(),
                grader_id: self
                    .grader
                    .code(at)
                    .and_then(|code| self.text("grader", code)),
                sequence_order: self.seq.number(at).unwrap_or_default(),
                reward_milli: self.reward.number(at),
            })
            .collect()
    }
}

/// Which thoughts evaluator `a` accepted and evaluator `b` rejected, and the
/// other way round, as one xlog cube over two relations:
/// `accepted(thought, evaluator)` and `rejected(thought, evaluator)`.
///
/// Thoughts and evaluators are global ids in disjoint ranges; every id must
/// be below 256 positions of one DR tile. The answer is the sorted, distinct
/// thought ids; the join terminal builds only the answer's rows.
pub fn disagreements(
    accepted: &[(u32, u32)],
    rejected: &[(u32, u32)],
    a: u32,
    b: u32,
) -> Result<Vec<u32>, LanesRefusal> {
    const TILE: u32 = 1;
    let mut ids: Vec<u64> = accepted
        .iter()
        .chain(rejected)
        .flat_map(|&(t, e)| [u64::from(t), u64::from(e)])
        .chain([u64::from(a), u64::from(b)])
        .collect();
    ids.sort_unstable();
    ids.dedup();
    let map = LocalMap::prepare(Width::W256, &ids)
        .map_err(|_| LanesRefusal::Shape("more than 256 ids in one tile"))?;
    let mut table = MapTable::new(1, 1);
    table.advance(1, 1, vec![(TILE, Some(map))]);
    let frame = table.seal();
    let mut cube = Cube::new(&table, &frame, TILE, &[accepted, rejected])?;
    let mut out = Vec::new();
    for (yes, no) in [(a, b), (b, a)] {
        let acc = cube.scan(0)?;
        let acc = cube.bind(&table, acc, 1, yes)?;
        let rej = cube.scan(1)?;
        let rej = cube.bind(&table, rej, 1, no)?;
        let join = cube.join(acc, 0, rej, 0)?;
        // Tuples are (left free, join value, right free); the join value is the thought.
        for (_, thought, _) in cube.materialize_rows(&table, join)? {
            out.push(u32::try_from(thought).map_err(|_| LanesRefusal::Shape("thought id"))?);
        }
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

#[cfg(test)]
mod tests {
    /// FAILS IF: the lanes path gains a DataFusion scanner, a SQL session, a
    /// JSON round trip or a program written as text. The check reads this module's code above the tests.
    #[test]
    fn the_lanes_path_names_no_scanner_json_or_program_text() {
        let src = include_str!("rollout_lanes.rs");
        let code = src.split("#[cfg(test)]").next().unwrap_or(src);
        for banned in [
            "datafusion",
            "SessionContext",
            "scan()",
            "scanner",
            "serde_json",
            "RecordBatch",
            "format!",
            "Recipe",
        ] {
            let hits = code
                .lines()
                .filter(|l| !l.trim_start().starts_with("//"))
                .filter(|l| l.contains(banned))
                .count();
            assert_eq!(hits, 0, "`{banned}` on the lanes path");
        }
    }
}
