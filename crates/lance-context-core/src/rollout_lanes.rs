//! Rollout reads in lance-graph's `identity[index]` shape (feature `lanes`).
//!
//! A rollout row is a position in an intake table, not an owned record: the
//! lanes are landed once, typed, and a read resolves positions and reads the
//! lanes it needs in place (lance-graph #2160). Every column is declared
//! before anything is landed, so nothing is detected from text: the key,
//! the sequence order and the reward land as signed 32-bit lanes from their
//! values (`Datum::Int`, never rendered to text), and the problem, rollout
//! and grader land as text-code lanes. A GRPO group is one VRL recipe over the
//! table: drop every row whose `problem` is not the group's, project the
//! lanes, and let mask-risc fold the drop as one mask (#2177, #2178). Text
//! cells come back as codes and are decoded only when a caller asks for a
//! [`Grade`], the one place a value is built.
//!
//! [`disagreements`] is the shared read algebra for verdicts: an xlog cube
//! over the accepted and the rejected (thought, evaluator) pairs, answering
//! which thoughts one evaluator accepted and another rejected with a join and
//! its terminal, never with a row set.
//!
//! No DataFusion scanner and no JSON are on this path. The test
//! `the_lanes_path_names_no_scanner_or_json` checks this module's own source.

use lance_graph_contract::pg_row::{AbsentAs, LaneEncoding, PgType};
use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_intake::{
    ColumnConfig, Datum, IntakeRefusal, IntakeView, Owner, ShapeConfig, Table,
};
use lance_graph_vrl::{Recipe, Refusal as RecipeRefusal, Rows, Witness};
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
    Recipe(RecipeRefusal),
    Cube(CubeRefusal),
    /// A reward that is not finite or does not fit the thousandths lane.
    Reward(String),
    /// A group key that cannot be written as a recipe literal.
    GroupKey(String),
    /// The landed table does not hold the expected lanes.
    Shape(&'static str),
}

impl From<IntakeRefusal> for LanesRefusal {
    fn from(e: IntakeRefusal) -> Self {
        Self::Intake(e)
    }
}

impl From<RecipeRefusal> for LanesRefusal {
    fn from(e: RecipeRefusal) -> Self {
        Self::Recipe(e)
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

impl RolloutLanes {
    /// Land `records` as typed lanes. Row `i` gets key `i + 1`. The landing
    /// is the one step that reads the records; numbers are placed from their
    /// values and text is borrowed from the records, so nothing is rendered
    /// to text and parsed back. Reads never decode the records back.
    pub fn land(name: &str, records: &[RolloutRecord]) -> Result<Self, LanesRefusal> {
        let mut rows: Vec<Vec<Option<Datum<'_>>>> = Vec::with_capacity(records.len());
        for (i, r) in records.iter().enumerate() {
            rows.push(vec![
                Some(Datum::Int(i as i64 + 1)),
                Some(Datum::Text(&r.problem_id)),
                Some(Datum::Text(&r.rollout_id)),
                Some(Datum::Int(i64::from(r.sequence_order))),
                r.grader_id.as_deref().map(Datum::Text),
                r.reward
                    .map(milli)
                    .transpose()?
                    .map(|m| Datum::Int(i64::from(m))),
            ]);
        }
        let mut table = Table::from_rows(name, ROLLOUT_LANES_CLASS, &COLUMNS, &[], &declared())?;
        table.append_values(&rows)?;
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

    fn witness(&self) -> Witness<'_, IntakeView, Owner> {
        let w = self.table.witness();
        Witness {
            binding: w.binding,
            store: w.store,
            view: w.view,
            frames: w.frames,
            source: w.source,
        }
    }

    /// The rows of one GRPO group, in row order: one recipe, folded as one
    /// mask, answered positionally.
    pub fn group(&self, problem_id: &str) -> Result<Group<'_>, LanesRefusal> {
        if problem_id.contains(['"', '\\', '\n', '\r', ';', '{', '}']) {
            return Err(LanesRefusal::GroupKey(problem_id.to_owned()));
        }
        let src = format!(
            ".p = .properties.problem.value\n\
             if .p != \"{problem_id}\" {{ abort }}\n\
             del(.p)\n\
             .rollout = .properties.rollout.value\n\
             .grader = .properties.grader.value\n\
             .seq = .properties.seq.value\n\
             .reward = .properties.reward.value"
        );
        let w = self.table.witness();
        let class = lance_graph_dt64::view_class(w.binding.class());
        let frame = self.table.frame();
        let recipe = Recipe::compile(&src, w.view, class)?
            .resolve_text(&frame, |iri, text| self.table.code_for(&frame, iri, text))?;
        let rows = recipe.materialize_rows(&self.witness())?;
        let col = |n: &str| rows.names().iter().position(|x| x == n);
        let (Some(rollout), Some(grader), Some(seq), Some(reward)) =
            (col("rollout"), col("grader"), col("seq"), col("reward"))
        else {
            return Err(LanesRefusal::Shape("group lanes"));
        };
        Ok(Group {
            lanes: self,
            rows,
            cols: [rollout, grader, seq, reward],
        })
    }
}

/// The positions of one group and the lanes read at them. Holds no values.
pub struct Group<'t> {
    lanes: &'t RolloutLanes,
    rows: Rows<'t>,
    /// rollout, grader, seq, reward
    cols: [usize; 4],
}

impl Group<'_> {
    /// The number of rows in the group.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// True when the group has no rows.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The text code of a cell, or `None` when it is absent.
    fn code(&self, row: usize, col: usize) -> Option<u32> {
        self.rows
            .present(row, col)
            .then(|| self.rows.get(row, col).as_code())
            .flatten()
    }

    fn number(&self, row: usize, col: usize) -> Option<i32> {
        self.rows
            .present(row, col)
            .then(|| self.rows.get(row, col).as_i32())
            .flatten()
    }

    /// (rollout code, grader code, reward thousandths) per row, as the
    /// table's own codes: the input to [`disagreements`] on the cold side.
    /// Rows without a grader or a reward are skipped; they carry no verdict.
    pub fn verdict_codes(&self) -> Vec<(u32, u32, i32)> {
        let [rollout, grader, _, reward] = self.cols;
        (0..self.rows.len())
            .filter_map(|r| {
                Some((
                    self.code(r, rollout)?,
                    self.code(r, grader)?,
                    self.number(r, reward)?,
                ))
            })
            .collect()
    }

    /// Decode a rollout code through the table's code table, under the frame
    /// the group was read in.
    pub fn rollout_of(&self, code: u32) -> Option<String> {
        self.lanes
            .table
            .code_key_at(self.rows.frame(), "rollout", code)
    }

    /// Build the group's grades: the one place values are materialized.
    pub fn grades(&self) -> Vec<Grade> {
        let [rollout, grader, seq, reward] = self.cols;
        let text = |r: usize, c: usize, name: &str| {
            self.code(r, c)
                .and_then(|code| self.lanes.table.code_key_at(self.rows.frame(), name, code))
        };
        (0..self.rows.len())
            .map(|r| Grade {
                rollout_id: text(r, rollout, "rollout").unwrap_or_default(),
                grader_id: text(r, grader, "grader"),
                sequence_order: self.number(r, seq).unwrap_or_default(),
                reward_milli: match self.rows.present(r, reward) {
                    true => self.rows.get(r, reward).as_i32(),
                    false => None,
                },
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
    /// FAILS IF: the lanes path gains a DataFusion scanner, a SQL session or a
    /// JSON round trip. The check reads this module's code above the tests.
    #[test]
    fn the_lanes_path_names_no_scanner_or_json() {
        let src = include_str!("rollout_lanes.rs");
        let code = src.split("#[cfg(test)]").next().unwrap_or(src);
        for banned in [
            "datafusion",
            "SessionContext",
            "scan()",
            "scanner",
            "serde_json",
            "RecordBatch",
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
