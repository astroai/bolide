//! Which rows of a table somebody wants.
//!
//! A test knows three answers, as in SQL: nobody can say whether a missing value is larger than another one. A row is
//! chosen only if the answer is yes.

use std::cmp::Ordering;
use std::ops::Range;

use bolide_base::{Array, DType, Element as Number, Error, Result, pool};
use bolide_pack::wide::{Work, with_wide_vectors};

use super::arrow::Encoding;
use super::layout::{Column, Element, Missing, Table, range};
use super::read::{Choice, Job, LEAST_ROWS, MOST_PICKED, Near, Reader, Values};
use super::text;

/// Rows in memory that a thread takes at once.
const ROWS: usize = 32 << 10;
/// Rows with so many bytes stay in the cache of a core while it tests them and takes what is wanted.
const IN_CACHE: usize = 1 << 20;

/// A test as somebody writes it.
#[derive(Clone, Debug)]
pub enum Test {
    And(Box<Test>, Box<Test>),
    Or(Box<Test>, Box<Test>),
    /// No for all rows in which a value that the test compares is missing.
    Not(Box<Test>),
    Compare(String, Op, Literal),
    /// Whether the value is one of these, or with `true` none of them.
    OneOf(String, Vec<Literal>, bool),
    /// Whether it is between these two, or with `true` outside of them.
    Between(String, Literal, Literal, bool),
    /// Whether it is missing, or with `true` whether it is there.
    IsMissing(String, bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Equal,
    Different,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Literal {
    Null,
    Bool(bool),
    /// One that is larger than any column can hold can be cut to the largest number of this type.
    Integer(i128),
    Real(f64),
    /// In the encoding of the column.
    Text(Vec<u8>),
}

/// What the text of a column is compared as.
#[derive(Clone, Copy, Debug)]
pub struct Terms {
    /// Whether the blanks at the end of a text do not count.
    pub strips: bool,
    /// Whether a number that stands for a missing value counts as one.
    pub sees_missing: bool,
    /// What the bytes of a text mean, and they have to be right. Without it they are compared as they are.
    pub encoding: Option<Encoding>,
}

/// Answers that are looked at together, because most tests hold for few rows.
const BLOCK: usize = 16;

/// The answers, in this order so that `and` is the least of two, and `or` the largest.
const NO: u8 = 0;
const UNKNOWN: u8 = 1;
const YES: u8 = 2;

/// A test of a certain table.
pub struct Plan {
    root: Node,
    columns: Vec<Tested>,
    /// The same by their numbers in the table.
    indexes: Vec<usize>,
    terms: Terms,
}

/// A column that a test needs.
struct Tested {
    name: String,
    /// Bytes of a text.
    width: usize,
    dtype: DType,
    is_text: bool,
    /// The number that stands for a missing value.
    missing: Option<i128>,
}

enum Node {
    And(Box<Node>, Box<Node>),
    Or(Box<Node>, Box<Node>),
    /// The other answer, if there is one.
    Inverse(Box<Node>),
    /// The other answer, but no if a value of these columns is missing.
    Not(Box<Node>, Vec<usize>),
    Check(usize, Check),
    IsMissing(usize, bool),
}

enum Check {
    /// Integers from the first to the last of these, or with `true` all others.
    Within(i128, i128, bool),
    Real(Op, f64),
    Text(Op, Vec<u8>),
    /// Integers as they are in the memory, or the bits of real numbers, in order.
    Numbers(Vec<i64>),
    Texts(Vec<Vec<u8>>),
    Always(bool),
}

impl Op {
    fn holds(self, order: Ordering) -> bool {
        match self {
            Op::Equal => order.is_eq(),
            Op::Different => order.is_ne(),
            Op::Less => order.is_lt(),
            Op::LessOrEqual => order.is_le(),
            Op::Greater => order.is_gt(),
            Op::GreaterOrEqual => order.is_ge(),
        }
    }

    fn sign(self) -> &'static str {
        match self {
            Op::Equal => "==",
            Op::Different => "!=",
            Op::Less => "<",
            Op::LessOrEqual => "<=",
            Op::Greater => ">",
            Op::GreaterOrEqual => ">=",
        }
    }
}

impl std::fmt::Display for Literal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Literal::Null => f.write_str("NULL"),
            Literal::Bool(value) => f.write_str(if *value { "TRUE" } else { "FALSE" }),
            Literal::Integer(value) => write!(f, "{value}"),
            Literal::Real(value) => write!(f, "{value:?}"),
            Literal::Text(value) => write!(f, "'{}'", String::from_utf8_lossy(value)),
        }
    }
}

impl Test {
    /// The names of the columns that it needs, each once.
    pub fn columns(&self) -> Vec<&str> {
        let mut names = Vec::new();
        self.each_leaf(&mut |name, _| {
            if !names.contains(&name) {
                names.push(name);
            }
        });
        names
    }

    fn each_leaf<'a>(&'a self, see: &mut dyn FnMut(&'a str, bool)) {
        match self {
            Test::And(a, b) | Test::Or(a, b) => {
                a.each_leaf(see);
                b.each_leaf(see);
            }
            Test::Not(inner) => inner.each_leaf(see),
            Test::Compare(name, ..) | Test::OneOf(name, ..) | Test::Between(name, ..) => see(name, true),
            Test::IsMissing(name, _) => see(name, false),
        }
    }
}

/// A column in memory, with a value for each row, or as many bytes of a text.
pub struct InMemory<'a> {
    pub name: String,
    pub dtype: DType,
    /// How many bytes a text has.
    pub text: Option<usize>,
    /// The number that stands for a missing value.
    pub missing: Option<i128>,
    pub bytes: &'a [u8],
}

impl Plan {
    pub fn new(table: &Table, test: &Test, terms: Terms) -> Result<Plan> {
        let mut indexes = Vec::new();
        let tested = |name: &str| {
            let index = table.index(name)?;
            let column = &table.columns[index];
            column.check()?;
            check_shape(column)?;
            let missing = match column.missing() {
                Some(Missing::Integer(number)) if terms.sees_missing => Some(number),
                _ => None,
            };
            indexes.push(index);
            Ok(Tested {
                name: column.name.clone(),
                width: column.repeat,
                dtype: column.dtype(),
                is_text: column.element == Element::Character,
                missing,
            })
        };
        let plan = Plan::of(test, terms, tested)?;
        Ok(Plan { indexes, ..plan })
    }

    fn of(test: &Test, terms: Terms, tested: impl FnMut(&str) -> Result<Tested>) -> Result<Plan> {
        let names = test.columns();
        let mut plan = Plan {
            root: Node::Check(0, Check::Always(true)),
            columns: names.iter().copied().map(tested).collect::<Result<_>>()?,
            indexes: Vec::new(),
            terms,
        };
        plan.root = plan.node(test, &names)?;
        Ok(plan)
    }

    fn node(&self, test: &Test, names: &[&str]) -> Result<Node> {
        let index = |name: &str| names.iter().position(|other| *other == name).unwrap_or(0);
        let inverse = |node: Node, is_inverse: bool| {
            if is_inverse {
                Node::Inverse(Box::new(node))
            } else {
                node
            }
        };
        Ok(match test {
            Test::And(a, b) => Node::And(Box::new(self.node(a, names)?), Box::new(self.node(b, names)?)),
            Test::Or(a, b) => Node::Or(Box::new(self.node(a, names)?), Box::new(self.node(b, names)?)),
            Test::Not(inner) => {
                let (mut needed, mut compares) = (Vec::new(), false);
                inner.each_leaf(&mut |name, is_comparison| {
                    needed.push(index(name));
                    compares |= is_comparison;
                });
                if !compares {
                    needed.clear();
                }
                Node::Not(Box::new(self.node(inner, names)?), needed)
            }
            Test::Compare(name, op, literal) => {
                let at = index(name);
                Node::Check(at, self.columns[at].check(name, *op, literal)?)
            }
            Test::OneOf(name, literals, is_inverse) => {
                let at = index(name);
                inverse(Node::Check(at, self.columns[at].one_of(name, literals)?), *is_inverse)
            }
            Test::Between(name, low, high, is_inverse) => {
                if [low, high].contains(&&Literal::Null) {
                    return Err(Error::Argument("where BETWEEN does not support NULL bounds".into()));
                }
                let at = index(name);
                let low = self.columns[at].check(name, Op::GreaterOrEqual, low)?;
                let high = self.columns[at].check(name, Op::LessOrEqual, high)?;
                let both = Node::And(Box::new(Node::Check(at, low)), Box::new(Node::Check(at, high)));
                inverse(both, *is_inverse)
            }
            Test::IsMissing(name, is_inverse) => Node::IsMissing(index(name), *is_inverse),
        })
    }
}

/// Only one value for each row can be compared.
fn check_shape(column: &Column) -> Result<()> {
    let name = &column.name;
    let is_complex = matches!(column.dtype(), DType::Complex64 | DType::Complex128);
    let why = if column.is_ragged() {
        "list/VLA column"
    } else if column.element != Element::Character && column.repeat != 1 {
        "fixed-size vector column"
    } else if is_complex {
        "complex column"
    } else {
        return Ok(());
    };
    Err(Error::Argument(format!("where does not support {why} '{name}'")))
}

impl Tested {
    fn check_text(&self, values: &Array, encoding: Option<Encoding>) -> Result<()> {
        match encoding {
            Some(encoding) if self.is_text && !encoding.has(values.bytes(), self.width) => Err(Error::Encoding(
                format!("column '{}' has text that is wrong in its encoding", self.name),
            )),
            _ => Ok(()),
        }
    }

    fn is_real(&self) -> bool {
        matches!(self.dtype, DType::Float32 | DType::Float64)
    }

    fn check(&self, name: &str, op: Op, literal: &Literal) -> Result<Check> {
        let failed = || {
            Error::Argument(format!(
                "where cannot compare column '{name}' ({}) with {literal} using '{}'",
                if self.is_text { "text" } else { self.dtype.name() },
                op.sign()
            ))
        };
        if self.is_text {
            return match (literal, op) {
                (Literal::Text(text), _) => Ok(Check::Text(op, text.clone())),
                // Text is never missing.
                (Literal::Null, Op::Equal | Op::Different) => Ok(Check::Always(op == Op::Different)),
                (Literal::Null, _) => {
                    let why = "where comparisons with null only support == and !=";
                    Err(Error::Argument(why.into()))
                }
                _ => Err(failed()),
            };
        }
        if *literal == Literal::Null {
            return Err(Error::Argument(format!(
                "where cannot compare numeric column '{name}' with NULL using '{}'; use '{name} IS NULL' or '{name} \
                 IS NOT NULL'",
                op.sign()
            )));
        }
        if self.dtype == DType::Bool {
            return Ok(within(op, logical(name, literal)?.into(), None, self.dtype));
        }
        if self.is_real() {
            let number = match literal {
                Literal::Bool(value) => f64::from(*value),
                Literal::Integer(value) => *value as f64,
                Literal::Real(value) => *value,
                Literal::Text(text) => as_number(text).ok_or_else(failed)?,
                Literal::Null => return Err(failed()),
            };
            // The number becomes the closest one that the column can hold, so that it finds what it looks like.
            let is_single = self.dtype == DType::Float32;
            return Ok(Check::Real(
                op,
                if is_single { f64::from(number as f32) } else { number },
            ));
        }
        match literal {
            Literal::Bool(value) => Ok(within(op, (*value).into(), None, self.dtype)),
            Literal::Integer(value) => Ok(within(op, *value, None, self.dtype)),
            Literal::Real(value) if value.is_nan() => Ok(Check::Always(op == Op::Different)),
            Literal::Real(value) => {
                // This is beyond all integers of any column.
                let value = value.clamp(-1e30, 1e30);
                Ok(within(
                    op,
                    value.floor() as i128,
                    Some(value.ceil() as i128),
                    self.dtype,
                ))
            }
            _ => Err(failed()),
        }
    }

    fn one_of(&self, name: &str, literals: &[Literal]) -> Result<Check> {
        let literals = literals.iter().filter(|literal| **literal != Literal::Null);
        let checks = literals.map(|literal| self.check(name, Op::Equal, literal));
        let (mut numbers, mut texts) = (Vec::new(), Vec::new());
        for check in checks {
            match check? {
                Check::Within(first, last, false) if first == last => numbers.push(first as i64),
                Check::Real(_, number) if !number.is_nan() => numbers.push(bits(number)),
                Check::Text(_, text) => texts.push(text),
                // No row has this value.
                _ => {}
            }
        }
        numbers.sort_unstable();
        texts.sort_unstable();
        Ok(if self.is_text {
            Check::Texts(texts)
        } else {
            Check::Numbers(numbers)
        })
    }
}

fn as_number(text: &[u8]) -> Option<f64> {
    std::str::from_utf8(text).ok()?.trim().parse().ok()
}

/// The bits of a number, which are the same for 0 and -0.
fn bits(number: f64) -> i64 {
    (number + 0.0).to_bits() as i64
}

/// The integers of a type for which a comparison holds. A fraction lies between `floor` and `ceil`.
fn within(op: Op, floor: i128, ceil: Option<i128>, dtype: DType) -> Check {
    let ceil = ceil.unwrap_or(floor);
    let (low, high) = range(dtype);
    let (first, last) = match op {
        // No integer is equal to a fraction, and then the first comes after the last.
        Op::Equal | Op::Different => (ceil, floor),
        Op::Greater => (floor.saturating_add(1), high),
        Op::GreaterOrEqual => (ceil, high),
        Op::Less => (low, ceil.saturating_sub(1)),
        Op::LessOrEqual => (low, floor),
    };
    let (first, last, is_other) = (first.max(low), last.min(high), op == Op::Different);
    if first > last {
        return Check::Always(is_other);
    }
    Check::Within(first, last, is_other)
}

fn logical(name: &str, literal: &Literal) -> Result<bool> {
    let found = match literal {
        Literal::Bool(value) => Some(*value),
        Literal::Integer(value @ 0..=1) => Some(*value == 1),
        Literal::Real(value) if *value == 0.0 || *value == 1.0 => Some(*value == 1.0),
        Literal::Text(text) => match &text.trim_ascii().to_ascii_lowercase()[..] {
            b"true" | b"t" | b"yes" => Some(true),
            b"false" | b"f" | b"no" => Some(false),
            _ => None,
        },
        _ => None,
    };
    found.ok_or_else(|| {
        Error::Argument(format!(
            "where compares logical column '{name}' with {literal}, which is not a logical value; use TRUE/FALSE, \
             T/F or 0/1"
        ))
    })
}

impl Reader<'_> {
    /// The rows of `choice` for which the answer is yes, in their order.
    pub fn matches(&self, choice: Choice<'_>, plan: &Plan) -> Result<Vec<usize>> {
        if self.table.packed.is_some() {
            let values = self.read(choice, &plan.indexes)?;
            let cells: Vec<_> = values
                .iter()
                .filter_map(|values| match values {
                    Values::Same(array) => Some((array.bytes(), array.bytes().len() / choice.len().max(1))),
                    Values::Ragged { .. } => None,
                })
                .collect();
            let gather = |rows, out: &mut [&mut [u8]]| copy(&cells, rows, out);
            return Ok(plan.select(choice, ROWS, self.threads, gather, Ok)?.concat());
        }
        let jobs = plan.indexes.iter().map(|&index| Job::new(&self.table.columns[index]));
        let jobs: Vec<_> = jobs.collect();
        let near = Near::new(*self, choice, &jobs)?;
        near.with_soon(|soon| {
            let gather = |rows, out: &mut [&mut [u8]]| {
                near.gather(rows, out, soon).map_err(|(index, error)| match index {
                    Some(index) => error.at(format_args!("Failed to read column {}", plan.columns[index].name)),
                    None => error,
                })
            };
            Ok(plan.select(choice, near.at_once, self.threads, gather, Ok)?.concat())
        })
    }

    /// The values of some columns in the rows of `choice` for which the answer is yes, and how many these are.
    pub fn read_matches(&self, choice: Choice<'_>, plan: &Plan, indexes: &[usize]) -> Result<(usize, Vec<Values>)> {
        if let Some(found) = self.read_in_passing(choice, plan, indexes)? {
            return Ok(found);
        }
        let rows = self.matches(choice, plan)?;
        Ok((rows.len(), self.read(Choice::List(&rows), indexes)?))
    }

    /// The same in one go, as long as the bytes of a row that the test needs are in the cache. It is None if the rows
    /// have to be read from the file, or if a value takes much memory.
    fn read_in_passing(
        &self,
        choice: Choice<'_>,
        plan: &Plan,
        indexes: &[usize],
    ) -> Result<Option<(usize, Vec<Values>)>> {
        let columns: Vec<_> = indexes.iter().map(|&index| &self.table.columns[index]).collect();
        let largest = columns.iter().map(|column| column.cell.len()).max().unwrap_or(0);
        if self.table.packed.is_some() || columns.iter().any(|column| column.is_ragged()) || largest > MOST_PICKED {
            return Ok(None);
        }
        columns.iter().try_for_each(|column| column.check())?;
        let jobs = |indexes: &[usize]| -> Vec<_> {
            let columns = indexes.iter().map(|&index| &self.table.columns[index]);
            columns.map(Job::new).collect()
        };
        let (tested, wanted) = (jobs(&plan.indexes), jobs(indexes));
        let (test, near) = (Near::new(*self, choice, &tested)?, Near::new(*self, choice, &wanted)?);
        if !test.is_seen() || !near.is_seen() {
            return Ok(None);
        }
        let failed = |name: &str, error: Error| error.at(format_args!("Failed to read column {name}"));
        let at_once = (IN_CACHE / self.table.row.max(1))
            .max(LEAST_ROWS)
            .min(near.most_picked());
        let found = test.with_soon(|soon| {
            let gather = |rows, out: &mut [&mut [u8]]| {
                test.gather(rows, out, soon).map_err(|(index, error)| match index {
                    Some(index) => failed(&plan.columns[index].name, error),
                    None => error,
                })
            };
            let pick = |rows: Vec<usize>| {
                let sizes = columns
                    .iter()
                    .map(|column| column.dtype().size() * column.shape(rows.len()).iter().product::<usize>());
                let sizes: Vec<_> = sizes.collect();
                let mut values = Array::new(DType::UInt8, &[sizes.iter().sum()])?;
                let mut rest = values.bytes_mut();
                let part = |size: &usize| rest.split_off_mut(..*size).expect("there is room for all of them");
                let mut out: Vec<_> = sizes.iter().map(part).collect();
                near.pick(&rows, &mut out).map_err(|(index, error)| match index {
                    Some(index) => failed(&columns[index].name, error),
                    None => error,
                })?;
                Ok((rows.len(), values))
            };
            plan.select(choice, at_once.min(test.at_once), self.threads, gather, pick)
        })?;
        let rows = found.iter().map(|(rows, _)| rows).sum();
        let arrays = columns
            .iter()
            .map(|column| Array::new(column.dtype(), &column.shape(rows)));
        let mut arrays = arrays.collect::<Result<Vec<_>>>()?;
        let mut parts: Vec<_> = found
            .iter()
            .map(|(count, values)| (*count, values.bytes(), Vec::new()))
            .collect();
        for array in &mut arrays {
            let mut rest = array.bytes_mut();
            let size = rest.len().checked_div(rows).unwrap_or(0);
            for (count, _, out) in &mut parts {
                out.push(rest.split_off_mut(..*count * size).expect("the array has all rows"));
            }
        }
        pool::run_each(parts, self.threads, |(_, mut values, out)| {
            for out in out {
                let (now, later) = values.split_at(out.len());
                out.copy_from_slice(now);
                values = later;
            }
            Ok::<_, Error>(())
        })?;
        Ok(Some((rows, arrays.into_iter().map(Values::Same).collect())))
    }
}

/// The rows of columns in memory for which the answer to a test is yes. All columns have so many rows.
pub fn matches(columns: &[InMemory<'_>], rows: usize, test: &Test, terms: Terms, threads: usize) -> Result<Vec<usize>> {
    let mut cells = Vec::new();
    let tested = |name: &str| {
        let column = columns.iter().find(|column| column.name == name);
        let column = column.ok_or_else(|| Error::Argument(format!("Column not found: {name}")))?;
        let width = column.text.unwrap_or(1);
        let size = width * column.dtype.size();
        if column.bytes.len() != rows * size {
            return Err(Error::Argument(format!("column '{name}' has another number of rows")));
        }
        cells.push((column.bytes, size));
        Ok(Tested {
            name: name.to_owned(),
            width,
            dtype: column.dtype,
            is_text: column.text.is_some(),
            missing: column.missing.filter(|_| terms.sees_missing),
        })
    };
    let plan = Plan::of(test, terms, tested)?;
    let gather = |rows, out: &mut [&mut [u8]]| copy(&cells, rows, out);
    Ok(plan.select(Choice::Span(0, rows), ROWS, threads, gather, Ok)?.concat())
}

/// Fill `out` with some rows of columns in memory, of which there are the bytes and the size of a cell.
fn copy(cells: &[(&[u8], usize)], rows: Range<usize>, out: &mut [&mut [u8]]) -> Result<()> {
    for (out, (bytes, size)) in out.iter_mut().zip(cells) {
        out.copy_from_slice(&bytes[rows.start * size..rows.end * size]);
    }
    Ok(())
}

impl Plan {
    /// What `finish` makes of the rows for which the answer is yes, in pieces. `gather` gets the values of the columns in
    /// some rows.
    fn select<T: Send>(
        &self,
        choice: Choice<'_>,
        at_once: usize,
        threads: usize,
        gather: impl Fn(Range<usize>, &mut [&mut [u8]]) -> Result<()> + Sync,
        finish: impl Fn(Vec<usize>) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        let mut done: Vec<_> = (0..choice.len().div_ceil(at_once)).map(|_| None).collect();
        let pieces = done.iter_mut().enumerate().collect();
        pool::run_each(pieces, threads, |(piece, done): (usize, &mut Option<T>)| {
            let start = piece * at_once;
            let rows = start..choice.len().min(start + at_once);
            let room = |column: &Tested| Array::new(column.dtype, &[rows.len() * column.width]);
            let mut values = self.columns.iter().map(room).collect::<Result<Vec<_>>>()?;
            let mut out: Vec<_> = values.iter_mut().map(Array::bytes_mut).collect();
            gather(rows.clone(), &mut out)?;
            for (column, values) in self.columns.iter().zip(&values) {
                column.check_text(values, self.terms.encoding)?;
            }
            let mut answers = vec![NO; rows.len()];
            self.answer(&self.root, &values, &mut answers);
            let mut found = vec![0; answers.iter().filter(|&&answer| answer == YES).count() + BLOCK];
            let mut kept = 0;
            let mut keep = |row: usize, answer: u8| {
                // Without a branch, which would be a guess for every row.
                found[kept] = row;
                kept += usize::from(answer == YES);
            };
            let (blocks, rest) = answers.as_chunks::<BLOCK>();
            for (block, start) in blocks.iter().zip(rows.clone().step_by(BLOCK)) {
                if block.contains(&YES) {
                    for (at, answer) in (start..).zip(block) {
                        keep(choice.row(at), *answer);
                    }
                }
            }
            for (at, answer) in (rows.end - rest.len()..).zip(rest) {
                keep(choice.row(at), *answer);
            }
            found.truncate(kept);
            *done = Some(finish(found)?);
            Ok(())
        })?;
        Ok(done.into_iter().flatten().collect())
    }
}

/// Compare the values of a column in some rows.
struct Compare<'a> {
    check: &'a Check,
    column: &'a Tested,
    values: &'a Array,
    terms: Terms,
    out: &'a mut [u8],
}

impl Work for Compare<'_> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        self.check.answer(self.column, self.values, self.terms, self.out);
    }
}

impl Plan {
    fn answer(&self, node: &Node, values: &[Array], out: &mut [u8]) {
        match node {
            Node::And(a, b) | Node::Or(a, b) => {
                self.answer(a, values, out);
                let mut other = vec![NO; out.len()];
                self.answer(b, values, &mut other);
                let is_and = matches!(node, Node::And(..));
                for (a, b) in out.iter_mut().zip(other) {
                    *a = if is_and { b.min(*a) } else { b.max(*a) };
                }
            }
            Node::Inverse(inner) => {
                self.answer(inner, values, out);
                out.iter_mut().for_each(|answer| *answer = YES - *answer);
            }
            Node::Not(inner, needed) => {
                self.answer(inner, values, out);
                out.iter_mut()
                    .for_each(|answer| *answer = if *answer == YES { NO } else { YES });
                for &index in needed {
                    self.columns[index].mark_missing(&values[index], out, NO);
                }
            }
            Node::Check(index, check) => {
                with_wide_vectors(Compare {
                    check,
                    column: &self.columns[*index],
                    values: &values[*index],
                    terms: self.terms,
                    out,
                });
            }
            Node::IsMissing(index, is_inverse) => {
                let (found, other) = if *is_inverse { (NO, YES) } else { (YES, NO) };
                out.fill(other);
                self.columns[*index].mark_missing(&values[*index], out, found);
            }
        }
    }
}

impl Tested {
    /// Give this answer for all rows whose value is missing.
    #[inline(always)]
    fn mark_missing(&self, values: &Array, out: &mut [u8], answer: u8) {
        match self.dtype {
            DType::Float32 => mark(values.numbers::<f32>(), out, answer, |x| x.is_nan()),
            DType::Float64 => mark(values.numbers::<f64>(), out, answer, |x| x.is_nan()),
            _ => {
                let Some(missing) = self.missing else { return };
                integers(values, IsOne { missing, answer, out });
            }
        }
    }
}

#[inline(always)]
fn mark<T: Copy>(values: &[T], out: &mut [u8], answer: u8, is_missing: impl Fn(T) -> bool) {
    for (value, out) in values.iter().zip(out) {
        *out = if is_missing(*value) { answer } else { *out };
    }
}

/// Something to do with integers of any type.
trait WithIntegers {
    fn run<T: Number + Ord + TryFrom<i128> + Into<i128>>(self, values: &[T]);
}

#[inline(always)]
fn integers(values: &Array, work: impl WithIntegers) {
    match values.dtype() {
        DType::UInt8 => work.run(values.numbers::<u8>()),
        DType::Int8 => work.run(values.numbers::<i8>()),
        DType::UInt16 => work.run(values.numbers::<u16>()),
        DType::Int16 => work.run(values.numbers::<i16>()),
        DType::UInt32 => work.run(values.numbers::<u32>()),
        DType::Int32 => work.run(values.numbers::<i32>()),
        DType::UInt64 => work.run(values.numbers::<u64>()),
        DType::Int64 => work.run(values.numbers::<i64>()),
        _ => {}
    }
}

struct IsOne<'a> {
    missing: i128,
    answer: u8,
    out: &'a mut [u8],
}

impl WithIntegers for IsOne<'_> {
    #[inline(always)]
    fn run<T: Number + Ord + TryFrom<i128> + Into<i128>>(self, values: &[T]) {
        // No row has a value that the type cannot hold.
        if let Ok(missing) = T::try_from(self.missing) {
            mark(values, self.out, self.answer, |value| value == missing);
        }
    }
}

struct IsWithin<'a> {
    first: i128,
    last: i128,
    is_other: bool,
    out: &'a mut [u8],
}

impl WithIntegers for IsWithin<'_> {
    #[inline(always)]
    fn run<T: Number + Ord + TryFrom<i128> + Into<i128>>(self, values: &[T]) {
        if let (Ok(first), Ok(last)) = (T::try_from(self.first), T::try_from(self.last)) {
            let is_other = self.is_other;
            answer(values, self.out, |value| {
                ((first <= value) & (value <= last)) != is_other
            });
        }
    }
}

struct IsOneOf<'a>(&'a [i64], &'a mut [u8]);

impl WithIntegers for IsOneOf<'_> {
    #[inline(always)]
    fn run<T: Number + Ord + TryFrom<i128> + Into<i128>>(self, values: &[T]) {
        answer(values, self.1, |value| {
            self.0.binary_search(&(value.into() as i64)).is_ok()
        });
    }
}

#[inline(always)]
fn answer<T: Copy>(values: &[T], out: &mut [u8], is_so: impl Fn(T) -> bool) {
    for (value, out) in values.iter().zip(out) {
        *out = if is_so(*value) { YES } else { NO };
    }
}

/// The same with [`UNKNOWN`] for what is not a number.
#[inline(always)]
fn answer_real<T: Copy>(values: &[T], out: &mut [u8], is_nan: impl Fn(T) -> bool, is_so: impl Fn(T) -> bool) {
    for (&value, out) in values.iter().zip(out) {
        let answer = if is_so(value) { YES } else { NO };
        *out = if is_nan(value) { UNKNOWN } else { answer };
    }
}

macro_rules! real {
    ($type:ty, $values:expr, $op:expr, $number:expr, $out:expr) => {{
        let (values, number) = ($values.numbers::<$type>(), $number as $type);
        // A missing value is not a number, so one look at each is enough for both questions.
        match $op {
            Op::Equal => answer_real(values, $out, <$type>::is_nan, |x| x == number),
            Op::Different => answer_real(values, $out, <$type>::is_nan, |x| x != number),
            Op::Less => answer_real(values, $out, <$type>::is_nan, |x| x < number),
            Op::LessOrEqual => answer_real(values, $out, <$type>::is_nan, |x| x <= number),
            Op::Greater => answer_real(values, $out, <$type>::is_nan, |x| x > number),
            Op::GreaterOrEqual => answer_real(values, $out, <$type>::is_nan, |x| x >= number),
        }
    }};
}

impl Check {
    #[inline(always)]
    fn answer(&self, column: &Tested, values: &Array, terms: Terms, out: &mut [u8]) {
        match self {
            Check::Always(value) => out.fill(if *value { YES } else { NO }),
            &Check::Within(first, last, is_other) if column.dtype == DType::Bool => {
                answer(values.bytes(), out, |x| {
                    ((first..=last).contains(&x.into())) != is_other
                });
            }
            &Check::Within(first, last, is_other) => integers(
                values,
                IsWithin {
                    first,
                    last,
                    is_other,
                    out,
                },
            ),
            Check::Real(op, number) if column.dtype == DType::Float32 => {
                return real!(f32, values, op, *number, out);
            }
            Check::Real(op, number) => return real!(f64, values, op, *number, out),
            Check::Numbers(numbers) => match column.dtype {
                DType::Bool => answer(values.bytes(), out, |x| numbers.contains(&x.into())),
                DType::Float32 => answer(values.numbers::<f32>(), out, |x| {
                    numbers.binary_search(&bits(x.into())).is_ok()
                }),
                DType::Float64 => answer(values.numbers::<f64>(), out, |x| {
                    numbers.binary_search(&bits(x)).is_ok()
                }),
                _ => integers(values, IsOneOf(numbers, out)),
            },
            Check::Text(op, literal) => texts(column, values, terms, out, |text| op.holds(text.cmp(literal))),
            Check::Texts(all) => texts(column, values, terms, out, |text| {
                all.binary_search_by(|other| other[..].cmp(text)).is_ok()
            }),
        }
        column.mark_missing(values, out, UNKNOWN);
    }
}

fn texts(column: &Tested, values: &Array, terms: Terms, out: &mut [u8], is_so: impl Fn(&[u8]) -> bool) {
    let width = column.width;
    let is_latin = terms.encoding == Some(Encoding::Latin1);
    for (row, out) in out.iter_mut().enumerate() {
        let cell = text::shown(&values.bytes()[row * width..][..width], terms.strips);
        let holds = if is_latin && !cell.is_ascii() {
            // The text of a test is in UTF-8.
            is_so(cell.iter().map(|&c| char::from(c)).collect::<String>().as_bytes())
        } else {
            is_so(cell)
        };
        *out = if holds { YES } else { NO };
    }
}
