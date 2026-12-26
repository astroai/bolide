//! Tables: every kind of column, any choice of rows, and what a damaged table does.

use std::sync::Arc;

use bolide_base::{Array, DType, Error};
use bolide_fits::Fits;
use bolide_fits::tables::arrow::{self, Encoding, Wishes};
use bolide_fits::tables::{Choice, Literal, Op, Plan, Table, Terms, Test, Values};
use common::{Random, Temporary, hdu};
use pack::pack;

mod common;
mod pack;

/// The name and the format of a column, and more cards such as `TZERO` with their values.
type Described<'a> = (&'a str, &'a str, &'a [(&'a str, &'a str)]);

/// The bytes of a table.
fn table(kind: &str, rows: &[Vec<u8>], heap: &[u8], columns: &[Described<'_>]) -> Vec<u8> {
    let mut cards = vec![
        format!("XTENSION= '{kind:8}'"),
        "BITPIX  =                    8".into(),
        "NAXIS   =                    2".into(),
        format!("NAXIS1  = {:20}", rows.first().map_or(0, Vec::len)),
        format!("NAXIS2  = {:20}", rows.len()),
        format!("PCOUNT  = {:20}", heap.len()),
        "GCOUNT  =                    1".into(),
        format!("TFIELDS = {:20}", columns.len()),
    ];
    for (i, (name, format, more)) in columns.iter().enumerate() {
        let i = i + 1;
        cards.push(format!("{:8}= '{name}'", format!("TTYPE{i}")));
        cards.push(format!("{:8}= '{format}'", format!("TFORM{i}")));
        cards.extend(
            more.iter()
                .map(|(key, value)| format!("{:8}= {value}", format!("{key}{i}"))),
        );
    }
    let empty = [
        "SIMPLE  =                    T",
        "BITPIX  =                    8",
        "NAXIS   =                    0",
    ];
    let cards: Vec<_> = cards.iter().map(|card| &card[..]).collect();
    [hdu(&empty, &[]), hdu(&cards, &[&rows.concat()[..], heap].concat())].concat()
}

fn open(bytes: Vec<u8>) -> (Fits, Arc<Table>) {
    let fits = Fits::in_memory(bytes);
    let table = fits.table(1).unwrap();
    (fits, table)
}

fn read(fits: &Fits, table: &Table, choice: Choice<'_>, name: &str) -> Array {
    match one(fits, table, choice, name) {
        Values::Same(array) => array,
        Values::Ragged { .. } => panic!("{name} is ragged"),
    }
}

fn one(fits: &Fits, table: &Table, choice: Choice<'_>, name: &str) -> Values {
    let index = table.index(name).unwrap();
    fits.reader(table, 2).read(choice, &[index]).unwrap().remove(0)
}

/// Rows with a number in several forms, a text, bits and logical values.
fn all_kinds() -> Vec<u8> {
    let rows: Vec<_> = (0..500i16)
        .map(|i| {
            let mut row = Vec::new();
            row.extend(i.to_be_bytes());
            row.extend((i ^ i16::MIN).to_be_bytes());
            row.extend((f32::from(i) / 4.0).to_be_bytes());
            row.extend([f64::from(i), -f64::from(i)].map(f64::to_be_bytes).concat());
            row.extend(format!("row{i:<4}").as_bytes());
            row.extend([0b1010_0000 | (i % 2) as u8, 0b0100_0000]);
            row.push(if i % 3 == 0 { b'T' } else { b'F' });
            row.push(i as u8);
            row
        })
        .collect();
    table(
        "BINTABLE",
        &rows,
        &[],
        &[
            ("SHORT", "I", &[("TNULL", "7")]),
            ("UNSIGNED", "I", &[("TZERO", "32768.0"), ("TNULL", "-32768")]),
            ("REAL", "E", &[]),
            ("PAIR", "M", &[]),
            ("NAME", "7A", &[]),
            ("BITS", "10X", &[]),
            ("FLAG", "L", &[]),
            ("SCALED", "B", &[("TSCAL", "0.5"), ("TZERO", "100."), ("TNULL", "3")]),
        ],
    )
}

#[test]
fn every_kind_of_column() {
    let (fits, table) = open(all_kinds());
    let all = Choice::Span(0, 500);
    assert!(
        read(&fits, &table, all, "SHORT")
            .numbers::<i16>()
            .iter()
            .copied()
            .eq(0..500)
    );
    assert!(
        read(&fits, &table, all, "UNSIGNED")
            .numbers::<u16>()
            .iter()
            .copied()
            .eq(0..500)
    );
    assert_eq!(read(&fits, &table, all, "REAL").numbers::<f32>()[..3], [0.0, 0.25, 0.5]);
    assert_eq!(read(&fits, &table, all, "PAIR").numbers::<[f64; 2]>()[9], [9.0, -9.0]);
    let names = read(&fits, &table, all, "NAME");
    assert_eq!(
        (names.shape(), &names.bytes()[7 * 42..][..7]),
        (&[500, 7][..], &b"row42  "[..])
    );
    let bits = read(&fits, &table, all, "BITS");
    assert_eq!((bits.dtype(), bits.shape()), (DType::Bool, &[500, 10][..]));
    assert_eq!(bits.bytes()[10..20], [1, 0, 1, 0, 0, 0, 0, 1, 0, 1]);
    assert_eq!(read(&fits, &table, all, "FLAG").bytes()[..4], [1, 0, 0, 1]);
    let scaled = read(&fits, &table, all, "SCALED");
    assert_eq!(scaled.numbers::<f64>()[..3], [100.0, 100.5, 101.0]);
    assert!(scaled.numbers::<f64>()[3].is_nan());
}

#[test]
fn any_rows() {
    let temporary = Temporary::new("any-rows", &all_kinds());
    let on_disk = Fits::open(temporary.name()).unwrap();
    let (in_memory, table) = open(all_kinds());
    let some = [499, 3, 4, 5, 3, 0, 250, 251];
    for fits in [&on_disk, &in_memory] {
        assert_eq!(
            read(fits, &table, Choice::Span(20, 23), "SHORT").numbers::<i16>(),
            [20, 21, 22]
        );
        let found = read(fits, &table, Choice::List(&some), "UNSIGNED");
        assert_eq!(found.numbers::<u16>(), some.map(|row| row as u16));
        assert_eq!(read(fits, &table, Choice::List(&[]), "NAME").shape(), [0, 7]);
        assert_eq!(read(fits, &table, Choice::Span(9, 9), "REAL").shape(), [0]);
        let too_far = fits.reader(&table, 1).read(Choice::List(&[500]), &[0]);
        assert!(matches!(too_far, Err(Error::Argument(_))));
    }
    assert!(matches!(table.index("MISSING"), Err(Error::Argument(_))));
}

/// Arrays with 0, 1, 2 ... numbers. Those of odd rows lie at the end of the heap.
fn ragged() -> Vec<u8> {
    let (mut heap, mut rows) = (Vec::new(), vec![Vec::new(); 40]);
    for i in (0..40i32).step_by(2).chain((1..40).step_by(2)) {
        let start = heap.len() as i32;
        heap.extend((0..i).flat_map(|k| (100 * i + k).to_be_bytes()));
        rows[i as usize] = [i, start].map(i32::to_be_bytes).concat();
        let start = heap.len() as i64;
        heap.extend([0xff, 0x80]);
        rows[i as usize].extend([9i64, start].map(i64::to_be_bytes).concat());
    }
    table(
        "BINTABLE",
        &rows,
        &heap,
        &[("ARRAYS", "1PJ(39)", &[]), ("BITS", "1QX(9)", &[])],
    )
}

#[test]
fn arrays_of_different_lengths() {
    let (fits, table) = open(ragged());
    let numbers = |choice, name| match one(&fits, &table, choice, name) {
        Values::Ragged { values, offsets } => (values, offsets.numbers::<i64>().to_vec()),
        Values::Same(_) => panic!("{name} is not ragged"),
    };
    let (values, offsets) = numbers(Choice::Span(0, 40), "ARRAYS");
    for i in 0..40 {
        let row = &values.numbers::<i32>()[offsets[i] as usize..offsets[i + 1] as usize];
        assert!(
            row.iter().copied().eq((0..i as i32).map(|k| 100 * i as i32 + k)),
            "row {i}"
        );
    }
    let (values, offsets) = numbers(Choice::List(&[3, 0, 3]), "ARRAYS");
    assert_eq!(
        (values.numbers::<i32>(), offsets),
        (&[300, 301, 302, 300, 301, 302][..], vec![0, 3, 3, 6])
    );
    let (values, offsets) = numbers(Choice::Span(1, 3), "BITS");
    assert_eq!((values.bytes(), offsets), (&[1; 18][..], vec![0, 9, 18]));
}

#[test]
fn compressed_tables() {
    let some = [38, 3, 4, 5, 3, 0, 14, 13];
    for plain in [all_kinds(), ragged()] {
        for (tile, codec) in [(1, "GZIP_1"), (7, "GZIP_2"), (13, "RICE_1"), (600, "GZIP_2")] {
            let (fits, table) = open(plain.clone());
            let (packed_fits, packed) = open(pack(&plain, tile, codec));
            assert_eq!((packed.rows, packed.columns.len()), (table.rows, table.columns.len()));
            let columns: Vec<_> = (0..table.columns.len()).collect();
            let all = Choice::Span(0, table.rows);
            // Those behind the first ones come from blocks that are still in memory.
            for choice in [
                all,
                Choice::Span(6, 29),
                Choice::Span(7, 8),
                Choice::List(&some),
                Choice::List(&[]),
            ] {
                let expected = fits.reader(&table, 1).read(choice, &columns).unwrap();
                let found = packed_fits.reader(&packed, 2).read(choice, &columns).unwrap();
                assert!(
                    expected.iter().zip(&found).all(|(a, b)| is_same(a, b)),
                    "tiles of {tile}, {codec}"
                );
            }
            let test = is(&table.columns[0].name, Op::Greater, Literal::Integer(9));
            let matches = |fits: &Fits, table: &Table| {
                let plan = Plan::new(table, &test, TERMS).ok()?;
                Some(fits.reader(table, 2).matches(all, &plan).unwrap())
            };
            assert_eq!(matches(&packed_fits, &packed), matches(&fits, &table));
        }
    }
}

fn is_same(a: &Values, b: &Values) -> bool {
    let bytes = |a: &Array, b: &Array| (a.dtype(), a.shape(), a.bytes()) == (b.dtype(), b.shape(), b.bytes());
    match (a, b) {
        (Values::Same(a), Values::Same(b)) => bytes(a, b),
        (Values::Ragged { values, offsets }, Values::Ragged { values: v, offsets: o }) => {
            bytes(values, v) && bytes(offsets, o)
        }
        _ => false,
    }
}

#[test]
fn numbers_as_text() {
    let rows = [
        ("  12", "  1.5D2", "-5,25 ", "ab "),
        ("NULL", " 12345 ", "1 2.5 ", "x\0y"),
        ("   0", "-1.E-2 ", "      ", "   "),
    ];
    let rows: Vec<_> = rows
        .iter()
        .map(|(a, b, c, d)| format!("{a} {b}{c}{d}").into_bytes())
        .collect();
    let bytes = table(
        "TABLE",
        &rows,
        &[],
        &[
            ("COUNT", "I4", &[("TBCOL", "1"), ("TNULL", "'NULL'")]),
            ("DOUBLE", "D7.2", &[("TBCOL", "6")]),
            ("SCALED", "F6.1", &[("TBCOL", "13"), ("TSCAL", "2.0")]),
            ("TEXT", "A3", &[("TBCOL", "19")]),
        ],
    );
    let (fits, table) = open(bytes);
    let all = Choice::Span(0, 3);
    assert_eq!(read(&fits, &table, all, "COUNT").numbers::<i16>(), [12, i16::MIN, 0]);
    assert_eq!(
        read(&fits, &table, all, "DOUBLE").numbers::<f64>(),
        [150.0, 123.45, -0.01]
    );
    assert_eq!(read(&fits, &table, all, "SCALED").numbers::<f64>(), [-10.5, 25.0, 0.0]);
    assert_eq!(read(&fits, &table, all, "TEXT").bytes(), b"ab x     ");

    let test = is("TEXT", Op::Equal, Literal::Text(b"x".into()));
    let plan = Plan::new(&table, &test, TERMS).unwrap();
    assert_eq!(fits.reader(&table, 1).matches(all, &plan).unwrap(), [1]);

    for (field, why) in [("12x4", "bad string"), ("99999999999999999999", "overflow")] {
        let (fits, table) = open(table_with_text(field));
        let failed = fits.reader(&table, 1).read(Choice::Span(0, 1), &[0]);
        let is_so = |error: Error| error.text().contains("column COUNT") && error.text().contains(why);
        assert!(failed.is_err_and(is_so), "{field}: {why}");
    }
}

#[test]
fn a_test_knows_what_the_bytes_of_a_text_mean() {
    let rows = [b"caf\xe9".to_vec(), "caf\u{e9}".into(), b"cafe ".to_vec()].map(|mut row| {
        row.resize(5, 0);
        row
    });
    let (fits, table) = open(table("BINTABLE", &rows, &[], &[("A", "5A", &[])]));
    let find = |op, text: &str, encoding| {
        let plan = Plan::new(
            &table,
            &is("A", op, Literal::Text(text.into())),
            Terms { encoding, ..TERMS },
        )?;
        fits.reader(&table, 1).matches(Choice::Span(0, 3), &plan)
    };
    assert_eq!(find(Op::Equal, "caf\u{e9}", None).unwrap(), [1]);
    assert_eq!(find(Op::Equal, "caf\u{e9}", Some(Encoding::Latin1)).unwrap(), [0]);
    assert_eq!(find(Op::Less, "cafz", Some(Encoding::Latin1)).unwrap(), [2]);
    for encoding in [Encoding::Ascii, Encoding::Utf8] {
        assert!(matches!(
            find(Op::Equal, "cafe", Some(encoding)),
            Err(Error::Encoding(_))
        ));
    }
}

#[test]
fn a_scale_that_is_no_number() {
    let columns: [Described<'_>; 2] = [("A", "I", &[]), ("B", "I", &[("TSCAL", "'E15.7'")])];
    let (fits, table) = open(table("BINTABLE", &[vec![0, 1, 0, 2]], &[], &columns));
    let read = |index| fits.reader(&table, 1).read(Choice::Span(0, 1), &[index]);
    assert!(read(0).is_ok());
    assert!(read(1).is_err_and(|error| error.text().contains("TSCAL2 = 'E15.7' is not a number")));
    assert!(Plan::new(&table, &is("B", Op::Less, Literal::Integer(3)), TERMS).is_err());
}

fn table_with_text(field: &str) -> Vec<u8> {
    table(
        "TABLE",
        &[field.as_bytes().to_vec()],
        &[],
        &[("COUNT", &format!("I{}", field.len()), &[("TBCOL", "1")])],
    )
}

fn is(name: &str, op: Op, literal: Literal) -> Test {
    Test::Compare(name.into(), op, literal)
}

const TERMS: Terms = Terms {
    strips: true,
    sees_missing: true,
    encoding: None,
};

#[test]
fn rows_that_pass_a_test() {
    let (fits, table) = open(all_kinds());
    let find = |test: &Test| {
        let plan = Plan::new(&table, test, TERMS)?;
        fits.reader(&table, 2).matches(Choice::Span(0, 500), &plan)
    };
    let expect = |test: Test, holds: &dyn Fn(usize) -> bool| {
        let expected: Vec<_> = (0..500).filter(|&row| holds(row)).collect();
        assert_eq!(find(&test).unwrap(), expected, "{test:?}");
    };
    let integer = Literal::Integer;
    let text = |text: &str| Literal::Text(text.as_bytes().into());
    // Row 7 has no value.
    expect(is("SHORT", Op::Less, integer(10)), &|i| i < 10 && i != 7);
    expect(is("SHORT", Op::Different, integer(3)), &|i| i != 3 && i != 7);
    expect(is("SHORT", Op::GreaterOrEqual, Literal::Real(497.5)), &|i| i > 497);
    expect(is("SHORT", Op::Equal, Literal::Real(5.5)), &|_| false);
    expect(is("SHORT", Op::Less, integer(1 << 90)), &|i| i != 7);
    expect(Test::Not(Box::new(is("SHORT", Op::Less, integer(490)))), &|i| i >= 490);
    expect(Test::IsMissing("SHORT".into(), false), &|i| i == 7);
    // Row 0 has none here.
    expect(is("UNSIGNED", Op::LessOrEqual, integer(2)), &|i| i == 1 || i == 2);
    expect(is("REAL", Op::Greater, Literal::Real(124.0)), &|i| i > 496);
    expect(is("NAME", Op::Equal, text("row42")), &|i| i == 42);
    expect(is("FLAG", Op::Equal, text("T")), &|i| i % 3 == 0);
    expect(is("SCALED", Op::Less, Literal::Real(102.0)), &|i| {
        i % 256 < 4 && i % 256 != 3
    });
    let some = vec![integer(4), Literal::Null, integer(7), integer(1 << 40), integer(499)];
    expect(Test::OneOf("SHORT".into(), some.clone(), false), &|i| {
        i == 4 || i == 499
    });
    expect(Test::OneOf("SHORT".into(), some, true), &|i| ![4, 7, 499].contains(&i));
    let names = vec![text("row1"), text("row9")];
    expect(Test::OneOf("NAME".into(), names, false), &|i| i == 1 || i == 9);
    let between = |is_other| Test::Between("SHORT".into(), integer(5), integer(9), is_other);
    expect(between(false), &|i| (5..=9).contains(&i) && i != 7);
    expect(between(true), &|i| !(5..=9).contains(&i));
    let either = Test::Or(
        Box::new(between(false)),
        Box::new(Test::IsMissing("SHORT".into(), false)),
    );
    expect(either, &|i| (5..=9).contains(&i));
    let both = Test::And(
        Box::new(between(false)),
        Box::new(is("FLAG", Op::Equal, Literal::Bool(true))),
    );
    expect(both, &|i| i == 6 || i == 9);

    let wrong = [
        is("BITS", Op::Equal, integer(1)),
        is("PAIR", Op::Equal, integer(1)),
        is("NAME", Op::Equal, integer(1)),
        is("SHORT", Op::Equal, text("one")),
        is("SHORT", Op::Equal, Literal::Null),
        is("FLAG", Op::Equal, integer(2)),
        is("NOBODY", Op::Equal, integer(1)),
    ];
    for test in wrong {
        assert!(matches!(find(&test), Err(Error::Argument(_))), "{test:?}");
    }
}

#[test]
fn columns_for_arrow() {
    let (fits, table) = open(all_kinds());
    let wishes = Wishes {
        text: Some(Encoding::Utf8),
        strips: true,
        sees_missing: true,
    };
    let get = |name: &str, wishes| {
        let column = &table.columns[table.index(name).unwrap()];
        arrow::column(column, one(&fits, &table, Choice::Span(0, 500), name), 500, wishes, 2).unwrap()
    };
    let bytes = |array: &Option<Array>| array.as_ref().unwrap().bytes().to_vec();
    let short = get("SHORT", wishes);
    assert_eq!((&short.format[..], short.length, short.missing), ("s", 500, 1));
    assert_eq!(bytes(&short.buffers[0])[..2], [0b0111_1111, 0xff]);
    let names = get("NAME", wishes);
    let offsets = names.buffers[1].as_ref().unwrap();
    assert_eq!(
        (&names.format[..], &offsets.numbers::<i32>()[..3]),
        ("u", &[0, 4, 8][..])
    );
    assert!(bytes(&names.buffers[2]).starts_with(b"row0row1row2"));
    let raw = Wishes { text: None, ..wishes };
    assert_eq!(get("NAME", raw).format, "w:7");
    let bits = get("BITS", wishes);
    assert_eq!((&bits.format[..], &bits.children[0].format[..]), ("+w:10", "b"));
    assert_eq!(bytes(&bits.children[0].buffers[1])[..2], [0b0000_0101, 0b0001_0110]);
    let pairs = one(&fits, &table, Choice::Span(0, 500), "PAIR");
    let column = &table.columns[table.index("PAIR").unwrap()];
    assert!(matches!(
        arrow::column(column, pairs, 500, wishes, 1),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn text_in_any_encoding() {
    let rows = [
        b"caf\xe9 ".to_vec(),
        b"\0\xe9\xe9\xe9\xe9".to_vec(),
        b" \xe9\xe9  ".to_vec(),
    ];
    let (fits, table) = open(table("BINTABLE", &rows, &[], &[("NAME", "5A", &[])]));
    let get = |text| {
        let wishes = Wishes {
            text,
            strips: true,
            sees_missing: true,
        };
        let values = one(&fits, &table, Choice::Span(0, 3), "NAME");
        arrow::column(&table.columns[0], values, 3, wishes, 1).unwrap()
    };
    for encoding in [None, Some(Encoding::Ascii), Some(Encoding::Utf8)] {
        assert_eq!(get(encoding).format, "w:5");
    }
    let names = get(Some(Encoding::Latin1));
    let part = |i: usize| names.buffers[i].as_ref().unwrap();
    assert_eq!(part(1).numbers::<i32>(), [0, 5, 5, 10]);
    assert_eq!(part(2).bytes(), "café éé".as_bytes());
}

#[test]
fn damaged_tables_are_errors() {
    let ask = |bytes: Vec<u8>| {
        let fits = Fits::in_memory(bytes);
        let Ok(table) = fits.table(1) else { return };
        let reader = fits.reader(&table, 1);
        let all = Choice::Span(0, table.rows);
        for (index, column) in table.columns.iter().enumerate() {
            let values = reader.read(all, &[index]);
            let wishes = Wishes {
                text: Some(Encoding::Utf8),
                strips: true,
                sees_missing: true,
            };
            if let Ok(mut values) = values {
                let _ = arrow::column(column, values.remove(0), table.rows, wishes, 1).is_ok();
            }
            let test = is(&column.name, Op::Less, Literal::Integer(3));
            let _ = Plan::new(&table, &test, TERMS).map(|plan| reader.matches(all, &plan).is_ok());
        }
    };
    let mut random = Random::default();
    let packed = [pack(&all_kinds(), 200, "GZIP_2"), pack(&ragged(), 7, "RICE_1")];
    for good in [all_kinds(), ragged(), table_with_text("1234")]
        .into_iter()
        .chain(packed)
    {
        ask(good.clone());
        (0..2000).for_each(|_| ask(random.damage(&good)));
    }
}
