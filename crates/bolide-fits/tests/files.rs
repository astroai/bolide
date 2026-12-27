//! Whole files: what is in them, what a damaged one does, and what happens when one changes.

use std::sync::Arc;

use bolide_base::Error;
use bolide_fits::images::{self, Cutouts, Stack};
use bolide_fits::{Fits, Held, Kind, Needs, Which, about, cards};
use common::{BLOCK, Random, Temporary, hdu};

mod common;

fn image(name: &str, first: i16) -> Vec<u8> {
    let name = format!("EXTNAME = '{name}'");
    let cards = [
        "XTENSION= 'IMAGE   '",
        "BITPIX  =                   16",
        "NAXIS   =                    2",
        "NAXIS1  =                    4",
        "NAXIS2  =                    3",
        "PCOUNT  =                    0",
        "GCOUNT  =                    1",
        &name,
    ];
    let pixels: Vec<u8> = (first..first + 12).flat_map(i16::to_be_bytes).collect();
    hdu(&cards, &pixels)
}

/// An empty HDU, three images, a table, and one more image.
fn file() -> Vec<u8> {
    let empty = hdu(
        &[
            "SIMPLE  =                    T",
            "BITPIX  =                    8",
            "NAXIS   =                    0",
        ],
        &[],
    );
    let table = [
        "XTENSION= 'BINTABLE'",
        "BITPIX  =                    8",
        "NAXIS   =                    2",
        "NAXIS1  =                    6",
        "NAXIS2  =                    2",
        "PCOUNT  =                    0",
        "GCOUNT  =                    1",
        "TFIELDS =                    2",
        "TTYPE1  = 'A       '",
        "TFORM1  = 'J       '",
        "TTYPE2  = 'B       '",
        "TFORM2  = 'I       '",
        "EXTNAME = 'ROWS    '",
    ];
    [
        empty,
        image("ONE", 0),
        image("TWO", 100),
        image("THREE", 200),
        hdu(&table, &[0, 0, 0, 1, 0, 2, 0, 0, 0, 3, 0, 4]),
        image("LAST", 300),
    ]
    .concat()
}

fn pixels(fits: &Fits, hdu: &Which) -> Vec<i16> {
    let image = fits.image(fits.number(hdu).unwrap()).unwrap();
    images::read_whole(&image, false, 1).unwrap().numbers().to_vec()
}

fn name(name: &str) -> Which {
    Which::Name(name.to_owned())
}

#[test]
fn hdus_are_found_from_any_side() {
    // The last one first, so that nobody has read the headers before it as a whole.
    let fits = Fits::in_memory(file());
    assert_eq!(fits.hdu(5, "").unwrap().kind, Kind::Image);
    assert_eq!(fits.count().unwrap(), 6);
    assert_eq!(fits.find("three").unwrap(), 3);
    assert_eq!(fits.hdu(4, "").unwrap().rows, 2);
    assert_eq!(about::first_with_data(&fits).unwrap(), Some(1));
    assert!(fits.hdu(6, "").is_err() && fits.hdu(-1, "").is_err() && fits.find("FOUR").is_err());

    // The other way around.
    let fits = Fits::in_memory(file());
    let starts: Vec<_> = (0..6).map(|number| fits.hdu(number, "").unwrap().start).collect();
    let others = Fits::in_memory(file());
    assert_eq!(others.count().unwrap(), 6);
    let others: Vec<_> = (0..6).map(|number| others.hdu(number, "").unwrap().start).collect();
    assert_eq!(starts, others);
}

#[test]
fn images_by_number_and_by_name() {
    let temporary = Temporary::new("images", &file());
    let fits = Fits::open(temporary.name()).unwrap();
    assert_eq!(pixels(&fits, &Which::Number(2)), (100..112).collect::<Vec<_>>());
    assert_eq!(pixels(&fits, &name("LAST")), (300..312).collect::<Vec<_>>());

    let read = |hdu: Option<Which>| {
        let image = images::open_if_there(temporary.name(), hdu.as_ref())?;
        images::read_whole(&image, false, 1)
            .ok()
            .map(|array| array.numbers::<i16>()[0])
    };
    assert_eq!(read(Some(Which::Number(1))), Some(0));
    assert_eq!(read(Some(name("two"))), Some(100));
    assert_eq!(read(None), Some(0));
    for missing in [
        Which::Number(4),
        Which::Number(9),
        Which::Number(-1),
        name("ROWS"),
        name(""),
    ] {
        assert_eq!(read(Some(missing)), None);
    }
    let error = Fits::open_image_of(temporary.name(), &Which::Number(4), Needs::All)
        .err()
        .unwrap();
    assert_eq!(error, Error::File("Could not read image parameters".into()));
    // An extension in the name moves the numbers.
    let fits = Fits::open(&format!("{}[2]", temporary.name())).unwrap();
    assert_eq!(pixels(&fits, &Which::Number(1))[0], 200);

    let names = vec![temporary.name().to_owned(); 9];
    let all = images::read_files(&names, 3).unwrap();
    assert!(all.len() == 9 && all.iter().all(|array| array.numbers::<i16>()[0] == 200));
    let names = [temporary.name().to_owned(), "/no/such/file".to_owned()];
    let error = images::read_files(&names, 1).err().unwrap();
    assert!(matches!(&error, Error::Missing(text) if text.starts_with("Error reading /no/such/file: ")));
}

#[test]
fn windows_and_cutouts() {
    let fits = Fits::in_memory(file());
    let image = fits.image(1).unwrap();
    let window = |corners| {
        let array = images::read_window(&image, corners).unwrap();
        (array.shape().to_vec(), array.numbers::<i16>().to_vec())
    };
    assert_eq!(window([1, 1, 3, 3]), (vec![2, 2], vec![5, 6, 9, 10]));
    assert_eq!(window([-5, 2, 99, i64::MAX]), (vec![1, 4], vec![8, 9, 10, 11]));
    assert_eq!(window([3, 0, 2, 1]), (vec![1, 0], vec![]));
    assert_eq!(window([i64::MAX, 0, i64::MIN, 1]), (vec![1, 0], vec![]));

    let cutouts = Cutouts::new(image.clone(), &[0, 0, 2, 1], 2, 2).unwrap();
    let array = cutouts.read(1).unwrap();
    assert_eq!(array.shape(), [2, 2, 2]);
    assert_eq!(array.numbers::<i16>(), [0, 1, 4, 5, 6, 7, 10, 11]);
    assert!(cutouts.type_for(bolide_base::DType::Float32).is_some());
    assert!(cutouts.type_for(bolide_base::DType::Int32).is_none());
    assert_eq!(
        Cutouts::new(image.clone(), &[], 2, 2).unwrap().read(1).unwrap().shape(),
        [0, 2, 2]
    );
    for (corners, width, height) in [
        ([3, 0], 2, 2),
        ([0, 2], 2, 2),
        ([-1, 0], 1, 1),
        ([0, 0], -1, 1),
        ([0, 0], 1 << 62, 1),
        ([i64::MAX, 0], 1, 1),
    ] {
        let error = Cutouts::new(image.clone(), &corners, width, height).err().unwrap();
        assert!(matches!(error, Error::Argument(_)), "{error}");
    }
}

#[test]
fn images_of_many_files_become_one_array() {
    let files = [Temporary::new("stack-1", &file()), Temporary::new("stack-2", &file())];
    let names = files.each_ref().map(|file| file.name().to_string());
    let stack = |hdus: &[Which]| {
        let stack = Stack::of(&names, hdus)?;
        let mut bytes = vec![0; stack.dtype().size() * stack.shape().iter().product::<usize>()];
        let read = stack.read_into(&mut bytes).map_err(|error| error.to_string());
        let numbers = bytes.as_chunks().0.iter().map(|two| i16::from_ne_bytes(*two));
        Some((stack.shape(), read.map(|()| numbers.collect::<Vec<_>>())))
    };
    let (shape, numbers) = stack(&[Which::Number(3), name("one")]).unwrap();
    assert_eq!(shape, [2, 2, 3, 4]);
    let of_file = (200..212).chain(0..12);
    assert_eq!(numbers.unwrap(), of_file.clone().chain(of_file).collect::<Vec<i16>>());
    // An HDU without pixels, a table, one that is not there, and none at all.
    for hdus in [
        vec![Which::Number(0)],
        vec![Which::Number(4)],
        vec![Which::Number(9)],
        vec![],
    ] {
        assert!(stack(&hdus).is_none());
    }
    // What comes later has to be like the first one, and to be there.
    for hdus in [
        [Which::Number(1), Which::Number(4)],
        [Which::Number(1), name("nothing")],
    ] {
        assert!(stack(&hdus).unwrap().1.is_err());
    }
    let one = Stack::of(&names, &[Which::Number(1)]);
    assert!(matches!(one.unwrap().read_into(&mut [0; 47]), Err(Error::Argument(_))));
}

#[test]
fn cutouts_come_from_images_that_are_there() {
    let temporary = Temporary::new("cut", &file());
    let cut = |name: &str, hdu: &Which, corners: &[i64], width, height| {
        images::cutouts_if_there(name, hdu, corners, width, height)?
            .read(1)
            .ok()
            .map(|array| (array.shape().to_vec(), array.numbers::<i16>().to_vec()))
    };
    let two = (vec![2, 1, 2], vec![100, 101, 110, 111]);
    for hdu in [Which::Number(2), name("two")] {
        assert_eq!(cut(temporary.name(), &hdu, &[0, 0, 2, 2], 2, 1).as_ref(), Some(&two));
    }
    let hdu = Which::Number(2);
    let missing = format!("{}-not", temporary.name());
    for (name, hdu, corners, width) in [
        (temporary.name(), &Which::Number(4), &[0, 0][..], 1),
        (temporary.name(), &Which::Number(9), &[0, 0], 1),
        (temporary.name(), &hdu, &[], 1),
        (temporary.name(), &hdu, &[3, 0], 2),
        (temporary.name(), &hdu, &[-1, 0], 1),
        (temporary.name(), &hdu, &[0, 0], -1),
        (&missing, &hdu, &[0, 0], 1),
        (&format!("{}[2]", temporary.name()), &hdu, &[0, 0], 1),
    ] {
        assert_eq!(cut(name, hdu, corners, width, 1), None, "{name} {hdu} {corners:?}");
    }
}

#[test]
fn an_open_file_shows_what_others_write_to_it() {
    let temporary = Temporary::new("held", &file());
    let held = Held::new(Fits::open(temporary.name()).unwrap().for_many_parts(), temporary.name());
    let first = |hdu| {
        let fits = held.now().unwrap().unwrap();
        let image = fits.image(hdu).unwrap();
        images::read_whole(&image, false, 1).unwrap().numbers::<i16>()[0]
    };
    assert_eq!(first(2), 100);
    let known = held.now().unwrap().unwrap().image(2).unwrap();
    assert!(Arc::ptr_eq(&known, &held.now().unwrap().unwrap().image(2).unwrap()));

    // The same file with other bytes.
    std::thread::sleep(std::time::Duration::from_millis(20));
    let mut bytes = file();
    let start = held.now().unwrap().unwrap().hdu(2, "").unwrap().data.start as usize;
    bytes[start..start + 2].copy_from_slice(&7i16.to_be_bytes());
    std::fs::write(&temporary.0, bytes).unwrap();
    assert_eq!(first(2), 7);

    // Another file with the same name is not the one that is open.
    let new = Temporary::new("held-new", &file()[..BLOCK * 3]);
    std::fs::rename(&new.0, &temporary.0).unwrap();
    assert_eq!(first(2), 7);

    // The file that is open has no name any more, so this opens the other one, and cuts it.
    let held = Held::new(Fits::open(temporary.name()).unwrap(), temporary.name());
    std::fs::File::options()
        .write(true)
        .open(&temporary.0)
        .unwrap()
        .set_len(0)
        .unwrap();
    assert!(held.now().is_err());
    held.close();
    assert!(held.is_closed() && held.now().unwrap().is_none());
}

/// Ask everything about a file, whatever is in it.
fn ask(fits: &Fits) {
    let _ = about::first_with_data(fits);
    let count = fits.count().unwrap_or(3);
    let _ = (fits.find("LAST"), fits.find("ROWS"));
    for number in 0..count.min(20) as i64 {
        if let Ok(hdu) = fits.hdu(number, "") {
            let text = cards::whole_text(hdu.header.cards());
            let _ = (about::kind(&hdu), about::rows(&hdu, ""), about::image(&hdu).is_ok());
            let _ = (about::columns(&hdu, "").is_ok(), about::scale(&hdu).changes);
            cards::read(&text).for_each(|card| drop(card.entry()));
        }
        if let Ok(image) = fits.image(number) {
            let _ = images::read_window(&image, [0, 0, 3, 3]);
            if image.layout().grid.size() < 1 << 20 {
                let _ = images::read_whole(&image, true, 1);
            }
        }
    }
}

#[test]
fn damaged_files_are_errors() {
    let good = file();
    ask(&Fits::in_memory(good.clone()));
    let mut random = Random::default();
    for _ in 0..4000 {
        ask(&Fits::in_memory(random.damage(&good)));
    }
}
