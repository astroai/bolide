//! How long it takes to open files and to find out about them: `cargo run --release --example open FILE HDU`

use std::hint::black_box;
use std::time::Instant;

use bolide_base::files;
use bolide_fits::{Fits, about};

fn time(what: &str, mut work: impl FnMut()) {
    let best = (0..20).map(|_| {
        let start = Instant::now();
        (0..100).for_each(|_| work());
        start.elapsed().as_secs_f64() * 1e4
    });
    println!("{what:20} {:8.2} µs", best.fold(f64::INFINITY, f64::min));
}

fn main() {
    let arguments: Vec<_> = std::env::args().collect();
    let (path, hdu) = (&arguments[1][..], arguments[2].parse().unwrap());
    time("forget", files::clear);
    time("open the file", || {
        files::clear();
        black_box(files::open(path).unwrap());
    });
    time("first header", || {
        files::clear();
        black_box(Fits::open(path).unwrap());
    });
    time("this header", || {
        files::clear();
        black_box(Fits::open(path).unwrap().hdu(hdu, "").unwrap());
    });
    time("again", || {
        black_box(Fits::open(path).unwrap().hdu(hdu, "").unwrap());
    });
    time("columns", || {
        files::clear();
        let hdu = Fits::open(path).unwrap().hdu(hdu, "").unwrap();
        let _ = black_box(about::columns(&hdu, ""));
    });
}
