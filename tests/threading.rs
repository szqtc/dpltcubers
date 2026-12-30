use dpltcubers::ltcube_main;
use fitsio::FitsFile;

fn cube(order: u32, threads: usize) -> (f64, Vec<Vec<f64>>) {
    let path = std::env::temp_dir().join(format!(
        "dp-cube-{}-{order}-{threads}.fits",
        std::process::id()
    ));
    ltcube_main(
        "tests/testfiles/test_sc.fits",
        "tests/testfiles/test_ev.fits",
        path.to_str().unwrap(),
        order,
        4,
        2,
        0.,
        180.,
        threads,
        false,
    )
    .unwrap();
    let mut f = FitsFile::open(&path).unwrap();
    let h = f.hdu(1).unwrap();
    let livetime = h.read_key(&mut f, "LIVETIME").unwrap();
    let columns = ["LL", "HL", "TINT", "TINTLL"]
        .iter()
        .map(|name| h.read_col(&mut f, name).unwrap())
        .collect();
    drop(f);
    std::fs::remove_file(path).unwrap();
    (livetime, columns)
}

#[test]
fn uneven_pixel_chunks_match_serial() {
    // 48 pixels leave three unassigned in the old five-worker split.
    let (_, serial) = cube(1, 1);
    assert!(serial[0][45 * 8..].iter().any(|&v| v > 0.));
    for (a, b) in serial.iter().zip(cube(1, 5).1) {
        assert_eq!(a.len(), b.len());
        for (i, (&x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x, y, "pixel {} differs", i / 8);
        }
    }
}

#[test]
fn dynamic_tiles_preserve_livetime_and_pixel_order() {
    // 3072 pixels require multiple tiles even on a single worker.
    let (time, serial) = cube(4, 1);
    let (parallel_time, parallel) = cube(4, 5);
    assert!((time - 67191.22362544388).abs() < 0.001);
    assert_eq!(time, parallel_time);
    for (a, b) in serial.iter().zip(parallel) {
        assert_eq!(a.len(), 3072 * 8);
        assert_eq!(a.len(), b.len());
        for (i, (&x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x, y, "pixel {} differs", i / 8);
        }
    }
}
