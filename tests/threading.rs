use dpltcubers::ltcube_main;
use fitsio::FitsFile;

fn cube(threads: usize) -> Vec<Vec<f64>> {
    let path = std::env::temp_dir().join(format!("dp-cube-{}-{threads}.fits", std::process::id()));
    ltcube_main(
        "tests/testfiles/test_sc.fits",
        "tests/testfiles/test_ev.fits",
        path.to_str().unwrap(),
        1,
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
    let columns = ["LL", "HL", "TINT", "TINTLL"]
        .iter()
        .map(|name| h.read_col(&mut f, name).unwrap())
        .collect();
    drop(f);
    std::fs::remove_file(path).unwrap();
    columns
}

#[test]
fn uneven_pixel_chunks_match_serial() {
    // 48 pixels leave three unassigned in the old five-worker split.
    let serial = cube(1);
    assert!(serial[0][45 * 8..].iter().any(|&v| v > 0.));
    for (a, b) in serial.iter().zip(cube(5)) {
        assert_eq!(a.len(), b.len());
        for (i, (&x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x, y, "pixel {} differs", i / 8);
        }
    }
}
