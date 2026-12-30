# dpltcubers

English · [简体中文](README.zh-CN.md)

Generate a DAMPE livetime cube from spacecraft data and event good time intervals (GTIs).

## Usage

Download the Linux or macOS archive for your CPU from GitHub Releases. Extract it and run the executable with your FITS files.

```sh
./dpltcubers -s sc.fits -e events.fits -o ltcube.fits -r 6 -t 20 -p 1 -z 100 -n 8
```

The spacecraft file must contain `SC_DATA` and cover the full GTI range. The event file must contain a `GTI` table with `START`, `STOP` and `FD` columns. **Use a separate output path. The program replaces an existing output file.**

| Option | Meaning | Default |
|---|---|---|
| `-r` | HEALPix order, NSIDE = 2^order | 6 |
| `-t` | Incidence angle bins | 20 |
| `-p` | Azimuth bins | 1 |
| `-z` | Maximum zenith angle in degrees | 100 |
| `-n` | Requested worker threads | 1 |
| `-l` | Use linear cos θ bins | Off |

Rayon distributes HEALPix tiles across workers. Each worker reads shared spacecraft and GTI data and updates only its own pixels. The progress bar tracks all workers together.

## Build and test

With stable Rust, a C compiler and make, build the standalone CLI from the repository root.

```sh
cargo build --release --locked --no-default-features --features cli --bin dpltcubers
cargo test --release --locked --no-default-features --features cli
./target/release/dpltcubers -s tests/testfiles/test_sc.fits -e tests/testfiles/test_ev.fits -o target/example.fits -r 5 -p 2 -n 4
```

The default `cargo build --release` also builds the PyO3 extension and requires a compatible Python environment. Release archives contain the standalone CLI, both README files and the [MIT license](LICENSE).
