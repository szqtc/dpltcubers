//! Shared batches of spacecraft samples and disjoint NESTED pixel tiles.
use super::{CTHETA_MIN, D2R, GoodTimeIntervals, HealpixCoordinates, Spacecraft, TLTRF_MET_REF};
use indicatif::ProgressBar;
use rayon::prelude::*;
use std::f64::consts::TAU;

const BATCH: usize = 8192;
const TILE: usize = 64;

#[derive(Clone, Copy, Default)]
struct Dir(f64, f64, f64);

impl Dir {
    fn new(ra: f64, dec: f64) -> Self {
        let (s, c) = ra.sin_cos();
        let (z, r) = dec.sin_cos();
        Self(r * c, r * s, z)
    }

    fn dot(self, b: Self) -> f64 {
        self.0 * b.0 + self.1 * b.1 + self.2 * b.2
    }
}

struct Sample {
    z: Dir,
    zenith: Dir,
    x: Dir,
    y: Dir,
    live: f64,
    moment: f64,
    fd64: bool,
}

// Keep the original GTI order, including distinct FD selections inside a single SC row.
fn samples(
    sc: &Spacecraft,
    gti: &GoodTimeIntervals,
    phi: bool,
    mut emit: impl FnMut(usize, Sample),
) -> f64 {
    let mut first = sc.tstop.partition_point(|&t| t <= gti.tgstart[0]);
    let mut total = 0.;
    for (&start, &stop, &fd64) in itertools::izip!(&gti.tgstart, &gti.tgstop, &gti.isfd64) {
        while first < sc.len() && sc.tstop[first] <= start {
            first += 1;
        }
        for i in first..sc.len() {
            let (a, b) = (sc.tstart[i], sc.tstop[i]);
            if a >= stop {
                break;
            }
            if sc.in_saa[i] || sc.lvtime[i] <= 0. || b <= a {
                continue;
            }
            let live = sc.lvtime[i] * (b.min(stop) - a.max(start)) / (b - a);
            let moment = live * ((a + b) / 2. - TLTRF_MET_REF);
            total += live;
            let (x, y) = if phi {
                (
                    Dir::new(sc.ra_x[i] * D2R, sc.dec_x[i] * D2R),
                    Dir::new(sc.ra_y[i] * D2R, sc.dec_y[i] * D2R),
                )
            } else {
                (Dir::default(), Dir::default())
            };
            emit(
                i,
                Sample {
                    z: Dir::new(sc.ra_z[i] * D2R, sc.dec_z[i] * D2R),
                    zenith: Dir::new(sc.ra_zth[i] * D2R, sc.dec_zth[i] * D2R),
                    x,
                    y,
                    live,
                    moment,
                    fd64,
                },
            );
        }
    }
    total
}

struct Tile<'a> {
    pixels: &'a [Dir],
    center: Dir,
    radius: f64,
}

impl<'a> Tile<'a> {
    fn new(pixels: &'a [Dir]) -> Self {
        let sum = pixels
            .iter()
            .fold(Dir::default(), |a, b| Dir(a.0 + b.0, a.1 + b.1, a.2 + b.2));
        let n = pixels.len() as f64;
        let center = Dir(sum.0 / n, sum.1 / n, sum.2 / n);
        // For any unit axis u, |(pixel-center).u| <= |pixel-center|.
        // Pad the bound to leave borderline cases to the per-pixel tests.
        let radius = pixels
            .iter()
            .map(|p| {
                let d = Dir(p.0 - center.0, p.1 - center.1, p.2 - center.2);
                d.dot(d)
            })
            .fold(0., f64::max)
            .sqrt()
            + 1e-13;
        Self {
            pixels,
            center,
            radius,
        }
    }
}

pub(super) struct Binning {
    theta: usize,
    phi: usize,
    linear: bool,
    low: f64,
    high: f64,
    edges: Vec<f64>,
}

impl Binning {
    pub(super) fn new(theta: usize, phi: usize, linear: bool, zmin: f64, zmax: f64) -> Self {
        let mut edges: Vec<_> = (0..=phi / 2)
            .map(|i| (i as f64 / phi as f64 * TAU).cos())
            .collect();
        if phi % 2 == 1 {
            edges.push(-1.);
        }
        edges.reverse();
        Self {
            theta,
            phi,
            linear,
            low: (zmax * D2R).cos(),
            high: (zmin * D2R).cos(),
            edges,
        }
    }

    fn phi_index(&self, p: Dir, row: &Sample, cos: f64) -> usize {
        if self.phi == 1 || cos >= 1. {
            return 0;
        }
        let x = -p.dot(row.x) / (1. - cos * cos).sqrt();
        if x <= -1. {
            return self.phi / 2;
        }
        if x >= 1. {
            return 0;
        }
        let index = self.edges.partition_point(|&edge| edge < x);
        if p.dot(row.y) <= 0. {
            self.phi.div_ceil(2) - index
        } else {
            self.phi / 2 + index - 1
        }
    }

    fn fill(&self, tile: &Tile, rows: &[Sample], output: [&mut [f64]; 4]) {
        let [ll, hl, tint, tintll] = output;
        let stride = self.theta * self.phi;
        for row in rows {
            // DAMPE uses the negative SCZ direction for incidence.
            if -tile.center.dot(row.z) + tile.radius < CTHETA_MIN {
                continue;
            }
            let zen = tile.center.dot(row.zenith);
            if zen + tile.radius < self.low || zen - tile.radius > self.high {
                continue;
            }
            let check_zen = zen - tile.radius <= self.low || zen + tile.radius >= self.high;
            for (i, &p) in tile.pixels.iter().enumerate() {
                let cos = (-p.dot(row.z)).min(1.);
                if cos <= CTHETA_MIN {
                    continue;
                }
                if check_zen {
                    let z = p.dot(row.zenith).min(1.);
                    if z < self.low || z > self.high {
                        continue;
                    }
                }
                let f = (1. - cos) / (1. - CTHETA_MIN);
                let f = if self.linear { f } else { f.sqrt() };
                let theta = self.theta - 1 - ((f * self.theta as f64) as usize).min(self.theta - 1);
                let k = i * stride + self.phi_index(p, row, cos) * self.theta + theta;
                tint[k] += row.moment;
                if row.fd64 {
                    hl[k] += row.live;
                } else {
                    ll[k] += row.live;
                    tintll[k] += row.moment;
                }
            }
        }
    }

    pub(super) fn integrate(
        &self,
        sc: &Spacecraft,
        gti: &GoodTimeIntervals,
        sky: &HealpixCoordinates,
        output: [&mut [f64]; 4],
        progress: &ProgressBar,
    ) -> f64 {
        let pixels: Vec<_> = sky
            .ras_r
            .iter()
            .zip(&sky.decs_r)
            .map(|(&ra, &dec)| Dir::new(ra, dec))
            .collect();
        let tile_size = TILE.min(pixels.len().div_ceil(rayon::current_num_threads()));
        let tiles: Vec<_> = pixels.chunks(tile_size).map(Tile::new).collect();
        let size = tile_size * self.theta * self.phi;
        let [ll, hl, tint, tintll] = output;
        let mut flush = |rows: &[Sample]| {
            (
                tiles.par_iter(),
                ll.par_chunks_mut(size),
                hl.par_chunks_mut(size),
                tint.par_chunks_mut(size),
                tintll.par_chunks_mut(size),
            )
                .into_par_iter()
                .for_each(|(tile, a, b, c, d)| self.fill(tile, rows, [a, b, c, d]));
        };
        let mut batch = Vec::with_capacity(BATCH);
        let first = sc.tstop.partition_point(|&t| t <= gti.tgstart[0]);
        let total = samples(sc, gti, self.phi > 1, |index, row| {
            batch.push(row);
            if batch.len() == BATCH {
                flush(&batch);
                batch.clear();
                progress.set_position((index - first + 1) as u64);
            }
        });
        if !batch.is_empty() {
            flush(&batch);
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn culling_matches_exhaustive_pixel_scan() {
        let grid = cdshealpix::nested::get(4);
        let pixels: Vec<_> = (0..3072)
            .map(|i| {
                let (ra, dec) = grid.center(i);
                Dir::new(ra, dec)
            })
            .collect();
        let rows: Vec<_> = (0..72)
            .map(|i| {
                let ra = i as f64 * 5. * D2R;
                Sample {
                    z: Dir::new(ra, 0.),
                    x: Dir::new(ra + TAU / 4., 0.),
                    y: Dir(0., 0., 1.),
                    zenith: Dir::new(ra + 2., 0.3),
                    live: 1.,
                    moment: i as f64,
                    fd64: i % 2 == 0,
                }
            })
            .collect();
        for (phi, linear, zmin, zmax) in [
            (1, false, 0., 180.),
            (2, false, 0., 100.),
            (7, true, 30., 90.),
        ] {
            let bins = Binning::new(5, phi, linear, zmin, zmax);
            // Non-power-of-two chunks also exercise the final short tile.
            for chunk in pixels.chunks(63) {
                let mut tile = Tile::new(chunk);
                let calculate = |t: &Tile| {
                    let mut data: [Vec<f64>; 4] =
                        std::array::from_fn(|_| vec![0.; chunk.len() * 5 * phi]);
                    bins.fill(t, &rows, data.each_mut().map(Vec::as_mut_slice));
                    data
                };
                let actual = calculate(&tile);
                // An infinite bound disables both the tile rejection and zenith shortcut.
                tile.radius = f64::INFINITY;
                assert_eq!(actual, calculate(&tile));
            }
        }
    }

    #[test]
    fn split_sc_row_keeps_fd_and_original_midpoint() {
        let sc = Spacecraft {
            tstart: vec![TLTRF_MET_REF - 2.],
            tstop: vec![TLTRF_MET_REF + 4.],
            lvtime: vec![3.],
            in_saa: vec![false],
            ra_z: vec![0.],
            dec_z: vec![0.],
            ra_zth: vec![0.],
            dec_zth: vec![0.],
            ra_x: vec![],
            dec_x: vec![],
            ra_y: vec![],
            dec_y: vec![],
        };
        let gti = GoodTimeIntervals {
            tgstart: vec![sc.tstart[0], TLTRF_MET_REF],
            tgstop: vec![TLTRF_MET_REF, sc.tstop[0]],
            isfd64: vec![true, false],
        };
        let mut parts = Vec::new();
        let total = samples(&sc, &gti, false, |_, s| {
            parts.push((s.fd64, s.live, s.moment))
        });
        assert_eq!(total, 3.);
        assert_eq!(parts, [(true, 1., 1.), (false, 2., 2.)]);
    }
}
