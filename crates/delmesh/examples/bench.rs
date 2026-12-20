//! cargo run --release -p delmesh --example bench [n]
//! Times the Delaunay triangulation of n random points in the unit cube (and
//! of the same points with random weights), and a lattice.
use std::time::Instant;

use delmesh::hilbert::Rng;
use delmesh::Triangulation;

fn main() {
    let n: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(1_000_000);
    let mut r = Rng::new(1);
    let mut u = || (r.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    let pts: Vec<[f64; 3]> = (0..n).map(|_| [u(), u(), u()]).collect();
    let ws: Vec<f64> = (0..n).map(|_| u() * 1e-5).collect();

    let t0 = Instant::now();
    let mut t = Triangulation::new([0.0; 3], [1.0; 3]);
    t.insert_all(&pts, None).unwrap();
    let dt = t0.elapsed().as_secs_f64();
    println!("Delaunay, {n} random points: {:.2} s, {} cells, {:.0} points/s", dt, t.ncells(), n as f64 / dt);

    let t0 = Instant::now();
    let mut t = Triangulation::new([0.0; 3], [1.0; 3]);
    t.insert_all(&pts, Some(&ws)).unwrap();
    let dt = t0.elapsed().as_secs_f64();
    let hidden = t.state.iter().skip(4).filter(|s| **s == delmesh::State::Hidden).count();
    println!("regular, {n} weighted points: {:.2} s, {} cells, {} hidden", dt, t.ncells(), hidden);

    let k = (n as f64).cbrt().round() as usize;
    let grid: Vec<[f64; 3]> = (0..k * k * k).map(|i| [(i % k) as f64, ((i / k) % k) as f64, (i / (k * k)) as f64]).collect();
    let t0 = Instant::now();
    let mut t = Triangulation::new([0.0; 3], [k as f64; 3]);
    t.insert_all(&grid, None).unwrap();
    let dt = t0.elapsed().as_secs_f64();
    println!("Delaunay, {k}^3 lattice (all degenerate): {:.2} s, {} cells", dt, t.ncells());
}
