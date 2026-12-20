//! cargo run --release -p delmesh --example quality: meshes of the ball and the torus,
//! with counts, timings, volume errors and dihedral angles.
use std::time::Instant;
use delmesh::domain::{ball, torus, Domain};
use delmesh::refine::{mesh, Criteria, TetMesh};
use delmesh::size::SizeField;

fn dihedrals(m: &TetMesh) -> Vec<f64> {
    let mut out = Vec::new();
    for t in &m.tets {
        let p = t.map(|v| m.points[v as usize]);
        for (a, b) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
            let o: Vec<usize> = (0..4).filter(|&k| k != a && k != b).collect();
            let e = [0, 1, 2].map(|k| p[b][k] - p[a][k]);
            let n = |c: usize| {
                let u = [0, 1, 2].map(|k| p[c][k] - p[a][k]);
                let x = [e[1] * u[2] - e[2] * u[1], e[2] * u[0] - e[0] * u[2], e[0] * u[1] - e[1] * u[0]];
                let l = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
                x.map(|v| v / l)
            };
            let (n1, n2) = (n(o[0]), n(o[1]));
            let c = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2];
            out.push(c.clamp(-1.0, 1.0).acos().to_degrees());
        }
    }
    out
}

fn report<D: Domain>(name: &str, dom: &D, exact: f64, h: f64) {
    let t0 = Instant::now();
    let m = mesh(dom, &SizeField::uniform(h), &Criteria::default()).unwrap();
    let dt = t0.elapsed().as_secs_f64();
    let vol: f64 = m.tets.iter().map(|t| {
        let p = t.map(|v| m.points[v as usize]);
        let d = |a: usize| [0, 1, 2].map(|k| p[a][k] - p[0][k]);
        let (u, v, w) = (d(1), d(2), d(3));
        (u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0]) + u[2] * (v[0] * w[1] - v[1] * w[0])) / 6.0
    }).sum();
    let mut d = dihedrals(&m);
    d.sort_by(f64::total_cmp);
    let below = |x: f64| d.iter().filter(|&&a| a < x).count() as f64 / d.len() as f64 * 100.0;
    println!("  optimized: {:?}", m.stats.optimized);
    println!("{name} h={h}: {} tets, {} points, {} boundary faces in {:.2}s; volume error {:.2e}; dihedral min {:.1} max {:.1}, <5deg {:.2}%, <10deg {:.2}%; {:?}",
        m.tets.len(), m.points.len(), m.faces.len(), dt, (vol - exact).abs() / exact, d[0], d[d.len() - 1], below(5.0), below(10.0), m.stats);
}

fn main() {
    let pi = std::f64::consts::PI;
    for h in [0.2, 0.1, 0.05] {
        report("ball", &ball([0.0; 3], 1.0), 4.0 / 3.0 * pi, h);
    }
    report("torus", &torus(1.0, 0.4), 2.0 * pi * pi * 0.16, 0.08);
    report("box", &delmesh::domain::BoxDomain { lo: [0.0; 3], hi: [2.0, 1.0, 0.5] }, 1.0, 0.1);
}
