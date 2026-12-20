//! Bézier nets of a polynomial patch's derivatives, cut to part of it and raised in degree: their
//! largest points bound the derivatives there (the convex hull property).

use crate::{geom::Bezier, math::Vec3};

/// A tensor Bézier net cut to `[s.0, s.1] × [t.0, t.1]` of its unit square (de Casteljau).
pub(crate) fn cut(
    rows: usize,
    cols: usize,
    net: &[Vec3],
    s: (f64, f64),
    t: (f64, f64),
) -> Vec<Vec3> {
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    let split = |line: &[Vec3], x: f64| -> (Vec<Vec3>, Vec<Vec3>) {
        let mut level = line.to_vec();
        let (mut left, mut right) = (Vec::new(), Vec::new());
        while !level.is_empty() {
            left.push(level[0]);
            right.push(level[level.len() - 1]);
            level = level
                .windows(2)
                .map(|p| p[0] * (1.0 - x) + p[1] * x)
                .collect();
        }
        right.reverse();
        (left, right)
    };
    let span = |line: &[Vec3], (a, b): (f64, f64)| -> Vec<Vec3> {
        let left = split(line, b).0;
        if b > 0.0 { split(&left, a / b).1 } else { left }
    };
    let rows_cut: Vec<Vec<Vec3>> = (0..rows)
        .map(|r| span(&net[r * cols..(r + 1) * cols], t))
        .collect();
    let mut out = vec![Vec3::ZERO; rows * cols];
    for c in 0..cols {
        let column: Vec<Vec3> = rows_cut.iter().map(|row| row[c]).collect();
        for (r, p) in span(&column, s).into_iter().enumerate() {
            out[r * cols + c] = p;
        }
    }
    out
}

/// The net of `∂ᵢ_u ∂ⱼ_v` of a polynomial patch, per unit of the surface's parameters: its steps
/// scaled by the degree over the patch's side, `i` times across u and `j` times across v.
pub(crate) fn partial(b: &Bezier, i: usize, j: usize) -> (usize, usize, Vec<Vec3>) {
    let (mut rows, mut cols) = b.shape();
    let mut net: Vec<Vec3> = b
        .points()
        .iter()
        .map(|q| Vec3::new(q[0] / q[3], q[1] / q[3], q[2] / q[3]))
        .collect();
    let (lu, lv) = (b.hi.x - b.lo.x, b.hi.y - b.lo.y);
    for _ in 0..i {
        if rows < 2 {
            return (0, 0, Vec::new());
        }
        let f = (rows - 1) as f64 / lu;
        net = (0..rows - 1)
            .flat_map(|r| (0..cols).map(move |c| (r, c)))
            .map(|(r, c)| (net[(r + 1) * cols + c] - net[r * cols + c]) * f)
            .collect();
        rows -= 1;
    }
    for _ in 0..j {
        if cols < 2 {
            return (0, 0, Vec::new());
        }
        let f = (cols - 1) as f64 / lv;
        net = (0..rows)
            .flat_map(|r| (0..cols - 1).map(move |c| (r, c)))
            .map(|(r, c)| (net[r * cols + c + 1] - net[r * cols + c]) * f)
            .collect();
        cols -= 1;
    }
    (rows, cols, net)
}

/// A tensor Bézier net at `(s, t)` of its unit square (de Casteljau).
pub(crate) fn at(rows: usize, cols: usize, net: &[Vec3], s: f64, t: f64) -> Vec3 {
    if rows == 0 || cols == 0 {
        return Vec3::ZERO;
    }
    let reduce = |mut level: Vec<Vec3>, x: f64| {
        while level.len() > 1 {
            level = level
                .windows(2)
                .map(|p| p[0] * (1.0 - x) + p[1] * x)
                .collect();
        }
        level[0]
    };
    let along: Vec<Vec3> = (0..rows)
        .map(|r| reduce(net[r * cols..(r + 1) * cols].to_vec(), t))
        .collect();
    reduce(along, s)
}

/// A tensor Bézier net raised in degree to `rows × cols` points.
pub(crate) fn elevate(
    rows: usize,
    cols: usize,
    net: &[Vec3],
    to_rows: usize,
    to_cols: usize,
) -> Vec<Vec3> {
    let raise = |line: &[Vec3]| -> Vec<Vec3> {
        let m = line.len();
        (0..=m)
            .map(|k| {
                let f = k as f64 / m as f64;
                let lo = if k > 0 { line[k - 1] * f } else { Vec3::ZERO };
                let hi = if k < m {
                    line[k] * (1.0 - f)
                } else {
                    Vec3::ZERO
                };
                lo + hi
            })
            .collect()
    };
    let (mut r, mut c, mut out) = (rows, cols, net.to_vec());
    while c < to_cols {
        out = (0..r)
            .flat_map(|i| raise(&out[i * c..(i + 1) * c]))
            .collect();
        c += 1;
    }
    while r < to_rows {
        let columns: Vec<Vec<Vec3>> = (0..c)
            .map(|j| raise(&(0..r).map(|i| out[i * c + j]).collect::<Vec<_>>()))
            .collect();
        r += 1;
        out = (0..r)
            .flat_map(|i| columns.iter().map(move |col| col[i]))
            .collect();
    }
    out
}
