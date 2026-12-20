//! A linear radius law on each interval between stations. Lines and circular
//! arcs have constant speed, so their length map is exact. Cut a working
//! copy at the changes of slope and sew the closed-form pieces in one pass.
use super::{Link, chain};
use crate::{
    blend::{self, Edges, End, Kind, Picked, sew, shaped},
    ctx::Ctx,
    error::{Error, Result, invalid},
    geom::{Curve, Surface},
    math::Point3,
    tol,
    topo::{Brep, FaceName},
};
use std::collections::BTreeSet;

#[cfg(test)]
mod tests;

fn unsupported(why: &str) -> Error {
    Error::Unsupported(format!("a piecewise fillet {why}"))
}

struct StationLaw {
    points: Vec<(f64, f64)>,
}

impl StationLaw {
    fn new(
        ctx: &Ctx,
        body: &Brep,
        links: &[Link],
        closed: bool,
        stations: &[(Point3, f64)],
    ) -> Result<Self> {
        let last = links.last().expect("one seed");
        let total = last.s0 + last.len;
        let mut points = Vec::new();
        for &(p, r) in stations {
            ctx.poll()?;
            let mut found: Option<f64> = None;
            for l in links {
                let e = body.edge(l.edge);
                let c = e.curve.as_ref().expect("a chain edge");
                let (a, b) = e.range;
                let t = c.project(p, a, b);
                if c.eval(t).dist(p) > tol::LINEAR {
                    continue;
                }
                let t = if p.dist(c.eval(a)) <= tol::LINEAR {
                    a
                } else if p.dist(c.eval(b)) <= tol::LINEAR {
                    b
                } else {
                    t
                };
                let d = if l.forward { t - a } else { b - t };
                // Compute both copies of a shared endpoint exactly as the
                // cumulative length at that vertex, including the seam.
                let mut s = l.s0 + l.len * (d / (b - a));
                if closed && s == total {
                    s = 0.;
                }
                if found.is_some_and(|x| x != s) {
                    return invalid("an ambiguous fillet station");
                }
                found = Some(s);
            }
            let Some(s) = found else {
                return invalid("a fillet station off the selected chain");
            };
            points.push((s, r));
        }
        Self::ordered(points, total, closed)
    }

    fn ordered(mut points: Vec<(f64, f64)>, total: f64, closed: bool) -> Result<Self> {
        points.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let mut unique: Vec<(f64, f64)> = Vec::new();
        for (s, r) in points {
            if let Some(&(x, y)) = unique.last() {
                if s == x && (r - y).abs() <= tol::LINEAR {
                    continue;
                }
                if s - x <= tol::LINEAR {
                    return invalid("conflicting or too close fillet stations");
                }
            }
            unique.push((s, r));
        }
        if unique.len() < 2 {
            return invalid("a piecewise fillet needs two distinct stations");
        }
        let first = unique[0];
        let last = unique[unique.len() - 1];
        if closed {
            if total - last.0 + first.0 <= tol::LINEAR {
                return invalid("too close fillet stations across the seam");
            }
            // One station from each adjacent lap brackets the whole domain.
            unique.insert(0, (last.0 - total, last.1));
            unique.push((first.0 + total, first.1));
        } else if first.0 != 0. || last.0 != total {
            return invalid("a piecewise fillet needs a station at each open end");
        }
        Ok(Self { points: unique })
    }

    fn at(&self, s: f64) -> f64 {
        let i = self.points.partition_point(|&(x, _)| x < s);
        let (b, r) = self.points[i];
        if b == s {
            return r;
        }
        let (a, q) = self.points[i - 1];
        q + (r - q) * ((s - a) / (b - a))
    }

    fn inside(&self, l: &Link) -> impl Iterator<Item = (f64, f64)> + Clone + '_ {
        let (a, b) = (l.s0, l.s0 + l.len);
        let start = self.points.partition_point(|&(s, _)| s <= a);
        let end = self.points.partition_point(|&(s, _)| s < b);
        self.points[start..end].iter().copied()
    }
}

pub(in crate::blend) fn piecewise(
    ctx: &Ctx,
    body: &Brep,
    picked: Vec<Picked>,
    stations: &[(Point3, f64)],
    feature: &str,
) -> Result<Brep> {
    let Some((mut links, closed)) = chain(body, &picked) else {
        return invalid("a piecewise fillet needs one tangent chain");
    };
    if !closed {
        if links.len() != 1 {
            return Err(unsupported("on an open chain of several edges"));
        }
        shaped::square_ends(body, links[0].edge)?;
    }
    // `chain` records raw parameter spans. Convert them to physical lengths
    // before resolving stations. A circular edge is measured in radians.
    let mut length = 0.;
    for l in &mut links {
        l.s0 = length;
        let surfaces = l.faces.map(|f| &body.face(f).surface);
        match (&body.edge(l.edge).curve, surfaces) {
            (Some(Curve::Line(_)), [Surface::Plane(_), Surface::Plane(_)]) => {}
            (
                Some(Curve::Circle(c)),
                [Surface::Cylinder(wall), Surface::Plane(floor)]
                | [Surface::Plane(floor), Surface::Cylinder(wall)],
            ) if blend::parallel(wall.frame.z, c.frame.z)
                && blend::parallel(floor.frame.z, c.frame.z) =>
            {
                l.len *= c.radius;
            }
            _ => {
                return Err(unsupported(
                    "outside straight edges and upright circular corners",
                ));
            }
        }
        if l.len <= tol::LINEAR || length + l.len <= length {
            return invalid("a piecewise fillet on an edge with no usable length");
        }
        length += l.len;
    }
    let law = StationLaw::new(ctx, body, &links, closed, stations)?;
    let mut work = body.clone();
    let mut ids = Vec::new();
    let mut sizes = Vec::new();
    for l in &links {
        ctx.poll()?;
        let e = body.edge(l.edge);
        let (start, end) = (law.at(l.s0), law.at(l.s0 + l.len));
        if let Some(Curve::Circle(c)) = &e.curve {
            let mut radii = [start, end]
                .into_iter()
                .chain(law.inside(l).map(|(_, r)| r));
            // Section x is distance from the arc axis. The planar contact
            // moves toward it on a pocket floor or a convex top rim, but
            // away from it at a boss's foot. Convexity alone cannot tell.
            let section = blend::section(body, &picked[l.pk])?;
            let plane = usize::from(!matches!(body.face(l.faces[0]).surface, Surface::Plane(_)));
            if section.m[plane].x < 0. && radii.clone().any(|r| r > c.radius + tol::LINEAR) {
                return invalid("a fillet station exceeds the corner radius");
            }
            if radii.any(|r| (r - start).abs() > tol::LINEAR) {
                return Err(unsupported("with varying radius on an arc"));
            }
            ids.push(l.edge);
            sizes.push([start; 2]);
            continue;
        }
        let mut cuts: Vec<_> = law
            .inside(l)
            .map(|(s, r)| {
                let d = s - l.s0;
                (
                    if l.forward {
                        e.range.0 + d
                    } else {
                        e.range.1 - d
                    },
                    r,
                )
            })
            .collect();
        let [mut r, last] = if l.forward {
            [start, end]
        } else {
            cuts.reverse();
            [end, start]
        };
        let mut edge = l.edge;
        for (t, next) in cuts {
            let (a, b) = work.edge(edge).range;
            if t - a <= tol::LINEAR || b - t <= tol::LINEAR {
                return invalid("a fillet station too near the end of an edge");
            }
            ids.push(edge);
            sizes.push([r, next]);
            edge = work.split_edge(edge, t).1;
            r = next;
        }
        ids.push(edge);
        sizes.push([r, last]);
    }
    // Like the constant round, take the exact blend faces and their contact
    // curves from the pieces. No intersections or unions between intervals.
    let selected = Edges::Ids(&ids).selected(&work)?;
    let mut tools = Vec::new();
    let mut convex = Vec::new();
    for (i, (pk, r)) in selected.iter().zip(sizes).enumerate() {
        ctx.poll()?;
        let section = blend::section(&work, pk)?;
        convex.push(section.convex);
        let tool = if r[0] == r[1] {
            let outline = blend::outline(&section, Kind::Fillet { radius: r[0] })?;
            blend::piece(&section, &outline, [End::Exact; 2], [0.; 2], feature)?
        } else {
            shaped::tapered(&work, pk, r, feature)?
        };
        tools.push(Some(sew::marked(tool, i)));
    }
    let names = vec![BTreeSet::from([FaceName::new(feature, "round")]); ids.len()];
    let beyond = vec![Default::default(); ids.len()];
    sew::sewn(
        &work,
        &selected,
        &tools,
        &beyond,
        &convex,
        &names,
        &[],
        &[],
        feature,
    )
    .map_err(Error::Unsupported)
}
