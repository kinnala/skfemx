//! Rigid motions over one parameter `τ ∈ [0, 1]`: where each places a body, and how fast each point
//! of the body moves.

use crate::{
    Result,
    error::invalid,
    geom::Curve,
    math::{Point3, Transform, Vec3},
    numeric::jet::{Jet, Jet3},
    sweep::Helix,
    tol,
};

/// How a body moves as `τ` runs from 0 to 1. The body is given where it is drawn, and the motion
/// places it at every `τ`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Motion {
    /// Carried straight by the vector, from where it is drawn.
    Slide(Vec3),
    /// Turned right-handed about the line through `origin` along `axis`, from angle `from` to
    /// angle `to` (radians).
    Turn {
        origin: Point3,
        axis: Vec3,
        from: f64,
        to: f64,
    },
    /// Carried along `screw` from its turn `from` to its turn `to` (radians).
    Screw { screw: Helix, from: f64, to: f64 },
    /// Carried by a frame riding `path` from `range.0` to `range.1`: its origin on the path, its x
    /// along the path's tangent, its z as near `up` as square to the tangent allows. The body is
    /// drawn in the frame at `range.0`.
    Along {
        path: Curve,
        range: (f64, f64),
        up: Vec3,
    },
    /// Two motions over one parameter: the first places the body, and the second carries the
    /// whole of it, so at `τ` the body is where the first puts it, moved by the second.
    Then(Box<Motion>, Box<Motion>),
}

/// The velocity of a rigid motion as a field: a point at `x` moves at `omega × x + v`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Twist {
    pub omega: Vec3,
    pub v: Vec3,
}

impl Twist {
    pub(crate) fn at(&self, x: Point3) -> Vec3 {
        self.omega.cross(x) + self.v
    }
}

/// A rigid move whose entries are jets: `x ↦ r·x + t`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PoseJet {
    pub r: [[Jet; 3]; 3],
    pub t: Jet3,
}

impl PoseJet {
    fn translation(t: Jet3) -> PoseJet {
        let (zero, one) = (Jet::constant(0.0), Jet::constant(1.0));
        PoseJet {
            r: [[one, zero, zero], [zero, one, zero], [zero, zero, one]],
            t,
        }
    }

    /// The right-handed rotation by `angle` about the line through `origin` along the unit
    /// vector `k`, entry for entry as [`Transform::rotation`] writes it.
    fn rotation(origin: Point3, k: Vec3, angle: Jet) -> PoseJet {
        let (s, c) = (angle.sin(), angle.cos());
        let v = Jet::constant(1.0) - c;
        let r = [
            [
                c + v * (k.x * k.x),
                v * (k.x * k.y) - s * k.z,
                v * (k.x * k.z) + s * k.y,
            ],
            [
                v * (k.y * k.x) + s * k.z,
                c + v * (k.y * k.y),
                v * (k.y * k.z) - s * k.x,
            ],
            [
                v * (k.z * k.x) - s * k.y,
                v * (k.z * k.y) + s * k.x,
                c + v * (k.z * k.z),
            ],
        ];
        let o = Jet3::constant(origin);
        let turned = PoseJet {
            r,
            t: Jet3::constant(Vec3::ZERO),
        };
        PoseJet {
            r,
            t: o - turned.vector(o),
        }
    }

    pub(crate) fn vector(&self, v: Jet3) -> Jet3 {
        let r = &self.r;
        Jet3::new(
            r[0][0] * v.x + r[0][1] * v.y + r[0][2] * v.z,
            r[1][0] * v.x + r[1][1] * v.y + r[1][2] * v.z,
            r[2][0] * v.x + r[2][1] * v.y + r[2][2] * v.z,
        )
    }

    /// The vector turned back by the inverse rotation.
    pub(crate) fn back_vector(&self, v: Jet3) -> Jet3 {
        let r = &self.r;
        Jet3::new(
            r[0][0] * v.x + r[1][0] * v.y + r[2][0] * v.z,
            r[0][1] * v.x + r[1][1] * v.y + r[2][1] * v.z,
            r[0][2] * v.x + r[1][2] * v.y + r[2][2] * v.z,
        )
    }

    pub(crate) fn point(&self, p: Jet3) -> Jet3 {
        self.vector(p) + self.t
    }

    /// `self` followed by `next`.
    fn then(&self, next: &PoseJet) -> PoseJet {
        let mut r = [[Jet::constant(0.0); 3]; 3];
        for (i, row) in r.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = next.r[i][0] * self.r[0][j]
                    + next.r[i][1] * self.r[1][j]
                    + next.r[i][2] * self.r[2][j];
            }
        }
        PoseJet {
            r,
            t: next.point(self.t),
        }
    }
}

/// The frame riding a path at `t`: its origin, its axes, and their rates along `t`.
struct Riding {
    origin: Point3,
    axes: [Vec3; 3],
    rates: [Vec3; 3],
    speed: Vec3,
}

fn riding(path: &Curve, up: Vec3, t: f64) -> Option<Riding> {
    let (c, d1, d2) = path.d2(t);
    let len = d1.norm();
    let x = d1.unit()?;
    let dx = (d2 - x * d2.dot(x)) / len;
    let w = up - x * up.dot(x);
    let wn = w.norm();
    let z = w.unit()?;
    let dw = -(dx * up.dot(x) + x * up.dot(dx));
    let dz = (dw - z * dw.dot(z)) / wn;
    let y = z.cross(x);
    let dy = dz.cross(x) + z.cross(dx);
    Some(Riding {
        origin: c,
        axes: [x, y, z],
        rates: [dx, dy, dz],
        speed: d1,
    })
}

fn frame_transform(r: &Riding) -> Transform {
    let [x, y, z] = r.axes;
    Transform {
        r: [[x.x, y.x, z.x], [x.y, y.y, z.y], [x.z, y.z, z.z]],
        t: r.origin,
    }
}

impl Motion {
    /// Refuses a motion that cannot place a body: no direction, no length, or a path whose frame
    /// is undefined somewhere along it.
    pub(crate) fn validate(&self) -> Result<()> {
        match self {
            Motion::Slide(d) => {
                if !(d.is_finite() && d.norm() > tol::LINEAR) {
                    return invalid("a slide moves by a vector longer than the tolerance");
                }
            }
            Motion::Turn { axis, from, to, .. } => {
                if axis.unit().is_none() {
                    return invalid("a turn needs an axis");
                }
                if !(from.is_finite() && to.is_finite() && (to - from).abs() > tol::ANGULAR) {
                    return invalid("a turn turns through an angle");
                }
            }
            Motion::Screw { screw, from, to } => {
                if screw.axis.unit().is_none() {
                    return invalid("a screw needs an axis");
                }
                if !(from.is_finite() && to.is_finite() && (to - from).abs() > tol::ANGULAR) {
                    return invalid("a screw motion turns through an angle");
                }
            }
            Motion::Along { path, range, up } => {
                if range.1.partial_cmp(&range.0) != Some(std::cmp::Ordering::Greater) {
                    return invalid("a frame along a path runs over a range of the path");
                }
                for k in 0..=64 {
                    let t = range.0 + (range.1 - range.0) * k as f64 / 64.0;
                    if riding(path, *up, t).is_none() {
                        return invalid("a frame along a path needs a tangent apart from up");
                    }
                }
            }
            Motion::Then(a, b) => {
                a.validate()?;
                b.validate()?;
            }
        }
        Ok(())
    }

    /// Where the body is at `τ`, and the velocity of the motion there as a field over space.
    pub(crate) fn rate(&self, tau: f64) -> (Transform, Twist) {
        match self {
            Motion::Slide(d) => (
                Transform::translation(*d * tau),
                Twist {
                    omega: Vec3::ZERO,
                    v: *d,
                },
            ),
            Motion::Turn {
                origin,
                axis,
                from,
                to,
            } => {
                let k = axis.unit_or_zero();
                let omega = k * (to - from);
                (
                    Transform::rotation(*origin, k, from + (to - from) * tau),
                    Twist {
                        omega,
                        v: -omega.cross(*origin),
                    },
                )
            }
            Motion::Screw { screw, from, to } => {
                let k = screw.axis.unit_or_zero();
                let s = Helix { axis: k, ..*screw };
                let omega = k * (screw.sign * (to - from));
                (
                    s.transform(from + (to - from) * tau),
                    Twist {
                        omega,
                        v: -omega.cross(screw.origin) + k * (screw.rise * (to - from)),
                    },
                )
            }
            Motion::Along { path, range, up } => {
                let dt = range.1 - range.0;
                let at = |t: f64| riding(path, *up, t).expect("a validated path has a frame");
                let (r0, r) = (at(range.0), at(range.0 + dt * tau));
                let pose = frame_transform(&r0).inverse().then(&frame_transform(&r));
                let half: Vec3 = (0..3).fold(Vec3::ZERO, |s, i| s + r.axes[i].cross(r.rates[i]));
                let omega = half * (0.5 * dt);
                (
                    pose,
                    Twist {
                        omega,
                        v: r.speed * dt - omega.cross(r.origin),
                    },
                )
            }
            Motion::Then(a, b) => {
                let (pa, ta) = a.rate(tau);
                let (pb, tb) = b.rate(tau);
                let turned = pb.vector(ta.omega);
                (
                    pa.then(&pb),
                    Twist {
                        omega: tb.omega + turned,
                        v: tb.v - turned.cross(pb.t) + pb.vector(ta.v),
                    },
                )
            }
        }
    }

    /// The pose at `tau`, a jet, with its derivatives along it carried through: `None` for a frame
    /// along a path, whose derivatives past the second its path does not give.
    pub(crate) fn pose_jet(&self, tau: Jet) -> Option<PoseJet> {
        Some(match self {
            Motion::Slide(d) => PoseJet::translation(Jet3::constant(*d).scale(tau)),
            Motion::Turn {
                origin,
                axis,
                from,
                to,
            } => PoseJet::rotation(*origin, axis.unit_or_zero(), tau * (to - from) + *from),
            Motion::Screw { screw, from, to } => {
                let k = screw.axis.unit_or_zero();
                let turn = tau * (to - from) + *from;
                PoseJet::rotation(screw.origin, k, turn * screw.sign).then(&PoseJet::translation(
                    Jet3::constant(k * screw.rise).scale(turn),
                ))
            }
            Motion::Along { .. } => return None,
            Motion::Then(a, b) => a.pose_jet(tau)?.then(&b.pose_jet(tau)?),
        })
    }

    /// [`Motion::body_twist`] at `tau`, a jet, as the jets of its rotation and its velocity at the
    /// frame's origin. The body twist of `b` after `a` is `b`'s turned back by `a`'s pose, plus
    /// `a`'s: `M⁻¹·Ṁ` for `M = M_b·M_a`. `None` as for [`Motion::pose_jet`].
    pub(crate) fn body_twist_jet(&self, tau: Jet) -> Option<(Jet3, Jet3)> {
        match self {
            Motion::Slide(_) | Motion::Turn { .. } | Motion::Screw { .. } => {
                let tw = self.body_twist(tau.value());
                Some((Jet3::constant(tw.omega), Jet3::constant(tw.v)))
            }
            Motion::Along { .. } => None,
            Motion::Then(a, b) => {
                let pa = a.pose_jet(tau)?;
                let (oa, va) = a.body_twist_jet(tau)?;
                let (ob, vb) = b.body_twist_jet(tau)?;
                // Ad(M⁻¹)(ω, v) = (Rᵀω, Rᵀ(v − t × ω)).
                let omega = pa.back_vector(ob);
                let v = pa.back_vector(vb - pa.t.cross(ob));
                Some((omega + oa, v + va))
            }
        }
    }

    /// The velocity of each point of the body as drawn, in the body's own frame, where it is the
    /// same at every `τ`: a slide, a turn or a screw.
    pub(crate) fn steady(&self) -> Option<Twist> {
        match self {
            Motion::Slide(_) | Motion::Turn { .. } | Motion::Screw { .. } => {
                Some(self.body_twist(0.0))
            }
            _ => None,
        }
    }

    /// The velocity at `τ` of each point of the body as drawn, in the body's own frame: the
    /// world velocity of its image, turned back by the pose.
    pub(crate) fn body_twist(&self, tau: f64) -> Twist {
        let (pose, w) = self.rate(tau);
        let back = pose.inverse();
        Twist {
            omega: back.vector(w.omega),
            v: back.vector(w.omega.cross(pose.t) + w.v),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tumble: a turn about z, then a turn about a skew axis, then a screw.
    fn tumble() -> Motion {
        Motion::Then(
            Box::new(Motion::Then(
                Box::new(Motion::Turn {
                    origin: Point3::new(2.0, 0.0, 0.0),
                    axis: Vec3::Z,
                    from: -0.6,
                    to: 0.6,
                }),
                Box::new(Motion::Turn {
                    origin: Point3::new(0.0, 0.6, 0.4),
                    axis: Vec3::new(0.9, 0.3, 0.2),
                    from: 1.5,
                    to: -1.5,
                }),
            )),
            Box::new(Motion::Screw {
                screw: Helix {
                    origin: Point3::new(0.5, -1.0, 0.0),
                    axis: Vec3::new(0.0, 0.6, 0.8),
                    rise: 0.3,
                    sign: -1.0,
                },
                from: 0.2,
                to: 1.1,
            }),
        )
    }

    // The jets' values are the pose and body twist `rate` and `body_twist` give, and their
    // derivatives are those of the same, read by central differences of the next lower order.
    #[test]
    fn pose_and_twist_jets_carry_the_motions_derivatives() {
        let m = tumble();
        let tau = 0.37;
        let pose = m.pose_jet(Jet::var(0, tau)).unwrap();
        let (omega, v) = m.body_twist_jet(Jet::var(0, tau)).unwrap();
        let p = Point3::new(0.3, -0.8, 1.7);
        let moved = pose.point(Jet3::constant(p));
        assert!(moved.value().dist(m.rate(tau).0.point(p)) < 1e-14);
        let tw = m.body_twist(tau);
        assert!((omega.value() - tw.omega).norm() < 1e-13);
        assert!((v.value() - tw.v).norm() < 1e-13);
        let h = 1e-4;
        let at = |t: f64| m.rate(t).0.point(p);
        let d1 = (at(tau + h) - at(tau - h)) / (2.0 * h);
        assert!((moved.d1(0) - d1).norm() < 1e-7);
        // The point's velocity is the pose's turn of the body twist at its body point.
        let vel = pose
            .vector(Jet3::constant(tw.omega.cross(p) + tw.v))
            .value();
        assert!((moved.d1(0) - vel).norm() < 1e-12);
        // The twist's derivatives, to the third order.
        let tws = |t: f64| m.body_twist(t);
        let dw = |k: u8, f: &dyn Fn(Twist) -> Vec3, j: &Jet3| {
            let e = |t: f64| f(tws(t));
            let fd = match k {
                1 => (e(tau + h) - e(tau - h)) / (2.0 * h),
                2 => (e(tau + h) - e(tau) * 2.0 + e(tau - h)) / (h * h),
                _ => {
                    let g = 1e-3;
                    (e(tau + 2.0 * g) - e(tau + g) * 2.0 + e(tau - g) * 2.0 - e(tau - 2.0 * g))
                        / (2.0 * g * g * g)
                }
            };
            let d = Vec3::new(j.x.d([k, 0, 0]), j.y.d([k, 0, 0]), j.z.d([k, 0, 0]));
            (d - fd).norm() / (1.0 + d.norm())
        };
        assert!(dw(1, &|t| t.omega, &omega) < 1e-7);
        assert!(dw(1, &|t| t.v, &v) < 1e-7);
        assert!(dw(2, &|t| t.omega, &omega) < 1e-4);
        assert!(dw(2, &|t| t.v, &v) < 1e-4);
        assert!(dw(3, &|t| t.omega, &omega) < 1e-4);
        assert!(dw(3, &|t| t.v, &v) < 1e-4);
    }
}
