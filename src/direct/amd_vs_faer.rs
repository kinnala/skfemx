//! Temporary: skfemx's AMD port against faer's AMD (removed with faer).
use super::amd::{adjacency, amd_order, cases, is_perm};
use super::symbolic::{faer_amd_order, Graph};

#[test]
fn identical_to_faer() {
    for (name, n, e) in cases() {
        let (xadj, adj) = adjacency(n, &e);
        let p = amd_order(n, &xadj, &adj);
        assert!(is_perm(&p, n), "{name}");
        let q = faer_amd_order(&Graph { n, xadj: xadj.clone(), adj: adj.clone() }).unwrap();
        assert_eq!(p, q, "{name}: permutation differs from faer's");
    }
}
