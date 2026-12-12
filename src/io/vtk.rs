//! VTK files (legacy `.vtk` and XML `.vtu`).

use super::{Field, Raw};
use crate::mesh::Mesh;

pub fn read_legacy(_b: &[u8]) -> Result<Raw, String> {
    Err("not implemented".into())
}
pub fn read_xml(_b: &[u8]) -> Result<Raw, String> {
    Err("not implemented".into())
}
pub fn write_legacy(_m: &Mesh, _pd: &[Field], _cd: &[Field], _binary: bool, _tags: bool) -> Result<Vec<u8>, String> {
    Err("not implemented".into())
}
pub fn write_xml(_m: &Mesh, _pd: &[Field], _cd: &[Field], _binary: bool, _compress: bool, _tags: bool) -> Result<Vec<u8>, String> {
    Err("not implemented".into())
}
