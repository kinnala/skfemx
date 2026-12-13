//! VTK files: legacy `.vtk` (ASCII and big-endian BINARY, classic and
//! VTK >= 5.1 cell layouts) and XML `.vtu` (ascii, base64 binary and
//! appended raw/base64 data arrays, optionally zlib-compressed).

use super::{encode_tags, file_cell, file_points, fmt_f64, parse_f64, quadratic_order, Block, BlockTags, Cursor, Field, Kind, Raw};
use crate::mesh::Mesh;
use std::fmt::Write as _;

/// (kind, number of nodes or 0 if variable, higher order) of a VTK cell type.
fn cell_type(t: i64) -> Result<(Kind, usize, bool), String> {
    use Kind::*;
    Ok(match t {
        1 => (Vertex, 1, false),
        2 => (Other(0), 0, false),
        3 => (Line, 2, false),
        4 => (Other(1), 0, false),
        5 => (Tri, 3, false),
        6 | 7 => (Other(2), 0, false),
        8 => (Other(2), 4, false), // pixel
        9 => (Quad, 4, false),
        10 => (Tet, 4, false),
        11 => (Other(3), 8, false), // voxel
        12 => (Hex, 8, false),
        13 | 14 | 15 | 16 | 42 => (Other(3), 0, false),
        21 => (Line, 3, true),
        22 => (Tri, 6, true),
        23 => (Quad, 8, true),
        24 => (Tet, 10, true),
        25 => (Hex, 20, true),
        26 | 27 | 32 | 33 => (Other(3), 0, true),
        28 => (Quad, 9, true),
        29 => (Hex, 27, true),
        30 => (Quad, 9, true),
        34 => (Tri, 7, true),
        35 => (Line, 4, true),
        68 => (Line, 0, true),
        69 => (Tri, 0, true),
        70 => (Quad, 0, true),
        71 => (Tet, 0, true),
        72 => (Hex, 0, true),
        73 | 74 => (Other(3), 0, true),
        _ => return Err(format!("unsupported VTK cell type {t}")),
    })
}

/// VTK cell type of the cells of a mesh (quadratic: 22, 28, 24, 29).
fn mesh_vtk_type(mesh: &Mesh) -> u8 {
    match (mesh.quadratic.is_some(), Kind::of_cell(mesh.cell)) {
        (true, Kind::Tri) => 22,
        (true, Kind::Quad) => 28,
        (true, Kind::Tet) => 24,
        (true, Kind::Hex) => 29,
        (_, k) => vtk_type(k),
    }
}

fn vtk_type(k: Kind) -> u8 {
    match k {
        Kind::Line => 3,
        Kind::Tri => 5,
        Kind::Quad => 9,
        Kind::Tet => 10,
        Kind::Hex => 12,
        _ => 1,
    }
}

/// Group cells (connectivity per cell) into blocks of equal kind.
fn blocks_from_cells(raw: &mut Raw, offsets: &[usize], conn: &[usize], types: &[i64]) -> Result<(), String> {
    let n = types.len();
    if offsets.len() != n + 1 {
        return Err("inconsistent VTK cell arrays".into());
    }
    for i in 0..n {
        let (kind, nn, ho) = cell_type(types[i])?;
        let (s, e) = (offsets[i], offsets[i + 1]);
        if e < s || e > conn.len() || (nn > 0 && e - s != nn) {
            return Err("inconsistent VTK cell arrays".into());
        }
        let nc = kind.ncorners();
        let new = raw.blocks.last().map_or(true, |b| b.kind != kind);
        if new {
            raw.blocks.push(Block { kind, n: 0, conn: vec![], tags: BlockTags::None, ids: vec![], high_order: false, extra: vec![], nodes: vec![] });
        }
        let b = raw.blocks.last_mut().unwrap();
        b.n += 1;
        b.high_order |= ho;
        if nc > 0 {
            if e - s < nc {
                return Err("VTK cell with too few nodes".into());
            }
            b.conn.extend_from_slice(&conn[s..s + nc]);
            if let Some(o) = quadratic_order(kind, e - s, false) {
                b.nodes.extend(o.iter().map(|&i| conn[s + i]));
            }
        }
    }
    let np = raw.points.len();
    if conn.iter().any(|&v| v >= np) {
        return Err("a VTK cell refers to a nonexistent point".into());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// legacy format

fn legacy_size(ty: &str) -> Result<(usize, bool, bool), String> {
    // (bytes, is integer, is signed)
    Ok(match ty.to_ascii_lowercase().as_str() {
        "bit" => return Err("VTK 'bit' arrays are not supported".into()),
        "char" => (1, true, true),
        "unsigned_char" => (1, true, false),
        "short" => (2, true, true),
        "unsigned_short" => (2, true, false),
        "int" | "vtktypeint32" => (4, true, true),
        "unsigned_int" | "vtktypeuint32" => (4, true, false),
        "long" | "vtktypeint64" | "vtkidtype" => (8, true, true),
        "unsigned_long" | "vtktypeuint64" => (8, true, false),
        "float" => (4, false, true),
        "double" => (8, false, true),
        t => return Err(format!("unsupported VTK data type '{t}'")),
    })
}

fn legacy_array(c: &mut Cursor, n: usize, ty: &str) -> Result<(Vec<f64>, bool), String> {
    let (sz, int, signed) = legacy_size(ty)?;
    let mut out = Vec::with_capacity(n);
    if c.binary {
        c.skip_line_end();
        let b = c.bytes(n * sz)?;
        for ch in b.chunks_exact(sz) {
            out.push(decode_num(ch, sz, int, signed, true));
        }
    } else {
        for _ in 0..n {
            out.push(parse_f64(c.token()?)?);
        }
    }
    Ok((out, int))
}

fn decode_num(ch: &[u8], sz: usize, int: bool, signed: bool, big: bool) -> f64 {
    let mut a = [0u8; 8];
    a[..sz].copy_from_slice(ch);
    if big {
        a[..sz].reverse();
    }
    match (sz, int, signed) {
        (1, _, true) => a[0] as i8 as f64,
        (1, _, false) => a[0] as f64,
        (2, _, true) => i16::from_le_bytes([a[0], a[1]]) as f64,
        (2, _, false) => u16::from_le_bytes([a[0], a[1]]) as f64,
        (4, true, true) => i32::from_le_bytes([a[0], a[1], a[2], a[3]]) as f64,
        (4, true, false) => u32::from_le_bytes([a[0], a[1], a[2], a[3]]) as f64,
        (4, false, _) => f32::from_le_bytes([a[0], a[1], a[2], a[3]]) as f64,
        (8, true, true) => i64::from_le_bytes(a) as f64,
        (8, true, false) => u64::from_le_bytes(a) as f64,
        _ => f64::from_le_bytes(a),
    }
}

impl Cursor<'_> {
    /// Skip the rest of a header line (before binary data).
    fn skip_line_end(&mut self) {
        while self.pos < self.b.len() && self.b[self.pos] != b'\n' {
            self.pos += 1;
        }
        if self.pos < self.b.len() {
            self.pos += 1;
        }
    }
}

/// Read a legacy `.vtk` file; with `data == false` only the point and cell
/// data that carry tags are kept.
pub fn read_legacy(bytes: &[u8], data: bool) -> Result<Raw, String> {
    let mut c = Cursor::new(bytes);
    let l = c.line()?;
    if !l.starts_with("# vtk DataFile") {
        return Err("not a legacy VTK file".into());
    }
    c.line()?; // title
    let fmt = c.next_line()?.to_ascii_uppercase();
    c.binary = match fmt.as_str() {
        "ASCII" => false,
        "BINARY" => true,
        _ => return Err(format!("unknown legacy VTK format '{fmt}'")),
    };
    let ds = c.next_line()?;
    let mut it = ds.split_whitespace();
    if !it.next().is_some_and(|w| w.eq_ignore_ascii_case("DATASET"))
        || !it.next().is_some_and(|w| w.eq_ignore_ascii_case("UNSTRUCTURED_GRID"))
    {
        return Err(format!("only DATASET UNSTRUCTURED_GRID is supported, found '{ds}'"));
    }
    let mut raw = Raw::default();
    let mut offsets: Vec<usize> = vec![];
    let mut conn: Vec<usize> = vec![];
    let mut types: Vec<i64> = vec![];
    // which attribute section we are in: (is point data, expected count)
    let mut section: Option<(bool, usize)> = None;
    loop {
        c.skip_ws();
        if c.eof() {
            break;
        }
        let kw = c.token()?.to_ascii_uppercase();
        match kw.as_str() {
            "POINTS" => {
                let n: usize = c.parse()?;
                let ty = c.token()?.to_string();
                let (v, _) = legacy_array(&mut c, 3 * n, &ty)?;
                raw.points = v.chunks_exact(3).map(|x| [x[0], x[1], x[2]]).collect();
            }
            "CELLS" => {
                let a: usize = c.parse()?;
                let b: usize = c.parse()?;
                // VTK >= 5.1: "CELLS noffsets nconn" then OFFSETS / CONNECTIVITY
                let save = c.pos;
                let next = c.token().unwrap_or("").to_ascii_uppercase();
                if next == "OFFSETS" {
                    let ty = c.token()?.to_string();
                    let (o, _) = legacy_array(&mut c, a, &ty)?;
                    let kw2 = c.token()?.to_ascii_uppercase();
                    if kw2 != "CONNECTIVITY" {
                        return Err("expected CONNECTIVITY after OFFSETS".into());
                    }
                    let ty = c.token()?.to_string();
                    let (cn, _) = legacy_array(&mut c, b, &ty)?;
                    offsets = o.iter().map(|&x| x as usize).collect();
                    conn = cn.iter().map(|&x| x as usize).collect();
                } else {
                    c.pos = save;
                    let (v, _) = legacy_array(&mut c, b, "int")?;
                    let mut i = 0;
                    offsets = vec![0];
                    for _ in 0..a {
                        let k = *v.get(i).ok_or("truncated CELLS")? as usize;
                        conn.extend(v.get(i + 1..i + 1 + k).ok_or("truncated CELLS")?.iter().map(|&x| x as usize));
                        i += 1 + k;
                        offsets.push(conn.len());
                    }
                }
            }
            "CELL_TYPES" => {
                let n: usize = c.parse()?;
                let (v, _) = legacy_array(&mut c, n, "int")?;
                types = v.iter().map(|&x| x as i64).collect();
            }
            "POINT_DATA" | "CELL_DATA" => {
                let n: usize = c.parse()?;
                section = Some((kw == "POINT_DATA", n));
            }
            "SCALARS" | "VECTORS" | "NORMALS" | "TENSORS" | "TEXTURE_COORDINATES" | "COLOR_SCALARS" => {
                let (nodal, n) = section.ok_or("data attribute outside POINT_DATA/CELL_DATA")?;
                let name = c.token()?.to_string();
                let (ncomp, ty) = match kw.as_str() {
                    "SCALARS" => {
                        let ty = c.token()?.to_string();
                        // optional number of components, then LOOKUP_TABLE
                        let mut nc = 1;
                        let save = c.pos;
                        let t = c.token()?;
                        if let Ok(k) = t.parse::<usize>() {
                            nc = k;
                        } else {
                            c.pos = save;
                        }
                        let save = c.pos;
                        if c.token()?.eq_ignore_ascii_case("LOOKUP_TABLE") {
                            c.token()?;
                        } else {
                            c.pos = save;
                        }
                        (nc, ty)
                    }
                    "VECTORS" | "NORMALS" => (3, c.token()?.to_string()),
                    "TENSORS" => (9, c.token()?.to_string()),
                    "TEXTURE_COORDINATES" => {
                        let d: usize = c.parse()?;
                        (d, c.token()?.to_string())
                    }
                    _ => {
                        let k: usize = c.parse()?;
                        (k, if c.binary { "unsigned_char".to_string() } else { "float".to_string() })
                    }
                };
                let (values, int) = legacy_array(&mut c, n * ncomp, &ty)?;
                let f = Field { name, ncomp, data: values, int };
                if nodal && data {
                    raw.point_data.push(f)
                } else if !nodal && (data || super::is_tag_field(&f.name)) {
                    raw.cell_data.push(f)
                }
            }
            "LOOKUP_TABLE" => {
                // a color table: name n, then 4 n values
                c.token()?;
                let n: usize = c.parse()?;
                let ty = if c.binary { "unsigned_char" } else { "float" };
                legacy_array(&mut c, 4 * n, ty)?;
            }
            "FIELD" => {
                let (nodal, _) = section.unwrap_or((false, 0));
                c.token()?;
                let narr: usize = c.parse()?;
                for _ in 0..narr {
                    let name = c.token()?.to_string();
                    let ncomp: usize = c.parse()?;
                    let ntup: usize = c.parse()?;
                    let ty = c.token()?.to_string();
                    let (values, int) = legacy_array(&mut c, ncomp * ntup, &ty)?;
                    let f = Field { name, ncomp, data: values, int };
                    match section {
                        None => {} // field data of the dataset
                        Some(_) if nodal => {
                            if data {
                                raw.point_data.push(f)
                            }
                        }
                        Some(_) => {
                            if data || super::is_tag_field(&f.name) {
                                raw.cell_data.push(f)
                            }
                        }
                    }
                }
            }
            "METADATA" => {
                // ends at an empty line
                c.skip_line_end();
                while !c.eof() {
                    if c.line()?.trim().is_empty() {
                        break;
                    }
                }
            }
            _ => return Err(format!("unsupported legacy VTK keyword '{kw}'")),
        }
    }
    if raw.points.is_empty() {
        return Err("the VTK file has no POINTS".into());
    }
    blocks_from_cells(&mut raw, &offsets, &conn, &types)?;
    Ok(raw)
}

pub fn write_legacy(mesh: &Mesh, point_data: &[Field], cell_data: &[Field], binary: bool, tags: bool) -> Result<Vec<u8>, String> {
    let fp = file_points(mesh);
    let nv = fp.len();
    let ne = mesh.nelems();
    let nvc = mesh.geometry().nn;
    let mut o: Vec<u8> = Vec::with_capacity(64 * (nv + ne));
    let mut s = String::new();
    let _ = write!(s, "# vtk DataFile Version 4.2\nskfemx\n{}\nDATASET UNSTRUCTURED_GRID\nPOINTS {nv} double\n", if binary { "BINARY" } else { "ASCII" });
    o.extend_from_slice(s.as_bytes());
    let pts: Vec<f64> = fp.iter().flatten().copied().collect();
    put_f64(&mut o, &pts, 3, binary);
    put_str(&mut o, &format!("CELLS {ne} {}\n", ne * (nvc + 1)));
    let mut cells: Vec<i64> = Vec::with_capacity(ne * (nvc + 1));
    for e in 0..ne {
        cells.push(nvc as i64);
        cells.extend(file_cell(mesh, e, false).iter().map(|&v| v as i64));
    }
    put_i32(&mut o, &cells, nvc + 1, binary);
    put_str(&mut o, &format!("CELL_TYPES {ne}\n"));
    let ty = mesh_vtk_type(mesh) as i64;
    put_i32(&mut o, &vec![ty; ne], 1, binary);
    let mut cd: Vec<Field> = cell_data.to_vec();
    if tags {
        cd.extend(encode_tags(mesh));
    }
    for (nodal, fields, n) in [(true, point_data, nv), (false, &cd[..], ne)] {
        if fields.is_empty() {
            continue;
        }
        put_str(&mut o, &format!("{} {n}\nFIELD FieldData {}\n", if nodal { "POINT_DATA" } else { "CELL_DATA" }, fields.len()));
        for f in fields {
            if f.data.len() != n * f.ncomp {
                return Err(format!("field '{}' must have {n} rows", f.name));
            }
            let name: String = f.name.chars().map(|ch| if ch.is_whitespace() { '_' } else { ch }).collect();
            put_str(&mut o, &format!("{name} {} {n} {}\n", f.ncomp, if f.int { "int" } else { "double" }));
            if f.int {
                put_i32(&mut o, &f.data.iter().map(|&x| x as i64).collect::<Vec<_>>(), f.ncomp, binary);
            } else {
                put_f64(&mut o, &f.data, f.ncomp, binary);
            }
        }
    }
    Ok(o)
}

fn put_str(o: &mut Vec<u8>, s: &str) {
    o.extend_from_slice(s.as_bytes());
}

fn put_f64(o: &mut Vec<u8>, v: &[f64], per_line: usize, binary: bool) {
    if binary {
        for x in v {
            o.extend_from_slice(&x.to_be_bytes());
        }
        o.push(b'\n');
    } else {
        for (i, x) in v.iter().enumerate() {
            o.extend_from_slice(fmt_f64(*x).as_bytes());
            o.push(if (i + 1) % per_line.max(1) == 0 { b'\n' } else { b' ' });
        }
    }
}

fn put_i32(o: &mut Vec<u8>, v: &[i64], per_line: usize, binary: bool) {
    if binary {
        for x in v {
            o.extend_from_slice(&(*x as i32).to_be_bytes());
        }
        o.push(b'\n');
    } else {
        for (i, x) in v.iter().enumerate() {
            o.extend_from_slice(x.to_string().as_bytes());
            o.push(if (i + 1) % per_line.max(1) == 0 { b'\n' } else { b' ' });
        }
    }
}

// ---------------------------------------------------------------------------
// base64

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn b64encode(data: &[u8], out: &mut Vec<u8>) {
    for ch in data.chunks(3) {
        let b = [ch[0], *ch.get(1).unwrap_or(&0), *ch.get(2).unwrap_or(&0)];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(B64[(n >> 18) as usize & 63]);
        out.push(B64[(n >> 12) as usize & 63]);
        out.push(if ch.len() > 1 { B64[(n >> 6) as usize & 63] } else { b'=' });
        out.push(if ch.len() > 2 { B64[n as usize & 63] } else { b'=' });
    }
}

/// Decode base64, ignoring whitespace; '=' padding may also occur inside
/// (VTK encodes headers and data separately).
pub fn b64decode(s: &[u8]) -> Result<Vec<u8>, String> {
    let mut val = [255u8; 256];
    for (i, &c) in B64.iter().enumerate() {
        val[c as usize] = i as u8;
    }
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut acc = 0u32;
    let mut nbits = 0;
    let mut nchars = 0;
    for &c in s {
        if c.is_ascii_whitespace() {
            continue;
        }
        if c == b'=' {
            // end of a quantum: drop leftover bits
            nchars += 1;
            if nchars % 4 == 0 {
                acc = 0;
                nbits = 0;
                nchars = 0;
            }
            continue;
        }
        let v = val[c as usize];
        if v == 255 {
            return Err("invalid base64 data".into());
        }
        if nchars % 4 == 0 && nbits != 0 {
            acc = 0;
            nbits = 0;
        }
        acc = (acc << 6) | v as u32;
        nbits += 6;
        nchars = (nchars + 1) % 4;
        if nbits >= 8 {
            nbits -= 8;
            out.push((acc >> nbits) as u8);
            acc &= (1 << nbits) - 1;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// XML (.vtu)

struct Tag<'a> {
    name: &'a str,
    attrs: Vec<(&'a str, String)>,
    closing: bool,
    self_closing: bool,
    /// byte range of the text after the tag (up to the next '<')
    text: (usize, usize),
}

impl Tag<'_> {
    fn get(&self, k: &str) -> Option<&str> {
        self.attrs.iter().find(|a| a.0 == k).map(|a| a.1.as_str())
    }
}

fn unescape(s: &str) -> String {
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'").replace("&amp;", "&")
}

/// A minimal tokenizer: elements with attributes and the text between them.
fn tokenize(b: &[u8]) -> Result<Vec<Tag<'_>>, String> {
    let mut out = vec![];
    let mut i = 0;
    let n = b.len();
    let txt = |s: usize, e: usize| std::str::from_utf8(&b[s..e]).map_err(|_| "invalid UTF-8 in XML".to_string());
    while i < n {
        if b[i] != b'<' {
            i += 1;
            continue;
        }
        if b[i..].starts_with(b"<!--") {
            i += 4 + find(&b[i + 4..], b"-->").ok_or("unterminated XML comment")? + 3;
            continue;
        }
        if b[i..].starts_with(b"<?") || b[i..].starts_with(b"<!") {
            i += find(&b[i..], b">").ok_or("unterminated XML declaration")? + 1;
            continue;
        }
        let mut j = i + 1;
        let closing = j < n && b[j] == b'/';
        if closing {
            j += 1;
        }
        let s = j;
        while j < n && !b[j].is_ascii_whitespace() && b[j] != b'>' && b[j] != b'/' {
            j += 1;
        }
        let name = txt(s, j)?;
        let mut attrs = vec![];
        let mut self_closing = false;
        loop {
            while j < n && b[j].is_ascii_whitespace() {
                j += 1;
            }
            if j >= n {
                return Err("unterminated XML tag".into());
            }
            if b[j] == b'>' {
                j += 1;
                break;
            }
            if b[j] == b'/' {
                self_closing = true;
                j += 1;
                continue;
            }
            let ks = j;
            while j < n && b[j] != b'=' && !b[j].is_ascii_whitespace() && b[j] != b'>' {
                j += 1;
            }
            let k = txt(ks, j)?;
            while j < n && b[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < n && b[j] == b'=' {
                j += 1;
                while j < n && b[j].is_ascii_whitespace() {
                    j += 1;
                }
                let q = *b.get(j).ok_or("unterminated XML attribute")?;
                if q != b'"' && q != b'\'' {
                    return Err("unquoted XML attribute".into());
                }
                let vs = j + 1;
                let ve = vs + b[vs..].iter().position(|&c| c == q).ok_or("unterminated XML attribute")?;
                attrs.push((k, unescape(txt(vs, ve)?)));
                j = ve + 1;
            } else {
                attrs.push((k, String::new()));
            }
        }
        let te = j + b[j..].iter().position(|&c| c == b'<').unwrap_or(n - j);
        out.push(Tag { name, attrs, closing, self_closing, text: (j, te) });
        i = te;
    }
    Ok(out)
}

fn find(h: &[u8], pat: &[u8]) -> Option<usize> {
    h.windows(pat.len()).position(|w| w == pat)
}
fn rfind(h: &[u8], pat: &[u8]) -> Option<usize> {
    h.windows(pat.len()).rposition(|w| w == pat)
}

#[derive(Clone, Copy)]
struct XmlType {
    size: usize,
    int: bool,
    signed: bool,
}

fn xml_type(t: &str) -> Result<XmlType, String> {
    let (size, int, signed) = match t {
        "Int8" | "Char" => (1, true, true),
        "UInt8" => (1, true, false),
        "Int16" => (2, true, true),
        "UInt16" => (2, true, false),
        "Int32" => (4, true, true),
        "UInt32" => (4, true, false),
        "Int64" | "IdType" => (8, true, true),
        "UInt64" => (8, true, false),
        "Float32" => (4, false, true),
        "Float64" => (8, false, true),
        _ => return Err(format!("unsupported VTK XML data type '{t}'")),
    };
    Ok(XmlType { size, int, signed })
}

struct XmlCtx<'a> {
    big: bool,
    header: usize,
    compressed: bool,
    appended: &'a [u8],
    appended_b64: bool,
    /// sorted offsets of the appended arrays (base64 slicing)
    offsets: Vec<usize>,
}

impl XmlCtx<'_> {
    fn uint(&self, b: &[u8]) -> usize {
        decode_num(b, self.header, true, false, self.big) as usize
    }

    /// Decode a binary block (header + data, possibly compressed).
    fn binary(&self, b: &[u8]) -> Result<Vec<u8>, String> {
        let h = self.header;
        if b.len() < h {
            return Err("truncated VTK binary data".into());
        }
        if !self.compressed {
            let nbytes = self.uint(&b[..h]);
            return b.get(h..h + nbytes).map(|x| x.to_vec()).ok_or_else(|| "truncated VTK binary data".to_string());
        }
        let nblocks = self.uint(&b[..h]);
        if b.len() < h * (3 + nblocks) {
            return Err("truncated VTK compressed header".into());
        }
        let bsize = self.uint(&b[h..2 * h]);
        let last = self.uint(&b[2 * h..3 * h]);
        let mut pos = h * (3 + nblocks);
        let mut out = Vec::with_capacity(nblocks * bsize);
        for k in 0..nblocks {
            let cs = self.uint(&b[h * (3 + k)..h * (4 + k)]);
            let block = b.get(pos..pos + cs).ok_or("truncated VTK compressed data")?;
            let d = miniz_oxide::inflate::decompress_to_vec_zlib(block).map_err(|e| format!("zlib error: {e:?}"))?;
            let want = if k + 1 == nblocks && last != 0 { last } else { bsize };
            if d.len() != want {
                return Err("bad size of a decompressed VTK block".into());
            }
            out.extend_from_slice(&d);
            pos += cs;
        }
        Ok(out)
    }

    /// The values of a DataArray.
    fn array(&self, tag: &Tag, doc: &[u8]) -> Result<(Vec<f64>, bool, usize), String> {
        let ty = xml_type(tag.get("type").ok_or("DataArray without type")?)?;
        let ncomp: usize = tag.get("NumberOfComponents").and_then(|s| s.parse().ok()).unwrap_or(1);
        let format = tag.get("format").unwrap_or("ascii");
        let bytes = match format {
            "ascii" => {
                let t = std::str::from_utf8(&doc[tag.text.0..tag.text.1]).map_err(|_| "invalid ascii DataArray")?;
                let v = t.split_ascii_whitespace().map(parse_f64).collect::<Result<Vec<_>, _>>()?;
                return Ok((v, ty.int, ncomp));
            }
            "binary" => self.binary(&b64decode(&doc[tag.text.0..tag.text.1])?)?,
            "appended" => {
                let off: usize = tag.get("offset").and_then(|s| s.trim().parse().ok()).ok_or("appended DataArray without offset")?;
                if self.appended_b64 {
                    let end = self.offsets.iter().find(|&&o| o > off).copied().unwrap_or(self.appended.len());
                    let s = self.appended.get(off..end).ok_or("bad offset of appended data")?;
                    self.binary(&b64decode(s)?)?
                } else {
                    self.binary(self.appended.get(off..).ok_or("bad offset of appended data")?)?
                }
            }
            f => return Err(format!("unsupported DataArray format '{f}'")),
        };
        let v = bytes.chunks_exact(ty.size).map(|ch| decode_num(ch, ty.size, ty.int, ty.signed, self.big)).collect();
        Ok((v, ty.int, ncomp))
    }
}

/// Read a `.vtu` file; with `data == false` the point and cell data arrays
/// that do not carry tags are not decoded.
pub fn read_xml(doc: &[u8], data: bool) -> Result<Raw, String> {
    // the appended section may hold raw bytes: cut it out before tokenizing
    let (head, appended, app_b64) = match find(doc, b"<AppendedData") {
        Some(s) => {
            let open_end = s + find(&doc[s..], b">").ok_or("bad AppendedData")?;
            let tag = tokenize(&doc[s..=open_end])?;
            let enc = tag.first().and_then(|t| t.get("encoding").map(|e| e.to_string())).unwrap_or_else(|| "raw".into());
            let us = open_end + 1 + find(&doc[open_end + 1..], b"_").ok_or("AppendedData without '_'")?;
            let end = rfind(doc, b"</AppendedData>").unwrap_or(doc.len());
            let mut data = &doc[us + 1..end.max(us + 1)];
            if enc == "base64" {
                while data.last().is_some_and(|c| c.is_ascii_whitespace()) {
                    data = &data[..data.len() - 1];
                }
            }
            (&doc[..s], data, enc == "base64")
        }
        None => (doc, &doc[0..0], false),
    };
    let tags = tokenize(head)?;
    let root = tags.iter().find(|t| t.name == "VTKFile" && !t.closing).ok_or("not a VTK XML file")?;
    if root.get("type") != Some("UnstructuredGrid") {
        return Err(format!("only UnstructuredGrid VTK XML files are supported, not '{}'", root.get("type").unwrap_or("?")));
    }
    let header = match root.get("header_type").unwrap_or("UInt32") {
        "UInt32" => 4,
        "UInt64" => 8,
        h => return Err(format!("unsupported header_type '{h}'")),
    };
    let compressed = match root.get("compressor") {
        None | Some("") => false,
        Some("vtkZLibDataCompressor") => true,
        Some(c) => return Err(format!("unsupported VTK compressor '{c}' (only zlib is supported)")),
    };
    let mut offsets: Vec<usize> =
        tags.iter().filter(|t| t.name == "DataArray" && t.get("format") == Some("appended")).filter_map(|t| t.get("offset")?.trim().parse().ok()).collect();
    offsets.sort_unstable();
    let ctx = XmlCtx {
        big: root.get("byte_order") == Some("BigEndian"),
        header,
        compressed,
        appended,
        appended_b64: app_b64,
        offsets,
    };
    let mut raw = Raw::default();
    let mut offs: Vec<usize> = vec![0];
    let mut conn: Vec<usize> = vec![];
    let mut types: Vec<i64> = vec![];
    // fields of the pieces, concatenated by name
    let mut pd: Vec<Field> = vec![];
    let mut cd: Vec<Field> = vec![];
    let mut stack: Vec<&str> = vec![];
    let mut piece_points = 0usize;
    let mut piece_conn: Vec<usize> = vec![];
    let mut piece_offs: Vec<usize> = vec![];
    let push_field = |list: &mut Vec<Field>, f: Field| match list.iter_mut().find(|g| g.name == f.name && g.ncomp == f.ncomp) {
        Some(g) => g.data.extend(f.data),
        None => list.push(f),
    };
    for t in &tags {
        if t.closing {
            if t.name == "Piece" {
                // shift this piece's connectivity by the points before it
                let base = conn.len();
                conn.extend(piece_conn.drain(..).map(|v| v + piece_points));
                offs.extend(piece_offs.drain(..).map(|o| o + base));
                piece_points = raw.points.len();
            }
            stack.pop();
            continue;
        }
        if t.name == "DataArray" {
            let parent = stack.last().copied().unwrap_or("");
            let name = t.get("Name").unwrap_or("").to_string();
            let skip = match parent {
                "PointData" => !data,
                "CellData" => !data && !super::is_tag_field(&name),
                _ => false,
            };
            if skip {
                if !t.self_closing {
                    stack.push(t.name);
                }
                continue;
            }
            let (v, int, ncomp) = ctx.array(t, head)?;
            match parent {
                "Points" => raw.points.extend(v.chunks_exact(ncomp.max(1)).map(|x| [x[0], *x.get(1).unwrap_or(&0.0), *x.get(2).unwrap_or(&0.0)])),
                "Cells" => match name.as_str() {
                    "connectivity" => piece_conn = v.iter().map(|&x| x as usize).collect(),
                    "offsets" => piece_offs = v.iter().map(|&x| x as usize).collect(),
                    "types" => types.extend(v.iter().map(|&x| x as i64)),
                    _ => {}
                },
                "PointData" => push_field(&mut pd, Field { name, ncomp, data: v, int }),
                "CellData" => push_field(&mut cd, Field { name, ncomp, data: v, int }),
                _ => {}
            }
        }
        if !t.self_closing {
            stack.push(t.name);
        }
    }
    if raw.points.is_empty() {
        return Err("the VTK file has no points".into());
    }
    raw.point_data = pd;
    raw.cell_data = cd;
    blocks_from_cells(&mut raw, &offs, &conn, &types)?;
    Ok(raw)
}

struct XmlWriter {
    o: Vec<u8>,
    binary: bool,
    compress: bool,
}

impl XmlWriter {
    fn data_array(&mut self, name: &str, ty: &str, ncomp: usize, bytes: &[u8], text: impl FnOnce(&mut Vec<u8>)) {
        let fmt = if self.binary { "binary" } else { "ascii" };
        let nm = if name.is_empty() { String::new() } else { format!(" Name=\"{}\"", xml_escape(name)) };
        let nc = if ncomp != 1 { format!(" NumberOfComponents=\"{ncomp}\"") } else { String::new() };
        self.o.extend_from_slice(format!("<DataArray type=\"{ty}\"{nm}{nc} format=\"{fmt}\">\n").as_bytes());
        if !self.binary {
            text(&mut self.o);
        } else if !self.compress {
            let mut block = (bytes.len() as u64).to_le_bytes().to_vec();
            block.extend_from_slice(bytes);
            b64encode(&block, &mut self.o);
            self.o.push(b'\n');
        } else {
            const BS: usize = 32768;
            let chunks: Vec<&[u8]> = if bytes.is_empty() { vec![] } else { bytes.chunks(BS).collect() };
            let comp: Vec<Vec<u8>> = chunks.iter().map(|c| miniz_oxide::deflate::compress_to_vec_zlib(c, 6)).collect();
            let last = chunks.last().map_or(0, |c| if c.len() == BS { 0 } else { c.len() });
            let mut h: Vec<u8> = vec![];
            for x in [chunks.len(), BS, last] {
                h.extend_from_slice(&(x as u64).to_le_bytes());
            }
            for c in &comp {
                h.extend_from_slice(&(c.len() as u64).to_le_bytes());
            }
            b64encode(&h, &mut self.o);
            b64encode(&comp.concat(), &mut self.o);
            self.o.push(b'\n');
        }
        self.o.extend_from_slice(b"</DataArray>\n");
    }

    fn f64s(&mut self, name: &str, ncomp: usize, v: &[f64]) {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.data_array(name, "Float64", ncomp, &bytes, |o| {
            for (i, x) in v.iter().enumerate() {
                o.extend_from_slice(fmt_f64(*x).as_bytes());
                o.push(if (i + 1) % ncomp.max(1) == 0 { b'\n' } else { b' ' });
            }
        });
    }

    fn ints(&mut self, name: &str, ty: &str, ncomp: usize, v: &[i64]) {
        let bytes: Vec<u8> = match ty {
            "UInt8" => v.iter().map(|&x| x as u8).collect(),
            "Int32" => v.iter().flat_map(|&x| (x as i32).to_le_bytes()).collect(),
            _ => v.iter().flat_map(|&x| x.to_le_bytes()).collect(),
        };
        self.data_array(name, ty, ncomp, &bytes, |o| {
            for (i, x) in v.iter().enumerate() {
                o.extend_from_slice(x.to_string().as_bytes());
                o.push(if (i + 1) % ncomp.max(1) == 0 { b'\n' } else { b' ' });
            }
        });
    }
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

pub fn write_xml(mesh: &Mesh, point_data: &[Field], cell_data: &[Field], binary: bool, compress: bool, tags: bool) -> Result<Vec<u8>, String> {
    let fp = file_points(mesh);
    let nv = fp.len();
    let ne = mesh.nelems();
    let nvc = mesh.geometry().nn;
    let compress = compress && binary;
    let mut w = XmlWriter { o: Vec::with_capacity(48 * (nv + ne)), binary, compress };
    let comp = if compress { " compressor=\"vtkZLibDataCompressor\"" } else { "" };
    w.o.extend_from_slice(
        format!(
            "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\"{comp}>\n<UnstructuredGrid>\n<Piece NumberOfPoints=\"{nv}\" NumberOfCells=\"{ne}\">\n<Points>\n"
        )
        .as_bytes(),
    );
    let pts: Vec<f64> = fp.iter().flatten().copied().collect();
    w.f64s("Points", 3, &pts);
    w.o.extend_from_slice(b"</Points>\n<Cells>\n");
    let conn: Vec<i64> = (0..ne).flat_map(|e| file_cell(mesh, e, false)).map(|v| v as i64).collect();
    w.ints("connectivity", "Int64", nvc, &conn);
    let offs: Vec<i64> = (1..=ne).map(|e| (e * nvc) as i64).collect();
    w.ints("offsets", "Int64", 1, &offs);
    w.ints("types", "UInt8", 1, &vec![mesh_vtk_type(mesh) as i64; ne]);
    w.o.extend_from_slice(b"</Cells>\n");
    let mut cd: Vec<Field> = cell_data.to_vec();
    if tags {
        cd.extend(encode_tags(mesh));
    }
    for (sec, fields, n) in [("PointData", point_data, nv), ("CellData", &cd[..], ne)] {
        if fields.is_empty() {
            continue;
        }
        w.o.extend_from_slice(format!("<{sec}>\n").as_bytes());
        for f in fields {
            if f.data.len() != n * f.ncomp {
                return Err(format!("field '{}' must have {n} rows", f.name));
            }
            if f.int {
                let ty = if f.name.starts_with("skfem:") { "Int32" } else { "Int64" };
                w.ints(&f.name, ty, f.ncomp, &f.data.iter().map(|&x| x as i64).collect::<Vec<_>>());
            } else {
                w.f64s(&f.name, f.ncomp, &f.data);
            }
        }
        w.o.extend_from_slice(format!("</{sec}>\n").as_bytes());
    }
    w.o.extend_from_slice(b"</Piece>\n</UnstructuredGrid>\n</VTKFile>\n");
    Ok(w.o)
}
