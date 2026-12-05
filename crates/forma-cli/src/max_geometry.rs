//! Experimental native conversion for the legacy closed spline + Extrude stack.

use crate::{
    glb_verify,
    max_inspect::{chunks, read_scene, scene_records, utf16, word, Chunk, Class},
};
use forma_core::{
    export::write_scene_glb_bytes_with_options,
    instancing::{GlbSceneOptions, SceneExportNode, Trs},
    math::Vec3,
    PolyMesh, Unit,
};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

struct Scene<'a> {
    records: Vec<Chunk<'a>>,
    classes: &'a [Class],
}

impl Scene<'_> {
    fn guid(&self, record: &Chunk<'_>) -> Option<u64> {
        self.classes.get(usize::from(record.id))?.guid
    }

    fn get(&self, index: u32) -> Result<&Chunk<'_>, String> {
        self.records
            .get(index as usize)
            .ok_or_else(|| format!("Missing MAX object reference {index}"))
    }
}

fn fields<'a>(record: &Chunk<'a>) -> Result<Vec<Chunk<'a>>, String> {
    if !record.is_container {
        return Err("Expected a MAX container record".into());
    }
    chunks(record.payload)
}

fn value<'a>(fields: &[Chunk<'a>], id: u16) -> Option<&'a [u8]> {
    fields
        .iter()
        .find(|field| field.id == id)
        .map(|field| field.payload)
}

fn words(data: &[u8]) -> Result<Vec<u32>, String> {
    if data.len() % 4 != 0 {
        return Err("Invalid MAX word array".into());
    }
    Ok(data
        .chunks_exact(4)
        .map(|item| u32::from_le_bytes([item[0], item[1], item[2], item[3]]))
        .collect())
}

fn references(fields: &[Chunk<'_>]) -> Result<Vec<u32>, String> {
    value(fields, 0x2034).map_or_else(|| Ok(Vec::new()), words)
}

fn node_reference(fields: &[Chunk<'_>], slot: usize) -> Result<Option<u32>, String> {
    let index = if let Some(raw) = value(fields, 0x2035) {
        let keyed = words(raw)?;
        keyed
            .get(1..)
            .unwrap_or_default()
            .chunks_exact(2)
            .find(|pair| pair[0] as usize == slot)
            .map(|pair| pair[1])
    } else {
        references(fields)?.get(slot).copied()
    };
    Ok(index.filter(|index| *index != u32::MAX))
}

fn floats(data: &[u8]) -> Result<Vec<f64>, String> {
    words(data)?
        .into_iter()
        .map(|bits| {
            let number = f32::from_bits(bits);
            number
                .is_finite()
                .then_some(f64::from(number))
                .ok_or_else(|| "Non-finite MAX coordinate".into())
        })
        .collect()
}

fn point(data: &[f64]) -> Result<Vec3, String> {
    match data {
        [x, y, z, ..] => Ok(Vec3::new(*x, *y, *z)),
        _ => Err("Missing MAX vector components".into()),
    }
}

fn quaternion(data: &[f64], invert: bool) -> Result<Trs, String> {
    let [x, y, z, w, ..] = data else {
        return Err("Missing MAX quaternion".into());
    };
    let norm = (x * x + y * y + z * z + w * w).sqrt();
    if norm <= f64::from(f32::EPSILON) {
        return Ok(Trs::IDENTITY);
    }
    let sign = if invert { -1.0 } else { 1.0 };
    Ok(Trs {
        rotation: [sign * x / norm, sign * y / norm, sign * z / norm, w / norm],
        ..Trs::IDENTITY
    })
}

#[derive(Clone, Copy)]
struct Transform {
    translation: Vec3,
    linear: [[f64; 3]; 3],
}

impl Transform {
    const IDENTITY: Self = Self {
        translation: Vec3::new(0.0, 0.0, 0.0),
        linear: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };

    fn apply(self, point: Vec3) -> Vec3 {
        point.mul_mat3(&self.linear) + self.translation
    }

    fn compose(self, child: Self) -> Self {
        let mut linear = [[0.0; 3]; 3];
        for (row, slots) in linear.iter_mut().enumerate() {
            for (column, cell) in slots.iter_mut().enumerate() {
                *cell = (0..3)
                    .map(|axis| self.linear[row][axis] * child.linear[axis][column])
                    .sum();
            }
        }
        Self {
            translation: self.apply(child.translation),
            linear,
        }
    }

    fn scale(values: &[f64]) -> Result<Self, String> {
        let diagonal = point(values)?;
        let mut scale = Self::IDENTITY;
        scale.linear[0][0] = diagonal.x;
        scale.linear[1][1] = diagonal.y;
        scale.linear[2][2] = diagonal.z;
        if values.len() >= 7 {
            let axis = quaternion(&values[3..], false)?;
            let inverse = Trs {
                rotation: [
                    -axis.rotation[0],
                    -axis.rotation[1],
                    -axis.rotation[2],
                    axis.rotation[3],
                ],
                ..axis
            };
            scale = Self::from(inverse).compose(scale).compose(Self::from(axis));
        }
        Ok(scale)
    }
}

impl From<Trs> for Transform {
    fn from(value: Trs) -> Self {
        Self {
            linear: value.linear_mat3(),
            translation: Vec3::new(
                value.translation[0],
                value.translation[1],
                value.translation[2],
            ),
        }
    }
}

fn control_values(
    scene: &Scene<'_>,
    index: u32,
    classes: &[u64],
    tags: &[u16],
) -> Result<Vec<f64>, String> {
    let controller = scene.get(index)?;
    if !scene
        .guid(controller)
        .is_some_and(|guid| classes.contains(&guid))
    {
        return Err(format!(
            "Unsupported MAX transform controller at record {index}"
        ));
    }
    let fields = fields(controller)?;
    let data = tags
        .iter()
        .find_map(|tag| value(&fields, *tag))
        .ok_or("Missing saved transform value")?;
    floats(data)
}

fn node_transform(scene: &Scene<'_>, parts: &[Chunk<'_>]) -> Result<Transform, String> {
    let Some(prs) = node_reference(parts, 0)? else {
        return Ok(Transform::IDENTITY);
    };
    let prs = scene.get(prs)?;
    if scene.guid(prs) != Some(0x2005) {
        return Err("Unsupported MAX position/rotation/scale controller".into());
    }
    let refs = references(&fields(prs)?)?;
    let [position, rotation, scale, ..] = refs.as_slice() else {
        return Err("Incomplete MAX PRS references".into());
    };
    let mut placement = Transform::from(quaternion(
        &control_values(scene, *rotation, &[0x442313], &[0x2504])?,
        true,
    )?);
    placement.translation = point(&control_values(
        scene,
        *position,
        &[0x2008, 0x442312],
        &[0x2503],
    )?)?;
    Ok(placement.compose(Transform::scale(&control_values(
        scene,
        *scale,
        &[0x2010, 0x442315, 0x2004],
        &[0x2505, 0x2501],
    )?)?))
}

fn pivot(parts: &[Chunk<'_>]) -> Result<Transform, String> {
    let mut matrix = Transform::IDENTITY;
    if let Some(data) = value(parts, 0x096b) {
        matrix = Transform::from(quaternion(&floats(data)?, true)?);
    }
    if let Some(data) = value(parts, 0x096a) {
        matrix.translation = point(&floats(data)?)?;
    }
    if let Some(data) = value(parts, 0x096c) {
        matrix = matrix.compose(Transform::scale(&floats(data)?)?);
    }
    Ok(matrix)
}

fn parent_chain(scene: &Scene<'_>, node: &[Chunk<'_>]) -> Result<Vec<(String, Transform)>, String> {
    let mut ids = Vec::new();
    let mut parent = value(node, 0x0960).and_then(word);
    let mut chain = Vec::new();
    while let Some(index) = parent {
        if ids.contains(&index) || ids.len() >= 64 {
            return Err("Cyclic or deeply nested MAX parents".into());
        }
        ids.push(index);
        let parts = fields(scene.get(index)?)?;
        if let Some(name) = value(&parts, 0x0962) {
            chain.push((utf16(name)?, node_transform(scene, &parts)?));
        }
        parent = value(&parts, 0x0960).and_then(word);
    }
    chain.reverse();
    Ok(chain)
}

#[derive(Clone, Copy)]
struct Knot {
    point: Vec3,
    incoming: Vec3,
    outgoing: Vec3,
    linear: bool,
}

fn profile(record: &Chunk<'_>) -> Result<Vec<Knot>, String> {
    let mut queue = vec![(record.payload, 0)];
    let mut found = None;
    while let Some((payload, depth)) = queue.pop() {
        if depth >= 32 {
            return Err("Deeply nested MAX spline".into());
        }
        let parts = chunks(payload)?;
        if let Some(data) = value(&parts, 0x290a) {
            let count = value(&parts, 0x2900)
                .and_then(word)
                .ok_or("Missing knot count")? as usize;
            if found.is_some()
                || value(&parts, 0x290d).and_then(word) != Some(1)
                || count < 3
                || count.checked_mul(52) != Some(data.len())
            {
                return Err("Expected exactly one closed legacy spline profile".into());
            }
            let mut knots = Vec::with_capacity(count);
            for row in data.chunks_exact(52) {
                let ty = word(row).ok_or("Missing knot type")?;
                let line = word(&row[4..]).ok_or("Missing segment type")?;
                if ty > 3 || line > 1 {
                    return Err("Unknown MAX spline knot or segment type".into());
                }
                let xyz = floats(&row[12..48])?;
                knots.push(Knot {
                    point: point(&xyz)?,
                    incoming: point(&xyz[3..])?,
                    outgoing: point(&xyz[6..])?,
                    linear: line == 1,
                });
            }
            found = Some(knots);
        } else {
            queue.extend(
                parts
                    .iter()
                    .filter(|part| part.is_container)
                    .map(|part| (part.payload, depth + 1)),
            );
        }
    }
    found.ok_or_else(|| "No readable legacy spline profile".into())
}

fn sampled(knots: &[Knot]) -> Vec<Vec3> {
    let mut contour = Vec::new();
    for index in 0..knots.len() {
        let a = knots[index];
        let b = knots[(index + 1) % knots.len()];
        let delta = b.point - a.point;
        let right = a.outgoing - a.point;
        let left = b.incoming - a.point;
        let tolerance = (delta.len_sq() * 1e-10).max(1e-10);
        let flat = delta.cross(right).len_sq() <= tolerance
            && delta.cross(left).len_sq() <= tolerance
            && delta.dot(right) >= 0.0
            && delta.dot(right) <= delta.dot(left)
            && delta.dot(left) <= delta.len_sq();
        if a.linear || flat {
            contour.push(a.point);
        } else {
            for step in 0..12 {
                let t = f64::from(step) / 12.0;
                let s = 1.0 - t;
                contour.push(
                    a.point * (s * s * s)
                        + a.outgoing * (3.0 * s * s * t)
                        + b.incoming * (3.0 * s * t * t)
                        + b.point * (t * t * t),
                );
            }
        }
    }
    contour.dedup_by(|left, right| (*left - *right).len_sq() <= 1e-16);
    if contour.len() > 1 && (contour[0] - contour[contour.len() - 1]).len_sq() <= 1e-16 {
        contour.pop();
    }
    contour
}

struct Extrude {
    amount: f64,
    segments: usize,
    cap_start: bool,
    cap_end: bool,
    uv: bool,
}

fn extrusion(scene: &Scene<'_>, modifier: &Chunk<'_>) -> Result<Extrude, String> {
    let refs = references(&fields(modifier)?)?;
    let params = scene.get(*refs.first().ok_or("Extrude parameter reference missing")?)?;
    let mut slots = [None; 10];
    for child in fields(params)?
        .iter()
        .filter(|child| child.id == 2 && child.is_container)
    {
        let parts = fields(child)?;
        if let Some(slot) = value(&parts, 3)
            .and_then(word)
            .and_then(|n| slots.get_mut(n as usize))
        {
            *slot = value(&parts, 0x0100)
                .or_else(|| value(&parts, 0x0101))
                .and_then(word);
        }
    }
    let amount = slots[0]
        .map(f32::from_bits)
        .filter(|n| n.is_finite() && n.abs() > 1e-8)
        .ok_or("Unsupported Extrude amount")?;
    let segments = slots[1]
        .filter(|n| (1..=256).contains(n))
        .ok_or("Unsupported Extrude segment count")?;
    if slots[4] != Some(0) || slots[5] != Some(1) || slots[8].unwrap_or(0) != 0 {
        return Err("Unsupported Extrude cap mode, output mode or shape material IDs".into());
    }
    Ok(Extrude {
        amount: f64::from(amount),
        segments: segments as usize,
        cap_start: slots[2] == Some(1),
        cap_end: slots[3] == Some(1),
        uv: slots[6] == Some(1),
    })
}

fn mesh_for_profile(mut contour: Vec<Vec3>, settings: &Extrude) -> Result<PolyMesh, String> {
    let count = contour.len();
    if !(3..=20_000).contains(&count) || count.saturating_mul(settings.segments) > 500_000 {
        return Err("MAX spline is degenerate or exceeds the prototype mesh budget".into());
    }
    let signed: f64 = (0..count)
        .map(|i| {
            let a = contour[i];
            let b = contour[(i + 1) % count];
            a.x * b.y - a.y * b.x
        })
        .sum();
    if signed.abs() <= 1e-12 {
        return Err("MAX profile has no area".into());
    }
    if signed < 0.0 {
        contour.reverse();
    }
    let mut mesh = PolyMesh::new();
    let mut perimeter = vec![0.0];
    for i in 0..count {
        perimeter.push(perimeter[i] + (contour[i] - contour[(i + 1) % count]).len());
    }
    let add = |mesh: &mut PolyMesh, mut indices: Vec<usize>, mut uv: Vec<[f32; 2]>| {
        if settings.amount < 0.0 {
            indices.reverse();
            uv.reverse();
        }
        let face = mesh.add_face(indices, 0, None);
        if settings.uv {
            mesh.faces[face].uvs = uv;
        }
    };
    for ring in 0..=settings.segments {
        for corner in &contour {
            mesh.add_vert(
                *corner
                    + Vec3::new(
                        0.0,
                        0.0,
                        settings.amount * ring as f64 / settings.segments as f64,
                    ),
            );
        }
    }
    for ring in 0..settings.segments {
        let base = ring * count;
        let top = base + count;
        for side in 0..count {
            let next = (side + 1) % count;
            let u0 = (perimeter[side] / perimeter[count]) as f32;
            let u1 = (perimeter[side + 1] / perimeter[count]) as f32;
            let v0 = ring as f32 / settings.segments as f32;
            let v1 = (ring + 1) as f32 / settings.segments as f32;
            add(
                &mut mesh,
                vec![base + side, base + next, top + next, top + side],
                vec![[u0, v0], [u1, v0], [u1, v1], [u0, v1]],
            );
        }
    }
    if settings.cap_start || settings.cap_end {
        let points: Vec<_> = contour
            .iter()
            .flat_map(|point| [point.x, point.y])
            .collect();
        let triangles = earcutr::earcut(&points, &[], 2)
            .map_err(|err| format!("Cannot triangulate MAX cap: {err:?}"))?;
        if triangles.len() != (count - 2) * 3 {
            return Err("MAX cap has intersecting or degenerate edges".into());
        }
        let min_x = contour.iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
        let min_y = contour.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
        let width = contour
            .iter()
            .map(|p| p.x)
            .fold(f64::NEG_INFINITY, f64::max)
            - min_x;
        let height = contour
            .iter()
            .map(|p| p.y)
            .fold(f64::NEG_INFINITY, f64::max)
            - min_y;
        for (enabled, layer, reverse) in [
            (settings.cap_start, 0, true),
            (settings.cap_end, settings.segments, false),
        ] {
            if !enabled {
                continue;
            }
            for tri in triangles.chunks_exact(3) {
                let [a, b, c] = [contour[tri[0]], contour[tri[1]], contour[tri[2]]];
                let mut tri = tri.to_vec();
                if ((b - a).cross(c - a).z > 0.0) == reverse {
                    tri.reverse();
                }
                let uv = tri
                    .iter()
                    .map(|i| {
                        [
                            ((contour[*i].x - min_x) / width) as f32,
                            ((contour[*i].y - min_y) / height) as f32,
                        ]
                    })
                    .collect();
                add(
                    &mut mesh,
                    tri.iter().map(|i| layer * count + i).collect(),
                    uv,
                );
            }
        }
    }
    Ok(mesh)
}

struct Part {
    name: String,
    group: String,
    mesh: Arc<PolyMesh>,
}

fn convert_node(scene: &Scene<'_>, node: &[Chunk<'_>], object: &Chunk<'_>) -> Result<Part, String> {
    if !matches!(scene.guid(object), Some(0x2032 | 0x2033)) && !matches!(object.id, 0x2032 | 0x2033)
    {
        return Err("Object does not have a supported Extrude stack".into());
    }
    let refs = references(&fields(object)?)?;
    let (base, stack) = refs.split_last().ok_or("Missing MAX modifier stack")?;
    let (modifier, upper) = stack.split_last().ok_or("Missing Extrude modifier")?;
    let modifier = scene.get(*modifier)?;
    if scene.guid(modifier) != Some(0xa0)
        || upper.iter().any(|index| {
            scene.get(*index).ok().and_then(|record| scene.guid(record)) != Some(0xf72b1)
        })
    {
        return Err("Only Extrude followed by optional UVW Map is supported".into());
    }
    let base = scene.get(*base)?;
    if !matches!(scene.guid(base), Some(0x1040 | 0x000a)) {
        return Err("Expected an editable Line or SplineShape beneath Extrude".into());
    }
    let name = utf16(value(node, 0x0962).ok_or("MAX mesh node has no name")?)?;
    let chain = parent_chain(scene, node)?;
    let world = chain
        .iter()
        .fold(Transform::IDENTITY, |parent, (_, matrix)| {
            parent.compose(*matrix)
        });
    let placement = world
        .compose(node_transform(scene, node)?)
        .compose(pivot(node)?);
    let mut mesh = mesh_for_profile(sampled(&profile(base)?), &extrusion(scene, modifier)?)?;
    let [a, b, c] = placement.linear;
    let [a, b, c] = [
        Vec3::new(a[0], a[1], a[2]),
        Vec3::new(b[0], b[1], b[2]),
        Vec3::new(c[0], c[1], c[2]),
    ];
    let determinant = a.dot(b.cross(c));
    if !determinant.is_finite() || determinant.abs() < 1e-15 {
        return Err("Invalid or singular MAX object placement".into());
    }
    for vertex in &mut mesh.verts {
        *vertex = placement.apply(*vertex);
    }
    if determinant < 0.0 {
        for face in &mut mesh.faces {
            face.verts.reverse();
            face.uvs.reverse();
        }
    }
    let group = chain
        .iter()
        .map(|(name, _)| name.as_str())
        .collect::<Vec<_>>()
        .join("/");
    if !upper.is_empty() {
        eprintln!("WARNING: {name}: UVW Map skipped; only Extrude UVs were generated");
    }
    if node_reference(node, 3)?.is_some() {
        eprintln!("WARNING: {name}: source material was not imported");
    }
    Ok(Part {
        name,
        group,
        mesh: Arc::new(mesh),
    })
}

pub fn run(path: &Path, output: &Path, unit: Unit) -> Result<(), String> {
    if !output
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("glb"))
    {
        return Err("Output must use the .glb extension".into());
    }
    let mut archive = cfb::open(path).map_err(|err| err.to_string())?;
    let source = read_scene(&mut archive)?;
    let scene = Scene {
        records: scene_records(&source.data, source.scene_stream)?,
        classes: &source.classes,
    };
    let mut parts = Vec::new();
    for record in &scene.records {
        if scene
            .classes
            .get(usize::from(record.id))
            .and_then(|class| class.super_id)
            != Some(1)
        {
            continue;
        }
        let nodes = fields(record)?;
        let Some(index) = node_reference(&nodes, 1)? else {
            continue;
        };
        let object = scene.get(index)?;
        let guid = scene.guid(object);
        if matches!(guid, Some(0x876234 | 0x1011 | 0x0002)) {
            continue;
        }
        match convert_node(&scene, &nodes, object) {
            Ok(part) => parts.push(part),
            Err(err) => {
                let name = value(&nodes, 0x0962)
                    .map(utf16)
                    .transpose()?
                    .unwrap_or_default();
                eprintln!("WARNING: skipped object {name:?}: {err}");
            }
        }
    }
    if parts.is_empty() {
        return Err("No supported MAX geometry was converted".into());
    }
    let nodes: Vec<_> = parts
        .iter()
        .map(|part| SceneExportNode {
            name: &part.name,
            group: (!part.group.is_empty()).then_some(part.group.as_str()),
            mesh: &part.mesh,
            trs: Trs::IDENTITY,
        })
        .collect();
    let bytes = write_scene_glb_bytes_with_options(
        &nodes,
        unit,
        GlbSceneOptions {
            yup: true,
            ..Default::default()
        },
    )?;
    glb_verify::inspect(&bytes)?;
    let mut writer = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)
        .map_err(|err| err.to_string())?;
    if let Err(err) = writer.write_all(&bytes).and_then(|()| writer.flush()) {
        drop(writer);
        let _ = std::fs::remove_file(output);
        return Err(err.to_string());
    }
    println!(
        "Exported {} MAX mesh nodes to {}",
        parts.len(),
        output.display()
    );
    Ok(())
}

pub fn command(args: &[String]) -> Result<(), String> {
    const USAGE: &str = "forma convert-max <file.max> --out <file.glb> --unit <m|cm|mm|um|in|ft>";
    if args == ["--help"] || args == ["-h"] {
        println!("Usage: {USAGE}");
        return Ok(());
    }
    let [source, out_flag, output, unit_flag, unit] = args else {
        return Err(format!("Usage: {USAGE}"));
    };
    if out_flag != "--out" || unit_flag != "--unit" {
        return Err(format!("Usage: {USAGE}"));
    }
    let unit = Unit::parse(unit)?;
    run(Path::new(source), Path::new(output), unit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extrudes_a_concave_outline_with_caps_and_uvs() {
        let points = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(2.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(1.0, 2.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        ];
        for amount in [-2.0, 2.0] {
            let mesh = mesh_for_profile(
                points.clone(),
                &Extrude {
                    amount,
                    segments: 2,
                    cap_start: true,
                    cap_end: true,
                    uv: true,
                },
            )
            .unwrap();
            assert_eq!(mesh.verts.len(), 18);
            assert_eq!(mesh.faces.len(), 20);
            assert!(mesh
                .faces
                .iter()
                .all(|face| face.uvs.len() == face.verts.len()));
            let glb = forma_core::export::write_glb_bytes(&mesh, true).unwrap();
            assert!(glb_verify::inspect(&glb).is_ok());
        }
    }
}
