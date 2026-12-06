//! Native conversion for supported MAX mesh records and legacy Extrude stacks.

use crate::{
    glb_verify,
    max_inspect::{Chunk, Class, chunks, read_scene, scene_records, utf16, word},
};
use forma_core::{
    PolyMesh, Unit,
    export::write_scene_glb_bytes_with_options_cleanup,
    instancing::{GlbSceneOptions, SceneExportNode, Trs},
    math::Vec3,
};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

struct Scene<'a> {
    records: Vec<Chunk<'a>>,
    classes: &'a [Class],
}

impl<'a> Scene<'a> {
    fn guid(&self, record: &Chunk<'_>) -> Option<u64> {
        self.classes.get(usize::from(record.id))?.guid
    }

    fn class_name(&self, record: &Chunk<'_>) -> &str {
        self.classes
            .get(usize::from(record.id))
            .map_or("unknown class", |class| class.name.as_str())
    }

    fn get(&self, index: u32) -> Result<&Chunk<'a>, String> {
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

    fn inverse(self) -> Result<Self, String> {
        let [a, b, c] = self.linear.map(|[x, y, z]| Vec3::new(x, y, z));
        let cofactors = [b.cross(c), c.cross(a), a.cross(b)];
        let determinant = a.dot(cofactors[0]);
        if !determinant.is_finite() || determinant.abs() < 1e-15 {
            return Err("Singular MAX transform".into());
        }
        let [a, b, c] = cofactors.map(|v| v / determinant);
        let mut inverse = Self {
            linear: [[a.x, b.x, c.x], [a.y, b.y, c.y], [a.z, b.z, c.z]],
            ..Self::IDENTITY
        };
        inverse.translation = -inverse.apply(self.translation);
        Ok(inverse)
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
    prs_transform(scene, prs)
}

fn xyz_values(scene: &Scene<'_>, parts: &[Chunk<'_>]) -> Result<[f64; 3], String> {
    let refs = references(parts)?;
    let [x, y, z, ..] = refs.as_slice() else {
        return Err("Incomplete MAX XYZ controller".into());
    };
    let component = |index: u32| -> Result<f64, String> {
        let controller = scene.get(index)?;
        if scene.guid(controller) != Some(0x2007) {
            return Err("Unsupported MAX XYZ component controller".into());
        }
        let parts = fields(controller)?;
        let cached = if let Some(data) = value(&parts, 0x2501) {
            data
        } else {
            let nested = value(&parts, 0x7127).ok_or("Missing MAX float value")?;
            value(&chunks(nested)?, 0x2501).ok_or("Missing nested MAX float value")?
        };
        floats(cached)?
            .first()
            .copied()
            .ok_or_else(|| "Missing MAX float value".into())
    };
    Ok([component(*x)?, component(*y)?, component(*z)?])
}

fn euler_rotation(scene: &Scene<'_>, parts: &[Chunk<'_>]) -> Result<Transform, String> {
    const ORDERS: [[usize; 3]; 9] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 2, 0],
        [1, 0, 2],
        [2, 0, 1],
        [2, 1, 0],
        [0, 1, 0],
        [1, 2, 1],
        [2, 0, 2],
    ];
    let order = value(parts, 0x1003).and_then(word).unwrap_or(0) as usize;
    let axes = ORDERS.get(order).ok_or("Unsupported MAX Euler order")?;
    let mut rotation = Transform::IDENTITY;
    for (&axis, angle) in axes.iter().zip(xyz_values(scene, parts)?) {
        let mut next = [0.0; 4];
        next[axis] = (angle * 0.5).sin();
        next[3] = (angle * 0.5).cos();
        rotation = Transform::from(Trs {
            rotation: next,
            ..Trs::IDENTITY
        })
        .compose(rotation);
    }
    Ok(rotation)
}

fn prs_transform(scene: &Scene<'_>, index: u32) -> Result<Transform, String> {
    let prs = scene.get(index)?;
    if scene.guid(prs) != Some(0x2005) {
        return Err("Unsupported MAX position/rotation/scale controller".into());
    }
    let refs = references(&fields(prs)?)?;
    let [position, rotation, scale, ..] = refs.as_slice() else {
        return Err("Incomplete MAX PRS references".into());
    };
    let mut placement = if scene.guid(scene.get(*rotation)?) == Some(0x2012) {
        euler_rotation(scene, &fields(scene.get(*rotation)?)?)?
    } else {
        Transform::from(quaternion(
            &control_values(scene, *rotation, &[0x442313], &[0x2504])?,
            true,
        )?)
    };
    placement.translation = if scene.guid(scene.get(*position)?) == Some(0xffee238a118f7e02) {
        point(&xyz_values(scene, &fields(scene.get(*position)?)?)?)?
    } else {
        point(&control_values(
            scene,
            *position,
            &[0x2008, 0x442312],
            &[0x2503],
        )?)?
    };
    let scale_values = if scene.guid(scene.get(*scale)?) == Some(0xfeee238b118f7c01) {
        xyz_values(scene, &fields(scene.get(*scale)?)?)?.to_vec()
    } else {
        control_values(
            scene,
            *scale,
            &[0x2010, 0x442315, 0x2004],
            &[0x2505, 0x2501],
        )?
    };
    Ok(placement.compose(Transform::scale(&scale_values)?))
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

fn profiles(payload: &[u8]) -> Result<Vec<Vec<Knot>>, String> {
    spline_profiles(payload, true)
}

struct SplineContour {
    knots: Vec<Knot>,
    closed: bool,
}

fn spline_profiles(payload: &[u8], closed: bool) -> Result<Vec<Vec<Knot>>, String> {
    spline_contours(payload)?
        .into_iter()
        .map(|contour| {
            if contour.closed != closed {
                return Err(if closed {
                    "Unsupported open MAX spline for this modifier".into()
                } else {
                    "Unsupported closed MAX Loft path".into()
                });
            }
            Ok(contour.knots)
        })
        .collect()
}

fn spline_contours(payload: &[u8]) -> Result<Vec<SplineContour>, String> {
    let mut queue = vec![(payload, 0)];
    let mut found = Vec::new();
    let mut total_knots = 0;
    while let Some((payload, depth)) = queue.pop() {
        if depth >= 32 {
            return Err("Deeply nested MAX spline".into());
        }
        let parts = chunks(payload)?;
        let packed = value(&parts, 0x290a);
        let separate = value(&parts, 0x2908).zip(value(&parts, 0x290c));
        if packed.is_some() || separate.is_some() {
            let count = value(&parts, 0x2900)
                .and_then(word)
                .ok_or("Missing knot count")? as usize;
            let closed = match value(&parts, 0x290d) {
                Some([0, 0, 0, 0]) => false,
                Some([1, 0, 0, 0]) => true,
                _ => return Err("Invalid MAX spline closure flag".into()),
            };
            // A closed Bézier with two knots can enclose an area: each of
            // its two arcs has independent handles. Validate after sampling.
            if !(2..=20_000).contains(&count) {
                return Err("Invalid MAX spline knot count".into());
            }
            total_knots += count;
            if total_knots > 20_000 {
                return Err("MAX shape exceeds the knot budget".into());
            }
            let mut knots = Vec::with_capacity(count);
            let mut push_knot = |metadata: &[u8], coords: &[u8]| -> Result<(), String> {
                let ty = word(metadata).ok_or("Missing knot type")?;
                let line = word(&metadata[4..]).ok_or("Missing segment type")?;
                if ty > 3 || line > 1 {
                    return Err("Unknown MAX spline knot or segment type".into());
                }
                let xyz = floats(coords)?;
                knots.push(Knot {
                    point: point(&xyz)?,
                    incoming: point(&xyz[3..])?,
                    outgoing: point(&xyz[6..])?,
                    linear: line == 1,
                });
                Ok(())
            };
            match (packed, separate) {
                (Some(data), _) if data.len() == count * 52 => {
                    for row in data.chunks_exact(52) {
                        push_knot(&row[..12], &row[12..48])?;
                    }
                }
                (None, Some((metadata, coords)))
                    if metadata.len() == count * 12 && coords.len() == count * 36 =>
                {
                    for (kind, xyz) in metadata.chunks_exact(12).zip(coords.chunks_exact(36)) {
                        push_knot(kind, xyz)?;
                    }
                }
                _ => return Err("Unsupported MAX spline knot layout".into()),
            }
            found.push(SplineContour { knots, closed });
        } else {
            queue.extend(
                parts
                    .iter()
                    .filter(|part| part.is_container)
                    .map(|part| (part.payload, depth + 1)),
            );
        }
    }
    if found.is_empty() {
        Err("No readable legacy spline profile".into())
    } else {
        found.reverse();
        Ok(found)
    }
}

fn edited_spline_cache<'a>(application: &Chunk<'a>) -> Result<&'a [u8], String> {
    let app = fields(application)?;
    let local = chunks(value(&app, 0x2512).ok_or("Missing Edit Spline local data")?)?;
    let shape = chunks(value(&local, 0x1000).ok_or("Missing Edit Spline shape context")?)?;
    // This is the saved output shape. The adjacent 0x1030 stores edit-local
    // data and may describe a different number of vertices.
    value(&shape, 0x1040).ok_or_else(|| "Missing Edit Spline output cache".into())
}

fn monotone_collinear_segment(delta: Vec3, right: Vec3, left: Vec3) -> bool {
    let length_squared = delta.len_sq();
    if length_squared == 0.0 {
        return right == Vec3::ZERO && left == Vec3::ZERO;
    }
    let tolerance = (length_squared * 1e-10).max(1e-10);
    if delta.cross(right).len_sq() > tolerance || delta.cross(left).len_sq() > tolerance {
        return false;
    }
    let first = delta.dot(right) / length_squared;
    let second = delta.dot(left) / length_squared;
    // The derivative (divided by three) is a quadratic Bézier with these
    // three control values. Crossed handles do not alone imply backtracking.
    let middle = second - first;
    let end = 1.0 - second;
    if first < 0.0 || end < 0.0 {
        return false;
    }
    if middle >= 0.0 {
        return true;
    }
    // With nonnegative endpoints and a negative control value, the minimum
    // lies inside (0, 1). At that parameter evaluate the derivative stably.
    let t = (first - middle) / (first - 2.0 * middle + end);
    let one_minus_t = 1.0 - t;
    first * one_minus_t * one_minus_t + 2.0 * middle * t * one_minus_t + end * t * t >= 0.0
}

fn sampled(knots: &[Knot]) -> Vec<Vec3> {
    sample_spline(knots, true)
}

fn sample_spline(knots: &[Knot], closed: bool) -> Vec<Vec3> {
    sample_spline_steps(knots, closed, 12)
}

fn sample_spline_steps(knots: &[Knot], closed: bool, subdivisions: u32) -> Vec<Vec3> {
    let mut contour = Vec::new();
    for index in 0..knots.len() - usize::from(!closed) {
        let a = knots[index];
        let b = knots[(index + 1) % knots.len()];
        let delta = b.point - a.point;
        let right = a.outgoing - a.point;
        let left = b.incoming - a.point;
        if a.linear || monotone_collinear_segment(delta, right, left) {
            contour.push(a.point);
        } else {
            for step in 0..subdivisions {
                let t = f64::from(step) / f64::from(subdivisions);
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
    if !closed {
        contour.push(knots[knots.len() - 1].point);
    }
    contour.dedup_by(|left, right| (*left - *right).len_sq() <= 1e-16);
    if closed && contour.len() > 1 && (contour[0] - contour[contour.len() - 1]).len_sq() <= 1e-16 {
        contour.pop();
    }
    contour
}

fn procedural_profile(
    scene: &Scene<'_>,
    record: &Chunk<'_>,
    kind: u64,
    circle_samples: u32,
) -> Result<Vec<Vec3>, String> {
    if kind == NGON {
        return ngon_profile(scene, record);
    }
    let parts = fields(record)?;
    let params = scene.get(node_reference(&parts, 1)?.ok_or("Missing MAX shape parameters")?)?;
    if scene.guid(params) != Some(8) {
        return Err("Unsupported MAX shape parameter block".into());
    }
    let slots = inline_parameters::<3>(params)?;
    let dimension = |index: usize| {
        slots[index]
            .map(|bits| f64::from(f32::from_bits(bits)))
            .filter(|size| size.is_finite())
            .ok_or("Missing or animated MAX shape dimension")
    };
    let length = dimension(0)?;
    if length <= 0.0 {
        return Err("Non-positive MAX shape dimension".into());
    }
    if kind == 0x1999 {
        let points = (0..circle_samples).map(|index| {
            let angle = f64::from(index) * std::f64::consts::TAU / f64::from(circle_samples);
            Vec3::new(angle.cos() * length, angle.sin() * length, 0.0)
        });
        return Ok(points.collect());
    }
    let [x, y] = [dimension(1)? / 2.0, length / 2.0];
    if x <= 0.0 {
        return Err("Non-positive MAX rectangle width".into());
    }
    let radius = dimension(2)?.clamp(0.0, x.min(y));
    let corners = [(x, y), (-x, y), (-x, -y), (x, -y)];
    if radius == 0.0 {
        return Ok(corners.map(|(x, y)| Vec3::new(x, y, 0.0)).to_vec());
    }
    let mut outline = Vec::new();
    for (corner, (x, y)) in corners.into_iter().enumerate() {
        let center = Vec3::new(x - x.signum() * radius, y - y.signum() * radius, 0.0);
        for step in 0..=12 {
            let angle = (corner as f64 + f64::from(step) / 12.0) * std::f64::consts::FRAC_PI_2;
            let point = center + Vec3::new(angle.cos(), angle.sin(), 0.0) * radius;
            if outline
                .last()
                .is_none_or(|last: &Vec3| (*last - point).len_sq() > 1e-16)
            {
                outline.push(point);
            }
        }
    }
    if (outline[0] - outline[outline.len() - 1]).len_sq() <= 1e-16 {
        outline.pop();
    }
    Ok(outline)
}

/// Reads the known static five-parameter NGon layout. The scribe flag
/// selects a radius measured to the corners.
fn ngon_parameters(params: &Chunk<'_>) -> Result<(f64, u32), String> {
    let parameters = fields(params)?;
    let [count, version, slots @ ..] = parameters.as_slice() else {
        return Err("Incomplete MAX NGon parameter block".into());
    };
    if count.id != 0x0001
        || count.is_container
        || count.payload != 5u32.to_le_bytes()
        || version.id != 0x0005
        || version.is_container
        || version.payload != 2u16.to_le_bytes()
        || slots.len() != 5
    {
        return Err("Unsupported MAX NGon parameter block layout".into());
    }

    let mut values = [0; 5];
    for (index, (slot, output)) in slots.iter().zip(&mut values).enumerate() {
        if slot.id != 0x0002 {
            return Err("Unsupported MAX NGon parameter record".into());
        }
        let parts = fields(slot)?;
        let (key, scalar) = match (index, parts.as_slice()) {
            (0 | 1 | 3, [key, marker, scalar])
                if marker.id == 0x0004 && !marker.is_container && marker.payload.is_empty() =>
            {
                (key, scalar)
            }
            (2 | 4, [key, scalar]) => (key, scalar),
            _ => return Err("Unsupported or animated MAX NGon parameter slot".into()),
        };
        let scalar_id = if matches!(index, 0 | 3) { 0x0100 } else { 0x0101 };
        if key.id != 0x0003
            || key.is_container
            || key.payload != (index as u32).to_le_bytes()
            || scalar.id != scalar_id
            || scalar.is_container
            || scalar.payload.len() != 4
        {
            return Err("Unsupported MAX NGon parameter layout".into());
        }
        *output = word(scalar.payload).ok_or("Incomplete MAX NGon parameter value")?;
    }

    let [radius, sides, circular, corner_radius, scribe] = values;
    let radius = f32::from_bits(radius);
    if !radius.is_finite() || radius <= 0.0 || !(3..=100).contains(&sides) {
        return Err("Unsupported MAX NGon radius or side count".into());
    }
    if circular != 0 || f32::from_bits(corner_radius) != 0.0 || scribe != 1 {
        return Err("Unsupported circular, rounded or circumscribed MAX NGon".into());
    }
    Ok((f64::from(radius), sides))
}

/// Reconstructs the legacy sharp NGon as a centered CCW regular polygon whose
/// first corner lies on +X. The saved modifier bounds are validated separately
/// so only known inscribed geometry is accepted.
fn ngon_profile(scene: &Scene<'_>, record: &Chunk<'_>) -> Result<Vec<Vec3>, String> {
    let parts = fields(record)?;
    let params = scene.get(node_reference(&parts, 1)?.ok_or("Missing MAX NGon parameters")?)?;
    if scene.guid(params) != Some(8) {
        return Err("Unsupported MAX NGon parameter block".into());
    }
    let (radius, sides) = ngon_parameters(params)?;
    Ok((0..sides)
        .map(|index| {
            let angle = std::f64::consts::TAU * f64::from(index) / f64::from(sides);
            Vec3::new(radius * angle.cos(), radius * angle.sin(), 0.0)
        })
        .collect())
}

#[derive(Clone, Copy)]
struct Extrude {
    amount: f64,
    segments: usize,
    cap_start: bool,
    cap_end: bool,
    uv: bool,
}

fn inline_parameters<const N: usize>(params: &Chunk<'_>) -> Result<[Option<u32>; N], String> {
    let mut slots = [None; N];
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
    Ok(slots)
}

fn extrusion(scene: &Scene<'_>, modifier: &Chunk<'_>) -> Result<Extrude, String> {
    let refs = references(&fields(modifier)?)?;
    let params = scene.get(*refs.first().ok_or("Extrude parameter reference missing")?)?;
    let slots = inline_parameters::<10>(params)?;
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

fn loop_edges(points: &[Vec3]) -> impl Iterator<Item = (Vec3, Vec3)> + '_ {
    points
        .iter()
        .copied()
        .zip(points.iter().copied().cycle().skip(1))
}

fn inside_loop(point: Vec3, outline: &[Vec3]) -> bool {
    let mut inside = false;
    for (a, b) in loop_edges(outline) {
        if (a.y > point.y) != (b.y > point.y)
            && point.x < a.x + (b.x - a.x) * (point.y - a.y) / (b.y - a.y)
        {
            inside = !inside;
        }
    }
    inside
}

fn edges_meet(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> bool {
    if a.x.max(b.x) < c.x.min(d.x)
        || c.x.max(d.x) < a.x.min(b.x)
        || a.y.max(b.y) < c.y.min(d.y)
        || c.y.max(d.y) < a.y.min(b.y)
    {
        return false;
    }
    let side = |a: Vec3, b: Vec3, p: Vec3| (b - a).cross(p - a).z;
    side(a, b, c) * side(a, b, d) <= 0.0 && side(c, d, a) * side(c, d, b) <= 0.0
}

struct ProfileLayout {
    areas: Vec<f64>,
    parents: Vec<Option<usize>>,
    is_hole: Vec<bool>,
}

fn classify_profiles(loops: &[Vec<Vec3>]) -> Result<ProfileLayout, String> {
    let areas: Vec<f64> = loops
        .iter()
        .map(|outline| {
            let origin = outline[0];
            loop_edges(outline)
                .map(|(a, b)| (a - origin).cross(b - origin).z)
                .sum()
        })
        .collect();
    if areas.iter().any(|area| area.abs() <= 1e-12) {
        return Err("MAX profile has no area".into());
    }
    let mut parents = vec![None; loops.len()];
    let mut checks = 0;
    for (i, outline) in loops.iter().enumerate() {
        for (j, other) in loops[..i].iter().enumerate() {
            checks += outline.len() * other.len();
            if checks > 4_000_000 {
                return Err("MAX spline overlap checks exceed the mesh budget".into());
            }
            if loop_edges(outline)
                .any(|(a, b)| loop_edges(other).any(|(c, d)| edges_meet(a, b, c, d)))
            {
                return Err("MAX spline outlines intersect or touch".into());
            }
            let (inner, outer) = if areas[i].abs() < areas[j].abs() {
                (i, j)
            } else {
                (j, i)
            };
            if inside_loop(loops[inner][0], &loops[outer])
                && parents[inner]
                    .is_none_or(|parent: usize| areas[outer].abs() < areas[parent].abs())
            {
                parents[inner] = Some(outer);
            }
        }
    }
    let is_hole: Vec<_> = parents
        .iter()
        .map(|parent| {
            let mut hole = false;
            let mut ancestor = *parent;
            while let Some(index) = ancestor {
                hole = !hole;
                ancestor = parents[index];
            }
            hole
        })
        .collect();
    Ok(ProfileLayout {
        areas,
        parents,
        is_hole,
    })
}

fn mesh_for_profiles(loops: Vec<Vec<Vec3>>, settings: &Extrude) -> Result<PolyMesh, String> {
    let count: usize = loops.iter().map(Vec::len).sum();
    if loops.is_empty()
        || loops.iter().any(|outline| outline.len() < 3)
        || count > 20_000
        || count.saturating_mul(settings.segments) > 500_000
    {
        return Err("MAX spline is degenerate or exceeds the mesh budget".into());
    }
    let layout = classify_profiles(&loops)?;
    build_profile_mesh(loops, layout, settings, None, None)
}

fn extrude_splines(contours: Vec<SplineContour>, settings: &Extrude) -> Result<PolyMesh, String> {
    let mut closed = Vec::new();
    let mut open = Vec::new();
    let mut points = 0;
    for contour in contours {
        let outline = sample_spline(&contour.knots, contour.closed);
        points += outline.len();
        if points > 20_000 || points * settings.segments > 500_000 {
            return Err("MAX spline exceeds the mesh budget".into());
        }
        if contour.closed {
            closed.push(outline);
        } else if outline.len() >= 2 {
            open.push(outline);
        } else {
            return Err("Degenerate open MAX spline".into());
        }
    }

    let mut mesh = if closed.is_empty() {
        PolyMesh::new()
    } else {
        mesh_for_profiles(closed, settings)?
    };
    for line in open {
        extrude_open_spline(&mut mesh, &line, settings);
    }
    Ok(mesh)
}

fn extrude_open_spline(mesh: &mut PolyMesh, line: &[Vec3], settings: &Extrude) {
    let base = mesh.verts.len();
    let width = line.len();
    let mut distances = vec![0.0];
    for edge in line.windows(2) {
        distances.push(distances[distances.len() - 1] + (edge[1] - edge[0]).len());
    }
    let length = distances[width - 1];
    for ring in 0..=settings.segments {
        let offset = Vec3::new(
            0.0,
            0.0,
            settings.amount * ring as f64 / settings.segments as f64,
        );
        for &point in line {
            mesh.add_vert(point + offset);
        }
    }
    for ring in 0..settings.segments {
        let start = base + ring * width;
        let v0 = ring as f32 / settings.segments as f32;
        let v1 = (ring + 1) as f32 / settings.segments as f32;
        // Consecutive vertices form a strip. The closing edge and both
        // end caps are meaningful only for contours explicitly marked closed.
        for (i, distances) in distances.windows(2).enumerate() {
            let low = start + i;
            let high = low + width;
            let mut indices = vec![low, low + 1, high + 1, high];
            let u0 = (distances[0] / length) as f32;
            let u1 = (distances[1] / length) as f32;
            let mut uv = vec![[u0, v0], [u1, v0], [u1, v1], [u0, v1]];
            if settings.amount < 0.0 {
                indices.reverse();
                uv.reverse();
            }
            let face = mesh.add_face(indices, 0, None);
            if settings.uv {
                mesh.faces[face].uvs = uv;
            }
        }
    }
}

fn build_profile_mesh(
    mut loops: Vec<Vec<Vec3>>,
    layout: ProfileLayout,
    settings: &Extrude,
    mut levels: Option<Vec<Vec<Vec<Vec3>>>>,
    // Optional `(side, cap)` smoothing groups. Bevel uses this to keep all
    // generated sides in one group and every cap in a disjoint group.
    smoothing: Option<(u32, u32)>,
) -> Result<PolyMesh, String> {
    use std::ops::Range;
    let count: usize = loops.iter().map(Vec::len).sum();
    let ProfileLayout {
        areas,
        parents,
        is_hole,
    } = layout;
    let mut contour = Vec::with_capacity(count);
    let mut ranges = Vec::with_capacity(loops.len());
    for (index, outline) in loops.iter_mut().enumerate() {
        if (areas[index] < 0.0) != is_hole[index] {
            outline.reverse();
            if let Some(levels) = &mut levels {
                for level in levels {
                    level[index].reverse();
                }
            }
        }
        let start = contour.len();
        contour.extend(outline.iter().copied());
        ranges.push(start..contour.len());
    }
    let mut mesh = PolyMesh::new();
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
    let actual_caps = levels.is_some();
    if let Some(levels) = levels {
        for corner in levels.into_iter().flatten().flatten() {
            mesh.add_vert(corner);
        }
    } else {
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
    }
    for range in &ranges {
        let (start, end) = (range.start, range.end);
        let mut perimeter = vec![0.0];
        for (a, b) in loop_edges(&contour[range.clone()]) {
            perimeter.push(perimeter.last().copied().unwrap_or(0.0) + (b - a).len());
        }
        let length = perimeter[end - start];
        for ring in 0..settings.segments {
            let base = ring * count;
            let top = base + count;
            for side in start..end {
                let next = if side + 1 == end { start } else { side + 1 };
                let u0 = (perimeter[side - start] / length) as f32;
                let u1 = (perimeter[side + 1 - start] / length) as f32;
                let v0 = ring as f32 / settings.segments as f32;
                let v1 = (ring + 1) as f32 / settings.segments as f32;
                add(
                    &mut mesh,
                    vec![base + side, base + next, top + next, top + side],
                    vec![[u0, v0], [u1, v0], [u1, v1], [u0, v1]],
                );
            }
        }
    }
    // All side quads are emitted above; caps are appended below. This is the
    // explicit construction boundary used to assign disjoint smoothing.
    let side_faces = mesh.faces.len();
    let cap_triangles = |contour: &[Vec3], ranges: &[Range<usize>]| -> Result<Vec<usize>, String> {
        let mut triangles = Vec::new();
        for (outer, range) in ranges.iter().enumerate() {
            if is_hole[outer] {
                continue;
            }
            let mut points: Vec<_> = range.clone().collect();
            let mut holes = Vec::new();
            for (index, parent) in parents.iter().enumerate() {
                if *parent == Some(outer) {
                    holes.push(points.len());
                    points.extend(ranges[index].clone());
                }
            }
            let coords: Vec<_> = points
                .iter()
                .flat_map(|&i| [contour[i].x, contour[i].y])
                .collect();
            let cap = earcutr::earcut(&coords, &holes, 2)
                .map_err(|err| format!("Cannot triangulate MAX cap: {err:?}"))?;
            if cap.len() != (points.len() + 2 * holes.len() - 2) * 3 {
                return Err("MAX cap has intersecting or degenerate edges".into());
            }
            triangles.extend(cap.into_iter().map(|index| points[index]));
        }
        Ok(triangles)
    };
    if settings.cap_start || settings.cap_end {
        let fixed = if actual_caps {
            None
        } else {
            Some(cap_triangles(&contour, &ranges)?)
        };
        for (enabled, layer, reverse) in [
            (settings.cap_start, 0, true),
            (settings.cap_end, settings.segments, false),
        ] {
            if !enabled {
                continue;
            }
            let cap_positions;
            let cap = if actual_caps {
                // Own cap positions so that adding faces does not borrow the mesh twice.
                cap_positions = mesh.verts[layer * count..(layer + 1) * count].to_vec();
                cap_positions.as_slice()
            } else {
                &contour
            };
            let cap_indices;
            let triangles = match &fixed {
                Some(triangles) => triangles,
                None => {
                    cap_indices = cap_triangles(cap, &ranges)?;
                    &cap_indices
                }
            };
            let min_x = cap.iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
            let min_y = cap.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
            let width = cap.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max) - min_x;
            let height = cap.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max) - min_y;
            for tri in triangles.chunks_exact(3) {
                let [a, b, c] = [cap[tri[0]], cap[tri[1]], cap[tri[2]]];
                let mut tri = tri.to_vec();
                if ((b - a).cross(c - a).z > 0.0) == reverse {
                    tri.reverse();
                }
                let uv = tri
                    .iter()
                    .map(|i| {
                        [
                            ((cap[*i].x - min_x) / width) as f32,
                            ((cap[*i].y - min_y) / height) as f32,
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
    if let Some((side_group, cap_group)) = smoothing {
        for face in &mut mesh.faces[..side_faces] {
            face.smoothing = Some(side_group);
        }
        for face in &mut mesh.faces[side_faces..] {
            face.smoothing = Some(cap_group);
        }
    }
    Ok(mesh)
}

/// Narrowly supported legacy version-0 Line renderer settings.
///
/// Autodesk stores the render-mesh switches separately from the shape data.
/// This pilot only accepts the exact scalar layout below; anything else is
/// rejected so the importer never guesses missing flags or a rectangular
/// profile. `render_thickness` is a diameter, so it is halved for the radius.
struct RadialLineSettings {
    diameter: f64,
    sides: u32,
}

/// Strict scalar reader for the legacy class-8 Line ParamBlock.
///
/// The generic `inline_parameters` helper intentionally keeps its permissive
/// legacy behaviour for other modifiers. Line rendering needs a tighter
/// contract: a valid version marker is required, and unknown, duplicated or
/// animated scalar slots fail closed instead of being silently ignored.
fn line_parameters<const N: usize>(params: &Chunk<'_>) -> Result<[Option<u32>; N], String> {
    let parameters = fields(params)?;
    let mut versions = parameters.iter().filter(|field| field.id == 0x0005);
    let version = versions
        .next()
        .ok_or("Missing MAX Line parameter version marker")?;
    if versions.next().is_some() {
        return Err("Duplicate MAX Line parameter version marker".into());
    }
    if version.is_container || version.payload != [0, 0] {
        return Err("Unsupported MAX Line parameter version marker".into());
    }

    let mut slots = [None; N];
    for child in parameters.iter().filter(|child| child.id == 0x0002) {
        if !child.is_container {
            return Err("Unsupported MAX Line parameter slot container".into());
        }
        let parts = fields(child)?;
        let mut indices = parts.iter().filter(|part| part.id == 0x0003);
        let index = indices
            .next()
            .ok_or("Missing MAX Line parameter slot index")?;
        if indices.next().is_some() {
            return Err("Duplicate MAX Line parameter slot index".into());
        }
        if index.is_container || index.payload.len() != 4 {
            return Err("Unsupported MAX Line parameter slot index".into());
        }
        let index = word(index.payload)
            .and_then(|index| usize::try_from(index).ok())
            .ok_or("Unsupported MAX Line parameter slot index")?;
        let slot = slots
            .get_mut(index)
            .ok_or_else(|| format!("Unknown MAX Line parameter slot {index}"))?;
        if slot.is_some() {
            return Err(format!("Duplicate MAX Line parameter slot {index}"));
        }

        // Only the two observed constant scalar tags are understood. A
        // container or non-word payload indicates an attached animation or
        // controller rather than a static value.
        let mut scalars = parts
            .iter()
            .filter(|part| matches!(part.id, 0x0100 | 0x0101));
        let scalar = scalars
            .next()
            .ok_or_else(|| format!("Missing or animated MAX Line parameter slot {index}"))?;
        if scalars.next().is_some() {
            return Err(format!("Duplicate MAX Line parameter scalar slot {index}"));
        }
        if parts
            .iter()
            .any(|part| (part.id & 0xff00) == 0x0100 && !matches!(part.id, 0x0100 | 0x0101))
        {
            return Err(format!("Unknown MAX Line parameter type for slot {index}"));
        }
        if scalar.is_container || scalar.payload.len() != 4 {
            return Err(format!(
                "Unsupported or animated MAX Line parameter slot {index}"
            ));
        }
        *slot = word(scalar.payload);
    }
    Ok(slots)
}

/// Reads the first Line reference as a legacy class-8 ParamBlock. Returning
/// `None` means the Line did not explicitly request a render mesh, so the
/// existing spline/Extrude/Bevel stack must remain in charge.
fn legacy_radial_render_settings(
    scene: &Scene<'_>,
    base: &Chunk<'_>,
) -> Result<Option<RadialLineSettings>, String> {
    if !base.is_container {
        return Ok(None);
    }
    let parts = fields(base)?;
    let Some(params_index) = node_reference(&parts, 0)? else {
        return Ok(None);
    };
    let params = scene.get(params_index)?;
    if scene.guid(params) != Some(8) {
        return Ok(None);
    }
    let slots = line_parameters::<11>(params)?;

    // Slots 6..10 are the render switches. If none are stored this is an
    // ordinary Line; a partially stored switch layout is ambiguous.
    let flags = [slots[6], slots[7], slots[8], slots[9], slots[10]];
    if flags.iter().all(|flag| flag.is_none()) {
        return Ok(None);
    }
    let [
        Some(renderable),
        Some(display_mesh),
        Some(required),
        Some(must_be_false),
        Some(final_flag),
    ] = flags
    else {
        return Err("Incomplete or animated MAX Line render flags".into());
    };
    // render_renderable is the master switch. When it is off the object is a
    // normal Line and existing semantics apply.
    match renderable {
        0 => return Ok(None),
        1 => {}
        _ => return Err("Invalid MAX Line render-enable flag".into()),
    }
    if display_mesh != 1 || required != 1 || must_be_false != 0 || final_flag != 1 {
        return Err("Unsupported MAX Line render flags (need 6,7,8=true, 9=false, 10=true)".into());
    }

    let scalar = |slot: usize| {
        slots[slot].ok_or_else(|| format!("Incomplete or animated MAX Line renderer slot {slot}"))
    };
    let render_diameter = f32::from_bits(scalar(0)?);
    if !render_diameter.is_finite() || render_diameter <= 0.0 {
        return Err("Invalid MAX Line renderer diameter".into());
    }
    let render_sides = scalar(1)?;
    if !(3..=64).contains(&render_sides) {
        return Err("Unsupported MAX Line renderer side count".into());
    }
    let render_angle = f32::from_bits(scalar(2)?);
    if !render_angle.is_finite() || render_angle != 0.0 {
        return Err("Unsupported non-zero MAX Line renderer angle".into());
    }
    // Stored viewport settings must also be valid, but they may legitimately
    // differ from the renderer settings. Only the renderer slots drive the
    // exported mesh.
    let viewport_diameter = f32::from_bits(scalar(3)?);
    if !viewport_diameter.is_finite() || viewport_diameter <= 0.0 {
        return Err("Invalid MAX Line viewport diameter".into());
    }
    let viewport_sides = scalar(4)?;
    if !(3..=64).contains(&viewport_sides) {
        return Err("Unsupported MAX Line viewport side count".into());
    }
    let viewport_angle = f32::from_bits(scalar(5)?);
    if !viewport_angle.is_finite() || viewport_angle != 0.0 {
        return Err("Unsupported non-zero MAX Line viewport angle".into());
    }

    Ok(Some(RadialLineSettings {
        diameter: f64::from(render_diameter),
        sides: render_sides,
    }))
}

/// Only the narrow radial property record observed for two-knot Lines is
/// accepted. Its 24-byte payload is six u32 words:
/// `[version=1, 0, 0, f32(20.0)=0x41a00000, 0, 0]`.
/// A four-byte `[1, 0, 0, 0]` leaf is a structural marker and may coexist with
/// the property or appear on its own. An absent property chunk is also
/// accepted; a different payload is treated as the rectangular variant and
/// rejected.
fn validate_radial_shape_property(payload: &[u8]) -> Result<bool, String> {
    const RADIAL: [u32; 6] = [1, 0, 0, 0x41a0_0000, 0, 0];
    const MARKER: [u32; 1] = [1];
    let mut found = false;
    for outer in chunks(payload)?
        .into_iter()
        .filter(|chunk| chunk.id == 0x2000 && chunk.is_container)
    {
        for inner in chunks(outer.payload)? {
            // Geometry may itself be nested under 0x2000. Only a leaf child
            // is a property or marker candidate.
            if inner.id != 0x2000 || inner.is_container {
                continue;
            }
            if inner.payload.len() == 4 {
                let marker: [u32; 1] = words(inner.payload)?
                    .try_into()
                    .map_err(|_| "Invalid MAX Line structural marker".to_string())?;
                if marker != MARKER {
                    return Err("Unsupported MAX Line structural marker".into());
                }
                continue;
            }
            if inner.payload.len() != 24 {
                return Err("Unsupported MAX Line radial property length".into());
            }
            let words: [u32; 6] = words(inner.payload)?
                .try_into()
                .map_err(|_| "Invalid MAX Line radial property".to_string())?;
            if words != RADIAL {
                return Err("Unsupported rectangular MAX Line render mesh".into());
            }
            if found {
                return Err("Ambiguous MAX Line radial properties".into());
            }
            found = true;
        }
    }
    Ok(found)
}

/// Builds the radial render mesh for one open two-knot Line. The path must be
/// a straight segment: either an explicitly linear segment or collinear,
/// monotonically ordered Bezier handles. Bent paths are rejected. The tube
/// reuses `mesh_for_profiles` for caps, outward winding and UVs.
fn radial_line_mesh(
    payload: &[u8],
    settings: &RadialLineSettings,
) -> Result<(PolyMesh, Vec<String>), String> {
    let mut warnings = Vec::new();
    let contours = spline_contours(payload)?;
    let [contour] = contours.as_slice() else {
        return Err("MAX renderable Line must contain exactly one contour".into());
    };
    if contour.closed {
        return Err("MAX renderable Line must be open".into());
    }
    let [start, end] = contour.knots.as_slice() else {
        return Err("MAX renderable Line must have exactly two knots".into());
    };
    let delta = end.point - start.point;
    let length = delta.len();
    if !length.is_finite() || length <= 1e-9 {
        return Err("Degenerate MAX renderable Line".into());
    }
    if !start.linear {
        let right = start.outgoing - start.point;
        let left = end.incoming - start.point;
        if !monotone_collinear_segment(delta, right, left) {
            return Err("Bent MAX renderable Line is not supported".into());
        }
    }
    if !validate_radial_shape_property(payload)? {
        warnings.push(
            "MAX Line radial property chunk absent; using the explicit renderer slots".into(),
        );
    }

    let radius = settings.diameter / 2.0;
    if !radius.is_finite() || radius <= 0.0 {
        return Err("Invalid MAX Line renderer radius".into());
    }
    let sides = settings.sides as usize;
    let profile: Vec<Vec3> = (0..sides)
        .map(|index| {
            let angle = std::f64::consts::TAU * index as f64 / sides as f64;
            Vec3::new(radius * angle.cos(), radius * angle.sin(), 0.0)
        })
        .collect();
    let mut mesh = mesh_for_profiles(
        vec![profile],
        &Extrude {
            amount: length,
            segments: 1,
            cap_start: true,
            cap_end: true,
            uv: true,
        },
    )?;

    let axis = delta / length;
    let helper = if axis.x.abs() < 0.9 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let u = axis.cross(helper).normalized();
    let v = axis.cross(u);
    let placement = Transform {
        translation: start.point,
        linear: [[u.x, v.x, axis.x], [u.y, v.y, axis.y], [u.z, v.z, axis.z]],
    };
    apply_mesh_placement(&mut mesh, placement)?;
    Ok((mesh, warnings))
}

struct Bevel {
    levels: Vec<(f64, f64)>,
    cap_start: bool,
    cap_end: bool,
    uv: bool,
    smooth: bool,
}

/// Smoothing groups for Bevel's documented `Smooth_Levels` preview.
///
/// Sides across every level share one group. Both caps share a disjoint group
/// so they never smooth into the sides. This reproduces only the documented
/// side/cap separation, not native 3ds Max face-mask parity.
const BEVEL_SIDE_SMOOTHING: u32 = 1 << 0;
const BEVEL_CAP_SMOOTHING: u32 = 1 << 1;

fn bevel_settings(scene: &Scene<'_>, record: &Chunk<'_>) -> Result<Bevel, String> {
    let refs = references(&fields(record)?)?;
    let params = scene.get(*refs.first().ok_or("Missing Bevel parameter reference")?)?;
    if scene.guid(params) != Some(8) {
        return Err("Unsupported Bevel parameter block".into());
    }
    let slots = inline_parameters::<18>(params)?;
    // Curved Sides uses Bezier interpolation between user levels, so a single
    // segment inserts no interpolated rings and the saved endpoint rings are
    // kept exactly as they are for straight interpolation.
    let supported_sides = matches!(slots[3], Some(0 | 1)) && slots[4] == Some(1);
    if slots[2] != Some(0) || !supported_sides || slots[7] != Some(0) {
        return Err(
            "Unsupported Bevel cap type, side interpolation, segments or intersection mode".into(),
        );
    }
    let flag = |idx: usize| match slots[idx] {
        Some(0) => Ok(false),
        Some(1) => Ok(true),
        _ => Err("Unsupported Bevel flag value"),
    };
    let smooth = flag(5)?;
    let number = |idx: usize| {
        slots[idx]
            .map(f32::from_bits)
            .filter(|v| v.is_finite())
            .map(f64::from)
            .ok_or("Missing or animated Bevel level")
    };
    let mut steps = Vec::with_capacity(3);
    for (enabled, height, outline) in [(true, 10, 11), (flag(12)?, 13, 14), (flag(15)?, 16, 17)] {
        if enabled {
            steps.push((number(height)?, number(outline)?));
        }
    }
    let cap_start = flag(0)?;
    let cap_end = flag(1)?;
    let levels = bevel_levels(number(9)?, &steps, cap_start, cap_end)?;
    Ok(Bevel {
        levels,
        cap_start,
        cap_end,
        uv: flag(6)?,
        smooth,
    })
}

fn bevel_levels(
    start_outline: f64,
    steps: &[(f64, f64)],
    cap_start: bool,
    cap_end: bool,
) -> Result<Vec<(f64, f64)>, String> {
    let direction = steps
        .iter()
        .map(|&(height, _)| height)
        .find(|height| *height != 0.0)
        .ok_or("Bevel has no nonzero height")?
        .signum();
    let mut levels = vec![(0.0, start_outline)];
    let mut previous_shelf = 0.0;
    for &(height, offset) in steps {
        if height == 0.0 && offset == 0.0 {
            continue;
        }
        if height != 0.0 && (height.abs() <= 1e-8 || height.signum() != direction) {
            return Err("Unsupported Bevel height reversal or near-zero rise".into());
        }
        if height == 0.0 && previous_shelf * offset < 0.0 {
            return Err("Unsupported overlapping Bevel shelves".into());
        }
        previous_shelf = if height == 0.0 { offset } else { 0.0 };
        let (z, outline) = levels.last().copied().unwrap();
        levels.push((z + height, outline + offset));
    }
    let (cap_first, cap_last) = if direction > 0.0 {
        (cap_start, cap_end)
    } else {
        (cap_end, cap_start)
    };
    let first = &levels[..2];
    let last = &levels[levels.len() - 2..];
    // A planar shelf may meet a coplanar cap at their shared boundary.
    // At the first ring material must expand away from that cap; at the
    // final ring the cap must shrink inside the previous outline.
    if (cap_first && first[0].0 == first[1].0 && first[1].1 < first[0].1)
        || (cap_last && last[0].0 == last[1].0 && last[1].1 > last[0].1)
    {
        return Err("Unsupported Bevel shelf overlapping a cap".into());
    }
    Ok(levels)
}

fn offset_bevel_ring(
    outline: &[[f64; 2]],
    offset: f64,
    convex: bool,
) -> Result<Vec<[f64; 2]>, String> {
    let n = outline.len();
    if n < 3 || !offset.is_finite() {
        return Err("Invalid Bevel offset input".into());
    }

    let cross = |a: [f64; 2], b: [f64; 2]| a[0] * b[1] - a[1] * b[0];
    let dot = |a: [f64; 2], b: [f64; 2]| a[0] * b[0] + a[1] * b[1];

    let mut scale = 1.0f64;
    for p in outline {
        scale = scale.max(p[0].abs()).max(p[1].abs());
    }

    let mut dirs = Vec::with_capacity(n);
    let mut normals = Vec::with_capacity(n);
    let mut bases = Vec::with_capacity(n);

    for i in 0..n {
        let a = outline[i];
        let b = outline[(i + 1) % n];
        let d = [b[0] - a[0], b[1] - a[1]];
        let len = (d[0] * d[0] + d[1] * d[1]).sqrt();
        if len <= 0.0 || !len.is_finite() {
            return Err("Degenerate Bevel edge".into());
        }
        scale = scale.max(len);
        let nrm = [d[1] / len, -d[0] / len]; // outward normal for CCW
        dirs.push(d);
        normals.push(nrm);
        bases.push([a[0] + offset * nrm[0], a[1] + offset * nrm[1]]);
    }

    let eps = 1e-9 * (scale + offset.abs());
    let mut out = Vec::with_capacity(n);

    for i in 0..n {
        let j = (i + n - 1) % n;
        let p = bases[j];
        let r = dirs[j];
        let q = bases[i];
        let s = dirs[i];
        let den = cross(r, s);
        let rl = (r[0] * r[0] + r[1] * r[1]).sqrt();
        let sl = (s[0] * s[0] + s[1] * s[1]).sqrt();
        if den.abs() <= 1e-12 * (1.0 + rl * sl) {
            return Err("Parallel Bevel edges".into());
        }
        let t = cross([q[0] - p[0], q[1] - p[1]], s) / den;
        let x = [p[0] + t * r[0], p[1] + t * r[1]];
        if !x[0].is_finite() || !x[1].is_finite() {
            return Err("Non-finite Bevel offset point".into());
        }
        out.push(x);
    }

    if convex {
        // Every new vertex must lie in every shifted half-plane.
        for &x in &out {
            for k in 0..n {
                let d = [x[0] - bases[k][0], x[1] - bases[k][1]];
                if dot(d, normals[k]) > eps {
                    return Err("Bevel offset exceeds its valid half-planes".into());
                }
            }
        }
    }

    // Every new edge must still run in its original direction.
    for i in 0..n {
        let a = out[i];
        let b = out[(i + 1) % n];
        let e = [b[0] - a[0], b[1] - a[1]];
        let el = (e[0] * e[0] + e[1] * e[1]).sqrt();
        let dl = (dirs[i][0] * dirs[i][0] + dirs[i][1] * dirs[i][1]).sqrt();
        if el <= eps || dot(e, dirs[i]) <= 1e-9 * el * dl {
            return Err("Collapsed or inverted Bevel ring".into());
        }
    }

    Ok(out)
}

fn bevel_outline_is_convex(outline: &[Vec3]) -> bool {
    let first = outline[0];
    let span = outline
        .iter()
        .map(|&p| (p - first).len())
        .fold(0.0, f64::max);
    let tolerance = (span * span * 1e-12).max(1e-16);
    loop_edges(outline).all(|(a, b)| {
        outline
            .iter()
            .filter(|&&p| p != a && p != b)
            .all(|&p| (b - a).cross(p - a).z > tolerance)
    })
}

fn remove_bevel_collinear_points(outline: &mut Vec<Vec3>) {
    let mut i = 0;
    let mut checked = 0;
    while outline.len() > 3 && checked < outline.len() {
        let len = outline.len();
        let left = outline[i] - outline[(i + len - 1) % len];
        let right = outline[(i + 1) % len] - outline[i];
        if left.dot(right) > 0.0
            && left.cross(right).len_sq() <= 1e-16 * left.len_sq() * right.len_sq()
        {
            outline.remove(i);
            i = (i + outline.len() - 1) % outline.len();
            checked = 0;
        } else {
            i = (i + 1) % len;
            checked += 1;
        }
    }
}

#[derive(Clone, Copy)]
struct MovingBevelEdge {
    start: [Vec3; 2],
    end: [Vec3; 2],
    contour: usize,
    corner: usize,
    count: usize,
}

fn bevel_vertex_touches_edge(p0: Vec3, p1: Vec3, edge: MovingBevelEdge) -> bool {
    let [a, b] = edge.start;
    let [c, d] = edge.end;
    let direction = Vec3::new(b.x - a.x, b.y - a.y, 0.0).normalized();
    let left = p0 - a;
    let right = p1 - c;
    let eps = ((b - a).len() + (d - c).len()).max(1.0) * 1e-9;
    let sides = [direction.cross(left).z, direction.cross(right).z];
    // Orientations and endpoint projections are linear because the edge
    // stays parallel throughout the offset. Clip the time interval to
    // the four inequalities for point-on-segment contact.
    let mut lo: f64 = 0.0;
    let mut hi: f64 = 1.0;
    for (from, to) in [
        (sides[0], sides[1]),
        (-sides[0], -sides[1]),
        (-direction.dot(left), -direction.dot(right)),
        (direction.dot(p0 - b), direction.dot(p1 - d)),
    ] {
        if from > eps && to > eps {
            return false;
        }
        if from > eps {
            lo = lo.max((from - eps) / (from - to));
        } else if to > eps {
            hi = hi.min((eps - from) / (to - from));
        }
    }
    lo <= hi
}

fn validate_bevel_transition(
    from: &[Vec<Vec3>],
    to: &[Vec<Vec3>],
    checks: &mut usize,
) -> Result<(), String> {
    let mut edges = Vec::new();
    for (contour, (start, end)) in from.iter().zip(to).enumerate() {
        edges.extend(loop_edges(start).zip(loop_edges(end)).enumerate().map(
            |(corner, ((a, b), (c, d)))| MovingBevelEdge {
                start: [a, b],
                end: [c, d],
                contour,
                corner,
                count: start.len(),
            },
        ));
    }
    *checks += edges.len() * edges.len().saturating_sub(1) / 2;
    if *checks > 4_000_000 {
        return Err("Bevel contour checks exceed the mesh budget".into());
    }
    for (i, &edge) in edges.iter().enumerate() {
        for &other in &edges[..i] {
            if edge.contour == other.contour
                && (edge.corner.abs_diff(other.corner) == 1
                    || edge.corner.abs_diff(other.corner) == edge.count - 1)
            {
                continue;
            }
            if edges_meet(edge.start[0], edge.start[1], other.start[0], other.start[1])
                || (0..2).any(|k| {
                    bevel_vertex_touches_edge(edge.start[k], edge.end[k], other)
                        || bevel_vertex_touches_edge(other.start[k], other.end[k], edge)
                })
            {
                return Err("Bevel outlines intersect or touch during an offset".into());
            }
        }
    }
    Ok(())
}

fn mesh_for_bevel(mut outlines: Vec<Vec<Vec3>>, settings: &Bevel) -> Result<PolyMesh, String> {
    let Some(origin) = outlines
        .first()
        .and_then(|outline| outline.first())
        .copied()
    else {
        return Err("Bevel has no outlines".into());
    };
    if outlines
        .iter()
        .any(|outline| !(3..=1024).contains(&outline.len()))
        || outlines.iter().map(Vec::len).sum::<usize>() > 20_000
    {
        return Err("Unsupported Bevel contour size".into());
    }
    let span = outlines
        .iter()
        .flatten()
        .map(|&point| (point - origin).len())
        .fold(0.0, f64::max);
    if outlines
        .iter()
        .flatten()
        .any(|p| (p.z - origin.z).abs() > (span * 1e-6).max(1e-7))
    {
        return Err("Unsupported non-planar Bevel outline".into());
    }
    let mut extended = false;
    for outline in &mut outlines {
        let first = outline[0];
        if loop_edges(outline)
            .map(|(a, b)| (a - first).cross(b - first).z)
            .sum::<f64>()
            < 0.0
        {
            outline.reverse();
        }
        if !bevel_outline_is_convex(outline) {
            extended = true;
            remove_bevel_collinear_points(outline);
        }
    }
    let convex: Vec<_> = outlines
        .iter()
        .map(|o| bevel_outline_is_convex(o))
        .collect();
    let layout = classify_profiles(&outlines)?;
    let mut rings: Vec<Vec<Vec<Vec3>>> = Vec::with_capacity(settings.levels.len());
    let mut checks = 0;
    for &(height, offset) in &settings.levels {
        let mut level = Vec::with_capacity(outlines.len());
        for ((outline, &hole), &convex) in outlines.iter().zip(&layout.is_hole).zip(&convex) {
            let anchor = outline[0];
            let points: Vec<_> = outline
                .iter()
                .map(|p| [p.x - anchor.x, p.y - anchor.y])
                .collect();
            let signed_offset = if hole { -offset } else { offset };
            let expanded = offset_bevel_ring(&points, signed_offset, convex)?;
            level.push(
                expanded
                    .into_iter()
                    .map(|[x, y]| Vec3::new(x + anchor.x, y + anchor.y, height + anchor.z))
                    .collect(),
            );
        }
        // Convex outlines are nested monotonically under a uniform signed
        // offset. Siblings move in the same direction and immediate
        // parent/child boundaries move in opposite directions. An interval
        // is therefore safe when its endpoint levels have the same nesting.
        if outlines.len() > 1 && classify_profiles(&level)?.parents != layout.parents {
            return Err("Bevel changes its outline nesting".into());
        }
        if extended {
            validate_bevel_transition(rings.last().unwrap_or(&outlines), &level, &mut checks)?;
        }
        rings.push(level);
    }
    let height = settings.levels.last().unwrap().0;
    build_profile_mesh(
        outlines,
        layout,
        &Extrude {
            amount: height,
            segments: settings.levels.len() - 1,
            cap_start: if height > 0.0 {
                settings.cap_start
            } else {
                settings.cap_end
            },
            cap_end: if height > 0.0 {
                settings.cap_end
            } else {
                settings.cap_start
            },
            uv: settings.uv,
        },
        Some(rings),
        settings
            .smooth
            .then_some((BEVEL_SIDE_SMOOTHING, BEVEL_CAP_SMOOTHING)),
    )
}

fn modifier_context(data: &[u8]) -> Result<Transform, String> {
    if data.len() != 52 {
        return Err("Invalid MAX modifier context matrix".into());
    }
    saved_matrix3(&data[..48])
}

fn saved_matrix3(data: &[u8]) -> Result<Transform, String> {
    if data.len() != 48 {
        return Err("Invalid MAX Matrix3 size".into());
    }
    // Serialized Matrix3 rows act on row vectors. Transform uses columns.
    let m = floats(data)?;
    Ok(Transform {
        linear: [[m[0], m[3], m[6]], [m[1], m[4], m[7]], [m[2], m[5], m[8]]],
        translation: point(&m[9..])?,
    })
}

fn bend_z(x: f64, z: f64, r: f64) -> (f64, f64) {
    if r == 0.0 {
        return (x, z);
    }

    let theta = z / r;
    let (sin_half, cos_half) = (0.5 * theta).sin_cos();
    let one_minus_cos = 2.0 * sin_half * sin_half;

    let x_new = x + (r - x) * one_minus_cos;
    let z_new = (r - x) * (2.0 * sin_half * cos_half);

    (x_new, z_new)
}

fn bend_parameters(scene: &Scene<'_>, record: &Chunk<'_>) -> Result<[Option<u32>; 6], String> {
    match scene.guid(record) {
        Some(8) => inline_parameters::<6>(record),
        Some(0x82) => {
            let mut slots = [None; 6];
            for field in fields(record)?
                .into_iter()
                .filter(|field| field.id == 0x000a)
            {
                let [id, 0, _, _, _, _, ..] = field.payload else {
                    return Err("Unsupported MAX Bend parameter entry".into());
                };
                let index = usize::from(*id);
                if index >= slots.len() {
                    continue;
                }
                // Static float and int/bool types, with an inline four-byte value.
                if field.payload.len() != 15 {
                    return Err("Unsupported or animated MAX Bend parameter size".into());
                }
                let expected = match index {
                    2 => [1, 0, 0, 0, 0x20, 0, 0x82, 0, field.payload[10]],
                    3 => [4, 0, 0, 0, 0x20, 0, 0x82, 0, field.payload[10]],
                    _ => [0, 0, 0, 0, 0x21, 0, 0x92, 0, field.payload[10]],
                };
                if field.payload[2..11] != expected
                    || !matches!(field.payload[10], 0x40 | 0xc0)
                    || slots[index].is_some()
                {
                    return Err("Unsupported or animated MAX Bend parameter".into());
                }
                slots[index] = word(&field.payload[11..]);
            }
            Ok(slots)
        }
        _ => Err("Unsupported MAX Bend parameter block".into()),
    }
}

fn apply_bend(
    scene: &Scene<'_>,
    modifier: &Chunk<'_>,
    application: &Chunk<'_>,
    mesh: &mut PolyMesh,
) -> Result<(), String> {
    let refs = references(&fields(modifier)?)?;
    let [gizmo, center, params] = refs.as_slice() else {
        return Err("Missing MAX Bend references".into());
    };
    let slots = bend_parameters(scene, scene.get(*params)?)?;
    let number = |slot: usize| {
        slots[slot]
            .map(f32::from_bits)
            .filter(|value| value.is_finite())
            .map(f64::from)
            .ok_or("Missing or animated MAX Bend angle")
    };
    let angle = number(0)?.to_radians();
    if angle.abs() < 1e-6 {
        return Ok(());
    }
    if slots[3] != Some(0) {
        return Err("MAX Bend limits are not supported".into());
    }
    let direction = number(1)?.to_radians();
    let axis = slots[2]
        .filter(|&axis| axis < 3)
        .ok_or("Unknown MAX Bend axis")? as usize;

    // User-transformed Bend gizmos need a separately validated SimpleMod
    // composition. The sampled files use the saved context matrix instead.
    let placement = prs_transform(scene, *gizmo)?;
    let center = point(&control_values(
        scene,
        *center,
        &[0x2008, 0x442312],
        &[0x2503],
    )?)?;
    if placement.linear != Transform::IDENTITY.linear
        || placement.translation != Vec3::ZERO
        || center != Vec3::ZERO
    {
        return Err("Unsupported non-default MAX Bend gizmo or center".into());
    }
    let app = fields(application)?;
    if value(&app, 0x2512).is_some() {
        return Err("Unsupported MAX Bend modifier-local data".into());
    }
    let context = modifier_context(value(&app, 0x2510).ok_or("Missing MAX Bend context")?)?;
    let bounds = floats(value(&app, 0x2511).ok_or("Missing MAX Bend bounds")?)?;
    let [x0, y0, z0, x1, y1, z1] = bounds.as_slice() else {
        return Err("Invalid MAX Bend bounds".into());
    };
    let span = [x1 - x0, y1 - y0, z1 - z0][axis];
    if span <= 1e-9 {
        return Err("Empty MAX Bend bounds".into());
    }
    let align = Transform {
        linear: match axis {
            0 => [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
            1 => [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
            _ => Transform::IDENTITY.linear,
        },
        ..Transform::IDENTITY
    };
    let (sin, cos) = direction.sin_cos();
    let orient = Transform {
        linear: [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]],
        ..Transform::IDENTITY
    };
    let to_bend = orient.compose(align).compose(context);
    let to_object = to_bend.inverse()?;
    let radius = span / angle;
    for vertex in &mut mesh.verts {
        let p = to_bend.apply(*vertex);
        let (x, z) = bend_z(p.x, p.z, radius);
        *vertex = to_object.apply(Vec3::new(x, p.y, z));
        if ![vertex.x, vertex.y, vertex.z]
            .iter()
            .all(|value| value.is_finite())
        {
            return Err("MAX Bend produced a non-finite point".into());
        }
    }
    Ok(())
}

// Preview evaluator for the observed linear, zero-curve native Taper model and
// the narrow observed curved Circle/Extrude case. The exact 3ds Max limit and
// single-effect-axis behavior has not been independently verified, so those
// cases remain explicit errors.
fn apply_taper(
    scene: &Scene<'_>,
    modifier: &Chunk<'_>,
    application: &Chunk<'_>,
    curved_output: Option<&Chunk<'_>>,
    mesh: &mut PolyMesh,
) -> Result<(), String> {
    let refs = references(&fields(modifier)?)?;
    let [gizmo, center, params] = refs.as_slice() else {
        return Err("Missing MAX Taper references".into());
    };
    let params = scene.get(*params)?;
    if scene.guid(params) != Some(8) {
        return Err("Unsupported MAX Taper parameter block".into());
    }
    let slots = inline_parameters::<8>(params)?;
    let number = |slot: usize, name: &str| {
        slots[slot]
            .map(f32::from_bits)
            .filter(|value| value.is_finite())
            .map(f64::from)
            .ok_or_else(|| format!("Missing or animated MAX Taper {name}"))
    };
    let amount = number(0, "amount")?;
    let curve = number(1, "curve")?;
    let curved = if curve == 1.0 && amount == 0.0 {
        true
    } else if curve == 0.0 {
        false
    } else {
        return Err("MAX Taper curves are not supported".into());
    };
    if !curved && amount.abs() < 1e-6 {
        return Ok(());
    }
    if slots[2] != Some(2) {
        return Err("Unsupported MAX Taper primary axis".into());
    }
    if slots[3] != Some(2) {
        return Err("Unsupported MAX Taper effect axis".into());
    }
    if slots[4] != Some(0) {
        return Err("MAX Taper symmetry is not supported".into());
    }
    if slots[5] != Some(0) {
        return Err("MAX Taper limits are not supported".into());
    }

    // User-transformed Taper gizmos need a separately validated SimpleMod
    // composition. Require the saved default gizmo and center, as for Bend.
    let placement = prs_transform(scene, *gizmo)?;
    let center = point(&control_values(
        scene,
        *center,
        &[0x2008, 0x442312],
        &[0x2503],
    )?)?;
    if placement.linear != Transform::IDENTITY.linear
        || placement.translation != Vec3::ZERO
        || center != Vec3::ZERO
    {
        return Err("Unsupported non-default MAX Taper gizmo or center".into());
    }
    let app = fields(application)?;
    if curved {
        require_empty_taper_local_data(application, "MAX Taper")?;
    } else if value(&app, 0x2512).is_some() {
        return Err("Unsupported MAX Taper modifier-local data".into());
    }
    let context = modifier_context(value(&app, 0x2510).ok_or("Missing MAX Taper context")?)?;
    if curved {
        let output_application =
            curved_output.ok_or("Missing MAX Taper curved UVW Map context")?;
        require_identity_application(application, "MAX Taper")?;
        require_empty_taper_local_data(output_application, "UVW Map")?;
        require_identity_application(output_application, "UVW Map")?;
        let input_bounds = application_bbox(application, "MAX Taper")?;
        let height = require_curved_taper_input(mesh, input_bounds)?;
        let to_object = context.inverse()?;
        for vertex in &mut mesh.verts {
            let p = context.apply(*vertex);
            // The observed curve=1, amount=0 ramp scales both lateral axes
            // while preserving the longitudinal coordinate.
            let t = p.z / height;
            let scale = 1.0 + curve * t * (1.0 - t);
            if !scale.is_finite() || scale <= 0.0 {
                return Err("MAX Taper produced a nonpositive scale".into());
            }
            let position = to_object.apply(Vec3::new(p.x * scale, p.y * scale, p.z));
            if ![position.x, position.y, position.z]
                .iter()
                .all(|value| value.is_finite())
            {
                return Err("MAX Taper produced a non-finite point".into());
            }
            *vertex = position;
        }
        let expected = point_bbox(&mesh.verts).ok_or("Curved MAX Taper output is empty")?;
        let output_bounds = application_bbox(output_application, "UVW Map")?;
        if !curved_taper_bbox_close(expected, output_bounds) {
            return Err(
                "Curved MAX Taper output bounds do not match the saved UVW Map context".into(),
            );
        }
        return Ok(());
    }
    let bounds = floats(value(&app, 0x2511).ok_or("Missing MAX Taper bounds")?)?;
    let [_, _, z0, _, _, z1] = bounds.as_slice() else {
        return Err("Invalid MAX Taper bounds".into());
    };
    let height = z1 - z0;
    if height <= 1e-9 {
        return Err("Empty MAX Taper bounds".into());
    }
    let to_object = context.inverse()?;
    for vertex in &mut mesh.verts {
        let p = context.apply(*vertex);
        // Primary Z keeps its longitudinal coordinate. The combined lateral
        // effect axis scales both X and Y by the same linear factor.
        let scale = 1.0 + amount * p.z / height;
        if !scale.is_finite() || scale <= 0.0 {
            return Err("MAX Taper produced a nonpositive scale".into());
        }
        let position = to_object.apply(Vec3::new(p.x * scale, p.y * scale, p.z));
        if ![position.x, position.y, position.z]
            .iter()
            .all(|value| value.is_finite())
        {
            return Err("MAX Taper produced a non-finite point".into());
        }
        *vertex = position;
    }
    Ok(())
}

/// The observed curved Taper is accepted only for the exact top-first
/// UVW Map -> Taper -> Extrude stack on a procedural Circle. The following
/// UVW Map application supplies the saved output bounds.
fn curved_taper_output_application<'a, 'b>(
    scene: &Scene<'_>,
    base: &Chunk<'_>,
    stack: &'b [StackModifier<'a>],
    entry: &StackModifier<'a>,
) -> Option<&'b Chunk<'a>> {
    if scene.guid(base) != Some(0x1999) || stack.len() != 3 {
        return None;
    }
    let guid = |entry: &StackModifier<'a>| {
        scene
            .get(entry.reference)
            .ok()
            .and_then(|record| scene.guid(record))
    };
    if guid(&stack[0]) == Some(UVW_MAP)
        && guid(&stack[1]) == Some(0x20)
        && guid(&stack[2]) == Some(EXTRUDE_MODIFIER)
        && stack[1].reference == entry.reference
    {
        stack[0].application.as_ref()
    } else {
        None
    }
}

fn require_empty_taper_local_data(
    application: &Chunk<'_>,
    label: &str,
) -> Result<(), String> {
    let app = fields(application)?;
    if app
        .iter()
        .filter(|field| field.id == 0x2512)
        .any(|field| !field.payload.is_empty())
    {
        return Err(format!("Unsupported {label} modifier-local data"));
    }
    Ok(())
}

const CURVED_TAPER_RINGS: usize = 6;

fn curved_taper_bbox_close(actual: [f64; 6], saved: [f64; 6]) -> bool {
    let span = (saved[3] - saved[0])
        .abs()
        .max((saved[4] - saved[1]).abs())
        .max((saved[5] - saved[2]).abs())
        .max(1.0);
    let tolerance = 1e-6 * span;
    actual
        .iter()
        .zip(saved)
        .all(|(actual, saved)| (actual - saved).abs() <= tolerance)
}

/// Recognizes the observed five-segment Extrude of a closed positive Circle:
/// six equidistant rings at Z=0..height with one shared radius.
fn require_curved_taper_input(mesh: &PolyMesh, bounds: [f64; 6]) -> Result<f64, String> {
    let [_, _, z0, _, _, z1] = bounds;
    let height = z1 - z0;
    if height <= 1e-9 {
        return Err("Empty MAX Taper bounds".into());
    }
    let tolerance = 1e-6 * height.max(1.0);
    if z0.abs() > tolerance {
        return Err("Curved MAX Taper input must start at Z=0".into());
    }
    let actual = point_bbox(&mesh.verts).ok_or("Curved MAX Taper input is empty")?;
    if !curved_taper_bbox_close(actual, bounds) {
        return Err("Curved MAX Taper input bounds do not match the saved context".into());
    }
    let ring_size = mesh.verts.len() / CURVED_TAPER_RINGS;
    if ring_size < 3 || mesh.verts.len() != ring_size * CURVED_TAPER_RINGS {
        return Err("Curved MAX Taper input must have six closed rings".into());
    }
    let step = std::f64::consts::TAU / ring_size as f64;
    let mut circle_radius: Option<f64> = None;
    for (ring_index, ring) in mesh.verts.chunks_exact(ring_size).enumerate() {
        let expected_z = height * ring_index as f64 / (CURVED_TAPER_RINGS - 1) as f64;
        let z = ring[0].z;
        if (z - expected_z).abs() > tolerance {
            return Err("Curved MAX Taper input rings must be equidistant".into());
        }
        let mut radius = 0.0;
        for (index, vertex) in ring.iter().enumerate() {
            if (vertex.z - z).abs() > tolerance {
                return Err("Curved MAX Taper input ring is not planar".into());
            }
            let current = (vertex.x * vertex.x + vertex.y * vertex.y).sqrt();
            if current <= tolerance {
                return Err("Curved MAX Taper input ring is degenerate".into());
            }
            if index == 0 {
                radius = current;
            } else if (current - radius).abs() > 1e-6 * radius.max(1.0) {
                return Err("Curved MAX Taper input ring is not a circle".into());
            }
            let next = ring[(index + 1) % ring_size];
            let gap = (next.y.atan2(next.x) - vertex.y.atan2(vertex.x))
                .rem_euclid(std::f64::consts::TAU);
            if (gap - step).abs() > 1e-6 {
                return Err("Curved MAX Taper input circle must be closed and positive".into());
            }
        }
        if let Some(expected_radius) = circle_radius {
            if (radius - expected_radius).abs() > 1e-6 * expected_radius.max(1.0) {
                return Err("Curved MAX Taper input rings must share one radius".into());
            }
        } else {
            circle_radius = Some(radius);
        }
    }
    Ok(height)
}

const FFD_2X2X2: u64 = 0x2cd10bd021325596;
const FFD_3X3X3: u64 = 0x2cd10bd921325596;
const FFD_4X4X4: u64 = 0x2cd10bd821325596;
const RECTANGLE: u64 = 0x1065;
const NGON: u64 = 0x1050;
const EXTRUDE_MODIFIER: u64 = 0xa0;
const UVW_MAP: u64 = 0xf72b1;
// This Unwrap UVW version stores native data that this converter cannot
// decode yet. A final whole-object UVW Map can regenerate every corner.
const UNWRAP_UVW: u64 = 0x72ba4e1f02df2e3a;

fn ffd_basis(size: usize, t: f64) -> [f64; 4] {
    let u = 1.0 - t;
    match size {
        2 => [u, t, 0.0, 0.0],
        3 => [u * u, 2.0 * u * t, t * t, 0.0],
        4 => [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t],
        _ => unreachable!("Unsupported FFD lattice size"),
    }
}

fn ffd_lattice_point(points: &[Vec3], size: usize, p: Vec3) -> Vec3 {
    let wx = ffd_basis(size, p.x);
    let wy = ffd_basis(size, p.y);
    let wz = ffd_basis(size, p.z);
    let mut result = Vec3::ZERO;
    // The saved lattice varies Z fastest, then Y, then X.
    for (slab, &x) in points.chunks_exact(size * size).zip(&wx) {
        for (row, &y) in slab.chunks_exact(size).zip(&wy) {
            for (&point, &z) in row.iter().zip(&wz) {
                result = result + point * (x * y * z);
            }
        }
    }
    result
}

fn apply_ffd(
    scene: &Scene<'_>,
    modifier: &Chunk<'_>,
    application: &Chunk<'_>,
    mesh: &mut PolyMesh,
    size: usize,
) -> Result<(), String> {
    let parts = fields(modifier)?;
    let refs = words(value(&parts, 0x2035).ok_or("Missing MAX FFD references")?)?;
    let [_, 0, lattice, 1, params, 2, controller] = refs.as_slice() else {
        return Err("Unsupported MAX FFD references".into());
    };
    let controller = scene.get(*controller)?;
    if scene.guid(controller) != Some(0xd9c20ff)
        || value(&fields(controller)?, 0x2035) != Some(&64_u32.to_le_bytes())
    {
        return Err("Unsupported animated MAX FFD control points".into());
    }
    let placement = prs_transform(scene, *lattice)?;
    if placement.linear != Transform::IDENTITY.linear || placement.translation != Vec3::ZERO {
        return Err("Unsupported non-default MAX FFD lattice transform".into());
    }
    let params = scene.get(*params)?;
    if scene.guid(params) != Some(0x82) {
        return Err("Unsupported MAX FFD parameter block".into());
    }
    let params = fields(params)?;
    // The two observed ParamBlock2 layouts store the static deformType in
    // slot 2. Autodesk documents 0 as Only In Volume and 1 as All Vertices.
    let mut modes = params
        .iter()
        .filter(|chunk| matches!(chunk.id, 0x000a | 0x100e) && chunk.payload.starts_with(&[2, 0]));
    let mode = modes.next().ok_or("Missing MAX FFD deform mode")?;
    if modes.next().is_some() {
        return Err("Duplicate MAX FFD deform mode".into());
    }
    let mode = match (mode.id, mode.payload) {
        (0x000a, [2, 0, 1, 0, 0, 0, 0, 0, 0x92, 0, 0x40, a, b, c, d])
        | (
            0x100e,
            [
                2,
                0,
                1,
                0,
                0,
                0,
                0,
                0,
                0x92,
                0,
                0,
                0,
                0,
                0,
                0x40,
                a,
                b,
                c,
                d,
            ],
        ) => u32::from_le_bytes([*a, *b, *c, *d]),
        _ => return Err("Unsupported or animated MAX FFD deform mode".into()),
    };
    if mode > 1 {
        return Err("Unsupported MAX FFD deform mode".into());
    }
    let raw = floats(value(&parts, 0x0200).ok_or("Missing MAX FFD control points")?)?;
    let offsets = floats(value(&parts, 0x0400).ok_or("Missing MAX FFD source lattice offsets")?)?;
    let coordinates = 3 * size.pow(3);
    if raw.len() != coordinates || offsets.len() != coordinates || offsets.iter().any(|&n| n != 0.0)
    {
        return Err("Unsupported MAX FFD source lattice or control point count".into());
    }
    let points = raw
        .chunks_exact(3)
        .map(point)
        .collect::<Result<Vec<_>, _>>()?;
    let app = fields(application)?;
    if value(&app, 0x2512).is_some() {
        return Err("Unsupported MAX FFD modifier-local data".into());
    }
    let context = modifier_context(value(&app, 0x2510).ok_or("Missing MAX FFD context")?)?;
    let bounds = floats(value(&app, 0x2511).ok_or("Missing MAX FFD bounds")?)?;
    let [x0, y0, z0, x1, y1, z1] = bounds.as_slice() else {
        return Err("Invalid MAX FFD bounds".into());
    };
    let span = [x1 - x0, y1 - y0, z1 - z0];
    if span.iter().any(|&length| length <= 1e-9) {
        return Err("Degenerate MAX FFD bounds".into());
    }
    let from_unit = Transform {
        linear: [
            [span[0], 0.0, 0.0],
            [0.0, span[1], 0.0],
            [0.0, 0.0, span[2]],
        ],
        translation: Vec3::new(*x0, *y0, *z0),
    };
    let to_object = context.inverse()?.compose(from_unit);
    let to_unit = to_object.inverse()?;
    for vertex in &mut mesh.verts {
        let p = to_unit.apply(*vertex);
        // Allow round-off at the saved float32 bounds. Never clamp points,
        // since All Vertices extends the same polynomial outside the box.
        if mode == 0
            && [p.x, p.y, p.z]
                .iter()
                .any(|x| !(-1e-5..=1.0 + 1e-5).contains(x))
        {
            continue;
        }
        let position = to_object.apply(ffd_lattice_point(&points, size, p));
        if ![position.x, position.y, position.z]
            .iter()
            .all(|x| x.is_finite())
        {
            return Err("MAX FFD produced a non-finite point".into());
        }
        *vertex = position;
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Projection {
    Planar,
    Box,
    Cylindrical { cap: bool },
}

struct UvwMap {
    projection: Projection,
    object_to_gizmo: Transform,
    tile: [f64; 2],
    flip: [bool; 2],
}

impl UvwMap {
    fn read(
        scene: &Scene<'_>,
        modifier: &Chunk<'_>,
        application: &Chunk<'_>,
    ) -> Result<Self, String> {
        let refs = references(&fields(modifier)?)?;
        let [gizmo, params, ..] = refs.as_slice() else {
            return Err("Missing UVW Map references".into());
        };
        let params = scene.get(*params)?;
        if scene.guid(params) != Some(0x0008) {
            return Err("Unsupported UVW Map parameter block".into());
        }
        let slots = inline_parameters::<16>(params)?;
        let projection = match slots[0] {
            Some(0) => Projection::Planar,
            Some(1) => Projection::Cylindrical {
                cap: match slots[7] {
                    Some(0) => false,
                    Some(1) => true,
                    _ => return Err("Unsupported UVW Map cylinder cap flag".into()),
                },
            },
            Some(4) => Projection::Box,
            _ => return Err("Unsupported UVW Map projection".into()),
        };
        if slots[8] != Some(0) {
            return Err("UVW Map does not target texture channel 1".into());
        }
        let number = |slot: usize| {
            slots[slot]
                .map(|bits| f64::from(f32::from_bits(bits)))
                .filter(|value| value.is_finite())
                .ok_or("Missing or animated UVW Map parameter")
        };
        let alignment = match slots[12] {
            Some(0) => [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
            Some(1) => [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
            Some(2) => Transform::IDENTITY.linear,
            _ => return Err("Unsupported UVW Map alignment".into()),
        };
        let icon = Transform {
            linear: match projection {
                Projection::Cylindrical { .. } => {
                    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
                }
                _ => [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
            },
            ..Transform::IDENTITY
        };
        let size = [
            number(10)?,
            number(9)?,
            match projection {
                Projection::Planar => 1.0,
                Projection::Box | Projection::Cylindrical { .. } => number(11)?,
            },
        ]
        .map(|dimension| {
            if dimension.abs() < 1e-12 {
                1.0
            } else {
                dimension
            }
        });
        let context = value(&fields(application)?, 0x2510)
            .map(modifier_context)
            .transpose()?
            .unwrap_or(Transform::IDENTITY);
        let gizmo = if *gizmo == u32::MAX {
            Transform::IDENTITY
        } else {
            prs_transform(scene, *gizmo)?
        };
        let object_to_gizmo = gizmo
            .compose(icon)
            .compose(Transform {
                linear: alignment,
                ..Transform::IDENTITY
            })
            .compose(Transform::scale(&size)?)
            .inverse()?
            .compose(context);
        Ok(Self {
            projection,
            object_to_gizmo,
            tile: [number(1)?, number(2)?],
            flip: match (slots[4], slots[5]) {
                (Some(u @ 0..=1), Some(v @ 0..=1)) => [u != 0, v != 0],
                _ => return Err("Unsupported UVW Map flip flags".into()),
            },
        })
    }

    fn apply(&self, mesh: &mut PolyMesh) -> Result<(), String> {
        let points: Vec<_> = mesh
            .verts
            .iter()
            .map(|&point| self.object_to_gizmo.apply(point))
            .collect();
        let mut mapped = Vec::with_capacity(mesh.faces.len());
        for face in &mesh.faces {
            let mut normal = Vec3::new(0.0, 0.0, 0.0);
            if matches!(
                self.projection,
                Projection::Box | Projection::Cylindrical { cap: true }
            ) {
                let origin = points[face.verts[0]];
                for edge in face.verts[1..].windows(2) {
                    normal = normal + (points[edge[0]] - origin).cross(points[edge[1]] - origin);
                }
            }
            let (x, y, z) = (normal.x.abs(), normal.y.abs(), normal.z.abs());
            let mut corners = Vec::with_capacity(face.verts.len());
            let azimuth = |p: Vec3| p.y.atan2(p.x) / std::f64::consts::TAU;
            let start_u = if matches!(self.projection, Projection::Cylindrical { .. }) {
                azimuth(points[face.verts[0]])
            } else {
                0.0
            };
            for &corner in &face.verts {
                let p = points[corner];
                let (u, v) = match self.projection {
                    Projection::Planar => (p.x, p.y),
                    Projection::Box if x >= y && x >= z => (p.y * normal.x.signum(), p.z),
                    Projection::Box if y >= z => (-p.x * normal.y.signum(), p.z),
                    Projection::Box => (p.x * normal.z.signum(), p.y),
                    Projection::Cylindrical { cap: true } if z > x.max(y) => {
                        (p.x * normal.z.signum(), p.y)
                    }
                    Projection::Cylindrical { .. } => {
                        let u = azimuth(p);
                        let delta = u - start_u;
                        // Adjacent corners should sample across the repeat boundary.
                        let unwrap = if delta.abs() > 0.5 {
                            delta.signum()
                        } else {
                            0.0
                        };
                        (u - unwrap, p.z)
                    }
                };
                let uv = [u + 0.5, v + 0.5];
                let [u, v] = [0, 1].map(|axis| {
                    let coord = if self.flip[axis] {
                        1.0 - uv[axis]
                    } else {
                        uv[axis]
                    };
                    coord * self.tile[axis]
                });
                // MAX uses a bottom-left texture origin; GLB uses top-left.
                let uv = [u as f32, (1.0 - v) as f32];
                if uv.iter().any(|value| !value.is_finite()) {
                    return Err("Non-finite projected MAX texture coordinate".into());
                }
                corners.push(uv);
            }
            mapped.push(corners);
        }
        for (face, corners) in mesh.faces.iter_mut().zip(mapped) {
            face.uvs = corners;
        }
        Ok(())
    }
}

const UVW_MAP_CONTEXT: u16 = 0x2510;
const UVW_MAP_BOUNDS: u16 = 0x2511;
const UVW_MAP_WHOLE_OBJECT: u16 = 0x2513;
const UVW_MAP_CONTEXT_BYTES: usize = 52;
const UVW_MAP_BOUNDS_BYTES: usize = 24;
const UVW_MAP_WHOLE_OBJECT_FLAG: u32 = 0x40000;

/// The only saved whole-object UVW Map application seen so far contains an
/// context matrix, a bounding box and the observed scope flag. Any
/// subobject selection (0x2512) or extra chunk needs a native comparison.
fn require_whole_object_uvw_application(application: &Chunk<'_>) -> Result<(), String> {
    let app = fields(application)?;
    let [context, bounds, scope] = app.as_slice() else {
        return Err("Unsupported MAX UVW Map application context".into());
    };
    if context.id != UVW_MAP_CONTEXT
        || context.is_container
        || context.payload.len() != UVW_MAP_CONTEXT_BYTES
        || bounds.id != UVW_MAP_BOUNDS
        || bounds.is_container
        || bounds.payload.len() != UVW_MAP_BOUNDS_BYTES
        || scope.id != UVW_MAP_WHOLE_OBJECT
        || scope.is_container
        || scope.payload != UVW_MAP_WHOLE_OBJECT_FLAG.to_le_bytes().as_slice()
    {
        return Err("Unsupported MAX UVW Map application context".into());
    }
    Ok(())
}

fn apply_whole_object_uvw_map(
    scene: &Scene<'_>,
    modifier: &Chunk<'_>,
    application: &Chunk<'_>,
    mesh: &mut PolyMesh,
) -> Result<(), String> {
    require_whole_object_uvw_application(application)?;
    UvwMap::read(scene, modifier, application)?.apply(mesh)
}

fn counted_rows(data: &[u8], width: usize) -> Result<&[u8], String> {
    let count = word(data).ok_or("Missing MAX mesh record count")? as usize;
    let rows = &data[4..];
    if count.checked_mul(width) != Some(rows.len()) {
        return Err("MAX mesh record count does not match payload".into());
    }
    Ok(rows)
}

fn mesh_indices(row: &[u8]) -> [usize; 3] {
    [0, 4, 8].map(|offset| u32::from_le_bytes(row[offset..offset + 4].try_into().unwrap()) as usize)
}

fn mesh_point(row: &[u8]) -> Result<Vec3, String> {
    let [x, y, z] = [0, 4, 8].map(|offset| {
        f64::from(f32::from_le_bytes(
            row[offset..offset + 4].try_into().unwrap(),
        ))
    });
    if [x, y, z].iter().all(|value| value.is_finite()) {
        Ok(Vec3::new(x, y, z))
    } else {
        Err("Non-finite MAX mesh point".into())
    }
}

fn mesh_points(data: &[u8]) -> Result<Vec<Vec3>, String> {
    counted_rows(data, 12)?
        .chunks_exact(12)
        .map(mesh_point)
        .collect()
}

fn editable_mesh_uvs(
    parts: &[Chunk<'_>],
    face_count: usize,
) -> Result<Option<(Vec<Vec3>, Vec<[usize; 3]>)>, String> {
    let mut coords = value(parts, 0x0916);
    let mut faces = value(parts, 0x0918);
    let mut numbered = false;
    let mut channel = None;
    for part in parts {
        match part.id {
            0x0959 => channel = word(part.payload),
            0x2394 if channel == Some(1) => {
                numbered = true;
                coords = Some(part.payload);
                faces = None;
            }
            0x2396 if channel == Some(1) => faces = Some(part.payload),
            _ => {}
        }
    }
    match (coords, faces) {
        (None, None) => Ok(None),
        (Some(coords), Some(faces)) => {
            let vertices = mesh_points(coords)?;
            let rows = if !numbered && faces.len() == face_count * 12 {
                faces
            } else {
                counted_rows(faces, 12)?
            };
            let indices: Vec<_> = rows.chunks_exact(12).map(mesh_indices).collect();
            if indices.len() != face_count || indices.iter().flatten().any(|&i| i >= vertices.len())
            {
                return Err("MAX texture faces do not match the mesh".into());
            }
            Ok(Some((vertices, indices)))
        }
        _ => Err("Incomplete MAX texture channel 1".into()),
    }
}

fn editable_mesh(record: &Chunk<'_>, name: &str) -> Result<PolyMesh, String> {
    let wrapper = fields(record)?;
    let geometry = value(&wrapper, 0x08fe).ok_or("Missing Editable Mesh geometry")?;
    let parts = chunks(geometry)?;
    decode_editable_mesh(&parts, name)
}

fn decode_editable_mesh(parts: &[Chunk<'_>], name: &str) -> Result<PolyMesh, String> {
    let points = mesh_points(value(parts, 0x0914).ok_or("Missing Editable Mesh vertices")?)?;
    let faces = counted_rows(
        value(parts, 0x0912).ok_or("Missing Editable Mesh faces")?,
        20,
    )?;
    let uv = match editable_mesh_uvs(parts, faces.len() / 20) {
        Ok(uv) => uv,
        Err(error) => {
            eprintln!("WARNING: {name}: stored UVs skipped: {error}");
            None
        }
    };
    let vertex_count = points.len();
    let mut mesh = PolyMesh::new();
    mesh.verts = points;
    let mut skipped = 0;
    for (index, row) in faces.chunks_exact(20).enumerate() {
        let [a, b, c] = mesh_indices(row);
        if a >= vertex_count || b >= vertex_count || c >= vertex_count || a == b || b == c || c == a
        {
            skipped += 1;
            continue;
        }
        let face = mesh.add_face(vec![a, b, c], 0, None);
        mesh.faces[face].smoothing =
            Some(u32::from_le_bytes(row[12..16].try_into().unwrap()));
        if let Some((vertices, indices)) = &uv {
            mesh.faces[face].uvs = indices[index]
                .map(|i| {
                    let vertex = vertices[i];
                    [vertex.x as f32, (1.0 - vertex.y) as f32]
                })
                .to_vec();
        }
    }
    if mesh.faces.is_empty() {
        return Err("Editable Mesh has no valid triangles".into());
    }
    if skipped != 0 {
        eprintln!("WARNING: {name}: skipped {skipped} invalid Editable Mesh triangles");
    }
    Ok(mesh)
}

fn take_poly_data<'a>(source: &mut &'a [u8], size: usize) -> Result<&'a [u8], String> {
    let (value, rest) = source
        .split_at_checked(size)
        .ok_or("Truncated MAX polygon record")?;
    *source = rest;
    Ok(value)
}

fn poly_indices(source: &mut &[u8]) -> Result<Vec<usize>, String> {
    let count = word(take_poly_data(source, 4)?).ok_or("Missing MAX polygon degree")? as usize;
    if !(3..=1024).contains(&count) {
        return Err("Unsupported MAX polygon degree".into());
    }
    Ok(take_poly_data(source, count * 4)?
        .chunks_exact(4)
        .map(|index| u32::from_le_bytes(index.try_into().unwrap()) as usize)
        .collect())
}

fn editable_poly_uvs(
    parts: &[Chunk<'_>],
    mesh: &mut PolyMesh,
    source_degrees: &[usize],
    kept: &[usize],
) -> Result<(), String> {
    let Some(start) = parts
        .iter()
        .position(|field| field.id == 0x0124 && word(field.payload) == Some(1))
    else {
        return Ok(());
    };
    let end = parts[start + 1..]
        .iter()
        .position(|field| field.id == 0x0124)
        .map_or(parts.len(), |next| start + 1 + next);
    let channel = &parts[start + 1..end];
    let vertices = mesh_points(value(channel, 0x0128).ok_or("Missing MAX polygon UV points")?)?;
    let mut faces = value(channel, 0x012b).ok_or("Missing MAX polygon UV indices")?;
    let mut next_face = 0;
    for (source_index, &degree) in source_degrees.iter().enumerate() {
        let indices = poly_indices(&mut faces)?;
        if indices.len() != degree || indices.iter().any(|&index| index >= vertices.len()) {
            return Err("MAX polygon UVs do not match mesh corners".into());
        }
        if kept.get(next_face) == Some(&source_index) {
            mesh.faces[next_face].uvs = indices
                .iter()
                .map(|&index| {
                    let point = vertices[index];
                    [point.x as f32, (1.0 - point.y) as f32]
                })
                .collect();
            next_face += 1;
        }
    }
    if !faces.is_empty() {
        return Err("Too many MAX polygon UV face records".into());
    }
    Ok(())
}

fn editable_poly(record: &Chunk<'_>, name: &str) -> Result<PolyMesh, String> {
    let object = fields(record)?;
    let parts = chunks(value(&object, 0x08fe).ok_or("Missing Editable Poly geometry")?)?;
    decode_editable_poly(&parts, name)
}

fn decode_editable_poly(parts: &[Chunk<'_>], name: &str) -> Result<PolyMesh, String> {
    let vertices = counted_rows(
        value(parts, 0x0100).ok_or("Missing Editable Poly vertices")?,
        16,
    )?;
    let mut mesh = PolyMesh::new();
    mesh.verts.reserve(vertices.len() / 16);
    for row in vertices.chunks_exact(16) {
        // The word before the coordinates can repeat. Faces use record order.
        mesh.add_vert(mesh_point(&row[4..])?);
    }
    let mut kept = Vec::new();
    let mut degrees = Vec::new();
    let mut add_face = |indices: Vec<usize>, smoothing: Option<u32>| {
        let degree = indices.len();
        if indices.iter().all(|&index| index < mesh.verts.len()) {
            let mut unique = indices.clone();
            unique.sort_unstable();
            unique.dedup();
            if unique.len() == indices.len() {
                kept.push(degrees.len());
                let face = mesh.add_face(indices, 0, None);
                mesh.faces[face].smoothing = smoothing;
            }
        }
        degrees.push(degree);
    };
    if let Some(mut records) = value(parts, 0x011a) {
        let advertised = word(take_poly_data(&mut records, 4)?)
            .ok_or("Missing Editable Poly face count")? as usize;
        if advertised > records.len() / 18 {
            return Err("Editable Poly face count exceeds its payload".into());
        }
        for _ in 0..advertised {
            let indices = poly_indices(&mut records)?;
            let flags = u16::from_le_bytes(take_poly_data(&mut records, 2)?.try_into().unwrap());
            if flags & !0x39 != 0 {
                return Err(format!("Unsupported Editable Poly face flags {flags:#x}"));
            }
            if flags & 1 != 0 {
                take_poly_data(&mut records, 4)?;
            }
            if flags & 8 != 0 {
                take_poly_data(&mut records, 2)?;
            }
            // The optional 32-bit payload is the complete smoothing mask. A
            // missing field stays `None`; an explicit zero stays `Some(0)`.
            let smoothing = if flags & 16 != 0 {
                Some(word(take_poly_data(&mut records, 4)?).ok_or("Missing Editable Poly smoothing mask")?)
            } else {
                None
            };
            if flags & 32 != 0 {
                take_poly_data(&mut records, (indices.len() - 3) * 8)?;
            }
            add_face(indices, smoothing);
        }
        if !records.is_empty() {
            return Err("Editable Poly face count does not match its payload".into());
        }
    } else {
        for face in parts
            .iter()
            .filter(|field| field.id == 0x0118 && field.is_container)
        {
            let corners = fields(face)?;
            let mut indices =
                value(&corners, 0x0110).ok_or("Missing Editable Poly face indices")?;
            let face = poly_indices(&mut indices)?;
            if !indices.is_empty() {
                return Err("Unexpected data after Editable Poly face indices".into());
            }
            // Sparse face chunks do not carry the optional smoothing payload.
            add_face(face, None);
        }
    }
    if mesh.faces.is_empty() {
        return Err("Editable Poly has no supported polygon records".into());
    }
    if let Err(error) = editable_poly_uvs(parts, &mut mesh, &degrees, &kept) {
        // Preserve geometry but avoid mixing stored UVs with generated fallback.
        for face in &mut mesh.faces {
            face.uvs.clear();
        }
        eprintln!("WARNING: {name}: stored UVs skipped: {error}");
    }
    if degrees.len() != kept.len() {
        eprintln!(
            "WARNING: {name}: skipped {} invalid Editable Poly faces",
            degrees.len() - kept.len()
        );
    }
    Ok(mesh)
}

const EDIT_MESH: u64 = 0x50;

fn edit_mesh_delta<'a>(application: &Chunk<'a>) -> Result<Vec<Chunk<'a>>, String> {
    let app = fields(application)?;
    let local = chunks(value(&app, 0x2512).ok_or("Missing Edit Mesh local data")?)?;
    if local
        .iter()
        .any(|field| !matches!(field.id, 0x2740 | 0x4000))
        || local.iter().filter(|field| field.id == 0x4000).count() != 1
    {
        return Err("Unsupported Edit Mesh local operations".into());
    }
    chunks(value(&local, 0x4000).ok_or("Missing Edit Mesh delta")?)
}

fn edit_mesh_bitfield<'a>(record: &Chunk<'a>) -> Result<(usize, &'a [u8]), String> {
    let parts = fields(record)?;
    let [bits] = parts.as_slice() else {
        return Err("Invalid Edit Mesh bitfield record".into());
    };
    if bits.id != 0x2700 || bits.is_container {
        return Err("Missing Edit Mesh bitfield".into());
    }
    let len = word(bits.payload).ok_or("Missing Edit Mesh bit count")? as usize;
    let data = &bits.payload[4..];
    if data.len() != len.div_ceil(8) && data.len() != len.div_ceil(32) * 4 {
        return Err("Invalid Edit Mesh bitfield length".into());
    }
    Ok((len, data))
}

fn edit_mesh_deleted<'a>(record: Option<&Chunk<'a>>, count: usize) -> Result<&'a [u8], String> {
    let Some(record) = record else {
        return Ok(&[]);
    };
    let (len, bits) = edit_mesh_bitfield(record)?;
    if len != count {
        return Err("Edit Mesh deletion mask does not match input topology".into());
    }
    Ok(bits)
}

fn bit_is_set(bits: &[u8], index: usize) -> bool {
    bits.get(index / 8)
        .is_some_and(|byte| byte & (1 << (index % 8)) != 0)
}

fn apply_edit_mesh(
    application: &Chunk<'_>,
    mesh: &mut PolyMesh,
    stored_vertex_order: bool,
    stored_triangle_order: bool,
    extrusion_ring_width: Option<usize>,
) -> Result<(), String> {
    let delta = edit_mesh_delta(application)?;
    let mut seen = std::collections::BTreeSet::new();
    let mut channels = std::collections::BTreeSet::new();
    let count = |chunk: &Chunk<'_>| match chunk.payload {
        [a, b, c, d] if !chunk.is_container => Some(u32::from_le_bytes([*a, *b, *c, *d]) as usize),
        _ => None,
    };
    let [first, second, ..] = delta.as_slice() else {
        return Err("Missing Edit Mesh input counts".into());
    };
    let nverts = count(first)
        .filter(|_| first.id == 0x0100)
        .ok_or("Invalid Edit Mesh input vertex count")?;
    let nfaces = count(second)
        .filter(|_| second.id == 0x0110)
        .ok_or("Invalid Edit Mesh input face count")?;
    let mut entries = delta.iter();
    while let Some(chunk) = entries.next() {
        if chunk.id != 0x0320 && !seen.insert(chunk.id) {
            return Err("Duplicate Edit Mesh delta record".into());
        }
        match chunk.id {
            0x0100 | 0x0110 | 0x0140 | 0x0170 | 0x0270 => {}
            0x0300 if count(chunk).is_some_and(|n| n <= 100) => {}
            0x0320 => {
                let channel = count(chunk)
                    .filter(|&n| n < 100)
                    .ok_or("Unsupported Edit Mesh UV channel index")?;
                if !channels.insert(channel) {
                    return Err("Duplicate Edit Mesh UV channel".into());
                }
                let map_verts = entries.next().filter(|field| field.id == 0x0324);
                let map_faces = entries.next().filter(|field| field.id == 0x0328);
                if map_verts.and_then(count).is_none() || map_faces.and_then(count) != Some(nfaces)
                {
                    return Err("Invalid Edit Mesh map input counts".into());
                }
            }
            0x0400 | 0x0410 | 0x0420 => {
                edit_mesh_bitfield(chunk)?;
            }
            id => return Err(format!("Unsupported Edit Mesh delta record {id:#x}")),
        }
    }

    let moves = value(&delta, 0x0140)
        .map(|data| counted_rows(data, 16))
        .transpose()?
        .unwrap_or_default();
    let deleted_vertices =
        edit_mesh_deleted(delta.iter().find(|field| field.id == 0x0170), nverts)?;
    let deleted_faces = edit_mesh_deleted(delta.iter().find(|field| field.id == 0x0270), nfaces)?;
    let matches_topology = nverts == mesh.verts.len()
        && nfaces
            == mesh
                .faces
                .iter()
                .map(|face| face.verts.len().saturating_sub(2))
                .sum::<usize>();
    let deleting = (!deleted_faces.is_empty() && (0..nfaces).any(|i| bit_is_set(deleted_faces, i)))
        || (!deleted_vertices.is_empty() && (0..nverts).any(|i| bit_is_set(deleted_vertices, i)));
    let can_translate =
        !stored_vertex_order && !deleting && nverts != 0 && moves.len() / 16 == nverts;
    if !matches_topology && !can_translate {
        return Err("Edit Mesh delta does not match input topology".into());
    }
    let keep_face = |index: usize, vertices: &[usize]| {
        !bit_is_set(deleted_faces, index)
            && vertices.iter().all(|&v| !bit_is_set(deleted_vertices, v))
    };
    if deleting {
        if !stored_triangle_order || mesh.faces.len() != nfaces {
            return Err("Edit Mesh deletions require stored triangle order".into());
        }
        if !mesh
            .faces
            .iter()
            .enumerate()
            .any(|(index, face)| keep_face(index, &face.verts))
        {
            return Err("Edit Mesh removes every triangle".into());
        }
    }
    let mut offsets = Vec::with_capacity(moves.len() / 16);
    let mut vertices_seen = vec![false; nverts];
    for row in moves.chunks_exact(16) {
        let index = word(row).ok_or("Missing Edit Mesh vertex index")? as usize;
        let first_move = vertices_seen
            .get_mut(index)
            .ok_or("Edit Mesh vertex index out of range")?;
        if std::mem::replace(first_move, true) {
            return Err("Duplicate Edit Mesh vertex index".into());
        }
        offsets.push((index, mesh_point(&row[4..])?));
    }

    if stored_vertex_order {
        for (index, offset) in offsets {
            mesh.verts[index] = mesh.verts[index] + offset;
        }
    } else if let Some(width) = extrusion_ring_width {
        if deleting || nverts != 2 * width || offsets.len() != nverts || !matches_topology {
            return Err("Edit Mesh does not move two complete extrusion rings".into());
        }
        let mut translations = [Vec3::ZERO; 2];
        for &(index, offset) in &offsets {
            translations[index / width] = translations[index / width] + offset;
        }
        for shift in &mut translations {
            *shift = *shift / width as f64;
        }
        if offsets
            .iter()
            .any(|&(index, p)| (p - translations[index / width]).len_sq() > 1e-6)
        {
            return Err("Edit Mesh uses selective offsets within an extrusion ring".into());
        }
        for (ring, offset) in mesh.verts.chunks_exact_mut(width).zip(translations) {
            for vertex in ring {
                *vertex = *vertex + offset;
            }
        }
    } else if !offsets.is_empty() {
        // A complete translation commutes with tessellation. Validate every
        // stored index and allow only float32 rounding differences; the
        // reconstructed mesh may sample the same curve at different steps.
        let offset = offsets.iter().fold(Vec3::ZERO, |sum, &(_, p)| sum + p) / offsets.len() as f64;
        if !can_translate || offsets.iter().any(|&(_, p)| (p - offset).len_sq() > 1e-6) {
            return Err("Edit Mesh requires stored vertex order for selective moves".into());
        }
        for vertex in &mut mesh.verts {
            *vertex = *vertex + offset;
        }
    }

    if deleting {
        let mut index = 0;
        mesh.faces.retain(|face| {
            let keep = keep_face(index, &face.verts);
            index += 1;
            keep
        });
        let mut remap = vec![0; nverts];
        let mut old = 0;
        let mut kept = 0;
        mesh.verts.retain(|_| {
            let keep = !bit_is_set(deleted_vertices, old);
            remap[old] = kept;
            old += 1;
            kept += usize::from(keep);
            keep
        });
        for face in &mut mesh.faces {
            for index in &mut face.verts {
                *index = remap[*index];
            }
        }
    }
    Ok(())
}

fn rectangle_spline_corners(spline: &[u8]) -> Result<[Vec3; 4], String> {
    let contours = spline_contours(spline)?;
    let [contour] = contours.as_slice() else {
        return Err("Rectangle Edit Mesh requires one closed spline contour".into());
    };
    if !contour.closed || contour.knots.len() != 4 {
        return Err("Rectangle Edit Mesh requires four closed spline corners".into());
    }
    let points = sample_spline(&contour.knots, true);
    let [p0, p1, p2, p3] = points.as_slice() else {
        return Err("Rectangle Edit Mesh spline is not a four-corner rectangle".into());
    };
    let width = (p0.x - p1.x).abs();
    let height = (p0.y - p2.y).abs();
    if width <= 0.0 || height <= 0.0 {
        return Err("Rectangle Edit Mesh spline has no area".into());
    }
    let scale = width.max(height).max(1.0);
    let tolerance = 1e-6 * scale;
    let near = |a: f64, b: f64| (a - b).abs() <= tolerance;
    // Keep the saved corner order: (+w,+h), (-w,+h), (-w,-h), (+w,-h).
    if !(near(p0.y, p1.y)
        && near(p1.x, p2.x)
        && near(p2.y, p3.y)
        && near(p3.x, p0.x)
        && p0.x > p1.x + tolerance
        && p3.x > p2.x + tolerance
        && p1.y > p2.y + tolerance
        && p0.y > p3.y + tolerance
        && near(p0.z, p1.z)
        && near(p1.z, p2.z)
        && near(p2.z, p3.z))
    {
        return Err("Rectangle Edit Mesh requires an ordered axis-aligned rectangle".into());
    }
    if width * height <= tolerance * scale {
        return Err("Rectangle Edit Mesh spline has no area".into());
    }
    let area = (p0.x * p1.y - p1.x * p0.y)
        + (p1.x * p2.y - p2.x * p1.y)
        + (p2.x * p3.y - p3.x * p2.y)
        + (p3.x * p0.y - p0.x * p3.y);
    if area <= tolerance * scale {
        return Err("Rectangle Edit Mesh spline must be counterclockwise".into());
    }
    Ok([*p0, *p1, *p2, *p3])
}

fn application_bbox(application: &Chunk<'_>, label: &str) -> Result<[f64; 6], String> {
    let app = fields(application)?;
    let values = floats(
        value(&app, 0x2511).ok_or_else(|| format!("Missing {label} bounds"))?,
    )?;
    let [x0, y0, z0, x1, y1, z1] = values.as_slice() else {
        return Err(format!("Invalid {label} bounds"));
    };
    if !(x0 < x1 && y0 < y1 && z0 < z1) {
        return Err(format!("Invalid {label} bounds"));
    }
    Ok([*x0, *y0, *z0, *x1, *y1, *z1])
}

fn require_identity_application(application: &Chunk<'_>, label: &str) -> Result<(), String> {
    let app = fields(application)?;
    let context = modifier_context(
        value(&app, 0x2510)
            .ok_or_else(|| format!("Missing {label} context matrix"))?,
    )?;
    // Saved float32 values can round the identity matrix by a few ULPs.
    const TOLERANCE: f64 = 1e-6;
    let linear_matches = context
        .linear
        .iter()
        .flatten()
        .zip(Transform::IDENTITY.linear.iter().flatten())
        .all(|(actual, identity)| (actual - identity).abs() <= TOLERANCE);
    if !linear_matches || context.translation.len_sq() > TOLERANCE * TOLERANCE {
        return Err(format!("{label} context axes must be identity"));
    }
    Ok(())
}

fn point_bbox(points: &[Vec3]) -> Option<[f64; 6]> {
    let first = points.first()?;
    let mut bbox = [first.x, first.y, first.z, first.x, first.y, first.z];
    for point in &points[1..] {
        bbox[0] = bbox[0].min(point.x);
        bbox[1] = bbox[1].min(point.y);
        bbox[2] = bbox[2].min(point.z);
        bbox[3] = bbox[3].max(point.x);
        bbox[4] = bbox[4].max(point.y);
        bbox[5] = bbox[5].max(point.z);
    }
    Some(bbox)
}

fn bbox_close(actual: [f64; 6], saved: [f64; 6]) -> bool {
    let span = (saved[3] - saved[0])
        .abs()
        .max((saved[4] - saved[1]).abs())
        .max((saved[5] - saved[2]).abs())
        .max(1.0);
    let tolerance = 1e-3 * span;
    actual
        .iter()
        .zip(saved)
        .all(|(actual, saved)| (actual - saved).abs() <= tolerance)
}

/// Reads the saved six-float input bounds for a planar shape. Unlike
/// `application_bbox`, an unextruded NGon legitimately has equal Z limits.
fn application_planar_bounds(application: &Chunk<'_>, label: &str) -> Result<[f64; 6], String> {
    let app = fields(application)?;
    let values = floats(
        value(&app, 0x2511).ok_or_else(|| format!("Missing {label} bounds"))?,
    )?;
    let [x0, y0, z0, x1, y1, z1] = values.as_slice() else {
        return Err(format!("Invalid {label} bounds"));
    };
    if !(x0 < x1 && y0 < y1 && z0 <= z1) {
        return Err(format!("Invalid {label} bounds"));
    }
    Ok([*x0, *y0, *z0, *x1, *y1, *z1])
}

/// Requires the saved modifier context to be identity and every saved input
/// bound to agree with the reconstructed regular polygon. Float32 storage is
/// allowed only a small scale-relative tolerance; a mismatch fails closed.
fn require_ngon_profile_bounds(
    application: &Chunk<'_>,
    profile: &[Vec3],
    label: &str,
) -> Result<(), String> {
    require_identity_application(application, label)?;
    let saved = application_planar_bounds(application, label)?;
    let actual = point_bbox(profile).ok_or_else(|| format!("Missing {label} NGon profile"))?;
    let span = (saved[3] - saved[0])
        .abs()
        .max((saved[4] - saved[1]).abs())
        .max((saved[5] - saved[2]).abs());
    let tolerance = 1e-6 * span;
    if actual
        .iter()
        .zip(saved)
        .any(|(actual, saved)| (actual - saved).abs() > tolerance)
    {
        return Err(format!(
            "{label} NGon profile bounds do not match the saved context"
        ));
    }
    Ok(())
}

/// Reconstructs the observed rectangle -> Edit Spline -> Extrude -> Edit Mesh
/// -> UVW Map stack. The saved Edit Spline rectangle is the direct Extrude
/// source. The edit either moves the complete second ring (top taper) or one
/// complete cached XY side in both rings. In both cases the result must remain
/// an ordered, nondegenerate axis-aligned rectangle.
fn apply_rectangle_ring_edit(
    scene: &Scene<'_>,
    base: &Chunk<'_>,
    spline: &[u8],
    settings: &Extrude,
    application: &Chunk<'_>,
    output_application: Option<&Chunk<'_>>,
    mesh: &mut PolyMesh,
) -> Result<(), String> {
    if scene.guid(base) != Some(0x1065) {
        return Err("Edit Mesh rectangle reconstruction requires a procedural Rectangle".into());
    }
    if settings.segments != 1
        || settings.amount <= 0.0
        || !settings.cap_start
        || !settings.cap_end
    {
        return Err("Unsupported rectangle Edit Mesh extrusion settings".into());
    }
    require_identity_application(application, "Edit Mesh")?;
    let corners = rectangle_spline_corners(spline)?;
    if mesh.verts.len() != 8 || mesh.faces.len() != 8 {
        return Err("Rectangle Edit Mesh input must have eight vertices and eight faces".into());
    }
    let span = (corners[0].x - corners[2].x)
        .abs()
        .max((corners[0].y - corners[2].y).abs())
        .max(settings.amount.abs())
        .max(1.0);
    let tolerance = 1e-4 * span;
    // Saved float32 offsets can carry a tiny component along the side. Keep
    // that noise well below the geometric guards below.
    let noise = 4e-5 * span;
    let same_move = f64::from(f32::EPSILON) * span * 8.0;
    for index in 0..4 {
        let bottom = mesh.verts[index];
        let top = mesh.verts[index + 4];
        if (bottom - corners[index]).len_sq() > tolerance * tolerance
            || (top - (corners[index] + Vec3::new(0.0, 0.0, settings.amount))).len_sq()
                > tolerance * tolerance
        {
            return Err("Rectangle Edit Mesh input rings do not match the saved spline".into());
        }
    }
    if mesh.faces.iter().take(4).any(|face| face.verts.len() != 4)
        || mesh.faces.iter().skip(4).any(|face| face.verts.len() != 3)
        || mesh
            .faces
            .iter()
            .map(|face| face.verts.len().saturating_sub(2))
            .sum::<usize>()
            != 12
    {
        return Err(
            "Rectangle Edit Mesh input does not have the expected side and cap topology".into(),
        );
    }
    let input_bounds = application_bbox(application, "Edit Mesh")?;
    let actual_input = point_bbox(&mesh.verts).ok_or("Rectangle Edit Mesh input is empty")?;
    if !bbox_close(actual_input, input_bounds) {
        return Err("Rectangle Edit Mesh input bounds do not match the saved context".into());
    }

    let delta = edit_mesh_delta(application)?;
    let mut counts = [0usize; 5];
    for record in &delta {
        match record.id {
            0x0100 => counts[0] += 1,
            0x0110 => counts[1] += 1,
            0x0140 => counts[2] += 1,
            0x0300 if record.payload == [2, 0, 0, 0] => counts[3] += 1,
            0x0400 => counts[4] += 1,
            _ => return Err("Unsupported rectangle Edit Mesh delta record".into()),
        }
    }
    if !matches!(counts, [1, 1, 1, 0 | 1, 0 | 1])
        || value(&delta, 0x0100).and_then(word) != Some(8)
        || value(&delta, 0x0110).and_then(word) != Some(12)
    {
        return Err(
            "Rectangle Edit Mesh delta does not match eight vertices and twelve faces".into(),
        );
    }
    let rows = counted_rows(
        value(&delta, 0x0140).ok_or("Missing rectangle Edit Mesh vertex moves")?,
        16,
    )?;
    if rows.len() != 4 * 16 {
        return Err("Rectangle Edit Mesh must move exactly four cached vertices".into());
    }
    let mut moved = [None; 8];
    for row in rows.chunks_exact(16) {
        let index = word(row).ok_or("Missing rectangle Edit Mesh vertex index")? as usize;
        let slot = moved
            .get_mut(index)
            .ok_or("Rectangle Edit Mesh vertex index out of range")?;
        if slot.replace(mesh_point(&row[4..])?).is_some() {
            return Err("Duplicate rectangle Edit Mesh vertex index".into());
        }
    }
    let area = |points: &[Vec3]| -> f64 {
        let mut twice = 0.0;
        for index in 0..points.len() {
            let a = points[index];
            let b = points[(index + 1) % points.len()];
            twice += a.x * b.y - b.x * a.y;
        }
        twice * 0.5
    };
    let mut after = mesh.verts.clone();

    if moved[4..].iter().all(Option::is_some) {
        if !settings.uv {
            return Err("Unsupported rectangle Edit Mesh extrusion settings".into());
        }
        // Existing top-ring taper: all four second-ring vertices move into a
        // smaller concentric rectangle.
        if counts[4] != 0 {
            return Err("Unsupported rectangle Edit Mesh delta record".into());
        }
        let moves = [
            moved[4].ok_or("Missing rectangle Edit Mesh move for index 4")?,
            moved[5].ok_or("Missing rectangle Edit Mesh move for index 5")?,
            moved[6].ok_or("Missing rectangle Edit Mesh move for index 6")?,
            moved[7].ok_or("Missing rectangle Edit Mesh move for index 7")?,
        ];
        let center = corners.iter().fold(Vec3::ZERO, |sum, point| sum + *point) / 4.0;
        let mut top = [Vec3::ZERO; 4];
        for index in 0..4 {
            top[index] = mesh.verts[index + 4] + moves[index];
        }
        let top_z = top[0].z;
        if top.iter().any(|point| (point.z - top_z).abs() > tolerance)
            || top_z <= mesh.verts[0].z + tolerance
        {
            return Err("Rectangle Edit Mesh top ring must have a positive height".into());
        }
        let half_width = (top[0].x - center.x).abs();
        let half_height = (top[0].y - center.y).abs();
        if half_width <= tolerance || half_height <= tolerance {
            return Err("Rectangle Edit Mesh top ring has no area".into());
        }
        for index in 0..4 {
            let dx = top[index].x - center.x;
            let dy = top[index].y - center.y;
            let expected_x = (corners[index].x - center.x).signum();
            let expected_y = (corners[index].y - center.y).signum();
            if dx.signum() != expected_x
                || dy.signum() != expected_y
                || (dx.abs() - half_width).abs() > tolerance
                || (dy.abs() - half_height).abs() > tolerance
            {
                return Err(
                    "Rectangle Edit Mesh moves must form a symmetric axis-aligned top rectangle"
                        .into(),
                );
            }
        }
        for index in 0..4 {
            after[index + 4] = top[index];
        }
        let expected_output = point_bbox(&after).ok_or("Rectangle Edit Mesh output is empty")?;
        let output_application =
            output_application.ok_or("Missing rectangle Edit Mesh UVW Map context")?;
        require_identity_application(output_application, "UVW Map")?;
        let output_bounds = application_bbox(output_application, "UVW Map")?;
        if !bbox_close(expected_output, output_bounds) {
            return Err(
                "Rectangle Edit Mesh output bounds do not match the saved UVW Map context".into(),
            );
        }
    } else {
        // Bounded side variant: one complete cached side [i, j, i+4, j+4]
        // moves by one identical perpendicular offset in both rings.
        const SIDES: [[usize; 4]; 4] = [
            [0, 1, 4, 5],
            [1, 2, 5, 6],
            [2, 3, 6, 7],
            [3, 0, 7, 4],
        ];
        let indices = SIDES
            .into_iter()
            .find(|side| side.iter().all(|&index| moved[index].is_some()))
            .ok_or(
                "Rectangle Edit Mesh must move the complete top ring or one complete cached side",
            )?;
        let offset = moved[indices[0]].ok_or("Missing rectangle Edit Mesh side move")?;
        if indices[1..]
            .iter()
            .any(|&index| (moved[index].unwrap() - offset).len_sq() > same_move * same_move)
        {
            return Err("Rectangle Edit Mesh side moves must share one offset".into());
        }
        if offset.z.abs() > noise {
            return Err("Rectangle Edit Mesh side move must preserve the extrusion height".into());
        }
        if let Some(record) = delta.iter().find(|record| record.id == 0x0400) {
            let (len, bits) = edit_mesh_bitfield(record)?;
            if len != 8
                || (0..8).any(|index| bit_is_set(bits, index) != indices.contains(&index))
            {
                return Err(
                    "Rectangle Edit Mesh vertex selection does not match the moved side".into(),
                );
            }
        }
        let a = indices[0];
        let b = indices[1];
        let side = corners[b] - corners[a];
        let length = (side.x * side.x + side.y * side.y).sqrt();
        if length <= tolerance {
            return Err("Rectangle Edit Mesh side has no length".into());
        }
        let tangential = (side.x * offset.x + side.y * offset.y).abs();
        if tangential > noise * length {
            return Err("Rectangle Edit Mesh side move must be perpendicular to the side".into());
        }
        for &index in &indices {
            after[index] = mesh.verts[index] + moved[index].unwrap();
        }
        // The opposite side must keep its saved positions.
        for index in [(a + 2) % 4, (b + 2) % 4] {
            if (after[index] - mesh.verts[index]).len_sq() > tolerance * tolerance {
                return Err("Rectangle Edit Mesh must leave the opposite side unchanged".into());
            }
        }
        let [p0, p1, p2, p3] = [after[0], after[1], after[2], after[3]];
        let near = |a: f64, b: f64| (a - b).abs() <= tolerance;
        if !(near(p0.y, p1.y)
            && near(p1.x, p2.x)
            && near(p2.y, p3.y)
            && near(p3.x, p0.x)
            && p0.x > p1.x + tolerance
            && p3.x > p2.x + tolerance
            && p1.y > p2.y + tolerance
            && p0.y > p3.y + tolerance)
        {
            return Err(
                "Rectangle Edit Mesh side move must shrink to a nondegenerate rectangle".into(),
            );
        }
        for index in 0..4 {
            if (after[index + 4].z - after[index].z - settings.amount).abs() > tolerance {
                return Err("Rectangle Edit Mesh side move changed the extrusion height".into());
            }
        }
        let before_area = area(&corners);
        let after_area = area(&[p0, p1, p2, p3]);
        if after_area <= 0.0 || after_area >= before_area {
            return Err(
                "Rectangle Edit Mesh side move must shrink to a nondegenerate rectangle".into(),
            );
        }
        // The following UVW Map bbox is projection/group space for this
        // variant, so it is intentionally not compared with the mesh bbox.
    }

    apply_edit_mesh(application, mesh, true, false, None)
}

fn edit_mesh_extrusion_outline(
    base: &Chunk<'_>,
    application: Option<&Chunk<'_>>,
    settings: &Extrude,
) -> Result<Vec<Vec3>, String> {
    let application = application.ok_or("Missing Edit Mesh extrusion context")?;
    if settings.segments != 1 || settings.amount <= 0.0 || !settings.cap_start || !settings.cap_end
    {
        return Err("Unsupported indexed Edit Mesh extrusion settings".into());
    }
    let base = fields(base)?;
    let payload = value(&base, 0x1010).ok_or("Missing saved BezierShape")?;
    let shape = chunks(payload)?;
    let steps = value(&shape, 0x1050)
        .and_then(word)
        .filter(|&n| n <= 100)
        .ok_or("Missing manual MAX spline steps")?;
    if value(&shape, 0x1060).and_then(word) != Some(1)
        || value(&shape, 0x1070).and_then(word) != Some(1)
    {
        return Err("Unsupported indexed Edit Mesh spline interpolation".into());
    }
    let shapes = spline_contours(payload)?;
    let [outline] = shapes.as_slice() else {
        return Err("Indexed Edit Mesh extrusion requires a single spline".into());
    };
    if !outline.closed
        || outline.knots.iter().any(|k| k.linear)
        || outline.knots.iter().any(|k| {
            [k.point, k.incoming, k.outgoing]
                .iter()
                .any(|v| (v.z - outline.knots[0].point.z).abs() > 1e-6)
        })
    {
        return Err("Indexed Edit Mesh extrusion requires a planar closed Bézier spline".into());
    }
    let points = sample_spline_steps(&outline.knots, true, steps + 1);
    let layout = classify_profiles(std::slice::from_ref(&points))?;
    if points.len() != outline.knots.len() * (steps + 1) as usize || layout.areas[0] <= 0.0 {
        return Err("Unsupported indexed Edit Mesh spline order".into());
    }
    // The Extrude mesh lays out the start ring followed by the end ring.
    // Only trust the order when manual tessellation reproduces both saved
    // input counts and no indexed triangle edits are required.
    let delta = edit_mesh_delta(application)?;
    if value(&delta, 0x0100).and_then(word) != Some((2 * points.len()) as u32)
        || value(&delta, 0x0110).and_then(word) != Some((4 * points.len() - 4) as u32)
        || delta.iter().any(|part| matches!(part.id, 0x0170 | 0x0270))
    {
        return Err("Indexed Edit Mesh extrusion counts do not match the saved spline".into());
    }
    Ok(points)
}

fn circle_end_edit(
    scene: &Scene<'_>,
    base: &Chunk<'_>,
    application: &Chunk<'_>,
    settings: &mut Extrude,
) -> Result<u32, String> {
    // The stored indices identify the complete end ring. Do not replay
    // per-vertex edits on a procedural shape with reconstructed vertex order.
    if settings.segments != 1 || !settings.cap_start || !settings.cap_end || settings.uv {
        return Err("Unsupported Edit Mesh circle extrusion settings".into());
    }
    let parts = fields(base)?;
    let interpolation =
        scene.get(node_reference(&parts, 2)?.ok_or("Missing spline interpolation settings")?)?;
    if scene.guid(interpolation) != Some(8) {
        return Err("Unsupported spline interpolation parameter block".into());
    }
    let steps = inline_parameters::<3>(interpolation)?[0]
        .filter(|steps| *steps <= 100)
        .ok_or("Unsupported spline interpolation steps")?;
    let samples = 4 * (steps + 1);
    let app = fields(application)?;
    let context = value(&app, 0x2510).ok_or("Missing Edit Mesh context matrix")?;
    if context.len() != 52 || floats(&context[..36])? != Transform::IDENTITY.linear.concat() {
        return Err("Unsupported Edit Mesh context axes".into());
    }
    let delta = edit_mesh_delta(application)?;
    let shift = circle_end_shift(&delta, samples)?;
    if (settings.amount + shift).signum() != settings.amount.signum()
        || (settings.amount + shift).abs() <= 1e-8
    {
        return Err("Edit Mesh reverses or collapses the circle extrusion".into());
    }
    settings.amount += shift;
    Ok(samples)
}

fn circle_end_shift(delta: &[Chunk<'_>], samples: u32) -> Result<f64, String> {
    if delta
        .iter()
        .any(|field| !matches!(field.id, 0x0100 | 0x0110 | 0x0140 | 0x0300 | 0x0400))
        || value(delta, 0x0100).and_then(word) != Some(samples * 2)
        || value(delta, 0x0110).and_then(word) != Some(samples * 4 - 4)
        || value(delta, 0x0300).and_then(word) != Some(2)
    {
        return Err("Edit Mesh includes unsupported changes or mismatched input topology".into());
    }
    let rows = counted_rows(
        value(delta, 0x0140).ok_or("Missing Edit Mesh vertex moves")?,
        16,
    )?;
    if rows.len() != samples as usize * 16 {
        return Err("Edit Mesh does not move one complete extrusion end".into());
    }
    let mut heights = Vec::with_capacity(samples as usize);
    let mut seen = vec![false; samples as usize];
    const POSITION_TOLERANCE: f64 = 0.001;
    for row in rows.chunks_exact(16) {
        let index = word(row).ok_or("Missing Edit Mesh vertex index")?;
        let slot = index
            .checked_sub(samples)
            .and_then(|index| seen.get_mut(index as usize))
            .ok_or("Edit Mesh moves vertices outside the extrusion end")?;
        if std::mem::replace(slot, true) {
            return Err("Duplicate Edit Mesh vertex move".into());
        }
        let move_by = floats(&row[4..])?;
        if move_by[0].abs() > POSITION_TOLERANCE || move_by[1].abs() > POSITION_TOLERANCE {
            return Err("Edit Mesh moves the extrusion end sideways".into());
        }
        heights.push(move_by[2]);
    }
    let shift = heights.iter().sum::<f64>() / f64::from(samples);
    if heights
        .iter()
        .any(|height| (height - shift).abs() > POSITION_TOLERANCE)
    {
        return Err("Edit Mesh moves the extrusion end non-uniformly".into());
    }
    Ok(shift)
}

struct StackModifier<'a> {
    reference: u32,
    application: Option<Chunk<'a>>,
}

/// The stack is top-first. Unwrap UVW cannot be decoded yet, but in these
/// exact Rectangle/Extrude stacks the following whole-object UVW Map replaces
/// every corner, so skipping the Unwrap is safe. No other stack may defer it.
fn deferred_unwrap_uvw_map(
    scene: &Scene<'_>,
    base: &Chunk<'_>,
    stack: &[StackModifier<'_>],
) -> bool {
    const PATTERNS: [&[u64]; 4] = [
        &[UVW_MAP, UNWRAP_UVW, UVW_MAP, EXTRUDE_MODIFIER],
        &[UVW_MAP, UNWRAP_UVW, UVW_MAP, FFD_2X2X2, EXTRUDE_MODIFIER],
        &[UVW_MAP, UNWRAP_UVW, FFD_2X2X2, UVW_MAP, EXTRUDE_MODIFIER],
        &[
            UVW_MAP,
            UNWRAP_UVW,
            FFD_2X2X2,
            UVW_MAP,
            FFD_2X2X2,
            EXTRUDE_MODIFIER,
        ],
    ];
    if scene.guid(base) != Some(RECTANGLE) || !(4..=6).contains(&stack.len()) {
        return false;
    }
    let has_guid = |entry: &StackModifier<'_>, guid| {
        scene
            .get(entry.reference)
            .is_ok_and(|record| scene.guid(record) == Some(guid))
    };
    has_guid(&stack[1], UNWRAP_UVW)
        && PATTERNS.iter().any(|pattern| {
            pattern.len() == stack.len()
                && stack
                    .iter()
                    .zip(*pattern)
                    .all(|(entry, &guid)| has_guid(entry, guid))
        })
}

const EDIT_POLY: u64 = 0x71a075b779aa6e1d;
const EDIT_POLY_TRANSFORM: u32 = 0x35;
const EDIT_POLY_MATERIAL: u32 = 0x46;

fn edit_poly_offsets(operation: &Chunk<'_>, local: &Chunk<'_>) -> Result<Vec<Vec3>, String> {
    let operation = fields(operation)?;
    let [basic] = operation.as_slice() else {
        return Err("Unsupported MAX Edit Poly transform payload".into());
    };
    if basic.id != 0x0600 {
        return Err("Missing MAX Edit Poly transform settings".into());
    }
    let settings = fields(basic)?;
    let [selection, constrain, preserve, maps, level] = settings.as_slice() else {
        return Err("Unsupported MAX Edit Poly transform settings".into());
    };
    if (selection.id, selection.payload) != (0x0400, &[])
        || (constrain.id, constrain.payload) != (0x0410, &14_u64.to_le_bytes())
        || (preserve.id, preserve.payload) != (0x0410, &71_u64.to_le_bytes())
        || !matches!((level.id, level.payload), (0x0450, [0 | 4, 0, 0, 0]))
        || maps.id != 0x0440
    {
        return Err("Unsupported MAX Edit Poly transform constraints or mapping".into());
    }
    let maps = fields(maps)?;
    let [origin, mask] = maps.as_slice() else {
        return Err("Unsupported MAX Edit Poly preserve-map settings".into());
    };
    if (origin.id, origin.payload) != (0x0500, &[1]) || (mask.id, mask.payload) != (0x0510, &[0]) {
        return Err("Unsupported MAX Edit Poly preserve-map settings".into());
    }

    let local = fields(local)?;
    let [count, offsets, node] = local.as_slice() else {
        return Err("Unsupported MAX Edit Poly transform local data".into());
    };
    let count = match (count.id, count.payload) {
        (0x12c3, [a, b, c, d]) => u32::from_le_bytes([*a, *b, *c, *d]) as usize,
        _ => return Err("Missing MAX Edit Poly transform vertex count".into()),
    };
    if offsets.id != 0x12c4
        || offsets.payload.len() % 12 != 0
        || offsets.payload.len() / 12 != count
        || node.id != 0x12c5
    {
        return Err("Invalid MAX Edit Poly offset count".into());
    }
    offsets.payload.chunks_exact(12).map(mesh_point).collect()
}

fn edit_poly_material(operation: &Chunk<'_>) -> Result<(), String> {
    let parts = fields(operation)?;
    let [basic] = parts.as_slice() else {
        return Err("Unsupported MAX Edit Poly material payload".into());
    };
    if basic.id != 0x0600 {
        return Err("Missing MAX Edit Poly material settings".into());
    }
    let settings = fields(basic)?;
    let [selection, material, level] = settings.as_slice() else {
        return Err("Unsupported MAX Edit Poly material settings".into());
    };
    if selection.id != 0x0400
        || !matches!(
            (material.id, material.payload),
            (0x0410, [0x3a, 0, 0, 0, _, _, 0, 0])
        )
        || !matches!((level.id, level.payload), (0x0450, [0 | 4, 0, 0, 0]))
    {
        return Err("Unsupported MAX Edit Poly material settings".into());
    }
    // This operation changes face material IDs, which MAX previews omit.
    // Its captured face selection and edits to those IDs leave geometry intact.
    Ok(())
}

fn apply_edit_poly(
    modifier: &Chunk<'_>,
    application: &Chunk<'_>,
    mesh: &mut PolyMesh,
    stored_poly_order: bool,
) -> Result<bool, String> {
    let parts = fields(modifier)?;
    if parts
        .iter()
        .any(|part| matches!(part.id, 0x0130 | 0x0138 | 0x0140 | 0x0148))
    {
        return Err("Unsupported animated MAX Edit Poly transforms".into());
    }
    let app = fields(application)?;
    let data = chunks(value(&app, 0x2512).ok_or("Missing MAX Edit Poly operation history")?)?;
    let [
        vertices,
        edges,
        faces,
        hidden_vertices,
        hidden_faces,
        paint,
        history @ ..,
    ] = data.as_slice()
    else {
        return Err("Incomplete MAX Edit Poly operation history".into());
    };
    if [
        vertices.id,
        edges.id,
        faces.id,
        hidden_vertices.id,
        hidden_faces.id,
        paint.id,
    ] != [0x0200, 0x0210, 0x0220, 0x0224, 0x0228, 0x0240]
        || !paint.payload.is_empty()
    {
        return Err("Unsupported MAX Edit Poly selection or paint records".into());
    }
    let mut operations = history.iter();
    let mut moves = Vec::new();
    let mut material_changed = false;
    while let Some(record) = operations.next() {
        match record.id {
            0x0271 if record.payload.is_empty() && operations.len() == 0 => {}
            0x0230 => {
                let [a, b, c, d] = record.payload else {
                    return Err("Invalid MAX Edit Poly operation ID".into());
                };
                let id = u32::from_le_bytes([*a, *b, *c, *d]);
                let operation = operations
                    .next()
                    .filter(|next| next.id == 0x0234)
                    .ok_or("Missing MAX Edit Poly operation payload")?;
                match id {
                    EDIT_POLY_TRANSFORM => {
                        let local = operations
                            .next()
                            .filter(|next| next.id == 0x0238)
                            .ok_or("Missing MAX Edit Poly transform offsets")?;
                        moves.push(edit_poly_offsets(operation, local)?);
                    }
                    EDIT_POLY_MATERIAL => {
                        edit_poly_material(operation)?;
                        material_changed = true;
                    }
                    _ => return Err(format!("Unsupported MAX Edit Poly operation {id:#x}")),
                }
            }
            0x0260 | 0x0268 => return Err("Unsupported active MAX Edit Poly operation".into()),
            _ => {
                return Err(format!(
                    "Unsupported MAX Edit Poly local record {:#x}",
                    record.id
                ));
            }
        }
    }
    if moves.is_empty() {
        return Ok(material_changed);
    }
    let context = modifier_context(value(&app, 0x2510).ok_or("Missing MAX Edit Poly context")?)?;
    for offsets in &moves {
        if offsets.len() != mesh.verts.len() {
            return Err("MAX Edit Poly offsets do not match the input vertex count".into());
        }
        if !stored_poly_order && offsets.windows(2).any(|pair| pair[0] != pair[1]) {
            return Err("MAX Edit Poly requires stored polygon vertex order".into());
        }
        // The sample's offset space is unambiguous when the context leaves
        // each offset unchanged. Other bases need a native comparison.
        if offsets.iter().any(|&offset| {
            let changed = offset.mul_mat3(&context.linear) - offset;
            changed.len_sq() > offset.len_sq() * 1e-12
        }) {
            return Err("Unsupported rotated or scaled MAX Edit Poly offsets".into());
        }
    }
    for offsets in moves {
        for (vertex, offset) in mesh.verts.iter_mut().zip(offsets) {
            *vertex = *vertex + offset;
        }
    }
    Ok(material_changed)
}

fn modifier_stack<'scene, 'data>(
    scene: &'scene Scene<'data>,
    mut object: &'scene Chunk<'data>,
) -> Result<(&'scene Chunk<'data>, Vec<StackModifier<'data>>), String> {
    let mut stack = Vec::new();
    let mut visited = Vec::new();
    while matches!(object.id, 0x2032 | 0x2033)
        || matches!(
            scene.guid(object),
            Some(0x2032 | 0x2033 | 0x405f22f529263a68)
        )
    {
        let parts = fields(object)?;
        let refs = references(&parts)?;
        let (&base, modifiers) = refs.split_last().ok_or("Missing MAX modifier stack")?;
        if visited.len() >= 64 || visited.contains(&base) {
            return Err("Cyclic or deeply nested MAX modifier stack".into());
        }
        visited.push(base);

        // Each wrapper owns its local modifier contexts. A malformed wrapper
        // cannot shift the positions of valid contexts in another wrapper.
        let applications: Vec<_> = parts
            .into_iter()
            .filter(|field| field.id == 0x2500)
            .collect();
        let matching_count = applications.len() == modifiers.len();
        let mut applications = applications.into_iter();
        stack.extend(modifiers.iter().map(|&reference| StackModifier {
            reference,
            application: if matching_count {
                applications.next()
            } else {
                None
            },
        }));
        object = scene.get(base)?;
    }
    Ok((object, stack))
}

fn neutral_loft_curve(scene: &Scene<'_>, index: u32, channel: usize) -> Result<(), String> {
    let record = scene.get(index)?;
    if scene.guid(record) != Some(0x1036) {
        return Err("Unknown MAX Loft curve reference".into());
    }
    let parts = fields(record)?;
    if value(&parts, 0x1020).and_then(word) != Some(0) {
        return Err("Unsupported active MAX Loft deformation".into());
    }
    let mut keys = parts.iter().filter(|field| field.id == 0x1030);
    if channel >= 6 {
        return if keys.next().is_none() {
            Ok(())
        } else {
            Err("Unsupported MAX Loft fit curve".into())
        };
    }
    let output = if channel < 2 { 100.0 } else { 0.0 };
    if value(&parts, 0x1000).and_then(word) != Some(2) {
        return Err("Unsupported MAX Loft curve key count".into());
    }
    for time in [0.0, 100.0] {
        let key = keys.next().ok_or("Missing MAX Loft curve key")?;
        let fields = fields(key)?;
        let data = floats(value(&fields, 0x1000).ok_or("Missing MAX Loft curve values")?)?;
        if data.len() != 7 || data[..6] != [time, output, time, output, time, output] {
            return Err("Unsupported non-neutral MAX Loft deformation".into());
        }
    }
    if keys.next().is_some() {
        return Err("Unexpected extra MAX Loft curve key".into());
    }
    Ok(())
}

fn loft_section(scene: &Scene<'_>, record: &Chunk<'_>) -> Result<(Vec<Knot>, Transform), String> {
    let (base, stack) = modifier_stack(scene, record)?;
    let (knots, transforms) = if let Some((edit, rest)) = stack.split_last() {
        if scene.guid(scene.get(edit.reference)?) != Some(0x60) {
            return Err("Unsupported MAX Loft section modifier".into());
        }
        let local = edit
            .application
            .as_ref()
            .ok_or("Missing Loft section Edit Spline context")?;
        let profiles = profiles(edited_spline_cache(local)?)?;
        if profiles.len() != 1 {
            return Err("Unsupported MAX Loft section with multiple contours".into());
        }
        (profiles.into_iter().next().unwrap(), rest)
    } else if scene.guid(base) == Some(0x1999) {
        (
            procedural_profile(scene, base, 0x1999, 48)?
                .into_iter()
                .map(|point| Knot {
                    point,
                    incoming: point,
                    outgoing: point,
                    linear: true,
                })
                .collect(),
            &[][..],
        )
    } else if matches!(scene.guid(base), Some(0xa | 0x1040)) {
        let profiles = profiles(base.payload)?;
        if profiles.len() != 1 {
            return Err("Unsupported MAX Loft section with multiple contours".into());
        }
        (profiles.into_iter().next().unwrap(), &[][..])
    } else {
        return Err("Unsupported MAX Loft section shape".into());
    };
    let mut placement = Transform::IDENTITY;
    for entry in transforms.iter().rev() {
        let modifier = scene.get(entry.reference)?;
        if scene.guid(modifier) != Some(0x25215824) {
            return Err("Unsupported MAX Loft section transform".into());
        }
        let refs = references(&fields(modifier)?)?;
        let [gizmo, center, ..] = refs.as_slice() else {
            return Err("Missing MAX Loft section XForm gizmo".into());
        };
        let center = point(&control_values(
            scene,
            *center,
            &[0x2008, 0x442312],
            &[0x2503],
        )?)?;
        if center.len_sq() > 1e-12 {
            return Err("Unsupported moved MAX Loft section XForm center".into());
        }
        let context = fields(
            entry
                .application
                .as_ref()
                .ok_or("Missing Loft section XForm context")?,
        )?;
        let context =
            modifier_context(value(&context, 0x2510).ok_or("Missing Loft section XForm matrix")?)?;
        let transform = context
            .inverse()?
            .compose(prs_transform(scene, *gizmo)?)
            .compose(context);
        placement = transform.compose(placement);
    }
    Ok((knots, placement))
}

const SWEEP: u64 = 0x1f88220f25ebc866;

fn sweep_bar(
    scene: &Scene<'_>,
    modifier: &Chunk<'_>,
    path_payload: &[u8],
) -> Result<PolyMesh, String> {
    let parts = fields(modifier)?;
    let parameters =
        scene.get(node_reference(&parts, 0)?.ok_or("Missing MAX Sweep parameters")?)?;
    if scene.guid(parameters) != Some(0x82) {
        return Err("Unsupported MAX Sweep parameter block".into());
    }
    let mut values = [None; 22];
    for entry in fields(parameters)? {
        let [
            lo,
            hi,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            0x40 | 0xc0,
            a,
            b,
            c,
            d,
        ] = entry.payload
        else {
            continue;
        };
        if entry.id != 0x100e {
            continue;
        }
        let slot = usize::from(u16::from_le_bytes([*lo, *hi]));
        let Some(value) = values.get_mut(slot) else {
            continue;
        };
        if value
            .replace(u32::from_le_bytes([*a, *b, *c, *d]))
            .is_some()
        {
            return Err("Duplicate MAX Sweep parameter".into());
        }
    }
    // In this layout the built-in Bar is zero-based index 1 and is a
    // Rectangle saved in reference slot 3. Slot 4 of the parameters selects
    // a custom section instead.
    if values[3] != Some(1)
        || [4, 5, 6, 7, 8, 9, 13, 16, 20]
            .iter()
            .any(|&i| values[i] != Some(0))
    {
        return Err("Unsupported MAX Sweep section or placement options".into());
    }
    let profile = scene.get(node_reference(&parts, 3)?.ok_or("Missing MAX Sweep Bar section")?)?;
    if scene.guid(profile) != Some(0x1065) {
        return Err("Unsupported MAX Sweep section class".into());
    }
    let mut section = procedural_profile(scene, profile, 0x1065, 48)?;
    let pivot = values[17].ok_or("Missing MAX Sweep pivot alignment")?;
    if let 0..=8 = pivot {
        let min_x = section.iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
        let max_x = section
            .iter()
            .map(|p| p.x)
            .fold(f64::NEG_INFINITY, f64::max);
        let min_y = section.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
        let max_y = section
            .iter()
            .map(|p| p.y)
            .fold(f64::NEG_INFINITY, f64::max);
        let shift = Vec3::new(
            [min_x, (min_x + max_x) * 0.5, max_x][(pivot / 3) as usize],
            [max_y, (min_y + max_y) * 0.5, min_y][(pivot % 3) as usize],
            0.0,
        );
        for vertex in &mut section {
            *vertex = *vertex - shift;
        }
    }
    let paths = spline_contours(path_payload)?;
    let [path] = paths.as_slice() else {
        return Err("Unsupported MAX Sweep with multiple paths".into());
    };
    if path.closed {
        return Err("Unsupported closed MAX Sweep path".into());
    }
    let path = sample_spline(&path.knots, false);
    sweep_planar_bar(section, &path)
}

fn sweep_planar_bar(section: Vec<Vec3>, path: &[Vec3]) -> Result<PolyMesh, String> {
    let Some(origin) = path.first() else {
        return Err("Missing MAX Sweep path".into());
    };
    if path.len() < 2
        || path.windows(2).any(|edge| {
            let d = edge[1] - edge[0];
            d.len_sq() <= 1e-16 || (edge[1].z - origin.z).abs() > 1e-5 * d.len().max(1.0)
        })
    {
        return Err("Unsupported nonplanar or degenerate MAX Sweep path".into());
    }
    let up = Vec3::new(0.0, 0.0, 1.0);
    let normals: Vec<_> = path
        .windows(2)
        .map(|edge| up.cross(edge[1] - edge[0]).normalized())
        .collect();
    let steps = path.len() - 1;
    let mut mesh = mesh_for_profiles(
        vec![section],
        &Extrude {
            amount: 1.0,
            segments: steps,
            cap_start: true,
            cap_end: true,
            uv: true,
        },
    )?;
    let width = mesh.verts.len() / (steps + 1);
    let profile = mesh.verts[..width].to_vec();
    for (i, (ring, &center)) in mesh.verts.chunks_exact_mut(width).zip(path).enumerate() {
        let incoming = normals[i.saturating_sub(1)];
        let outgoing = normals[i.min(steps - 1)];
        let denominator = 1.0 + incoming.dot(outgoing);
        if denominator <= 0.125 {
            return Err("Unsupported sharp MAX Sweep joint".into());
        }
        let miter = (incoming + outgoing) / denominator;
        for (vertex, p) in ring.iter_mut().zip(&profile) {
            *vertex = center + miter * p.x + up * p.y;
        }
    }
    let rings = mesh.verts.chunks_exact(width);
    for ((a, b), edge) in rings.clone().zip(rings.skip(1)).zip(path.windows(2)) {
        let tangent = (edge[1] - edge[0]).normalized();
        if a.iter()
            .zip(b)
            .any(|(&start, &end)| (end - start).dot(tangent) <= 1e-8)
        {
            return Err("Overlapping MAX Sweep joint".into());
        }
    }
    Ok(mesh)
}

const LATHE: u64 = 0xb0;

fn lathe_profiles(
    scene: &Scene<'_>,
    modifier: &Chunk<'_>,
    application: &Chunk<'_>,
    outlines: Vec<(Vec<Vec3>, bool)>,
) -> Result<PolyMesh, String> {
    let refs = references(&fields(modifier)?)?;
    let [axis, params] = refs.as_slice() else {
        return Err("Missing MAX Lathe axis or parameters".into());
    };
    let params = scene.get(*params)?;
    if scene.guid(params) != Some(8) {
        return Err("Unsupported MAX Lathe parameter block".into());
    }
    let params = inline_parameters::<12>(params)?;
    if params[0].map(f32::from_bits) != Some(360.0) || params[6] != Some(1) {
        return Err("Unsupported partial or non-mesh MAX Lathe output".into());
    }
    let steps = params[1]
        .filter(|&n| (3..=512).contains(&n))
        .ok_or("Invalid MAX Lathe segments")? as usize;
    let flag = |i: usize| match params[i] {
        Some(0) => Ok(false),
        Some(1) => Ok(true),
        _ => Err("Invalid MAX Lathe boolean setting"),
    };
    let uv = flag(7)?;
    let flip = flag(8)?;
    let context = fields(application)?;
    if value(&context, 0x2512).is_some_and(|data| !data.is_empty()) {
        return Err("Unsupported MAX Lathe modifier-local data".into());
    }
    let context = modifier_context(value(&context, 0x2510).ok_or("Missing MAX Lathe context")?)?;
    // The saved PRS maps the local Z axis to the rotation axis in
    // modifier space. The default gizmo maps local Z onto object Y.
    let axis = prs_transform(scene, *axis)?;
    let to_object = context.inverse()?.compose(axis);
    let to_axis = to_object.inverse()?;
    let mut mesh = PolyMesh::new();
    for (outline, closed) in outlines {
        let profile: Vec<_> = outline.into_iter().map(|p| to_axis.apply(p)).collect();
        add_lathe_profile(&mut mesh, &profile, closed, steps, uv, flip)?;
    }
    for point in &mut mesh.verts {
        *point = to_object.apply(*point);
    }
    if mesh.faces.is_empty() {
        return Err("MAX Lathe has no nondegenerate faces".into());
    }
    Ok(mesh)
}

fn add_lathe_profile(
    mesh: &mut PolyMesh,
    profile: &[Vec3],
    closed: bool,
    steps: usize,
    uv: bool,
    flip: bool,
) -> Result<(), String> {
    if !(2 + usize::from(closed)..=1024).contains(&profile.len())
        || mesh.verts.len() + profile.len() * steps > 500_000
    {
        return Err("MAX Lathe profile exceeds the mesh budget or has too few points".into());
    }
    let radial = |p: Vec3| Vec3::new(p.x, p.y, 0.0);
    let radius = profile
        .iter()
        .copied()
        .map(radial)
        .max_by(|a, b| a.len_sq().total_cmp(&b.len_sq()))
        .unwrap_or(Vec3::ZERO);
    let eps = (radius.len() * 1e-6).max(1e-7);
    if radius.len() <= eps {
        return Err("MAX Lathe profile lies on the rotation axis".into());
    }
    let radial_axis = radius.normalized();
    let mut points = Vec::with_capacity(profile.len());
    let mut directions = Vec::with_capacity(profile.len());
    for &p in profile {
        let direction = radial(p);
        let length = direction.len();
        if direction.dot(radial_axis) < -eps {
            return Err("MAX Lathe profile crosses its rotation axis".into());
        }
        let on_axis = length <= eps;
        points.push(Vec3::new(if on_axis { 0.0 } else { length }, p.z, 0.0));
        directions.push(if on_axis {
            Vec3::ZERO
        } else {
            direction / length
        });
    }

    let edges = points.len() - usize::from(!closed);
    let minimum_alignment = (std::f64::consts::PI / steps as f64).cos();
    for i in 0..edges {
        let next = (i + 1) % points.len();
        if points[i].x > 0.0
            && points[next].x > 0.0
            && directions[i].dot(directions[next]) < minimum_alignment
        {
            return Err("Unsupported strongly twisting MAX Lathe profile".into());
        }
        let a = points[i];
        let b = points[(i + 1) % points.len()];
        if (b - a).len_sq() <= 1e-16 {
            return Err("Degenerate MAX Lathe profile edge".into());
        }
        for j in 0..i.saturating_sub(1) {
            if closed && i + 1 == edges && j == 0 {
                continue;
            }
            if edges_meet(a, b, points[j], points[j + 1]) {
                return Err("Self-intersecting MAX Lathe profile".into());
            }
        }
    }
    let area = loop_edges(&points)
        .map(|(a, b)| (a - points[0]).cross(b - points[0]).z)
        .sum::<f64>();
    if closed && area.abs() <= 1e-12 {
        return Err("MAX Lathe profile has no area".into());
    }
    let reverse = flip ^ (closed && area < 0.0);
    let angles: Vec<_> = (0..steps)
        .map(|i| (std::f64::consts::TAU * i as f64 / steps as f64).sin_cos())
        .collect();
    let rings: Vec<Vec<usize>> = points
        .iter()
        .zip(directions)
        .map(|(p, dir)| {
            let center = Vec3::new(0.0, 0.0, p.y);
            if p.x == 0.0 {
                // One pole per profile station prevents zero-area strip faces.
                vec![mesh.add_vert(center)]
            } else {
                let tangent = Vec3::new(-dir.y, dir.x, 0.0);
                angles
                    .iter()
                    .map(|&(sin, cos)| mesh.add_vert(center + (dir * cos + tangent * sin) * p.x))
                    .collect()
            }
        })
        .collect();
    let mut distances = vec![0.0];
    for (a, b) in loop_edges(&points).take(edges) {
        distances.push(distances[distances.len() - 1] + (b - a).len());
    }
    let length = distances[edges];
    for i in 0..edges {
        let a = &rings[i];
        let b = &rings[(i + 1) % rings.len()];
        if a.len() == 1 && b.len() == 1 {
            continue;
        }
        let v0 = (distances[i] / length) as f32;
        let v1 = (distances[i + 1] / length) as f32;
        for step in 0..steps {
            let next = (step + 1) % steps;
            let u0 = step as f32 / steps as f32;
            let u1 = (step + 1) as f32 / steps as f32;
            let mut indices = vec![
                a[step % a.len()],
                a[next % a.len()],
                b[next % b.len()],
                b[step % b.len()],
            ];
            let mut coords = vec![[u0, v0], [u1, v0], [u1, v1], [u0, v1]];
            if a.len() == 1 {
                indices.remove(1);
                coords.remove(1);
                coords[0][0] = (u0 + u1) * 0.5;
            }
            if b.len() == 1 {
                indices.pop();
                coords.pop();
                coords[2][0] = (u0 + u1) * 0.5;
            }
            if reverse {
                indices.reverse();
                coords.reverse();
            }
            let face = mesh.add_face(indices, 0, None);
            if uv {
                mesh.faces[face].uvs = coords;
            }
        }
    }
    Ok(())
}

fn transport_axis(old_tangent: Vec3, tangent: Vec3, axis: Vec3) -> Option<Vec3> {
    let d = old_tangent.dot(tangent);
    let denom = 1.0 + d;
    if denom <= 1e-6 {
        return None;
    }
    let v = old_tangent.cross(tangent);
    Some(axis * d + v.cross(axis) + v * (v.dot(axis) / denom))
}

fn sweep_loft(
    section: Vec<Vec3>,
    path: &[Knot],
    steps: usize,
    caps: [bool; 2],
) -> Result<PolyMesh, String> {
    let parameters = if path.len() == 2 {
        (0..=steps)
            .map(|i| (0.0, i as f64 / steps as f64))
            .collect()
    } else {
        loft_path_parameters(path, steps, &[])?
    };
    let steps = parameters.len() - 1;
    if section.len().saturating_mul(parameters.len()) > 500_000 {
        return Err("MAX Loft sections exceed the mesh budget".into());
    }
    let mut mesh = mesh_for_profiles(
        vec![section],
        &Extrude {
            amount: 1.0,
            segments: steps,
            cap_start: caps[0],
            cap_end: caps[1],
            uv: true,
        },
    )?;
    let width = mesh.verts.len() / (steps + 1);
    let profile = mesh.verts[..width].to_vec();
    for ring in mesh.verts.chunks_exact_mut(width) {
        ring.copy_from_slice(&profile);
    }
    place_loft_rings(
        &mut mesh,
        width,
        path,
        parameters.into_iter().map(|(_, t)| t),
    )?;
    Ok(mesh)
}

fn loft_path_point(start: Knot, end: Knot, t: f64) -> (Vec3, Vec3) {
    let u = 1.0 - t;
    if start.linear {
        (start.point.lerp(end.point, t), end.point - start.point)
    } else {
        let center = start.point * (u * u * u)
            + start.outgoing * (3.0 * u * u * t)
            + end.incoming * (3.0 * u * t * t)
            + end.point * (t * t * t);
        let tangent = (start.outgoing - start.point) * (u * u)
            + (end.incoming - start.outgoing) * (2.0 * u * t)
            + (end.point - end.incoming) * (t * t);
        (center, tangent)
    }
}

fn loft_chain_point(path: &[Knot], parameter: f64) -> (Vec3, Vec3) {
    let segment = (parameter as usize).min(path.len() - 2);
    let t = parameter - segment as f64;
    let (center, tangent) = loft_path_point(path[segment], path[segment + 1], t);
    if t == 0.0 && segment > 0 {
        let (_, incoming) = loft_path_point(path[segment - 1], path[segment], 1.0);
        // Use the bisector at an authored knot so the same ring joins both spans.
        return (center, incoming.normalized() + tangent.normalized());
    }
    (center, tangent)
}

fn place_loft_rings(
    mesh: &mut PolyMesh,
    width: usize,
    path: &[Knot],
    parameters: impl IntoIterator<Item = f64>,
) -> Result<(), String> {
    let mut previous = None;
    for (ring, t) in mesh.verts.chunks_exact_mut(width).zip(parameters) {
        let (center, tangent) = loft_chain_point(path, t);
        if tangent.len_sq() <= 1e-16 {
            return Err("Degenerate MAX Loft path tangent".into());
        }
        let tangent = tangent.normalized();
        let x_axis = if let Some((old_tangent, axis)) = previous {
            transport_axis(old_tangent, tangent, axis).ok_or("Reversing MAX Loft path tangent")?
        } else {
            let seed = if tangent.x.abs() < 0.95 {
                Vec3::new(1.0, 0.0, 0.0)
            } else {
                Vec3::new(0.0, 1.0, 0.0)
            };
            seed - tangent * seed.dot(tangent)
        };
        let x_axis = x_axis.normalized();
        let y_axis = tangent.cross(x_axis);
        previous = Some((tangent, x_axis));
        for point in ring {
            *point = center + x_axis * point.x + y_axis * point.y + tangent * point.z;
        }
    }
    Ok(())
}

// Saved section positions are normalized distances, so resolve them against
// the length of the cubic rather than treating them as Bézier parameters.
fn loft_path_parameters(
    path: &[Knot],
    steps: usize,
    keys: &[f64],
) -> Result<Vec<(f64, f64)>, String> {
    const SAMPLES_PER_SPAN: usize = 256;
    let spans = path
        .len()
        .checked_sub(1)
        .filter(|n| (1..=64).contains(n))
        .ok_or("Unsupported MAX Loft path segment count")?;
    let samples = spans * SAMPLES_PER_SPAN;
    let mut lengths = vec![0.0; samples + 1];
    let mut positions = Vec::with_capacity(spans * steps + keys.len() + 1);
    let mut previous = path[0].point;
    for (span, pair) in path.windows(2).enumerate() {
        let (start, end) = (pair[0], pair[1]);
        for step in 1..=SAMPLES_PER_SPAN {
            let i = span * SAMPLES_PER_SPAN + step;
            let (point, _) = loft_path_point(start, end, step as f64 / SAMPLES_PER_SPAN as f64);
            lengths[i] = lengths[i - 1] + (point - previous).len();
            previous = point;
        }
    }
    let total = lengths[samples];
    if !total.is_finite() || total <= 1e-8 || lengths.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err("Degenerate MAX Loft path".into());
    }
    for span in 0..spans {
        let from = lengths[span * SAMPLES_PER_SPAN] / total;
        let to = lengths[(span + 1) * SAMPLES_PER_SPAN] / total;
        positions.extend((0..steps).map(|i| from + (to - from) * i as f64 / steps as f64));
    }
    positions.push(1.0);
    positions.extend_from_slice(keys);
    positions.sort_by(f64::total_cmp);
    positions.dedup();
    Ok(positions
        .into_iter()
        .map(|position| {
            let target = position * total;
            let upper = lengths
                .partition_point(|&length| length < target)
                .clamp(1, samples);
            let lower = upper - 1;
            let fraction = (target - lengths[lower]) / (lengths[upper] - lengths[lower]);
            // Ratios round-trip through normalized arc length. Snap a sample
            // at a stored knot to its exact segment boundary before framing.
            let parameter = (lower as f64 + fraction) / SAMPLES_PER_SPAN as f64;
            let knot = parameter.round() as usize;
            let exact_boundary = position == lengths[knot * SAMPLES_PER_SPAN] / total;
            (
                position,
                if exact_boundary {
                    knot as f64
                } else {
                    parameter
                },
            )
        })
        .collect())
}

fn loft_section_interval(keys: &[f64], position: f64) -> (usize, usize, f64) {
    // The reader validates the section keys before sampling.
    match keys.binary_search_by(|key| key.total_cmp(&position)) {
        Ok(i) => (i, i, 0.0),
        Err(0) => (0, 0, 0.0),
        Err(i) if i == keys.len() => (i - 1, i - 1, 0.0),
        Err(i) => (i - 1, i, (position - keys[i - 1]) / (keys[i] - keys[i - 1])),
    }
}

struct LoftSectionKey {
    position: f64,
    section: usize,
    placement: Transform,
}

fn loft_placement(fields: &[Chunk<'_>]) -> Result<(Transform, Vec3), String> {
    let transform = chunks(value(fields, 0x03ed).ok_or("Missing MAX Loft placement adjustment")?)?;
    let transform =
        saved_matrix3(value(&transform, 0x03e8).ok_or("Missing MAX Loft placement matrix")?)?;
    let [x, y, z] = floats(value(fields, 0x03fc).ok_or("Missing MAX Loft placement offset")?)?
        .try_into()
        .map_err(|_| "Invalid MAX Loft placement offset size")?;
    Ok((transform, Vec3::new(x, y, z)))
}

fn supported_loft_section_frame(frame: Transform, single_section: bool) -> bool {
    let [x, y, z] = frame.linear.map(|[x, y, z]| Vec3::new(x, y, z));
    if x.x * y.y - x.y * y.x <= 1e-6 || frame.translation.z.abs() > 1e-6 {
        return false;
    }
    if x.z.abs() <= 1e-6 && y.z.abs() <= 1e-6 && (z - Vec3::new(0.0, 0.0, 1.0)).len() <= 1e-6 {
        return true;
    }
    single_section
        && [x, y, z]
            .iter()
            .all(|axis| (axis.len_sq() - 1.0).abs() <= 1e-5)
        && x.dot(y).abs() <= 1e-5
        && (x.cross(y) - z).len() <= 1e-5
}

fn sweep_loft_sections(
    sections: &[(Vec<Knot>, Transform)],
    keys: &[LoftSectionKey],
    path: &[Knot],
    shape_steps: usize,
    path_steps: usize,
    caps: [bool; 2],
) -> Result<PolyMesh, String> {
    let count = sections[0].0.len();
    if count < 3 || sections.iter().any(|(section, _)| section.len() != count) {
        return Err("Unsupported MAX Loft sections with different knot counts".into());
    }
    let key_positions: Vec<_> = keys.iter().map(|key| key.position).collect();
    let parameters = loft_path_parameters(path, path_steps, &key_positions)?;
    let samples: Vec<_> = (0..count)
        .map(|i| {
            if sections.iter().all(|(section, _)| {
                let a = section[i];
                let b = section[(i + 1) % count];
                a.linear
                    || monotone_collinear_segment(
                        b.point - a.point,
                        a.outgoing - a.point,
                        b.incoming - a.point,
                    )
            }) {
                1
            } else {
                shape_steps
            }
        })
        .collect();
    let width: usize = samples.iter().sum();
    if width * parameters.len() > 500_000 {
        return Err("MAX Loft sections exceed the mesh budget".into());
    }
    let profiles: Vec<Vec<_>> = sections
        .iter()
        .map(|(section, placement)| {
            samples
                .iter()
                .enumerate()
                .flat_map(|(i, &steps)| {
                    (0..steps).map(move |step| {
                        placement.apply(
                            loft_path_point(
                                section[i],
                                section[(i + 1) % count],
                                step as f64 / steps as f64,
                            )
                            .0,
                        )
                    })
                })
                .collect()
        })
        .collect();
    let placed_profiles: Vec<Vec<_>> = keys
        .iter()
        .map(|key| {
            profiles[key.section]
                .iter()
                .map(|&point| key.placement.apply(point))
                .collect()
        })
        .collect();
    let first = vec![placed_profiles[0].clone()];
    let layout = classify_profiles(&first)?;
    for profile in &placed_profiles {
        let section = classify_profiles(std::slice::from_ref(profile))?;
        if section.areas[0].signum() != layout.areas[0].signum() {
            return Err("Unsupported MAX Loft section winding mismatch".into());
        }
    }
    let levels = parameters
        .iter()
        .map(|&(position, _)| {
            let (left, right, weight) = loft_section_interval(&key_positions, position);
            vec![
                placed_profiles[left]
                    .iter()
                    .zip(&placed_profiles[right])
                    .map(|(&a, &b)| a.lerp(b, weight))
                    .collect(),
            ]
        })
        .collect();
    let mut mesh = build_profile_mesh(
        first,
        layout,
        &Extrude {
            amount: 1.0,
            segments: parameters.len() - 1,
            cap_start: caps[0],
            cap_end: caps[1],
            uv: true,
        },
        Some(levels),
        None,
    )?;
    place_loft_rings(
        &mut mesh,
        width,
        path,
        parameters.into_iter().map(|(_, t)| t),
    )?;
    Ok(mesh)
}

fn loft_mesh(scene: &Scene<'_>, record: &Chunk<'_>) -> Result<PolyMesh, String> {
    let parts = fields(record)?;
    let count = value(&parts, 0x097e)
        .and_then(word)
        .filter(|&count| (1..=128).contains(&count))
        .ok_or("Unsupported MAX Loft section count")? as usize;
    let refs = references(&parts)?;
    let [curves @ .., path] = refs.get(..9).ok_or("Incomplete MAX Loft references")? else {
        return Err("Invalid MAX Loft reference layout".into());
    };
    let sections = &refs[9..];
    if sections.is_empty() || sections.len() > count {
        return Err("Invalid MAX Loft section references".into());
    }
    for (channel, &index) in curves.iter().enumerate() {
        neutral_loft_curve(scene, index, channel)?;
    }
    let [shape_steps, path_steps] =
        words(value(&parts, 0x0a82).ok_or("Missing MAX Loft step settings")?)?
            .try_into()
            .map_err(|_| "Invalid MAX Loft step settings")?;
    let steps = (path_steps as usize)
        .checked_add(1)
        .filter(|&n| n <= 128)
        .ok_or("Unsupported MAX Loft path steps")?;
    let frame = chunks(value(&parts, 0x0974).ok_or("Missing MAX Loft path frame")?)?;
    let (adjustment, offset) = loft_placement(&frame)?;
    if adjustment.linear != Transform::IDENTITY.linear
        || adjustment.translation != Vec3::ZERO
        || offset != Vec3::ZERO
    {
        return Err("Unsupported MAX Loft path placement adjustment".into());
    }
    let mut keys = Vec::new();
    for record in parts.iter().filter(|field| field.id == 0x0988) {
        let frame = fields(record)?;
        let position = value(&frame, 0x03f2)
            .and_then(word)
            .map(f32::from_bits)
            .filter(|position| (0.0..=1.0).contains(position))
            .ok_or("Invalid MAX Loft section path position")?;
        let position = f64::from(position.abs());
        let placement = chunks(value(&frame, 0x03e8).ok_or("Missing MAX Loft section placement")?)?;
        let (adjustment, offset) = loft_placement(&placement)?;
        if offset != Vec3::ZERO || !supported_loft_section_frame(adjustment, count == 1) {
            return Err("Unsupported MAX Loft section placement adjustment".into());
        }
        let index = value(&placement, 0x03f2)
            .and_then(word)
            .filter(|&index| index > 0 && index as usize <= sections.len())
            .ok_or("Invalid MAX Loft section reference index")? as usize
            - 1;
        keys.push(LoftSectionKey {
            position,
            section: index,
            placement: adjustment,
        });
    }
    if keys.len() != count
        || keys[0].position != 0.0
        || keys
            .windows(2)
            .any(|pair| pair[0].position >= pair[1].position)
    {
        return Err("Invalid MAX Loft section order".into());
    }
    let frame = chunks(value(&frame, 0x03e8).ok_or("Missing MAX Loft path transform")?)?;
    let frame = saved_matrix3(value(&frame, 0x03e8).ok_or("Missing MAX Loft path matrix")?)?;
    let path = scene.get(*path)?;
    if !matches!(scene.guid(path), Some(0xa | 0x1040)) {
        return Err("Unsupported MAX Loft path shape".into());
    }
    let mut paths = spline_profiles(path.payload, false)?;
    if paths.len() != 1 {
        return Err("Unsupported MAX Loft with multiple paths".into());
    }
    let path = &mut paths[0];
    for knot in path.iter_mut() {
        knot.point = frame.apply(knot.point);
        knot.incoming = frame.apply(knot.incoming);
        knot.outgoing = frame.apply(knot.outgoing);
    }
    let caps = match words(value(&parts, 0x0aa0).ok_or("Missing MAX Loft cap options")?)?.as_slice()
    {
        &[start @ (0 | 1), end @ (0 | 1)] => [start == 1, end == 1],
        _ => return Err("Unsupported MAX Loft cap options".into()),
    };
    if words(value(&parts, 0x0aaa).ok_or("Missing MAX Loft skin options")?)? != [1, 1] {
        return Err("Unsupported MAX Loft skin options".into());
    }
    let sections = sections
        .iter()
        .map(|&index| loft_section(scene, scene.get(index)?))
        .collect::<Result<Vec<_>, _>>()?;
    let mut mesh = if count == 1 {
        let key = &keys[0];
        let (section, placement) = &sections[key.section];
        let placement = key.placement.compose(*placement);
        let profile = sampled(section)
            .into_iter()
            .map(|p| placement.apply(p))
            .collect();
        sweep_loft(profile, path, steps, caps)?
    } else {
        let shape_steps = (shape_steps as usize)
            .checked_add(1)
            .filter(|&n| n <= 128)
            .ok_or("Unsupported MAX Loft shape steps")?;
        sweep_loft_sections(&sections, &keys, path, shape_steps, steps, caps)?
    };
    // The saved path matrix is the sweep's working frame. Restore the
    // generated rings to the spline's object space before the node PRS.
    apply_mesh_placement(&mut mesh, frame.inverse()?)?;
    Ok(mesh)
}

#[path = "max_symmetry.rs"]
mod max_symmetry;

const SYMMETRY: u64 = 0x0be41a6e2d7e702b;

fn apply_symmetry(
    scene: &Scene<'_>,
    modifier: &Chunk<'_>,
    application: &Chunk<'_>,
    mesh: &mut PolyMesh,
) -> Result<bool, String> {
    let refs = references(&fields(modifier)?)?;
    let [parameters, gizmo, u32::MAX] = refs.as_slice() else {
        return Err("Unsupported MAX Symmetry references".into());
    };
    let parameters = scene.get(*parameters)?;
    let params = fields(parameters)?;
    if scene.guid(parameters) != Some(0x82)
        || value(&params, 0x2034) != Some(&u32::MAX.to_le_bytes())
    {
        return Err("Unsupported animated MAX Symmetry parameters".into());
    }
    let mut settings = [None; 19];
    for field in params.iter().filter(|field| field.id == 0x100e) {
        if field.payload == [0x10, 0, 0x11, 0, 0, 0, 4, 0, 0x81, 0, 0, 0, 0, 0, 0x40] {
            continue;
        }
        let [lo, hi, .., 0x40 | 0xc0, a, b, c, d] = field.payload else {
            return Err("Unsupported MAX Symmetry parameter record".into());
        };
        if field.payload.len() != 19 {
            return Err("Invalid MAX Symmetry parameter size".into());
        }
        let slot = u16::from_le_bytes([*lo, *hi]) as usize;
        let slot = settings
            .get_mut(slot)
            .ok_or("Unknown MAX Symmetry parameter")?;
        if slot.replace(u32::from_le_bytes([*a, *b, *c, *d])).is_some() {
            return Err("Duplicate MAX Symmetry parameter".into());
        }
    }
    // Current-format planar single-axis X modifiers in the sample set.
    // Require the observed legacy and axis flags to agree. Slot 9 is the
    // observed planar X direction override; see `symmetry_keep_positive`.
    let [
        Some(0),
        Some(1),
        Some(weld @ 0..=1),
        Some(threshold),
        Some(flip),
        Some(0),
        Some(1),
        Some(0),
        Some(0),
        Some(direction),
        Some(0),
        Some(0),
        Some(2),
        Some(0),
        Some(2),
        Some(0),
        None,
        Some(0),
        Some(slice_threshold),
    ] = settings
    else {
        return Err("Unsupported MAX Symmetry axis or mode".into());
    };
    if direction == 1 && slice_threshold != threshold {
        return Err("Unsupported MAX Symmetry separate slice and weld thresholds".into());
    }
    let threshold = f32::from_bits(threshold) as f64;
    let keep_positive = symmetry_keep_positive(flip, direction)?;
    let app = fields(application)?;
    let context =
        modifier_context(value(&app, 0x2510).ok_or("Missing MAX Symmetry context matrix")?)?;
    let object_to_gizmo = prs_transform(scene, *gizmo)?.inverse()?.compose(context);
    mirror_mesh_in_frame(mesh, object_to_gizmo, keep_positive, weld == 1, threshold)?;
    // Only the observed static X-direction override needs final-GLB cleanup.
    Ok(direction == 1)
}

/// Bounded preview of the observed planar X direction override.
///
/// The stock current-format layout stores the legacy flip in slot 4 and keeps
/// slot 9 zero. One observed alternate layout leaves every other guard the
/// same but stores `1` in slot 9 while slot 4 is `0`; that selects the negative
/// X half in the saved gizmo frame. This is deliberately narrow: slot 9 = 0
/// preserves the previous flip-only behaviour exactly, both flags at once are
/// ambiguous and rejected, and any value outside `0..=1` is rejected.
fn symmetry_keep_positive(flip: u32, direction: u32) -> Result<bool, String> {
    match (flip, direction) {
        (0..=1, 0) => Ok(flip == 0),
        (0, 1) => Ok(false),
        (1, 1) => Err("Unsupported simultaneous MAX Symmetry flip and direction flags".into()),
        _ => Err("Unsupported MAX Symmetry axis or mode".into()),
    }
}

fn mirror_mesh_in_frame(
    mesh: &mut PolyMesh,
    object_to_gizmo: Transform,
    keep_positive: bool,
    weld: bool,
    threshold: f64,
) -> Result<(), String> {
    let gizmo_to_object = object_to_gizmo.inverse()?;
    let points: Vec<_> = mesh
        .verts
        .iter()
        .map(|&point| {
            let p = object_to_gizmo.apply(point);
            [p.x, p.y, p.z]
        })
        .collect();
    let mut triangles = Vec::new();
    let mut sources = Vec::new();
    for (face_index, face) in mesh.faces.iter().enumerate() {
        let triangulation = mesh.triangulate_face_corners(face_index);
        if triangulation.is_empty() {
            return Err("MAX Symmetry could not triangulate an input face".into());
        }
        for corners in triangulation {
            triangles.push(corners.map(|i| face.verts[i]));
            sources.push((face_index, corners));
        }
    }
    let (points, reflected) =
        max_symmetry::mirror_triangles(&points, &triangles, 0, keep_positive, weld, threshold)?;
    if reflected.is_empty() {
        return Err("MAX Symmetry produced an empty mesh".into());
    }
    mesh.verts = points
        .into_iter()
        .map(|[x, y, z]| gizmo_to_object.apply(Vec3::new(x, y, z)))
        .collect();
    mesh.faces = reflected
        .into_iter()
        .map(|result| {
            let (face_index, corners) = sources[result.source];
            let mut face = mesh.faces[face_index].clone();
            face.verts = result.indices.into_iter().collect();
            if face.uvs.len() == mesh.faces[face_index].verts.len() {
                let source = corners.map(|i| face.uvs[i]);
                face.uvs = result
                    .weights
                    .into_iter()
                    .map(|weight| {
                        [0, 1].map(|axis| {
                            (0..3)
                                .map(|i| f64::from(source[i][axis]) * weight[i])
                                .sum::<f64>() as f32
                        })
                    })
                    .collect();
            }
            face
        })
        .collect();
    mesh.compact_unused_verts();
    Ok(())
}

fn apply_mesh_placement(mesh: &mut PolyMesh, placement: Transform) -> Result<(), String> {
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
    Ok(())
}

struct Part {
    name: String,
    group: String,
    mesh: Arc<PolyMesh>,
    drop_exact_zero_area: bool,
}

/// The radial Line path only owns an empty stack or a single UVW Map. Any
/// other stack stays on the normal Extrude/Sweep/Lathe/Bevel path.
fn radial_line_stack(scene: &Scene<'_>, stack: &[StackModifier<'_>]) -> bool {
    stack.is_empty()
        || (stack.len() == 1
            && scene
                .get(stack[0].reference)
                .is_ok_and(|modifier| scene.guid(modifier) == Some(UVW_MAP)))
}

const CHAMFER_BOX: u64 = 0x48ea0f971ad73f40;
const CHAMFER_BOX_UVW_SCOPE: u32 = 0x1000_0100;

struct ChamferBox {
    width: f64,
    length: f64,
    height: f64,
    fillet: f64,
}

/// Reads the observed static class-8 ChamferBox ParamBlock. Only one segment
/// per axis, generated texture coordinates and flat shading are accepted.
fn chamfer_box_parameters(params: &Chunk<'_>) -> Result<ChamferBox, String> {
    let parameters = fields(params)?;
    let [count, version, slots @ ..] = parameters.as_slice() else {
        return Err("Incomplete MAX ChamferBox parameter block".into());
    };
    if count.id != 0x0001
        || count.is_container
        || count.payload != 10u32.to_le_bytes()
        || version.id != 0x0005
        || version.is_container
        || version.payload != 1u16.to_le_bytes()
        || slots.len() != 10
    {
        return Err("Unsupported MAX ChamferBox parameter block layout".into());
    }
    let mut values = [0_u32; 10];
    for (index, (slot, output)) in slots.iter().zip(&mut values).enumerate() {
        if slot.id != 0x0002 || !slot.is_container {
            return Err("Unsupported MAX ChamferBox parameter record".into());
        }
        let parts = fields(slot)?;
        let (key, scalar) = if index < 8 {
            let [key, marker, scalar] = parts.as_slice() else {
                return Err("Unsupported or animated MAX ChamferBox parameter slot".into());
            };
            if marker.id != 0x0004 || marker.is_container || !marker.payload.is_empty() {
                return Err("Unsupported or animated MAX ChamferBox parameter slot".into());
            }
            (key, scalar)
        } else {
            let [key, scalar] = parts.as_slice() else {
                return Err("Unsupported or animated MAX ChamferBox parameter slot".into());
            };
            (key, scalar)
        };
        let scalar_id = if index < 4 { 0x0100 } else { 0x0101 };
        if key.id != 0x0003
            || key.is_container
            || key.payload != (index as u32).to_le_bytes()
            || scalar.id != scalar_id
            || scalar.is_container
            || scalar.payload.len() != 4
        {
            return Err("Unsupported MAX ChamferBox parameter layout".into());
        }
        *output = word(scalar.payload).ok_or("Incomplete MAX ChamferBox parameter value")?;
    }
    let dimension = |slot: usize| {
        let value = f64::from(f32::from_bits(values[slot]));
        (value.is_finite() && value > 0.0)
            .then_some(value)
            .ok_or("Unsupported MAX ChamferBox dimension")
    };
    let length = dimension(0)?;
    let width = dimension(1)?;
    let height = dimension(2)?;
    let fillet = dimension(3)?;
    if values[4..=7].iter().any(|&value| value != 1) || values[8] != 1 || values[9] != 0 {
        return Err("Unsupported MAX ChamferBox segments, mapping or smoothing".into());
    }
    if fillet >= width.min(length).min(height) * 0.5 {
        return Err("MAX ChamferBox fillet is too large".into());
    }
    Ok(ChamferBox {
        width,
        length,
        height,
        fillet,
    })
}

/// The observed ChamferBox UVW Map application stores only an identity context,
/// input bounds and the 0x10000100 whole-object scope flag. No local data chunk
/// is accepted, because its UVs are applied exactly once by this preview.
fn require_chamfer_box_uvw_application(application: &Chunk<'_>) -> Result<[f64; 6], String> {
    let app = fields(application)?;
    let [context, bounds, scope] = app.as_slice() else {
        return Err("Unsupported MAX ChamferBox UVW Map application".into());
    };
    if context.id != UVW_MAP_CONTEXT
        || context.is_container
        || context.payload.len() != UVW_MAP_CONTEXT_BYTES
        || bounds.id != UVW_MAP_BOUNDS
        || bounds.is_container
        || bounds.payload.len() != UVW_MAP_BOUNDS_BYTES
        || scope.id != UVW_MAP_WHOLE_OBJECT
        || scope.is_container
        || scope.payload != CHAMFER_BOX_UVW_SCOPE.to_le_bytes().as_slice()
    {
        return Err("Unsupported MAX ChamferBox UVW Map application".into());
    }
    require_identity_application(application, "ChamferBox UVW Map")?;
    application_bbox(application, "ChamferBox UVW Map")
}

fn chamfer_box_bbox_close(actual: [f64; 6], saved: [f64; 6]) -> bool {
    let span = (saved[3] - saved[0])
        .abs()
        .max((saved[4] - saved[1]).abs())
        .max((saved[5] - saved[2]).abs())
        .max(1.0);
    let tolerance = 1e-5 * span;
    actual
        .iter()
        .zip(saved)
        .all(|(&actual, saved)| (actual - saved).abs() <= tolerance)
}

fn chamfer_box_face(mesh: &mut PolyMesh, verts: &[usize], interior: Vec3) {
    let face = mesh.add_face(verts.to_vec(), 0, None);
    if mesh.face_normal(face).dot(mesh.face_centroid(face) - interior) < 0.0 {
        mesh.faces[face].verts.reverse();
    }
    let corners = mesh.faces[face].verts.len();
    mesh.faces[face].uvs = (0..corners)
        .map(|corner| {
            [
                if corner == 0 || corner == 3 { 0.0 } else { 1.0 },
                if corner < 2 { 0.0 } else { 1.0 },
            ]
        })
        .collect();
}

/// Rebuilds the one-segment ChamferBox preview as 24 corner points, six
/// principal quads, twelve edge quads and eight corner triangles. The generated
/// UVs are preview-only and are replaced by the following UVW Map.
fn chamfer_box_geometry(settings: &ChamferBox) -> PolyMesh {
    let half_width = settings.width * 0.5;
    let half_length = settings.length * 0.5;
    let height = settings.height;
    let fillet = settings.fillet;
    let inset_width = half_width - fillet;
    let inset_length = half_length - fillet;
    let mut mesh = PolyMesh::new();
    for corner in 0..8usize {
        let sx = if corner & 4 != 0 { 1.0 } else { -1.0 };
        let sy = if corner & 2 != 0 { 1.0 } else { -1.0 };
        let sz = if corner & 1 != 0 { 1.0 } else { -1.0 };
        let (z, inset_z) = if sz > 0.0 {
            (height, height - fillet)
        } else {
            (0.0, fillet)
        };
        mesh.add_vert(Vec3::new(sx * half_width, sy * inset_length, inset_z));
        mesh.add_vert(Vec3::new(sx * inset_width, sy * half_length, inset_z));
        mesh.add_vert(Vec3::new(sx * inset_width, sy * inset_length, z));
    }
    let interior = Vec3::new(0.0, 0.0, height * 0.5);
    for (corners, point) in [
        ([4usize, 6, 7, 5], 0usize),
        ([0, 1, 3, 2], 0),
        ([3, 7, 6, 2], 1),
        ([0, 4, 5, 1], 1),
        ([1, 5, 7, 3], 2),
        ([0, 2, 6, 4], 2),
    ] {
        let verts: [usize; 4] = corners.map(|corner| 3 * corner + point);
        chamfer_box_face(&mut mesh, &verts, interior);
    }
    for ix in 0..2usize {
        for iy in 0..2usize {
            let corner = ix * 4 + iy * 2;
            let next = corner + 1;
            let verts = [3 * corner, 3 * corner + 1, 3 * next + 1, 3 * next];
            chamfer_box_face(&mut mesh, &verts, interior);
        }
    }
    for ix in 0..2usize {
        for iz in 0..2usize {
            let corner = ix * 4 + iz;
            let next = corner + 2;
            let verts = [3 * corner, 3 * corner + 2, 3 * next + 2, 3 * next];
            chamfer_box_face(&mut mesh, &verts, interior);
        }
    }
    for iy in 0..2usize {
        for iz in 0..2usize {
            let corner = iy * 2 + iz;
            let next = corner + 4;
            let verts = [
                3 * corner + 1,
                3 * corner + 2,
                3 * next + 2,
                3 * next + 1,
            ];
            chamfer_box_face(&mut mesh, &verts, interior);
        }
    }
    for corner in 0..8usize {
        let verts = [3 * corner, 3 * corner + 1, 3 * corner + 2];
        chamfer_box_face(&mut mesh, &verts, interior);
    }
    mesh
}

/// Preview of the legacy ChamferBox primitive. Only the exact observed stack of
/// one channel-1 UVW Map is accepted; the primitive is rebuilt from its known
/// parameters and the sole map is applied here so it is not applied twice.
/// Native triangle order and smoothing groups are not promised.
fn chamfer_box_preview(
    scene: &Scene<'_>,
    base: &Chunk<'_>,
    stack: &[StackModifier<'_>],
) -> Result<PolyMesh, String> {
    let [entry] = stack else {
        return Err("ChamferBox preview requires exactly one UVW Map".into());
    };
    let modifier = scene.get(entry.reference)?;
    if scene.guid(modifier) != Some(UVW_MAP) {
        return Err("ChamferBox preview requires exactly one UVW Map".into());
    }
    let application = entry
        .application
        .as_ref()
        .ok_or("Missing ChamferBox UVW Map application")?;
    let saved = require_chamfer_box_uvw_application(application)?;
    let params = scene.get(
        node_reference(&fields(base)?, 0)?.ok_or("Missing MAX ChamferBox parameters")?,
    )?;
    if scene.guid(params) != Some(8) {
        return Err("Unsupported MAX ChamferBox parameter block".into());
    }
    let settings = chamfer_box_parameters(params)?;
    let expected = [
        -settings.width * 0.5,
        -settings.length * 0.5,
        0.0,
        settings.width * 0.5,
        settings.length * 0.5,
        settings.height,
    ];
    if !chamfer_box_bbox_close(expected, saved) {
        return Err("MAX ChamferBox bounds do not match its parameters".into());
    }
    let mut mesh = chamfer_box_geometry(&settings);
    let actual = point_bbox(&mesh.verts).ok_or("ChamferBox has no vertices")?;
    if !chamfer_box_bbox_close(actual, saved) {
        return Err("MAX ChamferBox geometry does not match the saved bounds".into());
    }
    UvwMap::read(scene, modifier, application)?.apply(&mut mesh)?;
    Ok(mesh)
}

fn convert_node(scene: &Scene<'_>, node: &[Chunk<'_>], object: &Chunk<'_>) -> Result<Part, String> {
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

    let (base, stack) = modifier_stack(scene, object)?;
    let deferred_unwrap = deferred_unwrap_uvw_map(scene, base, &stack);
    let stack = stack.as_slice();
    let mut extrusion_ring_width = None;
    let mut rectangle_edit = None;
    // A Line with an explicit legacy radial render mesh is a tube, not an
    // extruded profile. Only an empty stack or one UVW Map may follow it;
    // working Extrude/Sweep/Lathe/Bevel stacks stay on the normal path.
    let radial = if scene.guid(base) == Some(0x1040) && radial_line_stack(scene, stack) {
        legacy_radial_render_settings(scene, base)?
    } else {
        None
    };
    let (mut mesh, upper) = if let Some(settings) = radial {
        let (mesh, warnings) = radial_line_mesh(base.payload, &settings)?;
        for warning in warnings {
            eprintln!("WARNING: {name}: {warning}");
        }
        (mesh, stack)
    } else if scene.guid(base) == Some(CHAMFER_BOX) {
        // The sole UVW Map is consumed by the preview so the normal upper-stack
        // pass cannot project the primitive a second time.
        let mesh = chamfer_box_preview(scene, base, stack)?;
        (mesh, &[] as &[StackModifier<'_>])
    } else if scene.guid(base) == Some(0xe44f10b3) {
        (editable_mesh(base, &name)?, stack)
    } else if matches!(scene.guid(base), Some(0x192f60981bf8338d | 0x5d21369a)) {
        (editable_poly(base, &name)?, stack)
    } else if scene.guid(base) == Some(0x10b0) {
        let mesh = loft_mesh(scene, base)?;
        eprintln!("WARNING: {name}: Loft sweep reconstructed for preview");
        (mesh, stack)
    } else {
        let (modifier, upper) = stack
            .split_last()
            .ok_or("Object has no supported mesh, Extrude or Bevel")?;
        let (modifier, upper, edited) = if scene.guid(scene.get(modifier.reference)?) == Some(0x60)
        {
            let (shape_modifier, rest) = upper
                .split_last()
                .ok_or("Edit Spline has no following Extrude or Bevel")?;
            let application = modifier
                .application
                .as_ref()
                .ok_or("Missing Edit Spline modifier context")?;
            (
                shape_modifier,
                rest,
                Some(edited_spline_cache(application)?),
            )
        } else {
            (modifier, upper, None)
        };
        let application = modifier.application.as_ref();
        let modifier = scene.get(modifier.reference)?;
        let modifier_type = scene.guid(modifier);
        if !matches!(modifier_type, Some(0xa0 | 0x7f9e00001017 | SWEEP | LATHE)) {
            return Err(format!(
                "Unsupported base modifier {}",
                scene.class_name(modifier)
            ));
        }
        let mut extrude = if modifier_type == Some(0xa0) {
            Some(extrusion(scene, modifier)?)
        } else {
            None
        };
        let mut samples = 48;
        let mut upper = upper;
        rectangle_edit = if edited.is_some()
            && scene.guid(base) == Some(0x1065)
            && upper.len() >= 2
            && upper[..upper.len() - 1].iter().all(|entry| {
                scene
                    .get(entry.reference)
                    .is_ok_and(|modifier| scene.guid(modifier) == Some(0xf72b1))
            })
            && scene
                .get(upper[upper.len() - 1].reference)
                .is_ok_and(|modifier| scene.guid(modifier) == Some(EDIT_MESH))
        {
            extrude.zip(edited)
        } else {
            None
        };
        if let Some(settings) = &mut extrude {
            if edited.is_none() && scene.guid(base) == Some(0x1999) {
                if let Some((edit, rest)) = upper.split_last() {
                    if scene.guid(scene.get(edit.reference)?) == Some(0x50) {
                        let application = edit
                            .application
                            .as_ref()
                            .ok_or("Missing Edit Mesh modifier context")?;
                        samples = circle_end_edit(scene, base, application, settings)?;
                        upper = rest;
                    }
                }
            }
        }
        let spline = edited
            .or_else(|| matches!(scene.guid(base), Some(0x1040 | 0x000a)).then_some(base.payload));
        let mesh = if modifier_type == Some(LATHE) {
            let application = application.ok_or("Missing MAX Lathe modifier context")?;
            let outlines = if let Some(payload) = spline {
                spline_contours(payload)?
                    .into_iter()
                    .map(|profile| {
                        (
                            sample_spline(&profile.knots, profile.closed),
                            profile.closed,
                        )
                    })
                    .collect()
            } else if let Some(kind @ (0x1065 | 0x1999)) = scene.guid(base) {
                vec![(procedural_profile(scene, base, kind, samples)?, true)]
            } else {
                return Err("Unsupported MAX Lathe profile shape".into());
            };
            lathe_profiles(scene, modifier, application, outlines)?
        } else if modifier_type == Some(SWEEP) {
            let path = spline.ok_or("Unsupported MAX Sweep path shape")?;
            sweep_bar(scene, modifier, path)?
        } else {
            match (extrude, spline) {
                (Some(settings), Some(payload)) => {
                    let indexed = if edited.is_none() && scene.guid(base) == Some(0xa) {
                        if let Some(entry) = upper.last().filter(|entry| {
                            scene
                                .get(entry.reference)
                                .is_ok_and(|record| scene.guid(record) == Some(EDIT_MESH))
                        }) {
                            edit_mesh_extrusion_outline(base, entry.application.as_ref(), &settings)
                                .ok()
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(outline) = indexed {
                        extrusion_ring_width = Some(outline.len());
                        let mesh = mesh_for_profiles(vec![outline], &settings)?;
                        mesh
                    } else {
                        extrude_splines(spline_contours(payload)?, &settings)?
                    }
                }
                (settings, spline) => {
                    let outlines = if let Some(payload) = spline {
                        profiles(payload)?
                            .iter()
                            .map(|knots| sampled(knots))
                            .collect()
                    } else if let Some(kind @ (0x1065 | 0x1999 | NGON)) = scene.guid(base) {
                        let profile = procedural_profile(scene, base, kind, samples)?;
                        if kind == NGON {
                            let application = application
                                .ok_or("Missing MAX NGon modifier context")?;
                            require_ngon_profile_bounds(application, &profile, "NGon")?;
                        }
                        vec![profile]
                    } else {
                        return Err("Unsupported shape beneath Extrude or Bevel".into());
                    };
                    match settings {
                        Some(settings) => mesh_for_profiles(outlines, &settings)?,
                        None => mesh_for_bevel(outlines, &bevel_settings(scene, modifier)?)?,
                    }
                }
            }
        };
        (mesh, upper)
    };
    let mut edited_material = false;
    let mut used_symmetry = false;
    let mut drop_exact_zero_area = false;
    for (stack_index, entry) in upper.iter().enumerate().rev() {
        let smoothing_before = mesh.faces.iter().any(|face| face.smoothing.is_some());
        let modifier = scene.get(entry.reference)?;
        match scene.guid(modifier) {
            Some(0x10) => {
                let application = entry
                    .application
                    .as_ref()
                    .ok_or("Missing MAX Bend modifier context")?;
                apply_bend(scene, modifier, application, &mut mesh)?;
            }
            Some(0x20) => {
                let application = entry
                    .application
                    .as_ref()
                    .ok_or("Missing MAX Taper modifier context")?;
                let curved_output = curved_taper_output_application(scene, base, stack, entry);
                apply_taper(scene, modifier, application, curved_output, &mut mesh)?;
            }
            Some(guid @ (FFD_2X2X2 | FFD_3X3X3 | FFD_4X4X4)) => {
                let application = entry
                    .application
                    .as_ref()
                    .ok_or("Missing MAX FFD modifier context")?;
                let size = match guid {
                    FFD_2X2X2 => 2,
                    FFD_3X3X3 => 3,
                    _ => 4,
                };
                apply_ffd(scene, modifier, application, &mut mesh, size)?;
            }
            Some(SYMMETRY) => {
                let application = entry
                    .application
                    .as_ref()
                    .ok_or("Missing MAX Symmetry modifier context")?;
                drop_exact_zero_area |= apply_symmetry(scene, modifier, application, &mut mesh)?;
                used_symmetry = true;
            }
            Some(EDIT_MESH | EDIT_POLY) if used_symmetry => {
                return Err("Unsupported indexed MAX edits after Symmetry".into());
            }
            Some(EDIT_MESH) => {
                let application = entry
                    .application
                    .as_ref()
                    .ok_or("Missing MAX Edit Mesh modifier context")?;
                let apply_standard = |mesh: &mut PolyMesh| {
                    let stored_vertices = matches!(
                        scene.guid(base),
                        Some(0xe44f10b3 | 0x192f60981bf8338d | 0x5d21369a)
                    );
                    let stored_triangles = scene.guid(base) == Some(0xe44f10b3);
                    apply_edit_mesh(application, mesh, stored_vertices, stored_triangles, extrusion_ring_width)
                };
                if let Some((settings, spline)) = rectangle_edit {
                    // The first UVW Map after Edit Mesh is the nearest saved
                    // output context. Its bbox is only meaningful for the
                    // existing top-ring variant.
                    let output_application = upper
                        .len()
                        .checked_sub(2)
                        .and_then(|index| upper[index].application.as_ref());
                    let rectangle_result = apply_rectangle_ring_edit(
                        scene,
                        base,
                        spline,
                        &settings,
                        application,
                        output_application,
                        &mut mesh,
                    );
                    if let Err(error) = rectangle_result {
                        apply_standard(&mut mesh).map_err(|_| error)?;
                    }
                } else {
                    apply_standard(&mut mesh)?;
                }
            }
            Some(EDIT_POLY) => {
                let application = entry
                    .application
                    .as_ref()
                    .ok_or("Missing MAX Edit Poly modifier context")?;
                let stored_poly_order =
                    matches!(scene.guid(base), Some(0x192f60981bf8338d | 0x5d21369a));
                edited_material |=
                    apply_edit_poly(modifier, application, &mut mesh, stored_poly_order)?;
            }
            // The guarded Rectangle/Extrude path can skip Unwrap UVW: it only
            // changes UVs, and the final top UVW Map replaces every corner.
            Some(UNWRAP_UVW) if deferred_unwrap => {}
            Some(UVW_MAP) => {
                let application = entry
                    .application
                    .as_ref()
                    .ok_or_else(|| "missing matching modifier context".to_string());
                if stack_index == 0 && deferred_unwrap {
                    let application = application?;
                    apply_whole_object_uvw_map(scene, modifier, application, &mut mesh)?;
                } else {
                    let result = application
                        .and_then(|application| UvwMap::read(scene, modifier, application))
                        .and_then(|mapping| mapping.apply(&mut mesh));
                    if let Err(error) = result {
                        eprintln!("WARNING: {name}: UVW Map skipped: {error}");
                    }
                }
            }
            _ => {
                return Err(format!(
                    "Unsupported modifier {}",
                    scene.class_name(modifier)
                ));
            }
        }
        if smoothing_before && !mesh.faces.iter().any(|face| face.smoothing.is_some()) {
            eprintln!(
                "WARNING: {name}: {} changed topology without preserving MAX smoothing groups",
                scene.class_name(modifier)
            );
        }
    }
    apply_mesh_placement(&mut mesh, placement)?;
    let group = chain
        .iter()
        .map(|(name, _)| name.as_str())
        .collect::<Vec<_>>()
        .join("/");
    if edited_material {
        eprintln!("WARNING: {name}: Edit Poly face material ID changes were not imported");
    }
    if node_reference(node, 3)?.is_some() {
        eprintln!("WARNING: {name}: source material was not imported");
    }
    Ok(Part {
        name,
        group,
        mesh: Arc::new(mesh),
        drop_exact_zero_area,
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
    let cleanup_nodes: Vec<usize> = parts
        .iter()
        .enumerate()
        .filter_map(|(index, part)| part.drop_exact_zero_area.then_some(index))
        .collect();
    let bytes = write_scene_glb_bytes_with_options_cleanup(
        &nodes,
        unit,
        GlbSceneOptions {
            yup: true,
            ..Default::default()
        },
        &cleanup_nodes,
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
    fn symmetry_uses_a_rotated_offset_plane_and_interpolates_corner_uvs() {
        let v = Vec3::new;
        let mut mesh = PolyMesh::new();
        for point in [v(0.0, 1.0, 0.0), v(2.0, 3.0, 0.0), v(0.0, 3.0, 0.0)] {
            mesh.add_vert(point);
        }
        let face = mesh.add_face(vec![0, 1, 2], 0, None);
        mesh.faces[face].uvs = vec![[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let frame = Transform {
            linear: [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            translation: v(-2.0, 0.0, 0.0),
        };

        mirror_mesh_in_frame(&mut mesh, frame, true, true, 0.001).unwrap();

        let seam: Vec<_> = mesh
            .verts
            .iter()
            .filter(|point| (point.y - 2.0).abs() < 1e-9)
            .collect();
        assert_eq!(seam.len(), 2);
        for face in &mesh.faces {
            assert_eq!(face.verts.len(), face.uvs.len());
            for (&index, &uv) in face.verts.iter().zip(&face.uvs) {
                if (mesh.verts[index].y - 2.0).abs() < 1e-9 {
                    assert!((uv[1] - 0.5).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn symmetry_direction_override_is_narrowly_scoped() {
        // Legacy flip-only layout keeps the previous direction.
        assert_eq!(symmetry_keep_positive(0, 0), Ok(true));
        assert_eq!(symmetry_keep_positive(1, 0), Ok(false));
        // The observed alternate layout sets slot 9 with slot 4 still zero.
        assert_eq!(symmetry_keep_positive(0, 1), Ok(false));
        // Simultaneous flags and out-of-range values fail closed.
        assert!(symmetry_keep_positive(1, 1).is_err());
        assert!(symmetry_keep_positive(2, 0).is_err());
        assert!(symmetry_keep_positive(0, 2).is_err());
    }

    #[test]
    fn ffd_lattices_preserve_affine_positions_and_weight_a_moved_corner() {
        let p = Vec3::new(0.2, 0.6, 0.7);
        let displacement = Vec3::new(4.0, 2.0, -1.0);
        for size in 2_usize..=4 {
            let degree = (size - 1) as i32;
            let points: Vec<_> = (0..size.pow(3))
                .map(|i| {
                    Vec3::new(
                        (i / (size * size)) as f64 / f64::from(degree),
                        (i / size % size) as f64 / f64::from(degree),
                        (i % size) as f64 / f64::from(degree),
                    )
                })
                .collect();
            assert!((ffd_lattice_point(&points, size, p) - p).len() < 1e-12);
            let mut points = points;
            *points.last_mut().unwrap() = Vec3::new(1.0, 1.0, 1.0) + displacement;
            for p in [p, Vec3::new(1.0, 1.0, 1.0), Vec3::new(1.2, 0.7, -0.3)] {
                let expected = p + displacement * (p.x * p.y * p.z).powi(degree);
                assert!((ffd_lattice_point(&points, size, p) - expected).len() < 1e-12);
            }
        }
    }

    #[test]
    fn lathe_welds_poles_and_keeps_uv_seams_in_corner_data() {
        let profile = [
            Vec3::new(0.0, 0.0, 2.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, 0.0),
        ];
        let mut mesh = PolyMesh::new();
        add_lathe_profile(&mut mesh, &profile, false, 8, true, true).unwrap();
        assert_eq!(mesh.verts.len(), 10);
        assert_eq!(mesh.faces.len(), 16);
        for face in &mesh.faces {
            let [a, b, c] = face.verts.as_slice() else {
                panic!("Expected pole triangle");
            };
            let (a, b, c) = (mesh.verts[*a], mesh.verts[*b], mesh.verts[*c]);
            let normal = (b - a).cross(c - a);
            let center = (a + b + c) / 3.0;
            assert!(normal.dot(Vec3::new(center.x, center.y, 0.0)) > 0.0);
        }
        let seam_uvs: Vec<_> = mesh
            .faces
            .iter()
            .flat_map(|f| f.verts.iter().zip(&f.uvs))
            .filter(|&(&i, _)| i == 1)
            .map(|(_, uv)| uv[0])
            .collect();
        assert!(seam_uvs.contains(&0.0) && seam_uvs.contains(&1.0));
        let crossing = [Vec3::new(-1.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 1.0)];
        assert!(add_lathe_profile(&mut PolyMesh::new(), &crossing, false, 8, true, false).is_err());
    }

    #[test]
    fn loft_keeps_section_dimensions_along_a_curved_path() {
        let v = Vec3::new;
        let profile = vec![
            v(-1.0, -1.0, 0.0),
            v(1.0, -1.0, 0.0),
            v(1.0, 1.0, 0.0),
            v(-1.0, 1.0, 0.0),
        ];
        let path = [
            Knot {
                point: v(0.0, 0.0, 0.0),
                incoming: Vec3::ZERO,
                outgoing: v(0.0, 0.0, 5.0),
                linear: false,
            },
            Knot {
                point: v(10.0, 0.0, 10.0),
                incoming: v(5.0, 0.0, 10.0),
                outgoing: Vec3::ZERO,
                linear: false,
            },
        ];
        let mesh = sweep_loft(profile, &path, 12, [true, true]).unwrap();
        assert_eq!(mesh.verts.len(), 52);
        for (i, ring) in mesh.verts.chunks_exact(4).enumerate() {
            assert!(((ring[1] - ring[0]).len() - 2.0).abs() < 1e-9);
            if i == 12 {
                let center = ring.iter().fold(Vec3::ZERO, |sum, &point| sum + point) / 4.0;
                assert!((center - path[1].point).len() < 1e-9);
                assert!(ring.iter().all(|point| (point.x - center.x).abs() < 1e-9));
            }
        }
        assert_eq!(mesh.faces.len(), 52);
        assert!(transport_axis(v(0.0, 0.0, 1.0), v(0.0, 0.0, -1.0), v(1.0, 0.0, 0.0)).is_none());
    }

    #[test]
    fn loft_keeps_original_path_space_and_authored_span_boundaries() {
        let linear = |point| Knot {
            point,
            incoming: point,
            outgoing: point,
            linear: true,
        };
        let authored = [
            Vec3::new(4.0, 5.0, 0.0),
            Vec3::new(7.0, 9.0, 0.0),
            Vec3::new(7.0, 9.0, 12.0),
        ];
        let frame = Transform {
            linear: [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            translation: Vec3::new(10.0, -2.0, 6.0),
        };
        let normalized = authored.map(|p| linear(frame.apply(p)));
        let profile =
            [(-0.3, -0.2), (0.3, -0.2), (0.3, 0.2), (-0.3, 0.2)].map(|(x, y)| Vec3::new(x, y, 0.0));
        let mut mesh = sweep_loft(profile.to_vec(), &normalized, 2, [true, true]).unwrap();
        apply_mesh_placement(&mut mesh, frame.inverse().unwrap()).unwrap();

        assert_eq!(mesh.verts.len(), 20);
        assert_eq!(mesh.faces.len(), 20);
        for (ring, expected) in mesh.verts.chunks_exact(4).step_by(2).zip(authored) {
            let center = ring.iter().copied().fold(Vec3::ZERO, |sum, p| sum + p) / 4.0;
            assert!((center - expected).len() < 1e-9);
        }
        let keys = loft_path_parameters(&normalized, 2, &[0.5]).unwrap();
        assert!((keys[2].0 - 5.0 / 17.0).abs() < 1e-9);
        assert_eq!(keys[2].1, 1.0);
        assert_eq!(keys[3].0, 0.5);
    }

    #[test]
    fn loft_accepts_rigid_tilt_only_for_a_single_section() {
        let frame = Transform {
            linear: [[0.8, 0.0, -0.6], [0.0, 1.0, 0.0], [0.6, 0.0, 0.8]],
            ..Transform::IDENTITY
        };
        assert!(supported_loft_section_frame(frame, true));
        assert!(!supported_loft_section_frame(frame, false));
        assert!((frame.apply(Vec3::new(1.0, 0.0, 0.0)) - Vec3::new(0.8, 0.0, 0.6)).len() < 1e-9);
    }

    #[test]
    fn loft_reuses_sections_at_exact_path_positions_and_caps_only_the_end() {
        let linear = |point| Knot {
            point,
            incoming: point,
            outgoing: point,
            linear: true,
        };
        let section = |width: f64| {
            let points = [(-width, -1.0), (width, -1.0), (width, 1.0), (-width, 1.0)];
            (
                points
                    .into_iter()
                    .map(|(x, y)| linear(Vec3::new(x, y, 0.0)))
                    .collect(),
                Transform::IDENTITY,
            )
        };
        let sections = [section(1.0), section(3.0)];
        let path = [linear(Vec3::ZERO), linear(Vec3::new(0.0, 0.0, 10.0))];
        let keys =
            [(0.0, 0), (0.1, 0), (0.3, 1), (0.7, 0)].map(|(position, section)| LoftSectionKey {
                position,
                section,
                placement: Transform {
                    translation: Vec3::new(position * 2.0, 0.0, 0.0),
                    ..Transform::IDENTITY
                },
            });
        let mesh = sweep_loft_sections(&sections, &keys, &path, 6, 5, [false, true]).unwrap();

        let expected = [
            (0.0_f64, 2.0),
            (1.0, 2.0),
            (2.0, 4.0),
            (3.0, 6.0),
            (4.0, 5.0),
            (6.0, 3.0),
            (7.0, 2.0),
            (8.0, 2.0),
            (10.0, 2.0),
        ];
        assert_eq!(mesh.verts.len(), 4 * expected.len());
        for (ring, (z, width)) in mesh.verts.chunks_exact(4).zip(expected) {
            assert!(ring.iter().all(|point| (point.z - z).abs() < 1e-9));
            assert!(((ring[1] - ring[0]).len() - width).abs() < 1e-9);
            assert!(((ring[1].x + ring[0].x) * 0.5 - z.min(7.0) / 5.0).abs() < 1e-9);
        }
        assert_eq!(mesh.faces.len(), 4 * (expected.len() - 1) + 2);
        let last = 4 * (expected.len() - 1);
        assert!(
            mesh.faces
                .iter()
                .rev()
                .take(2)
                .all(|face| face.verts.iter().all(|&i| i >= last))
        );
    }

    #[test]
    fn bend_deforms_a_quarter_turn_and_preserves_the_zero_radius_identity() {
        let z = std::f64::consts::FRAC_PI_2 * 10.0;
        let (x, raised) = bend_z(2.0, z, 10.0);
        assert!((x - 10.0).abs() < 1e-12);
        assert!((raised - 8.0).abs() < 1e-12);
        let (x, raised) = bend_z(2.0, z, -10.0);
        assert!((x + 10.0).abs() < 1e-12);
        assert!((raised - 12.0).abs() < 1e-12);
        assert_eq!(bend_z(2.0, z, 0.0), (2.0, z));
    }

    #[test]
    fn taper_linear_primary_z_scales_both_laterals_and_rejects_unsupported_modes() {
        fn chunk(id: u16, data: &[u8], container: bool) -> Vec<u8> {
            let mut out = id.to_le_bytes().to_vec();
            let size = (data.len() + 6) as u32 | (u32::from(container) << 31);
            out.extend(size.to_le_bytes());
            out.extend(data);
            out
        }
        fn pack_words(values: &[u32]) -> Vec<u8> {
            values.iter().flat_map(|value| value.to_le_bytes()).collect()
        }
        fn pack_floats(values: &[f32]) -> Vec<u8> {
            values.iter().flat_map(|value| value.to_le_bytes()).collect()
        }
        fn parameters(values: [u32; 8]) -> Vec<u8> {
            values
                .into_iter()
                .enumerate()
                .map(|(slot, value)| {
                    let parts = [
                        chunk(3, &(slot as u32).to_le_bytes(), false),
                        chunk(0x0100, &value.to_le_bytes(), false),
                    ]
                    .concat();
                    chunk(2, &parts, true)
                })
                .collect::<Vec<_>>()
                .concat()
        }
        let evaluate = |values: [u32; 8], bounds: [f32; 6]| -> Result<PolyMesh, String> {
            let payloads = vec![
                chunk(0x2034, &pack_words(&[1, 2, 3]), false),
                chunk(0x2034, &pack_words(&[4, 5, 6]), false),
                chunk(0x2503, &pack_floats(&[0.0, 0.0, 0.0]), false),
                parameters(values),
                chunk(0x2503, &pack_floats(&[0.0, 0.0, 0.0]), false),
                chunk(0x2504, &pack_floats(&[0.0, 0.0, 0.0, 1.0]), false),
                chunk(0x2505, &pack_floats(&[1.0, 1.0, 1.0]), false),
                [
                    chunk(
                        0x2510,
                        &pack_floats(&[
                            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
                        ]),
                        false,
                    ),
                    chunk(0x2511, &pack_floats(&bounds), false),
                ]
                .concat(),
            ];
            let classes: Vec<Class> = [
                Some(0x20),
                Some(0x2005),
                Some(0x2008),
                Some(8),
                Some(0x2008),
                Some(0x442313),
                Some(0x2010),
                Some(0x2500),
            ]
            .into_iter()
            .map(|guid| Class {
                name: String::new(),
                guid,
                super_id: None,
            })
            .collect();
            let records: Vec<Chunk<'_>> = payloads
                .iter()
                .enumerate()
                .map(|(id, payload)| Chunk {
                    id: id as u16,
                    payload,
                    is_container: true,
                })
                .collect();
            let scene = Scene {
                records,
                classes: &classes,
            };
            let mut mesh = PolyMesh::new();
            for z in [-5.0, 0.0, 5.0] {
                mesh.add_vert(Vec3::new(2.0, 3.0, z));
            }
            let face = mesh.add_face(vec![0, 1, 2], 0, None);
            mesh.faces[face].mat_id = 7;
            mesh.faces[face].uvs = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
            apply_taper(
                &scene,
                &scene.records[0],
                &scene.records[7],
                None,
                &mut mesh,
            )?;
            Ok(mesh)
        };

        let amount = 0.4_f32;
        let slots = [
            amount.to_bits(),
            0,
            2,
            2,
            0,
            0,
            5.0_f32.to_bits(),
            (-5.0_f32).to_bits(),
        ];
        let bounds = [-1.0, -1.0, -5.0, 1.0, 1.0, 5.0];
        let tapered = evaluate(slots, bounds).unwrap();
        let amount = f64::from(amount);
        for (vertex, z) in tapered.verts.iter().zip([-5.0, 0.0, 5.0]) {
            let scale = 1.0 + amount * z / 10.0;
            assert!((vertex.x - 2.0 * scale).abs() < 1e-9);
            assert!((vertex.y - 3.0 * scale).abs() < 1e-9);
            assert!((vertex.z - z).abs() < 1e-9);
        }
        assert_eq!(tapered.faces.len(), 1);
        assert_eq!(tapered.faces[0].verts.as_slice(), &[0, 1, 2]);
        assert_eq!(tapered.faces[0].mat_id, 7);
        assert_eq!(
            tapered.faces[0].uvs,
            vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
        );

        let mut curved = slots;
        curved[1] = 0.25_f32.to_bits();
        assert!(evaluate(curved, bounds).is_err());
        let mut zero_amount_curve = slots;
        zero_amount_curve[0] = 0;
        zero_amount_curve[1] = 0.25_f32.to_bits();
        assert!(evaluate(zero_amount_curve, bounds).is_err());
        let mut wrong_axis = slots;
        wrong_axis[2] = 1;
        assert!(evaluate(wrong_axis, bounds).is_err());
        let mut single_effect = slots;
        single_effect[3] = 0;
        assert!(evaluate(single_effect, bounds).is_err());
        let mut symmetric = slots;
        symmetric[4] = 1;
        assert!(evaluate(symmetric, bounds).is_err());
        let mut limited = slots;
        limited[5] = 1;
        assert!(evaluate(limited, bounds).is_err());
        let mut reflected = slots;
        reflected[0] = (-5.0_f32).to_bits();
        assert!(evaluate(reflected, bounds).is_err());
    }

    #[test]
    fn taper_curved_circle_matches_interior_rings_and_saved_bounds() {
        fn chunk(id: u16, data: &[u8], container: bool) -> Vec<u8> {
            let mut out = id.to_le_bytes().to_vec();
            let size = (data.len() + 6) as u32 | (u32::from(container) << 31);
            out.extend(size.to_le_bytes());
            out.extend(data);
            out
        }
        fn pack_words(values: &[u32]) -> Vec<u8> {
            values.iter().flat_map(|value| value.to_le_bytes()).collect()
        }
        fn pack_floats(values: &[f32]) -> Vec<u8> {
            values.iter().flat_map(|value| value.to_le_bytes()).collect()
        }
        fn parameters(values: [u32; 8]) -> Vec<u8> {
            values
                .into_iter()
                .enumerate()
                .map(|(slot, value)| {
                    let parts = [
                        chunk(3, &(slot as u32).to_le_bytes(), false),
                        chunk(0x0100, &value.to_le_bytes(), false),
                    ]
                    .concat();
                    chunk(2, &parts, true)
                })
                .collect::<Vec<_>>()
                .concat()
        }
        fn application(bounds: Option<&[f32]>, local: Option<&[u8]>) -> Vec<u8> {
            let mut parts = vec![chunk(
                0x2510,
                &pack_floats(&[
                    1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
                ]),
                false,
            )];
            if let Some(bounds) = bounds {
                parts.push(chunk(0x2511, &pack_floats(bounds), false));
            }
            if let Some(local) = local {
                parts.push(chunk(0x2512, local, false));
            }
            parts.concat()
        }

        let input_bounds = [-20.0, -20.0, 0.0, 20.0, 20.0, 30.0];
        let output_bounds = [-24.8, -24.8, 0.0, 24.8, 24.8, 30.0];
        let input_payload = application(Some(&input_bounds), Some(&[]));
        let output_payload = application(Some(&output_bounds), Some(&[]));
        let payloads = vec![
            chunk(0x2034, &pack_words(&[1, 2, 3]), false),
            chunk(0x2034, &pack_words(&[4, 5, 6]), false),
            chunk(0x2503, &pack_floats(&[0.0, 0.0, 0.0]), false),
            parameters([0, 1.0_f32.to_bits(), 2, 2, 0, 0, 0, 0]),
            chunk(0x2503, &pack_floats(&[0.0, 0.0, 0.0]), false),
            chunk(0x2504, &pack_floats(&[0.0, 0.0, 0.0, 1.0]), false),
            chunk(0x2505, &pack_floats(&[1.0, 1.0, 1.0]), false),
            input_payload,
            output_payload,
        ];
        let classes: Vec<Class> = [
            Some(0x20),
            Some(0x2005),
            Some(0x2008),
            Some(8),
            Some(0x2008),
            Some(0x442313),
            Some(0x2010),
            Some(0x2500),
            Some(0x2500),
        ]
        .into_iter()
        .map(|guid| Class {
            name: String::new(),
            guid,
            super_id: None,
        })
        .collect();
        let records: Vec<Chunk<'_>> = payloads
            .iter()
            .enumerate()
            .map(|(id, payload)| Chunk {
                id: id as u16,
                payload,
                is_container: true,
            })
            .collect();
        let scene = Scene {
            records,
            classes: &classes,
        };

        let mut source = PolyMesh::new();
        for ring in 0..6 {
            let z = 6.0 * ring as f64;
            for index in 0..8 {
                let angle = std::f64::consts::TAU * index as f64 / 8.0;
                source.add_vert(Vec3::new(20.0 * angle.cos(), 20.0 * angle.sin(), z));
            }
        }
        let apply = |input: &Chunk<'_>, output: Option<&Chunk<'_>>| {
            let mut mesh = source.clone();
            apply_taper(&scene, &scene.records[0], input, output, &mut mesh).map(|()| mesh)
        };

        let tapered = apply(&scene.records[7], Some(&scene.records[8])).unwrap();
        let expected = [20.0, 23.2, 24.8, 24.8, 23.2, 20.0];
        for (ring, radius) in tapered.verts.chunks_exact(8).zip(expected) {
            let z = ring[0].z;
            for vertex in ring {
                assert!((vertex.z - z).abs() < 1e-9);
                let actual = (vertex.x * vertex.x + vertex.y * vertex.y).sqrt();
                assert!((actual - radius).abs() < 1e-9);
            }
        }

        let bad_input_payload =
            application(Some(&[-21.0, -20.0, 0.0, 21.0, 20.0, 30.0]), None);
        let bad_input = Chunk {
            id: 0,
            payload: &bad_input_payload,
            is_container: true,
        };
        assert!(apply(&bad_input, Some(&scene.records[8])).is_err());
        let missing_input_payload = application(None, None);
        let missing_input = Chunk {
            id: 0,
            payload: &missing_input_payload,
            is_container: true,
        };
        assert!(apply(&missing_input, Some(&scene.records[8])).is_err());
        let bad_output_payload =
            application(Some(&[-25.0, -25.0, 0.0, 25.0, 25.0, 30.0]), None);
        let bad_output = Chunk {
            id: 0,
            payload: &bad_output_payload,
            is_container: true,
        };
        assert!(apply(&scene.records[7], Some(&bad_output)).is_err());
        let missing_output_payload = application(None, None);
        let missing_output = Chunk {
            id: 0,
            payload: &missing_output_payload,
            is_container: true,
        };
        assert!(apply(&scene.records[7], Some(&missing_output)).is_err());
        assert!(apply(&scene.records[7], None).is_err());
        let local_payload = application(Some(&input_bounds), Some(&[1]));
        let local = Chunk {
            id: 0,
            payload: &local_payload,
            is_container: true,
        };
        assert!(apply(&local, Some(&scene.records[8])).is_err());
    }

    #[test]
    fn spline_sampling_keeps_true_backtracking_but_skips_straight_crossed_handles() {
        let point = |x| Vec3::new(x, 0.0, 0.0);
        assert!(monotone_collinear_segment(
            point(10.0),
            point(5.7),
            point(4.3)
        ));
        assert!(!monotone_collinear_segment(
            point(10.0),
            point(18.0),
            point(-8.0)
        ));
        assert!(!monotone_collinear_segment(
            point(10.0),
            Vec3::new(5.7, 0.25, 0.0),
            point(4.3)
        ));
        assert!(!monotone_collinear_segment(
            Vec3::ZERO,
            point(1.0),
            point(-1.0)
        ));
        assert!(monotone_collinear_segment(
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::ZERO
        ));
    }

    #[test]
    fn edit_mesh_replays_moves_and_deletions_without_shifting_kept_corner_uvs() {
        fn chunk(id: u16, data: &[u8], container: bool) -> Vec<u8> {
            let mut out = id.to_le_bytes().to_vec();
            let size = (data.len() + 6) as u32 | (u32::from(container) << 31);
            out.extend(size.to_le_bytes());
            out.extend(data);
            out
        }
        let move_to = |index: u32, by: [f32; 3]| {
            let mut row = index.to_le_bytes().to_vec();
            row.extend(by.into_iter().flat_map(f32::to_le_bytes));
            row
        };
        let mut moves = 2_u32.to_le_bytes().to_vec();
        moves.extend(move_to(0, [7.0, 0.0, 0.0]));
        moves.extend(move_to(3, [0.0, 0.0, 2.0]));
        let bitfield = |tag, count: u32, mask| {
            let bytes = [count.to_le_bytes(), [mask, 0, 0, 0]].concat();
            chunk(tag, &chunk(0x2700, &bytes, false), true)
        };
        let mut mesh = PolyMesh::new();
        for (x, y) in [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0)] {
            mesh.add_vert(Vec3::new(x, y, 0.0));
        }
        mesh.add_face(vec![1, 2, 3], 0, None);
        let kept = mesh.add_face(vec![1, 3, 4], 0, None);
        mesh.add_face(vec![0, 1, 4], 0, None);
        let uv = vec![[0.2, 0.5], [0.9, 0.4], [0.5, 1.0]];
        mesh.faces[kept].uvs = uv.clone();
        let replay = |mesh: &mut PolyMesh, moved: &[u8], faces: u8, stored: bool| {
            let delta = [
                chunk(0x0100, &5_u32.to_le_bytes(), false),
                chunk(0x0110, &3_u32.to_le_bytes(), false),
                chunk(0x0140, moved, false),
                bitfield(0x0170, 5, 1),
                bitfield(0x0270, 3, faces),
                chunk(0x0300, &2_u32.to_le_bytes(), false),
                chunk(0x0320, &1_u32.to_le_bytes(), false),
                chunk(0x0324, &9_u32.to_le_bytes(), false),
                chunk(0x0328, &3_u32.to_le_bytes(), false),
                bitfield(0x0400, 4, 0),
            ]
            .concat();
            let data = chunk(0x2512, &chunk(0x4000, &delta, true), true);
            apply_edit_mesh(
                &Chunk {
                    id: 0x2500,
                    payload: &data,
                    is_container: true,
                },
                mesh,
                stored,
                stored,
                None,
            )
        };
        let mut wrong = mesh.clone();
        assert!(replay(&mut wrong, &moves, 1, false).is_err());
        assert!(replay(&mut wrong, &moves, 7, true).is_err());
        let mut duplicate = moves.clone();
        duplicate[20..24].copy_from_slice(&0_u32.to_le_bytes());
        assert!(replay(&mut wrong, &duplicate, 1, true).is_err());
        assert_eq!(wrong.verts, mesh.verts);
        assert_eq!(wrong.faces.len(), 3);
        replay(&mut mesh, &moves, 1, true).unwrap();
        assert_eq!(mesh.verts.len(), 4);
        assert_eq!(mesh.verts[2], Vec3::new(2.0, 1.0, 2.0));
        assert_eq!(mesh.faces.len(), 1);
        assert_eq!(mesh.faces[0].verts.as_slice(), &[0, 2, 3]);
        assert_eq!(mesh.faces[0].uvs, uv);
    }

    #[test]
    fn edit_poly_replays_committed_vertex_offsets_without_reordering_faces() {
        fn chunk(id: u16, data: &[u8], container: bool) -> Vec<u8> {
            let mut out = id.to_le_bytes().to_vec();
            let size = (data.len() + 6) as u32 | (u32::from(container) << 31);
            out.extend(size.to_le_bytes());
            out.extend(data);
            out
        }
        let maps = [chunk(0x0500, &[1], false), chunk(0x0510, &[0], false)].concat();
        let settings = [
            chunk(0x0400, &[], true),
            chunk(0x0410, &14_u64.to_le_bytes(), false),
            chunk(0x0410, &71_u64.to_le_bytes(), false),
            chunk(0x0440, &maps, true),
            chunk(0x0450, &0_u32.to_le_bytes(), false),
        ]
        .concat();
        let movement = |vectors: [[f32; 3]; 3], count: u32| {
            let bytes: Vec<_> = vectors
                .into_iter()
                .flatten()
                .flat_map(f32::to_le_bytes)
                .collect();
            let offsets = [
                chunk(0x12c3, &count.to_le_bytes(), false),
                chunk(0x12c4, &bytes, false),
                chunk(0x12c5, &[0, 0], false),
            ]
            .concat();
            [
                chunk(0x0230, &EDIT_POLY_TRANSFORM.to_le_bytes(), false),
                chunk(0x0234, &chunk(0x0600, &settings, true), true),
                chunk(0x0238, &offsets, true),
            ]
            .concat()
        };
        let material = [
            chunk(0x0400, &[], true),
            chunk(0x0410, &[0x3a, 0, 0, 0, 1, 0, 0, 0], false),
            chunk(0x0450, &0_u32.to_le_bytes(), false),
        ]
        .concat();
        let header: Vec<_> = [0x0200, 0x0210, 0x0220, 0x0224, 0x0228, 0x0240]
            .into_iter()
            .flat_map(|tag| chunk(tag, &[], false))
            .collect();
        let original = [
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let uv = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let replay = |history: Vec<u8>, matrix: [f32; 13], stored_order: bool| {
            let context: Vec<_> = matrix.into_iter().flat_map(f32::to_le_bytes).collect();
            let data = [
                chunk(0x2510, &context, false),
                chunk(0x2512, &[header.clone(), history].concat(), true),
            ]
            .concat();
            let app = Chunk {
                id: 0x2500,
                payload: &data,
                is_container: true,
            };
            let modifier = Chunk {
                id: 0,
                payload: &[],
                is_container: true,
            };
            let mut mesh = PolyMesh::new();
            for vertex in original {
                mesh.add_vert(vertex);
            }
            let face = mesh.add_face(vec![0, 1, 2], 0, None);
            mesh.faces[face].uvs = uv.clone();
            let result = apply_edit_poly(&modifier, &app, &mut mesh, stored_order);
            (result, mesh)
        };
        let unchanged_x = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 7.0, 8.0, 9.0, 0.0,
        ];
        let first = movement([[3.0, 0.0, 0.0], [0.0; 3], [5.0, 0.0, 0.0]], 3);
        let history = [
            first.clone(),
            chunk(0x0230, &EDIT_POLY_MATERIAL.to_le_bytes(), false),
            chunk(0x0234, &chunk(0x0600, &material, true), true),
            movement([[1.0, 0.0, 0.0]; 3], 3),
        ]
        .concat();
        let (result, mesh) = replay(history, unchanged_x, true);
        assert!(result.unwrap());
        assert_eq!(
            mesh.verts,
            [
                Vec3::new(4.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(6.0, 1.0, 0.0)
            ]
        );
        assert_eq!(mesh.faces[0].verts.as_slice(), &[0, 1, 2]);
        assert_eq!(mesh.faces[0].uvs, uv);
        for (history, stored_order) in [
            (first.clone(), false),
            ([first.clone(), movement([[0.0; 3]; 3], 2)].concat(), true),
            (
                [first.clone(), movement([[0.0, 1.0, 0.0]; 3], 3)].concat(),
                true,
            ),
            (
                [first, chunk(0x0260, &0x29_u32.to_le_bytes(), false)].concat(),
                true,
            ),
        ] {
            let (result, mesh) = replay(history, unchanged_x, stored_order);
            assert!(result.is_err());
            assert_eq!(mesh.verts, original);
        }
    }

    #[test]
    fn nested_modifier_contexts_stay_with_their_own_wrappers() {
        let wrap = |references: [u32; 3], contexts: &[u8]| {
            let mut bytes = 0x2034u16.to_le_bytes().to_vec();
            bytes.extend(18u32.to_le_bytes());
            bytes.extend(references.into_iter().flat_map(u32::to_le_bytes));
            for &context in contexts {
                bytes.extend(0x2500u16.to_le_bytes());
                bytes.extend(0x8000_0007u32.to_le_bytes());
                bytes.push(context);
            }
            bytes
        };
        let outer = wrap([3, 4, 1], &[11, 12]);
        let inner = wrap([5, 6, 2], &[21, 22]);
        let missing = wrap([5, 6, 2], &[21]);
        let cycle = wrap([5, 6, 0], &[]);
        let mut scene = Scene {
            records: vec![
                Chunk {
                    id: 0x2032,
                    payload: &outer,
                    is_container: true,
                },
                Chunk {
                    id: 0x2033,
                    payload: &inner,
                    is_container: true,
                },
                Chunk {
                    id: 0x1999,
                    payload: &[],
                    is_container: true,
                },
            ],
            classes: &[],
        };
        let read = |scene: &Scene<'_>| {
            let (base, stack) = modifier_stack(scene, &scene.records[0]).unwrap();
            assert_eq!(base.id, 0x1999);
            stack
                .into_iter()
                .map(|entry| (entry.reference, entry.application.map(|app| app.payload[0])))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            read(&scene),
            [(3, Some(11)), (4, Some(12)), (5, Some(21)), (6, Some(22))]
        );
        scene.records[1].payload = &missing;
        assert_eq!(
            read(&scene),
            [(3, Some(11)), (4, Some(12)), (5, None), (6, None)]
        );
        scene.records[1].payload = &cycle;
        assert!(modifier_stack(&scene, &scene.records[0]).is_err());
    }

    #[test]
    fn accepts_a_uniform_end_shift_and_rejects_partial_or_repeated_moves() {
        let points = 8u32.to_le_bytes();
        let faces = 12u32.to_le_bytes();
        let level = 2u32.to_le_bytes();
        let evaluate = |indices: [u32; 4], heights: [f32; 4]| {
            let mut moves = 4u32.to_le_bytes().to_vec();
            for (index, height) in indices.into_iter().zip(heights) {
                moves.extend(index.to_le_bytes());
                moves.extend([0.0f32, 0.0, height].into_iter().flat_map(f32::to_le_bytes));
            }
            let delta = [
                (0x0100, points.as_slice()),
                (0x0110, faces.as_slice()),
                (0x0140, moves.as_slice()),
                (0x0300, level.as_slice()),
            ]
            .map(|(id, payload)| Chunk {
                id,
                payload,
                is_container: false,
            });
            circle_end_shift(&delta, 4)
        };
        assert_eq!(evaluate([7, 5, 6, 4], [2.0; 4]).unwrap(), 2.0);
        assert!(evaluate([3, 5, 6, 7], [2.0; 4]).is_err());
        assert!(evaluate([7, 5, 6, 7], [2.0; 4]).is_err());
        assert!(evaluate([4, 5, 6, 7], [2.0, 2.0, 2.1, 2.0]).is_err());
    }

    #[test]
    fn reads_polygon_faces_and_preserves_primary_uv_corner_order() {
        let mut vertices = 4u32.to_le_bytes().to_vec();
        for (x, y) in [(0.0f32, 0.0f32), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            vertices.extend(0u32.to_le_bytes());
            vertices.extend([x, y, 0.0].into_iter().flat_map(f32::to_le_bytes));
        }
        let mut faces: Vec<_> = [1u32, 4, 0, 1, 2, 3]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        faces.extend(0x38u16.to_le_bytes());
        faces.extend(7u16.to_le_bytes());
        faces.extend(1u32.to_le_bytes());
        faces.extend([0; 8]);
        let channel = 1u32.to_le_bytes();
        let mut uv_points = 4u32.to_le_bytes().to_vec();
        for (x, y) in [(0.0f32, 0.0f32), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            uv_points.extend([x, y, 0.0].into_iter().flat_map(f32::to_le_bytes));
        }
        let uv_faces: Vec<_> = [4u32, 3, 2, 1, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let records = [
            (0x0100, vertices.as_slice()),
            (0x011a, faces.as_slice()),
            (0x0124, &channel),
            (0x0128, uv_points.as_slice()),
            (0x012b, uv_faces.as_slice()),
        ];
        let chunks = records.map(|(id, payload)| Chunk {
            id,
            payload,
            is_container: false,
        });
        let mesh = decode_editable_poly(&chunks, "fixture").unwrap();
        assert_eq!(mesh.faces[0].verts.as_slice(), [0, 1, 2, 3]);
        assert_eq!(
            mesh.faces[0].uvs,
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        );
        let mut truncated = chunks;
        truncated[1].payload = &faces[..faces.len() - 1];
        assert!(decode_editable_poly(&truncated, "fixture").is_err());
    }

    #[test]
    fn editable_mesh_retains_full_smoothing_masks_including_zero() {
        let mut vertices = 6u32.to_le_bytes().to_vec();
        for (x, y, z) in [
            (0.0f32, 0.0f32, 0.0f32),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (-1.0, 0.0, 0.0),
            (0.0, 0.0, -1.0),
        ] {
            vertices.extend([x, y, z].into_iter().flat_map(f32::to_le_bytes));
        }
        let mut faces = 4u32.to_le_bytes().to_vec();
        for (indices, mask) in [
            ([0u32, 1, 2], 1u32),
            ([0, 2, 3], 3),
            ([0, 3, 4], 2),
            ([0, 1, 5], 0),
        ] {
            for index in indices {
                faces.extend(index.to_le_bytes());
            }
            faces.extend(mask.to_le_bytes());
            faces.extend(0u32.to_le_bytes());
        }
        let parts = [
            (0x0914, vertices.as_slice()),
            (0x0912, faces.as_slice()),
        ]
        .map(|(id, payload)| Chunk {
            id,
            payload,
            is_container: false,
        });
        let mesh = decode_editable_mesh(&parts, "fixture").unwrap();
        assert_eq!(
            mesh.faces.iter().map(|face| face.smoothing).collect::<Vec<_>>(),
            [Some(1), Some(3), Some(2), Some(0)]
        );
    }

    #[test]
    fn editable_poly_retains_optional_smoothing_masks_and_distinguishes_missing() {
        let mut vertices = 5u32.to_le_bytes().to_vec();
        for (x, y, z) in [
            (0.0f32, 0.0f32, 0.0f32),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (-1.0, 0.0, 0.0),
        ] {
            vertices.extend(0u32.to_le_bytes());
            vertices.extend([x, y, z].into_iter().flat_map(f32::to_le_bytes));
        }
        let mut records = 4u32.to_le_bytes().to_vec();
        for (indices, mask) in [
            ([0u32, 1, 2], Some(1u32)),
            ([0, 2, 3], Some(3)),
            ([0, 3, 4], Some(2)),
            ([0, 1, 4], None),
        ] {
            records.extend((indices.len() as u32).to_le_bytes());
            for index in indices {
                records.extend(index.to_le_bytes());
            }
            records.extend((if mask.is_some() { 16u16 } else { 0 }).to_le_bytes());
            if let Some(mask) = mask {
                records.extend(mask.to_le_bytes());
            }
        }
        let parts = [
            (0x0100, vertices.as_slice()),
            (0x011a, records.as_slice()),
        ]
        .map(|(id, payload)| Chunk {
            id,
            payload,
            is_container: false,
        });
        let mesh = decode_editable_poly(&parts, "fixture").unwrap();
        assert_eq!(
            mesh.faces.iter().map(|face| face.smoothing).collect::<Vec<_>>(),
            [Some(1), Some(3), Some(2), None]
        );
    }

    #[test]
    fn wraps_cylindrical_uvs_at_the_seam_and_projects_caps() {
        let mut mesh = PolyMesh::new();
        for point in [
            Vec3::new(-1.0, 0.05, -0.5),
            Vec3::new(-1.0, -0.05, -0.5),
            Vec3::new(-1.0, -0.05, 0.5),
            Vec3::new(-1.0, 0.05, 0.5),
            Vec3::new(0.25, 0.0, 0.5),
            Vec3::new(0.0, 0.25, 0.5),
            Vec3::new(0.0, 0.0, 0.5),
        ] {
            mesh.add_vert(point);
        }
        mesh.add_face(vec![0, 1, 2, 3], 0, None);
        mesh.add_face(vec![4, 5, 6], 0, None);
        UvwMap {
            projection: Projection::Cylindrical { cap: true },
            object_to_gizmo: Transform::IDENTITY,
            tile: [1.0, 1.0],
            flip: [false, false],
        }
        .apply(&mut mesh)
        .unwrap();
        let uv = &mesh.faces[0].uvs;
        assert!((uv[0][0] - uv[1][0]).abs() < 0.02);
        assert_eq!([uv[0][1], uv[2][1]], [1.0, 0.0]);
        assert_eq!(mesh.faces[1].uvs, [[0.75, 0.5], [0.5, 0.25], [0.5, 0.5]]);
    }

    #[test]
    fn restores_numbered_editable_mesh_uvs_after_an_invalid_face() {
        let geometry = |points: [[f32; 3]; 3]| {
            let mut data = 3u32.to_le_bytes().to_vec();
            data.extend(points.into_iter().flatten().flat_map(f32::to_le_bytes));
            data
        };
        let vertices = geometry([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let faces: Vec<_> = [2u32, 0, 1, 77, 0, 0, 0, 1, 2, 0, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let channel = 1u32.to_le_bytes();
        let texture_vertices = geometry([[0.0, 0.25, 0.0], [1.0, 0.5, 0.0], [0.0, 0.75, 0.0]]);
        let texture_faces: Vec<_> = [2u32, 0, 1, 2, 2, 1, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let parts = [
            (0x0914, vertices.as_slice()),
            (0x0912, faces.as_slice()),
            (0x0959, &channel),
            (0x2394, texture_vertices.as_slice()),
            (0x2396, texture_faces.as_slice()),
        ]
        .map(|(id, payload)| Chunk {
            id,
            payload,
            is_container: false,
        });
        let mesh = decode_editable_mesh(&parts, "fixture").unwrap();
        assert_eq!(&mesh.faces[0].verts[..], [0, 1, 2]);
        assert_eq!(mesh.faces[0].uvs, [[0.0, 0.25], [1.0, 0.5], [0.0, 0.75]]);
        assert_eq!(mesh.faces.len(), 1);
        assert!(counted_rows(&faces[..faces.len() - 1], 20).is_err());
    }

    #[test]
    fn projects_box_faces_along_their_normals_with_gltf_v_origin() {
        let mut mesh = PolyMesh::new();
        for point in [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.25, 0.0, 0.0),
            Vec3::new(0.0, 0.25, 0.0),
            Vec3::new(0.0, 0.0, 0.25),
        ] {
            mesh.add_vert(point);
        }
        mesh.add_face(vec![0, 1, 2], 0, None);
        mesh.add_face(vec![0, 3, 2], 0, None);
        UvwMap {
            projection: Projection::Box,
            object_to_gizmo: Transform::IDENTITY,
            tile: [2.0, 1.0],
            flip: [true, false],
        }
        .apply(&mut mesh)
        .unwrap();
        assert_eq!(mesh.faces[0].uvs, [[1.0, 0.5], [0.5, 0.5], [1.0, 0.25]]);
        assert_eq!(mesh.faces[1].uvs, [[1.0, 0.5], [1.0, 0.25], [1.5, 0.5]]);
    }

    #[test]
    fn projects_planar_uvs_after_gizmo_transform() {
        let mut mesh = PolyMesh::new();
        mesh.add_vert(Vec3::new(0.0, 0.0, 0.0));
        mesh.add_vert(Vec3::new(0.25, 0.0, 1.0));
        mesh.add_vert(Vec3::new(0.0, 0.25, 2.0));
        mesh.add_face(vec![0, 1, 2], 0, None);
        UvwMap {
            projection: Projection::Planar,
            object_to_gizmo: Transform {
                translation: Vec3::new(-0.25, 0.25, 0.0),
                ..Transform::IDENTITY
            },
            tile: [1.0, 2.0],
            flip: [false, true],
        }
        .apply(&mut mesh)
        .unwrap();
        assert_eq!(mesh.faces[0].uvs, [[0.25, 0.5], [0.5, 0.5], [0.25, 1.0]]);
    }

    #[test]
    fn reverses_affine_gizmo_transform() {
        let mut transform = Transform {
            linear: [[0.0, -2.0, 0.0], [3.0, 0.0, 0.0], [1.0, 0.0, 4.0]],
            ..Transform::IDENTITY
        };
        transform.translation = Vec3::new(7.0, 2.0, -5.0);
        let input = Vec3::new(-2.0, 3.0, 1.25);
        let restored = transform.inverse().unwrap().apply(transform.apply(input));
        assert!((restored - input).len() < 1e-12);
    }

    #[test]
    fn bevel_keeps_a_concave_notch_and_removes_a_collinear_sample() {
        let outline = [
            (0.0, 0.0),
            (1.0, 0.0),
            (4.0, 0.0),
            (4.0, 1.0),
            (1.0, 1.0),
            (1.0, 4.0),
            (0.0, 4.0),
        ]
        .into_iter()
        .map(|(x, y)| Vec3::new(x, y, 0.0))
        .collect();
        let settings = Bevel {
            levels: vec![(0.0, 0.0), (1.0, 0.25)],
            cap_start: true,
            cap_end: true,
            uv: true,
            smooth: false,
        };
        let mesh = mesh_for_bevel(vec![outline], &settings).unwrap();
        assert_eq!(mesh.verts.len(), 12);
        assert_eq!(mesh.faces.len(), 14);
        let mut areas = [0.0; 2];
        for face in &mesh.faces {
            assert_eq!(face.verts.len(), face.uvs.len());
            if let [a, b, c] = face.verts.as_slice() {
                let [a, b, c] = [mesh.verts[*a], mesh.verts[*b], mesh.verts[*c]];
                assert!(!inside_loop(Vec3::new(2.0, 2.0, a.z), &[a, b, c]));
                areas[a.z as usize] += (b - a).cross(c - a).z.abs() * 0.5;
            }
        }
        assert_eq!(areas, [7.0, 11.25]);
    }

    #[test]
    fn bevel_rejects_a_notch_that_closes_during_expansion() {
        let outline: Vec<_> = [
            (0.0, 0.0),
            (3.0, 0.0),
            (3.0, 3.0),
            (2.0, 3.0),
            (2.0, 1.0),
            (1.0, 1.0),
            (1.0, 3.0),
            (0.0, 3.0),
        ]
        .into_iter()
        .map(|(x, y)| Vec3::new(x, y, 0.0))
        .collect();
        let mut settings = Bevel {
            levels: vec![(0.0, 0.0), (1.0, 0.49)],
            cap_start: true,
            cap_end: true,
            uv: true,
            smooth: false,
        };
        assert!(mesh_for_bevel(vec![outline.clone()], &settings).is_ok());
        settings.levels[1].1 = 0.51;
        assert!(mesh_for_bevel(vec![outline], &settings).is_err());
    }

    #[test]
    fn bevel_rejects_contact_between_simple_endpoint_outlines() {
        let square = |x: f64| {
            [(x, 0.0), (x + 1.0, 0.0), (x + 1.0, 1.0), (x, 1.0)]
                .map(|(x, y)| Vec3::new(x, y, 0.0))
                .to_vec()
        };
        let from = [square(0.0), square(3.0)];
        let to = [square(3.0), square(0.0)];
        assert!(classify_profiles(&from).is_ok());
        assert!(classify_profiles(&to).is_ok());
        assert!(validate_bevel_transition(&from, &to, &mut 0).is_err());
        let separated = [square(1.0), square(4.0)];
        assert!(validate_bevel_transition(&from, &separated, &mut 0).is_ok());
    }

    #[test]
    fn bevel_keeps_an_intermediate_shelf_without_overlapping_end_caps() {
        let levels =
            bevel_levels(0.0, &[(-2.0, 1.0), (0.0, 1.0), (-0.5, 0.0)], true, true).unwrap();
        assert_eq!(levels, [(0.0, 0.0), (-2.0, 1.0), (-2.0, 2.0), (-2.5, 2.0)]);
        let square = [(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)]
            .map(|(x, y)| Vec3::new(x, y, 0.0))
            .to_vec();
        let mesh = mesh_for_bevel(
            vec![square],
            &Bevel {
                levels,
                cap_start: true,
                cap_end: true,
                uv: true,
                smooth: false,
            },
        )
        .unwrap();
        assert_eq!(mesh.verts.len(), 16);
        let shelf: f64 = mesh
            .faces
            .iter()
            .enumerate()
            .filter(|(_, face)| {
                face.verts.len() == 4 && face.verts.iter().all(|&i| mesh.verts[i].z == -2.0)
            })
            .map(|(i, _)| mesh.face_area(i))
            .sum();
        assert!((shelf - 52.0).abs() < 1e-9);
        assert!(bevel_levels(0.0, &[(0.0, -1.0), (1.0, 0.0)], true, true).is_err());
        assert!(bevel_levels(0.0, &[(1.0, 0.0), (0.0, 1.0)], true, true).is_err());
        assert!(bevel_levels(0.0, &[(1.0, 0.0), (0.0, 1.0), (0.0, -0.5)], false, false).is_err());
    }

    #[test]
    fn bevel_preserves_a_hole_in_each_cap_and_rejects_touching_rings() {
        let square = |half: f64| {
            [(-half, -half), (half, -half), (half, half), (-half, half)]
                .map(|(x, y)| Vec3::new(x, y, 0.0))
                .to_vec()
        };
        let outlines = vec![square(2.0), square(5.0)];
        let mut settings = Bevel {
            levels: vec![(0.0, 0.0), (2.0, 1.0)],
            cap_start: true,
            cap_end: true,
            uv: true,
            smooth: false,
        };
        let mesh = mesh_for_bevel(outlines.clone(), &settings).unwrap();
        let mut uses = std::collections::HashMap::new();
        let mut cap_areas = [0.0; 2];
        for face in &mesh.faces {
            assert_eq!(face.uvs.len(), face.verts.len());
            for (&a, &b) in face.verts.iter().zip(face.verts.iter().cycle().skip(1)) {
                *uses.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
            if let [a, b, c] = face.verts.as_slice() {
                let [a, b, c] = [mesh.verts[*a], mesh.verts[*b], mesh.verts[*c]];
                let area = (b - a).cross(c - a).z / 2.0;
                cap_areas[usize::from(a.z > 0.0)] += area;
            }
        }
        assert_eq!(cap_areas, [-84.0, 140.0]);
        assert!(uses.values().all(|&count| count == 2));
        settings.levels[1].1 = -1.5;
        assert!(mesh_for_bevel(outlines, &settings).is_err());
    }

    #[test]
    fn bevel_preserves_cumulative_ring_dimensions_and_cap_uvs() {
        let points = [(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)]
            .map(|(x, y)| Vec3::new(x, y, 0.0))
            .to_vec();
        let mut settings = Bevel {
            levels: vec![(0.0, 0.0), (1.0, 1.0), (8.0, 1.0), (9.0, 0.0)],
            cap_start: true,
            cap_end: true,
            uv: true,
            smooth: false,
        };
        let mesh = mesh_for_bevel(vec![points.clone()], &settings).unwrap();
        for (ring, (height, width)) in
            mesh.verts
                .chunks_exact(4)
                .zip([(0.0, 10.0), (1.0, 12.0), (8.0, 12.0), (9.0, 10.0)])
        {
            assert!(ring.iter().all(|p| (p.z - height).abs() < 1e-9));
            assert!(((ring[1] - ring[0]).len() - width).abs() < 1e-9);
        }
        assert_eq!(mesh.faces.len(), 16);
        for face in &mesh.faces {
            assert_eq!(face.verts.len(), face.uvs.len());
            if face.verts.len() == 3 {
                let [a, b, c] = [
                    mesh.verts[face.verts[0]],
                    mesh.verts[face.verts[1]],
                    mesh.verts[face.verts[2]],
                ];
                assert_eq!((b - a).cross(c - a).z.is_sign_positive(), a.z > 0.0);
            }
        }
        settings.levels[1].1 = -5.0;
        assert!(mesh_for_bevel(vec![points], &settings).is_err());
    }

    #[test]
    fn bevel_smooth_levels_keeps_geometry_and_separates_sides_from_caps() {
        let outline = [(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)]
            .map(|(x, y)| Vec3::new(x, y, 0.0))
            .to_vec();
        let mut slots = [
            1,
            1,
            0,
            0,
            1,
            0,
            1,
            0,
            0,
            0.0_f32.to_bits(),
            1.0_f32.to_bits(),
            1.0_f32.to_bits(),
            1,
            1.0_f32.to_bits(),
            0.0_f32.to_bits(),
            0,
            0,
            0,
        ];
        let plain_settings = bevel_from_slots(&slots).unwrap();
        assert!(!plain_settings.smooth);
        let plain = mesh_for_bevel(vec![outline.clone()], &plain_settings).unwrap();
        slots[5] = 1;
        let smooth_settings = bevel_from_slots(&slots).unwrap();
        assert!(smooth_settings.smooth);
        let smooth = mesh_for_bevel(vec![outline], &smooth_settings).unwrap();

        // The flag changes only smoothing, never positions, topology or UVs.
        assert_eq!(smooth.verts, plain.verts);
        assert_eq!(smooth.faces.len(), plain.faces.len());
        for (smooth_face, plain_face) in smooth.faces.iter().zip(&plain.faces) {
            assert_eq!(smooth_face.verts, plain_face.verts);
            assert_eq!(smooth_face.uvs, plain_face.uvs);
            assert!(plain_face.smoothing.is_none());
        }

        // Two intervals over a four-corner contour emit eight side quads
        // before both caps, matching build_profile_mesh's construction order.
        let side_faces = 4 * (smooth_settings.levels.len() - 1);
        let side_group = smooth.faces[0].smoothing.expect("sides are smoothed");
        assert!(
            smooth.faces[..side_faces]
                .iter()
                .all(|face| face.smoothing == Some(side_group))
        );
        let cap_group = smooth.faces[side_faces]
            .smoothing
            .expect("caps are grouped");
        assert_ne!(cap_group, side_group);
        assert!(
            !smooth.faces[side_faces..].is_empty()
                && smooth.faces[side_faces..]
                    .iter()
                    .all(|face| face.smoothing == Some(cap_group))
        );
    }

    #[test]
    fn bevel_accepts_legacy_curved_sides_only_with_one_segment() {
        let linear = [
            1,
            1,
            0,
            0,
            1,
            0,
            1,
            0,
            0,
            0.0_f32.to_bits(),
            1.0_f32.to_bits(),
            0.25_f32.to_bits(),
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        let mut curved = linear;
        curved[3] = 1;
        let outline = [(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)]
            .map(|(x, y)| Vec3::new(x, y, 0.0))
            .to_vec();
        let linear_mesh =
            mesh_for_bevel(vec![outline.clone()], &bevel_from_slots(&linear).unwrap()).unwrap();
        let curved_mesh =
            mesh_for_bevel(vec![outline], &bevel_from_slots(&curved).unwrap()).unwrap();
        assert_eq!(curved_mesh.verts, linear_mesh.verts);
        assert_eq!(curved_mesh.faces.len(), linear_mesh.faces.len());
        for (curved_face, linear_face) in curved_mesh.faces.iter().zip(&linear_mesh.faces) {
            assert_eq!(curved_face.verts, linear_face.verts);
            assert_eq!(curved_face.uvs, linear_face.uvs);
        }

        let mut multiple = curved;
        multiple[4] = 2;
        assert!(bevel_from_slots(&multiple).is_err());
        let mut unknown = curved;
        unknown[3] = 2;
        assert!(bevel_from_slots(&unknown).is_err());
    }

    fn ngon_params_payload(
        radius: f32,
        sides: u32,
        flags: [u32; 3],
        count: u32,
        version: u16,
    ) -> Vec<u8> {
        let mut payload = max_chunk(0x0001, &count.to_le_bytes(), false);
        payload.extend(max_chunk(0x0005, &version.to_le_bytes(), false));
        let values = [radius.to_bits(), sides, flags[0], flags[1], flags[2]];
        for (slot, value) in values.into_iter().enumerate() {
            let mut parts = max_chunk(0x0003, &(slot as u32).to_le_bytes(), false);
            if matches!(slot, 0 | 1 | 3) {
                parts.extend(max_chunk(0x0004, &[], false));
            }
            let tag = if matches!(slot, 0 | 3) { 0x0100 } else { 0x0101 };
            parts.extend(max_chunk(tag, &value.to_le_bytes(), false));
            payload.extend(max_chunk(0x0002, &parts, true));
        }
        payload
    }

    fn ngon_application(bounds: [f32; 6], identity: bool) -> Vec<u8> {
        let mut context = [
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
        ];
        if !identity {
            context[0] = 2.0;
        }
        max_chunk(
            0x2500,
            &[
                max_chunk(0x2510, &pack_f32(&context), false),
                max_chunk(0x2511, &pack_f32(&bounds), false),
            ]
            .concat(),
            true,
        )
    }

    #[test]
    fn ngon_profile_matches_inscribed_bounds_and_rejects_malformed_settings() {
        let classes = [
            Class {
                name: "NGon".into(),
                guid: Some(NGON),
                super_id: None,
            },
            Class {
                name: "ParamBlock".into(),
                guid: Some(8),
                super_id: Some(8),
            },
        ];
        let base = max_chunk(0x2034, &max_pack_words(&[0, 1]), false);
        let profile_for = |radius: f32, sides: u32, flags: [u32; 3], count: u32, version: u16| {
            let payloads = [
                base.clone(),
                ngon_params_payload(radius, sides, flags, count, version),
            ];
            let scene = line_scene(&payloads, &classes);
            ngon_profile(&scene, &scene.records[0])
        };

        let profile = profile_for(2.5, 6, [0, 0, 1], 5, 2).unwrap();
        assert_eq!(profile.len(), 6);
        let expected_y = 2.5 * (std::f64::consts::PI / 6.0).cos();
        assert!((profile[0].x - 2.5).abs() < 1e-12 && profile[0].y.abs() < 1e-12);
        let bounds = point_bbox(&profile).unwrap();
        assert!((bounds[0] + 2.5).abs() < 1e-12);
        assert!((bounds[3] - 2.5).abs() < 1e-12);
        assert!((bounds[1] + expected_y).abs() < 1e-12);
        assert!((bounds[4] - expected_y).abs() < 1e-12);
        assert_eq!([bounds[2], bounds[5]], [0.0, 0.0]);

        let saved = [
            -2.5,
            -(2.5 * (std::f32::consts::PI / 6.0).cos()),
            0.0,
            2.5,
            2.5 * (std::f32::consts::PI / 6.0).cos(),
            0.0,
        ];
        let data = ngon_application(saved, true);
        let application = chunks(&data).unwrap().remove(0);
        require_ngon_profile_bounds(&application, &profile, "NGon").unwrap();

        let different = ngon_application([-2.5, -2.5, 0.0, 2.5, 2.5, 0.0], true);
        let mismatched = chunks(&different)
            .unwrap()
            .remove(0);
        assert!(require_ngon_profile_bounds(&mismatched, &profile, "NGon").is_err());
        let transformed = ngon_application(saved, false);
        let untrusted = chunks(&transformed).unwrap().remove(0);
        assert!(require_ngon_profile_bounds(&untrusted, &profile, "NGon").is_err());

        assert!(profile_for(2.5, 2, [0, 0, 1], 5, 2).is_err());
        assert!(profile_for(2.5, 101, [0, 0, 1], 5, 2).is_err());
        assert!(profile_for(0.0, 6, [0, 0, 1], 5, 2).is_err());
        assert!(profile_for(-2.5, 6, [0, 0, 1], 5, 2).is_err());
        assert!(profile_for(2.5, 6, [0, 0, 0], 5, 2).is_err());
        assert!(profile_for(2.5, 6, [1, 0, 1], 5, 2).is_err());
        assert!(profile_for(2.5, 6, [0, 0.25f32.to_bits(), 1], 5, 2).is_err());
        assert!(profile_for(2.5, 6, [0, 0, 1], 4, 2).is_err());
        assert!(profile_for(2.5, 6, [0, 0, 1], 5, 1).is_err());
    }

    #[test]
    fn sweep_bar_preserves_width_through_a_corner_and_rejects_folds() {
        let p = Vec3::new;
        let section = vec![
            p(-1.0, 0.0, 0.0),
            p(1.0, 0.0, 0.0),
            p(1.0, 2.0, 0.0),
            p(-1.0, 2.0, 0.0),
        ];
        let path = [Vec3::ZERO, p(5.0, 0.0, 0.0), p(5.0, 5.0, 0.0)];
        let mesh = sweep_planar_bar(section.clone(), &path).unwrap();
        assert_eq!(mesh.faces.len(), 12);
        assert_eq!(mesh.verts[4], p(6.0, -1.0, 0.0));
        assert_eq!(mesh.verts[5], p(4.0, 1.0, 0.0));
        assert_eq!(mesh.verts[6], p(4.0, 1.0, 2.0));
        let tight = [Vec3::ZERO, p(0.5, 0.0, 0.0), p(0.5, 5.0, 0.0)];
        assert!(sweep_planar_bar(section, &tight).is_err());
    }

    #[test]
    fn extrudes_open_strips_and_closed_two_knot_curves_in_one_shape() {
        let linear = |x, y| {
            let point = Vec3::new(x, y, 0.0);
            Knot {
                point,
                incoming: point,
                outgoing: point,
                linear: true,
            }
        };
        let closed = SplineContour {
            knots: vec![
                Knot {
                    point: Vec3::new(-1.0, 0.0, 0.0),
                    incoming: Vec3::new(-1.0, -1.0, 0.0),
                    outgoing: Vec3::new(-1.0, 1.0, 0.0),
                    linear: false,
                },
                Knot {
                    point: Vec3::new(1.0, 0.0, 0.0),
                    incoming: Vec3::new(1.0, 1.0, 0.0),
                    outgoing: Vec3::new(1.0, -1.0, 0.0),
                    linear: false,
                },
            ],
            closed: true,
        };
        let width = sampled(&closed.knots).len();
        assert_eq!(width, 24);
        let open = SplineContour {
            knots: vec![linear(2.0, 0.0), linear(3.0, 0.0), linear(3.0, 2.0)],
            closed: false,
        };
        let mesh = extrude_splines(
            vec![open, closed],
            &Extrude {
                amount: -3.0,
                segments: 2,
                cap_start: true,
                cap_end: true,
                uv: true,
            },
        )
        .unwrap();
        let first_open = width * 3;
        let open_faces = &mesh.faces[2 * width + 2 * (width - 2)..];
        assert_eq!(open_faces.len(), 4);
        assert!(open_faces.iter().all(
            |face| face.verts.len() == 4 && face.verts.iter().all(|&index| index >= first_open)
        ));
        assert_eq!(
            open_faces[0].verts.as_slice(),
            vec![first_open + 3, first_open + 4, first_open + 1, first_open]
        );
        assert_eq!(
            open_faces[0].uvs,
            vec![[0.0, 0.5], [1.0 / 3.0, 0.5], [1.0 / 3.0, 0.0], [0.0, 0.0]]
        );
        assert_eq!(mesh.verts.last().unwrap().z, -3.0);
    }

    #[test]
    fn spline_parser_preserves_explicit_flags_and_more_than_sixty_four_contours() {
        fn chunk(id: u16, data: &[u8], container: bool) -> Vec<u8> {
            let mut out = id.to_le_bytes().to_vec();
            let size = (data.len() + 6) as u32 | (u32::from(container) << 31);
            out.extend(size.to_le_bytes());
            out.extend(data);
            out
        }
        let mut shape = Vec::new();
        for index in 0..70_u32 {
            let mut packed = Vec::new();
            for x in [index as f32, index as f32 + 0.5] {
                packed.extend([1_u32, 1, 0].into_iter().flat_map(u32::to_le_bytes));
                packed.extend(
                    [x, 0.0, 0.0]
                        .repeat(3)
                        .into_iter()
                        .flat_map(f32::to_le_bytes),
                );
                packed.extend([0; 4]);
            }
            let contour = [
                chunk(0x2900, &2_u32.to_le_bytes(), false),
                chunk(0x290a, &packed, false),
                chunk(0x290d, &(index % 2).to_le_bytes(), false),
            ]
            .concat();
            shape.extend(chunk(0x2801, &contour, true));
        }
        let contours = spline_contours(&shape).unwrap();
        assert_eq!(contours.len(), 70);
        for (i, contour) in contours.iter().enumerate() {
            assert_eq!(contour.closed, i % 2 == 1);
            assert_eq!(contour.knots[0].point.x, i as f64);
        }
        assert!(profiles(&shape).is_err());
        let last = shape.len();
        shape[last - 4] = 2;
        assert!(spline_contours(&shape).is_err());
    }

    #[test]
    fn extrudes_holes_islands_and_disjoint_outlines_without_filling_voids() {
        let square = |lo: f64, hi: f64| {
            [(lo, lo), (hi, lo), (hi, hi), (lo, hi)]
                .map(|(x, y)| Vec3::new(x, y, 0.0))
                .to_vec()
        };
        let settings = Extrude {
            amount: -2.0,
            segments: 2,
            cap_start: true,
            cap_end: true,
            uv: true,
        };
        let mesh = mesh_for_profiles(
            vec![
                square(1.0, 5.0),
                square(0.0, 6.0),
                square(2.0, 3.0),
                square(8.0, 9.0),
            ],
            &settings,
        )
        .unwrap();
        let area: f64 = mesh
            .faces
            .iter()
            .filter_map(|face| {
                let [a, b, c] = face.verts.as_slice() else {
                    return None;
                };
                let [a, b, c] = [mesh.verts[*a], mesh.verts[*b], mesh.verts[*c]];
                (a.z == 0.0 && b.z == 0.0 && c.z == 0.0).then_some((b - a).cross(c - a).z * 0.5)
            })
            .sum();
        assert_eq!(area, 36.0 - 16.0 + 1.0 + 1.0);
        let mut uses = std::collections::HashMap::new();
        for face in &mesh.faces {
            assert_eq!(face.uvs.len(), face.verts.len());
            for (&a, &b) in face.verts.iter().zip(face.verts.iter().cycle().skip(1)) {
                *uses.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        assert!(uses.values().all(|&uses| uses == 2));
        assert!(mesh_for_profiles(vec![square(0.0, 3.0), square(2.0, 4.0)], &settings).is_err());
    }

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
            let mesh = mesh_for_profiles(
                vec![points.clone()],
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
            assert!(
                mesh.faces
                    .iter()
                    .all(|face| face.uvs.len() == face.verts.len())
            );
            let glb = forma_core::export::write_glb_bytes(&mesh, true).unwrap();
            assert!(glb_verify::inspect(&glb).is_ok());
        }
    }

    fn max_chunk(id: u16, data: &[u8], container: bool) -> Vec<u8> {
        let mut out = id.to_le_bytes().to_vec();
        let size = (data.len() + 6) as u32 | (u32::from(container) << 31);
        out.extend(size.to_le_bytes());
        out.extend(data);
        out
    }

    fn max_pack_words(values: &[u32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    fn pack_f32(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    fn inline_parameter(slot: u32, bits: u32) -> Vec<u8> {
        max_chunk(
            2,
            &[
                max_chunk(3, &slot.to_le_bytes(), false),
                max_chunk(0x0100, &bits.to_le_bytes(), false),
            ]
            .concat(),
            true,
        )
    }

    fn uvw_map_parameters(channel: u32) -> Vec<u8> {
        [
            (0, 0u32),
            (1, 1.0f32.to_bits()),
            (2, 1.0f32.to_bits()),
            (4, 0),
            (5, 0),
            (8, channel),
            (9, 1.0f32.to_bits()),
            (10, 1.0f32.to_bits()),
            (12, 2),
        ]
        .into_iter()
        .map(|(slot, bits)| inline_parameter(slot, bits))
        .collect::<Vec<_>>()
        .concat()
    }

    fn whole_object_application() -> Vec<u8> {
        max_chunk(
            0x2500,
            &[
                max_chunk(
                    0x2510,
                    &pack_f32(&[
                        1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
                    ]),
                    false,
                ),
                max_chunk(0x2511, &pack_f32(&[-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]), false),
                max_chunk(0x2513, &0x40000u32.to_le_bytes(), false),
            ]
            .concat(),
            true,
        )
    }

    fn rectangle_edit_spline(corners: &[(f32, f32)], z: f32) -> Vec<u8> {
        let mut packed = Vec::new();
        for &(x, y) in corners {
            packed.extend(max_pack_words(&[1, 1, 0]));
            packed.extend(pack_f32(&[x, y, z, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]));
            packed.extend([0u8; 4]);
        }
        let contour = [
            max_chunk(0x2900, &(corners.len() as u32).to_le_bytes(), false),
            max_chunk(0x290a, &packed, false),
            max_chunk(0x290d, &1u32.to_le_bytes(), false),
        ]
        .concat();
        max_chunk(0x2801, &contour, true)
    }

    fn rectangle_application(
        bounds: [f32; 6],
        moves: Option<&[(u32, [f32; 3])]>,
        selection: Option<&[u8]>,
    ) -> Vec<u8> {
        let mut app = [
            max_chunk(
                0x2510,
                &pack_f32(&[
                    1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
                ]),
                false,
            ),
            max_chunk(0x2511, &pack_f32(&bounds), false),
        ]
        .concat();
        if let Some(moves) = moves {
            let mut rows = (moves.len() as u32).to_le_bytes().to_vec();
            for &(index, xyz) in moves {
                rows.extend(index.to_le_bytes());
                rows.extend(pack_f32(&xyz));
            }
            let mut delta = [
                max_chunk(0x0100, &8u32.to_le_bytes(), false),
                max_chunk(0x0110, &12u32.to_le_bytes(), false),
                max_chunk(0x0140, &rows, false),
                max_chunk(0x0300, &2u32.to_le_bytes(), false),
            ]
            .concat();
            if let Some(selection) = selection {
                let mut bits = 8u32.to_le_bytes().to_vec();
                bits.extend(selection);
                delta.extend(max_chunk(
                    0x0400,
                    &max_chunk(0x2700, &bits, false),
                    true,
                ));
            }
            app.extend(max_chunk(0x2512, &max_chunk(0x4000, &delta, true), true));
        }
        max_chunk(0x2500, &app, true)
    }

    fn rectangle_edit_result(
        spline: &[u8],
        input_bounds: [f32; 6],
        output_bounds: [f32; 6],
        moves: &[(u32, [f32; 3])],
        selection: Option<&[u8]>,
    ) -> Result<PolyMesh, String> {
        let settings = Extrude {
            amount: 25.0,
            segments: 1,
            cap_start: true,
            cap_end: true,
            uv: selection.is_none(),
        };
        let mut mesh = extrude_splines(spline_contours(spline)?, &settings)?;
        let base_bytes = [];
        let classes = [Class {
            name: "Rectangle".into(),
            guid: Some(0x1065),
            super_id: None,
        }];
        let scene = Scene {
            records: vec![Chunk {
                id: 0,
                payload: &base_bytes,
                is_container: true,
            }],
            classes: &classes,
        };
        let edit_bytes = rectangle_application(input_bounds, Some(moves), selection);
        let output_bytes = rectangle_application(output_bounds, None, None);
        let edit = chunks(&edit_bytes)?.remove(0);
        let output = chunks(&output_bytes)?.remove(0);
        apply_rectangle_ring_edit(
            &scene,
            &scene.records[0],
            spline,
            &settings,
            &edit,
            Some(&output),
            &mut mesh,
        )?;
        Ok(mesh)
    }

    #[test]
    fn rectangle_edit_mesh_reconstructs_a_symmetric_second_ring() {
        let spline = rectangle_edit_spline(
            &[(20.0, 20.0), (-20.0, 20.0), (-20.0, -20.0), (20.0, -20.0)],
            0.0,
        );
        let moves = [
            (4, [-19.0, -19.0, -5.0]),
            (5, [19.0, -19.0, -5.0]),
            (6, [19.0, 19.0, -5.0]),
            (7, [-19.0, 19.0, -5.0]),
        ];
        let mesh = rectangle_edit_result(
            &spline,
            [-20.0, -20.0, 0.0, 20.0, 20.0, 25.0],
            [-20.0, -20.0, 0.0, 20.0, 20.0, 20.0],
            &moves,
            None,
        )
        .unwrap();
        let base = [(20.0, 20.0), (-20.0, 20.0), (-20.0, -20.0), (20.0, -20.0)];
        let top = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)];
        for index in 0..4 {
            assert!((mesh.verts[index].x - base[index].0).abs() < 1e-6);
            assert!((mesh.verts[index].y - base[index].1).abs() < 1e-6);
            assert!(mesh.verts[index].z.abs() < 1e-6);
            assert!((mesh.verts[index + 4].x - top[index].0).abs() < 1e-6);
            assert!((mesh.verts[index + 4].y - top[index].1).abs() < 1e-6);
            assert!((mesh.verts[index + 4].z - 20.0).abs() < 1e-6);
        }
    }

    #[test]
    fn rectangle_edit_mesh_reconstructs_one_cached_side_move() {
        let spline = rectangle_edit_spline(
            &[(10.0, 20.0), (-10.0, 20.0), (-10.0, -20.0), (10.0, -20.0)],
            0.0,
        );
        let moves = [
            (0, [0.0, -3.0, 0.0]),
            (1, [0.0, -3.0, 0.0]),
            (4, [0.0, -3.0, 0.0]),
            (5, [0.0, -3.0, 0.0]),
        ];
        let mesh = rectangle_edit_result(
            &spline,
            [-10.0, -20.0, 0.0, 10.0, 20.0, 25.0],
            // The following UVW context is projection/group space here.
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            &moves,
            Some(&[0x33]),
        )
        .unwrap();
        for index in [0, 1] {
            assert!((mesh.verts[index].y - 17.0).abs() < 1e-6);
            assert!((mesh.verts[index + 4].y - 17.0).abs() < 1e-6);
            assert!(mesh.verts[index].z.abs() < 1e-6);
            assert!((mesh.verts[index + 4].z - 25.0).abs() < 1e-6);
        }
        for index in [2, 3] {
            assert!((mesh.verts[index].y + 20.0).abs() < 1e-6);
            assert!((mesh.verts[index + 4].y + 20.0).abs() < 1e-6);
        }
        assert!((mesh.verts[0].x - 10.0).abs() < 1e-6);
        assert!((mesh.verts[1].x + 10.0).abs() < 1e-6);
        assert!((mesh.verts[4].x - 10.0).abs() < 1e-6);
        assert!((mesh.verts[5].x + 10.0).abs() < 1e-6);
    }

    #[test]
    fn rectangle_edit_mesh_rejects_a_flipped_side_move() {
        let spline = rectangle_edit_spline(
            &[(10.0, 20.0), (-10.0, 20.0), (-10.0, -20.0), (10.0, -20.0)],
            0.0,
        );
        let moves = [
            (0, [0.0, -43.0, 0.0]),
            (1, [0.0, -43.0, 0.0]),
            (4, [0.0, -43.0, 0.0]),
            (5, [0.0, -43.0, 0.0]),
        ];
        assert!(rectangle_edit_result(
            &spline,
            [-10.0, -20.0, 0.0, 10.0, 20.0, 25.0],
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            &moves,
            Some(&[0x33]),
        )
        .is_err());
    }

    #[test]
    fn rectangle_edit_mesh_rejects_bad_bounds_and_reversed_corners() {
        let spline = rectangle_edit_spline(
            &[(20.0, 20.0), (-20.0, 20.0), (-20.0, -20.0), (20.0, -20.0)],
            0.0,
        );
        let moves = [
            (4, [-19.0, -19.0, -5.0]),
            (5, [19.0, -19.0, -5.0]),
            (6, [19.0, 19.0, -5.0]),
            (7, [-19.0, 19.0, -5.0]),
        ];
        assert!(rectangle_edit_result(
            &spline,
            [-20.0, -20.0, 0.0, 20.0, 20.0, 25.0],
            [-20.0, -20.0, 0.0, 20.0, 20.0, 21.0],
            &moves,
            None,
        )
        .is_err());
        let reversed = rectangle_edit_spline(
            &[(20.0, 20.0), (20.0, -20.0), (-20.0, -20.0), (-20.0, 20.0)],
            0.0,
        );
        assert!(rectangle_edit_result(
            &reversed,
            [-20.0, -20.0, 0.0, 20.0, 20.0, 25.0],
            [-20.0, -20.0, 0.0, 20.0, 20.0, 20.0],
            &moves,
            None,
        )
        .is_err());
    }

    fn legacy_params_payload(slots: &[u32]) -> Vec<u8> {
        let mut payload = max_chunk(0x0005, &[0, 0], false);
        for (slot, value) in slots.iter().enumerate() {
            let body = [
                max_chunk(3, &(slot as u32).to_le_bytes(), false),
                max_chunk(0x0100, &value.to_le_bytes(), false),
            ]
            .concat();
            payload.extend(max_chunk(2, &body, true));
        }
        payload
    }

    fn bevel_from_slots(slots: &[u32]) -> Result<Bevel, String> {
        let payloads = [
            max_chunk(0x2034, &1_u32.to_le_bytes(), false),
            legacy_params_payload(slots),
        ];
        let classes = [
            Class {
                name: "Bevel".into(),
                guid: Some(0x7f9e00001017),
                super_id: None,
            },
            Class {
                name: "ParamBlock".into(),
                guid: Some(8),
                super_id: Some(8),
            },
        ];
        let scene = line_scene(&payloads, &classes);
        bevel_settings(&scene, &scene.records[0])
    }

    fn render_line_payloads(
        slots: &[u32],
        property: Option<&[u32]>,
        knots: &[([f32; 3], [f32; 3], [f32; 3])],
        linear: bool,
        closed: bool,
    ) -> (Vec<Vec<u8>>, Vec<Class>) {
        let mut packed = Vec::new();
        for (point, incoming, outgoing) in knots {
            packed.extend(max_pack_words(&[1, u32::from(linear), 0]));
            packed.extend(
                point
                    .iter()
                    .chain(incoming)
                    .chain(outgoing)
                    .flat_map(|value| value.to_le_bytes()),
            );
            packed.extend([0u8; 4]);
        }
        let contour = [
            max_chunk(0x2900, &(knots.len() as u32).to_le_bytes(), false),
            max_chunk(0x290a, &packed, false),
            max_chunk(0x290d, &u32::from(closed).to_le_bytes(), false),
        ]
        .concat();
        let mut shape = max_chunk(0x2801, &contour, true);
        let mut properties = max_chunk(
            0x2000,
            &max_chunk(0x2000, &max_pack_words(&[1]), false),
            true,
        );
        if let Some(property) = property {
            properties.extend(max_chunk(
                0x2000,
                &max_chunk(0x2000, &max_pack_words(property), false),
                true,
            ));
        }
        shape.extend(properties);
        let mut line = max_chunk(0x2034, &1u32.to_le_bytes(), false);
        line.extend(shape);
        let classes = vec![
            Class {
                name: "Line".into(),
                guid: Some(0x1040),
                super_id: None,
            },
            Class {
                name: "ParamBlock".into(),
                guid: Some(8),
                super_id: Some(8),
            },
        ];
        (vec![line, legacy_params_payload(slots)], classes)
    }

    fn line_scene<'a>(payloads: &'a [Vec<u8>], classes: &'a [Class]) -> Scene<'a> {
        Scene {
            records: payloads
                .iter()
                .enumerate()
                .map(|(id, payload)| Chunk {
                    id: id as u16,
                    payload: payload.as_slice(),
                    is_container: true,
                })
                .collect(),
            classes,
        }
    }

    fn line_settings(
        slots: &[u32],
        property: Option<&[u32]>,
        knots: &[([f32; 3], [f32; 3], [f32; 3])],
        linear: bool,
        closed: bool,
    ) -> Result<Option<RadialLineSettings>, String> {
        let (payloads, classes) = render_line_payloads(slots, property, knots, linear, closed);
        let scene = line_scene(&payloads, &classes);
        legacy_radial_render_settings(&scene, &scene.records[0])
    }

    fn line_mesh(
        slots: &[u32],
        property: Option<&[u32]>,
        knots: &[([f32; 3], [f32; 3], [f32; 3])],
        linear: bool,
        closed: bool,
    ) -> Result<(PolyMesh, Vec<String>), String> {
        let (payloads, classes) = render_line_payloads(slots, property, knots, linear, closed);
        let scene = line_scene(&payloads, &classes);
        let settings = legacy_radial_render_settings(&scene, &scene.records[0])?
            .ok_or_else(|| "Line did not request a radial render mesh".to_string())?;
        radial_line_mesh(scene.records[0].payload, &settings)
    }

    fn straight_line_knots() -> Vec<([f32; 3], [f32; 3], [f32; 3])> {
        vec![
            ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            ([0.0, 0.0, 10.0], [0.0, 0.0, 10.0], [0.0, 0.0, 10.0]),
        ]
    }

    fn radial_line_slots() -> [u32; 11] {
        let diameter = 2.0f32.to_bits();
        [diameter, 8, 0, diameter, 8, 0, 1, 1, 1, 0, 1]
    }

    #[test]
    fn legacy_line_renderer_accepts_only_the_narrow_radial_layout() {
        let knots = straight_line_knots();
        let slots = radial_line_slots();
        let radial = [1, 0, 0, 0x41a0_0000, 0, 0];
        let settings = line_settings(&slots, Some(&radial), &knots, true, false)
            .unwrap()
            .unwrap();
        assert_eq!(settings.sides, 8);
        assert!((settings.diameter - 2.0).abs() < 1e-6);

        // The property chunk may be absent in another radial variant.
        assert!(
            line_settings(&slots, None, &knots, true, false)
                .unwrap()
                .is_some()
        );

        // Disabled renderer / display mesh are not render-mesh requests.
        let mut disabled = slots;
        disabled[6] = 0;
        assert!(
            line_settings(&disabled, None, &knots, true, false)
                .unwrap()
                .is_none()
        );
        let mut no_display = slots;
        no_display[7] = 0;
        assert!(line_settings(&no_display, None, &knots, true, false).is_err());

        // The required switch pattern is exact.
        for (index, value) in [(8, 0u32), (9, 1), (10, 0)] {
            let mut bad = slots;
            bad[index] = value;
            assert!(line_settings(&bad, None, &knots, true, false).is_err());
        }
        // Invalid master/display flag values fail closed instead of silently
        // falling back to the ordinary Line path.
        for (index, value) in [(6, 2u32), (7, 2)] {
            let mut bad = slots;
            bad[index] = value;
            assert!(line_settings(&bad, None, &knots, true, false).is_err());
        }

        // Partially stored flags are ambiguous; all-absent flags are simply
        // an ordinary Line with no render-mesh request.
        assert!(line_settings(&slots[..10], None, &knots, true, false).is_err());
        assert!(
            line_settings(&slots[..5], None, &knots, true, false)
                .unwrap()
                .is_none()
        );

        // Stored viewport settings may differ from the renderer settings, but
        // they must still be valid. Slots 3..5 never drive the exported mesh.
        let mut viewport = slots;
        viewport[0] = 5.0f32.to_bits();
        viewport[1] = 12;
        viewport[3] = 1.0f32.to_bits();
        viewport[4] = 12;
        viewport[5] = 0;
        let settings = line_settings(&viewport, None, &knots, true, false)
            .unwrap()
            .unwrap();
        assert_eq!(settings.sides, 12);
        assert!((settings.diameter - 5.0).abs() < 1e-6);
        for (slot, value) in [
            (3, 0.0f32.to_bits()),
            (3, (-1.0f32).to_bits()),
            (3, f32::INFINITY.to_bits()),
            (4, 2),
            (4, 65),
            (5, 0.5f32.to_bits()),
        ] {
            let mut bad = slots;
            bad[slot] = value;
            assert!(line_settings(&bad, None, &knots, true, false).is_err());
        }

        // Renderer scalar values are validated too.
        for (slot, value) in [
            (0, 0.0f32.to_bits()),
            (0, (-1.0f32).to_bits()),
            (0, f32::INFINITY.to_bits()),
            (1, 2),
            (1, 65),
            (2, 0.5f32.to_bits()),
        ] {
            let mut bad = slots;
            bad[slot] = value;
            bad[slot + 3] = value;
            assert!(line_settings(&bad, None, &knots, true, false).is_err());
        }
    }

    #[test]
    fn radial_line_mesh_accepts_variants_and_rejects_rectangles_or_bent_paths() {
        let slots = radial_line_slots();
        let knots = straight_line_knots();
        let radial = [1, 0, 0, 0x41a0_0000, 0, 0];
        let (mesh, warnings) = line_mesh(&slots, Some(&radial), &knots, true, false).unwrap();
        assert_eq!(mesh.verts.len(), 16);
        assert!(warnings.is_empty());

        let (_, absent) = line_mesh(&slots, None, &knots, true, false).unwrap();
        assert!(absent.iter().any(|warning| warning.contains("absent")));

        for property in [
            vec![1, 0, 0, 0x41a0_0000, 0, 1],
            vec![1, 0, 0, 0x41a0_0000, 0],
            vec![1, 0, 0, 0x41a0_0000, 0, 0, 0],
        ] {
            assert!(line_mesh(&slots, Some(&property), &knots, true, false).is_err());
        }

        // Collinear monotone Bezier handles are an ordinary straight segment
        // and do not need a notice.
        let collinear = vec![
            ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 3.0]),
            ([0.0, 0.0, 10.0], [0.0, 0.0, 7.0], [0.0, 0.0, 10.0]),
        ];
        let (_, bezier_warnings) =
            line_mesh(&slots, Some(&radial), &collinear, false, false).unwrap();
        assert!(bezier_warnings.is_empty());

        // A genuinely bent two-knot path is rejected.
        let bent = vec![
            ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [4.0, 0.0, 0.0]),
            ([0.0, 0.0, 10.0], [0.0, 0.0, 7.0], [0.0, 0.0, 10.0]),
        ];
        assert!(line_mesh(&slots, None, &bent, false, false).is_err());

        // Wrong knot count, closed contours and zero-length paths are rejected.
        let three = vec![
            ([0.0, 0.0, 0.0], [0.0; 3], [0.0; 3]),
            ([0.0, 0.0, 5.0], [0.0; 3], [0.0; 3]),
            ([0.0, 0.0, 10.0], [0.0; 3], [0.0; 3]),
        ];
        assert!(line_mesh(&slots, None, &three, true, false).is_err());
        assert!(line_mesh(&slots, None, &knots, true, true).is_err());
        let zero = vec![
            ([0.0, 0.0, 0.0], [0.0; 3], [0.0; 3]),
            ([0.0, 0.0, 0.0], [0.0; 3], [0.0; 3]),
        ];
        assert!(line_mesh(&slots, None, &zero, true, false).is_err());
    }

    fn radial_property_chunks(entries: &[&[u32]]) -> Vec<u8> {
        entries
            .iter()
            .flat_map(|words| {
                max_chunk(
                    0x2000,
                    &max_chunk(0x2000, &max_pack_words(words), false),
                    true,
                )
            })
            .collect()
    }

    #[test]
    fn radial_property_accepts_the_structural_marker_and_rejects_duplicates() {
        let radial = [1, 0, 0, 0x41a0_0000, 0, 0];
        let marker = [1];

        // The marker may appear alone or coexist with the radial property.
        assert!(!validate_radial_shape_property(&radial_property_chunks(&[&marker])).unwrap());
        assert!(
            validate_radial_shape_property(&radial_property_chunks(&[&marker, &radial])).unwrap()
        );
        assert!(validate_radial_shape_property(&radial_property_chunks(&[&radial])).unwrap());
        assert!(
            validate_radial_shape_property(&radial_property_chunks(&[&marker, &radial, &marker]))
                .unwrap()
        );

        // Two candidate properties are ambiguous even when they are identical.
        assert!(
            validate_radial_shape_property(&radial_property_chunks(&[&marker, &radial, &radial]))
                .is_err()
        );
        assert!(validate_radial_shape_property(&radial_property_chunks(&[&[2, 0, 0, 0]])).is_err());
    }

    fn line_slot(index: u32, typed: u16, value: &[u8]) -> Vec<u8> {
        let body = [
            max_chunk(3, &index.to_le_bytes(), false),
            max_chunk(typed, value, false),
        ]
        .concat();
        max_chunk(2, &body, true)
    }

    #[test]
    fn line_parameters_fail_closed_on_marker_and_slot_damage() {
        let value = 7u32.to_le_bytes();
        let marker = max_chunk(0x0005, &[0, 0], false);
        let valid = [marker.clone(), line_slot(0, 0x0100, &value)].concat();
        assert_eq!(
            line_parameters::<1>(&Chunk {
                id: 0,
                payload: &valid,
                is_container: true,
            })
            .unwrap(),
            [Some(7)]
        );

        // Missing, malformed and duplicated version markers fail closed.
        assert!(
            line_parameters::<1>(&Chunk {
                id: 0,
                payload: &line_slot(0, 0x0100, &value),
                is_container: true,
            })
            .is_err()
        );
        for version in [
            max_chunk(0x0005, &[0, 1], false),
            max_chunk(0x0005, &[0, 0, 0, 0], false),
        ] {
            let payload = [version, line_slot(0, 0x0100, &value)].concat();
            assert!(
                line_parameters::<1>(&Chunk {
                    id: 0,
                    payload: &payload,
                    is_container: true,
                })
                .is_err()
            );
        }

        // Duplicate or unknown slots and unknown typed scalars are rejected.
        for payload in [
            [
                marker.clone(),
                line_slot(0, 0x0100, &value),
                line_slot(0, 0x0101, &value),
            ]
            .concat(),
            [marker.clone(), line_slot(0, 0x0102, &value)].concat(),
            [marker.clone(), line_slot(4, 0x0100, &value)].concat(),
        ] {
            assert!(
                line_parameters::<1>(&Chunk {
                    id: 0,
                    payload: &payload,
                    is_container: true,
                })
                .is_err()
            );
        }

        // Two typed scalars in one entry are a duplicate.
        let duplicate = [
            marker.clone(),
            max_chunk(
                2,
                &[
                    max_chunk(3, &0u32.to_le_bytes(), false),
                    max_chunk(0x0100, &value, false),
                    max_chunk(0x0101, &value, false),
                ]
                .concat(),
                true,
            ),
        ]
        .concat();
        assert!(
            line_parameters::<1>(&Chunk {
                id: 0,
                payload: &duplicate,
                is_container: true,
            })
            .is_err()
        );

        // An attached controller/animation is a container or a non-word value.
        for scalar in [
            max_chunk(0x0100, &value, true),
            max_chunk(0x0100, &[0, 0, 0, 0, 0, 0, 0, 0], false),
        ] {
            let payload = [
                marker.clone(),
                max_chunk(
                    2,
                    &[max_chunk(3, &0u32.to_le_bytes(), false), scalar].concat(),
                    true,
                ),
            ]
            .concat();
            assert!(
                line_parameters::<1>(&Chunk {
                    id: 0,
                    payload: &payload,
                    is_container: true,
                })
                .is_err()
            );
        }
    }

    #[test]
    fn radial_line_stack_accepts_only_empty_or_one_uvw_map() {
        let classes = [
            Class {
                name: "UVW Map".into(),
                guid: Some(0xf72b1),
                super_id: None,
            },
            Class {
                name: "Extrude".into(),
                guid: Some(0xa0),
                super_id: None,
            },
        ];
        let records = vec![
            Chunk {
                id: 0,
                payload: &[],
                is_container: true,
            },
            Chunk {
                id: 1,
                payload: &[],
                is_container: true,
            },
        ];
        let scene = Scene {
            records,
            classes: &classes,
        };
        let entry = |reference: u32| StackModifier {
            reference,
            application: None,
        };
        assert!(radial_line_stack(&scene, &[]));
        assert!(radial_line_stack(&scene, &[entry(0)]));
        assert!(!radial_line_stack(&scene, &[entry(1)]));
        assert!(!radial_line_stack(&scene, &[entry(0), entry(1)]));
        assert!(!radial_line_stack(&scene, &[entry(9)]));
    }

    #[test]
    fn radial_line_mesh_builds_watertight_capped_tube_with_seam_uvs() {
        let slots = radial_line_slots();
        let knots = straight_line_knots();
        let (mesh, _) = line_mesh(&slots, None, &knots, true, false).unwrap();
        let sides = 8;
        assert_eq!(mesh.verts.len(), 2 * sides);
        assert_eq!(mesh.faces.len(), 3 * sides - 4);

        let mut uses = std::collections::HashMap::new();
        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        for (index, face) in mesh.faces.iter().enumerate() {
            assert_eq!(face.uvs.len(), face.verts.len());
            for (&a, &b) in face.verts.iter().zip(face.verts.iter().cycle().skip(1)) {
                *uses.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
            let normal = mesh.face_normal(index);
            assert!(normal.len() > 0.5);
            if face.verts.len() == 4 {
                let center = mesh.face_centroid(index);
                assert!(normal.x * center.x + normal.y * center.y > 0.0);
                for uv in &face.uvs {
                    assert!((0.0..=1.0).contains(&uv[0]));
                    min_u = min_u.min(uv[0]);
                    max_u = max_u.max(uv[0]);
                }
            } else {
                let z = mesh.verts[face.verts[0]].z;
                assert_eq!(z, if normal.z < 0.0 { 0.0 } else { 10.0 });
            }
        }
        assert!(uses.values().all(|&count| count == 2));
        assert_eq!((min_u, max_u), (0.0, 1.0));
    }

    #[test]
    fn uvw_projection_reuses_the_existing_pass_on_a_radial_line() {
        let slots = radial_line_slots();
        let knots = straight_line_knots();
        let (mut mesh, _) = line_mesh(&slots, None, &knots, true, false).unwrap();
        UvwMap {
            projection: Projection::Planar,
            object_to_gizmo: Transform::IDENTITY,
            tile: [1.0, 1.0],
            flip: [false, false],
        }
        .apply(&mut mesh)
        .unwrap();
        for face in &mesh.faces {
            assert_eq!(face.uvs.len(), face.verts.len());
            for (&index, &uv) in face.verts.iter().zip(&face.uvs) {
                let point = mesh.verts[index];
                assert!((uv[0] - (point.x + 0.5) as f32).abs() < 1e-6);
                assert!((uv[1] - (0.5 - point.y) as f32).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn deferred_unwrap_requires_the_exact_rectangle_extrude_patterns() {
        let classes = [
            Class {
                name: "Rectangle".into(),
                guid: Some(RECTANGLE),
                super_id: None,
            },
            Class {
                name: "Extrude".into(),
                guid: Some(EXTRUDE_MODIFIER),
                super_id: None,
            },
            Class {
                name: "UVW Map".into(),
                guid: Some(UVW_MAP),
                super_id: None,
            },
            Class {
                name: "Unwrap UVW".into(),
                guid: Some(UNWRAP_UVW),
                super_id: None,
            },
            Class {
                name: "FFD 2x2x2".into(),
                guid: Some(FFD_2X2X2),
                super_id: None,
            },
            Class {
                name: "Circle".into(),
                guid: Some(0x1999),
                super_id: None,
            },
        ];
        let records = (0..classes.len() as u16)
            .map(|id| Chunk {
                id,
                payload: &[],
                is_container: true,
            })
            .collect::<Vec<_>>();
        let scene = Scene {
            records,
            classes: &classes,
        };
        let stack = |references: &[u32]| {
            references
                .iter()
                .copied()
                .map(|reference| StackModifier {
                    reference,
                    application: None,
                })
                .collect::<Vec<_>>()
        };
        let rectangle = &scene.records[0];

        for pattern in [
            vec![2, 3, 2, 1],
            vec![2, 3, 2, 4, 1],
            vec![2, 3, 4, 2, 1],
            vec![2, 3, 4, 2, 4, 1],
        ] {
            assert!(deferred_unwrap_uvw_map(&scene, rectangle, &stack(&pattern)));
        }

        assert!(!deferred_unwrap_uvw_map(
            &scene,
            rectangle,
            &stack(&[2, 2, 1])
        ));
        assert!(!deferred_unwrap_uvw_map(
            &scene,
            &scene.records[5],
            &stack(&[2, 3, 2, 1])
        ));
        assert!(!deferred_unwrap_uvw_map(
            &scene,
            rectangle,
            &stack(&[3, 2, 1])
        ));
        assert!(!deferred_unwrap_uvw_map(
            &scene,
            rectangle,
            &stack(&[2, 3, 2, 4])
        ));
        assert!(!deferred_unwrap_uvw_map(
            &scene,
            rectangle,
            &stack(&[2, 3, 4, 1])
        ));
    }

    #[test]
    fn whole_object_uvw_application_rejects_subobject_or_unknown_chunks() {
        let context = max_chunk(
            0x2510,
            &pack_f32(&[
                1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            ]),
            false,
        );
        let bounds = max_chunk(0x2511, &pack_f32(&[-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]), false);
        let scope = max_chunk(0x2513, &0x40000u32.to_le_bytes(), false);
        let check = |parts: Vec<Vec<u8>>| {
            let bytes = max_chunk(0x2500, &parts.concat(), true);
            let application = chunks(&bytes).unwrap().remove(0);
            require_whole_object_uvw_application(&application)
        };

        assert!(check(vec![context.clone(), bounds.clone(), scope.clone()]).is_ok());
        assert!(check(vec![
            context.clone(),
            max_chunk(0x2512, &[], false),
            bounds.clone(),
            scope.clone(),
        ])
        .is_err());
        assert!(check(vec![
            context.clone(),
            bounds.clone(),
            scope.clone(),
            max_chunk(0x9999, &[], false),
        ])
        .is_err());
        assert!(check(vec![
            context.clone(),
            bounds.clone(),
            max_chunk(0x2513, &0x40001u32.to_le_bytes(), false),
        ])
        .is_err());
        assert!(check(vec![
            max_chunk(0x2510, &[0; 51], false),
            bounds.clone(),
            scope.clone(),
        ])
        .is_err());
    }

    #[test]
    fn guarded_unwrap_final_map_overwrites_stale_corner_uvs_and_fails_closed() {
        let classes = [
            Class {
                name: "UVW Map".into(),
                guid: Some(UVW_MAP),
                super_id: None,
            },
            Class {
                name: "UVW Map parameters".into(),
                guid: Some(0x0008),
                super_id: None,
            },
        ];
        let modifier = max_chunk(
            0x2034,
            &[u32::MAX, 1]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
            false,
        );
        let application_bytes = whole_object_application();
        let application = chunks(&application_bytes).unwrap().remove(0);
        let stale = [[9.0f32, 9.0f32], [9.0, 9.0], [9.0, 9.0]];
        let mut mesh = PolyMesh::new();
        for point in [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.0, 4.0, 0.0),
        ] {
            mesh.add_vert(point);
        }
        mesh.add_face(vec![0, 1, 2], 0, None);
        mesh.faces[0].uvs = stale.to_vec();

        let parameters = uvw_map_parameters(0);
        let scene = Scene {
            records: vec![
                Chunk {
                    id: 0,
                    payload: &modifier,
                    is_container: true,
                },
                Chunk {
                    id: 1,
                    payload: &parameters,
                    is_container: true,
                },
            ],
            classes: &classes,
        };
        apply_whole_object_uvw_map(&scene, &scene.records[0], &application, &mut mesh).unwrap();
        assert_eq!(mesh.faces[0].uvs, [[0.5, 0.5], [-1.5, 0.5], [0.5, 4.5]]);

        let bad_parameters = uvw_map_parameters(2);
        let bad_scene = Scene {
            records: vec![
                Chunk {
                    id: 0,
                    payload: &modifier,
                    is_container: true,
                },
                Chunk {
                    id: 1,
                    payload: &bad_parameters,
                    is_container: true,
                },
            ],
            classes: &classes,
        };
        mesh.faces[0].uvs = stale.to_vec();
        assert!(apply_whole_object_uvw_map(
            &bad_scene,
            &bad_scene.records[0],
            &application,
            &mut mesh,
        )
        .is_err());
        assert_eq!(mesh.faces[0].uvs, stale);
    }

    #[test]
    fn chamfer_box_preview_builds_a_watertight_chamfered_box() {
        fn parameter_chunk(index: usize, value: u32) -> Vec<u8> {
            let scalar_id = if index < 4 { 0x0100 } else { 0x0101 };
            let mut parts = vec![max_chunk(3, &(index as u32).to_le_bytes(), false)];
            if index < 8 {
                parts.push(max_chunk(4, &[], false));
            }
            parts.push(max_chunk(scalar_id, &value.to_le_bytes(), false));
            max_chunk(2, &parts.concat(), true)
        }
        fn parameter_bytes(values: [u32; 10]) -> Vec<u8> {
            let mut bytes = [
                max_chunk(1, &10u32.to_le_bytes(), false),
                max_chunk(5, &1u16.to_le_bytes(), false),
            ]
            .concat();
            for (index, value) in values.into_iter().enumerate() {
                bytes.extend(parameter_chunk(index, value));
            }
            bytes
        }
        let values = [
            2.0f32.to_bits(),
            4.0f32.to_bits(),
            3.0f32.to_bits(),
            0.25f32.to_bits(),
            1,
            1,
            1,
            1,
            1,
            0,
        ];
        let parameters = parameter_bytes(values);
        let record = Chunk {
            id: 0,
            payload: &parameters,
            is_container: true,
        };
        let settings = chamfer_box_parameters(&record).unwrap();
        assert_eq!(
            (
                settings.width,
                settings.length,
                settings.height,
                settings.fillet
            ),
            (4.0, 2.0, 3.0, 0.25)
        );

        let mesh = chamfer_box_geometry(&settings);
        assert_eq!(mesh.verts.len(), 24);
        assert_eq!(mesh.faces.len(), 26);
        assert_eq!(
            mesh.faces
                .iter()
                .map(|face| face.verts.len() - 2)
                .sum::<usize>(),
            44
        );
        let mut edges = std::collections::HashMap::new();
        for face in &mesh.faces {
            assert_eq!(face.uvs.len(), face.verts.len());
            for (index, &a) in face.verts.iter().enumerate() {
                let b = face.verts[(index + 1) % face.verts.len()];
                *edges.entry((a.min(b), a.max(b))).or_insert(0usize) += 1;
            }
        }
        assert_eq!(edges.len(), 48);
        assert!(edges.values().all(|&uses| uses == 2));
        let interior = Vec3::new(0.0, 0.0, 1.5);
        for face in 0..mesh.faces.len() {
            assert!(mesh.face_normal(face).dot(mesh.face_centroid(face) - interior) > 0.0);
        }
        let bbox = point_bbox(&mesh.verts).unwrap();
        assert!(chamfer_box_bbox_close(bbox, [-2.0, -1.0, 0.0, 2.0, 1.0, 3.0]));

        let mut bad_segments = values;
        bad_segments[5] = 2;
        let bytes = parameter_bytes(bad_segments);
        assert!(
            chamfer_box_parameters(&Chunk {
                id: 0,
                payload: &bytes,
                is_container: true,
            })
            .is_err()
        );
        let mut bad_fillet = values;
        bad_fillet[3] = 2.0f32.to_bits();
        let bytes = parameter_bytes(bad_fillet);
        assert!(
            chamfer_box_parameters(&Chunk {
                id: 0,
                payload: &bytes,
                is_container: true,
            })
            .is_err()
        );

        let context = max_chunk(
            0x2510,
            &pack_f32(&[
                1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            ]),
            false,
        );
        let bounds = max_chunk(0x2511, &pack_f32(&[-2.0, -1.0, 0.0, 2.0, 1.0, 3.0]), false);
        let scope = max_chunk(0x2513, &0x1000_0100u32.to_le_bytes(), false);
        let application_bytes = max_chunk(0x2500, &[context.clone(), bounds, scope].concat(), true);
        let application = chunks(&application_bytes).unwrap().remove(0);
        assert_eq!(
            require_chamfer_box_uvw_application(&application).unwrap(),
            [-2.0, -1.0, 0.0, 2.0, 1.0, 3.0]
        );
        let application_bytes = max_chunk(
            0x2500,
            &[
                context,
                max_chunk(0x2512, &[], false),
                max_chunk(0x2511, &pack_f32(&[-2.0, -1.0, 0.0, 2.0, 1.0, 3.0]), false),
                max_chunk(0x2513, &0x1000_0100u32.to_le_bytes(), false),
            ]
            .concat(),
            true,
        );
        let application = chunks(&application_bytes).unwrap().remove(0);
        assert!(require_chamfer_box_uvw_application(&application).is_err());
    }
}
