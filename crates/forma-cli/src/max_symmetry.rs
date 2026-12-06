//! Clipping and reflection in the modifier gizmo frame.

use std::collections::HashMap;

/// Triangle indices and corner weights relative to the source triangle.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputFace {
    pub indices: [usize; 3],
    pub source: usize,
    pub weights: [[f64; 3]; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum CornerKind {
    /// An input vertex, identified by its index in `vertices`.
    Original(usize),
    /// A point on an input edge, identified by the undirected edge endpoints.
    Edge(usize, usize),
}

#[derive(Clone, Copy, Debug)]
struct Corner {
    kind: CornerKind,
    pos: [f64; 3],
    weights: [f64; 3],
}

impl Corner {
    fn original(vid: usize, pos: [f64; 3], weights: [f64; 3]) -> Self {
        Self {
            kind: CornerKind::Original(vid),
            pos,
            weights,
        }
    }
}

/// Slice a triangle mesh in gizmo space and reflect the retained half.
pub fn mirror_triangles(
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
    axis: usize,
    keep_positive: bool,
    weld: bool,
    threshold: f64,
) -> Result<(Vec<[f64; 3]>, Vec<OutputFace>), String> {
    if axis >= 3 || !threshold.is_finite() || threshold < 0.0 {
        return Err("Invalid MAX Symmetry plane or weld threshold".into());
    }
    if vertices
        .iter()
        .flatten()
        .any(|coordinate| !coordinate.is_finite())
    {
        return Err("Non-finite MAX Symmetry input vertex".into());
    }
    let tol = if weld { threshold.max(1e-10) } else { 1e-10 };
    let sign = if keep_positive { 1.0 } else { -1.0 };
    let mut vertex_indices = HashMap::new();
    let mut points = Vec::new();
    let mut faces = Vec::new();

    for (source, triangle) in triangles.iter().enumerate() {
        let [Some(a), Some(b), Some(c)] = triangle.map(|i| vertices.get(i)) else {
            return Err("Invalid MAX Symmetry input face index".into());
        };
        let positions = [*a, *b, *c];
        let distances = positions.map(|point| sign * point[axis]);
        let polygon = clip_triangle(triangle, &positions, &distances, axis, tol);
        if polygon.len() < 3 {
            continue;
        }
        let coplanar = polygon.iter().all(|corner| corner.pos[axis] == 0.0);
        for reflected in [false, true] {
            if reflected && coplanar {
                break;
            }
            for edge in polygon[1..].windows(2) {
                let mut corners = [polygon[0], edge[0], edge[1]];
                if cross_norm(corners[0].pos, corners[1].pos, corners[2].pos) <= 1e-15 {
                    continue;
                }
                if reflected {
                    corners.swap(1, 2);
                }
                let indices = corners.map(|corner| {
                    let on_seam = weld && corner.pos[axis] == 0.0;
                    *vertex_indices
                        .entry((corner.kind, reflected && !on_seam))
                        .or_insert_with(|| {
                            let mut position = corner.pos;
                            if reflected {
                                position[axis] = -position[axis];
                            }
                            points.push(position);
                            points.len() - 1
                        })
                });
                faces.push(OutputFace {
                    indices,
                    source,
                    weights: corners.map(|corner| corner.weights),
                });
            }
        }
    }
    if points
        .iter()
        .flatten()
        .any(|coordinate| !coordinate.is_finite())
    {
        return Err("Non-finite MAX Symmetry output vertex".into());
    }
    Ok((points, faces))
}

fn snapped(position: &[f64; 3], axis: usize, tol: f64) -> [f64; 3] {
    let mut p = *position;
    if p[axis].abs() <= tol {
        p[axis] = 0.0;
    }
    p
}

/// Clip one triangle against the selected half-space.
///
/// The returned polygon keeps the input winding.  Vertices within `tol` of the
/// plane are treated as on-plane and are snapped to zero on `axis`.
fn clip_triangle(
    triangle: &[usize; 3],
    positions: &[[f64; 3]; 3],
    distances: &[f64; 3],
    axis: usize,
    tol: f64,
) -> Vec<Corner> {
    let sides = [
        classify(distances[0], tol),
        classify(distances[1], tol),
        classify(distances[2], tol),
    ];
    let weights = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut out: Vec<Corner> = Vec::with_capacity(4);

    for i in 0..3 {
        let j = (i + 1) % 3;
        if sides[i] * sides[j] == -1 {
            let t = distances[i] / (distances[i] - distances[j]);
            let mut pos = std::array::from_fn(|axis| {
                positions[i][axis] + (positions[j][axis] - positions[i][axis]) * t
            });
            pos[axis] = 0.0;
            let mut barycentric = [0.0; 3];
            barycentric[i] = 1.0 - t;
            barycentric[j] = t;
            let (a, b) = (triangle[i], triangle[j]);
            out.push(Corner {
                kind: CornerKind::Edge(a.min(b), a.max(b)),
                pos,
                weights: barycentric,
            });
        }
        if sides[j] >= 0 {
            out.push(Corner::original(
                triangle[j],
                snapped(&positions[j], axis, tol),
                weights[j],
            ));
        }
    }
    dedup_polygon(out)
}

fn classify(distance: f64, tol: f64) -> i8 {
    if distance > tol {
        1
    } else if distance < -tol {
        -1
    } else {
        0
    }
}

fn dedup_polygon(mut polygon: Vec<Corner>) -> Vec<Corner> {
    polygon.dedup_by(|a, b| a.kind == b.kind);
    if polygon.len() > 1 && polygon.first().map(|c| c.kind) == polygon.last().map(|c| c.kind) {
        polygon.pop();
    }
    polygon
}

fn cross_norm(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cross = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt()
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjacent_triangles_share_the_clipped_edge_and_mirrored_seam() {
        let points = [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ];
        let triangles = [[0, 1, 2], [0, 2, 3]];
        let (vertices, faces) = mirror_triangles(&points, &triangles, 0, true, true, 0.01).unwrap();
        let center: Vec<_> = vertices
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| (p == [0.0, 0.5, 0.0]).then_some(i))
            .collect();
        assert_eq!(center.len(), 1);
        assert_eq!(faces.len(), 6);
        for source in [0, 1] {
            assert!(
                faces
                    .iter()
                    .any(|face| face.source == source && face.indices.contains(&center[0]))
            );
        }
        for face in faces {
            let [a, b, c] = face.indices.map(|index| vertices[index]);
            let normal_z = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            assert!(normal_z > 0.0);
        }
    }
}
