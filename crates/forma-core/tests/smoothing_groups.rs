use forma_core::export::write_glb_bytes;
use forma_core::instancing::{deduplicate_scene_nodes, SceneExportNode, Trs};
use forma_core::math::Vec3;
use forma_core::mesh::{PolyMesh, DEFAULT_SMOOTH_ANGLE_DEG};
use std::sync::Arc;

/// Four triangles meeting only at the origin, with orthogonal face normals:
/// +Z, +X, -Y and +Y. Equal area and equal opening angle at the shared vertex
/// make the expected averaged normals exact.
fn corner_mesh() -> PolyMesh {
    let mut mesh = PolyMesh::new();
    for point in [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, -1.0),
    ] {
        mesh.add_vert(point);
    }
    mesh.add_face(vec![0, 1, 2], 0, None); // +Z
    mesh.add_face(vec![0, 2, 3], 0, None); // +X
    mesh.add_face(vec![0, 3, 4], 0, None); // -Y
    mesh.add_face(vec![0, 1, 5], 0, None); // +Y
    mesh
}

fn assert_normal(actual: Vec3, expected: Vec3) {
    assert!(
        (actual - expected).len() < 1e-6,
        "normal {actual:?} != expected {expected:?}"
    );
}

#[test]
fn intersecting_nonzero_masks_smooth_directly_and_zero_is_hard() {
    let mut mesh = corner_mesh();
    // Group 1 and 3 overlap; 3 and 2 overlap; 1 and 2 do not. The zero face
    // must stay hard even while its neighbours smooth.
    for (face, mask) in [1u32, 3, 2, 0].into_iter().enumerate() {
        mesh.faces[face].smoothing = Some(mask);
    }
    let normals = mesh.compute_corner_normals();

    // Face 0 (+Z, group 1) sees only face 1 (+X, group 3). The transitively
    // reachable face 2 (group 2) must not contribute.
    assert_normal(normals[0][0], Vec3::new(1.0, 0.0, 1.0).normalized());
    // Face 1 (group 3) sees both overlapping neighbours.
    assert_normal(
        normals[1][0],
        Vec3::new(1.0, -1.0, 1.0).normalized(),
    );
    // Face 2 (-Y, group 2) sees face 1 (+X, group 3), not face 0.
    assert_normal(normals[2][0], Vec3::new(1.0, -1.0, 0.0).normalized());
    // Face 3 (+Y, group 0) is hard.
    assert_normal(normals[3][0], Vec3::new(0.0, 1.0, 0.0));
}

#[test]
fn explicit_zero_masks_are_hard_everywhere() {
    let mut mesh = corner_mesh();
    for face in &mut mesh.faces {
        face.smoothing = Some(0);
    }
    let normals = mesh.compute_corner_normals();
    assert_normal(normals[0][0], Vec3::new(0.0, 0.0, 1.0));
    assert_normal(normals[1][0], Vec3::new(1.0, 0.0, 0.0));
    assert_normal(normals[2][0], Vec3::new(0.0, -1.0, 0.0));
    assert_normal(normals[3][0], Vec3::new(0.0, 1.0, 0.0));
}

#[test]
fn legacy_angle_shading_is_unchanged_without_masks() {
    let mut mesh = corner_mesh();
    assert!(mesh.faces.iter().all(|face| face.smoothing.is_none()));
    mesh.smooth_angle_deg = Some(180.0);
    mesh.weighted_normals = true;
    let normals = mesh.compute_corner_normals();
    let combined = Vec3::new(1.0, 0.0, 1.0).normalized();
    for face in 0..mesh.faces.len() {
        assert_normal(normals[face][0], combined);
    }

    // The default 35-degree threshold keeps these 90-degree corners hard.
    mesh.smooth_angle_deg = Some(DEFAULT_SMOOTH_ANGLE_DEG);
    let normals = mesh.compute_corner_normals();
    assert_normal(normals[0][0], Vec3::new(0.0, 0.0, 1.0));
    assert_normal(normals[1][0], Vec3::new(1.0, 0.0, 0.0));

    // Explicit flat shading still wins over any stored masks.
    mesh.faces[0].smoothing = Some(1);
    mesh.faces[1].smoothing = Some(3);
    mesh.smooth_angle_deg = None;
    let normals = mesh.compute_corner_normals();
    assert_normal(normals[0][0], Vec3::new(0.0, 0.0, 1.0));
    assert_normal(normals[1][0], Vec3::new(1.0, 0.0, 0.0));
}

#[test]
fn glb_normals_are_built_from_smoothing_masks() {
    let mut mesh = corner_mesh();
    for (face, mask) in [1u32, 3, 2, 0].into_iter().enumerate() {
        mesh.faces[face].smoothing = Some(mask);
    }
    let glb = write_glb_bytes(&mesh, false).expect("glb export");
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let json: serde_json::Value =
        serde_json::from_slice(&glb[20..20 + json_len]).expect("valid glb json");
    let bin_start = 20 + json_len + 8;
    let prim = &json["meshes"][0]["primitives"][0];
    let accessor = &json["accessors"][prim["attributes"]["NORMAL"].as_u64().unwrap() as usize];
    let view = &json["bufferViews"][accessor["bufferView"].as_u64().unwrap() as usize];
    let offset = view["byteOffset"].as_u64().unwrap() as usize;
    let count = accessor["count"].as_u64().unwrap() as usize;
    let mut normals = Vec::with_capacity(count);
    for i in 0..count {
        let at = bin_start + offset + i * 12;
        normals.push(Vec3::new(
            f32::from_le_bytes(glb[at..at + 4].try_into().unwrap()) as f64,
            f32::from_le_bytes(glb[at + 4..at + 8].try_into().unwrap()) as f64,
            f32::from_le_bytes(glb[at + 8..at + 12].try_into().unwrap()) as f64,
        ));
    }
    for expected in [
        Vec3::new(1.0, 0.0, 1.0).normalized(),
        Vec3::new(1.0, -1.0, 1.0).normalized(),
        Vec3::new(1.0, -1.0, 0.0).normalized(),
        Vec3::new(0.0, 1.0, 0.0),
    ] {
        assert!(
            normals.iter().any(|&n| (n - expected).len() < 1e-4),
            "GLB normals missing {expected:?}: {normals:?}"
        );
    }
}

#[test]
fn triangulation_preserves_smoothing_masks() {
    let mut mesh = corner_mesh();
    for (face, mask) in [1u32, 3, 2, 0].into_iter().enumerate() {
        mesh.faces[face].smoothing = Some(mask);
    }
    let tri = mesh.triangulated();
    assert_eq!(
        tri.faces.iter().map(|face| face.smoothing).collect::<Vec<_>>(),
        mesh.faces.iter().map(|face| face.smoothing).collect::<Vec<_>>()
    );
}

#[test]
fn instance_dedup_distinguishes_smoothing_masks() {
    let mut a = corner_mesh();
    for (face, mask) in [1u32, 3, 2, 0].into_iter().enumerate() {
        a.faces[face].smoothing = Some(mask);
    }
    let mut b = a.clone();
    b.faces[0].smoothing = Some(4);

    let a = Arc::new(a);
    let b = Arc::new(b);
    let nodes = [
        SceneExportNode {
            name: "a",
            group: None,
            mesh: &a,
            trs: Trs::IDENTITY,
        },
        SceneExportNode {
            name: "b",
            group: None,
            mesh: &b,
            trs: Trs::IDENTITY,
        },
    ];
    let dedup = deduplicate_scene_nodes(&nodes);
    assert_eq!(
        dedup.prototypes.len(),
        2,
        "different smoothing masks must not share a GLB prototype"
    );
}
