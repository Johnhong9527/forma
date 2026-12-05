//! Validate binary glTF in place, without flattening or exporting the scene.

use gltf::accessor::{DataType, Dimensions};
use gltf::buffer::Source;
use gltf::mesh::{Mode, Semantic};
use serde::Serialize;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Serialize)]
pub(crate) struct Report {
    scenes: usize,
    nodes: usize,
    mesh_nodes: usize,
    meshes: usize,
    primitives: usize,
    triangles: usize,
    triangles_with_node_instances: usize,
    materials: usize,
    textures: usize,
    images: usize,
    skins: usize,
    animations: usize,
    attributes: BTreeMap<String, usize>,
    warnings: Vec<String>,
}

fn checked_range(offset: usize, stride: usize, count: usize, element: usize, total: usize) -> bool {
    stride
        .checked_mul(count.saturating_sub(1))
        .and_then(|size| size.checked_add(if count == 0 { 0 } else { element }))
        .and_then(|size| offset.checked_add(size))
        .is_some_and(|end| end <= total)
}

fn component_range(
    view: gltf::buffer::View<'_>,
    offset: usize,
    stride: usize,
    count: usize,
    element: usize,
    label: &str,
) -> Result<(), String> {
    if stride < element || !checked_range(offset, stride, count, element, view.length()) {
        return Err(format!("{label} exceeds buffer view {}", view.index()));
    }
    Ok(())
}

fn element_size(accessor: &gltf::Accessor<'_>) -> usize {
    let size = accessor.data_type().size();
    let matrix = match accessor.dimensions() {
        Dimensions::Mat2 => 2,
        Dimensions::Mat3 => 3,
        Dimensions::Mat4 => 4,
        _ => return accessor.size(),
    };
    (matrix * size).next_multiple_of(4) * matrix
}

fn check_accessors(doc: &gltf::Document) -> Result<(), String> {
    for accessor in doc.accessors() {
        let element = element_size(&accessor);
        let label = format!("Accessor {}", accessor.index());
        if let Some(view) = accessor.view() {
            component_range(
                view.clone(),
                accessor.offset(),
                view.stride().unwrap_or(element),
                accessor.count(),
                element,
                &label,
            )?;
        }
        if let Some(sparse) = accessor.sparse() {
            if sparse.count() > accessor.count() {
                return Err(format!("{label} has too many sparse values"));
            }
            let indices = sparse.indices();
            let size = indices.index_type().size();
            component_range(
                indices.view(),
                indices.offset(),
                size,
                sparse.count(),
                size,
                &label,
            )?;
            let values = sparse.values();
            component_range(
                values.view(),
                values.offset(),
                element,
                sparse.count(),
                element,
                &label,
            )?;
        }
    }
    Ok(())
}

fn check_dense_indices(
    accessor: &gltf::Accessor<'_>,
    vertex_count: usize,
    bin: &[u8],
) -> Result<(), String> {
    let Some(view) = accessor.view() else {
        return Ok(());
    };
    if !matches!(view.buffer().source(), Source::Bin) || accessor.sparse().is_some() {
        return Ok(());
    }
    let width = accessor.data_type().size();
    let start = view.offset() + accessor.offset();
    let stride = view.stride().unwrap_or(width);
    for index in 0..accessor.count() {
        let base = start + index * stride;
        let value = match (accessor.data_type(), bin.get(base..base + width)) {
            (DataType::U8, Some([a])) => u32::from(*a),
            (DataType::U16, Some([a, b])) => u32::from(u16::from_le_bytes([*a, *b])),
            (DataType::U32, Some([a, b, c, d])) => u32::from_le_bytes([*a, *b, *c, *d]),
            _ => return Err(format!("Invalid index accessor {}", accessor.index())),
        };
        if value as usize >= vertex_count {
            return Err(format!("Index {value} exceeds vertex count {vertex_count}"));
        }
    }
    Ok(())
}

pub(crate) fn inspect(bytes: &[u8]) -> Result<Report, String> {
    let glb = gltf::Glb::from_slice(bytes).map_err(|err| err.to_string())?;
    if glb.header.length as usize != bytes.len() {
        return Err("GLB file size does not match its header".into());
    }
    let root = serde_json::from_slice(glb.json.as_ref()).map_err(|err| err.to_string())?;
    let doc = gltf::Document::from_json(root).map_err(|err| err.to_string())?;
    let bin = glb.bin.as_deref().unwrap_or_default();
    let mut warnings = Vec::new();
    for buffer in doc.buffers() {
        match buffer.source() {
            Source::Bin if buffer.index() != 0 || buffer.length() > bin.len() => {
                return Err(format!("Invalid embedded buffer {}", buffer.index()));
            }
            Source::Uri(_) => warnings.push(format!(
                "Buffer {} uses a URI; data was not opened",
                buffer.index()
            )),
            _ => {}
        }
    }
    for view in doc.views() {
        if !checked_range(
            view.offset(),
            view.length(),
            1,
            view.length(),
            view.buffer().length(),
        ) {
            return Err(format!("Buffer view {} exceeds its buffer", view.index()));
        }
    }
    check_accessors(&doc)?;
    if doc.accessors().any(|a| a.sparse().is_some()) {
        warnings
            .push("Sparse accessor ranges checked; sparse index values were not scanned".into());
    }
    if doc
        .images()
        .any(|image| matches!(image.source(), gltf::image::Source::Uri { .. }))
    {
        warnings.push("Some images use URIs; image data was not opened".into());
    }
    let mut report = Report {
        scenes: doc.scenes().len(),
        nodes: doc.nodes().len(),
        mesh_nodes: doc.nodes().filter(|node| node.mesh().is_some()).count(),
        meshes: doc.meshes().len(),
        primitives: 0,
        triangles: 0,
        triangles_with_node_instances: 0,
        materials: doc.materials().len(),
        textures: doc.textures().len(),
        images: doc.images().len(),
        skins: doc.skins().len(),
        animations: doc.animations().len(),
        attributes: BTreeMap::new(),
        warnings,
    };
    let mut triangles_by_mesh = Vec::with_capacity(report.meshes);
    for mesh in doc.meshes() {
        let before = report.triangles;
        for primitive in mesh.primitives() {
            report.primitives += 1;
            let position = primitive
                .get(&Semantic::Positions)
                .ok_or_else(|| format!("Mesh {} has a primitive without POSITION", mesh.index()))?;
            let vertex_count = position.count();
            if vertex_count == 0 {
                return Err(format!("Mesh {} has no vertices", mesh.index()));
            }
            for (semantic, accessor) in primitive.attributes() {
                if accessor.count() != vertex_count {
                    return Err(format!(
                        "Mesh {} has inconsistent attribute counts",
                        mesh.index()
                    ));
                }
                *report.attributes.entry(semantic.to_string()).or_default() += 1;
            }
            let element_count = if let Some(indices) = primitive.indices() {
                check_dense_indices(&indices, vertex_count, bin)?;
                indices.count()
            } else {
                vertex_count
            };
            report.triangles += match primitive.mode() {
                Mode::Triangles => {
                    if element_count % 3 != 0 {
                        return Err(format!("Mesh {} has an incomplete triangle", mesh.index()));
                    }
                    element_count / 3
                }
                Mode::TriangleStrip | Mode::TriangleFan => element_count.saturating_sub(2),
                _ => 0,
            };
        }
        triangles_by_mesh.push(report.triangles - before);
    }
    report.triangles_with_node_instances = doc
        .nodes()
        .filter_map(|node| node.mesh())
        .map(|mesh| triangles_by_mesh[mesh.index()])
        .sum();
    Ok(report)
}

pub fn run(path: &Path, json: bool) -> Result<(), String> {
    let bytes = fs::read(path).map_err(|err| format!("{}: {err}", path.display()))?;
    let report = inspect(&bytes)?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|err| err.to_string())?
        );
    } else {
        println!(
            "GLB: {} nodes, {} meshes, {} primitives, {} triangles",
            report.nodes, report.meshes, report.primitives, report.triangles
        );
        println!(
            "{} materials, {} textures, {} images, {} skins, {} animations",
            report.materials, report.textures, report.images, report.skins, report.animations
        );
        println!(
            "{} triangles counting ordinary mesh nodes",
            report.triangles_with_node_instances
        );
        for (name, count) in report.attributes {
            println!("  {name}: {count} primitives");
        }
        for warning in report.warnings {
            println!("WARNING: {warning}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use forma_core::{math::Vec3, PolyMesh};

    #[test]
    fn checks_geometry_without_rewriting_it() {
        let mut mesh = PolyMesh::new();
        for vertex in [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ] {
            mesh.add_vert(vertex);
        }
        mesh.add_face(vec![0, 1, 2], 0, None);
        let mut bytes = forma_core::export::write_glb_bytes(&mesh, true).unwrap();
        assert_eq!(inspect(&bytes).unwrap().triangles, 1);
        assert_eq!(inspect(&bytes).unwrap().triangles_with_node_instances, 1);
        assert_eq!(inspect(&bytes).unwrap().attributes["POSITION"], 1);
        assert!(inspect(&bytes[..bytes.len() - 4]).is_err());
        let glb = gltf::Glb::from_slice(&bytes).unwrap();
        let root = serde_json::from_slice(&glb.json).unwrap();
        let doc = gltf::Document::from_json(root).unwrap();
        let indices = doc
            .meshes()
            .next()
            .unwrap()
            .primitives()
            .next()
            .unwrap()
            .indices()
            .unwrap();
        let bin_start = 20 + glb.json.len() + 8;
        let offset = bin_start + indices.view().unwrap().offset() + indices.offset();
        bytes[offset] = 50;
        assert!(inspect(&bytes).unwrap_err().contains("vertex count"));
    }
}
