//! Read-only 3ds Max compound-file inspection for the native CLI.

use flate2::read::GzDecoder;
use serde::Serialize;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

const MAX_STREAM_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Serialize)]
struct StreamInfo {
    name: String,
    bytes: u64,
}

#[derive(Serialize)]
struct Asset {
    kind: String,
    stored_path: String,
    resolved_path: Option<String>,
}

#[derive(Serialize)]
struct Extrusion {
    scene_index: usize,
    amount: Option<f32>,
    segments: Option<u32>,
}

#[derive(Serialize)]
struct Report {
    streams: Vec<StreamInfo>,
    class_directory: Option<String>,
    scene_stream: String,
    scene_records: usize,
    scene_nodes: usize,
    scene_classes: BTreeMap<String, usize>,
    extrusions: Vec<Extrusion>,
    asset_metadata: Option<String>,
    assets: Vec<Asset>,
    warnings: Vec<String>,
}

pub(crate) struct Chunk<'a> {
    pub id: u16,
    pub is_container: bool,
    pub payload: &'a [u8],
}

pub(crate) fn chunks(mut bytes: &[u8]) -> Result<Vec<Chunk<'_>>, String> {
    let mut result = Vec::new();
    while !bytes.is_empty() {
        let (id, flags) = match bytes {
            [a, b, c, d, e, f, ..] => (
                u16::from_le_bytes([*a, *b]),
                u32::from_le_bytes([*c, *d, *e, *f]),
            ),
            _ => return Err("truncated MAX chunk header".into()),
        };
        let (header, size, is_container) = if flags == 0 {
            let encoded = bytes
                .get(6..14)
                .and_then(|value| value.try_into().ok())
                .map(u64::from_le_bytes)
                .ok_or("truncated extended MAX chunk header")?;
            (14, encoded & (u64::MAX >> 1), encoded >> 63 != 0)
        } else {
            (6, u64::from(flags & (u32::MAX >> 1)), flags >> 31 != 0)
        };
        let size = usize::try_from(size).map_err(|_| "MAX chunk size overflow")?;
        if size < header || size > bytes.len() {
            return Err(format!("invalid MAX chunk size for type 0x{id:04x}"));
        }
        result.push(Chunk {
            id,
            is_container,
            payload: &bytes[header..size],
        });
        bytes = &bytes[size..];
    }
    Ok(result)
}

fn read_bounded(input: impl Read) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    input
        .take(MAX_STREAM_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|err| err.to_string())?;
    if bytes.len() as u64 > MAX_STREAM_BYTES {
        return Err("MAX stream exceeds 512 MiB inspection limit".into());
    }
    Ok(bytes)
}

fn read_stream<F: Read + std::io::Seek>(
    file: &mut cfb::CompoundFile<F>,
    name: &str,
) -> Result<Vec<u8>, String> {
    let stream = file.open_stream(name).map_err(|err| err.to_string())?;
    let mut reader = BufReader::new(stream);
    let header = reader.fill_buf().map_err(|err| err.to_string())?;
    let result = if header.starts_with(&[0x1f, 0x8b, 0x08]) {
        read_bounded(GzDecoder::new(reader))
    } else if header.starts_with(&[0xff, 0xff, 0x28, 0xb5, 0x2f, 0xfd]) {
        // Newer MAX files prefix the Zstandard frame with a two-byte marker.
        reader.consume(2);
        let decoder = ruzstd::StreamingDecoder::new(reader).map_err(|err| err.to_string())?;
        read_bounded(decoder)
    } else {
        read_bounded(reader)
    };
    result.map_err(|err| format!("{name}: {err}"))
}

pub(crate) fn utf16(bytes: &[u8]) -> Result<String, String> {
    if bytes.len() % 2 != 0 {
        return Err("invalid UTF-16 string length".into());
    }
    let units: Vec<_> = bytes
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect();
    let end = units
        .iter()
        .position(|unit| *unit == 0)
        .unwrap_or(units.len());
    Ok(String::from_utf16_lossy(&units[..end]))
}

fn counted_string(input: &mut &[u8]) -> Result<String, String> {
    let count = input
        .get(..4)
        .and_then(|value| value.try_into().ok())
        .map(u32::from_le_bytes)
        .ok_or("truncated asset string length")?;
    let end = 4usize
        .checked_add(
            (count as usize)
                .checked_mul(2)
                .ok_or("asset string overflow")?,
        )
        .ok_or("asset string overflow")?;
    let next = end.checked_add(2).ok_or("asset string overflow")?;
    if input.get(end..next) != Some(&[0, 0]) {
        return Err("invalid asset string length or terminator".into());
    }
    let value = utf16(&input[4..end])?;
    *input = &input[next..];
    Ok(value)
}

fn asset_records(mut bytes: &[u8], has_resolved_path: bool) -> Result<Vec<Asset>, String> {
    let mut assets = Vec::new();
    while !bytes.is_empty() {
        bytes = bytes.get(16..).ok_or("truncated MAX asset GUID")?;
        let kind = counted_string(&mut bytes)?;
        let stored_path = counted_string(&mut bytes)?;
        let resolved_path = if has_resolved_path {
            Some(counted_string(&mut bytes)?).filter(|path| !path.is_empty())
        } else {
            None
        };
        assets.push(Asset {
            kind,
            stored_path,
            resolved_path,
        });
    }
    Ok(assets)
}

pub(crate) struct Class {
    pub name: String,
    pub guid: Option<u64>,
    pub super_id: Option<u32>,
}

fn class_records(bytes: &[u8]) -> Result<Vec<Class>, String> {
    chunks(bytes)?
        .into_iter()
        .map(|entry| {
            let mut name = format!("0x{:04x}", entry.id);
            let mut super_id = None;
            let mut guid = None;
            if entry.is_container {
                for field in chunks(entry.payload)? {
                    match field.id {
                        0x2042 => name = utf16(field.payload)?,
                        0x2060 => {
                            guid = field
                                .payload
                                .get(4..12)
                                .and_then(|value| value.try_into().ok())
                                .map(u64::from_le_bytes);
                            super_id = field
                                .payload
                                .get(12..16)
                                .and_then(|value| value.try_into().ok())
                                .map(u32::from_le_bytes);
                        }
                        _ => {}
                    }
                }
            }
            Ok(Class {
                name,
                guid,
                super_id,
            })
        })
        .collect()
}

pub(crate) fn word(bytes: &[u8]) -> Option<u32> {
    bytes.get(..4)?.try_into().ok().map(u32::from_le_bytes)
}

fn legacy_extrusion(index: usize, records: &[Chunk<'_>]) -> Result<Extrusion, String> {
    let mut extrusion = Extrusion {
        scene_index: index,
        amount: None,
        segments: None,
    };
    if !records[index].is_container {
        return Ok(extrusion);
    }
    let fields = chunks(records[index].payload)?;
    let Some(parameters) = fields
        .iter()
        .find(|field| field.id == 0x2034)
        .and_then(|field| word(field.payload))
        .and_then(|reference| records.get(reference as usize))
        .filter(|record| record.is_container)
    else {
        return Ok(extrusion);
    };
    for parameter in chunks(parameters.payload)? {
        if parameter.id != 0x0002 || !parameter.is_container {
            continue;
        }
        let fields = chunks(parameter.payload)?;
        let slot = fields
            .iter()
            .find(|field| field.id == 0x0003)
            .and_then(|field| word(field.payload));
        for field in fields {
            match (slot, field.id) {
                (Some(0), 0x0100) => {
                    extrusion.amount = word(field.payload)
                        .map(f32::from_bits)
                        .filter(|value| value.is_finite())
                }
                (Some(1), 0x0101) => extrusion.segments = word(field.payload),
                _ => {}
            }
        }
    }
    Ok(extrusion)
}

pub(crate) struct SourceScene {
    pub scene_stream: &'static str,
    pub data: Vec<u8>,
    pub class_directory: Option<&'static str>,
    pub classes: Vec<Class>,
}

pub(crate) fn read_scene<F: Read + std::io::Seek>(
    file: &mut cfb::CompoundFile<F>,
) -> Result<SourceScene, String> {
    let scene_stream = ["Scene", "Scene_Compressed"]
        .into_iter()
        .find(|name| file.is_stream(name))
        .ok_or("MAX container has no root Scene or Scene_Compressed stream")?;
    let scene = read_stream(file, scene_stream)?;
    let class_directory = [
        "ClassDirectory3",
        "ClassDirectory3_Compressed",
        "ClassDirectory2",
        "ClassDirectory2_Compressed",
        "ClassDirectory",
        "ClassDirectory_Compressed",
    ]
    .into_iter()
    .find(|name| file.is_stream(name));
    let classes = if let Some(name) = class_directory {
        let bytes = read_stream(file, name)?;
        const CLASS_MARKER: [u8; 6] = [0x04, 0x22, 0xff, 0xff, 0xff, 0xff];
        let payload = if name.ends_with("_Compressed") {
            bytes.strip_prefix(&CLASS_MARKER).unwrap_or(&bytes)
        } else {
            &bytes
        };
        class_records(payload).map_err(|err| format!("{name}: {err}"))?
    } else {
        Vec::new()
    };
    Ok(SourceScene {
        scene_stream,
        data: scene,
        class_directory,
        classes,
    })
}

pub(crate) fn scene_records<'a>(
    scene: &'a [u8],
    scene_stream: &str,
) -> Result<Vec<Chunk<'a>>, String> {
    // The compressed stream variant can mark its scene root as running
    // to the end of the decoded stream instead of storing a chunk length.
    const OPEN_SCENE: [u8; 14] = [
        0x28, 0x20, 1, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    ];
    let root = if scene_stream.ends_with("_Compressed") && scene.starts_with(&OPEN_SCENE) {
        &scene[OPEN_SCENE.len()..]
    } else {
        chunks(scene)?
            .into_iter()
            .next()
            .filter(|chunk| chunk.is_container)
            .ok_or("MAX Scene stream has no scene root")?
            .payload
    };
    chunks(root).map_err(|err| format!("{scene_stream}: {err}"))
}

fn inspect<F: Read + std::io::Seek>(mut file: cfb::CompoundFile<F>) -> Result<Report, String> {
    let mut streams: Vec<_> = file
        .read_root_storage()
        .filter(|entry| entry.is_stream())
        .map(|entry| StreamInfo {
            name: entry.name().to_owned(),
            bytes: entry.len(),
        })
        .collect();
    streams.sort_by(|left, right| left.name.cmp(&right.name));
    let source = read_scene(&mut file)?;
    let records = scene_records(&source.data, source.scene_stream)?;
    let mut warnings = Vec::new();
    if source.class_directory.is_none() {
        warnings.push("Class directory missing; scene class IDs are reported without names".into());
    }
    let mut scene_classes = BTreeMap::new();
    let mut scene_nodes = 0;
    let mut extrusions = Vec::new();
    for (index, record) in records.iter().enumerate() {
        let name = if let Some(class) = source.classes.get(usize::from(record.id)) {
            scene_nodes += usize::from(class.super_id == Some(1));
            if class.name == "Extrude" {
                match legacy_extrusion(index, &records) {
                    Ok(extrusion) => extrusions.push(extrusion),
                    Err(err) => warnings.push(format!("Extrude record {index}: {err}")),
                }
            }
            if class.name.is_empty() {
                format!("0x{:04x}", record.id)
            } else {
                class.name.clone()
            }
        } else {
            format!("0x{:04x}", record.id)
        };
        *scene_classes.entry(name).or_insert(0) += 1;
    }

    let asset_metadata = ["FileAssetMetaData3", "FileAssetMetaData2"]
        .into_iter()
        .find(|name| file.is_stream(name));
    let assets = if let Some(name) = asset_metadata {
        match read_stream(&mut file, name)
            .and_then(|bytes| asset_records(&bytes, name.ends_with('3')))
        {
            Ok(assets) => assets,
            Err(err) => {
                warnings.push(format!("{name} could not be read: {err}"));
                Vec::new()
            }
        }
    } else {
        if file.is_stream("FileAssetMetaData") {
            warnings.push("Legacy asset metadata is not decoded".into());
        }
        Vec::new()
    };
    Ok(Report {
        streams,
        class_directory: source.class_directory.map(str::to_owned),
        scene_stream: source.scene_stream.into(),
        scene_records: records.len(),
        scene_nodes,
        scene_classes,
        extrusions,
        asset_metadata: asset_metadata.map(str::to_owned),
        assets,
        warnings,
    })
}

pub fn run(path: &Path, json: bool) -> Result<(), String> {
    let file = cfb::open(path).map_err(|err| format!("{}: {err}", path.display()))?;
    let report = inspect(file)?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|err| err.to_string())?
        );
        return Ok(());
    }
    println!(
        "MAX scene ({}): {} records, {} nodes",
        report.scene_stream, report.scene_records, report.scene_nodes
    );
    println!("Streams:");
    for stream in report.streams {
        println!("  {} ({} bytes)", stream.name, stream.bytes);
    }
    println!("Scene classes:");
    for (name, count) in report.scene_classes {
        println!("  {name} {count}");
    }
    for extrusion in report.extrusions {
        println!(
            "  Extrude #{} — amount: {}, segments: {}",
            extrusion.scene_index,
            extrusion
                .amount
                .map_or_else(|| "unknown".into(), |value| value.to_string()),
            extrusion
                .segments
                .map_or_else(|| "unknown".into(), |value| value.to_string())
        );
    }
    println!("Recorded external assets ({}):", report.assets.len());
    for asset in report.assets {
        println!("  {}: {}", asset.kind, asset.stored_path);
        if let Some(path) = asset.resolved_path {
            println!("    Resolved path in source: {path}");
        }
    }
    for warning in report.warnings {
        println!("WARNING: {warning}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::{write::GzEncoder, Compression};
    use std::io::{Cursor, Write};

    fn record(id: u16, container: bool, data: &[u8]) -> Vec<u8> {
        let mut bytes = id.to_le_bytes().to_vec();
        let size = (data.len() as u32 + 6) | (u32::from(container) << 31);
        bytes.extend(size.to_le_bytes());
        bytes.extend(data);
        bytes
    }

    fn class(name: &str, super_id: u32) -> Vec<u8> {
        let text: Vec<_> = name.encode_utf16().flat_map(u16::to_le_bytes).collect();
        let mut block = record(0x2042, false, &text);
        let mut ids = vec![0; 12];
        ids.extend(super_id.to_le_bytes());
        block.extend(record(0x2060, false, &ids));
        record(1, true, &block)
    }

    fn asset_path(data: &mut Vec<u8>, value: &str) {
        data.extend((value.encode_utf16().count() as u32).to_le_bytes());
        data.extend(value.encode_utf16().flat_map(u16::to_le_bytes));
        data.extend([0, 0]);
    }

    #[test]
    fn reads_compressed_scene_extrude_and_unicode_asset_reference() {
        let mut file = cfb::CompoundFile::create(Cursor::new(Vec::<u8>::new())).unwrap();
        let mut classes = class("Node", 1);
        classes.extend(class("Extrude", 0x810));
        classes.extend(class("ParamBlock", 8));
        file.create_stream("ClassDirectory2")
            .unwrap()
            .write_all(&classes)
            .unwrap();

        let mut scene = record(0, true, &[]);
        scene.extend(record(1, true, &record(0x2034, false, &2u32.to_le_bytes())));
        let mut amount = record(0x0003, false, &0u32.to_le_bytes());
        amount.extend(record(0x0100, false, &(-12.5f32).to_le_bytes()));
        let mut segments = record(0x0003, false, &1u32.to_le_bytes());
        segments.extend(record(0x0101, false, &3u32.to_le_bytes()));
        let mut parameters = record(0x0002, true, &amount);
        parameters.extend(record(0x0002, true, &segments));
        scene.extend(record(2, true, &parameters));
        let mut compressed = GzEncoder::new(Vec::new(), Compression::default());
        compressed.write_all(&record(0, true, &scene)).unwrap();
        file.create_stream("Scene")
            .unwrap()
            .write_all(&compressed.finish().unwrap())
            .unwrap();

        let mut metadata = vec![0; 16];
        asset_path(&mut metadata, "ExternalLink");
        asset_path(&mut metadata, r"贴图\古门.jpg");
        asset_path(&mut metadata, "");
        file.create_stream("FileAssetMetaData3")
            .unwrap()
            .write_all(&metadata)
            .unwrap();

        let report = inspect(file).unwrap();
        assert_eq!(report.scene_records, 3);
        assert_eq!(report.scene_nodes, 1);
        assert_eq!(report.scene_classes["Extrude"], 1);
        assert_eq!(report.extrusions[0].amount, Some(-12.5));
        assert_eq!(report.extrusions[0].segments, Some(3));
        assert_eq!(report.assets[0].stored_path, r"贴图\古门.jpg");
        assert!(report.assets[0].resolved_path.is_none());
    }

    #[test]
    fn reads_zstandard_max_stream_with_marker() {
        let mut file = cfb::CompoundFile::create(Cursor::new(Vec::<u8>::new())).unwrap();
        let mut scene = vec![0x28, 0x20, 1, 0, 0, 0];
        scene.extend([0xff; 8]);
        scene.extend(record(0, true, &[]));
        // Single-segment Zstandard frame containing one uncompressed block.
        let mut encoded = vec![0xff, 0xff, 0x28, 0xb5, 0x2f, 0xfd, 0x20, scene.len() as u8];
        let block_header = (scene.len() as u32) << 3 | 1;
        encoded.extend(&block_header.to_le_bytes()[..3]);
        encoded.extend(scene);
        file.create_stream("Scene_Compressed")
            .unwrap()
            .write_all(&encoded)
            .unwrap();
        let report = inspect(file).unwrap();
        assert_eq!(report.scene_stream, "Scene_Compressed");
        assert_eq!(report.scene_records, 1);
        assert!(report.class_directory.is_none());
    }

    #[test]
    fn rejects_truncated_chunks_and_metadata() {
        assert!(chunks(&[0; 13]).is_err());
        let mut extended = vec![1, 0, 0, 0, 0, 0];
        extended.extend((14u64 | (1 << 63)).to_le_bytes());
        assert!(chunks(&extended).unwrap()[0].is_container);
        assert!(asset_records(&[0; 17], false).is_err());
    }
}
