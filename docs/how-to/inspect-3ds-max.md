# Inspect 3ds Max files with the native Forma CLI

Use the native Rust binary to inspect a local 3ds Max scene.

```sh
cargo build --release --locked -p forma-cli
target/release/forma inspect-max path/to/scene.max
target/release/forma inspect-max --json path/to/scene.max
```

The command reports compound-file streams, scene records and class counts.
When a class directory is available it identifies scene nodes and extracts
the saved amount and segment count from supported legacy Extrude modifiers.
An unknown or controller-driven value is reported as unknown in text and
`null` in JSON. Asset references in `FileAssetMetaData2` and
`FileAssetMetaData3` are reported as stored, including paths for textures,
proxies and point caches. Paths are read as metadata and the command never
opens the referenced files.

The reader handles ordinary streams, gzip streams and the newer
`Scene_Compressed` and `ClassDirectory3_Compressed` streams that carry
prefixed Zstandard frames. Each inspected stream is limited to 512 MiB
after decompression. Some older scenes store links in legacy metadata or
inside individual plugin records. An empty asset list may occur for such a
scene even when it uses textures and external assets.


## Convert supported MAX geometry to GLB

```sh
target/release/forma convert-max part.max --out part.glb --unit mm
target/release/forma verify-glb --json part.glb
```

The native converter reads stored Editable Mesh triangles and supported
Editable Poly and PolyMeshObject polygon records, including their primary
texture channel. The Editable Poly reader handles packed face records and
individual face containers. It also reconstructs Line or SplineShape profiles,
including legacy split knot records, and builds profiles from saved
Rectangle and Circle parameters. When Edit Spline directly precedes Extrude,
the converter uses the saved output contours when the modifier context has a
readable cache. Extrude supports disjoint outlines, nested holes and islands,
and generates sides, segments, caps and basic texture coordinates. Open
contours generate strips with no closing edge or caps. A closed contour
with two Bézier knots can still form an area when its two arcs differ.
Intersecting closed outlines and missing Edit Spline caches produce warnings. Straight spline segments with crossed handles are evaluated as
straight when their cubic derivative stays nonnegative. Rounded and circular
outlines are tessellated for preview.

Extrude and Bevel also accept the legacy static, sharp, inscribed NGon
profile. The modifier must have an identity context and saved planar input
bounds matching the reconstructed regular polygon. Rounded, circular,
circumscribed, animated, and unmatched NGon profiles remain unsupported.
The converter recognizes a move-only Edit Mesh
record above a single-segment capped Circle Extrude when the entire end
ring is shifted along the extrusion axis. Other vertex edits and topology
changes in this modifier are unsupported.

Edit Mesh previews can replay recorded vertex offsets and vertex or
triangle deletions on supported meshes. For indexed edits the recorded input
counts must match the evaluated geometry. Indexed offsets require saved vertex order
and deletions require saved triangle order. A complete uniform translation
can apply to a differently tessellated preview when the delta moves every
saved input vertex exactly once. For the observed capped single-segment
BezierShape extrusion, saved interpolation steps and input counts identify
the two rings. The preview translates each complete ring independently,
after checking that all offsets within that ring agree. Kept triangle
corners retain their UVs. Edits that create or remap topology or modify
texture channels remain unsupported.
For a procedural Rectangle whose saved Edit Spline output is the direct
Extrude source, the preview also accepts a move-only Edit Mesh that either
moves all four second-ring vertices into a concentric axis-aligned rectangle
or moves one complete saved XY side in both rings. A side move must use the
known cached indices `[i, j, i+4, j+4]`, apply one identical offset
perpendicular to that side within saved float tolerance, keep the opposite
side unchanged, and leave a smaller nondegenerate rectangle without changing
the extrusion height. Side moves work whether Extrude generates UVs or leaves
that to the following UVW Map modifiers. A saved `0x0400` vertex-selection mask is accepted only
when its eight-vertex bitfield exactly matches those four indices. The saved
Edit Mesh input bounding box must match the reconstructed mesh, and the Edit
Mesh context must be identity. For the top-ring variant the nearest following
UVW Map bounding box is also checked; for the side variant that context is
often projection or group space and is deliberately not compared with the
mesh bbox. Corner order, side and cap topology, positive height and matching
corner signs are checked; other selective edits remain unsupported.
See [Autodesk's MeshDelta reference](https://help.autodesk.com/cloudhelp/2025/ENU/MAXDEV-CPP-API-REF/class_mesh_delta.html).

For Edit Poly, the converter replays the observed committed static transform
records in order. Non-uniform offsets require a mesh with saved polygon
vertex order. The context must leave the displacement vectors unchanged,
and the number of offsets must match the input geometry. The preview
preserves UV coordinates for the supported transform mode. Saved face
material ID changes produce a warning. Active edits, animations, and
topology-changing operations remain unsupported. See
[Autodesk's Edit Poly operation IDs](https://help.autodesk.com/cloudhelp/2026/ENU/MAXDEV-CPP-API-REF/i_e_poly_mod_8h.html).

Legacy Bevel supports single-segment levels with morph caps on
simple coplanar outlines, including concave outlines and holes. Both straight
and Curved Sides side interpolation are accepted when the saved segment count
is one. A single segment inserts no interpolated Bezier rings, so the saved
endpoint rings are retained and produce the same geometry as straight
interpolation. It uses
the saved cumulative outline offsets and level heights, shrinks holes
when material expands, and triangulates each cap separately. Redundant
collinear samples can be removed before offsetting. The converter checks
the extended layouts for boundary contact throughout each offset,
including between saved levels. Collapsed or intersecting outlines are
rejected. A zero-height offset creates a planar shelf when it does not
overlap another shelf or an end cap. Multi-segment curved level transitions,
height reversals and automatic intersection correction are unsupported.
When Smooth Levels is enabled, all generated side faces share one smoothing
group and both caps use a disjoint group, matching the documented side/cap
separation; this is not a claim of native 3ds Max face-mask parity. Curved
sides with multiple segments are rejected rather than approximated.
The generated UVs are suitable for basic previews. See the
[Autodesk Bevel modifier reference](https://help.autodesk.com/cloudhelp/2023/ENU/3DSMax-Modifiers/files/GUID-B6EE1235-A845-4092-8488-ECC2513A12BC.htm)
for the level behavior.

Bend supports observed static ParamBlock and ParamBlock2 layouts with a
saved modifier context and bounding box, the default gizmo and center, and
no limit or modifier-local data. It deforms existing vertices in stack
order. It does not add subdivisions. This covers the checked samples; custom
gizmos and region-limited deformation are unsupported. See the
[Autodesk Bend modifier reference](https://help.autodesk.com/cloudhelp/2019/ENU/3DSMax-MAXScript/files/GUID-8368DDA3-2234-4355-9162-9FBB6A51E07E.htm)
for the modifier axes.

Taper previews support the observed static ParamBlock layout with the same
saved modifier context and bounding box, default gizmo and center as Bend.
The current linear evaluator requires zero curve, no limits, no symmetry,
primary Z and the combined lateral effect axis. It scales both lateral axes
by `1 + amount * z / height` using the gizmo-local longitudinal coordinate
and saved height, and leaves that coordinate unchanged. Limits, symmetry,
single effect axes, custom gizmos or centers, nonpositive scale factors and
animated parameters are rejected. The native 3ds Max Taper math has not been
independently verified for this preview.

The observed curved Taper variant (amount zero, curve one) is accepted only
for a procedural Circle with the exact top-first UVW Map -> Taper -> Extrude
stack. Its saved input and following UVW Map output bounds must match the
reconstructed six-ring extrusion within a small scale-relative tolerance.
That variant scales both lateral axes by `1 + curve * t * (1 - t)`, where
`t = z / height`, and preserves Z. Other curved Taper inputs remain
unsupported.

The static FFD 2x2x2, 3x3x3 and 4x4x4 modifiers use their saved context,
source bounds and control points in stack order. The preview evaluator
uses a tensor-product Bernstein lattice and honors Only In Volume and
All Vertices. Animated control points, custom lattice transforms, edited
source lattices and zero-thickness bounds remain unsupported. See
[Autodesk's FFD modifier reference](https://help.autodesk.com/cloudhelp/2022/ENU/3DSMax-Modifiers/files/GUID-1129177A-6B3D-47EB-8636-B6D38BE816F8.htm)
for these controls.

Sweep previews support the observed built-in rectangular Bar section,
including its saved dimensions and pivot alignment on a single open planar
path. Path joints use mitered sections with a fold check. Custom sections,
nonplanar paths, closed paths, and additional placement options remain
unsupported. Preview tessellation and normals may differ from 3ds Max.
See [Autodesk's Sweep modifier reference](https://help.autodesk.com/cloudhelp/2026/ENU/MAXScript-Help/files/3ds-Max-Objects-and-Interfaces/Modifier-MAXWrapper-and/Modifier-and-SpacewarpModifier/Modifiers/Mesh-Editing/GUID-9431F52D-B493-4026-B0C5-DBF5CCF91A82.html).

Lathe reconstructs the observed static full-turn mesh modifier around its
saved axis PRS and modifier context. It handles open or closed splines,
including cached Edit Spline outlines. Axial stations use shared poles,
and per-corner UVs preserve the seam when mapping is enabled. Profiles
that cross the axis, self-intersect in radius/height space, or twist
sharply are rejected. Partial turns and non-mesh outputs are unsupported.
See [Autodesk's Lathe reference](https://help.autodesk.com/cloudhelp/2022/ENU/3DSMax-Modifiers/files/GUID-9353AF31-45CC-48BA-8B94-2CC5E050F928.htm).

Loft can reconstruct a preview sweep for an open path with up to 64 spans and
one or more closed sections. It uses the saved section references, path
transform and cap switches. Multiple sections must have corresponding
knots with the same winding. The converter samples the cubic by estimated
arc length, keeps the saved section positions and blends between their
corresponding vertices. It applies saved in-plane
section matrices at each key before interpolation and can apply a rigid
tilt to a single section. It transports the section frame along the path, keeping
authored span boundaries. The saved path matrix sets the working frame.
The rings return to spline object space before applying the scene node
transform.
Native 3ds Max tessellation and smoothing have not been verified for these
previews. Non-neutral deformation curves, multiple contours per section,
separate placement offsets, non-default path placement adjustments, and
tilted multi-section profiles are unsupported.
See [Autodesk's Loft path parameters](https://help.autodesk.com/cloudhelp/2024/ENU/3DSMax-Modeling/files/GUID-74A4B251-31F6-4661-8107-F925A3C4D859.htm)
for the placement modes.

The observed static X-axis planar direction override is supported when the
saved slice and weld thresholds agree. The preview retains the negative X
side in the gizmo frame and reflects it across the plane.

Planar Symmetry can reconstruct an X-axis preview using the saved gizmo
and its per-object modifier context. The converter clips and reflects
surface triangles, shares the generated seam when welding is enabled, and
interpolates UVs across cut edges. Later edits that rely on native vertex
or face order require a separate topology comparison. See
[Autodesk's Symmetry modifier reference](https://help.autodesk.com/cloudhelp/2025/ENU/MAXScript-Help/files/3ds-Max-Objects-and-Interfaces/Modifier-MAXWrapper-and/Modifier-and-SpacewarpModifier/Modifiers/Mesh-Editing/GUID-5084C26B-B37D-415C-9ADC-DC7440DEE9BC.html).

Nested derived-object records are read as one modifier stack, preserving
the saved order and each wrapper's local contexts. Missing contexts in one
wrapper do not change the associations in another.

Supported saved position, XYZ/Euler and TCB rotation, scale and parent
transforms are baked into named meshes. Choose the source unit explicitly.

Unsupported objects and modifiers produce warnings. The converter can
return a partial preview and reports how many mesh nodes were exported.
Stored Editable Mesh and Editable Poly smoothing-group bitmasks are preserved,
including explicit zero masks, and drive GLB corner normals. If a later
topology-changing modifier rebuilds faces without smoothing data, the converter
reports that loss rather than silently flat-shading. Native per-face material IDs
and source materials/textures are not part of the GLB preview yet.
Legacy planar, box and cylindrical UVW Maps can override the generated
texture coordinates on map channel 1. Cylindrical projection handles the
repeat seam and supports optional planar caps. The converter uses the saved modifier
context, gizmo transform, alignment, tiling and flips. Unsupported
projections and animated mapping parameters produce warnings and preserve
the last computed coordinates. Source materials and textures are skipped.
The existing .max input and an existing output path are preserved.

Unwrap UVW (`0x72ba4e1f02df2e3a`) is not decoded yet. A narrow compatibility
path accepts it only on a procedural Rectangle plus Extrude stack whose
top-to-bottom modifier order exactly matches one of four observed patterns:

- `[UVW Map, Unwrap, UVW Map, Extrude]`
- `[UVW Map, Unwrap, UVW Map, FFD 2x2x2, Extrude]`
- `[UVW Map, Unwrap, FFD 2x2x2, UVW Map, Extrude]`
- `[UVW Map, Unwrap, FFD 2x2x2, UVW Map, FFD 2x2x2, Extrude]`

The final UVW Map must use the observed `0x2510` (52-byte context), `0x2511`
(24-byte bounds) and `0x2513` (whole-object `0x40000`) application chunks with
no `0x2512` or unknown chunks. Its read and apply must both succeed; otherwise
the object is rejected instead of keeping stale or Unwrap-derived UVs.
Intermediate UVW Maps and all other stacks retain the warning behavior.

The legacy flat-shaded, single-segment ChamferBox is supported when a sole
channel-1 UVW Map supplies matching input bounds. The preview rebuilds the
chamfer geometry and applies the saved projection. Other ChamferBox stacks
and native face ordering remain outside the preview scope.

## Verify an existing GLB

```sh
target/release/forma verify-glb --json existing.glb
```

This read-only check reports nodes, meshes, primitives, triangle counts,
materials, textures, images, skins, animations and vertex attributes,
including custom names. It checks GLB framing, JSON structure, buffer
and accessor ranges, matching vertex attribute counts, and dense embedded
indices. Ordinary node instances are counted separately from mesh geometry.
The verifier does not open URIs, decode texture images or evaluate animations.
Sparse accessor ranges are checked and sparse index values remain unverified.
`forma inspect` continues to provide geometry analysis for loaded meshes.

## Format references

- [Autodesk 3ds Max SDK file serialization entry points](https://help.autodesk.com/cloudhelp/2025/ENU/MAXDEV-CPP-API-REF/class_modifier.html)
- [BlenderMax scene data notes](https://github.com/Tzeentchnet/BlenderMax/blob/e187d36d3c84ac289bea3b48973be94db7553ce8/docs/scene-data.md)
- [Ryzom Core MAX geometry buffers](https://github.com/ryzom/ryzomcore/blob/core4/nel/tools/3d/pipeline_max/builtin/storage/geom_buffers.cpp)

The SDK describes modifier behavior and serialization hooks. Open-source
readers document the serialized chunks seen in actual scenes. BlenderMax
output provides a geometry and UV comparison when its importer supports the
same face layout or modifier.
