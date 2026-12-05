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

This first step provides scene diagnostics. Evaluating modifier stacks,
recovering mesh geometry, preserving the scene graph on export and
converting MAX files to GLB are future work. The existing
`forma inspect` command remains available for GLB, OBJ and STL.
