//! Integration tests for `WorldSave` through the public API.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use cw_core::coords::{ChunkPos, chunk_voxel_coords};
use cw_core::glam::UVec3;
use cw_core::ids::MaterialId;
use cw_core::time::SimTick;
use cw_data::MaterialRegistry;
use cw_persist::{CodecError, FlushStats, PersistError, SaveMeta, WorldSave};
use cw_voxel::{Chunk, Voxel};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

/// A fresh directory under the target tmp dir, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "persist_{tag}_{}_{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A registry made of `air` plus the given solid materials (ids follow sorted name order).
fn registry(tag: &str, names: &[&str]) -> (TempDir, MaterialRegistry) {
    let dir = TempDir::new(tag);
    std::fs::create_dir_all(&dir.0).expect("mkdir");
    let mut text = String::from("#![enable(implicit_some)]\n[\n");
    for n in std::iter::once(&"air").chain(names) {
        let phase = if *n == "air" { "Gas" } else { "Solid" };
        let hardness = if *n == "air" {
            ""
        } else {
            "hardness_mohs: 3.0, strength: (compressive_pa: 1.0e8, tensile_pa: 1.0e7), \
             hydraulic: (hydraulic_conductivity_m_s: 1.0e-10, porosity: 0.05),"
        };
        text.push_str(&format!(
            "(name: \"{n}\", display_name: \"{n}\", phase: {phase}, density_kg_m3: 1000.0, \
             color_srgb: (1, 2, 3), {hardness} thermal: (specific_heat_j_kgk: 800.0, \
             conductivity_w_mk: 1.0), composition: [(\"X\", 1.0)], tags: []),\n"
        ));
    }
    text.push(']');
    std::fs::write(dir.0.join("m.ron"), text).expect("write");
    let reg = MaterialRegistry::load_dir(&dir.0).expect("registry");
    (dir, reg)
}

fn meta() -> SaveMeta {
    SaveMeta::new(ron::from_str("(seed: 42, size_m: (4096, 512, 4096), name: \"w\")").expect("ron"))
}

fn pattern_chunk(reg: &MaterialRegistry, names: &[&str], seed: u32) -> Chunk {
    let mut c = Chunk::new();
    for i in 0..200u32 {
        let k = (i.wrapping_mul(2_654_435_761).wrapping_add(seed)) as usize;
        let id = reg.id_of(names[k % names.len()]).expect("material");
        let p = UVec3::new(k as u32 % 32, (k / 32) as u32 % 32, (k / 1024) as u32 % 32);
        c.set(p, Voxel::from_material(id).with_aux((i % 7) as u8));
    }
    c
}

/// Material name, aux and state at every voxel, for comparing chunks across registries.
fn names_of(c: &Chunk, reg: &MaterialRegistry) -> Vec<(String, u8, u8)> {
    (0..32 * 32 * 32)
        .map(|i| {
            let v = c.get(chunk_voxel_coords(i));
            let n = reg
                .get(v.material())
                .map_or("?".to_string(), |m| m.name.clone());
            (n, v.aux(), v.state())
        })
        .collect()
}

const NAMES: [&str; 4] = ["air", "granite", "sand", "water"];

#[test]
fn many_chunks_round_trip_across_regions_and_reopen() {
    let (_r, reg) = registry("reg", &["granite", "sand", "water"]);
    let t = TempDir::new("rt");
    let save = WorldSave::create(&t.0, meta(), &reg).expect("create");
    let positions: Vec<ChunkPos> = (0..300)
        .map(|i| ChunkPos::new(i % 7 - 3, (i / 7) % 5, (i / 35) * 5 - 20))
        .collect();
    for (i, &p) in positions.iter().enumerate() {
        save.store_chunk(p, &pattern_chunk(&reg, &NAMES, i as u32))
            .expect("store");
    }
    let stats = save.flush().expect("flush");
    assert!(stats.regions_written >= 2 && stats.regions_removed == 0);
    assert_eq!(save.flush().expect("noop"), FlushStats::default());
    drop(save);

    let save = WorldSave::open(&t.0, &reg).expect("open");
    for (i, &p) in positions.iter().enumerate() {
        let got = save.load_chunk(p).expect("load").expect("stored");
        let want = pattern_chunk(&reg, &NAMES, i as u32);
        assert_eq!(names_of(&got, &reg), names_of(&want, &reg), "chunk {p:?}");
        assert_eq!(got.dirty(), 0);
    }
    assert!(
        save.load_chunk(ChunkPos::new(100, 100, 100))
            .expect("load")
            .is_none()
    );
    assert_eq!(save.meta().world_config, meta().world_config);
    let listed = save
        .stored_chunks_in_region(positions[0].region())
        .expect("list");
    assert!(listed.contains(&positions[0]));
}

#[test]
fn reordered_registry_is_remapped_and_new_materials_are_appended() {
    let (_r1, reg1) = registry("reg1", &["granite", "sand", "water"]);
    let t = TempDir::new("remap");
    let save = WorldSave::create(&t.0, meta(), &reg1).expect("create");
    let p = ChunkPos::new(1, 2, 3);
    let chunk = pattern_chunk(&reg1, &NAMES, 9);
    save.store_chunk(p, &chunk).expect("store");
    save.flush().expect("flush");
    drop(save);

    // "aluminium" sorts first, shifting every other id; "zinc" is brand new at the end.
    let (_r2, reg2) = registry("reg2", &["aluminium", "granite", "sand", "water", "zinc"]);
    assert_ne!(reg1.id_of("sand"), reg2.id_of("sand"));
    let save = WorldSave::open(&t.0, &reg2).expect("open");
    let got = save.load_chunk(p).expect("load").expect("stored");
    assert_eq!(names_of(&got, &reg2), names_of(&chunk, &reg1));

    // The table grew append-only and was persisted at open.
    let table = save.meta().materials;
    assert_eq!(table[..4], ["air", "granite", "sand", "water"]);
    assert_eq!(table.len(), 6);
    // Chunks stored now use the extended table and survive another reopen.
    let zinc = reg2.id_of("zinc").expect("zinc");
    let mut c2 = Chunk::new();
    c2.set(UVec3::ZERO, Voxel::from_material(zinc));
    save.store_chunk(ChunkPos::new(0, 0, 0), &c2)
        .expect("store");
    save.flush().expect("flush");
    drop(save);
    let save = WorldSave::open(&t.0, &reg2).expect("reopen");
    let got = save
        .load_chunk(ChunkPos::new(0, 0, 0))
        .expect("load")
        .expect("stored");
    assert_eq!(got.get(UVec3::ZERO).material(), zinc);
    let got = save.load_chunk(p).expect("load").expect("stored");
    assert_eq!(names_of(&got, &reg2), names_of(&chunk, &reg1));
}

#[test]
fn missing_material_is_an_error_naming_it() {
    let (_r1, reg1) = registry("reg1", &["granite", "sand"]);
    let t = TempDir::new("missing");
    WorldSave::create(&t.0, meta(), &reg1).expect("create");
    let (_r2, reg2) = registry("reg2", &["granite"]);
    match WorldSave::open(&t.0, &reg2) {
        Err(PersistError::MissingMaterial { name, saved_id }) => {
            assert_eq!(name, "sand");
            assert_eq!(saved_id, 2);
        }
        other => panic!("expected MissingMaterial, got {:?}", other.err()),
    }
}

#[test]
fn create_refuses_existing_save_and_open_refuses_empty_dir() {
    let (_r, reg) = registry("reg", &["granite"]);
    let t = TempDir::new("exists");
    assert!(matches!(
        WorldSave::open(&t.0, &reg),
        Err(PersistError::NotASave { .. })
    ));
    WorldSave::create(&t.0, meta(), &reg).expect("create");
    assert!(matches!(
        WorldSave::create(&t.0, meta(), &reg),
        Err(PersistError::AlreadyExists { .. })
    ));
}

#[test]
fn unsupported_versions_are_rejected_with_the_file_path() {
    let (_r, reg) = registry("reg", &["granite"]);
    let t = TempDir::new("version");
    let save = WorldSave::create(&t.0, meta(), &reg).expect("create");
    let p = ChunkPos::new(0, 0, 0);
    save.store_chunk(p, &pattern_chunk(&reg, &["air", "granite"], 1))
        .expect("store");
    save.flush().expect("flush");
    drop(save);

    // Region file from the future.
    let region_path = t.0.join("regions").join("r.0.0.0.cwr");
    let good = std::fs::read(&region_path).expect("read");
    let mut bad = good.clone();
    bad[4] = 9;
    std::fs::write(&region_path, &bad).expect("write");
    let save = WorldSave::open(&t.0, &reg).expect("open");
    match save.load_chunk(p) {
        Err(PersistError::UnsupportedVersion { path, found: 9, .. }) => {
            assert_eq!(path, region_path);
        }
        other => panic!("expected UnsupportedVersion, got {:?}", other.err()),
    }
    drop(save);

    // Chunk encoding from the future (first table entry: bytes 24..26 index, 26..28 version).
    let mut bad = good.clone();
    bad[26] = 7;
    std::fs::write(&region_path, &bad).expect("write");
    let save = WorldSave::open(&t.0, &reg).expect("open");
    match save.load_chunk(p) {
        Err(PersistError::Chunk {
            chunk,
            source: CodecError::UnsupportedVersion(7),
            ..
        }) => assert_eq!(chunk, p),
        other => panic!("expected chunk version error, got {:?}", other.err()),
    }
    drop(save);

    // Metadata from the future.
    let meta_path = t.0.join("meta.ron");
    let text = std::fs::read_to_string(&meta_path).expect("read");
    assert!(text.contains("format_version: 1"));
    std::fs::write(
        &meta_path,
        text.replace("format_version: 1", "format_version: 99"),
    )
    .expect("write");
    assert!(matches!(
        WorldSave::open(&t.0, &reg),
        Err(PersistError::UnsupportedVersion { found: 99, .. })
    ));
}

#[test]
fn corrupt_region_files_report_path_and_never_return_wrong_data() {
    let (_r, reg) = registry("reg", &["granite"]);
    let t = TempDir::new("corrupt");
    let save = WorldSave::create(&t.0, meta(), &reg).expect("create");
    let p = ChunkPos::new(2, 3, 4);
    save.store_chunk(p, &pattern_chunk(&reg, &["air", "granite"], 5))
        .expect("store");
    save.flush().expect("flush");
    drop(save);
    let path = t.0.join("regions").join("r.0.0.0.cwr");
    let good = std::fs::read(&path).expect("read");

    // Truncated file.
    std::fs::write(&path, &good[..good.len() - 5]).expect("write");
    let save = WorldSave::open(&t.0, &reg).expect("open");
    let err = save.load_chunk(p).expect_err("truncated");
    assert!(err.to_string().contains("r.0.0.0.cwr"), "{err}");
    drop(save);

    // Flipped payload byte: caught by the zstd checksum, error names the chunk.
    let mut bad = good.clone();
    let last = bad.len() - 3;
    bad[last] ^= 0xFF;
    std::fs::write(&path, &bad).expect("write");
    let save = WorldSave::open(&t.0, &reg).expect("open");
    let err = save.load_chunk(p).expect_err("bit flip");
    assert!(
        matches!(err, PersistError::Chunk { chunk, .. } if chunk == p),
        "{err}"
    );
    assert!(err.to_string().contains("r.0.0.0.cwr"), "{err}");
    // Not cached as empty: asking again reports the same problem instead of "never modified".
    assert!(save.load_chunk(p).is_err());
}

#[test]
fn corrupt_region_is_not_silently_overwritten_as_empty() {
    let (_r, reg) = registry("reg", &["granite"]);
    let t = TempDir::new("nooverwrite");
    let save = WorldSave::create(&t.0, meta(), &reg).expect("create");
    let p = ChunkPos::new(0, 0, 0);
    save.store_chunk(p, &pattern_chunk(&reg, &["air", "granite"], 5))
        .expect("store");
    save.flush().expect("flush");
    drop(save);
    let path = t.0.join("regions").join("r.0.0.0.cwr");
    std::fs::write(&path, b"CWRG garbage").expect("write");
    let save = WorldSave::open(&t.0, &reg).expect("open");
    // Storing into a damaged region must fail rather than replace the file with a fresh one.
    assert!(
        save.store_chunk(ChunkPos::new(1, 1, 1), &Chunk::new())
            .is_err()
    );
    assert_eq!(std::fs::read(&path).expect("read"), b"CWRG garbage");
}

#[test]
fn leftover_temp_files_are_ignored_and_cleaned() {
    let (_r, reg) = registry("reg", &["granite"]);
    let t = TempDir::new("crash");
    let save = WorldSave::create(&t.0, meta(), &reg).expect("create");
    let p = ChunkPos::new(0, 0, 0);
    let chunk = pattern_chunk(&reg, &["air", "granite"], 3);
    save.store_chunk(p, &chunk).expect("store");
    save.flush().expect("flush");
    drop(save);

    // Simulate a crash in the middle of writing a newer region and meta.
    let region_tmp = t.0.join("regions").join("r.0.0.0.cwr.tmp");
    let meta_tmp = t.0.join("meta.ron.tmp");
    std::fs::write(&region_tmp, b"CWRG half written").expect("write");
    std::fs::write(&meta_tmp, b"(garb").expect("write");

    let save = WorldSave::open(&t.0, &reg).expect("open ignores temp files");
    assert!(
        !region_tmp.exists() && !meta_tmp.exists(),
        "cleaned on open"
    );
    let got = save.load_chunk(p).expect("load").expect("old data intact");
    assert_eq!(names_of(&got, &reg), names_of(&chunk, &reg));
}

#[test]
fn remove_chunk_reverts_and_empty_region_file_is_deleted() {
    let (_r, reg) = registry("reg", &["granite"]);
    let t = TempDir::new("remove");
    let save = WorldSave::create(&t.0, meta(), &reg).expect("create");
    let (a, b) = (ChunkPos::new(0, 0, 0), ChunkPos::new(1, 0, 0));
    let c = pattern_chunk(&reg, &["air", "granite"], 1);
    save.store_chunk(a, &c).expect("store");
    save.store_chunk(b, &c).expect("store");
    save.flush().expect("flush");
    let path = t.0.join("regions").join("r.0.0.0.cwr");
    assert!(path.exists());

    assert!(save.remove_chunk(a).expect("remove"));
    assert!(!save.remove_chunk(a).expect("remove again"));
    assert!(!save.has_chunk(a).expect("has"));
    assert!(save.has_chunk(b).expect("has"));
    assert_eq!(save.flush().expect("flush").regions_written, 1);
    assert!(save.remove_chunk(b).expect("remove"));
    assert_eq!(save.flush().expect("flush").regions_removed, 1);
    assert!(!path.exists());
    drop(save);
    let save = WorldSave::open(&t.0, &reg).expect("open");
    assert!(save.load_chunk(a).expect("load").is_none());
}

#[test]
fn last_saved_tick_is_persisted_by_flush() {
    let (_r, reg) = registry("reg", &["granite"]);
    let t = TempDir::new("tick");
    let save = WorldSave::create(&t.0, meta(), &reg).expect("create");
    save.set_last_saved_tick(SimTick(1234));
    assert!(save.flush().expect("flush").meta_written);
    drop(save);
    let save = WorldSave::open(&t.0, &reg).expect("open");
    assert_eq!(save.meta().last_saved_tick, SimTick(1234));
}

#[test]
fn encode_rejects_voxels_outside_the_registry() {
    let (_r, reg) = registry("reg", &["granite"]);
    let t = TempDir::new("badid");
    let save = WorldSave::create(&t.0, meta(), &reg).expect("create");
    let mut c = Chunk::new();
    c.set(UVec3::ZERO, Voxel::from_material(MaterialId(50)));
    let p = ChunkPos::new(7, 7, 7);
    match save.store_chunk(p, &c) {
        Err(PersistError::Encode {
            chunk,
            source: CodecError::UnknownMaterial(50),
        }) => assert_eq!(chunk, p),
        other => panic!("expected Encode error, got {:?}", other.err()),
    }
    assert!(!save.has_chunk(p).expect("has"));
}

#[test]
fn concurrent_store_and_load_from_threads() {
    let (_r, reg) = registry("reg", &["granite", "sand", "water"]);
    let t = TempDir::new("threads");
    let save = WorldSave::create(&t.0, meta(), &reg).expect("create");
    let threads = 8;
    let per_thread = 40;
    std::thread::scope(|s| {
        for th in 0..threads {
            let (save, reg) = (&save, &reg);
            s.spawn(move || {
                for i in 0..per_thread {
                    // Threads interleave inside the same regions.
                    let p = ChunkPos::new(i % 20 - 10, th, i / 20);
                    let seed = (th * 1000 + i) as u32;
                    let c = pattern_chunk(reg, &NAMES, seed);
                    save.store_chunk(p, &c).expect("store");
                    let got = save.load_chunk(p).expect("load").expect("stored");
                    assert_eq!(names_of(&got, reg), names_of(&c, reg));
                    if i % 10 == 9 {
                        save.flush().expect("flush");
                    }
                }
            });
        }
    });
    save.flush().expect("flush");
    drop(save);
    let save = WorldSave::open(&t.0, &reg).expect("open");
    for th in 0..threads {
        for i in 0..per_thread {
            let p = ChunkPos::new(i % 20 - 10, th, i / 20);
            let want = pattern_chunk(&reg, &NAMES, (th * 1000 + i) as u32);
            let got = save.load_chunk(p).expect("load").expect("stored");
            assert_eq!(names_of(&got, &reg), names_of(&want, &reg));
        }
    }
}
