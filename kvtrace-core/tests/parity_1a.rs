use std::path::Path;

use kvtrace_core::load_rgb8;
use kvtrace_core::onnx::{FlatModel, TilingConfig, resolve_model_path};
use kvtrace_core::options::TraceOptions;
use kvtrace_core::region::{count_small_islands_3x, prepare_regions_flat};

#[test]
fn real_images_region_pipeline_and_lattice_preservation() {
    let abl_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("test")
        .join("abl")
        .join("in");
    let turkey_path = abl_dir.join("turkey_2.png");
    let raccoon_path = abl_dir.join("raccoon_3.png");
    if !turkey_path.is_file() || !raccoon_path.is_file() {
        return;
    }

    let model_path = match resolve_model_path(None) {
        Ok(p) => p,
        Err(_) => return,
    };
    let mut model = FlatModel::load(&model_path, 4).expect("load flat3x.onnx");
    let opts = TraceOptions::clean_ai();

    // Test raccoon_3.png
    let (raw_r, wr, hr) = load_rgb8(&raccoon_path).expect("open raccoon_3");
    let flat_r = model
        .infer_tiled(&raw_r, wr, hr, TilingConfig::default())
        .expect("infer raccoon_3");
    let map_r = prepare_regions_flat(&flat_r, wr, hr, &opts).expect("regions raccoon_3");
    assert!(map_r.has_bg, "raccoon_3 must detect white background");
    assert!(
        (20..=200).contains(&map_r.active_labels.len()),
        "raccoon_3 unexpected group count: {}",
        map_r.active_labels.len()
    );

    // Test turkey_2.png (must keep white BG + small lattice islands)
    let (raw_t, wt, ht) = load_rgb8(&turkey_path).expect("open turkey_2");
    let flat_t = model
        .infer_tiled(&raw_t, wt, ht, TilingConfig::default())
        .expect("infer turkey_2");
    let map_t = prepare_regions_flat(&flat_t, wt, ht, &opts).expect("regions turkey_2");
    assert!(map_t.has_bg, "turkey_2 must detect white background");
    assert!(
        (40..=250).contains(&map_t.active_labels.len()),
        "turkey_2 unexpected group count: {}",
        map_t.active_labels.len()
    );
    let islands = count_small_islands_3x(&map_t, opts.snap_min, opts.snap_max);
    assert!(
        islands >= 10,
        "turkey_2 lattice/small islands dropped too aggressively: {islands}"
    );
}
