use std::fs;
use std::path::Path;

use kvtrace_core::export::write_outputs_atomic;
use kvtrace_core::onnx::{FlatModel, TilingConfig, resolve_model_path};
use kvtrace_core::options::TraceOptions;
use kvtrace_core::raster::trace_score;
use kvtrace_core::shape::{FillRule, count_segments, white_rect};
use kvtrace_core::{load_rgb8, trace_flat};

#[test]
fn end_to_end_flat_vectorization_exports_valid_svg_eps_and_snapped_nonzero_shapes() {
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

    let out_dir = std::env::temp_dir().join("kvtrace_parity_1b_test");
    let _ = fs::remove_dir_all(&out_dir);

    for (stem, path, expect_snapped) in [
        ("raccoon_3", raccoon_path.as_path(), false),
        ("turkey_2", turkey_path.as_path(), true),
    ] {
        let (raw, w, h) = load_rgb8(path).expect("load image");
        let flat = model
            .infer_tiled(&raw, w, h, TilingConfig::default())
            .expect("infer_tiled");
        let mut res = trace_flat(&flat, w, h, &opts).expect("trace_flat");
        assert!(res.has_bg, "{stem} must detect white bg");
        res.shapes.insert(0, white_rect(w as f64, h as f64));

        if expect_snapped {
            let nonzero_snapped = res
                .shapes
                .iter()
                .skip(1)
                .filter(|s| s.fill_rule == FillRule::NonZero)
                .count();
            assert!(
                nonzero_snapped >= 5,
                "{stem} should snap lattice polygons as nonzero, got {nonzero_snapped}"
            );
        }

        let segs = count_segments(&res.shapes);
        assert!(segs >= 500, "{stem} too few segments: {segs}");

        let score = trace_score(&raw, w, h, &res.shapes);
        assert!(score.is_finite() && score < 10.0, "{stem} bad score: {score}");

        let svg = out_dir.join("svg").join(format!("{stem}.svg"));
        let eps = out_dir.join("eps").join(format!("{stem}.eps"));
        let stats = write_outputs_atomic(
            w as f64,
            h as f64,
            &res.shapes,
            16.0,
            &svg,
            &eps,
            "kvtrace",
        )
        .expect("export svg/eps");

        let mp = (stats.artboard_w * stats.artboard_h) as f64 / 1_000_000.0;
        assert!((15.0..=65.0).contains(&mp), "{stem} EPS MP out of range: {mp}");
        let eps_head = fs::read_to_string(&eps).unwrap();
        assert!(eps_head.starts_with("%!PS-Adobe-3.0 EPSF-3.0"));
        assert!(eps_head.contains("%%Creator: kvtrace"));
        let svg_txt = fs::read_to_string(&svg).unwrap();
        assert!(svg_txt.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
        assert!(svg_txt.ends_with("</svg>\n"));
    }

    let _ = fs::remove_dir_all(&out_dir);
}
