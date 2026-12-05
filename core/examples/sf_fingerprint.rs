//! SoundFont 解析结果指纹：用于验证加载/解析优化前后逐位一致。
//!
//! 用法：`cargo run --release -p xsynth-core --example sf_fingerprint -- <sf2> [sample_rate]`
//!
//! 输出包含 preset/region 结构、全部标量参数，以及每条 region 采样数据的 f32 bit 哈希。
//! 哈希只依赖解析结果，不依赖线程调度顺序（rayon 的 indexed collect 保持顺序）。

use std::hash::{Hash, Hasher};

fn loop_mode_tag(mode: xsynth_soundfonts::LoopMode) -> u8 {
    match mode {
        xsynth_soundfonts::LoopMode::NoLoop => 0,
        xsynth_soundfonts::LoopMode::OneShot => 1,
        xsynth_soundfonts::LoopMode::LoopContinuous => 2,
        xsynth_soundfonts::LoopMode::LoopSustain => 3,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let Some(path) = args.get(1).cloned() else {
        eprintln!("usage: sf_fingerprint <sf2> [sample_rate]");
        std::process::exit(2);
    };
    let sample_rate: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(48_000);

    let presets = xsynth_soundfonts::sf2::load_soundfont(&path, sample_rate)?;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    let mut total_samples = 0usize;

    presets.len().hash(&mut hasher);
    for preset in &presets {
        preset.bank.hash(&mut hasher);
        preset.preset.hash(&mut hasher);
        preset.regions.len().hash(&mut hasher);
        for r in &preset.regions {
            r.keyrange.start().hash(&mut hasher);
            r.keyrange.end().hash(&mut hasher);
            r.velrange.start().hash(&mut hasher);
            r.velrange.end().hash(&mut hasher);
            r.root_key.hash(&mut hasher);
            r.volume.to_bits().hash(&mut hasher);
            r.pan.hash(&mut hasher);
            loop_mode_tag(r.loop_mode).hash(&mut hasher);
            r.loop_start.hash(&mut hasher);
            r.loop_end.hash(&mut hasher);
            r.offset.hash(&mut hasher);
            r.sample_end.hash(&mut hasher);
            r.cutoff.map(f32::to_bits).hash(&mut hasher);
            r.resonance.to_bits().hash(&mut hasher);
            r.fine_tune.hash(&mut hasher);
            r.coarse_tune.hash(&mut hasher);
            r.scale_tuning.hash(&mut hasher);
            r.exclusive_class.hash(&mut hasher);
            r.sample_rate.hash(&mut hasher);
            let e = &r.ampeg_envelope;
            for v in [
                e.ampeg_start,
                e.ampeg_delay,
                e.ampeg_attack,
                e.ampeg_hold,
                e.ampeg_decay,
                e.ampeg_sustain,
                e.ampeg_release,
                e.ampeg_vel2release,
            ] {
                v.to_bits().hash(&mut hasher);
            }
            r.sample.len().hash(&mut hasher);
            for lane in r.sample.iter() {
                lane.len().hash(&mut hasher);
                total_samples += lane.len();
                for s in lane.iter() {
                    s.to_bits().hash(&mut hasher);
                }
            }
        }
    }

    println!(
        "path={path} sample_rate={sample_rate} presets={} regions={} samples={total_samples} hash={:016x}",
        presets.len(),
        presets.iter().map(|p| p.regions.len()).sum::<usize>(),
        hasher.finish()
    );
    Ok(())
}
