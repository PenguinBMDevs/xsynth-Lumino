//! SoundFont 加载/解析标定台。
//!
//! 把「文件解析（xsynth-soundfonts::sf2::load_soundfont）」与
//! 「运行时转换（xsynth-core::Soundfont::new_sf2：key/vel 展开 + 包络预计算）」
//! 分开计时，便于定位加载热点。
//!
//! 用法：`cargo run --release -p xsynth-core --example sf_load_bench -- <sf2> [sample_rate] [repeat] [mode]`
//!
//! - `sample_rate` 默认 48000（与多数设备一致；与样本原始采样率不同会触发重采样）
//! - `repeat` 默认 5（第 1 次通常包含冷文件缓存，之后为热缓存）
//! - `mode`: `full`（默认，解析 + 运行时转换）或 `parse`（只解析，压力测试用）

use std::time::Instant;

use xsynth_core::{soundfont::SampleSoundfont, AudioStreamParams, ChannelCount};

fn note_params_eq(
    a: &xsynth_soundfonts::sf2::Sf2NoteParams,
    b: &xsynth_soundfonts::sf2::Sf2NoteParams,
) -> bool {
    let (ea, eb) = (&a.ampeg_envelope, &b.ampeg_envelope);
    a.volume == b.volume
        && a.pan == b.pan
        && a.cutoff == b.cutoff
        && a.resonance == b.resonance
        && a.tune_cents == b.tune_cents
        && ea.ampeg_start == eb.ampeg_start
        && ea.ampeg_delay == eb.ampeg_delay
        && ea.ampeg_attack == eb.ampeg_attack
        && ea.ampeg_hold == eb.ampeg_hold
        && ea.ampeg_decay == eb.ampeg_decay
        && ea.ampeg_sustain == eb.ampeg_sustain
        && ea.ampeg_release == eb.ampeg_release
        && ea.ampeg_vel2release == eb.ampeg_vel2release
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let Some(path) = args.get(1).cloned() else {
        eprintln!("usage: sf_load_bench <sf2> [sample_rate] [repeat]");
        std::process::exit(2);
    };
    let sample_rate: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(48_000);
    let repeat: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(5);
    let mode = args.get(4).cloned().unwrap_or_else(|| "full".to_string());
    let params = AudioStreamParams::new(sample_rate, ChannelCount::Stereo);

    println!(
        "sf2={path} sample_rate={sample_rate} repeat={repeat} mode={mode} size={}MB",
        std::fs::metadata(&path)?.len() / (1024 * 1024)
    );

    for i in 0..repeat {
        // 1) 纯解析：SF2 -> presets（含样本解码/重采样）
        let t = Instant::now();
        let presets = xsynth_soundfonts::sf2::load_soundfont(&path, sample_rate)?;
        let parse_s = t.elapsed().as_secs_f64();
        let regions: usize = presets.iter().map(|p| p.regions.len()).sum();
        if i == 0 {
            let mut key_vel = 0u64;
            let mut key_only = 0u64;
            let mut bad_ranges = 0u64;
            let mut vel_dep = 0u64;
            let mut key_dep = 0u64;
            let mut dep_both = 0u64;
            let mut small = 0u64; // 5 键 × 5 力度以内的小区
            for r in presets.iter().flat_map(|p| p.regions.iter()) {
                let (ks, ke) = (*r.keyrange.start(), *r.keyrange.end());
                let (vs, ve) = (*r.velrange.start(), *r.velrange.end());
                if ks > ke || vs > ve {
                    bad_ranges += 1;
                    continue;
                }
                let kspan = ke as u64 - ks as u64 + 1;
                let vspan = ve as u64 - vs as u64 + 1;
                key_vel += kspan * vspan;
                key_only += kspan;
                if kspan <= 5 && vspan <= 5 {
                    small += 1;
                }
                // 同一个 key 下，力度端点参数是否不同（判断力度维度能否折叠）。
                let vd = !note_params_eq(&r.note_params(ks, vs), &r.note_params(ks, ve));
                // 同一个力度下，键端点参数是否不同（判断键维度能否折叠）。
                let kd = !note_params_eq(&r.note_params(ks, vs), &r.note_params(ke, vs));
                vel_dep += vd as u64;
                key_dep += kd as u64;
                dep_both += (vd && kd) as u64;
            }
            println!(
                "stats presets={} regions={regions} key_vel_entries={key_vel} key_only_entries={key_only} \
                 bad_ranges={bad_ranges} vel_dep_regions={vel_dep} key_dep_regions={key_dep} dep_both={dep_both} small_regions={small}",
                presets.len()
            );
        }
        drop(presets);
        if mode == "parse" {
            println!("run={i} parse={parse_s:.3}s (parse-only)");
            continue;
        }

        // 2) 运行时转换：presets -> SampleSoundfont（key/vel 展开 + 包络预计算）
        let t = Instant::now();
        let sf = SampleSoundfont::new(&path, params, Default::default())?;
        let full_s = t.elapsed().as_secs_f64();
        drop(sf);

        println!(
            "run={i} parse={parse_s:.3}s full={full_s:.3}s build={:.3}s regions={regions}",
            full_s - parse_s
        );
    }

    Ok(())
}
