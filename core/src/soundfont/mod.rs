#![allow(non_camel_case_types)]
use std::{
    collections::{HashMap, HashSet},
    io,
    path::PathBuf,
    sync::Arc,
};

use biquad::Q_BUTTERWORTH_F32;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use thiserror::Error;
use xsynth_soundfonts::{
    convert_sample_index,
    sf2::{Sf2NoteParams, Sf2Region},
    FilterType, LoopMode,
};

use self::audio::load_audio_file;
pub use self::audio::AudioLoadError;

use super::{
    voice::VoiceControlData,
    voice::{EnvelopeParameters, Voice},
};
use crate::{helpers::db_to_amp, voice::EnvelopeDescriptor, AudioStreamParams, ChannelCount};

pub use xsynth_soundfonts::{sf2::Sf2ParseError, sfz::SfzParseError};

mod audio;
mod config;
mod utils;
mod voice_spawners;
use utils::*;
use voice_spawners::*;

pub use config::*;

pub trait VoiceSpawner: Sync + Send {
    fn spawn_voice(&self, control: &VoiceControlData) -> Box<dyn Voice>;
    fn exclusive_class(&self) -> Option<u8> {
        None
    }
    /// 控制是否构造 B1 批处理 voice。
    ///
    /// 批 voice 只在「无 key 级线程池的单线程批渲染」路径有收益；并行 key 渲染下
    /// 跨 key 批内核不可用，批 voice 只能走标量回退（比链式 8 帧 SIMD 慢约 9%）。
    /// 默认空实现：不支持批的 spawner 无需关心。
    fn set_batch_voices(&mut self, _enabled: bool) {}
}

pub trait SoundfontBase: Sync + Send + std::fmt::Debug {
    fn stream_params(&self) -> &'_ AudioStreamParams;

    fn get_attack_voice_spawners_at(
        &self,
        bank: u8,
        preset: u8,
        key: u8,
        vel: u8,
    ) -> Vec<Box<dyn VoiceSpawner>>;
    fn get_release_voice_spawners_at(
        &self,
        bank: u8,
        preset: u8,
        key: u8,
        vel: u8,
    ) -> Vec<Box<dyn VoiceSpawner>>;
}

#[derive(Clone)]
pub(super) struct LoopParams {
    pub mode: LoopMode,
    pub offset: u32,
    pub start: u32,
    pub end: u32,
    pub stop: Option<u32>,
}

/// `EnvelopeDescriptor` 的位模式键：f32 不能 `Eq`/`Hash`，用 `to_bits` 生成稳定键。
///
/// 加载期 key/vel 展开会重复命中同一组包络参数（尤其多采样层音色），
/// 用 HashMap 替代线性查找，避免每 preset O(entries × unique) 的比较。
#[derive(PartialEq, Eq, Hash)]
struct EnvelopeKey([u32; 7]);

impl EnvelopeKey {
    fn new(d: &EnvelopeDescriptor) -> Self {
        Self([
            d.start_percent.to_bits(),
            d.delay.to_bits(),
            d.attack.to_bits(),
            d.hold.to_bits(),
            d.decay.to_bits(),
            d.sustain_percent.to_bits(),
            d.release.to_bits(),
        ])
    }
}

struct SampleVoiceSpawnerParams {
    volume: f32,
    pan: f32,
    speed_mult: f32,
    cutoff: Option<f32>,
    resonance: f32,
    filter_type: FilterType,
    loop_params: LoopParams,
    envelope: Arc<EnvelopeParameters>,
    sample: Arc<[Arc<[f32]>]>,
    interpolator: Interpolator,
    exclusive_class: Option<u8>,
}

/// 由 `note_params` + key 组装单个 spawner 参数。
///
/// 与旧内联代码逐位一致；抽出来供「key 相关」与「key 无关」两条展开路径共用。
fn build_spawner_params(
    region: &Sf2Region,
    key: u8,
    note: &Sf2NoteParams,
    envelope: Arc<EnvelopeParameters>,
    stream_params: AudioStreamParams,
    options: SoundfontInitOptions,
) -> SampleVoiceSpawnerParams {
    let tuned_key_cents = (key as f32 - region.root_key as f32) * region.scale_tuning as f32;
    let speed_mult = cents_factor(
        tuned_key_cents
            + region.fine_tune as f32
            + region.coarse_tune as f32 * 100.0
            + note.tune_cents,
    );

    let mut cutoff = None;
    if options.use_effects {
        if let Some(cutoff_t) = note.cutoff {
            if cutoff_t >= 1.0 {
                cutoff = Some(cutoff_t.clamp(1.0, stream_params.sample_rate as f32 / 2.0 - 100.0));
            }
        }
    }

    let pan = ((note.pan as f32 / 500.0) + 1.0) / 2.0;

    let loop_params = LoopParams {
        mode: if region.loop_start == region.loop_end {
            LoopMode::NoLoop
        } else {
            region.loop_mode
        },
        offset: region.offset,
        start: region.loop_start,
        end: region.loop_end,
        stop: Some(region.sample_end),
    };

    let mut region_samples = region.sample.clone();
    if stream_params.channels == ChannelCount::Stereo && region_samples.len() == 1 {
        region_samples = Arc::new([region_samples[0].clone(), region_samples[0].clone()]);
    }

    SampleVoiceSpawnerParams {
        pan,
        volume: note.volume,
        envelope,
        speed_mult,
        cutoff,
        resonance: db_to_amp(note.resonance) * Q_BUTTERWORTH_F32,
        filter_type: FilterType::LowPass,
        interpolator: options.interpolator,
        loop_params,
        sample: region_samples,
        exclusive_class: region.exclusive_class,
    }
}

/// 某个 key 下、某个力度区间对应的 spawner 参数。
///
/// 参数按值内联存储（不再每个 key/vel 一个 `Arc`），键内按 `vel` 升序排列，
/// 由 `vel_index` 直接定位力度范围。旧布局 `128×128` 稀疏 `Vec<Vec<Arc<..>>>`
/// 会为每个占用的槽位做一次小分配，GM 音色加载时可达数百万次。
struct KeySpawnerParams {
    vel: u8,
    params: SampleVoiceSpawnerParams,
}

/// 单个 key 的 spawner 表：参数按力度排序 + 129 项前缀索引（O(1) 力度查找）。
///
/// 直接二分虽然只多几次比较，但每次都要跨 80 字节的大结构体读多个 cache line；
/// 黑 MIDI 每秒数万 NoteOn 时会被放大。前缀索引只读 1~2 个 u32，热路径更稳。
struct KeySpawnerTable {
    entries: Vec<KeySpawnerParams>,
    /// `vel_index[v]..vel_index[v + 1]` 是力度 `v` 的条目范围。
    vel_index: [u32; 129],
}

pub(super) struct SoundfontInstrument {
    bank: u8,
    preset: u8,
    /// 每个 key 一条参数表；空槽位不占内存。
    spawner_params_list: Box<[KeySpawnerTable]>,
}

/// 用堆上的 `Vec` 构造 128 个 key 的表，避免在 rayon worker 栈上生成 69KB 数组。
fn new_spawner_table() -> Box<[KeySpawnerTable]> {
    (0..128)
        .map(|_| KeySpawnerTable {
            entries: Vec::new(),
            vel_index: [0; 129],
        })
        .collect::<Vec<_>>()
        .into_boxed_slice()
}

/// 预分配每个 key 的精确容量：避免加载时反复扩容拷贝，也避免 capacity 翻倍占内存。
fn new_spawner_table_with_capacity(counts: &[u32; 128]) -> Box<[KeySpawnerTable]> {
    counts
        .iter()
        .map(|count| KeySpawnerTable {
            entries: Vec::with_capacity(*count as usize),
            vel_index: [0; 129],
        })
        .collect::<Vec<_>>()
        .into_boxed_slice()
}

/// 按键内力度稳定排序（相同力度的多个层保持 region 原始顺序），并生成前缀索引。
fn finalize_spawner_table(table: &mut [KeySpawnerTable]) {
    for key in table.iter_mut() {
        key.entries.sort_by_key(|entry| entry.vel);
        let mut i = 0usize;
        for vel in 0..128usize {
            key.vel_index[vel] = i as u32;
            while i < key.entries.len() && key.entries[i].vel as usize == vel {
                i += 1;
            }
        }
        key.vel_index[128] = i as u32;
    }
}

/// Represents a sample soundfont to be used within XSynth.
///
/// Supports SFZ and SF2 soundfonts.
///
/// ## SFZ specification support (opcodes)
/// - `lovel` & `hivel`
/// - `lokey` & `hikey`
/// - `pitch_keycenter`
/// - `volume`
/// - `pan`
/// - `sample`
/// - `default_path`
/// - `loop_mode`
/// - `loop_start`
/// - `loop_end`
/// - `offset`
/// - `cutoff`
/// - `resonance`
/// - `fil_veltrack`
/// - `fil_keycenter`
/// - `fil_keytrack`
/// - `filter_type`
/// - `tune`
/// - `ampeg_start`
/// - `ampeg_delay`
/// - `ampeg_attack`
/// - `ampeg_hold`
/// - `ampeg_decay`
/// - `ampeg_sustain`
/// - `ampeg_release`
///
/// ## SF2 specification support
/// ### Generators
/// - `startAddrsOffset`
/// - `endAddrsOffset`
/// - `startloopAddrsOffset`
/// - `endloopAddrsOffset`
/// - `startAddrsCoarseOffset`
/// - `endAddrsCoarseOffset`
/// - `startloopAddrsCoarseOffset`
/// - `endloopAddrsCoarseOffset`
/// - `initialFilterFc`
/// - `initialFilterQ`
/// - `pan`
/// - `delayVolEnv`
/// - `attackVolEnv`
/// - `holdVolEnv`
/// - `decayVolEnv`
/// - `sustainVolEnv`
/// - `releaseVolEnv`
/// - `instrument`
/// - `keyRange`
/// - `velRange`
/// - `initialAttenuation`
/// - `coarseTune`
/// - `fineTune`
/// - `sampleID`
/// - `sampleModes`
/// - `overridingRootKey`
/// - `scaleTuning`
/// - `exclusiveClass`
/// - `keynum`
/// - `velocity`
/// - `keynumToVolEnvHold`
/// - `keynumToVolEnvDecay`
///
/// ### Modulators
/// XSynth intentionally supports a baked subset of SF2 modulators so note-on
/// articulation can be resolved at soundfont load time without adding runtime
/// voice stages. Currently supported:
/// - sources: key number and note-on velocity
/// - curves: linear, concave, convex, and switch
/// - transforms: linear and absolute
/// - destinations: attenuation, filter cutoff, pan, volume envelope timings,
///   and static pitch offsets
///
/// The following SF2 features are intentionally not supported in the runtime
/// engine because they would add significant hot-path and binary-size cost:
/// - modulation envelope generators and destinations
/// - modulation LFO / vibrato LFO generators and destinations
/// - generic CC / aftertouch / pitch-wheel-driven SF2 modulators
/// - chorus and reverb send behavior
pub struct SampleSoundfont {
    instruments: Vec<SoundfontInstrument>,
    stream_params: AudioStreamParams,
}

/// Errors that can be generated when loading an SFZ soundfont.
#[derive(Debug, Error)]
pub enum LoadSfzError {
    #[error("IO Error")]
    IOError(#[from] io::Error),

    #[error("Error loading samples")]
    AudioLoadError(#[from] AudioLoadError),

    #[error("Error parsing the SFZ: {0}")]
    SfzParseError(#[from] SfzParseError),
}

/// Errors that can be generated when loading a soundfont
/// of an unspecified format.
#[derive(Debug, Error)]
pub enum LoadSfError {
    #[error("Error loading the SFZ: {0}")]
    LoadSfzError(#[from] LoadSfzError),

    #[error("Error loading the SF2: {0}")]
    LoadSf2Error(#[from] Sf2ParseError),

    #[error("Unsupported format")]
    Unsupported,
}

impl SampleSoundfont {
    /// Loads a new sample soundfont of an unspecified type.
    /// The type of the soundfont will be determined from the file extension.
    ///
    /// Parameters:
    /// - `path`: The path of the soundfont to be loaded.
    /// - `stream_params`: Parameters of the output audio. See the `AudioStreamParams`
    ///   documentation for the available options.
    /// - `options`: The soundfont configuration. See the `SoundfontInitOptions`
    ///   documentation for the available options.
    pub fn new(
        path: impl Into<PathBuf>,
        stream_params: AudioStreamParams,
        options: SoundfontInitOptions,
    ) -> Result<Self, LoadSfError> {
        let path: PathBuf = path.into();
        if let Some(ext) = path.extension() {
            match ext.to_str().unwrap_or("").to_lowercase().as_str() {
                "sfz" => {
                    Self::new_sfz(path, stream_params, options).map_err(LoadSfError::LoadSfzError)
                }
                "sf2" => {
                    Self::new_sf2(path, stream_params, options).map_err(LoadSfError::LoadSf2Error)
                }
                _ => Err(LoadSfError::Unsupported),
            }
        } else {
            Err(LoadSfError::Unsupported)
        }
    }

    /// Loads a new SFZ soundfont
    ///
    /// Parameters:
    /// - `path`: The path of the SFZ soundfont to be loaded.
    /// - `stream_params`: Parameters of the output audio. See the `AudioStreamParams`
    ///   documentation for the available options.
    /// - `options`: The soundfont configuration. See the `SoundfontInitOptions`
    ///   documentation for the available options.
    pub fn new_sfz(
        sfz_path: impl Into<PathBuf>,
        stream_params: AudioStreamParams,
        options: SoundfontInitOptions,
    ) -> Result<Self, LoadSfzError> {
        let regions = xsynth_soundfonts::sfz::parse_soundfont(sfz_path.into())?;

        // Find the unique samples that we need to parse and convert
        let unique_sample_params: HashSet<_> = regions
            .iter()
            .map(sample_cache_from_region_params)
            .collect();

        // Parse and convert them in parallel
        let samples: Result<HashMap<_, _>, _> = unique_sample_params
            .into_par_iter()
            .map(|params| -> Result<(_, _), LoadSfzError> {
                let sample = load_audio_file(&params.path, stream_params)?;
                Ok((params, sample))
            })
            .collect();
        let samples = samples?;

        // Generate region params
        let mut spawner_params_list = new_spawner_table();

        // Write region params
        for region in regions {
            let params = sample_cache_from_region_params(&region);

            // Key value -1 is used for CC triggered regions which are not supported by XSynth
            if region.keyrange.contains(&-1) {
                continue;
            }

            for key in region.keyrange.clone() {
                for vel in region.velrange.clone() {
                    let speed_mult =
                        get_speed_mult_from_keys(key as u8, region.pitch_keycenter as u8)
                            * cents_factor(region.tune as f32);

                    let mut envelope = region.ampeg_envelope.clone();
                    envelope.ampeg_release +=
                        (vel as f32 / 127.0) * region.ampeg_envelope.ampeg_vel2release;
                    let envelope_params = Arc::new(
                        envelope_descriptor_from_region_params(&envelope).to_envelope_params(
                            stream_params.sample_rate,
                            options.vol_envelope_options,
                        ),
                    );

                    let mut cutoff = None;
                    if options.use_effects {
                        if let Some(mut cutoff_t) = region.cutoff {
                            if cutoff_t >= 1.0 {
                                let cents = vel as f32 / 127.0 * region.fil_veltrack as f32
                                    + (key as f32 - region.fil_keycenter as f32)
                                        * region.fil_keytrack as f32;
                                cutoff_t *= cents_factor(cents);
                                cutoff = Some(
                                    cutoff_t
                                        .clamp(1.0, stream_params.sample_rate as f32 / 2.0 - 100.0),
                                );
                            }
                        }
                    }

                    let pan_mult = vel as f32 / 127.0 * region.pan_veltrack
                        + (key as f32 - region.pan_keycenter as f32) * region.pan_keytrack;
                    let pan = (region.pan as f32 + pan_mult).clamp(-100.0, 100.0) / 100.0;
                    let pan = (pan + 1.0) / 2.0;

                    let vol_vel = {
                        let a = region.amp_veltrack / 100.0;
                        let aabs = a.abs();
                        let vel = vel as f32;

                        127.0 * (1.0 - aabs)
                            + vel * (a + aabs) / 2.0
                            + (127.0 - vel) * (aabs - a) / 2.0
                    };
                    let vol_mult = (vol_vel / 127.0).powi(2);
                    let vol_db_add =
                        (key as f32 - region.amp_keycenter as f32) * region.amp_keytrack;
                    let vol_db = (region.volume as f32 + vol_db_add).clamp(-96.0, 12.0);
                    let volume = vol_mult * db_to_amp(vol_db);

                    let sample_rate = samples[&params].1;

                    let loop_params = LoopParams {
                        mode: if region.loop_start == region.loop_end {
                            LoopMode::NoLoop
                        } else {
                            region.loop_mode
                        },
                        offset: convert_sample_index(
                            region.offset,
                            sample_rate,
                            stream_params.sample_rate,
                        ),
                        start: convert_sample_index(
                            region.loop_start,
                            sample_rate,
                            stream_params.sample_rate,
                        ),
                        end: convert_sample_index(
                            region.loop_end,
                            sample_rate,
                            stream_params.sample_rate,
                        ),
                        stop: None,
                    };

                    let mut region_samples = samples[&params].0.clone();
                    if stream_params.channels == ChannelCount::Stereo && region_samples.len() == 1 {
                        region_samples =
                            Arc::new([region_samples[0].clone(), region_samples[0].clone()]);
                    }

                    let spawner_params = SampleVoiceSpawnerParams {
                        pan,
                        volume,
                        envelope: envelope_params,
                        speed_mult,
                        cutoff,
                        resonance: db_to_amp(region.resonance) * Q_BUTTERWORTH_F32,
                        filter_type: region.filter_type,
                        interpolator: options.interpolator,
                        loop_params,
                        sample: region_samples,
                        exclusive_class: None,
                    };

                    spawner_params_list[key as u8 as usize]
                        .entries
                        .push(KeySpawnerParams {
                            vel,
                            params: spawner_params,
                        });
                }
            }
        }
        finalize_spawner_table(&mut spawner_params_list);

        Ok(SampleSoundfont {
            instruments: vec![SoundfontInstrument {
                bank: options.bank.unwrap_or(0),
                preset: options.preset.unwrap_or(0),
                spawner_params_list,
            }],
            stream_params,
        })
    }

    /// Loads a new SF2 soundfont
    ///
    /// Parameters:
    /// - `path`: The path of the SF2 soundfont to be loaded.
    /// - `stream_params`: Parameters of the output audio. See the `AudioStreamParams`
    ///   documentation for the available options.
    /// - `options`: The soundfont configuration. See the `SoundfontInitOptions`
    ///   documentation for the available options.
    pub fn new_sf2(
        sf2_path: impl Into<PathBuf>,
        stream_params: AudioStreamParams,
        options: SoundfontInitOptions,
    ) -> Result<Self, Sf2ParseError> {
        let presets = crate::profiling::tracy_zone!("sf2_parse", {
            xsynth_soundfonts::sf2::load_soundfont(sf2_path.into(), stream_params.sample_rate)?
        });

        // 预设之间彼此独立：并行构建，`collect` 保持原有预设顺序。
        // 单个预设内部仍按「region 顺序 → key → vel」展开，因此同一 key/vel 下的
        // spawner 顺序与串行构建完全一致（输出逐位等价）。
        let instruments: Vec<SoundfontInstrument> = crate::profiling::tracy_zone!("sf2_build", {
            presets
                .into_par_iter()
                .filter(|preset| {
                    let bank_ok = match options.bank {
                        Some(bank) => bank == preset.bank as u8,
                        None => true,
                    };
                    let preset_ok = match options.preset {
                        Some(presetn) => presetn == preset.preset as u8,
                        None => true,
                    };
                    bank_ok && preset_ok
                })
                .map(|preset| {
                    // 每个 key 一条参数表；先按 region 的力度跨度统计精确容量，
                    // 既避免 128×128 稀疏表的逐槽分配，也避免 Vec 扩容/容量翻倍。
                    let mut key_counts = [0u32; 128];
                    for region in &preset.regions {
                        let (vs, ve) = (*region.velrange.start(), *region.velrange.end());
                        if vs <= ve {
                            let vspan = ve as u32 - vs as u32 + 1;
                            for key in region.keyrange.clone() {
                                key_counts[key as usize] =
                                    key_counts[key as usize].saturating_add(vspan);
                            }
                        }
                    }
                    let mut spawner_params_list = new_spawner_table_with_capacity(&key_counts);
                    let mut unique_envelope_params: HashMap<EnvelopeKey, Arc<EnvelopeParameters>> =
                        HashMap::new();
                    let mut envelope_for = |note: &Sf2NoteParams| -> Arc<EnvelopeParameters> {
                        let envelope = envelope_descriptor_from_region_params(&note.ampeg_envelope);
                        match unique_envelope_params.entry(EnvelopeKey::new(&envelope)) {
                            std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
                            std::collections::hash_map::Entry::Vacant(e) => {
                                let params = Arc::new(envelope.to_envelope_params(
                                    stream_params.sample_rate,
                                    options.vol_envelope_options,
                                ));
                                e.insert(params.clone());
                                params
                            }
                        }
                    };

                    for region in preset.regions {
                        if region.note_params_key_dependent() {
                            // 键号调制 / keynum→包络：逐个 key 求参数。
                            for key in region.keyrange.clone() {
                                for vel in region.velrange.clone() {
                                    let note = region.note_params(key, vel);
                                    let envelope = envelope_for(&note);
                                    let params = build_spawner_params(
                                        &region,
                                        key,
                                        &note,
                                        envelope,
                                        stream_params,
                                        options,
                                    );
                                    spawner_params_list[key as usize]
                                        .entries
                                        .push(KeySpawnerParams { vel, params });
                                }
                            }
                        } else {
                            // 参数与 key 无关：按 vel 只算一次，key 维度只影响 speed_mult。
                            // 同一 key 下的写入顺序仍按 vel 升序，稳定排序后与逐 key 展开一致。
                            let base_key = *region.keyrange.start();
                            for vel in region.velrange.clone() {
                                let note = region.note_params(base_key, vel);
                                let envelope = envelope_for(&note);
                                for key in region.keyrange.clone() {
                                    let params = build_spawner_params(
                                        &region,
                                        key,
                                        &note,
                                        envelope.clone(),
                                        stream_params,
                                        options,
                                    );
                                    spawner_params_list[key as usize]
                                        .entries
                                        .push(KeySpawnerParams { vel, params });
                                }
                            }
                        }
                    }
                    finalize_spawner_table(&mut spawner_params_list);

                    SoundfontInstrument {
                        bank: preset.bank as u8,
                        preset: preset.preset as u8,
                        spawner_params_list,
                    }
                })
                .collect()
        });

        Ok(SampleSoundfont {
            instruments,
            stream_params,
        })
    }
}

impl std::fmt::Debug for SampleSoundfont {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "SampleSoundfont")
    }
}

impl SoundfontBase for SampleSoundfont {
    fn stream_params(&self) -> &'_ AudioStreamParams {
        &self.stream_params
    }

    fn get_attack_voice_spawners_at(
        &self,
        bank: u8,
        preset: u8,
        key: u8,
        vel: u8,
    ) -> Vec<Box<dyn VoiceSpawner>> {
        use simdeez::*; // nuts

        use simdeez::prelude::*;

        simd_runtime_generate!(
            fn get(
                key: u8,
                vel: u8,
                sf: &SoundfontInstrument,
                stream_params: &AudioStreamParams,
            ) -> Vec<Box<dyn VoiceSpawner>> {
                // 力度前缀索引：O(1) 定位该力度对应的条目范围。
                let table = &sf.spawner_params_list[key as usize];
                let start = table.vel_index[vel as usize] as usize;
                let end = table.vel_index[vel as usize + 1] as usize;
                let mut vec = Vec::<Box<dyn VoiceSpawner>>::with_capacity(end - start);
                for entry in &table.entries[start..end] {
                    let spawner = &entry.params;
                    match stream_params.channels {
                        ChannelCount::Stereo => vec.push(Box::new(
                            StereoSampledVoiceSpawner::<S>::new(spawner, vel, *stream_params),
                        )),
                        ChannelCount::Mono => vec.push(Box::new(
                            MonoSampledVoiceSpawner::<S>::new(spawner, vel, *stream_params),
                        )),
                    }
                }
                vec
            }
        );

        let Some(instrument) = self
            .instruments
            .iter()
            .find(|i| i.bank == bank && i.preset == preset)
        else {
            return Vec::new();
        };

        get(key, vel, instrument, self.stream_params())
    }

    fn get_release_voice_spawners_at(
        &self,
        _bank: u8,
        _preset: u8,
        _key: u8,
        _vel: u8,
    ) -> Vec<Box<dyn VoiceSpawner>> {
        vec![]
    }
}
