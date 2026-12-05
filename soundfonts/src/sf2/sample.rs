use super::{Sf2ParseError, Sf2SampleLinkType};
use crate::resample::resample_vec;
use rayon::prelude::*;
use soundfont::raw::{SampleChunk, SampleData, SampleHeader};
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    sync::Arc,
};

#[derive(Clone, Debug)]
pub struct Sf2Sample {
    pub data: Arc<[f32]>,
    pub link_type: Sf2SampleLinkType,
    pub linked_sample: Option<u16>,
    pub original_length: u32,
    pub loop_start: u32,
    pub loop_end: u32,
    pub sample_rate: u32,
    pub origpitch: u8,
    pub pitchadj: i8,
}

impl Sf2Sample {
    fn read_chunk(file: &mut File, chunk: SampleChunk) -> io::Result<Vec<u8>> {
        let mut buff = vec![0; chunk.len as usize];

        file.seek(SeekFrom::Start(chunk.offset))?;
        file.read_exact(&mut buff)?;

        Ok(buff)
    }

    pub fn parse_sf2_samples(
        file: &mut File,
        headers: Vec<SampleHeader>,
        data: SampleData,
        sample_rate: u32,
    ) -> Result<Vec<Self>, Sf2ParseError> {
        let smpl = crate::tracy_zone!("sf2_read_smpl", {
            if let Some(chunk) = data.smpl {
                Self::read_chunk(file, chunk).map_err(|_| {
                    Sf2ParseError::FailedToParseFile("Error reading sample contents".to_string())
                })?
            } else {
                return Err(Sf2ParseError::FailedToParseFile(
                    "Soundfont does not contain samples".to_string(),
                ));
            }
        });

        let extra = if let Some(sm24) = data.sm24 {
            let extra = crate::tracy_zone!("sf2_read_sm24", {
                Self::read_chunk(file, sm24).map_err(|_| {
                    Sf2ParseError::FailedToParseFile(
                        "Error reading extra sample contents".to_string(),
                    )
                })?
            });

            let smpllen = smpl.len() / 2;
            let extralen = extra.len() - (smpllen % 2);
            if smpllen != extralen {
                return Err(Sf2ParseError::FailedToParseFile(
                    "Invalid sample length".to_string(),
                ));
            }
            Some(extra)
        } else {
            None
        };

        // 直接按 sample header 的范围转换，避免「整池 f32 + 再逐 header 拷贝」：
        // - 不再生成 2× 采样内存（整池 + 切片），峰值内存减半；
        // - 转换随 header 并行（此前整池转换是串行瓶颈）；
        // - 16/24-bit 的换算公式与逐位结果保持不变。
        let out: Vec<Sf2Sample> = crate::tracy_zone!("sf2_convert_samples", {
            headers
                .into_par_iter()
                .map(|h| {
                    let start = h.start;
                    let end = h.end;
                    let len = end
                        .checked_sub(start)
                        .expect("invalid sample header bounds")
                        as usize;
                    let mut sample = Vec::<f32>::with_capacity(len);
                    crate::tracy_zone!("sf2_pcm_convert", {
                        if let Some(extra) = &extra {
                            // SF2 is 24-bit: 低 8 位在 sm24，高 16 位在 smpl。
                            for i in start as usize..end as usize {
                                let n0 = extra[i];
                                let n1 = smpl[i * 2];
                                let n2 = smpl[i * 2 + 1];
                                let sign = if (n2 & 0x80) != 0 { 0xFF } else { 0x00 };
                                let raw = i32::from_le_bytes([n0, n1, n2, sign]);
                                sample.push(raw as f32 / 8_388_607.0);
                            }
                        } else {
                            // SF2 is 16-bit
                            let bytes = &smpl[start as usize * 2..end as usize * 2];
                            for i in bytes.chunks_exact(2) {
                                let raw = i16::from_le_bytes([i[0], i[1]]);
                                sample.push(raw as f32 / i16::MAX as f32);
                            }
                        }
                    });
                    let data = if h.sample_rate != sample_rate && !sample.is_empty() {
                        crate::tracy_zone!("sf2_resample", {
                            resample_vec(sample, h.sample_rate as f32, sample_rate as f32)
                        })
                    } else {
                        sample.into()
                    };

                    Sf2Sample {
                        data,
                        link_type: h.sample_type.into(),
                        linked_sample: match h.sample_type.into() {
                            Sf2SampleLinkType::Mono => None,
                            _ => Some(h.sample_link),
                        },
                        original_length: end - start,
                        loop_start: h.loop_start - start,
                        loop_end: h.loop_end - start,
                        sample_rate: h.sample_rate,
                        origpitch: h.origpitch,
                        pitchadj: h.pitchadj,
                    }
                })
                .collect()
        });

        Ok(out)
    }
}
