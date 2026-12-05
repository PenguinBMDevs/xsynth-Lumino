use super::{Sf2ParseError, Sf2SampleLinkType};
use crate::resample::resample_vec;
use rayon::prelude::*;
use soundfont::raw::{SampleChunk, SampleData, SampleHeader};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    sync::Arc,
};

/// 每批同时解码的 header 数。限制源样本与重采样输出的瞬时驻留：
/// 4 份最大样本的源/目标缓冲，而不是整个 `smpl` chunk。
const DECODE_BATCH: usize = 16;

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
    /// 从文件的指定 chunk 区间读取原始字节。
    ///
    /// 只读取当前 header 需要的区间，不再把整个 `smpl`/`sm24` chunk
    /// 读进内存（REF-LGS-020）。`byte_offset` 相对 chunk 内容起点。
    fn read_range(
        file: &mut File,
        chunk: SampleChunk,
        byte_offset: u64,
        len: usize,
    ) -> Result<Vec<u8>, Sf2ParseError> {
        let end = byte_offset
            .checked_add(len as u64)
            .ok_or_else(|| Sf2ParseError::FailedToParseFile("sample range overflow".into()))?;
        if end > u64::from(chunk.len) {
            return Err(Sf2ParseError::FailedToParseFile(format!(
                "sample range out of bounds: offset={byte_offset}, len={len}, chunk_len={}",
                chunk.len
            )));
        }
        let file_offset = chunk
            .offset
            .checked_add(byte_offset)
            .ok_or_else(|| Sf2ParseError::FailedToParseFile("file offset overflow".into()))?;

        let mut buf = vec![0u8; len];
        file.seek(SeekFrom::Start(file_offset))
            .and_then(|_| file.read_exact(&mut buf))
            .map_err(|e| {
                Sf2ParseError::FailedToParseFile(format!("Error reading sample contents: {e}"))
            })?;
        Ok(buf)
    }

    /// 16-bit PCM（SF2 `smpl`）→ f32，保持与旧实现相同的归一化公式。
    fn decode_i16_le(bytes: &[u8]) -> Result<Vec<f32>, Sf2ParseError> {
        if !bytes.len().is_multiple_of(2) {
            return Err(Sf2ParseError::FailedToParseFile(format!(
                "16-bit sample byte length is odd: {}",
                bytes.len()
            )));
        }
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes(*b) as f32 / i16::MAX as f32)
            .collect())
    }

    /// 24-bit PCM（`smpl` 高 16 位 + `sm24` 低 8 位）→ f32。
    ///
    /// `sm24` 长度校验与旧实现一致：`sm24.len == frames + (frames % 2)`，
    /// 其中 `frames = smpl.len / 2`。多出的一个字节按规范忽略。
    fn decode_i24_le(smpl: &[u8], sm24: &[u8]) -> Result<Vec<f32>, Sf2ParseError> {
        if !smpl.len().is_multiple_of(2) {
            return Err(Sf2ParseError::FailedToParseFile(format!(
                "24-bit sample byte length is odd: {}",
                smpl.len()
            )));
        }
        let frames = smpl.len() / 2;
        let expected = frames + (frames % 2);
        if sm24.len() != expected {
            return Err(Sf2ParseError::FailedToParseFile(format!(
                "Invalid sample length: smpl frames={frames}, sm24 bytes={}",
                sm24.len()
            )));
        }

        let mut out = Vec::with_capacity(frames);
        for i in 0..frames {
            let n0 = sm24[i];
            let n1 = smpl[i * 2];
            let n2 = smpl[i * 2 + 1];
            let sign = if (n2 & 0x80) != 0 { 0xFF } else { 0x00 };
            let sample = i32::from_le_bytes([n0, n1, n2, sign]);
            out.push(sample as f32 / 8_388_607.0);
        }
        Ok(out)
    }

    /// 解码一个 header 对应的采样区间。
    fn decode_sample(
        file: &mut File,
        header: &SampleHeader,
        smpl: SampleChunk,
        sm24: Option<SampleChunk>,
    ) -> Result<Vec<f32>, Sf2ParseError> {
        if header.end < header.start {
            return Err(Sf2ParseError::FailedToParseFile(format!(
                "invalid sample range: start={}, end={}",
                header.start, header.end
            )));
        }
        let frames = (header.end - header.start) as usize;
        let byte_len = frames.checked_mul(2).ok_or_else(|| {
            Sf2ParseError::FailedToParseFile("sample byte length overflow".into())
        })?;
        let byte_offset = u64::from(header.start).checked_mul(2).ok_or_else(|| {
            Sf2ParseError::FailedToParseFile("sample byte offset overflow".into())
        })?;

        let smpl_bytes = Self::read_range(file, smpl, byte_offset, byte_len)?;
        if let Some(sm24_chunk) = sm24 {
            let sm24_bytes = Self::read_range(file, sm24_chunk, u64::from(header.start), frames)?;
            Self::decode_i24_le(&smpl_bytes, &sm24_bytes)
        } else {
            Self::decode_i16_le(&smpl_bytes)
        }
    }

    /// 流式解析 SF2 采样（REF-LGS-020）。
    ///
    /// 旧实现先把整个 `smpl` chunk 读成 `Vec<u8>`，再整块解码成
    /// `Vec<f32>`，最后按 header 切片复制；3.4 GB 音源加载峰值约 17 GiB。
    /// 新实现按 header 直接读取并解码，只保留最终 `Arc<[f32]>`，峰值约为
    /// 「最终采样数据 + 一个批次的源/目标缓冲」。
    pub fn parse_sf2_samples(
        file: &mut File,
        headers: Vec<SampleHeader>,
        data: SampleData,
        sample_rate: u32,
    ) -> Result<Vec<Self>, Sf2ParseError> {
        let smpl = data.smpl.ok_or_else(|| {
            Sf2ParseError::FailedToParseFile("Soundfont does not contain samples".to_string())
        })?;
        if !smpl.len.is_multiple_of(2) {
            return Err(Sf2ParseError::FailedToParseFile(format!(
                "sample chunk length is odd: {}",
                smpl.len
            )));
        }

        if let Some(sm24) = data.sm24 {
            let frames = u64::from(smpl.len) / 2;
            let expected = frames + (frames % 2);
            if u64::from(sm24.len) != expected {
                return Err(Sf2ParseError::FailedToParseFile(format!(
                    "Invalid sample length: smpl frames={frames}, sm24 bytes={}",
                    sm24.len
                )));
            }
        }

        // 按 start 排序后顺序读取，避免 3169 个 header 在 3.4 GB 文件里乱跳。
        let mut order: Vec<usize> = (0..headers.len()).collect();
        order.sort_unstable_by_key(|&idx| headers[idx].start);

        let mut decoded: Vec<Option<Arc<[f32]>>> = vec![None; headers.len()];

        for chunk in order.chunks(DECODE_BATCH) {
            let mut source: Vec<(usize, Vec<f32>)> = Vec::with_capacity(chunk.len());
            for &idx in chunk {
                let sample = Self::decode_sample(file, &headers[idx], smpl, data.sm24)?;
                source.push((idx, sample));
            }

            // 重采样是 CPU 热点：只在这一小批内并行，保证驻留上界可预测。
            let resampled: Vec<(usize, Arc<[f32]>)> = source
                .into_par_iter()
                .map(|(idx, sample)| {
                    let header = &headers[idx];
                    let data = if header.sample_rate != sample_rate && !sample.is_empty() {
                        resample_vec(sample, header.sample_rate as f32, sample_rate as f32)
                    } else {
                        sample.into()
                    };
                    (idx, data)
                })
                .collect();

            for (idx, data) in resampled {
                decoded[idx] = Some(data);
            }
        }

        Ok(headers
            .into_iter()
            .zip(decoded)
            .map(|(h, data)| Sf2Sample {
                data: data.unwrap_or_else(|| Arc::from(Vec::<f32>::new())),
                link_type: h.sample_type.into(),
                linked_sample: match h.sample_type.into() {
                    Sf2SampleLinkType::Mono => None,
                    _ => Some(h.sample_link),
                },
                original_length: h.end - h.start,
                loop_start: h.loop_start.saturating_sub(h.start),
                loop_end: h.loop_end.saturating_sub(h.start),
                sample_rate: h.sample_rate,
                origpitch: h.origpitch,
                pitchadj: h.pitchadj,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::Sf2Sample;

    #[test]
    fn decode_i16_scales_to_reference() {
        let bytes = [0x00, 0x00, 0xFF, 0x7F, 0x00, 0x80];
        let out = Sf2Sample::decode_i16_le(&bytes).expect("decode 16-bit samples");
        assert!((out[0] - 0.0).abs() < f32::EPSILON);
        assert!((out[1] - 1.0).abs() < f32::EPSILON);
        assert!((out[2] - (-32_768.0 / 32_767.0)).abs() < 1e-6);
    }

    #[test]
    fn decode_i16_rejects_odd_length() {
        let err = Sf2Sample::decode_i16_le(&[0x00]).expect_err("odd length must fail");
        assert!(matches!(err, super::Sf2ParseError::FailedToParseFile(_)));
    }

    #[test]
    fn decode_i24_combines_low_and_high_bytes() {
        // 0x400000 / 8388607 ≈ 0.5；0xC00000 按 24-bit 有符号解释 ≈ -0.5。
        let smpl = [0x00, 0x40, 0x00, 0xC0];
        let sm24 = [0x00, 0x00];
        let out = Sf2Sample::decode_i24_le(&smpl, &sm24).expect("decode 24-bit samples");
        assert!((out[0] - 0.5).abs() < 1e-6);
        assert!((out[1] + 0.5).abs() < 1e-6);
    }

    #[test]
    fn decode_i24_rejects_invalid_sm24_length() {
        let smpl = [0x00, 0x40, 0x00, 0xC0];
        let sm24 = [0x00];
        let err =
            Sf2Sample::decode_i24_le(&smpl, &sm24).expect_err("invalid sm24 length must fail");
        assert!(matches!(err, super::Sf2ParseError::FailedToParseFile(_)));
    }
}
