//! JSON adapters for the multimodal payloads rank 0 replicates to the TP workers. A worker
//! rebuilds the sequence from the replicated request, so an image that does not survive the round
//! trip changes the prompt length on part of the ranks and stalls the collectives.

use std::io::Cursor;

use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use image::{DynamicImage, ImageFormat};
use mistralrs_audio::AudioInput;
use serde::{de::Error as _, Deserialize, Deserializer, Serialize, Serializer};

use crate::VideoInput;

#[derive(Serialize, Deserialize)]
#[serde(tag = "enc", rename_all = "lowercase")]
enum EncodedImage {
    Png {
        data: String,
    },
    /// HDR and EXR inputs decode to f32 buffers, which PNG cannot represent.
    F32 {
        w: u32,
        h: u32,
        channels: usize,
        data: String,
    },
}

fn f32_bytes(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
}

fn bytes_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn encode_image(img: &DynamicImage) -> EncodedImage {
    if let DynamicImage::ImageRgb32F(buf) = img {
        return EncodedImage::F32 {
            w: img.width(),
            h: img.height(),
            channels: 3,
            data: BASE64.encode(f32_bytes(buf.as_raw())),
        };
    }
    if let DynamicImage::ImageRgba32F(buf) = img {
        return EncodedImage::F32 {
            w: img.width(),
            h: img.height(),
            channels: 4,
            data: BASE64.encode(f32_bytes(buf.as_raw())),
        };
    }
    let mut buf = Vec::new();
    img.write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)
        .expect("PNG encodes every 8- and 16-bit DynamicImage variant");
    EncodedImage::Png {
        data: BASE64.encode(&buf),
    }
}

fn decode_image(img: EncodedImage) -> Result<DynamicImage, String> {
    match img {
        EncodedImage::Png { data } => {
            let bytes = BASE64
                .decode(&data)
                .map_err(|e| format!("base64 image: {e}"))?;
            image::load_from_memory(&bytes).map_err(|e| format!("png image: {e}"))
        }
        EncodedImage::F32 {
            w,
            h,
            channels,
            data,
        } => {
            let bytes = BASE64
                .decode(&data)
                .map_err(|e| format!("base64 image: {e}"))?;
            match channels {
                3 => image::ImageBuffer::from_raw(w, h, bytes_f32(&bytes))
                    .map(DynamicImage::ImageRgb32F)
                    .ok_or_else(|| format!("f32 image {w}x{h}x3 does not match the payload")),
                4 => image::ImageBuffer::from_raw(w, h, bytes_f32(&bytes))
                    .map(DynamicImage::ImageRgba32F)
                    .ok_or_else(|| format!("f32 image {w}x{h}x4 does not match the payload")),
                other => Err(format!("unsupported f32 image channel count: {other}")),
            }
        }
    }
}

#[derive(Serialize, Deserialize)]
struct EncodedAudio {
    samples: String,
    sample_rate: u32,
    channels: u16,
}

#[derive(Serialize, Deserialize)]
struct EncodedVideo {
    frames: Vec<EncodedImage>,
    fps: f64,
    total_num_frames: usize,
    sampled_indices: Vec<usize>,
}

pub(crate) mod images {
    use super::*;

    pub(crate) fn serialize<S: Serializer>(
        images: &[DynamicImage],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        images
            .iter()
            .map(encode_image)
            .collect::<Vec<_>>()
            .serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<DynamicImage>, D::Error> {
        Vec::<EncodedImage>::deserialize(deserializer)?
            .into_iter()
            .map(|image| decode_image(image).map_err(D::Error::custom))
            .collect()
    }
}

pub(crate) mod audios {
    use super::*;

    pub(crate) fn serialize<S: Serializer>(
        audios: &[AudioInput],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        audios
            .iter()
            .map(|audio| EncodedAudio {
                samples: BASE64.encode(f32_bytes(&audio.samples)),
                sample_rate: audio.sample_rate,
                channels: audio.channels,
            })
            .collect::<Vec<_>>()
            .serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<AudioInput>, D::Error> {
        Vec::<EncodedAudio>::deserialize(deserializer)?
            .into_iter()
            .map(|audio| {
                let bytes = BASE64
                    .decode(&audio.samples)
                    .map_err(|e| D::Error::custom(format!("base64 audio: {e}")))?;
                Ok(AudioInput {
                    samples: bytes_f32(&bytes),
                    sample_rate: audio.sample_rate,
                    channels: audio.channels,
                })
            })
            .collect()
    }
}

pub(crate) mod videos {
    use super::*;

    pub(crate) fn serialize<S: Serializer>(
        videos: &[VideoInput],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        videos
            .iter()
            .map(|video| EncodedVideo {
                frames: video.frames.iter().map(encode_image).collect(),
                fps: video.fps,
                total_num_frames: video.total_num_frames,
                sampled_indices: video.sampled_indices.clone(),
            })
            .collect::<Vec<_>>()
            .serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<VideoInput>, D::Error> {
        Vec::<EncodedVideo>::deserialize(deserializer)?
            .into_iter()
            .map(|video| {
                Ok(VideoInput {
                    frames: video
                        .frames
                        .into_iter()
                        .map(|frame| decode_image(frame).map_err(D::Error::custom))
                        .collect::<Result<_, _>>()?,
                    fps: video.fps,
                    total_num_frames: video.total_num_frames,
                    sampled_indices: video.sampled_indices,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RequestMessage;

    fn rgb8() -> DynamicImage {
        DynamicImage::ImageRgb8(image::ImageBuffer::from_fn(4, 3, |x, y| {
            image::Rgb([x as u8 * 60, y as u8 * 80, 7])
        }))
    }

    fn rgba8() -> DynamicImage {
        DynamicImage::ImageRgba8(image::ImageBuffer::from_fn(2, 2, |x, y| {
            image::Rgba([x as u8 * 30, y as u8 * 40, 200, 255 - x as u8])
        }))
    }

    fn rgb8_u16() -> DynamicImage {
        DynamicImage::ImageRgb16(image::ImageBuffer::from_fn(3, 2, |x, y| {
            image::Rgb([x as u16 * 3000 + 1, y as u16 * 5000 + 2, 65535])
        }))
    }

    fn rgb32f() -> DynamicImage {
        DynamicImage::ImageRgb32F(image::ImageBuffer::from_fn(2, 2, |x, y| {
            image::Rgb([x as f32 * 0.25, -(y as f32), 1e-8])
        }))
    }

    #[test]
    fn multimodal_payload_survives_the_worker_round_trip() {
        let audio = AudioInput {
            samples: vec![0.0, 0.25, -0.5, 1.0],
            sample_rate: 16_000,
            channels: 2,
        };
        let video = VideoInput {
            frames: vec![rgb8(), rgba8()],
            fps: 23.976,
            total_num_frames: 100,
            sampled_indices: vec![0, 42],
        };
        let message = RequestMessage::MultimodalChat {
            images: vec![rgb8(), rgba8(), rgb8_u16(), rgb32f()],
            audios: vec![audio.clone()],
            videos: vec![video.clone()],
            messages: Vec::new(),
            enable_thinking: None,
            reasoning_effort: None,
        };

        let json = serde_json::to_string(&message).unwrap();
        let RequestMessage::MultimodalChat {
            images,
            audios,
            videos,
            ..
        } = serde_json::from_str(&json).unwrap()
        else {
            panic!("expected a multimodal request");
        };

        assert_eq!(images.len(), 4);
        assert_eq!(images[0].to_rgb8().into_raw(), rgb8().to_rgb8().into_raw());
        assert_eq!(
            images[1].to_rgba8().into_raw(),
            rgba8().to_rgba8().into_raw()
        );
        assert_eq!(
            images[2].as_rgb16().unwrap().as_raw(),
            rgb8_u16().as_rgb16().unwrap().as_raw()
        );
        assert_eq!(
            images[3].as_rgb32f().unwrap().as_raw(),
            rgb32f().as_rgb32f().unwrap().as_raw()
        );

        assert_eq!(audios, vec![audio]);

        assert_eq!(videos.len(), 1);
        assert_eq!(videos[0].fps, video.fps);
        assert_eq!(videos[0].total_num_frames, video.total_num_frames);
        assert_eq!(videos[0].sampled_indices, video.sampled_indices);
        assert_eq!(
            videos[0].frames[0].to_rgb8().into_raw(),
            rgb8().to_rgb8().into_raw()
        );
        assert_eq!(
            videos[0].frames[1].to_rgba8().into_raw(),
            rgba8().to_rgba8().into_raw()
        );
    }
}
