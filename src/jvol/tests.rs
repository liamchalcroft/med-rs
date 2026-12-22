use super::*;
use crate::nifti::header::Affine;
use crate::nifti::{NiftiElement, NiftiExtension};
use ndarray::{s, ArrayD, IxDyn, ShapeBuilder};
use tempfile::TempDir;

const AFFINE: Affine = [
    [-0.9, 0.1, 0.0, 90.0],
    [0.0, 1.1, 0.0, -126.0],
    [0.0, 0.0, 2.5, -72.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn image<T: NiftiElement>(shape: &[usize], f: impl Fn(usize) -> T) -> NiftiImage {
    let n: usize = shape.iter().product();
    let arr = ArrayD::from_shape_vec(IxDyn(shape).f(), (0..n).map(f).collect()).unwrap();
    NiftiImage::from_array(arr, AFFINE).unwrap()
}

fn raw_bytes(img: &NiftiImage) -> Vec<u8> {
    img.data_bytes_le().unwrap().into_owned()
}

fn small_chunks() -> JvolOptions {
    JvolOptions::lossless().with_chunk_shape([8, 7, 5]).unwrap()
}

#[test]
fn lossless_is_bit_exact_for_every_dtype() {
    let dir = TempDir::new().unwrap();
    let shape = [19, 13, 11, 2];
    let cases = vec![
        image(&shape, |i| (i % 256) as u8),
        image(&shape, |i| (i % 256) as i8),
        image(&shape, |i| (i * 7) as u16),
        image(&shape, |i| (i as i16).wrapping_mul(31)),
        image(&shape, |i| u32::MAX - i as u32),
        image(&shape, |i| i32::MIN + i as i32),
        image(&shape, |i| u64::MAX - (i as u64) * 3),
        image(&shape, |i| {
            if i % 2 == 0 {
                i64::MIN + i as i64
            } else {
                (1i64 << 60) + 7
            }
        }),
        image(&shape, |i| half::f16::from_f32(i as f32 * 0.1)),
        image(&shape, |i| half::bf16::from_f32(i as f32 * -0.3)),
        image(&shape, |i| match i % 5 {
            0 => f32::NAN,
            1 => -0.0,
            2 => f32::INFINITY,
            _ => i as f32 * 1.000_001,
        }),
        image(&shape, |i| {
            f64::from_bits(0x7FF8_0000_0000_0001 + i as u64 % 3)
        }),
    ];
    for (k, img) in cases.into_iter().enumerate() {
        let path = dir.path().join(format!("{k}.jvol"));
        save(&img, &path, &small_chunks()).unwrap();
        let back = load(&path).unwrap();
        assert_eq!(back.dtype(), img.dtype(), "case {k}");
        assert_eq!(back.shape(), img.shape(), "case {k}");
        assert_eq!(raw_bytes(&back), raw_bytes(&img), "case {k}");
    }
}

#[test]
fn header_metadata_and_scaling_survive() {
    let dir = TempDir::new().unwrap();
    let mut img = image(&[10, 9, 8], |i| (i % 4000) as u16);
    {
        let mut h = img.header_mut();
        h.scl_slope = 1.0;
        h.scl_inter = -1024.0;
        h.descrip = "ct scan".into();
        h.intent_code = 1002;
        h.sform_code = 4;
        h.qform_code = 2;
        h.pixdim[4] = 2.5;
        h.extensions.push(NiftiExtension::new(6, b"hello".to_vec()));
    }
    let path = dir.path().join("meta.jvol");
    save(&img, &path, &JvolOptions::default()).unwrap();
    let back = crate::load(&path).unwrap();
    let (a, b) = (back.header(), img.header());
    assert_eq!((a.scl_slope, a.scl_inter), (1.0, -1024.0));
    assert_eq!(a.descrip, b.descrip);
    assert_eq!(a.intent_code, 1002);
    assert_eq!((a.sform_code, a.qform_code), (4, 2));
    assert_eq!(a.pixdim[4], 2.5);
    assert_eq!(&a.extensions[0].data[..5], b"hello");
    assert_eq!(back.affine(), img.affine());
    assert_eq!(back.to_f32().unwrap(), img.to_f32().unwrap());
}

#[test]
fn regions_decode_only_what_they_need_and_match_crops() {
    let dir = TempDir::new().unwrap();
    let img = image(&[23, 17, 12, 2], |i| i as i32);
    let path = dir.path().join("crop.jvol");
    save(&img, &path, &small_chunks()).unwrap();
    let reader = Reader::open(&path).unwrap();
    let full = img.as_array::<i32>().unwrap().clone();
    for (offset, shape) in [
        ([0, 0, 0], [23, 17, 12]),
        ([3, 5, 2], [9, 8, 7]),
        ([22, 16, 11], [1, 1, 1]),
    ] {
        let r = reader.region(offset, shape).unwrap();
        let expected = full
            .slice(s![
                offset[0]..offset[0] + shape[0],
                offset[1]..offset[1] + shape[1],
                offset[2]..offset[2] + shape[2],
                ..
            ])
            .to_owned()
            .into_dyn();
        assert_eq!(r.to_scaled::<i32>().unwrap(), expected);
        assert_eq!(
            r.affine(),
            crate::transforms::crop(&img, offset, shape)
                .unwrap()
                .affine()
        );
    }
    assert!(reader.region([20, 0, 0], [5, 1, 1]).is_err());
    let via_nifti = crate::nifti::load_cropped(&path, [3, 5, 2], [9, 8, 7]).unwrap();
    assert_eq!(via_nifti.shape(), &[9, 8, 7, 2]);
}

#[test]
fn lossy_is_accurate_bounded_and_keeps_background() {
    let dir = TempDir::new().unwrap();
    let shape = [70, 66, 40];
    let img = image(&shape, |i| {
        let (x, y, z) = (i % 70, (i / 70) % 66, i / (70 * 66));
        if x < 10 || y < 5 {
            0.0f32
        } else {
            500.0 + 200.0 * ((x as f32) * 0.2).sin() * ((y as f32) * 0.15).cos() + z as f32
        }
    });
    let path = dir.path().join("lossy.jvol");
    save(&img, &path, &JvolOptions::lossy(80).unwrap()).unwrap();
    let raw_size = img.len() * 4;
    let file_size = std::fs::metadata(&path).unwrap().len() as usize;
    assert!(file_size * 10 < raw_size, "{file_size} vs {raw_size}");
    let back = load(&path).unwrap();
    assert_eq!(back.dtype(), DataType::Float32);
    let (a, b) = (img.to_f32().unwrap(), back.to_f32().unwrap());
    let range = 900.0f32;
    let mut max_err = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        if *x == 0.0 {
            assert_eq!(*y, 0.0);
        }
        assert!((0.0..=740.0).contains(y));
        max_err = max_err.max((x - y).abs());
    }
    assert!(max_err < 0.05 * range, "{max_err}");
}

#[test]
fn lossy_scaled_integers_decode_in_physical_units() {
    let dir = TempDir::new().unwrap();
    let mut ct = image(&[40, 40, 20], |i| (i % 2000) as i16);
    ct.header_mut().scl_inter = -1024.0;
    let path = dir.path().join("ct.jvol");
    save(&ct, &path, &JvolOptions::lossy(100).unwrap()).unwrap();
    let back = load(&path).unwrap();
    assert_eq!(back.header().scl_inter, 0.0);
    let (a, b) = (ct.to_f32().unwrap(), back.to_f32().unwrap());
    let err = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max);
    assert!(err < 40.0, "{err}");
}

#[test]
fn invalid_options_and_values_are_rejected() {
    assert!(JvolOptions::lossy(0).is_err());
    assert!(JvolOptions::lossy(101).is_err());
    assert!(JvolOptions::lossless().with_chunk_shape([0, 8, 8]).is_err());
    assert!(JvolOptions::lossless()
        .with_chunk_shape([1 << 13, 1 << 13, 1])
        .is_err());
    assert!(JvolOptions::lossless().with_level(0).is_err());
    let dir = TempDir::new().unwrap();
    let nan = image(&[4, 4, 4], |i| if i == 5 { f32::NAN } else { 1.0 });
    let err = save(
        &nan,
        dir.path().join("x.jvol"),
        &JvolOptions::lossy(50).unwrap(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("finite"), "{err}");
    assert!(!dir.path().join("x.jvol").exists());
}

#[test]
fn corruption_and_hostile_files_are_detected() {
    let dir = TempDir::new().unwrap();
    let img = image(&[16, 16, 16], |i| (i % 97) as u16);
    let path = dir.path().join("ok.jvol");
    save(&img, &path, &small_chunks()).unwrap();
    let good = std::fs::read(&path).unwrap();
    let bad = dir.path().join("bad.jvol");
    let check = |bytes: &[u8]| {
        std::fs::write(&bad, bytes).unwrap();
        Reader::open(&bad).and_then(|r| r.image()).is_err()
    };
    // Any single-byte change in the preamble, header, or table is caught by the
    // CRC; changes in chunk payloads by the zstd checksums.
    for i in (0..good.len()).step_by(37) {
        let mut b = good.clone();
        b[i] ^= 0x20;
        let decoded = {
            std::fs::write(&bad, &b).unwrap();
            Reader::open(&bad).and_then(|r| r.image())
        };
        if let Ok(decoded) = decoded {
            assert_eq!(
                raw_bytes(&decoded),
                raw_bytes(&img),
                "undetected change at byte {i}"
            );
        }
    }
    assert!(check(&good[..good.len() - 5]));
    assert!(check(&good[..20]));
    assert!(check(b"not a jvol file at all, just text"));
    // A forged chunk shape claiming huge chunks is refused before allocating.
    let mut b = good.clone();
    b[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(check(&b));
}

#[test]
fn files_from_medrs_0_2_and_other_formats_are_named_in_errors() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("old.jvol");
    // medrs 0.2 files are a zstd frame.
    std::fs::write(&path, [0x28, 0xb5, 0x2f, 0xfd, 0, 0, 0, 0]).unwrap();
    let err = crate::nifti::load(&path).unwrap_err().to_string();
    assert!(err.contains("written by medrs 0.2"), "{err}");
    std::fs::write(&path, b"not a volume").unwrap();
    let err = crate::nifti::load(&path).unwrap_err().to_string();
    assert!(err.contains("not a .jvol file"), "{err}");
}

/// Deterministic test volume: zero background, smooth anatomy-like signal,
/// and hash noise.
fn fixture_value(i: usize, shape: [usize; 3]) -> f32 {
    let (x, y, z) = (
        i % shape[0],
        (i / shape[0]) % shape[1],
        i / (shape[0] * shape[1]),
    );
    if x < 4 || y < 3 || z < 2 {
        return 0.0;
    }
    let h = (i as u32).wrapping_mul(2_654_435_761) >> 20;
    300.0
        + 150.0 * ((x as f32) * 0.31).sin() * ((y as f32) * 0.23).cos()
        + 9.0 * z as f32
        + (h % 64) as f32 * 0.5
}

fn bytes_crc(bytes: &[u8]) -> u32 {
    let mut c = libdeflater::Crc::new();
    c.update(bytes);
    c.sum()
}

fn fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

const V1_SHAPE: [usize; 3] = [37, 28, 21];

/// Files written by the version-1 encoder (medrs 0.3.0) must keep decoding to
/// exactly the same voxels. The fixtures were written by that encoder from
/// `fixture_value`: a lossy file at quality 70 and a lossless two-volume
/// `i16` file, both with 16-voxel chunks.
#[test]
fn version_1_files_decode_bit_exactly() {
    for (name, crc) in [
        ("v1_lossy_q70.jvol", V1_LOSSY_CRC),
        ("v1_lossless_i16.jvol", V1_LOSSLESS_CRC),
    ] {
        let reader = Reader::open(fixture(name)).unwrap();
        assert_eq!(reader.format_version(), 1);
        assert_eq!(reader.quality(), None);
        reader.verify().unwrap();
        let img = reader.image().unwrap();
        assert_eq!(bytes_crc(&raw_bytes(&img)), crc, "{name}");
        // A crop is the same voxels as the slice of the whole decode.
        let crop = reader.region([5, 9, 3], [20, 11, 13]).unwrap();
        let whole = crate::transforms::crop(&img, [5, 9, 3], [20, 11, 13]).unwrap();
        assert_eq!(raw_bytes(&crop), raw_bytes(&whole), "{name} crop");
    }
}

const V1_LOSSY_CRC: u32 = 0x2861_dfdb;
const V1_LOSSLESS_CRC: u32 = 0x8b95_addd;

fn fixture_image() -> NiftiImage {
    image(&V1_SHAPE, |i| fixture_value(i, V1_SHAPE))
}

fn psnr(a: &NiftiImage, b: &NiftiImage, range: f32) -> f32 {
    let (a, b) = (a.to_f32().unwrap(), b.to_f32().unwrap());
    let mse = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f32>()
        / a.len() as f32;
    20.0 * (range / mse.sqrt()).log10()
}

/// The version-2 encoding of a fixed image is pinned byte for byte: a change
/// to the transform, quantizer, context model, or range coder changes what
/// existing files decode to and must come with a new format version, not a
/// silent edit. Set `MEDRS_PRINT_V2_CRC=1` to print the values.
#[test]
fn version_2_encoding_is_stable() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("v2.jvol");
    let options = JvolOptions::lossy(70)
        .unwrap()
        .with_chunk_shape([16; 3])
        .unwrap();
    save(&fixture_image(), &path, &options).unwrap();
    let mut file = std::fs::read(&path).unwrap();
    // The encoder version is recorded in the file and changes with releases.
    file[52..55].fill(0);
    file[36..40].fill(0);
    let decoded = bytes_crc(&raw_bytes(&load(&path).unwrap()));
    if std::env::var_os("MEDRS_PRINT_V2_CRC").is_some() {
        eprintln!("file {:#010x} decoded {decoded:#010x}", bytes_crc(&file));
    }
    assert_eq!((bytes_crc(&file), decoded), (V2_FILE_CRC, V2_DECODED_CRC));
}

const V2_FILE_CRC: u32 = 0xcc74_14da;
const V2_DECODED_CRC: u32 = 0x361d_24c1;

#[test]
fn version_2_files_record_how_they_were_written() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("meta.jvol");
    let img = fixture_image();
    let options = JvolOptions::lossy(80)
        .unwrap()
        .with_mask(MaskPolicy::Minimum);
    save(&img, &path, &options).unwrap();
    let reader = Reader::open(&path).unwrap();
    assert_eq!(reader.format_version(), 2);
    assert_eq!(reader.quality(), Some(80));
    assert_eq!(reader.mask_policy(), Some(MaskPolicy::Minimum));
    // AFFINE has voxels of 0.9 x 1.1 x 2.5 mm: z joins one level late.
    assert_eq!(reader.start_levels(), Some([0, 0, 1]));
    let (lo, hi) = reader.intensity_range().unwrap();
    assert!(lo == 0.0 && hi > 500.0 && hi < 700.0, "{lo} {hi}");
    let step = reader.step().unwrap();
    assert!((step / (hi - lo) - 0.8 * 0.0025f32.powf(79.0 / 99.0)).abs() < 1e-6);
    assert!(reader.encoder_version().is_some());
    reader.verify().unwrap();

    let by_step = JvolOptions::lossy_with_step(step)
        .unwrap()
        .with_anisotropy(Anisotropy::StartLevels([0, 255, 2]));
    save(&img, &path, &by_step).unwrap();
    let reader = Reader::open(&path).unwrap();
    assert_eq!(reader.quality(), None);
    assert_eq!(reader.intensity_range(), None);
    assert_eq!(reader.step(), Some(step));
    assert_eq!(reader.start_levels(), Some([0, 255, 2]));
    assert_eq!(reader.mask_policy(), Some(MaskPolicy::Plateau));
    assert!(psnr(&img, &reader.image().unwrap(), 600.0) > 40.0);

    save(&img, &path, &JvolOptions::lossless()).unwrap();
    let reader = Reader::open(&path).unwrap();
    assert_eq!((reader.step(), reader.mask_policy()), (None, None));
    assert!(JvolOptions::lossy_with_step(0.0).is_err());
    assert!(JvolOptions::lossy_with_step(f32::NAN).is_err());
}

#[test]
fn lossy_crops_equal_the_whole_decode_for_every_plan_and_mask() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("crop.jvol");
    let img = fixture_image();
    for anisotropy in [
        Anisotropy::Isotropic,
        Anisotropy::Auto,
        Anisotropy::StartLevels([1, 0, 255]),
    ] {
        for mask in [MaskPolicy::None, MaskPolicy::Minimum, MaskPolicy::Plateau] {
            let options = JvolOptions::lossy(75)
                .unwrap()
                .with_chunk_shape([16, 12, 8])
                .unwrap()
                .with_anisotropy(anisotropy)
                .with_mask(mask);
            save(&img, &path, &options).unwrap();
            let reader = Reader::open(&path).unwrap();
            let whole = reader.image().unwrap();
            assert!(psnr(&img, &whole, 600.0) > 38.0, "{anisotropy:?} {mask:?}");
            for (offset, shape) in [([5, 9, 3], [20, 11, 13]), ([36, 27, 20], [1, 1, 1])] {
                let crop = reader.region(offset, shape).unwrap();
                let expected = crate::transforms::crop(&whole, offset, shape).unwrap();
                assert_eq!(raw_bytes(&crop), raw_bytes(&expected));
            }
            if mask == MaskPolicy::Minimum {
                let (a, b) = (img.to_f32().unwrap(), whole.to_f32().unwrap());
                assert!(a.iter().zip(b.iter()).all(|(x, y)| *x != 0.0 || *y == 0.0));
            }
        }
    }
}

#[test]
fn a_few_extreme_voxels_do_not_coarsen_the_whole_image() {
    let dir = TempDir::new().unwrap();
    let clean = fixture_image();
    // One voxel thousands of times brighter than the rest, as a scanner
    // artefact or a burnt-in marker would be.
    let spiked = image(&V1_SHAPE, |i| {
        if i == 9000 {
            3.0e6
        } else {
            fixture_value(i, V1_SHAPE)
        }
    });
    let path = dir.path().join("spike.jvol");
    save(&spiked, &path, &JvolOptions::lossy(70).unwrap()).unwrap();
    let reader = Reader::open(&path).unwrap();
    let (_, hi) = reader.intensity_range().unwrap();
    assert!(hi < 700.0, "{hi}");
    let back = reader.image().unwrap();
    let (a, b) = (clean.to_f32().unwrap(), back.to_f32().unwrap());
    let original = spiked.to_f32().unwrap();
    let worst = a
        .iter()
        .zip(b.iter())
        .zip(original.iter())
        .filter(|((x, _), o)| x == o)
        .map(|((x, y), _)| (x - y).abs())
        .fold(0.0, f32::max);
    assert!(worst < 40.0, "{worst}");
}

#[test]
fn masks_and_label_maps_are_refused_by_the_lossy_codec() {
    let dir = TempDir::new().unwrap();
    let labels = image(&[12, 12, 12], |i| (i / 300) as u8);
    let err = save(
        &labels,
        dir.path().join("labels.jvol"),
        &JvolOptions::lossy(90).unwrap(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("label map"), "{err}");
    // Lossless still works, and so does a lossy constant image.
    save(
        &labels,
        dir.path().join("labels.jvol"),
        &JvolOptions::lossless(),
    )
    .unwrap();
    let flat = image(&[12, 12, 12], |_| 7.0f32);
    let path = dir.path().join("flat.jvol");
    save(&flat, &path, &JvolOptions::lossy(50).unwrap()).unwrap();
    assert_eq!(raw_bytes(&load(&path).unwrap()), raw_bytes(&flat));
}

#[test]
fn corrupt_lossy_files_are_detected_and_the_error_names_the_chunk() {
    let dir = TempDir::new().unwrap();
    let img = fixture_image();
    let path = dir.path().join("ok.jvol");
    let options = JvolOptions::lossy(70)
        .unwrap()
        .with_chunk_shape([16; 3])
        .unwrap();
    save(&img, &path, &options).unwrap();
    let good = std::fs::read(&path).unwrap();
    let bad = dir.path().join("bad.jvol");
    // Every byte of the file is covered by a checksum: any change is an error.
    for i in (0..good.len()).step_by(7) {
        let mut b = good.clone();
        b[i] ^= 0x04;
        std::fs::write(&bad, &b).unwrap();
        let result = Reader::open(&bad).and_then(|r| r.image());
        assert!(result.is_err(), "undetected change at byte {i}");
    }
    // A flipped byte in the last chunk leaves the others readable, is
    // reported with the file and chunk, and is found by `verify`.
    let mut b = good.clone();
    let last = b.len() - 3;
    b[last] ^= 0x10;
    std::fs::write(&bad, &b).unwrap();
    let reader = Reader::open(&bad).unwrap();
    reader.region([0; 3], [16; 3]).unwrap();
    let err = reader.image().unwrap_err().to_string();
    assert!(
        err.contains("bad.jvol") && err.contains("chunk 11 of 12"),
        "{err}"
    );
    assert!(reader.verify().is_err());
    // Windows cannot rewrite a file that is still memory-mapped.
    let table_len = reader.table.iter().map(|t| t.1).sum::<usize>();
    drop(reader);
    // Truncation and trailing data are refused on open.
    for bytes in [
        &good[..good.len() - 1],
        &[&good[..], &[0u8][..]].concat()[..],
    ] {
        std::fs::write(&bad, bytes).unwrap();
        assert!(Reader::open(&bad).is_err());
    }
    // Fields a later version might use must be zero, even in a file whose
    // checksum is otherwise right.
    let mut b = good.clone();
    b[60] = 1;
    let table_end = b.len() - table_len;
    let crc = super::crc(&[&b[..36], &b[40..table_end]]);
    b[36..40].copy_from_slice(&crc.to_le_bytes());
    std::fs::write(&bad, &b).unwrap();
    let err = Reader::open(&bad).unwrap_err().to_string();
    assert!(err.contains("newer medrs"), "{err}");
}

/// Regions are read from the file piece by piece, whether their chunks are in
/// the part read on opening, in one stretch, or far apart.
#[test]
fn regions_of_files_larger_than_the_first_read_match_the_whole() {
    let dir = TempDir::new().unwrap();
    let shape = [96usize, 80, 72, 2];
    // Noise that no filter can predict, so that the file stays big (2 MB).
    let image = image(&shape, |i| {
        let h = (i as u32).wrapping_mul(2_654_435_761);
        ((h ^ (h >> 13)).wrapping_mul(0x5bd1_e995) >> 16) as i16
    });
    // 4-voxel chunks also make the chunk table larger than the first read.
    for (chunk, options) in [
        ([16; 3], JvolOptions::lossless()),
        ([4, 4, 4], JvolOptions::lossless()),
        ([32; 3], JvolOptions::lossy(90).unwrap()),
    ] {
        let path = dir.path().join("big.jvol");
        save(&image, &path, &options.with_chunk_shape(chunk).unwrap()).unwrap();
        assert!(std::fs::metadata(&path).unwrap().len() as usize > 4 * HEAD);
        let reader = Reader::open(&path).unwrap();
        reader.verify().unwrap();
        let whole = reader.image().unwrap().to_f32().unwrap();
        for (offset, size) in [
            ([0, 0, 0], [5, 5, 5]),
            ([90, 70, 65], [6, 10, 7]),
            ([3, 17, 1], [40, 33, 70]),
            ([95, 79, 0], [1, 1, 72]),
        ] {
            let got = reader.region(offset, size).unwrap().to_f32().unwrap();
            let want = whole.slice(s![
                offset[0]..offset[0] + size[0],
                offset[1]..offset[1] + size[1],
                offset[2]..offset[2] + size[2],
                ..
            ]);
            assert_eq!(got.view(), want.into_dyn(), "{chunk:?} {offset:?}");
        }
    }
}
