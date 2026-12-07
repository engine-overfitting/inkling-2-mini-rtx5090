//! Byte-exact JF2C v1. The on-disk reference encoder is
//! experiments/exact_projections/joint_kv/fixture/pack.cpp. Emit the final
//! head-major tile layout directly; the intermediate row-major image is unnecessary.

pub(crate) const ROWS: usize = 4096;
pub(crate) const WIDTH: usize = 1024;
pub(crate) const PLANES: usize = 16;
const HEADS: usize = 8;
const CHANNELS: usize = 128;
const STAGES: usize = ROWS / 64;
const TILE: usize = 64 * 112;
const PLANE_BYTES: usize = ROWS * WIDTH;
pub(crate) const RAW_BYTES: usize = PLANES * PLANE_BYTES;
pub(crate) const QUANTUM: usize = 2 << 20;
const LO: usize = ROWS * 896;
const START: usize = LO + WIDTH;
const PATCH: usize = (START + HEADS * (STAGES + 1) * 4).next_multiple_of(16);
const DIRECTORY: usize = 256;
const MAX_SPAN: usize = 2304;

pub(crate) struct Packed {
    pub bytes: Vec<u8>, // zero-padded through the last possible aligned device load
    pub used: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Fallback {
    StageOverflow,
    PlaneOverflow,
    NoPhysicalGain,
    Interrupted,
}

fn put32(b: &mut [u8], i: usize, value: usize) {
    b[i..i + 4].copy_from_slice(&(value as u32).to_le_bytes());
}

fn get32(b: &[u8], i: usize) -> usize {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize
}

fn lower_bounds(raw: &[u8], stop: &dyn Fn() -> bool) -> Result<[u8; WIDTH], Fallback> {
    let mut counts = [[0u16; 16]; WIDTH];
    for (i, row) in raw.chunks_exact(WIDTH).enumerate() {
        if i % 64 == 0 && stop() {
            return Err(Fallback::Interrupted);
        }
        for (hist, &v) in counts.iter_mut().zip(row) {
            hist[usize::from((v >> 3) & 15)] += 1;
        }
    }
    Ok(std::array::from_fn(|c| {
        let hist = counts[c];
        let mut best = hist[..8].iter().sum::<u16>();
        let mut total = best;
        let mut lower = 0;
        for next in 1..=8 {
            total = total - hist[next - 1] + hist[next + 7];
            if total > best {
                best = total;
                lower = next;
            }
        }
        lower as u8
    }))
}

fn encode_plane(
    raw: &[u8],
    out: &mut Vec<u8>,
    base: usize,
    stop: &dyn Fn() -> bool,
) -> Result<(), Fallback> {
    let lo = lower_bounds(raw, stop)?;
    // A complete private extent is bounded by RAW_BYTES, even on fallback.
    if base + PATCH > RAW_BYTES - QUANTUM {
        return Err(Fallback::NoPhysicalGain);
    }
    out.resize(base + PATCH, 0);
    out[base + LO..base + START].copy_from_slice(&lo);
    let mut patches = 0;
    for head in 0..HEADS {
        let cols = head * CHANNELS;
        for st in 0..STAGES {
            if stop() {
                return Err(Fallback::Interrupted);
            }
            let start = patches;
            put32(out, base + START + 4 * (head * (STAGES + 1) + st), start);
            let tile = base + (head * STAGES + st) * TILE;
            for r in 0..64 {
                let row = (64 * st + r) * WIDTH + cols;
                for lane in 0..4 {
                    let mut a = [0u8; 16];
                    let mut b = [0u8; 8];
                    let mut s = [0u8; 4];
                    for j in 0..8 {
                        for byte in 0..4 {
                            let c = 32 * lane + 4 * j + byte;
                            let v = raw[row + c];
                            let ex = (v >> 3) & 15;
                            let l = lo[cols + c];
                            let offset = ex.wrapping_sub(l) & 7;
                            a[4 * (j / 2) + byte] |=
                                ((v & 7) | ((offset & 1) << 3)) << (4 * (j % 2));
                            b[4 * (j / 4) + byte] |= (offset >> 1) << (2 * (j % 4));
                            s[byte] |= (v >> 7) << j;
                            if ex < l || ex > l + 7 {
                                let e = ((r << 7) | c | if ex > l + 7 { 0x2000 } else { 0 }) as u16;
                                if out.len() + 2 > base + PLANE_BYTES {
                                    return Err(Fallback::PlaneOverflow);
                                }
                                if out.len() + 2 > RAW_BYTES - QUANTUM {
                                    return Err(Fallback::NoPhysicalGain);
                                }
                                out.extend_from_slice(&e.to_le_bytes());
                                patches += 1;
                                if (2 * patches).next_multiple_of(16) - (2 * start / 16 * 16)
                                    > MAX_SPAN
                                {
                                    return Err(Fallback::StageOverflow);
                                }
                            }
                        }
                    }
                    let ai = tile + 64 * r + 16 * lane;
                    let bi = tile + 4096 + 32 * r + 8 * lane;
                    let si = tile + 6144 + 16 * r + 4 * lane;
                    out[ai..ai + 16].copy_from_slice(&a);
                    out[bi..bi + 8].copy_from_slice(&b);
                    out[si..si + 4].copy_from_slice(&s);
                }
            }
        }
        put32(
            out,
            base + START + 4 * (head * (STAGES + 1) + STAGES),
            patches,
        );
    }
    Ok(())
}

pub(crate) fn pack(raw: &[u8]) -> Result<Result<Packed, Fallback>, String> {
    pack_stoppable(raw, &|| false)
}

pub(crate) fn pack_stoppable(
    raw: &[u8],
    stop: &dyn Fn() -> bool,
) -> Result<Result<Packed, Fallback>, String> {
    if raw.len() != RAW_BYTES {
        return Err("joint encoder requires 16 complete FP8 planes".into());
    }
    let mut out = Vec::with_capacity(RAW_BYTES - QUANTUM);
    out.resize(DIRECTORY, 0);
    out[128..132].copy_from_slice(b"JF2C");
    put32(&mut out, 132, 1);
    put32(&mut out, 136, PLANES);
    for (p, plane) in raw.chunks_exact(PLANE_BYTES).enumerate() {
        let base = out.len().next_multiple_of(128);
        put32(&mut out, 4 * p, base);
        if let Err(reason) = encode_plane(plane, &mut out, base, stop) {
            return Ok(Err(reason));
        }
        let len = out.len() - base;
        put32(&mut out, 64 + 4 * p, len);
    }
    let used = out.len();
    out.resize(used.next_multiple_of(QUANTUM), 0);
    // Every aligned 16-byte patch load from the last plane fits its physical lease.
    debug_assert!(used.next_multiple_of(16) <= out.len());
    Ok(Ok(Packed { bytes: out, used }))
}

/// Decode into raw plane-major FP8, checking every directory offset, stage span,
/// starting index, patch position, and metadata value before it can address memory.
pub(crate) fn unpack(data: &[u8]) -> Result<Vec<u8>, String> {
    Ok(unpack_stoppable(data, &|| false)?.0)
}
pub(crate) fn unpack_stoppable(
    data: &[u8],
    stop: &dyn Fn() -> bool,
) -> Result<(Vec<u8>, usize), String> {
    let mut out = vec![0; RAW_BYTES];
    let used = walk(data, Some(&mut out), None, stop)?;
    Ok((out, used))
}

/// Validate all metadata a GPU reader can consult, without decoding 64 MiB on mount.
/// Returns the exact unpadded canonical wire length.
pub(crate) fn validate(data: &[u8]) -> Result<usize, String> {
    walk(data, None, None, &|| false)
}

pub(crate) fn verify_against(
    data: &[u8],
    expected: &[u8],
    stop: &dyn Fn() -> bool,
) -> Result<usize, String> {
    if expected.len() != RAW_BYTES {
        return Err("wrong immutable original length".into());
    }
    walk(data, None, Some(expected), stop)
}

fn walk(
    data: &[u8],
    mut decoded: Option<&mut [u8]>,
    expected: Option<&[u8]>,
    stop: &dyn Fn() -> bool,
) -> Result<usize, String> {
    if data.len() < DIRECTORY
        || data.len() > RAW_BYTES - QUANTUM
        || data.len() % QUANTUM != 0
        || &data[128..132] != b"JF2C"
        || get32(data, 132) != 1
        || get32(data, 136) != PLANES
        || data[140..DIRECTORY].iter().any(|&b| b != 0)
    {
        return Err("invalid joint extent size or header".into());
    }
    let mut scratch = if expected.is_some() {
        vec![0; PLANE_BYTES]
    } else {
        Vec::new()
    };
    let mut prior_end = DIRECTORY;
    for p in 0..PLANES {
        let mut raw = decoded
            .as_deref_mut()
            .map(|x| &mut x[p * PLANE_BYTES..(p + 1) * PLANE_BYTES]);
        if expected.is_some() {
            raw = Some(&mut scratch);
        }
        let base = get32(data, 4 * p);
        let len = get32(data, 64 + 4 * p);
        if base != prior_end.next_multiple_of(128)
            || !(PATCH..=PLANE_BYTES).contains(&len)
            || (len - PATCH) % 2 != 0
            || base.checked_add(len).is_none_or(|n| n > data.len())
            || data[prior_end..base].iter().any(|&b| b != 0)
        {
            return Err("invalid joint plane directory".into());
        }
        prior_end = base + len;
        let plane = &data[base..prior_end];
        let lo = &plane[LO..START];
        if lo.iter().any(|&l| l > 8) {
            return Err("invalid joint exponent window".into());
        }
        let count = (len - PATCH) / 2;
        let mut prev = 0;
        for head in 0..HEADS {
            let bounds = START + 4 * head * (STAGES + 1);
            if get32(plane, bounds) != prev {
                return Err("discontinuous joint patch list".into());
            }
            let cols = head * CHANNELS;
            for st in 0..STAGES {
                if stop() {
                    return Err("immutable capture interrupted".into());
                }
                let end = get32(plane, bounds + 4 * (st + 1));
                if end < prev
                    || end > count
                    || (end != prev
                        && (2 * end).next_multiple_of(16) - (2 * prev / 16 * 16) > MAX_SPAN)
                {
                    return Err("invalid joint patch stage".into());
                }
                if let Some(raw) = raw.as_deref_mut() {
                    let tile = &plane[(head * STAGES + st) * TILE..];
                    for r in 0..64 {
                        let row = (st * 64 + r) * WIDTH + cols;
                        for c in 0..CHANNELS {
                            let lane = c / 32;
                            let j = c % 32 / 4;
                            let byte = c % 4;
                            let a = tile[64 * r + 16 * lane + 4 * (j / 2) + byte];
                            let b = tile[4096 + 32 * r + 8 * lane + 4 * (j / 4) + byte];
                            let s = tile[6144 + 16 * r + 4 * lane + byte];
                            let v = ((a >> (4 * (j % 2))) & 15)
                                | (((b >> (2 * (j % 4))) & 3) << 4)
                                | (((s >> j) & 1) << 7);
                            raw[row + c] = v.wrapping_add(lo[cols + c] << 3);
                        }
                    }
                }
                let mut last = None;
                for i in prev..end {
                    let entry = u16::from_le_bytes(
                        plane[PATCH + 2 * i..PATCH + 2 * i + 2].try_into().unwrap(),
                    );
                    let pos = usize::from(entry & 8191);
                    if entry & 0xc000 != 0 || last.is_some_and(|old| pos <= old) {
                        return Err("invalid/duplicate joint patch".into());
                    }
                    last = Some(pos);
                    if let Some(raw) = raw.as_deref_mut() {
                        let row = st * 64 + pos / CHANNELS;
                        raw[row * WIDTH + cols + pos % CHANNELS] = raw
                            [row * WIDTH + cols + pos % CHANNELS]
                            .wrapping_add(if entry & 8192 != 0 { 64 } else { 192 });
                    }
                }
                prev = end;
            }
        }
        if let Some(original) = expected {
            if scratch[..] != original[p * PLANE_BYTES..(p + 1) * PLANE_BYTES] {
                return Err("encoded immutable extent differs from original".into());
            }
        }
        if prev != count {
            return Err("trailing joint patches".into());
        }
    }
    if prior_end.next_multiple_of(QUANTUM) != data.len()
        || data[prior_end..].iter().any(|&b| b != 0)
    {
        return Err("invalid joint extent padding".into());
    }
    Ok(prior_end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_fp8_bit_patterns_and_bad_directory() {
        let mut raw = vec![0x38; RAW_BYTES];
        // Both exception directions, every FP8 bit pattern, different planes.
        for p in 0..PLANES {
            for (i, b) in raw[p * PLANE_BYTES..p * PLANE_BYTES + 256]
                .iter_mut()
                .enumerate()
            {
                *b = (i as u8).wrapping_add(p as u8);
            }
        }
        let mut packed = pack(&raw).unwrap().unwrap();
        assert!(packed.bytes.len() < RAW_BYTES);
        assert_eq!(unpack(&packed.bytes).unwrap(), raw);
        packed.bytes[0..4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(unpack(&packed.bytes).is_err());
    }

    #[test]
    fn single_oversized_late_stage_falls_back_whole() {
        let mut raw = vec![0; RAW_BYTES];
        // All columns prefer exponent zero over the 4096 rows. A single
        // concentrated late exception stage cannot fit its 2304-byte load.
        let at = 7 * PLANE_BYTES + 4032 * WIDTH;
        for r in 0..64 {
            raw[at + r * WIDTH..at + r * WIDTH + CHANNELS].fill(0x78);
        }
        assert!(matches!(pack(&raw).unwrap(), Err(Fallback::StageOverflow)));
        assert!(pack(&raw[..RAW_BYTES - 1]).is_err());
    }

    /// Opt-in native corpus golden check without CUDA. The historical fixture
    /// carries the independent C++ packing and original FP8 bytes per extent.
    #[test]
    #[ignore]
    fn accepted_native_fixture() {
        let index = std::env::var("INKLING_JOINT_TEST_INDEX")
            .expect("path to the authenticated native index.tsv");
        let max = std::env::var("INKLING_JOINT_TEST_EXTENTS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(usize::MAX);
        let mut checked = 0;
        for row in std::fs::read_to_string(index).unwrap().lines().skip(1) {
            let c: Vec<_> = row.split('\t').collect();
            if c[5] == "-" {
                continue;
            } // Near/raw entries were deliberately never encoded.
            if checked == max {
                break;
            }
            let raw = std::fs::read(c[3]).unwrap();
            let packed = pack(&raw).unwrap().unwrap();
            assert_eq!(packed.bytes.len(), c[8].parse::<usize>().unwrap());
            let expected = std::fs::read(c[5]).unwrap();
            assert_eq!(packed.used, expected.len());
            assert!(
                packed.bytes[..packed.used] == expected,
                "native packing mismatch on extent {}",
                c[0]
            );
            drop(expected);
            assert!(
                unpack(&packed.bytes).unwrap() == raw,
                "native decoding mismatch on extent {}",
                c[0]
            );
            checked += 1;
        }
        assert!(checked > 0);
        eprintln!(
            "native original/packed/disk roundtrips: {checked} complete extents, {} FP8 bytes",
            checked * RAW_BYTES
        );
    }
}
