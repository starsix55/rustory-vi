//! Temporary isolated Bug A reproduction & diagnostics harness.
//! Remove cleanly in cleanup step.

use crate::descriptor::{create_cbv, create_srv, create_uav};
use crate::native::list::NativeList;
use crate::native::memory::{PoolInfo, PoolObserver};
use crate::native::shaders;
use crate::native::state::Graphics;
use crate::native::title::{Pipe, Title};
use baremetal_backend::backend::ComputeBackend;
use baremetal_backend::resources::{
    Format, HeapKind, ResourceBackend, TexDim, TextureDesc, Topology, Viewport,
};
use baremetal_metal::mem::Alias;
use baremetal_metal::metal::Metal;
use baremetal_shader::emit::HostShader;
use baremetal_shader::native::HwStage;
use std::rc::Rc;
use std::sync::Arc;

const W: usize = 853;
const H: usize = 480;

fn load_container(hash: &str) -> Vec<u8> {
    let p = format!("/Users/molly/.cache/baremetal/cache/native-shaders/containers/{hash}");
    std::fs::read(&p).unwrap_or_else(|e| panic!("{p}: {e}"))
}

fn translate_cached(hash: &str) -> HostShader {
    shaders::translate_targets(&load_container(hash), 2).unwrap_or_else(|e| panic!("{hash}: {e}"))
}

fn make_vs() -> HostShader {
    const SCREEN_TRIANGLE: [u32; 13] = [
        0x7D84_0081,
        0xD501_0001, 0x01A9_FEF3, 0x4040_0000,
        0x7D84_0082,
        0xD501_0002, 0x01A9_FEF3, 0x4040_0000,
        0x7E06_0280,
        0x7E08_02F2,
        0xF800_08CF, 0x0403_0201,
        0xBF81_0000,
    ];
    let bytes: Vec<u8> = SCREEN_TRIANGLE.iter().flat_map(|w| w.to_le_bytes()).collect();
    let c = baremetal_shader::emit::graphics::container(HwStage::Vs, &bytes, &[0; 0x10]).unwrap();
    shaders::translate(&c).unwrap()
}

fn load_ppm(path: &str) -> (usize, usize, Vec<u8>) {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut i = 0;
    let mut nl = 0;
    while nl < 3 {
        if data[i] == b'\n' {
            nl += 1;
        }
        i += 1;
    }
    let hdr = std::str::from_utf8(&data[..i]).unwrap();
    let mut parts = hdr.split_whitespace();
    let _p6 = parts.next().unwrap();
    let w: usize = parts.next().unwrap().parse().unwrap();
    let h: usize = parts.next().unwrap().parse().unwrap();
    (w, h, data[i..].to_vec())
}

fn rgb_to_rgba(rgb: &[u8], a: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgb.len() / 3 * 4);
    for c in rgb.chunks_exact(3) {
        out.extend_from_slice(&[c[0], c[1], c[2], a]);
    }
    out
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1f;
    let frac = bits & 0x3ff;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac as u32;
        let mut e = 127 - 15 + 1;
        while (f & 0x400) == 0 {
            f <<= 1;
            e -= 1;
        }
        return f32::from_bits(sign | (e << 23) | ((f & 0x3ff) << 13));
    } else if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | ((frac as u32) << 13));
    }
    f32::from_bits(sign | (((exp as u32) + 127 - 15) << 23) | ((frac as u32) << 13))
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let b = val.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let frac = (b >> 13) & 0x3ff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | (frac as u16)
    }
}

fn decode_e5m5(word: u32) -> [f32; 3] {
    let r = (((word >> 22) & 0x3ff) << 5) as u16;
    let g = (((word >> 12) & 0x3ff) << 5) as u16;
    let b = (((word >> 2) & 0x3ff) << 5) as u16;
    [f16_to_f32(r), f16_to_f32(g), f16_to_f32(b)]
}

struct Rig {
    t: Title<Metal>,
    mem: Alias,
    vheap: Rc<crate::native::list::NativeHeap<Metal>>,
    _slots: Vec<u32>,
    c0: Rc<<Metal as ResourceBackend>::Texture>,
    c1: Rc<<Metal as ResourceBackend>::Texture>,
    c2: Rc<<Metal as ResourceBackend>::Texture>,
    tex_keys: Vec<usize>,
    buf_keys: Vec<usize>,
    // Track textures we may want to re-upload
    tex_g0: Rc<<Metal as ResourceBackend>::Texture>,
    tex_g1: Rc<<Metal as ResourceBackend>::Texture>,
    tex_bent: Rc<<Metal as ResourceBackend>::Texture>,
    tex_sun: Rc<<Metal as ResourceBackend>::Texture>,
    tex_gi0: Rc<<Metal as ResourceBackend>::Texture>,
    tex_gi1: Rc<<Metal as ResourceBackend>::Texture>,
    tex_gi2: Rc<<Metal as ResourceBackend>::Texture>,
    tex_gi_arr: Rc<<Metal as ResourceBackend>::Texture>,
    tex_albedo: Rc<<Metal as ResourceBackend>::Texture>,
    tex_g2: Rc<<Metal as ResourceBackend>::Texture>,
    tex_g3_raw: Rc<<Metal as ResourceBackend>::Texture>,
    tex_s109: Rc<<Metal as ResourceBackend>::Texture>,
    tex_depth: Rc<<Metal as ResourceBackend>::Texture>,
    tex_cov: Rc<<Metal as ResourceBackend>::Texture>,
    tex_clust: Rc<<Metal as ResourceBackend>::Texture>,
    // TEMP Bug A probe: 7bff638d feed textures (entries 124/62/145/72-3d).
    tex_e124: Rc<<Metal as ResourceBackend>::Texture>,
    tex_e62: Rc<<Metal as ResourceBackend>::Texture>,
    tex_e145: Rc<<Metal as ResourceBackend>::Texture>,
    tex_e72_3d: Rc<<Metal as ResourceBackend>::Texture>,
    // Memory VA for CBVs
    va_base: u64,
}

impl Rig {
    fn new() -> Option<Rig> {
        if !std::path::Path::new(baremetal_metal::msc::DEFAULT_DYLIB).exists()
            && std::env::var_os("BAREMETAL_MSC_DYLIB").is_none()
        {
            return None;
        }
        let metal = Metal::for_shader_test()?;
        let t = Title::new(metal, Arc::new(crate::native::memory::PoolTable::default()));
        let pool_len = 8 * 1024 * 1024usize;
        let mem = Alias::new(pool_len).unwrap();
        let info = PoolInfo {
            id: 9771,
            base: mem.primary as usize,
            len: pool_len,
            memory_entry: None,
        };
        t.host.memory().pool_created(&info);
        t.host
            .memory()
            .mapped(mem.alias as usize, pool_len, &info, 0);
        let va_base = mem.alias as u64;

        let slots = vec![0u32; 256 * 8];
        let vbase = slots.as_ptr() as u64;
        let vheap = t.host.heap(HeapKind::Resource, vbase, 256).unwrap();

        let mut buf_keys = Vec::new();
        let mut tex_keys = Vec::new();

        // Populate buffer slots in s0 (0..46) and u0 (168..171) and s1 (0..6)
        // We divide pool into regions: each 64 KiB block is registered cleanly.
        let reg_buf = |slot_idx: usize, pool_off: usize, size: usize, keys: &mut Vec<usize>| {
            let va = va_base + pool_off as u64;
            let key = va as usize;
            t.host.register_buffer(key, va, size as u64);
            create_srv(
                std::ptr::null_mut(),
                key as _,
                std::ptr::null(),
                vbase + (slot_idx * 32) as u64,
            );
            keys.push(key);
        };
        let reg_typed_u32 = |slot_idx: usize, pool_off: usize, count: u32, keys: &mut Vec<usize>| {
            let va = va_base + pool_off as u64;
            let key = va as usize + 1;
            t.host.register_buffer(key, va, (count * 4) as u64);
            let mut d = [0u32; 10];
            d[0] = 42; // R32_UINT
            d[1] = 1; // BUFFER
            d[6] = count;
            create_srv(std::ptr::null_mut(), key as _, &d, vbase + (slot_idx * 32) as u64);
            keys.push(key);
        };
        let reg_cbv = |slot_idx: usize, pool_off: usize, size: u32| {
            let va = va_base + pool_off as u64;
            let d = [va as u32, (va >> 32) as u32, size, 0];
            create_cbv(std::ptr::null_mut(), &d, vbase + (slot_idx * 32) as u64);
        };

        // Allocate clean buffer blocks:
        // off 0x00_0000: zero 256 KiB default raw buffer for unused slots
        // off 0x04_0000: s0.24 (0x800 bytes)
        // off 0x05_0000: s0.44 (0x400 bytes)
        // off 0x06_0000: s0.177 (0x1000 bytes)
        // off 0x07_0000: s0.178 (0x400 bytes)
        // off 0x08_0000: s0.180 (0x400 bytes)
        // off 0x09_0000: s1.4 (0x400 bytes)
        // off 0x0a_0000: s1.11 (0x400 bytes)
        // off 0x0b_0000: s1.12 (0x400 bytes)
        // off 0x0c_0000: s0.4 (typed R32_UINT buffer, 6656 dwords)
        // off 0x10_0000: s0.42 (material table / hair table, 0x100000 bytes)
        // off 0x20_0000: s0.7 (material secondary table, 0x80000 bytes)
        // off 0x28_0000: u0 UAV scratch (0x100000 bytes)
        for s in 0..46usize {
            match s {
                4 => reg_typed_u32(s, 0x0c_0000, 6656, &mut buf_keys),
                7 => reg_buf(s, 0x20_0000, 0x80000, &mut buf_keys),
                24 => reg_buf(s, 0x04_0000, 0x800, &mut buf_keys),
                42 => reg_buf(s, 0x10_0000, 0x100000, &mut buf_keys),
                44 => reg_buf(s, 0x05_0000, 0x400, &mut buf_keys),
                _ => reg_buf(s, 0x00_0000, 0x40000, &mut buf_keys),
            }
        }
        // Helper to create & bind a 2D texture
        let make_tex_2d = |fmt: Format, _dxgi: u32, w: usize, h: usize, data: &[u8], bpp: usize| {
            let desc = TextureDesc::d2(fmt, w, h);
            let tex = t.host.texture(&desc).unwrap();
            t.host.backend.upload_texture(&tex, 0, 0, data, w * bpp, 0);
            tex
        };
        let bind_tex = |slot_idx: usize, tex: &Rc<<Metal as ResourceBackend>::Texture>, dxgi: u32, dim: u32, slices: u32, keys: &mut Vec<usize>| {
            let key = Rc::as_ptr(tex) as usize;
            t.host.register_texture(key, tex);
            let mut d = [0u32; 10];
            d[0] = dxgi;
            d[1] = dim;
            d[4] = 0;
            d[5] = 1; // 1 mip
            if dim == 5 {
                d[6] = 0;
                d[7] = slices;
            }
            create_srv(std::ptr::null_mut(), key as _, &d, vbase + (slot_idx * 32) as u64);
            keys.push(key);
        };

        let dummy_zero = make_tex_2d(Format::Rgba8Unorm, 28, 4, 4, &[128u8; 4 * 4 * 4], 4);
        let tex_zero_853_r8 = make_tex_2d(Format::R8Unorm, 61, W, H, &[128u8; W * H], 1);
        let tex_cov = make_tex_2d(Format::R8Unorm, 61, W, H, &vec![0u8; W * H], 1);
        let tex_zero_1x1_r32f = make_tex_2d(Format::R32Float, 41, 1, 1, &0.5f32.to_le_bytes(), 4);

        // s0.72: 7-slice D2Array Rgba16Float (sky / SH GI), real size 128x128 (measured bufcap12/13).
        let mut d_arr = TextureDesc::d2(Format::Rgba16Float, 128, 128);
        d_arr.dim = TexDim::D2Array;
        d_arr.depth_or_layers = 7;
        let tex_gi_arr = t.host.texture(&d_arr).unwrap();
        let slice_bytes = [0u8; 128 * 128 * 8];
        for sl in 0..7 {
            t.host.backend.upload_texture(&tex_gi_arr, 0, sl, &slice_bytes, 128 * 8, 0);
        }

        // TEMP Bug A probe: 7bff638d feed textures.
        let tex_e124 = make_tex_2d(Format::R32Float, 41, W, H, &vec![0u8; W * H * 4], 4);
        let tex_e62 = {
            let d = TextureDesc::d2(Format::Bc5, 128, 128);
            let tex62 = t.host.texture(&d).unwrap();
            t.host.backend.upload_texture(&tex62, 0, 0, &vec![0u8; 16384], 512, 0);
            tex62
        };
        let tex_e145 = {
            // TEMP Bug A probe: 7bff638d loads entry 145 as Texture3D.
            let mut d = TextureDesc::d2(Format::R8Uint, 1024, 1624);
            d.dim = TexDim::D3;
            d.depth_or_layers = 1;
            let tex145 = t.host.texture(&d).unwrap();
            t.host.backend.upload_texture(&tex145, 0, 0, &vec![0u8; 1024 * 1624], 1024, 0);
            tex145
        };
        let tex_e72_3d = {
            // TEMP Bug A probe: slot72 storage is packed u32 tile ranges.
            let mut d = TextureDesc::d2(Format::R32Uint, 128, 128);
            d.dim = TexDim::D3;
            d.depth_or_layers = 16;
            let tex72 = t.host.texture(&d).unwrap();
            t.host.backend.upload_texture(&tex72, 0, 0, &vec![0u8; 128 * 128 * 4], 128 * 4, 0);
            tex72
        };

        // Depth R32Float (0.5 constant)
        let depth_data: Vec<u8> = std::iter::repeat_n(0.5f32.to_le_bytes(), W * H)
            .flatten()
            .collect();
        let tex_depth = make_tex_2d(Format::R32Float, 41, W, H, &depth_data, 4);

        let tex_g0 = make_tex_2d(Format::Rgba8Unorm, 28, W, H, &vec![0u8; W * H * 4], 4);
        let tex_g1 = make_tex_2d(Format::Rgba8Unorm, 28, W, H, &vec![0u8; W * H * 4], 4);
        let tex_albedo = make_tex_2d(Format::Rgba8Unorm, 28, W, H, &vec![36u8; W * H * 4], 4);
        let tex_g2 = make_tex_2d(Format::Rgba8Unorm, 28, W, H, &vec![36u8; W * H * 4], 4);
        let tex_g3_raw = make_tex_2d(Format::Rgba8Unorm, 28, W, H, &vec![128u8; W * H * 4], 4);
        let tex_s109 = make_tex_2d(Format::Rgba8Unorm, 28, W, H, &vec![128u8; W * H * 4], 4);

        // Rgb10a2Unorm (0.5, 0.5, 1.0, 1.0) => (512 | (512 << 10) | (1023 << 20) | (3 << 30))
        let bent_word: u32 = 512 | (512 << 10) | (1023 << 20) | (3 << 30);
        let bent_data: Vec<u8> = std::iter::repeat_n(bent_word.to_le_bytes(), W * H)
            .flatten()
            .collect();
        let tex_bent = make_tex_2d(Format::Rgb10a2Unorm, 24, W, H, &bent_data, 4);

        // GI buffers: real ones are placed R32Uint views (console fmt 42, packed
        // Rgb9e5 bits in u32) 853x480 (measured bufcap14), NOT Rgb9e5Float textures.
        let gi0_data = vec![0u8; W * H * 4];
        let tex_gi0 = make_tex_2d(Format::R32Uint, 42, W, H, &gi0_data, 4);
        let tex_gi1 = make_tex_2d(Format::R32Uint, 42, W, H, &gi0_data, 4);
        let tex_gi2 = make_tex_2d(Format::R32Uint, 42, W, H, &gi0_data, 4);

        // Bind s0.46..s0.167
        for s in 46..168usize {
            match s {
                49 | 56 | 82 | 141 | 143 => bind_tex(s, &tex_zero_1x1_r32f, 41, 4, 1, &mut tex_keys),
                50 => bind_tex(s, &tex_gi1, 42, 4, 1, &mut tex_keys),
                54 | 110 => bind_tex(s, &tex_depth, 41, 4, 1, &mut tex_keys),
                57 => bind_tex(s, &tex_gi2, 42, 4, 1, &mut tex_keys),
                // TEMP Bug A probe: 7bff638d reads slot 72 as Texture3D.
                // BUG_A_S72=array binds the game's shape instead: D2Array7 Rgba16Float.
                72 if std::env::var("BUG_A_HASH").map(|h| h.starts_with("7bff")).unwrap_or(false)
                    && std::env::var("BUG_A_S72").map(|v| v == "array").unwrap_or(false) =>
                {
                    bind_tex(s, &tex_gi_arr, 10, 5, 7, &mut tex_keys)
                }
                72 if std::env::var("BUG_A_HASH").map(|h| h.starts_with("7bff")).unwrap_or(false) => {
                    bind_tex(s, &tex_e72_3d, 42, 8, 1, &mut tex_keys)
                }
                72 => bind_tex(s, &tex_gi_arr, 10, 5, 7, &mut tex_keys),
                73 => bind_tex(s, &tex_g3_raw, 28, 4, 1, &mut tex_keys),
                94 => bind_tex(s, &tex_g2, 28, 4, 1, &mut tex_keys),
                95 => bind_tex(s, &tex_cov, 61, 4, 1, &mut tex_keys),
                160 => bind_tex(s, &tex_zero_853_r8, 61, 4, 1, &mut tex_keys),
                109 => bind_tex(s, &tex_s109, 28, 4, 1, &mut tex_keys),
                125 => bind_tex(s, &tex_g1, 28, 4, 1, &mut tex_keys),
                126 => bind_tex(s, &tex_gi0, 42, 4, 1, &mut tex_keys),
                134 => bind_tex(s, &tex_bent, 24, 4, 1, &mut tex_keys),
                146 => bind_tex(s, &tex_g0, 28, 4, 1, &mut tex_keys),
                158 => bind_tex(s, &tex_albedo, 28, 4, 1, &mut tex_keys),
                // TEMP Bug A probe: 7bff638d entries.
                124 => bind_tex(s, &tex_e124, 41, 4, 1, &mut tex_keys),
                62 => bind_tex(s, &tex_e62, 83, 4, 1, &mut tex_keys),
                145 => bind_tex(s, &tex_e145, 62, 8, 1, &mut tex_keys),
                _ => bind_tex(s, &dummy_zero, 28, 4, 1, &mut tex_keys),
            }
        }
        // u0.168..170
        for u in 168..171usize {
            let va = va_base + 0x28_0000;
            let key = va as usize + u;
            t.host.register_buffer(key, va, 0x10_0000);
            create_uav(
                std::ptr::null_mut(),
                key as _,
                std::ptr::null_mut(),
                std::ptr::null(),
                vbase + (u * 32) as u64,
            );
            buf_keys.push(key);
        }
        // c0.171..180: one pool block per slot at 0x400000+(c-171)*0x1000 (was: all
        // sharing one block, so real CBVs could not be fed per-slot). Sizes 0x1000.
        for c in 171..=180usize {
            reg_cbv(c, 0x40_0000 + (c - 171) * 0x1000, 0x1000);
        }

        // s1 (at vbase + 181*32 ..)
        let s1_off = 181usize;
        for s in 0..=12usize {
            let slot = s1_off + s;
            match s {
                4 => reg_buf(slot, 0x09_0000, 0x400, &mut buf_keys),
                9 => {
                    // tex_sun R16Uint 427x240
                    let desc = TextureDesc::d2(Format::R16Uint, 427, 240);
                    let _ = desc;
                }
                11 => reg_cbv(slot, 0x0a_0000, 0x400),
                12 => reg_cbv(slot, 0x0b_0000, 0x400),
                _ => reg_buf(slot, 0x00_0000, 0x4000, &mut buf_keys),
            }
        }
        let tex_sun = make_tex_2d(Format::R16Uint, 57, 427, 240, &vec![0u8; 427 * 240 * 2], 2);
        bind_tex(s1_off + 9, &tex_sun, 57, 4, 1, &mut tex_keys);

        let mut d_3d = TextureDesc::d2(Format::R32Uint, 107, 60);
        d_3d.dim = TexDim::D3;
        d_3d.depth_or_layers = 13;
        let tex_clust = t.host.texture(&d_3d).unwrap();
        for sl in 0..13 {
            t.host.backend.upload_texture(&tex_clust, 0, sl, &vec![0u8; 107 * 60 * 4], 107 * 4, 0);
        }
        bind_tex(s1_off + 10, &tex_clust, 42, 8, 1, &mut tex_keys);

        for s in [6usize, 7, 8] {
            bind_tex(s1_off + s, &dummy_zero, 28, 4, 1, &mut tex_keys);
        }
        assert!(t.host.mirror(vbase).unwrap());

        let mut d0 = TextureDesc::d2(Format::Rgba16Float, W, H);
        d0.render_target = true;
        let c0 = t.host.texture(&d0).unwrap();
        let mut d1 = TextureDesc::d2(Format::R32Uint, W, H);
        d1.render_target = true;
        let c1 = t.host.texture(&d1).unwrap();
        let mut d2 = TextureDesc::d2(Format::Rgba8Unorm, W, H);
        d2.render_target = true;
        let c2 = t.host.texture(&d2).unwrap();

        let rig = Rig {
            t,
            mem,
            vheap,
            _slots: slots,
            c0,
            c1,
            c2,
            tex_keys,
            buf_keys,
            tex_g0,
            tex_g1,
            tex_bent,
            tex_sun,
            tex_gi0,
            tex_gi1,
            tex_gi2,
            tex_gi_arr,
            tex_albedo,
            tex_g2,
            tex_g3_raw,
            tex_s109,
            tex_depth,
            tex_cov,
            tex_clust,
            tex_e124,
            tex_e62,
            tex_e145,
            tex_e72_3d,
            va_base,
        };
        rig.init_defaults();
        Some(rig)
    }

    fn write_u32(&self, off: usize, vals: &[u32]) {
        unsafe {
            std::ptr::copy_nonoverlapping(
                vals.as_ptr(),
                self.mem.primary.add(off).cast(),
                vals.len(),
            );
        }
    }

    fn write_f32(&self, off: usize, vals: &[f32]) {
        let u: Vec<u32> = vals.iter().map(|f| f.to_bits()).collect();
        self.write_u32(off, &u);
    }

    fn init_defaults(&self) {
        // Fill default shared buffer pool (0x00_0000, 256 KiB) with distinct positive floats
        // (so neither x nor (b - a) is zero!). Keep f16 pairs distinct too.
        let mut ramp = Vec::with_capacity(65536);
        for i in 0..65536 {
            ramp.push(0.25f32 + ((i % 29) as f32) * 0.07);
        }
        self.write_f32(0x00_0000, &ramp);

        // s0.24 (0x04_0000): zero flags by default, set [W, H] at 0x384 and specific non-zero floats if read
        self.write_u32(0x04_0000, &[0u32; 512]);
        self.write_u32(0x04_0000 + 0x384, &[W as u32, H as u32]);
        self.write_f32(0x04_0000 + 0x370, &[10.0]);
        self.write_f32(0x04_0000 + 0x608, &[1.0]);

        // s0.44 (0x05_0000): exposure = 1.0
        self.write_f32(0x05_0000, &[1.0f32; 128]);
        // s1.4 (0x09_0000): camera rays, depth linearization, screen size
        let mut s1_4 = vec![0.5f32; 64];
        s1_4[4..13].copy_from_slice(&[
            0.5, 0.0, 0.0,
            0.0, 0.5, 0.0,
            0.0, 0.0, 1.0,
        ]);
        s1_4[13] = 0.1; // 0x34 z_near
        s1_4[14] = 100.0; // 0x38 z_far
        s1_4[15] = 0.1; // 0x3c
        s1_4[17..21].copy_from_slice(&[W as f32, H as f32, 1.0 / (W as f32), 1.0 / (H as f32)]);
        s1_4[21] = 1.0; // 0x54
        self.write_f32(0x09_0000, &s1_4);

        // s0.177 (0x06_0000): distinct positive floats, zero bitfields at 0x73c, sun dir & color
        let mut s177 = vec![0.0f32; 1024];
        for (i, f) in s177.iter_mut().enumerate() {
            *f = 0.3f32 + ((i % 19) as f32) * 0.09;
        }
        self.write_f32(0x06_0000, &s177);
        self.write_u32(0x06_0000 + 0x73c, &[0]); // flags = 0 at s43
        self.write_f32(0x06_0000 + 0x700, &[0.3, 0.7, 0.64, 0.0, 4.0, 3.8, 3.5, 1.0]);
        self.write_f32(0x06_0000 + 0x730, &[0.3, 0.7, 0.64]);
        self.write_f32(0x06_0000 + 0x740, &[4.0, 3.8, 3.5, 1.0]);
        let hi_lo = ((f32_to_f16_bits(2.0) as u32) << 16) | (f32_to_f16_bits(0.1) as u32);
        self.write_u32(0x06_0000 + 0x1c0, &[hi_lo; 4]);
        self.write_u32(0x06_0000 + 0x1f8, &[hi_lo; 4]);
        self.write_f32(0x06_0000 + 0x930, &[100.0]);

        // s0.178, s0.180, s1.11, s1.12
        let mut c_ramp = vec![0.0f32; 256];
        for (i, f) in c_ramp.iter_mut().enumerate() {
            *f = 0.4f32 + ((i % 23) as f32) * 0.08;
        }
        self.write_f32(0x08_0000, &c_ramp);
        self.write_f32(0x07_0000, &c_ramp);
        self.write_u32(0x07_0000 + 0x1c0, &[hi_lo; 8]);
        self.write_f32(0x0a_0000, &c_ramp);
        self.write_f32(0x0b_0000, &c_ramp);
        self.write_f32(0x0b_0000 + 0xc8, &[100.0]);
    }

    fn set_sun(&self, val: u16) {
        let data: Vec<u8> = std::iter::repeat_n(val.to_le_bytes(), 427 * 240)
            .flatten()
            .collect();
        self.t.host
            .backend
            .upload_texture(&self.tex_sun, 0, 0, &data, 427 * 2, 0);
    }

    fn draw(&mut self, vs: &HostShader, ps: &HostShader, k2: [u32; 4], name: &str) -> (Vec<[f32; 4]>, Vec<u32>) {
        let state = Graphics::guess_base().for_draw(
            vec![Format::Rgba16Float, Format::R32Uint, Format::Rgba8Unorm],
            None,
            vec![],
            &[],
            false,
        );
        let Pipe::Render(pso, binding) = self.t.render_pipe(vs, Some(ps), &state, name) else {
            panic!("render_pipe {name}: {:?}", self.t.shaders);
        };
        let mut list = NativeList::default();
        list.set_heaps(Some(&self.vheap), None);
        list.set_render_targets(&[self.c0.clone(), self.c1.clone(), self.c2.clone()], None);
        list.clear_render_target(&self.c0, [0.0; 4]);
        list.clear_render_target(&self.c1, [0.0; 4]);
        list.set_viewport(Some(Viewport {
            x: 0.0,
            y: 0.0,
            width: W as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }));
        list.set_scissor(Some([0, 0, W as i32, H as i32]));
        list.set_graphics_pipeline(&pso, Topology::Triangles);
        list.set_graphics_binding(binding);
        if std::env::var_os("BUG_A_REALVS").is_some() {
            // Real VS 6d94 reads vbf30/vbn412 attributes: fullscreen triangle VB.
            let va = self.va_base + 0x38_0000;
            let key = va as usize + 999;
            self.t.host.register_buffer(key, va, 84);
            let verts: [f32; 21] = [
                -1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
                3.0, -1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
                -1.0, 3.0, 0.0, 1.0, 1.0, 1.0, 1.0,
            ];
            let bytes: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), va as *mut u8, bytes.len());
            }
            list.set_vertex_buffer(0, va);
            self.buf_keys.push(key);
        }
        list.set_graphics_root_table(0, &self.vheap, 0);
        list.set_graphics_root_table(1, &self.vheap, 181);
        list.set_graphics_root_constants(2, &k2);
        list.draw_instanced(3, 1, 0, 0).unwrap();
        let q = self.t.host.backend.create_queue().unwrap();
        let f = self.t.host.backend.create_fence(0).unwrap();
        self.t.host.execute(&q, &[&list], &[], &[(&f, 1)]).unwrap();
        assert!(self.t.host.backend.wait(&f, 1, 10_000), "GPU did not finish");

        let mut b0 = vec![0u8; W * H * 8];
        let mut b1 = vec![0u8; W * H * 4];
        self.t.host.backend.read_texture(&self.c0, 0, 0, &mut b0, W * 8, 0);
        self.t.host.backend.read_texture(&self.c1, 0, 0, &mut b1, W * 4, 0);
        let c0_f: Vec<[f32; 4]> = b0
            .chunks_exact(8)
            .map(|c| {
                [
                    f16_to_f32(u16::from_le_bytes([c[0], c[1]])),
                    f16_to_f32(u16::from_le_bytes([c[2], c[3]])),
                    f16_to_f32(u16::from_le_bytes([c[4], c[5]])),
                    f16_to_f32(u16::from_le_bytes([c[6], c[7]])),
                ]
            })
            .collect();
        let m1_u: Vec<u32> = b1
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        (c0_f, m1_u)
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = self.va_base;
        for &k in &self.tex_keys {
            crate::descriptor::forget(k);
        }
        for &k in &self.buf_keys {
            crate::descriptor::forget(k);
        }
    }
}

fn scan_cliffs(tag: &str, c0: &[[f32; 4]], m1: &[u32]) {
    let mut best_dx = 0.0f32;
    let mut best_dx_at = (0, 0);
    let mut best_ratio = 0.0f32;
    let mut best_ratio_at = (0, 0);
    let mut best_m1_dx = 0.0f32;
    let mut best_m1_at = (0, 0);
    let mut c0_min = f32::INFINITY;
    let mut c0_max = f32::NEG_INFINITY;
    for y in 0..H {
        for x in 0..W {
            let p = c0[y * W + x];
            let lum = p[0] + p[1] + p[2];
            if lum.is_finite() {
                c0_min = c0_min.min(lum);
                c0_max = c0_max.max(lum);
            }
            if x + 1 < W {
                let q = c0[y * W + x + 1];
                let qlum = q[0] + q[1] + q[2];
                let dx = (lum - qlum).abs();
                if dx > best_dx {
                    best_dx = dx;
                    best_dx_at = (x, y);
                }
                let lo = lum.min(qlum);
                let hi = lum.max(qlum);
                if lo > 0.002 && hi / lo > best_ratio {
                    best_ratio = hi / lo;
                    best_ratio_at = (x, y);
                }
                let m0 = decode_e5m5(m1[y * W + x]);
                let m1n = decode_e5m5(m1[y * W + x + 1]);
                let mdx = (m0[0] + m0[1] + m0[2] - (m1n[0] + m1n[1] + m1n[2])).abs();
                if mdx > best_m1_dx {
                    best_m1_dx = mdx;
                    best_m1_at = (x, y);
                }
            }
        }
    }
    eprintln!(
        "{tag:24}: c0=[{c0_min:.4}..{c0_max:.4}] px0={:?} m1_0={:#x} max_dx={best_dx:.4}@{best_dx_at:?} max_ratio={best_ratio:.2}x@{best_ratio_at:?} m1_dx={best_m1_dx:.4}@{best_m1_at:?}",
        c0[100 * W + 100], m1[100 * W + 100]
    );
}

#[test]
fn bug_a_debug_nan() {
    let Some(mut rig) = Rig::new() else { return };
    let vs = make_vs();
    // 1. Trivial PS writing (0.5, 0.25, 0.125, 1.0) to check RT readback
    let ps_trivial_words: Vec<u32> = vec![
        0x7E04_02F0, // v2 = 0.5
        0x7E06_02FF, 0x3E80_0000, // v3 = 0.25
        0x7E08_02FF, 0x3E00_0000, // v4 = 0.125
        0x7E0A_02F2, // v5 = 1.0
        0xF800_180F, 0x0504_0302, // exp mrt0 v2, v3, v4, v5 done vm
        0xBF81_0000,
    ];
    let ps_triv_bytes: Vec<u8> = ps_trivial_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ps_triv_c = baremetal_shader::emit::graphics::container(HwStage::Ps, &ps_triv_bytes, &[0; 0x10]).unwrap();
    let ps_triv = shaders::translate_targets(&ps_triv_c, 2).unwrap();
    let (c0_t, m1_t) = rig.draw(&vs, &ps_triv, [0; 4], "trivial");
    eprintln!("TRIVIAL (100,100)={:?} m1={:#x}", c0_t[100 * W + 100], m1_t[100 * W + 100]);

    // 2. Also inspect ba66 with different c0/s1 patterns
    let mut g0 = vec![0u8; W * H * 4];
    for y in 0..H {
        for x in 0..W {
            let ox = ((x * 4 + 100) & 0xfff) as u32;
            let oy = ((y * 8 + 100) & 0xfff) as u32;
            let packed = ox | (oy << 12);
            let o = (y * W + x) * 4;
            g0[o..o+4].copy_from_slice(&[0, (packed & 0xff) as u8, ((packed >> 8) & 0xff) as u8, ((packed >> 16) & 0xff) as u8]);
        }
    }
    rig.t.host.backend.upload_texture(&rig.tex_g0, 0, 0, &g0, W * 4, 0);
    rig.set_sun(0x003e);

    // Check raw u16 bytes of c0 for ba66 and 0e52
    for hash in ["ba66ea8531eb0b39", "0e5236d5c4fba0e9"] {
        let ps = translate_cached(hash);
        let state = Graphics::guess_base().for_draw(
            vec![Format::Rgba16Float, Format::R32Uint, Format::Rgba8Unorm],
            None,
            vec![],
            &[],
            false,
        );
        let Pipe::Render(pso, binding) = rig.t.render_pipe(&vs, Some(&ps), &state, hash) else { panic!() };
        let mut list = NativeList::default();
        list.set_heaps(Some(&rig.vheap), None);
        list.set_render_targets(&[rig.c0.clone(), rig.c1.clone(), rig.c2.clone()], None);
        list.clear_render_target(&rig.c0, [0.0; 4]);
        list.clear_render_target(&rig.c1, [0.0; 4]);
        list.set_viewport(Some(Viewport { x: 0.0, y: 0.0, width: W as f32, height: H as f32, min_depth: 0.0, max_depth: 1.0 }));
        list.set_scissor(Some([0, 0, W as i32, H as i32]));
        list.set_graphics_pipeline(&pso, Topology::Triangles);
        list.set_graphics_binding(binding);
        if std::env::var_os("BUG_A_REALVS").is_some() {
            // Real VS 6d94 reads vbf30/vbn412 attributes: fullscreen triangle VB.
            let va = rig.va_base + 0x38_0000;
            let key = va as usize + 999;
            rig.t.host.register_buffer(key, va, 84);
            let verts: [f32; 21] = [
                -1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
                3.0, -1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
                -1.0, 3.0, 0.0, 1.0, 1.0, 1.0, 1.0,
            ];
            let bytes: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), va as *mut u8, bytes.len());
            }
            list.set_vertex_buffer(0, va);
            rig.buf_keys.push(key);
        }
        list.set_graphics_root_table(0, &rig.vheap, 0);
        list.set_graphics_root_table(1, &rig.vheap, 181);
        list.set_graphics_root_constants(2, &[7, 1, 0, 0]);
        list.draw_instanced(3, 1, 0, 0).unwrap();
        let q = rig.t.host.backend.create_queue().unwrap();
        let f = rig.t.host.backend.create_fence(0).unwrap();
        rig.t.host.execute(&q, &[&list], &[], &[(&f, 1)]).unwrap();
        assert!(rig.t.host.backend.wait(&f, 1, 10_000));
        let mut b0 = vec![0u8; W * H * 8];
        rig.t.host.backend.read_texture(&rig.c0, 0, 0, &mut b0, W * 8, 0);
        let idx = (100 * W + 100) * 8;
        let words = [
            u16::from_le_bytes([b0[idx], b0[idx+1]]),
            u16::from_le_bytes([b0[idx+2], b0[idx+3]]),
            u16::from_le_bytes([b0[idx+4], b0[idx+5]]),
            u16::from_le_bytes([b0[idx+6], b0[idx+7]]),
        ];
        eprintln!("{hash} raw u16@100,100 = [{:#06x}, {:#06x}, {:#06x}, {:#06x}]", words[0], words[1], words[2], words[3]);
        // Print user_data of ps!
        eprintln!("  ps user_data={:?}", ps.user_data);
    }
}

#[test]
fn bug_a_sweep_all() {
    let Some(mut rig) = Rig::new() else { return };
    let vs = make_vs();

    // 1. Octahedral normal gradient sweep across whole 853x480 screen:
    // Match oct_x = (x * 4) & 0xfff, oct_y = (y * 8) & 0xfff
    let mut g0 = vec![0u8; W * H * 4];
    for y in 0..H {
        for x in 0..W {
            let ox = ((x * 4 + 100) & 0xfff) as u32;
            let oy = ((y * 8 + 100) & 0xfff) as u32;
            let packed = ox | (oy << 12);
            let o = (y * W + x) * 4;
            g0[o] = 0;
            g0[o + 1] = (packed & 0xff) as u8;
            g0[o + 2] = ((packed >> 8) & 0xff) as u8;
            g0[o + 3] = ((packed >> 16) & 0xff) as u8;
        }
    }
    rig.t.host.backend.upload_texture(&rig.tex_g0, 0, 0, &g0, W * 4, 0);

    // 1a. Sun OFF (0x003e) and Sun ON (0xffff) on major active shaders
    for (sun_label, sun_val) in [("sun_off_003e", 0x003eu16), ("sun_on_ffff", 0xffff)] {
        rig.set_sun(sun_val);
        for (hash, k0, k1) in [
            ("ba66ea8531eb0b39", 0x00, 1),
            ("524e9cdefbf8108c", 0x00, 2),
            ("971f69fc37597dd3", 0x05, 1),
            ("549b3c1ff2e3ec29", 0x06, 1),
            ("0e5236d5c4fba0e9", 0x07, 1),
            ("79a3f993e8d73795", 0x07, 2),
            ("de3a74ef93b19a53", 0x25, 1),
            ("2ee4c9e79bbb4bfa", 0x13, 1),
            ("d68f20375c91c971", 0x15, 1),
            ("683031dd4e446ec0", 0x1d, 1),
        ] {
            let ps = translate_cached(hash);
            let name = format!("{}_{}", &hash[..4], sun_label);
            let (c0, m1) = rig.draw(&vs, &ps, [k0, k1, 0, 0], &name);
            scan_cliffs(&name, &c0, &m1);
        }
    }

    // 2. Load actual snap_flow_114 PPMs (Frame 2) and test Neck y=310 / Hoodie y=366
    let sf = "/Users/molly/.gemini/antigravity/brain/ab64b87f-7ec0-41c1-930d-7ed291f9ccdf/scratch/snap_flow_114/snap_flow";
    let (_, _, g0_rgb) = load_ppm(&format!("{sf}/late_8495870000_f28_853x480.ppm"));
    let (_, _, g1_rgb) = load_ppm(&format!("{sf}/late_84956b0000_f28_853x480.ppm"));
    let (_, _, g2_rgb) = load_ppm(&format!("{sf}/late_84954f0000_f28_853x480.ppm"));
    let (_, _, g3_rgb) = load_ppm(&format!("{sf}/late_8495330000_f28_853x480.ppm"));
    let (_, _, bent_rgb) = load_ppm(&format!("{sf}/late_8488510000_f24_853x480.ppm"));
    rig.t.host.backend.upload_texture(&rig.tex_albedo, 0, 0, &rgb_to_rgba(&g3_rgb, 255), W * 4, 0);
    rig.t.host.backend.upload_texture(&rig.tex_g2, 0, 0, &rgb_to_rgba(&g2_rgb, 255), W * 4, 0);
    // Test g0 from snap_flow with alpha swept across y-bands (A=128 first, then A=y&0xff)
    let mut g0_real = rgb_to_rgba(&g0_rgb, 128);
    // Overwrite rows 0..256 with Hoodie (538,366) on even x and (539,366) on odd x, A = y
    let p538 = (366 * W + 538) * 3;
    let p539 = (366 * W + 539) * 3;
    for y in 0..256 {
        for x in 0..W {
            let src = if x & 1 == 0 { &g0_rgb[p538..p538 + 3] } else { &g0_rgb[p539..p539 + 3] };
            let o = (y * W + x) * 4;
            g0_real[o..o + 4].copy_from_slice(&[src[0], src[1], src[2], y as u8]);
        }
    }
    rig.t.host.backend.upload_texture(&rig.tex_g0, 0, 0, &g0_real, W * 4, 0);
    let mut bent_real = vec![0u8; W * H * 4];
    for i in 0..W * H {
        let r = ((bent_rgb[i * 3] as u32 * 1023) / 255) & 0x3ff;
        let g = ((bent_rgb[i * 3 + 1] as u32 * 1023) / 255) & 0x3ff;
        let b = ((bent_rgb[i * 3 + 2] as u32 * 1023) / 255) & 0x3ff;
        let w = r | (g << 10) | (b << 20) | (3 << 30);
        bent_real[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    rig.t.host.backend.upload_texture(&rig.tex_bent, 0, 0, &bent_real, W * 4, 0);
    rig.set_sun(0x003e);

    for (hash, mat_a, k0, k1) in [
        ("0e5236d5c4fba0e9", 0x07u8, 0x07, 1),
        ("2ee4c9e79bbb4bfa", 0x13u8, 0x13, 1),
        ("d68f20375c91c971", 0x15u8, 0x15, 1),
        ("ba66ea8531eb0b39", 0x00u8, 0x00, 1),
        ("549b3c1ff2e3ec29", 0x06u8, 0x06, 1),
        ("683031dd4e446ec0", 0x1du8, 0x1d, 1),
    ] {
        rig.t.host.backend.upload_texture(&rig.tex_g1, 0, 0, &rgb_to_rgba(&g1_rgb, mat_a), W * 4, 0);
        let ps = translate_cached(hash);
        let name = format!("hoodie_{}", &hash[..4]);
        let (c0, m1) = rig.draw(&vs, &ps, [k0, k1, 0, 0], &name);
        scan_cliffs(&name, &c0, &m1);
        // Also check max ratio on y in 0..256 (even vs odd)
        let mut worst = 0.0f32;
        let mut worst_y = 0;
        for y in 0..256 {
            let a = c0[y * W + 100];
            let b = c0[y * W + 101];
            let la = a[0] + a[1] + a[2];
            let lb = b[0] + b[1] + b[2];
            let r = la.max(lb) / la.min(lb).max(1e-6);
            if r > worst {
                worst = r;
                worst_y = y;
            }
        }
        eprintln!(
            "  {name} hoodie 538/539 worst A={worst_y}: even={:?} odd={:?} m1=({:#x},{:#x})",
            c0[worst_y * W + 100],
            c0[worst_y * W + 101],
            m1[worst_y * W + 100],
            m1[worst_y * W + 101],
        );
    }
}

/// TEMP BUG_A PROBE: d68f with snap_flow G-buffers but the real light buffers +
/// cluster texture dumped from a live run (bufcap6). Baseline (rig defaults)
/// first, then real data overwrites the same rig pool slots.
#[test]
fn bug_a_real_buffers() {
    let Some(mut rig) = Rig::new() else { return };
    let vs = make_vs();
    let sf = "/Users/molly/.gemini/antigravity/brain/ab64b87f-7ec0-41c1-930d-7ed291f9ccdf/scratch/snap_flow_114/snap_flow";
    let bc6 = "/private/var/folders/q8/vh18z1h10cgd1j5lr_y2m43w0000gn/T/opencode/bufcap6";
    let (_, _, g0_rgb) = load_ppm(&format!("{bc6}/t63_140_843b9e0000.ppm"));
    let (_, _, g0_a) = load_ppm(&format!("{bc6}/t63_140_843b9e0000_alpha.ppm"));
    let (_, _, g1_rgb) = load_ppm(&format!("{bc6}/t14_140_843b820000.ppm"));
    let (_, _, g1_a) = load_ppm(&format!("{bc6}/t14_140_843b820000_alpha.ppm"));
    let (_, _, g2_rgb) = load_ppm(&format!("{bc6}/t26_140_843b660000.ppm"));
    let (_, _, g2_a) = load_ppm(&format!("{bc6}/t26_140_843b660000_alpha.ppm"));
    let (_, _, g3_rgb) = load_ppm(&format!("{bc6}/t13_140_843b4a0000.ppm"));
    let (_, _, g3_a) = load_ppm(&format!("{bc6}/t13_140_843b4a0000_alpha.ppm"));
    let (_, _, bent_rgb) = load_ppm(&format!("{bc6}/t36_140_8465c60000_f24.ppm"));
    let with_alpha = |rgb: &[u8], a: &[u8]| -> Vec<u8> {
        let mut out = vec![0u8; W * H * 4];
        for i in 0..W * H {
            out[i * 4..i * 4 + 4].copy_from_slice(&[rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2], a[i * 3]]);
        }
        out
    };
    rig.t.host.backend.upload_texture(&rig.tex_albedo, 0, 0, &with_alpha(&g3_rgb, &g3_a), W * 4, 0);
    rig.t.host.backend.upload_texture(&rig.tex_g2, 0, 0, &with_alpha(&g2_rgb, &g2_a), W * 4, 0);
    rig.t.host.backend.upload_texture(&rig.tex_g0, 0, 0, &with_alpha(&g0_rgb, &g0_a), W * 4, 0);
    let mut bent_real = vec![0u8; W * H * 4];
    for i in 0..W * H {
        let r = ((bent_rgb[i * 3] as u32 * 1023) / 255) & 0x3ff;
        let g = ((bent_rgb[i * 3 + 1] as u32 * 1023) / 255) & 0x3ff;
        let b = ((bent_rgb[i * 3 + 2] as u32 * 1023) / 255) & 0x3ff;
        let w = r | (g << 10) | (b << 20) | (3 << 30);
        bent_real[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    rig.t.host.backend.upload_texture(&rig.tex_bent, 0, 0, &bent_real, W * 4, 0);
    rig.t.host.backend.upload_texture(&rig.tex_g1, 0, 0, &with_alpha(&g1_rgb, &g1_a), W * 4, 0);
    rig.set_sun(0x003e);
    let ps = translate_cached("d68f20375c91c971");
    let (c0, m1) = rig.draw(&vs, &ps, [0x15, 1, 0, 0], "real_base");
    eprintln!(
        "real_base NaN px: {}",
        c0.iter().filter(|p| p.iter().any(|v| v.is_nan())).count()
    );
    scan_cliffs("real_base_d68f", &c0, &m1);
    eprintln!("real_base px(100,100)={:?} m1={:#x}", c0[100 * W + 100], m1[100 * W + 100]);

    // Real buffers from the bufcap6 live capture (resolved via descriptor_map + d68f_tables).
    let bc = "/private/var/folders/q8/vh18z1h10cgd1j5lr_y2m43w0000gn/T/opencode/bufcap6/buffers";
    let put = |rig: &Rig, off: usize, file: &str, max: usize| {
        let data = std::fs::read(format!("{bc}/{file}")).expect("real buffer file");
        let n = data.len().min(max);
        // SAFETY: rig pool offsets are its own registered buffer regions.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), (rig.va_base + off as u64) as *mut u8, n);
        }
        eprintln!("fed {file} -> pool {off:#x} ({n} bytes)");
    };
    put(&rig, 0x0c_0000, "buf_2009aced980_7139873e00_26624.bin", 26624);
    put(&rig, 0x20_0000, "view_s0_50197_78810ea740_4194304.bin", 0x80000);
    put(&rig, 0x04_0000, "view_s0_501a8_710fbdc200_4194304.bin", 0x800);
    put(&rig, 0x10_0000, "view_s0_501ba_787af90000_4194304.bin", 0x100000);
    put(&rig, 0x05_0000, "view_s0_501bc_710fbdd500_4194304.bin", 0x400);
    put(&rig, 0x09_0000, "view_s1_10b5ff_78786fbce0_4194304.bin", 0x400);
    // Real cluster texture (107x60x13 R32) + sun texture (427x240 R16).
    let clust = std::fs::read(format!("{bc}/tex_s1_10_20082395140_107x60_13.bin")).expect("cluster tex");
    let stride = 107 * 60 * 4;
    eprintln!("cluster file {} bytes, slice stride guess {}", clust.len(), stride);
    for sl in 0..13 {
        let s = sl * stride;
        if s + stride <= clust.len() {
            rig.t.host.backend.upload_texture(&rig.tex_clust, 0, sl, &clust[s..s + stride], 107 * 4, 0);
        }
    }
    if let Ok(sun) = std::fs::read(format!("{bc}/tex_s1_9_2009ace9ba0_427x240_1.bin")) {
        rig.t.host.backend.upload_texture(&rig.tex_sun, 0, 0, &sun, 427 * 2, 0);
    }
    let (c0, m1) = rig.draw(&vs, &ps, [0x15, 1, 0, 0], "real_fed");
    scan_cliffs("real_fed_d68f", &c0, &m1);
    eprintln!("real_fed px(100,100)={:?} m1={:#x}", c0[100 * W + 100], m1[100 * W + 100]);
    for x in 480..495usize {
        eprintln!("real_fed row136 x={x} c0={:?} m1={:#x}", c0[136 * W + x], m1[136 * W + x]);
    }
    // Bisect: re-feed all real buffers, then zero one region at a time and redraw.
    let regions: [(&str, usize, usize, &str, usize); 6] = [
        ("s0.4", 0x0c_0000, 26624, "buf_2009aced980_7139873e00_26624.bin", 26624),
        ("s0.7", 0x20_0000, 0x80000, "view_s0_50197_78810ea740_4194304.bin", 0x80000),
        ("s0.24", 0x04_0000, 0x800, "view_s0_501a8_710fbdc200_4194304.bin", 0x800),
        ("s0.42", 0x10_0000, 0x100000, "view_s0_501ba_787af90000_4194304.bin", 0x100000),
        ("s0.44", 0x05_0000, 0x400, "view_s0_501bc_710fbdd500_4194304.bin", 0x400),
        ("s1.4", 0x09_0000, 0x400, "view_s1_10b5ff_78786fbce0_4194304.bin", 0x400),
    ];
    let nan_count = |c0: &[[f32; 4]]| c0.iter().filter(|p| p.iter().any(|v| v.is_nan())).count();
    eprintln!("bisect baseline NaN px: {}", nan_count(&c0));
    for (label, off, size, file, max) in regions {
        for (_, o2, _, f2, m2) in regions {
            put(&rig, o2, f2, m2);
        }
        // SAFETY: rig pool regions are its own registered buffers.
        unsafe {
            std::ptr::write_bytes((rig.va_base + off as u64) as *mut u8, 0, size);
        }
        let _ = file;
        let (c0z, _m1z) = rig.draw(&vs, &ps, [0x15, 1, 0, 0], &format!("zero_{label}"));
        eprintln!(
            "zero {label}: NaN px={} px136,486={:?}",
            nan_count(&c0z),
            c0z[136 * W + 486]
        );
    }
    // Cluster texture zeroed (all real buffers restored first).
    for (_, o2, _, f2, m2) in regions {
        put(&rig, o2, f2, m2);
    }
    for sl in 0..13 {
        rig.t.host.backend.upload_texture(&rig.tex_clust, 0, sl, &vec![0u8; 107 * 60 * 4], 107 * 4, 0);
    }
    let (c0z, _m1z) = rig.draw(&vs, &ps, [0x15, 1, 0, 0], "zero_cluster");
    eprintln!(
        "zero cluster: NaN px={} px136,486={:?}",
        nan_count(&c0z),
        c0z[136 * W + 486]
    );

    // Compare against the real MRT0 from the same dump (tonemap inverted):
    // largest |log(rig/real)| pixels in the face region.
    let bc6root = "/private/var/folders/q8/vh18z1h10cgd1j5lr_y2m43w0000gn/T/opencode/bufcap6";
    {
        let (_, _, real_rgb) = load_ppm(&format!("{bc6root}/t82_140_71125d0000_f10.ppm"));
        let inv = |o: u8| -> f32 {
            let t = o as f32 / 255.0;
            let v = t * t;
            if v >= 0.999 { 1e6 } else { v / (1.0 - v) }
        };
        let mut worst: Vec<(f32, usize, usize)> = Vec::new();
        for y in 120..340 {
            for x in 380..680usize {
                let i = (y * W + x) * 3;
                let real = (inv(real_rgb[i]) + inv(real_rgb[i + 1]) + inv(real_rgb[i + 2])) / 3.0;
                let got = c0[y * W + x];
                let gl = (got[0] + got[1] + got[2]) / 3.0;
                if real > 0.01 && gl > 1e-9 {
                    worst.push(((gl / real).ln().abs(), x, y));
                }
            }
        }
        worst.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        eprintln!("real_fed worst log-ratio pixels (face region):");
        for (d, x, y) in worst.iter().take(12) {
            let i = (y * W + x) * 3;
            let real = (inv(real_rgb[i]) + inv(real_rgb[i + 1]) + inv(real_rgb[i + 2])) / 3.0;
            eprintln!(
                "  ({x},{y}) logdiff={d:.2} rig={:?} real_lum={real:.4} m1={:#x}",
                c0[y * W + x],
                m1[y * W + x]
            );
        }
        // Cliff scan with a floor suited to rig magnitudes.
        let mut best = (0f32, 0usize, 0usize);
        for y in 120..340 {
            for x in 380..680usize {
                let a = c0[y * W + x];
                let b = c0[y * W + x + 1];
                let la = a[0] + a[1] + a[2];
                let lb = b[0] + b[1] + b[2];
                if la.min(lb) > 1e-7 {
                    let r = la.max(lb) / la.min(lb);
                    if r > best.0 {
                        best = (r, x, y);
                    }
                }
            }
        }
        eprintln!("real_fed cliff scan: ratio={:.2}x at ({},{})", best.0, best.1, best.2);
    }
}

/// TEMP BUG_A PROBE: same-frame replay from bufcap15 - raw tex_s0 dumps (G-buffers,
/// bent, GI placed views, GI array) + light buffers resolved via that capture's own
/// descriptor_map/d68f_tables. Latest-mtime file per slot wins (multi-attempt dirs).
#[test]
fn bug_a_same_frame() {
    let Some(mut rig) = Rig::new() else { return };
    let vs = if std::env::var_os("BUG_A_REALVS").is_some() {
        translate_cached("6d947f878466d04f")
    } else {
        make_vs()
    };
    let hash_pre = std::env::var("BUG_A_HASH").unwrap_or_default();
    let bc = if hash_pre.starts_with("7bff") {
        "/private/var/folders/q8/vh18z1h10cgd1j5lr_y2m43w0000gn/T/opencode/bufcap108"
    } else {
        "/private/var/folders/q8/vh18z1h10cgd1j5lr_y2m43w0000gn/T/opencode/bufcap46"
    };
    let bufdir = format!("{bc}/buffers");
    // TEMP Bug A probe: coherent single-event selection - anchor on the
    // anchor slot's latest dump, then nearest-mtime file per prefix.
    let anchor_t = {
        let apfx = if hash_pre.starts_with("7bff") { "tex_s0_124_" } else { "tex_s0_146_" };
        let mut bt: Option<std::time::SystemTime> = None;
        if let Ok(rd) = std::fs::read_dir(&bufdir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.file_name().unwrap().to_string_lossy().starts_with(apfx) {
                    if let Ok(m) = e.metadata().and_then(|m| m.modified()) {
                        if bt.is_none_or(|b| m >= b) {
                            bt = Some(m);
                        }
                    }
                }
            }
        }
        bt.unwrap_or(std::time::SystemTime::UNIX_EPOCH)
    };
    eprintln!("same_frame anchor_t={anchor_t:?}");
    let latest = |dir: &str, prefix: &str| -> std::path::PathBuf {
        let dist = |m: std::time::SystemTime| -> u128 {
            m.duration_since(anchor_t).map(|d| d.as_millis()).unwrap_or_else(|e| e.duration().as_millis())
        };
        let mut best: Option<(u128, std::path::PathBuf)> = None;
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            let name = p.file_name().unwrap().to_string_lossy();
            if name.starts_with(prefix) {
                let m = e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                let d = dist(m);
                if best.as_ref().is_none_or(|(bd, _)| d <= *bd) {
                    best = Some((d, p));
                }
            }
        }
        best.unwrap_or_else(|| panic!("no file with prefix {prefix} in {dir}")).1
    };
    let read_latest = |prefix: &str| -> Vec<u8> {
        let p = latest(&bufdir, prefix);
        eprintln!("same_frame using {}", p.display());
        std::fs::read(&p).expect("read dump file")
    };
    let up = |rig: &Rig, tex: &Rc<<Metal as ResourceBackend>::Texture>, data: &[u8], bpp: usize| {
        assert!(data.len() >= W * H * bpp, "short tex dump {} < {}", data.len(), W * H * bpp);
        rig.t.host.backend.upload_texture(tex, 0, 0, &data[..W * H * bpp], W * bpp, 0);
    };
    let mut gi72: Vec<u8> = Vec::new();
    let stride72 = 128 * 128 * 8;
    if hash_pre.starts_with("7bff") {
        // TEMP Bug A probe: only the slots 7bff638d loads (bufcap65 dumps).
        up(&rig, &rig.tex_g1.clone(), &read_latest("tex_s0_125_"), 4);
        up(&rig, &rig.tex_g2.clone(), &read_latest("tex_s0_94_"), 4);
        up(&rig, &rig.tex_albedo.clone(), &read_latest("tex_s0_158_"), 4);
        up(&rig, &rig.tex_g3_raw.clone(), &read_latest("tex_s0_73_"), 4);
        up(&rig, &rig.tex_depth.clone(), &read_latest("tex_s0_54_"), 4);
    } else {
        up(&rig, &rig.tex_g0.clone(), &read_latest("tex_s0_146_"), 4);
        up(&rig, &rig.tex_g1.clone(), &read_latest("tex_s0_125_"), 4);
        up(&rig, &rig.tex_g2.clone(), &read_latest("tex_s0_94_"), 4);
        up(&rig, &rig.tex_albedo.clone(), &read_latest("tex_s0_158_"), 4);
        up(&rig, &rig.tex_g3_raw.clone(), &read_latest("tex_s0_73_"), 4);
        up(&rig, &rig.tex_bent.clone(), &read_latest("tex_s0_134_"), 4);
        up(&rig, &rig.tex_depth.clone(), &read_latest("tex_s0_54_"), 4);
        // Coverage (slot 95): optional - not every capture dumped it.
        let cov_path = std::fs::read_dir(&bufdir).ok().and_then(|rd| {
            rd.flatten()
                .filter_map(|e| {
                    let pth = e.path();
                    let name = pth.file_name()?.to_string_lossy();
                    name.starts_with("tex_s0_95_").then_some(pth)
                })
                .max_by_key(|pth| pth.metadata().and_then(|m| m.modified()).unwrap_or(std::time::SystemTime::UNIX_EPOCH))
        });
        if let Some(pth) = cov_path {
            eprintln!("same_frame using {}", pth.display());
            let data = std::fs::read(&pth).expect("read dump file");
            up(&rig, &rig.tex_cov.clone(), &data, 1);
        }
        if let Some(pth) = std::fs::read_dir(&bufdir).ok().and_then(|rd| {
            rd.flatten()
                .filter_map(|e| {
                    let pth = e.path();
                    let name = pth.file_name()?.to_string_lossy();
                    name.starts_with("tex_s0_109_").then_some(pth)
                })
                .max_by_key(|pth| pth.metadata().and_then(|m| m.modified()).unwrap_or(std::time::SystemTime::UNIX_EPOCH))
        }) {
            eprintln!("same_frame using {}", pth.display());
            let data = std::fs::read(&pth).expect("read dump file");
            up(&rig, &rig.tex_s109.clone(), &data, 4);
        }
        up(&rig, &rig.tex_gi0.clone(), &read_latest("tex_s0_126_"), 4);
        up(&rig, &rig.tex_gi1.clone(), &read_latest("tex_s0_50_"), 4);
        up(&rig, &rig.tex_gi2.clone(), &read_latest("tex_s0_57_"), 4);
        gi72 = read_latest("tex_s0_72_");
        assert!(gi72.len() >= stride72 * 7, "short gi72 dump");
        for sl in 0..7 {
            rig.t.host.backend.upload_texture(
                &rig.tex_gi_arr,
                0,
                sl,
                &gi72[sl * stride72..(sl + 1) * stride72],
                128 * 8,
                0,
            );
        }
    }
    if hash_pre.starts_with("7bff") {
        // TEMP Bug A probe: 7bff638d entry feeds (bufcap64 dumps).
        up(&rig, &rig.tex_e124.clone(), &read_latest("tex_s0_124_"), 4);
        let d62 = read_latest("tex_s0_62_");
        assert!(d62.len() >= 16384, "short tex_s0_62 dump {}", d62.len());
        rig.t.host.backend.upload_texture(&rig.tex_e62, 0, 0, &d62[..16384], 512, 0);
        let d145 = read_latest("tex_s0_145_");
        assert!(d145.len() >= 1024 * 1624, "short tex_s0_145 dump {}", d145.len());
        rig.t.host.backend.upload_texture(&rig.tex_e145, 0, 0, &d145[..1024 * 1624], 1024, 0);
        // 3D tile texture (slot 72): packed u32 texels, upload by z slice.
        // BUG_A_S72=array: the game's shape instead - 7 Rgba16Float slices into the D2Array.
        if std::env::var("BUG_A_S72").map(|v| v == "array").unwrap_or(false) {
            let data = read_latest("tex_s0_72_");
            let stride = 128 * 128 * 8;
            assert!(data.len() >= stride * 7, "tex_s0_72 dump len {}", data.len());
            for sl in 0..7 {
                rig.t.host.backend.upload_texture(&rig.tex_gi_arr, 0, sl, &data[sl * stride..(sl + 1) * stride], 128 * 8, 0);
            }
            eprintln!("same_frame fed tex_gi_arr (array mode) 7 slices");
        } else {
            let data = read_latest("tex_s0_72_");
            let slice_bytes = 128 * 128 * 4;
            assert!(data.len() >= slice_bytes, "tex_s0_72 dump len {}", data.len());
            for (z, chunk) in data.chunks_exact(slice_bytes).enumerate().take(16) {
                rig.t.host.backend.upload_texture(&rig.tex_e72_3d, 0, z, chunk, 128 * 4, 0);
            }
            eprintln!("same_frame fed tex_e72_3d {} slices", data.len() / slice_bytes);
        }
    }
    rig.set_sun(0x003e);
    let hash = std::env::var("BUG_A_HASH").unwrap_or_else(|_| "d68f20375c91c971".into());
    let k2: u32 = std::env::var("BUG_A_K2").ok().and_then(|v| u32::from_str_radix(&v, 16).ok()).unwrap_or(0x15);
    let ps = translate_cached(&hash);
    // TEMP: dump current DXIL for offline blur-chain inspection (llvm-dis).
    let _ = std::fs::write(
        "/private/var/folders/q8/vh18z1h10cgd1j5lr_y2m43w0000gn/T/opencode/d68f_current.dxil",
        &ps.dxil,
    );
    let nan_count = |c0: &[[f32; 4]]| c0.iter().filter(|p| p.iter().any(|v| v.is_nan())).count();
    let (c0, m1) = rig.draw(&vs, &ps, [k2, 1, 0, 0], "same_tex_only");
    eprintln!("same_tex_only NaN px: {}", nan_count(&c0));
    scan_cliffs("same_tex_only", &c0, &m1);

    // Light buffers + related views from the same capture, resolved by entry.
    let tables_txt = std::fs::read_to_string(format!("{bufdir}/d68f_tables.txt")).expect("tables");
    let (mut at0, mut at1) = (0u64, 0u64);
    for line in tables_txt.lines().skip(1) {
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.len() == 3 {
            match p[0] {
                "0" => at0 = u64::from_str_radix(p[2], 16).unwrap(),
                "1" => at1 = u64::from_str_radix(p[2], 16).unwrap(),
                _ => {}
            }
        }
    }
    eprintln!("same_frame tables at0={at0:#x} at1={at1:#x}");
    let desc_txt = std::fs::read_to_string(format!("{bufdir}/descriptor_map.txt")).expect("desc map");
    let mut entry_key: std::collections::HashMap<(u64, usize), usize> = std::collections::HashMap::new();
    let mut heap0 = 0u64;
    for line in desc_txt.lines().skip(1) {
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.len() >= 3 {
            if let (Ok(h), Ok(e), Ok(k)) = (
                u64::from_str_radix(p[0], 16),
                p[1].parse::<usize>(),
                usize::from_str_radix(p[2], 16),
            ) {
                if heap0 == 0 {
                    heap0 = h;
                }
                entry_key.insert((h, e), k);
            }
        }
    }
    let heap_of = |at: u64| -> u64 {
        // d68f_tables heap column carries the heap start; re-read it.
        for line in tables_txt.lines().skip(1) {
            let p: Vec<&str> = line.split_whitespace().collect();
            if p.len() == 3 {
                if let Ok(a) = u64::from_str_radix(p[2], 16) {
                    if a == at {
                        return u64::from_str_radix(p[1], 16).unwrap_or(heap0);
                    }
                }
            }
        }
        heap0
    };
    let put_pool = |rig: &Rig, off: usize, data: &[u8], max: usize, label: &str| {
        let n = data.len().min(max);
        // SAFETY: rig pool offsets are its own registered buffer regions.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), (rig.va_base + off as u64) as *mut u8, n);
        }
        eprintln!("same_frame fed {label} -> pool {off:#x} ({n} bytes)");
    };
    let feed_entry = |rig: &Rig, heap: u64, entry: u64, off: usize, max: usize, slot: u64| {
        if let Some(k) = entry_key.get(&(heap, entry as usize)).copied().filter(|k| *k != 0) {
            let pref = format!("buf_{k:x}_");
            if let Ok(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| latest(&bufdir, &pref))) {
                let data = std::fs::read(&p).unwrap();
                put_pool(rig, off, &data, max, &format!("entry {entry:#x} buf"));
                return;
            }
        }
        let pref = format!("view_s{slot}_{entry:x}_");
        let p = latest(&bufdir, &pref);
        let data = std::fs::read(&p).unwrap();
        put_pool(rig, off, &data, max, &format!("entry {entry:#x} view"));
    };
    let h0 = heap_of(at0);
    let h1 = heap_of(at1);
    feed_entry(&rig, h0, at0 + 4, 0x0c_0000, 26624, 0);
    feed_entry(&rig, h0, at0 + 7, 0x20_0000, 0x80000, 0);
    feed_entry(&rig, h0, at0 + 24, 0x04_0000, 0x800, 0);
    feed_entry(&rig, h0, at0 + 42, 0x10_0000, 0x100000, 0);
    feed_entry(&rig, h0, at0 + 44, 0x05_0000, 0x400, 0);
    feed_entry(&rig, h1, at1 + 4, 0x09_0000, 0x400, 1);
    // TEMP Bug A probe: light buffer (entry 27) into the shared default pool block.
    feed_entry(&rig, h0, at0 + 27, 0x0, 0x40000, 0);
    // Real CBVs c171..180 + s1.11/12 into per-slot pool blocks.
    for c in 171..=180usize {
        let entry = at0 + c as u64;
        let pref = format!("view_s0_{entry:x}_");
        if let Ok(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| latest(&bufdir, &pref))) {
            match std::fs::read(&p) {
                Ok(data) => put_pool(&rig, 0x40_0000 + (c - 171) * 0x1000, &data, 0x1000, &format!("cbv c{c} entry {entry:#x}")),
                Err(e) => eprintln!("same_frame cbv c{c} read failed: {e}"),
            }
        } else if let Some(k) = entry_key.get(&(h0, entry as usize)).copied().filter(|k| *k != 0) {
            // TEMP Bug A probe: table-kind records have no view_s dump; use the buffer dump.
            let pref = format!("buf_{k:x}_");
            if let Ok(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| latest(&bufdir, &pref))) {
                if let Ok(data) = std::fs::read(&p) {
                    put_pool(&rig, 0x40_0000 + (c - 171) * 0x1000, &data, 0x1000, &format!("cbv c{c} entry {entry:#x} buf"));
                }
            } else {
                eprintln!("same_frame cbv c{c} entry {entry:#x}: no view or buf file");
            }
        } else if c == 173 {
            // TEMP Bug A probe: c173's record is table-kind with map key 0, so no
            // view_s/buf link survives in the dumps. Its buffer is the unique
            // 32304-byte dump in this capture (trace cbvs: t0.173 size 32304).
            let mut best: Option<(std::time::SystemTime, std::path::PathBuf)> = None;
            if let Ok(rd) = std::fs::read_dir(&bufdir) {
                for e in rd.flatten() {
                    let p = e.path();
                    if p.file_name().unwrap().to_string_lossy().ends_with("_32304.bin")
                        && let Ok(m) = e.metadata().and_then(|m| m.modified())
                        && best.as_ref().is_none_or(|(b, _)| m >= *b)
                    {
                        best = Some((m, p));
                    }
                }
            }
            match best {
                Some((_, p)) => {
                    let data = std::fs::read(&p).expect("read c173 buf");
                    put_pool(&rig, 0x40_0000 + (c - 171) * 0x1000, &data, 0x1000, &format!("cbv c{c} entry {entry:#x} by-size {}", p.display()));
                }
                None => eprintln!("same_frame cbv c{c} entry {entry:#x}: no 32304 buf file"),
            }
        } else {
            eprintln!("same_frame cbv c{c} entry {entry:#x}: no view file");
        }
    }
    for (entry_off, off) in [(11u64, 0x0a_0000usize), (12, 0x0b_0000)] {
        let entry = at1 + entry_off;
        let pref = format!("view_s1_{entry:x}_");
        if let Ok(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| latest(&bufdir, &pref))) {
            if let Ok(data) = std::fs::read(&p) {
                put_pool(&rig, off, &data, 0x400, &format!("cbv s1.{entry_off} entry {entry:#x}"));
            }
        }
    }
    // Cluster + sun textures.
    let clust = read_latest("tex_s1_10_");
    let stride = 107 * 60 * 4;
    eprintln!("same_frame cluster file {} bytes stride {}", clust.len(), stride);
    for sl in 0..13 {
        let s = sl * stride;
        if s + stride <= clust.len() {
            rig.t.host.backend.upload_texture(&rig.tex_clust, 0, sl, &clust[s..s + stride], 107 * 4, 0);
        }
    }
    if let Ok(sun) = std::fs::read(latest(&bufdir, "tex_s1_9_")) {
        rig.t.host.backend.upload_texture(&rig.tex_sun, 0, 0, &sun, 427 * 2, 0);
    }
    let (c0, m1) = rig.draw(&vs, &ps, [k2, 1, 0, 0], "same_fed_all");
    {
        // TEMP: dump rig MRT0 tonemapped like the game dump hook (glue.rs hdr path).
        let mut out = format!("P6\n{W} {H}\n255\n").into_bytes();
        for p in &c0 {
            for v in p.iter().take(3) {
                out.push(if v.is_finite() && *v > 0.0 {
                    ((v / (1.0 + v)).sqrt() * 255.0) as u8
                } else {
                    0
                });
            }
        }
        let _ = std::fs::write(
            "/private/var/folders/q8/vh18z1h10cgd1j5lr_y2m43w0000gn/T/opencode/rig_c0.ppm",
            &out,
        );
    }
    eprintln!("same_fed_all NaN px: {}", nan_count(&c0));
    scan_cliffs("same_fed_all", &c0, &m1);
    eprintln!("same_fed_all px(100,100)={:?} m1={:#x}", c0[100 * W + 100], m1[100 * W + 100]);
    // Worst cliff in fed output (whole frame, bright-floored).
    let mut best = (0f32, 0usize, 0usize);
    for y in 0..H {
        for x in 0..W - 1 {
            let la: f32 = c0[y * W + x].iter().sum();
            let lb: f32 = c0[y * W + x + 1].iter().sum();
            if la.min(lb) > 1e-7 && la.is_finite() && lb.is_finite() {
                let r = la.max(lb) / la.min(lb);
                if r > best.0 {
                    best = (r, x, y);
                }
            }
        }
    }
    eprintln!("same_fed_all cliff scan: ratio={:.2}x at ({},{})", best.0, best.1, best.2);
    if best.0 > 1.0 {
        for y in best.2.saturating_sub(1)..=(best.2 + 1).min(H - 1) {
            for x in best.1.saturating_sub(2)..=(best.1 + 3).min(W - 1) {
                eprintln!("  cliff nbhd ({x},{y}) c0={:?} m1={:#x}", c0[y * W + x], m1[y * W + x]);
            }
        }
    }
    // Bisect textures: zero one at a time (real files restored after each) and redraw.
    let bad_count = |c0: &[[f32; 4]]| {
        c0.iter()
            .filter(|p| p.iter().any(|v| !v.is_finite()))
            .count()
    };
    eprintln!("same_fed_all nonfinite px: {}", bad_count(&c0));
    let tex_bisect: Vec<(&str, Rc<<Metal as ResourceBackend>::Texture>, &str)> = vec![
        ("g0_s146", rig.tex_g0.clone(), "tex_s0_146_"),
        ("g1_s125", rig.tex_g1.clone(), "tex_s0_125_"),
        ("g2_s94", rig.tex_g2.clone(), "tex_s0_94_"),
        ("albedo_s158", rig.tex_albedo.clone(), "tex_s0_158_"),
        ("g3_s73", rig.tex_g3_raw.clone(), "tex_s0_73_"),
        ("bent_s134", rig.tex_bent.clone(), "tex_s0_134_"),
        ("depth_s54", rig.tex_depth.clone(), "tex_s0_54_"),
        ("s109", rig.tex_s109.clone(), "tex_s0_109_"),
        ("gi_s126", rig.tex_gi0.clone(), "tex_s0_126_"),
        ("gi_s50", rig.tex_gi1.clone(), "tex_s0_50_"),
        ("gi_s57", rig.tex_gi2.clone(), "tex_s0_57_"),
    ];
    for (label, tex, prefix) in &tex_bisect {
        let real = read_latest(prefix);
        let n = W * H * 4;
        rig.t.host.backend.upload_texture(tex, 0, 0, &vec![0u8; n], W * 4, 0);
        let (cz, _) = rig.draw(&vs, &ps, [0x15, 1, 0, 0], &format!("zero_{label}"));
        eprintln!(
            "zero {label}: nonfinite={} nan={} px100={:?}",
            bad_count(&cz),
            nan_count(&cz),
            cz[100 * W + 100]
        );
        rig.t.host.backend.upload_texture(tex, 0, 0, &real[..n.min(real.len())], W * 4, 0);
    }
    // GI array zeroed.
    for sl in 0..7 {
        rig.t.host.backend.upload_texture(&rig.tex_gi_arr, 0, sl, &vec![0u8; stride72], 128 * 8, 0);
    }
    let (cz, _) = rig.draw(&vs, &ps, [0x15, 1, 0, 0], "zero_gi72");
    eprintln!(
        "zero gi72: nonfinite={} nan={} px100={:?}",
        bad_count(&cz),
        nan_count(&cz),
        cz[100 * W + 100]
    );
    for sl in 0..7 {
        rig.t.host.backend.upload_texture(
            &rig.tex_gi_arr,
            0,
            sl,
            &gi72[sl * stride72..(sl + 1) * stride72],
            128 * 8,
            0,
        );
    }
    // Compare vs real MRT0 (latest *125d0000_f10 dump in capture root), tonemap inverted.
    let mut cands: Vec<std::path::PathBuf> = Vec::new();
    for e in std::fs::read_dir(bc).unwrap().flatten() {
        let n = e.path().file_name().unwrap().to_string_lossy().to_string();
        if n.contains("125d0000_f10") {
            cands.push(e.path());
        }
    }
    cands.sort_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).unwrap_or(std::time::SystemTime::UNIX_EPOCH));
    if let Some(p) = cands.last() {
        eprintln!("same_frame MRT0 compare vs {}", p.display());
        let (_, _, real_rgb) = load_ppm(p.to_str().unwrap());
        let inv = |o: u8| -> f32 {
            let t = o as f32 / 255.0;
            let v = t * t;
            if v >= 0.999 { 1e6 } else { v / (1.0 - v) }
        };
        let mut worst: Vec<(f32, usize, usize)> = Vec::new();
        for y in 0..H {
            for x in 0..W {
                let i = (y * W + x) * 3;
                let real = (inv(real_rgb[i]) + inv(real_rgb[i + 1]) + inv(real_rgb[i + 2])) / 3.0;
                let gl: f32 = c0[y * W + x].iter().sum::<f32>() / 3.0;
                if real > 0.01 && gl > 1e-9 && gl.is_finite() {
                    worst.push(((gl / real).ln().abs(), x, y));
                }
            }
        }
        worst.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        for (d, x, y) in worst.iter().take(12) {
            let i = (y * W + x) * 3;
            let real = (inv(real_rgb[i]) + inv(real_rgb[i + 1]) + inv(real_rgb[i + 2])) / 3.0;
            eprintln!("  worst ({x},{y}) logdiff={d:.2} rig={:?} real_lum={real:.4} m1={:#x}", c0[y * W + x], m1[y * W + x]);
        }
    }
}

/// TEMP Bug A probe: dump composite candidate 73909812b8efdd26 DXIL.
#[test]
fn dump_7390_dxil() {
    let ps = translate_cached("73909812b8efdd26");
    let _ = std::fs::write(
        "/private/var/folders/q8/vh18z1h10cgd1j5lr_y2m43w0000gn/T/opencode/7390_current.dxil",
        &ps.dxil,
    );
    eprintln!("dumped 7390 dxil {} bytes stage={:?}", ps.dxil.len(), ps.stage);
}

/// TEMP Bug A probe: dump composite VS ead8f3f30474828b DXIL.
#[test]
fn dump_ead8_dxil() {
    let ps = translate_cached("ead8f3f30474828b");
    let _ = std::fs::write(
        "/private/var/folders/q8/vh18z1h10cgd1j5lr_y2m43w0000gn/T/opencode/ead8_current.dxil",
        &ps.dxil,
    );
    eprintln!("dumped ead8 dxil {} bytes stage={:?}", ps.dxil.len(), ps.stage);
}

/// TEMP Bug A probe: dump candidate composite/scene PS 35d7ccf2b9a07a53 DXIL.
#[test]
fn dump_35d7_dxil() {
    let ps = translate_cached("35d7ccf2b9a07a53");
    let _ = std::fs::write(
        "/private/var/folders/q8/vh18z1h10cgd1j5lr_y2m43w0000gn/T/opencode/35d7_current.dxil",
        &ps.dxil,
    );
    eprintln!("dumped 35d7 dxil {} bytes stage={:?}", ps.dxil.len(), ps.stage);
}

/// TEMP Bug A probe: dump candidate PS DXILs for AIR audit.
#[test]
fn dump_candidates_dxil() {
    for h in [
        "dcd2809e3dae6513",
        "3b0b743a06cf7736",
        "16423351ff2e596c",
        "bfbf50f8a528865e",
        "7ff23f10f25de78c",
    ] {
        match std::panic::catch_unwind(|| translate_cached(h)) {
            Ok(ps) => {
                let _ = std::fs::write(
                    format!(
                        "/private/var/folders/q8/vh18z1h10cgd1j5lr_y2m43w0000gn/T/opencode/{h}.dxil"
                    ),
                    &ps.dxil,
                );
                eprintln!("dumped {h} dxil {} stage={:?}", ps.dxil.len(), ps.stage);
            }
            Err(_) => eprintln!("dump {h} failed"),
        }
    }
}

/// TEMP Bug A probe: dump d68f DXIL for AIR audit of the v0 index chain.
#[test]
fn dump_d68f_dxil() {
    let ps = translate_cached("d68f20375c91c971");
    let _ = std::fs::write(
        "/private/var/folders/q8/vh18z1h10cgd1j5lr_y2m43w0000gn/T/opencode/d68f_current.dxil",
        &ps.dxil,
    );
    eprintln!("dumped d68f dxil {} bytes stage={:?}", ps.dxil.len(), ps.stage);
}

/// TEMP Bug A probe: dump VS 6d947f878466d04f DXIL (d68f pipeline varyings).
#[test]
fn dump_6d94_dxil() {
    let ps = translate_cached("6d947f878466d04f");
    let _ = std::fs::write(
        "/private/var/folders/q8/vh18z1h10cgd1j5lr_y2m43w0000gn/T/opencode/6d94_current.dxil",
        &ps.dxil,
    );
    eprintln!("dumped 6d94 dxil {} bytes stage={:?}", ps.dxil.len(), ps.stage);
}

/// TEMP Bug A probe: dump VS 55a8c45cedb69755 DXIL.
#[test]
fn dump_55a8_dxil() {
    let ps = translate_cached("55a8c45cedb69755");
    let _ = std::fs::write(
        "/private/var/folders/q8/vh18z1h10cgd1j5lr_y2m43w0000gn/T/opencode/55a8_current.dxil",
        &ps.dxil,
    );
    eprintln!("dumped 55a8 dxil {} bytes stage={:?}", ps.dxil.len(), ps.stage);
}

/// TEMP Bug A probe: dump ea02/df5f DXIL.
#[test]
fn dump_ea02_df5f_dxil() {
    for h in ["ea021310c46ce652", "df5f4cc75b1f9b2e"] {
        let s = translate_cached(h);
        let _ = std::fs::write(
            format!("/private/var/folders/q8/vh18z1h10cgd1j5lr_y2m43w0000gn/T/opencode/{h}.dxil"),
            &s.dxil,
        );
        eprintln!("dumped {h} dxil {} bytes stage={:?}", s.dxil.len(), s.stage);
    }
}

/// TEMP Bug A probe: dump 1dc0/524e DXIL.
#[test]
fn dump_1dc0_524e_dxil() {
    for h in ["1dc0a712eb424b5c", "524e9cdefbf8108c"] {
        let s = translate_cached(h);
        let _ = std::fs::write(
            format!("/private/var/folders/q8/vh18z1h10cgd1j5lr_y2m43w0000gn/T/opencode/{h}_rig.dxil"),
            &s.dxil,
        );
        eprintln!("dumped {h} dxil {} bytes stage={:?}", s.dxil.len(), s.stage);
    }
}

/// TEMP Bug A probe: dump 7bff638d DXIL.
#[test]
fn dump_7bff_dxil() {
    let s = translate_cached("7bff638d0e20d02e");
    let _ = std::fs::write(
        "/private/var/folders/q8/vh18z1h10cgd1j5lr_y2m43w0000gn/T/opencode/7bff_rig.dxil",
        &s.dxil,
    );
    eprintln!("dumped 7bff dxil {} bytes stage={:?}", s.dxil.len(), s.stage);
}

/// TEMP Bug A probe: wave64 assignment for the deferred family.
#[test]
fn wave_of_deferred_family() {
    for h in ["7bff638d0e20d02e", "2ee4c9e79bbb4bfa", "50ff2b1f19c33d18", "1dc0a712eb424b5c", "524e9cdefbf8108c", "d68f20375c91c971"] {
        let c = load_container(h);
        let cont = baremetal_shader::Container::parse(&c).unwrap();
        let part = cont.part(baremetal_shader::FourCC::ACCC).unwrap();
        let p = baremetal_shader::emit::graphics::program(part.data).unwrap();
        eprintln!("WAVE {h} wave64={} stage={:?}", p.wave64, p.stage);
    }
}

/// TEMP Bug A probe: what the DXIL analysis resolves for 7bff638d.
#[test]
fn bug_a_dims_probe() {
    let ps = translate_cached("7bff638d0e20d02e");
    // TEMP Bug A probe: DXIL dump for offline AIR audit.
    let _ = std::fs::write("/private/var/folders/q8/vh18z1h10cgd1j5lr_y2m43w0000gn/T/opencode/7bff_current.dxil", &ps.dxil);
    let b = crate::native::list::Binding::of(&ps);
    eprintln!("DIMS count={} list={:?}", b.texture_dims.len(), b.texture_dims);
    eprintln!("IDX count={} list={:?}", b.texture_indices.len(), b.texture_indices);
    eprintln!(
        "HEAPACCESS bounded={:?} unbounded={} unbounded_buffers={} unbounded_writes={}",
        b.heap_access.bounded, b.heap_access.unbounded, b.heap_access.unbounded_buffers, b.heap_access.unbounded_writes
    );
}

/// TEMP Bug A probe: does the converted 3D layout for slot72's shape build?
#[test]
fn bug_a_layout_probe() {
    use baremetal_formats::texture::{Desc, Dimension, Layout, Swizzle};
    for swz in [2u32, 0] {
        for dim in [Dimension::Tex2d, Dimension::Tex3d] {
            let d = Desc {
                dimension: dim,
                width: 128,
                height: 128,
                depth: 7,
                mips: 1,
                element_bytes: 8,
                block: 1,
                samples: 1,
                swizzle: Swizzle(swz),
            };
            eprintln!("LAYOUT swz={swz} {dim:?} -> {:?}", Layout::new(&d).map(|l| (l.size, l.slices, l.slice_size)));
        }
    }
}
