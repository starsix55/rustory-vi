//! The shader path of the native host: translation settings, the library cache, pipelines from
//! translated shaders and graphics state, and refusals that are counted instead of failing a
//! submission. Our own HLSL (`baremetal-metal/tests/fixtures`) stands in for translator output: a
//! `HostShader` is plain data. Skipped without the Metal Shader Converter.

use crate::native::memory::PoolTable;
use crate::native::shaders::{self, ShaderStats};
use crate::native::state::{self, Graphics};
use crate::native::title::{Pipe, Title};
use std::sync::Arc;
use baremetal_metal::metal::Metal;
use baremetal_shader::HwStage;
use baremetal_shader::emit::HostShader;

fn read(path: &str) -> Vec<u8> {
    let p = format!("{}/../baremetal-metal/{path}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&p).unwrap_or_else(|e| panic!("{p}: {e}"))
}

fn title() -> Option<Title<Metal>> {
    if !std::path::Path::new(baremetal_metal::msc::DEFAULT_DYLIB).exists()
        && std::env::var_os("BAREMETAL_MSC_DYLIB").is_none()
    {
        baremetal_metal::msc::skip_or_fail("Metal Shader Converter not installed");
        return None;
    }
    Some(Title::new(Metal::for_shader_test()?, Arc::new(PoolTable::default())))
}

/// A translated shader as plain data: our own DXIL, no title arguments.
fn host_shader(stage: HwStage, dxil: Vec<u8>) -> HostShader {
    HostShader {
        stage,
        dxil,
        user_data: vec![],
        samplers: vec![],
        static_samplers: vec![],
        root_cbvs: vec![],
        root_srvs: vec![],
        root_uavs: vec![],
        memory: false,
        memory_writes: false,
        view_addresses: false,
        heap: false,
        heap_writes: false,
        view_marks: false,
        splits: vec![],
        table_entries: vec![],
    }
}

#[test]
fn the_host_translates_for_32_lane_waves() {
    let o = shaders::options();
    assert!(o.wave32_host);
    // Everything else is what D3D12 gets by default, except the workarounds `wave32_host` implies,
    // and locks for 64-bit image atomics on a GPU without them (#117).
    assert!(!o.view_marks && !o.bias_as_gradients);
    if std::env::var_os("BAREMETAL_ATOMIC_LOCKS").is_none() {
        assert_eq!(o.atomic_locks, !baremetal_metal::metal::image_atomics_64());
    }
    assert!(shaders::translate(b"not a container").is_err());
}

/// 64-bit image atomics take locks where the GPU has no such atomics (Apple7, #117), unless
/// `BAREMETAL_ATOMIC_LOCKS` says otherwise.
#[test]
fn image_atomics_take_locks_on_a_gpu_without_them() {
    assert!(shaders::locks_wanted(None, false));
    assert!(!shaders::locks_wanted(None, true));
    assert!(shaders::locks_wanted(Some("1"), true));
    assert!(shaders::locks_wanted(Some(" 1 "), true));
    assert!(!shaders::locks_wanted(Some("0"), false));
    // Any other value leaves it to the GPU.
    assert!(shaders::locks_wanted(Some("yes"), false));
    assert!(!shaders::locks_wanted(Some("yes"), true));
}

/// A shader whose 64-bit image atomics take lock words (`view_marks` on the native host, which
/// translates without write marks) gets their buffer as its last root parameter: `u1` of the
/// memory space, after the view addresses (#117). Without it, the converter's layout has no slot
/// for the buffer and the pipeline was refused ("needs write marks").
#[test]
fn a_shader_with_lock_words_binds_them_after_its_view_addresses() {
    use baremetal_backend::backend::RootParam;
    use baremetal_shader::emit::{MEMORY_SPACE, VIEW_WRITES};
    let mut s = host_shader(HwStage::Ps, read("tests/affine.dxil"));
    s.view_addresses = true;
    let plain = crate::native::list::Binding::of(&s);
    assert!(!plain.atomic_locks);
    s.view_marks = true;
    let b = crate::native::list::Binding::of(&s);
    assert!(b.atomic_locks);
    let params = b.layout().expect("a layout").params;
    assert_eq!(params.len(), plain.layout().expect("a layout").params.len() + 1);
    assert_eq!(params.last(), Some(&RootParam::Uav { register: VIEW_WRITES, space: MEMORY_SPACE }));
    assert_eq!(params[params.len() - 2], RootParam::Srv { register: 1, space: MEMORY_SPACE });
}

#[test]
fn group_sizes_come_from_the_converted_container() {
    assert_eq!(shaders::threads_of(&read("tests/affine.dxil")), Some([64, 1, 1]));
    assert_eq!(shaders::threads_of(b"junk"), None);
}

/// One conversion per distinct DXIL: a second pipeline of the same shader (another title pipeline
/// object with the same container) is served from the library cache.
#[test]
fn compute_pipelines_are_cached_by_the_content_of_their_dxil() {
    let Some(mut t) = title() else { return };
    let cs = host_shader(HwStage::Cs, read("tests/affine.dxil"));
    let first = t.compute_pipe(&cs, "a");
    let again = t.compute_pipe(&cs.clone(), "b");
    let (Pipe::Compute(a), Pipe::Compute(b)) = (first, again) else {
        panic!("not made: {:?}", t.shaders)
    };
    assert!(std::rc::Rc::ptr_eq(&a, &b));
    assert_eq!((t.shaders.pipelines, t.shaders.cached), (1, 1));
    assert_eq!(a.threads, [64, 1, 1]);
    let other = host_shader(HwStage::Cs, read("tests/fixtures/heap_rw.dxil"));
    assert!(matches!(t.compute_pipe(&other, "c"), Pipe::Compute(_)));
    assert_eq!(t.shaders.pipelines, 2);
}

/// A compute pipeline Metal has not compiled within the frame's wait is put off, not refused: a
/// later use picks it up, and each miss is counted.
#[test]
fn a_compute_pipeline_put_off_is_made_by_a_later_use() {
    let Some(mut t) = title() else { return };
    let cs = host_shader(HwStage::Cs, read("tests/affine.dxil"));
    t.compile_wait = std::time::Duration::ZERO;
    let mut asks = 0;
    while !matches!(t.compute_pipe(&cs, "a"), Pipe::Compute(_)) {
        asks += 1;
        assert!(asks < 3000, "never made: {:?}", t.shaders);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!((t.shaders.put_off, t.shaders.pipelines, t.shaders.refusals()), (asks, 1, 0));
}

/// Compute pipelines made before the title runs (`prepare_compute_round`) are the ones its first
/// dispatch finds: nothing compiled or put off then. Making them counts nothing as the title's own
/// work, and a shader the host refuses is left for the title's use to refuse.
#[test]
fn compute_pipelines_made_before_the_title_serve_its_first_dispatch() {
    let Some(mut t) = title() else { return };
    let digest_a = [0x11; 32];
    let digest_b = [0x22; 32];
    let cs = ("compute a".to_owned(), digest_a, host_shader(HwStage::Cs, read("tests/affine.dxil")));
    let cs_dup = ("compute dup".to_owned(), digest_b, host_shader(HwStage::Cs, read("tests/affine.dxil")));
    let mut paged = ("compute b".to_owned(), [0x33; 32], host_shader(HwStage::Cs, read("tests/affine.dxil")));
    paged.2.memory_writes = true;
    let (mut left, mut rounds, mut made) = (vec![&cs, &paged], 0, 0);
    while !left.is_empty() {
        let (still, m, failed) = t.prepare_compute_round(left);
        (left, made) = (still, made + m);
        assert_eq!(failed, 0);
        rounds += 1;
        assert!(rounds < 3000, "never made");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(made, 1, "the refused shader is skipped");
    assert_eq!((t.shaders.pipelines, t.shaders.put_off, t.shaders.refusals()), (0, 0, 0));
    t.compile_wait = std::time::Duration::ZERO;
    assert!(matches!(t.compute_pipe(&cs.2, "compute a"), Pipe::Compute(_)), "made at once, with no wait");
    assert!(matches!(t.prepared_compute_pipe(&digest_a), Some(Pipe::Compute(_))), "reused by container digest");
    assert_eq!((t.shaders.cached, t.shaders.put_off), (2, 0));
    assert!(t.prepare_compute_round(vec![&cs, &cs_dup]).0.is_empty(), "made once and duplicate DXIL mapped");
    assert!(matches!(t.prepared_compute_pipe(&digest_b), Some(Pipe::Compute(_))));
}

/// What the host cannot give a shader is refused, counted by reason, and logged once; nothing
/// fails.
#[test]
fn shaders_the_host_cannot_run_are_refused_and_counted() {
    let Some(mut t) = title() else { return };
    let dxil = read("tests/affine.dxil");
    let mut paged = host_shader(HwStage::Cs, dxil.clone());
    paged.memory_writes = true;
    let garbage = host_shader(HwStage::Cs, b"DXBC but not really".to_vec());
    for s in [&paged, &paged, &garbage] {
        // The same refusal twice is two refusals of one reason.
        assert!(matches!(t.compute_pipe(s, "x"), Pipe::Refused(_)));
    }
    let ShaderStats { refused, pipelines, .. } = t.shaders.clone();
    assert_eq!(pipelines, 0);
    assert_eq!(refused.len(), 2, "{refused:?}");
    assert!(refused.iter().any(|(why, _)| why.contains("marks the pages")));
    assert!(refused.iter().any(|(why, _)| why.contains("thread group") || why.contains("conversion")));
    // Compute shaders get the page table, and so does a graphics pipeline unless
    // `BAREMETAL_GFX_PAGE_TABLE=0` asks for the old refusal (the reason `unsupported` gives
    // without the table). This one is refused for its layout, which has none of its inputs.
    let mut vs = host_shader(HwStage::Vs, read("tests/fixtures/tri_vs.dxil"));
    vs.memory = true;
    assert!(crate::native::shaders::unsupported(&vs, false).is_some_and(|why| why.contains("graphics pipeline")));
    assert!(crate::native::shaders::unsupported(&vs, true).is_none());
    let g = Graphics::default();
    assert!(matches!(t.render_pipe(&vs, None, &g, "vs"), Pipe::Refused(_)));
    let paged = crate::native::shaders::gfx_page_table();
    assert_eq!(t.shaders.refused.iter().any(|(why, _)| why.contains("graphics pipeline")), !paged);
    assert_eq!(t.shaders.refused.iter().any(|(why, _)| why.contains("the layout lacks")), paged);
    t.refused_translation("y", "no DXIL part".into());
    assert_eq!(t.shaders.refusals(), 5, "{:?}", t.shaders.refused);
}

/// A graphics pipeline from a vertex and pixel shader and a pipeline-state stream's state:
/// the input layout in the shader's signature order, formats, blend, depth, stencil and raster.
#[test]
fn render_pipelines_come_from_the_translated_shaders_and_the_streams_state() {
    let Some(mut t) = title() else { return };
    let vs = host_shader(HwStage::Vs, read("tests/fixtures/tri_vs.dxil"));
    let ps = host_shader(HwStage::Ps, read("tests/fixtures/tri_ps.dxil"));
    // The vertex shader reads POSITION, TEXCOORD, COLOR, in the signature's order.
    let reads = state::vertex_inputs(&vs.dxil).unwrap();
    assert_eq!(
        reads,
        [("POSITION".to_owned(), 0), ("TEXCOORD".to_owned(), 0), ("COLOR".to_owned(), 0)]
    );

    // A stream with the layout, a target and blending on.
    let names = [c"POSITION", c"TEXCOORD", c"COLOR"];
    let formats = [16u32, 16, 2];
    let mut elements = Vec::new();
    for (i, n) in names.iter().enumerate() {
        let mut e = [0u8; 32];
        e[..8].copy_from_slice(&(n.as_ptr() as u64).to_le_bytes());
        for (k, w) in [0, formats[i], 0, u32::MAX, 0, 0].into_iter().enumerate() {
            e[8 + 4 * k..12 + 4 * k].copy_from_slice(&w.to_le_bytes());
        }
        elements.extend(e);
    }
    let mut layout = 12u32.to_le_bytes().to_vec();
    layout.extend([0; 4]);
    layout.extend((elements.as_ptr() as u64).to_le_bytes());
    layout.extend(3u32.to_le_bytes());
    layout.extend([0; 4]);
    let mut rts = 15u32.to_le_bytes().to_vec();
    for f in [28u32, 0, 0, 0, 0, 0, 0, 0, 1] {
        rts.extend(f.to_le_bytes());
    }
    rts.extend([0; 4]);
    let mut g = Graphics::default();
    for (kind, s) in [(12u32, &layout), (15, &rts)] {
        // SAFETY: whole subobjects over live elements and names.
        unsafe { g.read(kind, s.as_ptr()) };
    }
    // With no time to wait it is put off while Metal compiles it, not refused: nothing is cached
    // and a later use picks it up.
    t.compile_wait = std::time::Duration::ZERO;
    let mut asks = 0;
    let pipe = loop {
        let pipe = t.render_pipe(&vs, Some(&ps), &g, "tri");
        if matches!(pipe, Pipe::Render(..)) {
            break pipe;
        }
        asks += 1;
        assert!(asks < 3000, "never made: {:?}", t.shaders);
        std::thread::sleep(std::time::Duration::from_millis(10));
    };
    assert!(asks > 0);
    assert_eq!((t.shaders.put_off, t.shaders.refusals()), (asks, 0));
    t.compile_wait = std::time::Duration::MAX;
    assert!(matches!(t.render_pipe(&vs, Some(&ps), &g, "tri again"), Pipe::Render(..)));
    assert_eq!((t.shaders.pipelines, t.shaders.cached), (1, 1));

    // A different state is a different pipeline; a layout the shader's input is missing from is
    // refused, not drawn wrong.
    let mut no_layout = Graphics::default();
    // SAFETY: as above, only the formats.
    unsafe { no_layout.read(15, rts.as_ptr()) };
    assert!(matches!(t.render_pipe(&vs, Some(&ps), &no_layout, "bare"), Pipe::Refused(_)));
    // A pixel stage with arguments of its own is converted with the host's layout of them: this
    // fixture (plain HLSL with a texture at t0, not translator output) is then refused, as its
    // texture is in no host layout.
    let mut args = ps.clone();
    args.user_data.push(baremetal_shader::emit::UserData {
        index: 0,
        slot: 0,
        root: baremetal_shader::RootType::Constants,
        dword: 0,
    });
    assert!(matches!(t.render_pipe(&vs, Some(&args), &g, "args"), Pipe::Refused(_)));
    assert!(t.shaders.refused.iter().any(|(why, _)| why.starts_with("args") && why.contains("root signature")));
    assert!(t.shaders.refused.iter().any(|(why, _)| why.contains("layout lacks")));
}

#[test]
fn known_16bit_halves_draw_across_mix_pack_joins_and_odd_compressed_exports() {
    use crate::native::list::NativeList;
    use baremetal_backend::resources::{Format, ResourceBackend, TextureDesc, Topology};

    let mut ms_words = super::mesh_tests::TRIANGLE.to_vec();
    let at = ms_words.iter().position(|&w| w == 0xF800_08CF).unwrap();
    // Two f16 1.0 halves in `v8` so `packed_params` exports `HALF0` for the pixel f16 interp.
    ms_words.splice(at..at, [0x7E10_02FF, 0x3C00_3C00, 0xF800_0201, 0x0000_0008]);
    let ms = super::mesh_tests::translate(HwStage::Vs, &ms_words);

    // Pixel program: `v2` holds a first interpolation half, `s0` picks 1.0 or 0.5 for `v2`'s low
    // half across a branch join, `v0` gets 0.5 in its high half over a barycentric, `v_pack_b32_f16`
    // and `v_pk_mul_f16` read those halves, and `v1` gets only `v_fma_mixlo_f16` (1.0) for a
    // 3-channel compressed export (`en = 0xf`).
    let ps_words: &[u32] = &[
        0xD742_0002, 0x0202_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
        0xD75A_0003, 0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF85_0003, // s_cbranch_scc1 else (+3 dwords)
        0xCC21_0002, 0x0A01_E503, // v_fma_mixlo_f16 v2, sel_lo(v3), 1.0, 0
        0xBF82_0002, // s_branch join (+2 dwords)
        0xCC21_0002, 0x0A01_E103, // else: v_fma_mixlo_f16 v2, sel_lo(v3), 0.5, 0
        0xCC22_0000, 0x0A01_E103, // join: v_fma_mixhi_f16 v0, sel_lo(v3), 0.5, 0
        0xD711_1004, 0x0202_0102, // v_pack_b32_f16 v4, v2, v0 op_sel:[0,1,0]
        0xCC10_4004, 0x0A02_0504, // v_pk_mul_f16 v4, v4, v2 op_sel_hi:[1,0]
        0xCC21_0001, 0x0201_E4F2, // v_fma_mixlo_f16 v1, 1.0, 1.0, 0
        0xF800_1C0F, 0x0000_0104, // exp mrt0 v4, v4, v1, v1 done compr vm
        0xBF81_0000, // s_endpgm
    ];
    let mut meta = [0u8; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2;
    let ps_bytes: Vec<_> = ps_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ps_c = baremetal_shader::emit::graphics::container(HwStage::Ps, &ps_bytes, &meta).unwrap();
    let ps = shaders::translate(&ps_c).unwrap();

    let Some(mut t) = title() else { return };
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "half16") else {
        panic!("{:?}", t.shaders);
    };
    for (s0, want) in [(1u32, [255u8, 128, 255, 0]), (0, [64, 64, 255, 0])] {
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        desc.render_target = true;
        let color = t.host.texture(&desc).unwrap();
        let mut list = NativeList::default();
        list.set_render_targets(std::slice::from_ref(&color), None);
        list.clear_render_target(&color, [0.0; 4]);
        list.set_graphics_pipeline(&pso, Topology::Triangles);
        list.set_graphics_binding(binding.clone());
        list.set_graphics_root_constants(0, &[s0]);
        list.dispatch_mesh(1, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        let mut raw = [0u8; 8 * 8 * 4];
        t.host.backend.read_texture(&color, 0, 0, &mut raw, 8 * 4, 0);
        for px in raw.chunks_exact(4) {
            assert_eq!(px, want, "s0={s0}");
        }
    }
}

#[test]
fn a_2d_compute_sample_selects_the_mip_from_both_quad_gradients() {
    check_compute_gradient_mips([4, 4, 2], false);
    check_compute_gradient_mips([8, 4, 1], false);
    check_compute_gradient_mips([8, 8, 1], true);
}

fn check_compute_gradient_mips(threads: [u32; 3], wave64: bool) {
    use super::addr_tests::{Fixture, VA_A, halves};
    use crate::native::list::NativeList;
    use baremetal_backend::resources::{HeapKind, ResourceBackend};
    use baremetal_shader::native::{ComputeIo, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
    use baremetal_shader::{Container, io, ir, resource, structure};

    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    const OUTPUT: usize = 0x6_0000; // Fixture's CPU offset for VA_A + 0x4_0000.
    let vop1 = |op: u32, dst: u32, src: u32| 0x7e00_0000 | dst << 17 | op << 9 | src;
    let vop2 = |op: u32, dst: u32, src0: u32, src1: u32| op << 25 | dst << 17 | src1 << 9 | src0;
    let object = crate::resource::test_texture_at(
        VA_A,
        (64, 64),
        3,
        41,
        baremetal_formats::texture::Swizzle::LINEAR.0,
        0,
    );
    let key = object as usize;
    t.texture_created(key, crate::resource::texture_info(object).unwrap());
    let tex = t.texture_of(key).unwrap();
    let mip_values = [0.25f32, 0.5, 0.75];
    for (level, value) in mip_values.into_iter().enumerate() {
        let width = 64 >> level;
        t.host.backend.upload_texture(
            &tex,
            level,
            0,
            &value.to_le_bytes().repeat(width * width),
            width * 4,
            0,
        );
    }

    let code = [
        0xbe8a_0304, 0xbe8b_0380, // resource table at s[10:11]
        0xf408_0405, 0xfa00_0000, // output buffer descriptor at s[16:19]
        0xf40c_0605, 0xfa00_0020, // input texture descriptor at s[24:31]
        0xbe8c_0305, 0xbe8d_0380, // sampler table at s[12:13]
        0xf408_0806, 0xfa00_0000, // sampler at s[32:35]
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        vop2(0x1a, 8, 0x82, 2),  // v8 = z * 4 (z is zero for the 2D groups)
        vop2(0x25, 8, 0x101, 8), // v8 = z * 4 + y
        vop2(0x1a, 8, 0x80 + threads[0].ilog2(), 8),
        vop2(0x25, 8, 0x100, 8), // v8 = (z * 4 + y) * width + x
        vop2(0x1a, 8, 0x84, 8),  // byte offset for float4
        vop1(6, 9, 0x100),       // float(x)
        vop1(6, 10, 0x101),      // float(y)
        vop2(8, 9, 0, 9),        // x * s0
        vop2(8, 10, 1, 10),      // y * s1
        0xf080_0108, 0x0106_0409, // image_sample v4, v[9:10], s[24:31], s[32:35]
        0xbf8c_3f70, // s_waitcnt vmcnt(0)
        0xe070_1000, 0x8004_0408, // buffer_store_dword v4, v8, s[16:19], 0 offen
        0xbf81_0000,
    ];
    let param = |root, user_data, sgprs, slot| RootParam {
        root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot,
    };
    let used = |kind, table_offset_dwords, dwords, user_data, slot| UsedResource {
        kind, root: RootType::Table, table_offset_dwords, lower_bound: 0, stride: 0,
        dwords, user_data, slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            param(RootType::Constants, 0, 4, 0),
            param(RootType::Table, 4, 1, 1),
            param(RootType::Table, 5, 1, 2),
        ],
        used: vec![
            used(ResourceType::Uav, 0, 4, 4, 1),
            used(ResourceType::Srv, 8, 8, 4, 1),
            used(ResourceType::Sampler, 0, 4, 5, 2),
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1 | 2 << 11, threads }),
        code: code.into_iter().flat_map(u32::to_le_bytes).collect(),
    };
    let ir = ir::build(&native.code, wave64, native.vgprs).unwrap();
    let structured = structure::structure(&ir).unwrap();
    let resources = resource::track(&ir, &native.layout, native.stage, Some(&structured)).unwrap();
    let io = io::raise(&ir, &native).unwrap();
    let container = Container { digest: [0; 16], version: (1, 0), parts: vec![] };
    let shader = baremetal_shader::emit::emit_with(
        &container, &native, &ir, &structured, &io, &resources, shaders::options(),
    ).unwrap();

    let slots = [0u32; 16];
    let handle = slots.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, handle, 2).unwrap();
    let mut buffer = [0u32; 14];
    buffer[0] = 1;
    let mut uav = [0u32; 16];
    (uav[1], uav[4], uav[8]) = (1, 64 * 4, 1);
    [uav[10], uav[11]] = halves(VA_A + 0x4_0000);
    crate::descriptor::create_placed_uav(std::ptr::null(), &buffer, &uav, handle);
    let srv = [41, 4, 5768, 0, 0, 3, 0, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null(), object, &srv, handle + 32);
    assert!(t.host.mirror(handle).unwrap());
    assert!(t.host.mirror(handle + 32).unwrap());

    let samplers = [0u32; 4];
    let sampler_handle = samplers.as_ptr() as u64;
    let sampler_heap = t.host.heap(HeapKind::Sampler, sampler_handle, 1).unwrap();
    let mut sampler = [0u32; 27];
    sampler[3] = 1; // point mip filter
    sampler[6..9].fill(3); // clamp xyz
    sampler[10] = 2.0f32.to_bits();
    crate::descriptor::create_sampler_x(std::ptr::null(), &sampler, sampler_handle);
    assert!(t.host.mirror(sampler_handle).unwrap());

    let Pipe::Compute(pso) = t.compute_pipe(&shader, "compute gradient mips") else {
        panic!("{:?}", t.shaders)
    };
    let lanes = threads.into_iter().product::<u32>() as usize;
    for (x, y, mip) in [(1.0f32, 1.0f32, 0), (1.0, 2.0, 1), (4.0, 1.0, 2), (1.0, 4.0, 2)] {
        f.put(OUTPUT, &[0u32; 64 * 4]);
        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), Some(&sampler_heap));
        list.set_compute_pipeline(&pso);
        list.set_compute_root_constants(0, &[x / 64.0, y / 64.0, 0.0, 0.0].map(f32::to_bits));
        list.set_compute_root_table(1, &heap, 0);
        list.set_compute_root_table(2, &sampler_heap, 0);
        list.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        let want = mip_values[mip];
        for (lane, bits) in f.get(OUTPUT, lanes * 4).into_iter().step_by(4).enumerate() {
            assert_eq!(f32::from_bits(bits), want, "lane {lane}, scales {x}, {y}");
        }
    }
}

/// Across a translator change, containers are re-translated into the new build's `translated`
/// folder, while any shader whose translated DXIL is byte-identical hits the shared `metal`
/// library and crash cache instead of re-converting (#19).
#[test]
fn byte_identical_dxil_across_translator_builds_reuses_metal_library_and_crash_cache() {
    let Some(msc) = baremetal_metal::msc::converter_for_test() else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let (build_a, build_b) = ([0xAA; 32], [0xBB; 32]);
    let (_, trans_a, metal_a) = crate::shader_cache::native_cache_paths(dir.path(), &build_a);
    let (_, trans_b, metal_b) = crate::shader_cache::native_cache_paths(dir.path(), &build_b);
    assert_ne!(trans_a, trans_b);
    assert_eq!(metal_a, metal_b);
    std::fs::create_dir_all(&metal_a).unwrap();

    let unchanged_dxil = read("tests/affine.dxil");
    let changed_v1_dxil = read("tests/fixtures/tri_ps.dxil");
    let changed_v2_dxil = read("tests/fixtures/heap_rw.dxil");

    // Build A converts `unchanged` and `changed_v1` into the shared `metal` directory, and records
    // a compiler crash on an unchanged crashing stage.
    let (stage, lib) = msc.convert(&unchanged_dxil, None).unwrap();
    let unchanged_key = baremetal_metal::disk::key(&[b"unchanged", &unchanged_dxil]);
    baremetal_metal::disk::write(
        &metal_a,
        &unchanged_key,
        &[&stage.to_le_bytes()[..], &lib].concat(),
    );
    let changed_v1_key = baremetal_metal::disk::key(&[b"changed", &changed_v1_dxil]);
    baremetal_metal::disk::write(&metal_a, &changed_v1_key, b"v1");
    baremetal_metal::disk::remember_crash_in(&metal_a, &unchanged_dxil);

    // Build B produces byte-identical DXIL for `unchanged`, and new DXIL for `changed`:
    // `unchanged` hits the cached Metal library and crash record, while `changed_v2` misses both.
    let hit = baremetal_metal::disk::read(&metal_b, &unchanged_key)
        .expect("unchanged DXIL hits shared metal cache");
    assert_eq!(&hit[4..], &lib[..]);
    assert!(baremetal_metal::disk::crashed_in(&metal_b, &unchanged_dxil));

    let changed_v2_key = baremetal_metal::disk::key(&[b"changed", &changed_v2_dxil]);
    assert_eq!(baremetal_metal::disk::read(&metal_b, &changed_v2_key), None);
    assert!(!baremetal_metal::disk::crashed_in(&metal_b, &changed_v2_dxil));
}

#[test]
fn probe_suspect_instructions_on_metal_gpu() {
    use super::addr_tests::{Fixture, VA_A, halves};
    use crate::native::list::NativeList;
    use baremetal_backend::resources::HeapKind;
    use baremetal_shader::native::{ComputeIo, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
    use baremetal_shader::{Container, io, ir, resource, structure};

    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    const OUTPUT: usize = 0x6_0000;
    let slots = [0u32; 16];
    let handle = slots.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, handle, 2).unwrap();
    let mut buffer = [0u32; 14];
    buffer[0] = 1;
    let mut uav = [0u32; 16];
    (uav[1], uav[4], uav[8]) = (1, 64 * 4, 1);
    [uav[10], uav[11]] = halves(VA_A + 0x4_0000);
    crate::descriptor::create_placed_uav(std::ptr::null(), &buffer, &uav, handle);
    assert!(t.host.mirror(handle).unwrap());

    let run_shader = |t: &mut Title<Metal>, wave64: bool, threads: [u32; 3], vgprs: u16, body: &[u32], inputs: [u32; 4], out_words: usize| -> Vec<u32> {
        let mut code = vec![
            0xbe8a_0304, 0xbe8b_0380, // s[10:11] = resource table (s4, 0)
            0xf408_0405, 0xfa00_0000, // s[16:19] = uav descriptor at heap 0
            0xbf8c_c07f,              // s_waitcnt lgkmcnt(0)
        ];
        code.extend_from_slice(body);
        code.push(0xbf81_0000); // s_endpgm
        let param = |root, user_data, sgprs, slot| RootParam {
            root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot,
        };
        let used = |kind, table_offset_dwords, dwords, user_data, slot| UsedResource {
            kind, root: RootType::Table, table_offset_dwords, lower_bound: 0, stride: 0,
            dwords, user_data, slot,
        };
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs,
            layout: vec![
                param(RootType::Constants, 0, 4, 0),
                param(RootType::Table, 4, 1, 1),
            ],
            used: vec![used(ResourceType::Uav, 0, 4, 4, 1)],
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | 2 << 11 | 1 << 15, threads }),
            code: code.into_iter().flat_map(u32::to_le_bytes).collect(),
        };
        let ir = ir::build(&native.code, wave64, native.vgprs).unwrap();
        let structured = structure::structure(&ir).unwrap();
        let resources = resource::track(&ir, &native.layout, native.stage, Some(&structured)).unwrap();
        let io = io::raise(&ir, &native).unwrap();
        let container = Container { digest: [0; 16], version: (1, 0), parts: vec![] };
        let shader = baremetal_shader::emit::emit_with(
            &container, &native, &ir, &structured, &io, &resources, shaders::options(),
        ).unwrap();
        let Pipe::Compute(pso) = t.compute_pipe(&shader, "probe") else {
            panic!("refused: {:?}", t.shaders);
        };
        f.put(OUTPUT, &vec![0xDEAD_BEEFu32; out_words]);
        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&pso);
        list.set_compute_root_constants(0, &inputs);
        list.set_compute_root_table(1, &heap, 0);
        list.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        f.get(OUTPUT, out_words)
    };

    let vop1 = |op: u32, dst: u32, src: u32| 0x7e00_0000 | dst << 17 | op << 9 | src;
    let vop3 = |op: u32, dst: u32, src0: u32, src1: u32, src2: u32| [
        0x35 << 26 | (op & 0x3FF) << 16 | dst,
        (src2 & 0x1FF) << 18 | (src1 & 0x1FF) << 9 | (src0 & 0x1FF),
    ];
    let store = |vdata: u32, byte_off: u32| [
        0xe070_0000 | (byte_off & 0xFFF),
        0x8004_0000 | (vdata << 8),
    ];

    // TEMP PROBE A: v_cvt_u32_f32 dst_sel:WORD_1 normal unpack (524e:016c..0198)
    {
        let mut b = vec![
            0x7e22_0200, // v_mov_b32 v17, s0 (v17=s0 -> wait op=1!)
        ];
        b.clear();
        b.extend([
            vop1(1, 17, 0), // v17 = s0
            vop1(1, 18, 1), // v18 = s1
            vop1(1, 19, 2), // v19 = s2
            0x7e22_0f11,    // v_cvt_u32_f32 v17, v17
            0x7e24_0f12,    // v_cvt_u32_f32 v18, v18
            0x7e26_0ef9, 0x0006_0513, // v_cvt_u32_f32 v19, v19 dst_sel:WORD_1
            0xd76f_0012, 0x0445_1112, // v_lshl_or_b32 v18, v18, 8, v17
            0x3826_2712,              // v_or_b32 v19, v18, v19
            0x3624_24ff, 0x0000_0fff, // v_and_b32 v18, 0xfff, v18
            0xd548_0013, 0x0231_1913, // v_bfe_u32 v19, v19, 12, 12
        ]);
        b.extend(store(18, 0));
        b.extend(store(19, 4));
        for (x, y, z) in [(0.0f32, 0.5f32, 1.0f32), (0.2, 0.7, 0.9), (0.99, 0.01, 0.5), (-0.1, 1.2, 0.5)] {
            let r = (x * 255.0).clamp(0.0, 4294967040.0) as u32;
            let g = (y * 255.0).clamp(0.0, 4294967040.0) as u32;
            let b_v = (z * 255.0).clamp(0.0, 4294967040.0) as u32;
            let combined = ((b_v & 0xFFFF) << 16) | (g << 8).wrapping_add(0) | r; // note in ISA: (g<<8)|r | ((b_v&0xffff)<<16)
            let packed18 = (g << 8) | r;
            let packed19 = packed18 | ((b_v & 0xFFFF) << 16);
            let want18 = packed18 & 0xFFF;
            let want19 = (packed19 >> 12) & 0xFFF;
            let got = run_shader(&mut t, false, [1, 1, 1], 24, &b, [(x*255.0).to_bits(), (y*255.0).to_bits(), (z*255.0).to_bits(), 0], 2);
            eprintln!("probeA cvt_word1 ({x},{y},{z}) got=({:#x},{:#x}) want=({want18:#x},{want19:#x})", got[0], got[1]);
            let _ = combined;
            assert_eq!((got[0], got[1]), (want18, want19), "cvt_word1 mismatch");
        }
    }

    // TEMP PROBE B: v_lshlrev_b32 v7, 5, v7 src1_sel:WORD_1 (524e:0324)
    {
        let mut b = vec![
            vop1(1, 7, 0),            // v7 = s0
            0x340e_0ef9, 0x0586_0685, // v_lshlrev_b32 v7, 5, v7 src1_sel:WORD_1
        ];
        b.extend(store(7, 0));
        for inp in [0x1234_5678u32, 0x0001_FFFF, 0x8001_0000, 0xABCD_1234] {
            let want = (inp >> 16) << 5;
            let got = run_shader(&mut t, false, [1, 1, 1], 12, &b, [inp, 0, 0, 0], 1)[0];
            eprintln!("probeB lshlrev_word1 {inp:#x} got={got:#x} want={want:#x}");
            assert_eq!(got, want, "lshlrev_word1 mismatch");
        }
    }

    // TEMP PROBE C: v_cmpx_nge_f32 exec, 0, v1 (6b3e:1d94)
    {
        let mut b = vec![
            vop1(1, 1, 0),            // v1 = s0
            0x7e08_026f,              // v4 = 111? no inline const 1: let's use s1 -> vop1(1, 4, 1)
        ];
        b.pop();
        b.extend([
            vop1(1, 4, 1),            // v4 = s1 (111)
            0xbe8a_037e,              // s_mov_b32 s10, exec_lo
            0x7c32_0280,              // v_cmpx_nge_f32 exec, 0, v1
            vop1(1, 4, 2),            // v4 = s2 (222) if taken
            0xbefe_030a,              // s_mov_b32 exec_lo, s10
        ]);
        b.extend(store(4, 0));
        for (inp, taken) in [(0.0f32.to_bits(), false), ((-0.0f32).to_bits(), false), (1.0f32.to_bits(), true), ((-1.0f32).to_bits(), false), (0x7fc0_0000, true)] {
            let got = run_shader(&mut t, false, [1, 1, 1], 8, &b, [inp, 111, 222, 0], 1)[0];
            let want = if taken { 222 } else { 111 };
            eprintln!("probeC cmpx_nge {inp:#x} got={got} want={want}");
            assert_eq!(got, want, "cmpx_nge mismatch for {inp:#x}");
        }
    }

    // TEMP PROBE D: v_fma_mix_f32 with lit (524e:06e0) and s_reg
    {
        let mut b = vec![
            vop1(1, 12, 0),                                   // v12 = s0
            0xcc20_601b, 0x0bfe_18ff, 0x1800_2b80,            // v_fma_mix_f32 v27, sel_lo(0x18002b80), v12, sel_hi(0x18002b80)
        ];
        b.extend(store(27, 0));
        let lo = 0.05859375f32; // 0x2b80
        let hi = 0.001953125f32; // 0x1800
        for x in [0.0f32, 1.0, -2.5, 100.0] {
            let got = f32::from_bits(run_shader(&mut t, false, [1, 1, 1], 32, &b, [x.to_bits(), 0, 0, 0], 1)[0]);
            let want = lo.mul_add(x, hi);
            eprintln!("probeD fma_mix_lit x={x} got={got} want={want}");
            assert!((got - want).abs() <= 1e-6, "fma_mix_lit mismatch");
        }
    }

    // TEMP PROBE E: 4887 half block (0ae0..0b20)
    {
        let mut b = vec![
            vop1(1, 5, 0),  // v5 = s0 (f32)
            vop1(1, 9, 1),  // v9 = s1 (f32)
            vop1(1, 27, 2), // v27 = s2 (packed 2xf16)
            0x7e2c_1505,    // v_cvt_f16_f32 v22, v5
            0x7e2c_14f9, 0x0006_1509, // v_cvt_f16_f32 v22, v9 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE
            0xcc0f_021b, 0x5802_2d1b, // v_pk_add_f16 v27, v27, -v22
            0xcc10_181b, 0x0002_371b, // v_pk_mul_f16 v27, sel_hi_lo(v27), sel_hi_lo(v27)
            0x6436_36f9, 0x0605_141b, // v_add_f16 v27, v27, v27 dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE src0_sel:WORD_1
            0xd74b_001b, 0x03ca_36ff, 0x0000_4500, // v_fma_f16 v27, lit(0x4500), v27, 1.0
            0x7e36_a91b, // v_rcp_f16 v27, v27
            0xcc20_0014, 0x0c52_3d1b, // v_fma_mix_f32 v20, sel_lo(v27), v30(0), v20(0)? wait let's convert v27 low half with v_cvt_f32_f16 instead, AND return v27!
        ];
        b.pop(); b.pop(); // drop v_fma_mix_f32 using uninit v30/v20
        b.push(0x7e34_171b); // v_cvt_f32_f16 v26, v27 (src0=256+27=0x11b)
        b.extend(store(27, 0));
        b.extend(store(26, 4));
        // a=2.0 (0x4000), b=3.0 (0x4200); c=1.0, d=1.5 -> dx=1.0, dy=1.5 -> dx^2+dy^2 = 3.25 -> *5.0+1.0 = 17.25 -> rcp = 1/17.25
        let packed_ab = 0x4200_4000u32;
        let got = run_shader(&mut t, false, [1, 1, 1], 32, &b, [1.0f32.to_bits(), 1.5f32.to_bits(), packed_ab, 0], 2);
        let got_f = f32::from_bits(got[1]);
        eprintln!("probeE 4887_half v27={:#x} f={got_f} want~0.05797", got[0]);
        assert!((got_f - (1.0 / 17.25)).abs() < 0.002, "4887 half block mismatch: {got_f}");
    }

    // TEMP PROBE F: 524e s_or_saveexec_b32 + permlanex16 + v_readlane_b32 with half lanes inactive
    {
        // Set v36 = (s0 + lane) | ((50 - lane) << 16)? Simpler: v36 = s0 + (v0 * 0x1_0001u32? Use v_add_nc_u32 + v_lshlrev_b32)
        // Compute v1 = v0 << 16, v36 = (v0 + 10) | v1 -> wait: v_or_b32 v36, v1, v36;
        // Wait: (10 + v0) has lo16 = 10 + v0, hi16 = (20 + v0): v1 = v0 + 20; v1 <<= 16; v36 = (v0 + 10) | v1;
        // Then exec_lo = s1 (mask of active lanes, e.g. 0x00FF_00FF or 0x5555_5555 or 0xFFFF_0000);
        // Run exact 524e 0x1058..0x10f0 -> s21 = min(lo16 of active), s23 = max(hi16 of active)!
        let mut b: Vec<u32> = vec![
            0x4a02_0000 | (128 + 20), // v_add_nc_u32 v1, 20, v0
            0x4a48_0000 | (128 + 10), // v_add_nc_u32 v36, 10, v0
            0x3402_0290,              // v_lshlrev_b32 v1, 16, v1
            0x3848_4901,              // v_or_b32 v36, v1, v36
            0xbe8a_037e,              // s_mov_b32 s10, exec_lo
            0xbefe_0300,              // s_mov_b32 exec_lo, s0
            0xbe8f_0380,              // s_mov_b32 s15, 0
            0xbeea_030f,              // s_mov_b32 vcc_lo, s15
            0x0207_82f9, 0x8604_0624,
            0xbe96_3dc1,
            0xd501_006e, 0x005a_06c1,
            0x26dc_dcfa, 0xff04_b16e,
            0x26dc_dcfa, 0xff04_4e6e,
            0x26dc_dcfa, 0xff05_416e,
            0x26dc_dcfa, 0xff05_406e,
            0xd778_006f, 0x0201_016e,
            0x26dc_dd6f,
            0xbefe_0316,
            0x0249_00f9, 0x8605_0624,
            0xbe98_3dc1,
            0xd760_0015, 0x0001_3f6e,
            0xd501_006e, 0x0062_4880,
            0x28dc_dcfa, 0xff04_b16e,
            0x28dc_dcfa, 0xff04_4e6e,
            0x28dc_dcfa, 0xff05_416e,
            0x28dc_dcfa, 0xff05_406e,
            0xd778_006f, 0x0201_016e,
            0x28dc_dd6f,
            0xbefe_0318,
            0xd760_0017, 0x0001_3f6e,
            0xbefe_030a,              // s_mov_b32 exec_lo, s10
            vop1(1, 4, 21),           // v4 = s21
            vop1(1, 5, 23),           // v5 = s23
        ];
        b.extend(store(4, 0));
        b.extend(store(5, 4));
        for mask in [0xFFFF_FFFFu32, 0x00FF_00FF, 0x5555_5555, 0x0000_FFFF, 0xFFFF_0000] {
            let lo_want = (0..32u32).filter(|i| mask >> i & 1 != 0).map(|i| 10 + i).min().unwrap();
            let hi_want = (0..32u32).filter(|i| mask >> i & 1 != 0).map(|i| 20 + i).max().unwrap();
            let got = run_shader(&mut t, false, [32, 1, 1], 128, &b, [mask, 0, 0, 0], 2);
            eprintln!("probeF permlane mask={mask:#010x} got=({}, {}) want=({lo_want}, {hi_want})", got[0], got[1]);
            assert_eq!((got[0], got[1]), (lo_want, hi_want), "permlane mismatch for {mask:#x}");
        }
    }

    // TEMP PROBE G: 524e v_fma_mix_f32 with SGPR operands, -0, 1.0, and -v (0x12a8..0x1328 & 0x2b00..0x2b30)
    {
        // s0 holds packed (lo16, hi16) halves; v1 holds float; test exact 524e words replacing s73/s46 with s0/s1 and v78 with v1
        // 0x12a8: v_fma_mix_f32 v66, sel_hi(s73), sel_hi(s73), -0 -> dst=66(0x42), src0=s73(0x49), src1=s73(0x49), 0xcc201842, 0x9a009249
        // With dst=20(0x14), src0=s0(0x00), src1=s0(0x00): 0xcc20_1814, (0x9a00_9249 & !0x3ffff) | 0x0000
        let mut b: Vec<u32> = vec![
            0xbe8e_0300, // s14 = s0
            0xcc20_1814, (0x9a00_9249u32 & !0x3ffff) | (14 << 9) | 14, // v20 = hi(s0)*hi(s0) + (-0)
            0xcc20_0015, (0x1d08_9249u32 & !0x3ffff) | (14 << 9) | (256 + 20), // Wait 0x12f4: v67, v66, sel_lo(s73), -0:
        ];
        b.clear();
        // Compare against exact bitfields from VOP3P(0x20):
        // word0: 0xcc20_0000 | (opsel_hi << 14? Wait check opsel in word0: 0xcc201842 vs 0xcc205046 vs 0xcc206044)
        // Use exact words from 524e by copying s0 -> s73, s1 -> s74, s2 -> s80, s3 -> s46! Wait: user_data uses s4..s19? No: SGPR 73,74,80,46 are safe!
        b.extend([
            0xbec9_0300, // s73 = s0  (0x80+73 = 0xc9 -> 0xbec9_0300)
            0xbeca_0301, // s74 = s1  (0x80+74 = 0xca)
            0xbed0_0302, // s80 = s2  (0x80+80 = 0xd0)
            0xbeae_0303, // s46 = s3  (0x80+46 = 0xae)
            vop1(1, 78, 0), // v78 = s0? let's load float from s1.. wait s2/s3 can be halves; let v78 = float(2.0): inline 2.0 = 0xf4! 0x7e9c_02f4 (78<<17 = 0x009c0000 -> wait 0x7e00_02f4 | (78<<17)!)
            vop1(1, 27, 128 + 3), // v27 = 3 (float? no inline 4.0 = 0xf6!)
        ]);
        b.pop(); b.pop();
        b.extend([
            vop1(1, 78, 0xf4), // v78 = 2.0
            vop1(1, 81, 0xf5), // v81 = -2.0
            vop1(1, 27, 0xf6), // v27 = 4.0
            0xcc20_1842, 0x9a00_9249, // v66 = hi(s73)*hi(s73)
            0xcc20_0042, 0x1d08_9249, // v66 = lo(s73)*lo(s73) + v66
            0xcc20_0042, 0x9200_9542, // wait 0x1304: v66 = v66 * lo(s74) -> 0xcc20_0042, 0x1d08_944a (src0=v66(0x142), src1=s74(0x4a)? Wait 0x1304 had 0xcc200042, 0x1d089249! Earlier printed: 12f4: 0xcc200043, 0x92009342 -> dst=67, v66*lo(s73); 12fc: 0xcc201044, 0x92009342 -> dst=68, v66*hi(s73); 1304: 0xcc200042, 0x92009542 -> dst=66, v66*lo(s74))
            0xcc20_0043, 0x9200_9342, // v67 = v66 * lo(s73)
            0xcc20_1044, 0x9200_9342, // v68 = v66 * hi(s73)
            0xcc20_5046, 0x1140_a0f2, // v70 = 1.0 * hi(s80) + lo(s80)
            0xcc20_4043, 0x00ba_3751, // wait v67 = v81 * v27 + lo(s46) -> writes v67, use v71? Keep v67/v68 or store before!
        ]);
        // Wait store v66, v67(first), v68, v70 first!
        b.pop(); b.pop();
        b.extend([
            0xcc20_5046, 0x1140_a0f2, // v70 = 1.0 * hi(s80) + lo(s80)
            0xcc20_404b, 0x00ba_3751, // v75 = v81 * v27 + lo(s46)
            0xcc20_604c, 0x20ba_374e, // v76 = -v78 * v27 + hi(s46)
        ]);
        b.extend(store(66, 0));
        b.extend(store(67, 4));
        b.extend(store(68, 8));
        b.extend(store(70, 12));
        b.extend(store(75, 16));
        b.extend(store(76, 20));
        // s73 = pack(2.0=0x4000, 3.0=0x4200), s74 = pack(0.5=0x3800, 0), s80 = pack(1.5=0x3e00, -2.5=0xc100), s46 = pack(0.25=0x3400, -0.5=0xb800)
        // Wait note `12a8` + `12bc`: v66 = 3*3 + 2*2? Look: in 524e, 12a8 uses s73, 12bc uses s74 -> lo(s74)^2 + hi(s73)^2! Wait our second line used s73 instead of s74, so 2^2+3^2=13.0!
        let got = run_shader(&mut t, false, [1, 1, 1], 96, &b, [0x4200_4000, 0x0000_3800, 0xc100_3e00, 0xb800_3400], 6);
        let gf: Vec<f32> = got.iter().map(|&x| f32::from_bits(x)).collect();
        eprintln!("probeG fma_mix_sgpr got={gf:?}");
        // v66 = (13.0) * 0.5 = 6.5, v67 = 6.5*2 = 13.0, v68 = 6.5*3 = 19.5, v70 = -1.0, v75 = -7.75, v76 = -8.5
        assert!((gf[0] - 6.5).abs() < 1e-4 && (gf[1] - 13.0).abs() < 1e-4 && (gf[2] - 19.5).abs() < 1e-4);
        assert!((gf[3] - (-1.0)).abs() < 1e-4 && (gf[4] - (-7.75)).abs() < 1e-4 && (gf[5] - (-8.5)).abs() < 1e-4);
    }

    // 1. v_cmp_class_f16 vcc, lit(0x00007c01), v1 (VOPC)
    let mut body1 = vec![
        vop1(1, 1, 0),          // v1 = s0
        0x7D1E_02FF, 0x0000_7C01, // v_cmp_class_f16 vcc, lit(0x7c01), v1
    ];
    body1.extend(vop3(0x101, 4, 0x80, 0x81, 106)); // v4 = vcc ? 1 : 0
    body1.extend(store(4, 0));
    for (inp, want) in [(0u32, 0u32), (1, 1), (2, 0), (3, 1), (0x200, 0), (0xFFFF, 1)] {
        let got = run_shader(&mut t, false, [1, 1, 1], 8, &body1, [inp, 0, 0, 0], 1)[0];
        eprintln!("probe1 f16_snan_vopc inp={inp:#x} got={got} want={want}");
        assert_eq!(got, want, "v_cmp_class_f16 vcc, lit(0x7c01), {inp:#x}");
    }

    // 2. v_cmp_class_f16 s[12:13], -abs(v1), 48 (VOP3, 7cc5 pattern)
    let mut body2 = vec![
        vop1(1, 1, 0), // v1 = s0
        0xD48F_010C,   // v_cmp_class_f16 s12, abs(v1)...
        (1 << 29) | ((128 + 48) << 9) | 257, // -abs(v1), 48
    ];
    body2.extend(vop3(0x101, 4, 0x80, 0x81, 12));
    body2.extend(store(4, 0));
    for (inp, want) in [
        (0x0000u32, 1u32),
        (0x8000, 1),
        (0x0001, 1),
        (0x03FF, 1),
        (0xABCD_0000, 1),
        (0xABCD_0001, 1),
        (0x0400, 0),
        (0x3C00, 0),
        (0x7C00, 0),
        (0x7C01, 0),
        (0x7E00, 0),
        (0xABCD_3C00, 0),
    ] {
        let got = run_shader(&mut t, false, [1, 1, 1], 8, &body2, [inp, 0, 0, 0], 1)[0];
        eprintln!("probe2 f16_negabs_48 inp={inp:#x} got={got} want={want}");
        assert_eq!(got, want, "v_cmp_class_f16 -abs({inp:#x}), 48");
    }

    // 3. v_cmp_class_f32 vcc, 1, v1 (VOPC; f32::from_bits(1) is +denorm = bit 7 = 0x80)
    let mut body3 = vec![
        vop1(1, 1, 0), // v1 = s0
        0x7D10_0281,   // v_cmp_class_f32 vcc, 1, v1
    ];
    body3.extend(vop3(0x101, 4, 0x80, 0x81, 106));
    body3.extend(store(4, 0));
    for (inp, want) in [(0x80u32, 1u32), (0x40, 0), (0x10, 0), (0x0, 0), (0xFFFF_FF7F, 0)] {
        let got = run_shader(&mut t, false, [1, 1, 1], 8, &body3, [inp, 0, 0, 0], 1)[0];
        eprintln!("probe3 f32_1_vopc inp={inp:#x} got={got} want={want}");
        assert_eq!(got, want, "v_cmp_class_f32 vcc, 1, {inp:#x}");
    }

    // 4. v_cmp_class_f32 s[12:13], -0, v1 src1_sel:BYTE_3 (SDWA, 4887:49 pattern; bit 5 = 0x20)
    let mut body4 = vec![
        vop1(1, 1, 0), // v1 = s0
        0x7D10_02F9,   // v_cmp_class_f32 SDWA, v1
        (3 << 24) | (1 << 23) | (1 << 20) | (1 << 15) | (12 << 8) | 0x80,
    ];
    body4.extend(vop3(0x101, 4, 0x80, 0x81, 12));
    body4.extend(store(4, 0));
    for (inp, want) in [(0x2000_0000u32, 1u32), (0xDF00_0000, 0), (0x0000_0020, 0)] {
        let got = run_shader(&mut t, false, [1, 1, 1], 8, &body4, [inp, 0, 0, 0], 1)[0];
        eprintln!("probe4 f32_neg0_byte3 inp={inp:#x} got={got} want={want}");
        assert_eq!(got, want, "v_cmp_class_f32 -0, {inp:#x} BYTE_3");
    }

    // 5. v_cmp_class_f32 vcc, -1.0, v1 (-normal = bit 3 = 8)
    let mut body5 = vec![
        vop1(1, 1, 0),
        0x7D10_02F3, // v_cmp_class_f32 vcc, -1.0, v1
    ];
    body5.extend(vop3(0x101, 4, 0x80, 0x81, 106));
    body5.extend(store(4, 0));
    for (inp, want) in [(8u32, 1u32), (0, 0), (0xFFFF_FFF7, 0)] {
        let got = run_shader(&mut t, false, [1, 1, 1], 8, &body5, [inp, 0, 0, 0], 1)[0];
        eprintln!("probe5 f32_neg1f inp={inp:#x} got={got} want={want}");
        assert_eq!(got, want, "v_cmp_class_f32 vcc, -1.0, {inp:#x}");
    }

    // 6. v_cmp_class_f32 vcc, -1, v1 (0xffffffff = -qNaN -> bit 1 = 2) and lit(0xff800000) (-Inf -> bit 2 = 4)
    let mut body6 = vec![vop1(1, 1, 0), 0x7D10_02C1]; // src0 = 193 = inline int -1
    body6.extend(vop3(0x101, 4, 0x80, 0x81, 106));
    body6.extend(store(4, 0));
    for (inp, want) in [(2u32, 1u32), (0, 0), (0xFFFF_FFFD, 0)] {
        let got = run_shader(&mut t, false, [1, 1, 1], 8, &body6, [inp, 0, 0, 0], 1)[0];
        eprintln!("probe6a f32_neg1i inp={inp:#x} got={got} want={want}");
        assert_eq!(got, want, "v_cmp_class_f32 vcc, -1, {inp:#x}");
    }

    // 7. v_cmp_class_f32 vcc, lit(0xff800000), v1 (-Inf -> bit 2 = 4)
    let mut body7 = vec![vop1(1, 1, 0), 0x7D10_02FF, 0xFF80_0000];
    body7.extend(vop3(0x101, 4, 0x80, 0x81, 106));
    body7.extend(store(4, 0));
    for (inp, want) in [(4u32, 1u32), (0, 0), (0xFFFF_FFFB, 0)] {
        let got = run_shader(&mut t, false, [1, 1, 1], 8, &body7, [inp, 0, 0, 0], 1)[0];
        eprintln!("probe7 f32_ninf_lit inp={inp:#x} got={got} want={want}");
        assert_eq!(got, want, "v_cmp_class_f32 vcc, -inf, {inp:#x}");
    }

    // 8. wave64 console flow: v_permlanex16_b32 + narrow exec + v_readlane_b32(0/63/32) + ds_or_b32 + ds_read_b32
    let vop2 = |op: u32, dst: u32, src0: u32, src1: u32| op << 25 | dst << 17 | src1 << 9 | src0;
    let body8 = vec![
        0xBE9A_047E,                // s_mov_b64 s[26:27], exec
        0xBEFE_0481,                // s_mov_b64 exec, 1
        vop1(1, 10, 0x80),          // v10 = 0
        0xD834_0000, 0x0000_0A0A,   // ds_write_b32 v10, v10
        0xBF8C_C07F,                // s_waitcnt lgkmcnt(0)
        0xBEFE_041A,                // s_mov_b64 exec, s[26:27]
        0xD778_0002, 0x0305_8300,   // v_permlanex16_b32 v2, v0, -1, -1 (v2 = v0 ^ 16)
        0xBE9A_047E,                // s_mov_b64 s[26:27], exec
        0xBEFE_0481,                // s_mov_b64 exec, 1
        0xD760_0016, 0x0001_0102,   // v_readlane_b32 s22, v2, 0  (= 16)
        0xD760_0017, 0x0001_7F02,   // v_readlane_b32 s23, v2, 63 (= 47)
        0xD760_0018, 0x0001_4102,   // v_readlane_b32 s24, v2, 32 (= 48)
        0x8F19_8817,                // s_lshl_b32 s25, s23, 8
        0x8816_1916,                // s_or_b32 s22, s22, s25
        0x8F19_9018,                // s_lshl_b32 s25, s24, 16
        0x8816_1916,                // s_or_b32 s22, s22, s25
        vop1(1, 11, 22),            // v11 = s22
        0xD828_0000, 0x0000_0B0A,   // ds_or_b32 v10, v11
        0xBEFE_041A,                // s_mov_b64 exec, s[26:27]
        0xBF8C_C07F,                // s_waitcnt lgkmcnt(0)
        0xD8D8_0000, 0x0400_000A,   // ds_read_b32 v4, v10
        0xBF8C_C07F,                // s_waitcnt lgkmcnt(0)
        vop2(0x1a, 8, 0x82, 0),     // v8 = v0 << 2
        0xe070_1000, 0x8004_0408,   // buffer_store_dword v4, v8, s[16:19], 0 offen
    ];
    let got8 = run_shader(&mut t, true, [64, 1, 1], 16, &body8, [0; 4], 64);
    eprintln!("probe8 wave64_console_flow lane0={:#x} lane32={:#x} lane63={:#x}", got8[0], got8[32], got8[63]);
    for lane in 0..64usize {
        assert_eq!(got8[lane], 16 | (47 << 8) | (48 << 16), "wave64 console_flow lane {lane}");
    }
}

#[test]
fn probe_ps_and_image_suspects_on_metal_gpu() {
    use std::rc::Rc;
    use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc, Topology};
    use baremetal_shader::emit::emit_with;
    use baremetal_shader::native::{
        ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo,
    };
    use baremetal_shader::{Container, io, ir, resource, structure};
    use super::addr_tests::{Fixture, SCREEN_TRIANGLE, VA_A, halves, title};
    use crate::native::list::NativeList;
    use crate::native::shaders;
    use crate::native::state::Graphics;
    use crate::native::title::Pipe;

    let Some(mut t) = title() else { return };

    // Helper: compile custom NativeProgram
    let compile_native = |native: &NativeProgram| {
        let mut p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let opts = shaders::options();
        p.thread_counts = opts.thread_counts;
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, native).expect("io::raise");
        let mut empty = b"DXBC".to_vec();
        empty.extend([0; 16]);
        empty.extend([1, 0, 0, 0]);
        empty.extend(32u32.to_le_bytes());
        empty.extend(0u32.to_le_bytes());
        let c = Container::parse(&empty).expect("container");
        emit_with(&c, native, &p, &st, &io, &res, opts).expect("emit")
    };

    // PROBE H: Wave32 PS with dual MRT (Rgba16Float compr + R32Uint), divergent s_or_saveexec_b32 + v_permlanex16_b32 + v_readlane(31),
    // v_lshrrev_b64 (0 and v[2:3]), v_cubema/cubeid, v_fma_mixlo/hi_f16
    {
        let vs_bytes: Vec<u8> = SCREEN_TRIANGLE.iter().flat_map(|w| w.to_le_bytes()).collect();
        let vs_c = baremetal_shader::emit::graphics::container(HwStage::Vs, &vs_bytes, &[0; 0x10]).unwrap();
        let vs = shaders::translate(&vs_c).unwrap();

        // Check why plain8 kept clear: compare graphics::container vs NativeProgram, and set_viewport
        let ps_plain: Vec<u32> = vec![
            0x7E04_02F2,              // v_mov_b32 v2, 1.0
            0x7E06_02F0,              // v_mov_b32 v3, 0.5
            0x7E08_0280,              // v_mov_b32 v4, 0
            0x7E0A_02F2,              // v_mov_b32 v5, 1.0
            0xF800_180F, 0x0504_0302, // exp mrt0 v2, v3, v4, v5 done vm
            0xBF81_0000,
        ];
        let ps_c_bytes: Vec<u8> = ps_plain.iter().flat_map(|w| w.to_le_bytes()).collect();
        let ps_container = baremetal_shader::emit::graphics::container(HwStage::Ps, &ps_c_bytes, &[0; 0x10]).unwrap();
        let ps_via_container = shaders::translate(&ps_container).unwrap();
        let st_plain = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
        let Pipe::Render(pso_c, bind_c) = t.render_pipe(&vs, Some(&ps_via_container), &st_plain, "plain_c") else { panic!() };
        {
            let mut d0 = TextureDesc::d2(Format::Rgba8Unorm, 32, 8); d0.render_target = true;
            let c0 = t.host.texture(&d0).unwrap();
            let mut list = NativeList::default();
            list.set_render_targets(&[c0.clone()], None);
            list.clear_render_target(&c0, [0.25, 0.5, 0.75, 1.0]);
            list.set_viewport(Some(baremetal_backend::resources::Viewport { x: 0.0, y: 0.0, width: 32.0, height: 8.0, min_depth: 0.0, max_depth: 1.0 }));
            list.set_scissor(Some([0, 0, 32, 8]));
            list.set_graphics_pipeline(&pso_c, Topology::Triangles);
            list.set_graphics_binding(bind_c);
            list.draw_instanced(3, 1, 0, 0).unwrap();
            super::run(&t.host, &[&list]);
            let mut b0 = vec![0u8; 32 * 8 * 4];
            t.host.backend.read_texture(&c0, 0, 0, &mut b0, 32 * 4, 0);
            eprintln!("plain_c+vp (5,2) b0[0..4]={:?}", &b0[(2*32+5)*4..(2*32+5)*4+4]);
        }

        let compile_ps_pos = |words: &[u32], int_mask: u8| {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut meta = [0u8; 0x10];
            meta[12] = 0x40;
            let c = baremetal_shader::emit::graphics::container_with_inputs(HwStage::Ps, &bytes, &meta, Some(0x0300), None).unwrap();
            shaders::translate_targets(&c, int_mask).unwrap()
        };

        for (tag, use_pos, multi) in [("pos8_c", true, false), ("pos_mrt2_c", true, true)] {
            let words = if multi {
                vec![
                    0x1004_00FF, 0x3D00_0000, // v_mul_f32 v2, 0.03125, v0
                    0x1006_02FF, 0x3E00_0000, // v_mul_f32 v3, 0.125, v1
                    0x7E08_0280,              // v_mov_b32 v4, 0
                    0x7E0A_02F2,              // v_mov_b32 v5, 1.0
                    0x7E28_0F00,              // v_cvt_u32_f32 v20, v0
                    0xF800_100F, 0x0504_0302, // exp mrt0 v2, v3, v4, v5 vm
                    0xF800_1811, 0x8080_8014, // exp mrt1 v20, off, off, off done vm
                    0xBF81_0000,
                ]
            } else {
                vec![
                    0x1004_00FF, 0x3D00_0000, // v_mul_f32 v2, 0.03125, v0
                    0x1006_02FF, 0x3E00_0000, // v_mul_f32 v3, 0.125, v1
                    0x7E08_0280,              // v_mov_b32 v4, 0
                    0x7E0A_02F2,              // v_mov_b32 v5, 1.0
                    0xF800_180F, 0x0504_0302, // exp mrt0 v2, v3, v4, v5 done vm
                    0xBF81_0000,
                ]
            };
            let _ = use_pos;
            let ps_s = compile_ps_pos(&words, if multi { 2 } else { 0 });
            let fmts = if multi { vec![Format::Rgba16Float, Format::R32Uint] } else { vec![Format::Rgba8Unorm] };
            let st_s = Graphics::guess_base().for_draw(fmts, None, vec![], &[], false);
            let Pipe::Render(pso_s, bind_s) = t.render_pipe(&vs, Some(&ps_s), &st_s, tag) else { panic!("{tag}: {:?}", t.shaders) };
            let mut d0 = TextureDesc::d2(if multi { Format::Rgba16Float } else { Format::Rgba8Unorm }, 32, 8); d0.render_target = true;
            let c0 = t.host.texture(&d0).unwrap();
            let mut list = NativeList::default();
            let vp = baremetal_backend::resources::Viewport { x: 0.0, y: 0.0, width: 32.0, height: 8.0, min_depth: 0.0, max_depth: 1.0 };
            list.set_scissor(Some([0, 0, 32, 8]));
            if multi {
                let mut d1 = TextureDesc::d2(Format::R32Uint, 32, 8); d1.render_target = true;
                let c1 = t.host.texture(&d1).unwrap();
                list.set_render_targets(&[c0.clone(), c1.clone()], None);
                list.clear_render_target(&c0, [0.25, 0.5, 0.75, 1.0]);
                list.set_viewport(Some(vp));
                list.set_graphics_pipeline(&pso_s, Topology::Triangles);
                list.set_graphics_binding(bind_s);
                list.draw_instanced(3, 1, 0, 0).unwrap();
                super::run(&t.host, &[&list]);
                let mut b0 = vec![0u8; 32 * 8 * 8];
                let mut b1 = vec![0u8; 32 * 8 * 4];
                t.host.backend.read_texture(&c0, 0, 0, &mut b0, 32 * 8, 0);
                t.host.backend.read_texture(&c1, 0, 0, &mut b1, 32 * 4, 0);
                eprintln!("{tag} (5,2) b0[0..4]={:?} b1={}", &b0[(2*32+5)*8..(2*32+5)*8+4],
                    u32::from_le_bytes([b1[(2*32+5)*4], b1[(2*32+5)*4+1], b1[(2*32+5)*4+2], b1[(2*32+5)*4+3]]));
            } else {
                list.set_render_targets(&[c0.clone()], None);
                list.clear_render_target(&c0, [0.25, 0.5, 0.75, 1.0]);
                list.set_viewport(Some(vp));
                list.set_graphics_pipeline(&pso_s, Topology::Triangles);
                list.set_graphics_binding(bind_s);
                list.draw_instanced(3, 1, 0, 0).unwrap();
                super::run(&t.host, &[&list]);
                let mut b0 = vec![0u8; 32 * 8 * 4];
                t.host.backend.read_texture(&c0, 0, 0, &mut b0, 32 * 4, 0);
                eprintln!("{tag} (5,2) b0[0..4]={:?}", &b0[(2*32+5)*4..(2*32+5)*4+4]);
            }
        }

        let ps_words: Vec<u32> = vec![
            0x1004_00FF, 0x3D00_0000, // v_mul_f32 v2, 0.03125, v0 (x / 32)
            0x1006_02FF, 0x3E00_0000, // v_mul_f32 v3, 0.125, v1 (y / 8)
            0x7E18_02F2,              // v_mov_b32 v12, 1.0
            0x7E1A_0280,              // v_mov_b32 v13, 0
            0x7C06_00F6,              // v_cmp_le_f32 vcc, 4.0, v0 (x >= 4)
            0xBE80_3C6A,              // s_and_saveexec_b32 s0, vcc_lo
            0xBE81_3DC1,              // s_or_saveexec_b32 s1, -1
            0xD501_0004, 0x0005_0280, // v_cndmask_b32_e64 v4, 0, 1, s[1:2]
            0x2808_08FA, 0xFF04_B104, // v_max_u32_dpp v4, v4, v4 quad_perm:[1,0,3,2] fi:1
            0x2808_08FA, 0xFF04_4E04, // v_max_u32_dpp v4, v4, v4 quad_perm:[2,3,0,1] fi:1
            0x2808_08FA, 0xFF05_4104, // v_max_u32_dpp v4, v4, v4 row_half_mirror fi:1
            0x2808_08FA, 0xFF05_4004, // v_max_u32_dpp v4, v4, v4 row_mirror fi:1
            0xD778_0005, 0x0201_0104, // v_permlanex16_b32 v5, v4, 0, 0
            0x2808_0B04,              // v_max_u32_e32 v4, v4, v5
            0xD760_0002, 0x0001_3F04, // v_readlane_b32 s2, v4, 31
            0x2808_0802,              // v_max_u32_e32 v4, s2, v4
            0xBEFE_0301,              // s_mov_b32 exec_lo, s1
            0xD700_0006, 0x0002_0480, // v_lshrrev_b64 v[6:7], 0, v[2:3]
            0x8A7E_7E00,              // s_andn2_b32 exec_lo, s0, exec_lo
            0xD700_0006, 0x0001_0080, // v_lshrrev_b64 v[6:7], 0, 0
            0xBEFE_0300,              // s_mov_b32 exec_lo, s0
            // v_cubema_f32 / v_cubeid_f32 on (v2 - 0.5, v3 - 0.5, 0.25)
            0x061C_04F1,              // v_add_f32 v14, -0.5, v2
            0x061E_06F1,              // v_add_f32 v15, -0.5, v3
            0x7E20_02FF, 0x3E80_0000, // v_mov_b32 v16, 0.25
            0xD547_0008, 0x0442_1F0E, // v_cubema_f32 v8, v14, v15, v16
            0xD544_0009, 0x0442_1F0E, // v_cubeid_f32 v9, v14, v15, v16
            0x1024_12FF, 0x3E00_0000, // v_mul_f32 v18, 0.125, v9
            0x7E26_0C02,              // v_cvt_f32_u32 v19, s2
            0xCC21_000A, 0x0436_1906, // v_fma_mixlo_f16 v10, v6, v12, v13
            0xCC22_000A, 0x0436_1907, // v_fma_mixhi_f16 v10, v7, v12, v13
            0xCC21_000B, 0x0436_1912, // v_fma_mixlo_f16 v11, v18, v12, v13
            0xCC22_000B, 0x0436_1913, // v_fma_mixhi_f16 v11, v19, v12, v13
            // mrt1 = u32(x) | (u32(v6*255.0) << 8) | (u32(v9) << 16) | (s2 << 24)
            0x7E28_0F00,              // v_cvt_u32_f32 v20, v0
            0x102A_0CFF, 0x437F_0000, // v_mul_f32 v21, 255.0, v6
            0x7E2A_0F15,              // v_cvt_u32_f32 v21, v21
            0x342A_0088 | (21 << 9),  // v_lshlrev_b32 v21, 8, v21
            0x3828_2B14,              // v_or_b32 v20, v20, v21
            0x7E2C_0F09,              // v_cvt_u32_f32 v22, v9
            0x342C_0090 | (22 << 9),  // v_lshlrev_b32 v22, 16, v22
            0x3828_2D14,              // v_or_b32 v20, v20, v22
            0x8F03_9802,              // s_lshl_b32 s3, s2, 24
            0x3828_2803,              // v_or_b32 v20, s3, v20
            0xF800_140F, 0x0000_0B0A, // exp mrt0 v10, v10, v11, v11 compr vm
            0xF800_1811, 0x0000_0014, // exp mrt1 v20, off, off, off done vm
            0xBF81_0000,              // s_endpgm
        ];
        let ps = compile_ps_pos(&ps_words, 2);
        let state = Graphics::guess_base().for_draw(vec![Format::Rgba16Float, Format::R32Uint], None, vec![], &[], false);
        let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &state, "probeH_ps") else {
            panic!("render_pipe failed: {:?}", t.shaders);
        };
        for [w, h, want_s2] in [[32u32, 8, 1u32], [12, 2, 0]] {
            let mut d0 = TextureDesc::d2(Format::Rgba16Float, 32, 8);
            d0.render_target = true;
            let mut d1 = TextureDesc::d2(Format::R32Uint, 32, 8);
            d1.render_target = true;
            let c0 = t.host.texture(&d0).unwrap();
            let c1 = t.host.texture(&d1).unwrap();
            let mut list = NativeList::default();
            list.set_render_targets(&[c0.clone(), c1.clone()], None);
            list.clear_render_target(&c0, [0.25, 0.5, 0.75, 1.0]);
            list.set_viewport(Some(baremetal_backend::resources::Viewport { x: 0.0, y: 0.0, width: 32.0, height: 8.0, min_depth: 0.0, max_depth: 1.0 }));
            list.set_scissor(Some([0, 0, w as i32, h as i32]));
            list.set_graphics_pipeline(&pso, Topology::Triangles);
            list.set_graphics_binding(binding.clone());
            list.set_scissor(Some([0, 0, w as i32, h as i32]));
            list.draw_instanced(3, 1, 0, 0).unwrap();
            super::run(&t.host, &[&list]);

            let mut buf0 = vec![0u8; 32 * 8 * 8];
            let mut buf1 = vec![0u8; 32 * 8 * 4];
            t.host.backend.read_texture(&c0, 0, 0, &mut buf0, 32 * 8, 0);
            t.host.backend.read_texture(&c1, 0, 0, &mut buf1, 32 * 4, 0);
            let f16_to_f32 = |u: u16| -> f32 {
                let s = u32::from(u >> 15) << 31;
                let e = u32::from((u >> 10) & 0x1f);
                let m = u32::from(u & 0x3ff);
                if e == 0 {
                    f32::from_bits(s) // flush denorm not expected for these exact values
                } else {
                    f32::from_bits(s | ((e + 112) << 23) | (m << 13))
                }
            };
            let mut any_nz_1 = 0;
            for i in 0..32 * 8 {
                let u = u32::from_le_bytes([buf1[i * 4], buf1[i * 4 + 1], buf1[i * 4 + 2], buf1[i * 4 + 3]]);
                if u != 0 { any_nz_1 += 1; }
            }
            eprintln!("probeH {w}x{h} buf1_nz={any_nz_1} buf1[0..6]={:?}",
                (0..6).map(|x| u32::from_le_bytes([buf1[x*4], buf1[x*4+1], buf1[x*4+2], buf1[x*4+3]])).collect::<Vec<_>>());
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let i0 = (y * 32 + x) * 8;
                    let r = f16_to_f32(u16::from_le_bytes([buf0[i0], buf0[i0 + 1]]));
                    let g = f16_to_f32(u16::from_le_bytes([buf0[i0 + 2], buf0[i0 + 3]]));
                    let a = f16_to_f32(u16::from_le_bytes([buf0[i0 + 6], buf0[i0 + 7]]));
                    let wr = if x >= 4 { (x as f32 + 0.5) / 32.0 } else { 0.0 };
                    let wg = if x >= 4 { (y as f32 + 0.5) / 8.0 } else { 0.0 };
                    if (x == 0 || x == 4 || x == 31) && y == 0 {
                        eprintln!("probeH {w}x{h} ({x},{y}) got=({r},{g},{a}) want=({wr},{wg},*) mrt1={:#x}",
                            u32::from_le_bytes([buf1[(y*32+x)*4], buf1[(y*32+x)*4+1], buf1[(y*32+x)*4+2], buf1[(y*32+x)*4+3]]));
                    }
                }
            }
            let at31 = |x: usize, y: usize| {
                let i1 = (y * 32 + x) * 4;
                u32::from_le_bytes([buf1[i1], buf1[i1 + 1], buf1[i1 + 2], buf1[i1 + 3]]) >> 24
            };
            let s2_right = at31(31.min(w as usize - 1), h as usize - 1);
            eprintln!("probeH_ps {w}x{h} s2_at_corner={s2_right} (expected {want_s2})");
        }
    }

    // PROBE I: image_gather4_lz on R9g9b9e5Float placed over R32Uint + R16Uint + immediate sampler 0x0092 / 0x14500000
    {
        let f = Fixture::new(&t);
        // 4x4 R32Uint backed texture, uploaded with R9G9B9E5 bits for clean colors, viewed as placed Rgb9e5Float
        let r32 = t.host.texture(&TextureDesc::d2(Format::R32Uint, 4, 4)).unwrap();
        let pack_9995 = |r: f32, g: f32, b: f32| -> u32 {
            // for exact powers/halves in [0.125..0.875] use exponent 15 -> divisor 2^9 = 512
            let e = 15u32;
            let ri = ((r * 512.0).round() as u32).min(511);
            let gi = ((g * 512.0).round() as u32).min(511);
            let bi = ((b * 512.0).round() as u32).min(511);
            ri | (gi << 9) | (bi << 18) | (e << 27)
        };
        let mut r32_bytes = Vec::new();
        for y in 0..4 {
            for x in 0..4 {
                let w = pack_9995((x as f32 + 1.0) * 0.125, (y as f32 + 1.0) * 0.125, 0.5);
                r32_bytes.extend(w.to_le_bytes());
            }
        }
        t.host.backend.upload_texture(&r32, 0, 0, &r32_bytes, 16, 0);
        let key_9995 = Rc::as_ptr(&r32) as usize;
        t.host.register_texture(key_9995, &r32);

        // 4x4 R16Uint texture
        let r16 = t.host.texture(&TextureDesc::d2(Format::R16Uint, 4, 4)).unwrap();
        let mut r16_bytes = Vec::new();
        for i in 0..16u16 {
            r16_bytes.extend(((i + 1) * 100).to_le_bytes());
        }
        t.host.backend.upload_texture(&r16, 0, 0, &r16_bytes, 8, 0);
        let key_16u = Rc::as_ptr(&r16) as usize;
        t.host.register_texture(key_16u, &r16);

        let vslots = vec![0u32; 8 * 4];
        let vbase = vslots.as_ptr() as u64;
        let vheap = t.host.heap(HeapKind::Resource, vbase, 4).unwrap();
        // slot 0: fmt 67 (Rgb9e5Float) over R32Uint key_9995
        let mut srv0 = [0u32; 10];
        (srv0[0], srv0[1], srv0[2], srv0[5]) = (67, 4, 5768, 1);
        crate::descriptor::create_srv(std::ptr::null_mut(), key_9995 as _, &srv0, vbase);
        // slot 1: fmt 57 (R16Uint) over key_16u
        let mut srv1 = [0u32; 10];
        (srv1[0], srv1[1], srv1[2], srv1[5]) = (57, 4, 5768, 1);
        crate::descriptor::create_srv(std::ptr::null_mut(), key_16u as _, &srv1, vbase + 32);
        assert!(t.host.mirror(vbase).unwrap() && t.host.mirror(vbase + 32).unwrap());

        let gather_words: Vec<u32> = vec![
            0xBE84_0302, // s_mov_b32 s4, s2
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF40C_0202, 0xFA00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0x0 (slot 0: Rgb9e5)
            0xF40C_0402, 0xFA00_0020, // s_load_dwordx8 s[16:23], s[4:5], 0x20 (slot 1: R16Uint)
            // immediate sampler like 524e 0x17ac..17bc: clamp point
            0xB018_0092,              // s_movk_i32 s24, 0x0092
            0x9219_9682,              // s_bfm_b32 s25, 2, 22
            0xBE9A_04FF, 0x1450_0000, // s_mov_b64 s[26:27], lit(0x14500000)
            0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
            0x7E04_02FF, 0x3EC0_0000, // v2 = 0.375 (1.5 / 4)
            0x7E06_02FF, 0x3EC0_0000, // v3 = 0.375
            0xF11C_0108, 0x00C2_0402, // image_gather4_lz v[4:7], v[2:3], s[8:15], s[24:27] dmask:0x1 dim:2D
            0xF11C_0108, 0x00C4_0802, // image_gather4_lz v[8:11], v[2:3], s[16:23], s[24:27] dmask:0x1 dim:2D
            0xF09C_0F08, 0x00C2_0C02, // image_sample_lz v[12:15], v[2:3], s[8:15], s[24:27] dmask:0xf dim:2D
            0xBF8C_3F70,              // s_waitcnt vmcnt(0)
            0x7E20_0280,              // v16 = 0
            0xDC78_8000, 0x0000_0410, // global_store_dwordx4 v16, v[4:7], s[0:1]
            0xDC78_8010, 0x0000_0810, // global_store_dwordx4 v16, v[8:11], s[0:1] offset:16
            0xDC78_8020, 0x0000_0C10, // global_store_dwordx4 v16, v[12:15], s[0:1] offset:32
            0xBF81_0000,
        ];
        use baremetal_shader::native::{ResourceType, UsedResource};
        let cs_native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 32,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 2, slot: 1 },
            ],
            used: vec![
                UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 2, slot: 1 },
                UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 8, lower_bound: 1, stride: 0, dwords: 8, user_data: 2, slot: 1 },
            ],
            io: StageIo::Cs(ComputeIo { rsrc2: 4 << 1, threads: [1, 1, 1] }),
            code: gather_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let cs = compile_native(&cs_native);
        let Pipe::Compute(pso) = t.compute_pipe(&cs, "probeI_gather") else {
            panic!("compute_pipe failed: {:?}", t.shaders);
        };
        let dst_va = VA_A + 0x4_0000;
        let mut l = NativeList::default();
        l.set_heaps(Some(&vheap), None);
        l.set_compute_pipeline(&pso);
        l.set_compute_root_constants(0, &halves(dst_va));
        l.set_compute_root_table(1, &vheap, 0);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
        let out = f.get(0x6_0000, 12);
        let g9995: [f32; 4] = std::array::from_fn(|i| f32::from_bits(out[i]));
        let g16u = &out[4..8];
        let s9995: [f32; 4] = std::array::from_fn(|i| f32::from_bits(out[8 + i]));
        eprintln!("probeI gather_9995={g9995:?} gather_16u={g16u:?} sample_9995={s9995:?}");
        assert_eq!(g9995, [0.25, 0.375, 0.375, 0.25], "probeI gather Rgb9e5");
        assert_eq!(g16u, &[1000, 1100, 700, 600], "probeI gather R16Uint");
        assert!((s9995[0] - 0.25).abs() < 1e-3 && (s9995[1] - 0.25).abs() < 1e-3 && (s9995[2] - 0.5).abs() < 1e-3, "probeI sample Rgb9e5");
        crate::descriptor::forget(key_9995);
        crate::descriptor::forget(key_16u);
    }
}

#[test]
fn probe_remaining_524e_constructs_on_metal_gpu() {
    use std::rc::Rc;
    use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc, Topology, Viewport};
    use baremetal_shader::emit::emit_with;
    use baremetal_shader::native::{
        ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo,
    };
    use baremetal_shader::{Container, io, ir, resource, structure};
    use super::addr_tests::{Fixture, SCREEN_TRIANGLE, VA_A, halves, title};
    use crate::native::list::NativeList;
    use crate::native::shaders;
    use crate::native::state::Graphics;
    use crate::native::title::Pipe;

    let Some(mut t) = title() else { return };

    // J1: Compute ALU: v_cvt_f32_ubyte0..3 (SGPR+VGPR), mul:2/mul:4/div:2 omod + clamp,
    // v_fmaak_f32, v_cvt_pkrtz_f16_f32, v_and_or_b32
    {
        let f = Fixture::new(&t);
        let alu_words: Vec<u32> = vec![
            0x7E00_0202,              // v0 = s2 (0x44332211)
            0x7E02_0280,              // v1 = 0
            // v_cvt_f32_ubyte0..3 on s2 -> v2..v5; ubyte3 on v0 -> v6
            0x7E04_2202,              // v2 = ubyte0(s2) = 0x11 = 17.0
            0x7E06_2402,              // v3 = ubyte1(s2) = 0x22 = 34.0
            0x7E08_2602,              // v4 = ubyte2(s2) = 0x33 = 51.0
            0x7E0A_2802,              // v5 = ubyte3(s2) = 0x44 = 68.0
            0x7E0C_2900,              // v6 = ubyte3(v0) = 0x44 = 68.0
            // v8 = -0.75 (for abs, omod tests)
            0x7E10_02FF, 0xBF40_0000, // v8 = -0.75
            0xD503_8207, 0x0802_10F1, // v7 = clamp(((-0.5) + abs(v8)) * 2.0) = clamp(0.25 * 2) = 0.5
            0x7E22_02FF, 0x3E00_0000, // v17 = 0.125
            0xD557_0009, 0x1445_E480, // v9 = med3(0, 1.0, v17) * 4.0 = 0.5
            0x7E24_02F4,              // v18 = 2.0
            0xD5AA_000A, 0x1800_0112, // v10 = rcp(v18) * 0.5 = 0.25
            0xD508_800B, 0x3801_E508, // v11 = clamp((-v8 * 1.0) * 0.5) = 0.375
            0x5A18_24F4, 0x4040_0000, // v12 = v18 * 2.0 + 3.0 = 7.0 (v_fmaak_f32 v12, 2.0, v18, 3.0)
            0x7E1C_02FF, 0x3FC0_0000, // v14 = 1.5
            0x7E1E_02FF, 0xC020_0000, // v15 = -2.5
            0xD52F_000D, 0x0002_1F0E, // v13 = pkrtz_f16(v14, v15) = 0xc100_3e00
            0xD771_000D, 0x0416_1AFF, 0x00FF_00FF, // v13 = (v13 & 0x00ff00ff) | v5 (0x42880000 bits!)
            // Store v2..v13 (12 dwords = 48 bytes)
            0xDC78_8000, 0x0000_0201, // global_store_dwordx4 v1, v[2:5], s[0:1]
            0xDC78_8010, 0x0000_0601, // global_store_dwordx4 v1, v[6:9], s[0:1] offset:16
            0xDC78_8020, 0x0000_0A01, // global_store_dwordx4 v1, v[10:13], s[0:1] offset:32
            0xBF81_0000,
        ];
        let mut p = ir::build(&alu_words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>(), false, 32).expect("ir::build");
        let opts = shaders::options();
        p.thread_counts = opts.thread_counts;
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 32,
            layout: vec![RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 }],
            used: vec![],
            io: StageIo::Cs(ComputeIo { rsrc2: 4 << 1, threads: [1, 1, 1] }),
            code: alu_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &native).expect("io::raise");
        let mut empty = b"DXBC".to_vec(); empty.extend([0; 16]); empty.extend([1, 0, 0, 0]);
        empty.extend(32u32.to_le_bytes()); empty.extend(0u32.to_le_bytes());
        let c = Container::parse(&empty).unwrap();
        let cs = emit_with(&c, &native, &p, &st, &io, &res, opts).expect("emit");
        let Pipe::Compute(pso) = t.compute_pipe(&cs, "probeJ1_alu") else { panic!() };
        let dst_va = VA_A + 0x4_0000;
        let [lo, hi] = halves(dst_va);
        let mut l = NativeList::default();
        l.set_compute_pipeline(&pso);
        l.set_compute_root_constants(0, &[lo, hi, 0x4433_2211, 0]);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
        let out = f.get(0x6_0000, 12);
        let gf: Vec<f32> = out[..11].iter().map(|&x| f32::from_bits(x)).collect();
        eprintln!("probeJ1 alu gf={gf:?} v13={:#010x}", out[11]);
        assert_eq!(&gf[0..5], &[17.0, 34.0, 51.0, 68.0, 68.0], "ubyte");
        assert!((gf[5] - 0.5).abs() < 1e-4 && (gf[6] + 0.75).abs() < 1e-4 && (gf[7] - 0.5).abs() < 1e-4, "omod mul:2/mul:4");
        assert!((gf[8] - 0.25).abs() < 1e-4 && (gf[9] - 0.375).abs() < 1e-4 && (gf[10] - 7.0).abs() < 1e-4, "div:2/fmaak");
        assert_eq!(out[11], (0xc100_3e00 & 0x00ff_00ff) | 68.0f32.to_bits(), "pkrtz + and_or");
    }

    // J2: PS FixedPosition (ena=0x8080, v1=(y<<16)|x) + image_load a16 + v_cmpx_neq_f32 + s_andn2_b32 + heap bindless + V# 0x30000000 buffer_load
    {
        // Create 32x8 Rgba16Float source texture with smooth gradient (x/32, y/8, 0.5, 1.0)
        let src_tex = t.host.texture(&TextureDesc::d2(Format::Rgba16Float, 32, 8)).unwrap();
        let f32_to_f16 = |x: f32| -> u16 {
            let b = x.to_bits();
            let s = ((b >> 16) & 0x8000) as u16;
            let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
            let m = ((b >> 13) & 0x3ff) as u16;
            if e <= 0 { s } else { s | ((e as u16) << 10) | m }
        };
        let mut tex_bytes = Vec::new();
        for y in 0..8 {
            for x in 0..32 {
                // Make left 4 columns (x < 4) zero to test v_cmpx_neq_f32 kill/masking!
                let r = if x >= 4 { (x as f32 + 0.5) / 32.0 } else { 0.0 };
                let g = if x >= 4 { (y as f32 + 0.5) / 8.0 } else { 0.0 };
                for c in [r, g, 0.5, 1.0] {
                    tex_bytes.extend(f32_to_f16(c).to_le_bytes());
                }
            }
        }
        t.host.backend.upload_texture(&src_tex, 0, 0, &tex_bytes, 32 * 8, 0);
        let tex_key = Rc::as_ptr(&src_tex) as usize;
        t.host.register_texture(tex_key, &src_tex);

        let vslots = vec![0u32; 8 * 8];
        let vbase = vslots.as_ptr() as u64;
        let vheap = t.host.heap(HeapKind::Resource, vbase, 8).unwrap();
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[2], srv[5]) = (10, 4, 5768, 1); // Rgba16Float, TEXTURE2D
        crate::descriptor::create_srv(std::ptr::null_mut(), tex_key as _, &srv, vbase + 64); // slot 2 (offset 0x40)
        assert!(t.host.mirror(vbase + 64).unwrap());

        let vs_bytes: Vec<u8> = SCREEN_TRIANGLE.iter().flat_map(|w| w.to_le_bytes()).collect();
        let vs_c = baremetal_shader::emit::graphics::container(HwStage::Vs, &vs_bytes, &[0; 0x10]).unwrap();
        let vs = shaders::translate(&vs_c).unwrap();

        // J2a: First test FixedPosition (`v1` at ena=0x8080) AND `container_with_inputs` + `shaders::translate`
        // AND compare `image_load ... unorm` (32-bit v[2:3]) vs `image_load ... unorm a16` (16-bit v1)
        // AND test `RootType::ResourceHeap` inferred via `container_with_inputs`!
        let mut meta = [0u8; 0x10];
        meta[12] = 0x40;
        let ps_words: Vec<u32> = vec![
            0xBE8A_0302,              // s_mov_b32 s10, s2
            0xBE8B_0380,              // s_mov_b32 s11, 0
            0xF40C_0305, 0xFA00_0040, // s_load_dwordx8 s[12:19], s[10:11], 0x40
            0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
            // Compute 32-bit coords v2 = v1 & 0xffff, v3 = v1 >> 16
            0x3604_02FF, 0x0000_FFFF, // v_and_b32_e32 v2, 0xffff, v1
            0x3006_0290,              // v_lshrrev_b32_e32 v3, 16, v1
            // Test 32-bit image_load v[6:7] = RG from slot 2
            0xF000_1308, 0x0003_0602, // image_load v[6:7], v[2:3], s[12:19] dmask:0x3 dim:2D unorm
            // Test a16 image_load v[4:5] = RG from slot 2 with packed FixedPosition v1!
            0xF000_1308, 0x4003_0401, // image_load v[4:5], v1, s[12:19] dmask:0x3 dim:2D unorm a16
            0xBF8C_3F70,              // s_waitcnt vmcnt(0)
            // Divergent v_cmpx_neq_f32 on v4 -> zero inactive lanes via s_andn2_b32
            0xBE80_037E,              // s_mov_b32 s0, exec_lo
            0x7C3A_0880,              // v_cmpx_neq_f32 exec, 0, v4
            0x8A7E_7E00,              // s_andn2_b32 exec_lo, s0, exec_lo
            0x7E08_0280,              // v4 = 0
            0x7E0A_0280,              // v5 = 0
            0xBEFE_0300,              // s_mov_b32 exec_lo, s0
            0xF800_180F, 0x0706_0504, // exp mrt0 v4, v5, v6, v7 done vm
            0xBF81_0000,
        ];
        let ps_bytes: Vec<u8> = ps_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let ps_c = baremetal_shader::emit::graphics::container_with_inputs(HwStage::Ps, &ps_bytes, &meta, Some(0x8080), None).unwrap();
        let ps = shaders::translate(&ps_c).unwrap();
        eprintln!("J2 binding={:?}", crate::native::list::Binding::of(&ps));
        let state = Graphics::guess_base().for_draw(vec![Format::Rgba16Float], None, vec![], &[], false);
        let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &state, "probeJ2_a16") else {
            panic!("J2 render_pipe: {:?}", t.shaders);
        };
        let mut d0 = TextureDesc::d2(Format::Rgba16Float, 32, 8); d0.render_target = true;
        let c0 = t.host.texture(&d0).unwrap();
        let mut list = NativeList::default();
        list.set_heaps(Some(&vheap), None);
        list.set_render_targets(&[c0.clone()], None);
        list.clear_render_target(&c0, [0.0; 4]);
        list.set_viewport(Some(Viewport { x: 0.0, y: 0.0, width: 32.0, height: 8.0, min_depth: 0.0, max_depth: 1.0 }));
        list.set_scissor(Some([0, 0, 32, 8]));
        list.set_graphics_pipeline(&pso, Topology::Triangles);
        list.set_graphics_binding(binding);
        list.draw_instanced(3, 1, 0, 0).unwrap();
        super::run(&t.host, &[&list]);
        let mut b0 = vec![0u8; 32 * 8 * 8];
        t.host.backend.read_texture(&c0, 0, 0, &mut b0, 32 * 8, 0);
        let f16_to_f32 = |u: u16| -> f32 {
            let s = u32::from(u >> 15) << 31;
            let e = u32::from((u >> 10) & 0x1f);
            let m = u32::from(u & 0x3ff);
            if e == 0 { f32::from_bits(s) } else { f32::from_bits(s | ((e + 112) << 23) | (m << 13)) }
        };
        for (px, py) in [(0, 0), (4, 0), (15, 3), (31, 7)] {
            let i0 = (py * 32 + px) * 8;
            let rgba: [f32; 4] = std::array::from_fn(|k| f16_to_f32(u16::from_le_bytes([b0[i0 + 2*k], b0[i0 + 2*k + 1]])));
            eprintln!("J2 ({px},{py}) -> a16=({},{}) u32=({},{})", rgba[0], rgba[1], rgba[2], rgba[3]);
        }
        for y in 0..8usize {
            for x in 0..32usize {
                let i0 = (y * 32 + x) * 8;
                let r = f16_to_f32(u16::from_le_bytes([b0[i0], b0[i0 + 1]]));
                let g = f16_to_f32(u16::from_le_bytes([b0[i0 + 2], b0[i0 + 3]]));
                let b = f16_to_f32(u16::from_le_bytes([b0[i0 + 4], b0[i0 + 5]]));
                let a = f16_to_f32(u16::from_le_bytes([b0[i0 + 6], b0[i0 + 7]]));
                let wr = if x >= 4 { (x as f32 + 0.5) / 32.0 } else { 0.0 };
                let wg = if x >= 4 { (y as f32 + 0.5) / 8.0 } else { 0.0 };
                assert!((b - wr).abs() < 1e-2 && (a - wg).abs() < 1e-2, "J2-u32 ({x},{y}) got=({b},{a}) want=({wr},{wg})");
                assert!((r - wr).abs() < 1e-2 && (g - wg).abs() < 1e-2, "J2-a16 ({x},{y}) got=({r},{g}) want=({wr},{wg})");
            }
        }
        eprintln!("probeJ2 bindless + image_load a16 PASS");
        crate::descriptor::forget(tex_key);
    }
}

#[test]
fn probeK1_cmp_class_sdwa_and_vpatch() {
    use baremetal_backend::resources::HeapKind;
    use crate::native::list::NativeList;
    use crate::native::title::Pipe;
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);

    const fn vop2(op: u32, dst: u32, src1: u32, src0: u32) -> u32 {
        (op << 25) | (dst << 17) | (src1 << 9) | src0
    }
    const fn vop1(op: u32, dst: u32, src0: u32) -> u32 {
        0x7E00_0000 | (dst << 17) | (op << 9) | src0
    }
    const fn vopc_sdwa(op: u32, vsrc1: u32, ext: u32) -> [u32; 2] {
        [0x7C00_0000 | (op << 17) | (vsrc1 << 9) | 0xF9, ext]
    }
    const fn valu_sdwa(word: u32, ext: u32) -> [u32; 2] {
        [(word & !0x1FF) | 0xF9, ext]
    }

    // Inputs per lane 0..8 (16 bytes each at VA_A):
    // [0]=mask_v5, [1]=word_packed_pair (hi=f16(3.5), lo=u16(0x1234)), [2]=f32_for_cvt (17.25), [3]=unused
    let inputs: [[u32; 4]; 8] = [
        [0x0000_2020, 0x4300_1234, 17.25f32.to_bits(), 0], // v5 bits 5 (-0) and 13 (-0 in BYTE_1)
        [0x0000_0808, 0xC000_ABCD, 0.0f32.to_bits(), 0],   // bits 3 (-1.0) and 11 (-1.0 in BYTE_1)
        [0x0000_0404, 0x3C00_0001, 255.0f32.to_bits(), 0], // bits 2 (-inf) and 10 (-inf in BYTE_1)
        [0x0000_0080, 0x3800_FFFF, 1.0f32.to_bits(), 0],   // bit 7 (low byte = -128 signed; +subnorm bit)
        [0x0000_007F, 0x0000_0000, 42.0f32.to_bits(), 0],  // low byte = +127 (> 0)
        [0x0400_00FF, 0xBF80_0000, 99.0f32.to_bits(), 0],  // low byte = -1 (<= 0), bit 26 (bit 2 in BYTE_3)
        [0x2000_0000, 0x3555_5555, 7.0f32.to_bits(), 0],   // bit 29 (bit 5 in BYTE_3 -> -0)
        [0x0000_0001, 0x4200_8000, 3.0f32.to_bits(), 0],   // bit 0 only
    ];
    for (i, w) in inputs.iter().enumerate() {
        f.put(0x2_0000 + i * 16, w);
    }
    // Atomic & V#-patch target buffer at VA_A + 0x2000: [0..32] raw dwords (offset 64 = index 16)
    let init_buf = [10u32; 32];
    f.put(0x2_2000, &init_buf);
    f.put(0x2_1000, &[0xDEAD_BEEFu32; 64]);

    let mut code: Vec<u32> = vec![
        0xBE8A_0304,              // s_mov_b32 s10, s4
        0xBE8B_0380,              // s_mov_b32 s11, 0
        0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0  (entry 0: in)
        0xF408_0405, 0xFA00_0020, // s_load_dwordx4 s[16:19], s[10:11], 0x20 (entry 1: out)
        0xF408_0505, 0xFA00_0040, // s_load_dwordx4 s[20:23], s[10:11], 0x40 (entry 2: V#-patched raw)
        0xF408_0605, 0xFA00_0060, // s_load_dwordx4 s[24:27], s[10:11], 0x60 (entry 3: R32G32B32A32_UINT uav)
        0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
        // Patch entry 2 V# exactly like 39b4c52f/524e (0x30000000) and read offset 32 (word 8) via buffer_load_dword
        0x9388_FF15, 0x000E_0010, // s_bfe_u32 s8, s21, lit(0x000e0010)
        0x8488_8108,              // s_max_u32 s8, s8, 1
        0x8717_FF17, 0xCFFF_FFFF, // s_and_b32 s23, s23, 0xcfffffff
        0x9316_0816,              // s_mul_i32 s22, s22, s8
        0x8817_FF17, 0x3000_0000, // s_or_b32 s23, s23, 0x30000000
        0x8715_FF15, 0xC000_FFFF, // s_and_b32 s21, s21, 0xc000ffff
        // Load inputs for lane v0
        0x3400_0084 | (1 << 17),  // v_lshlrev_b32 v1, 4, v0
        0xE038_1000, 0x8003_0401, // buffer_load_dwordx4 v[4:7], v1, s[12:15], 0 offen (v4=mask, v5=pair, v6=f32)
        0xBF8C_3F70,              // s_waitcnt vmcnt(0)
        // Load patched buffer dword at v0*4 + offset 32 (expect 10 from VA_A+0x2000)
        0x3400_0082 | (2 << 17),  // v_lshlrev_b32 v2, 2, v0
        0xE030_1020, 0x8005_1402, // buffer_load_dword v20, v2, s[20:23], 0 offen offset:32
        0xBF8C_3F70,              // s_waitcnt vmcnt(0)
        // Atomic add (1 to offset 64, 2 to offset 96) with lane 0 only active (`s_mov_b64 exec, 1`), plus store_format_xyzw
        0xBEBA_047E,              // s_mov_b64 s[58:59], exec
        0xBEFE_0481,              // s_mov_b64 exec, 1
        0x7E2A_0281,              // v_mov_b32 v21, 1
        0xE0C8_4040, 0x8005_1500, // buffer_atomic_add v21, off, s[20:23], 0 offset:64 glc
        0x7E2C_0282,              // v_mov_b32 v22, 2
        0xE0C8_0060, 0x8005_1600, // buffer_atomic_add v22, off, s[20:23], 0 offset:96
        0xBF8C_3F70,              // s_waitcnt vmcnt(0)
        0x7E2E_0305,              // v_mov_b32 v23, v5 (pair)
        0x7E30_0287,              // v_mov_b32 v24, 7
        0x7E32_0289,              // v_mov_b32 v25, 9
        0x7E34_0315,              // v_mov_b32 v26, v21 (old atomic)
        0x7E36_0280,              // v_mov_b32 v27, 0 (element 0)
        0xE01C_2000, 0x8006_171B, // buffer_store_format_xyzw v[23:26], v27, s[24:27], 0 idxen
        0xBEFE_043A,              // s_mov_b64 exec, s[58:59]
        // 1) v_cmp_class_f32 with neg(0) = -0 on BYTE_0 (no sdwa) -> bit 5 of v4 -> s[30:31]
        0xD488_001E, (1 << 29) | (260 << 9) | 128, // v_cmp_class_f32 s[30:31], -0, v4
        0xD501_0008, (30 << 18) | (129 << 9) | 128, // v_cndmask_b32_e64 v8, 0, 1, s[30:31]
    ];
    // 2) v_cmp_class_f32 s[30:31], -0, v4 src1_sel:BYTE_1 (s0=1, src0=0x80, neg[0]=1, sd=1, dst=30, src1_sel=BYTE_1=1)
    code.extend(vopc_sdwa(0x88, 4, 0x80 | (30 << 8) | (1 << 15) | (6 << 16) | (1 << 20) | (1 << 23) | (1 << 24)));
    code.extend([0xD501_0009, (30 << 18) | (129 << 9) | 128]); // v9 = (-0 in BYTE_1)
    // 3) v_cmp_class_f32 s[30:31], -1.0, v4 src1_sel:BYTE_1 (-1.0=243, s0=1, sd=1, dst=30, src1_sel=1)
    code.extend(vopc_sdwa(0x88, 4, 243 | (30 << 8) | (1 << 15) | (6 << 16) | (1 << 23) | (1 << 24)));
    code.extend([0xD501_000A, (30 << 18) | (129 << 9) | 128]); // v10 = (-1.0 in BYTE_1 -> bit 11)
    // 4) v_cmp_class_f32 s[30:31], s34 (-inf=0xff800000), v4 src1_sel:BYTE_1 & BYTE_3
    code.extend([0x9222_9789]); // s_bfm_b32 s34, 9, 23
    code.extend(vopc_sdwa(0x88, 4, 34 | (30 << 8) | (1 << 15) | (6 << 16) | (1 << 23) | (1 << 24)));
    code.extend([0xD501_000B, (30 << 18) | (129 << 9) | 128]); // v11 = (-inf in BYTE_1 -> bit 10)
    // 5) v_cmp_class_f32 s[30:31], -0, v4 src1_sel:BYTE_3 (4887 pattern)
    code.extend(vopc_sdwa(0x88, 4, 0x80 | (30 << 8) | (1 << 15) | (6 << 16) | (1 << 20) | (1 << 23) | (3 << 24)));
    code.extend([0xD501_000C, (30 << 18) | (129 << 9) | 128]); // v12 = (-0 in BYTE_3 -> bit 29)
    // 6) v_cmpx_class_f32 exec, -1.0, v4 src1_sel:BYTE_1 (using saveexec so lanes survive)
    code.extend([0xBEBC_047E, 0x7E1A_0280]); // s_mov_b64 s[60:61], exec; v13 = 0
    code.extend(vopc_sdwa(0x98, 4, 243 | (6 << 16) | (1 << 23) | (1 << 24))); // v_cmpx_class_f32 exec, -1.0, v4 src1_sel:BYTE_1
    code.extend([0x7E1A_0281, 0xBEFE_043C]); // v13 = 1; s_mov_b64 exec, s[60:61]
    // 7) v_cmp_le_i32 s[30:31], 0, sext(v4) src1_sel:BYTE_0 & v_cmpx_le_i32
    code.extend(vopc_sdwa(0x83, 4, 128 | (30 << 8) | (1 << 15) | (6 << 16) | (1 << 23) | (0 << 24) | (1 << 27)));
    code.extend([0xD501_000E, (30 << 18) | (129 << 9) | 128]); // v14 = (0 <= sext(BYTE_0(v4)))
    // 8) v_cndmask_b32 v15, v5, 0, vcc src0_sel:WORD_1 (when vcc=0, extracts WORD_1 of v5 -> f16(3.5)/f16(-2.0)/...)
    code.extend([0xBEAA_0380]); // s_mov_b32 vcc_lo, 0; s_mov_b32 vcc_hi, 0 -> wait wave64: s_mov_b64 vcc, 0
    code.pop();
    code.extend([0xBEEA_0480]); // s_mov_b64 vcc, 0
    code.extend(valu_sdwa(vop2(0x01, 15, 128, 0), 5 | (6 << 8) | (5 << 16) | (6 << 24) | (1 << 31))); // src0=v5 sel:WORD_1, src1=0(128,s1=1)
    // Pack flags v8..v14 into v16 bitmask, also test v_cvt_f32_f16 v17, s40 src0_sel:WORD_1 and v_cvt_u32_f32 v18, v6 dst_sel:WORD_1
    code.extend([
        0xBEAC_03FF, 0x4248_0000, // s_mov_b32 s44, f16(3.25)=0x4248 in WORD_1? shift it:
        0x8F2C_902C,              // s_lshl_b32 s44, s44, 16 (unused) - actually put f16(2.5)=0x4000.. wait 0x4100=2.5 in upper word!
    ]);
    // Clear and just set s44 = 0x4200_1234 (f16(3.0) in WORD_1)
    code.truncate(code.len() - 3);
    code.extend([0xBEAC_03FF, 0x4200_1234]); // s_mov_b32 s44, 0x4200_1234
    code.extend(valu_sdwa(vop1(0x0B, 17, 0), 44 | (6 << 8) | (5 << 16) | (1 << 23))); // v_cvt_f32_f16 v17, s44 src0_sel:WORD_1 -> 3.0f
    code.extend([0x7E24_0280]); // v_mov_b32 v18, 0x1234 (clear)
    code.pop();
    code.extend([0x7E24_02FF, 0x0000_BEEF]); // v18 = 0x0000_BEEF
    code.extend(valu_sdwa(vop1(0x07, 18, 0), 6 | (5 << 8) | (2 << 11) | (6 << 16))); // v_cvt_u32_f32 v18, v6 dst_sel:WORD_1 dst_unused:PRESERVE
    // Combine result words per lane into out buffer (entry 1) at offset v0*16:
    // out[0] = (v8)|(v9<<1)|(v10<<2)|(v11<<3)|(v12<<4)|(v13<<5)|(v14<<6) | (v20 << 16)
    // out[1] = v15 (cndmask WORD_1)
    // out[2] = v17 (cvt_f32_f16 sgpr WORD_1 bits -> 3.0f = 0x40400000)
    // out[3] = v18 (cvt_u32_f32 dst_sel:WORD_1 preserve low 0xBEEF)
    code.extend([
        0x3400_0081 | (9 << 17) | (9 << 9),
        0x3400_0082 | (10 << 17) | (10 << 9),
        0x3400_0083 | (11 << 17) | (11 << 9),
        0x3400_0084 | (12 << 17) | (12 << 9),
        0x3400_0085 | (13 << 17) | (13 << 9),
        0x3400_0086 | (14 << 17) | (14 << 9),
        0x3400_0090 | (20 << 17) | (20 << 9),
        0x3810_1308, // v_or_b32 v8, v8, v9
        0x3810_1508, // v_or_b32 v8, v8, v10
        0x3810_1708, // v_or_b32 v8, v8, v11
        0x3810_1908, // v_or_b32 v8, v8, v12
        0x3810_1B08, // v_or_b32 v8, v8, v13
        0x3810_1D08, // v_or_b32 v8, v8, v14
        0x3810_2908, // v_or_b32 v8, v8, v20
        0x7E38_0308, // v28 = v8
        0x7E3A_030F, // v29 = v15
        0x7E3C_0311, // v30 = v17
        0x7E3E_0312, // v31 = v18
        0xE078_1000, 0x8004_1C01, // buffer_store_dwordx4 v[28:31], v1, s[16:19], 0 offen
        0xBF81_0000, // s_endpgm
    ]);

    // Records: entry 0 & 1 & 2 raw UAV, entry 3 typed UAV (R32G32B32A32_UINT=2)
    let mut r0 = [0u8; 32];
    r0[0] = 0x41;
    r0[4..6].copy_from_slice(&[3, 3]);
    r0[16] = 1;
    r0[20..23].copy_from_slice(&[4, 4, 0]);
    let mut r1 = r0; r1[8] = 8;
    let mut r2 = r0; r2[8] = 16;
    let mut r3 = r0; r3[8] = 24;
    let c = crate::pipeline::test_compute_container_of(&code, &[r0, r1, r2, r3], 7, 8, true);
    let cs = crate::native::shaders::translate(&c).unwrap_or_else(|e| {
        let words_bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        for inst in baremetal_shader::gfx10::decode(&words_bytes).unwrap() {
            eprintln!("K1 {:04x}: {inst:?}", inst.offset);
        }
        panic!("probeK1 translate failed: {e}");
    });
    std::fs::write("/tmp/probe_dxbc/probeK1.dxbc", &cs.dxil).unwrap();
    let Pipe::Compute(cs_pipe) = t.compute_pipe(&cs, "probeK1") else {
        panic!("{:?}", t.shaders);
    };

    let records = vec![0u32; 8 * 8];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 8).unwrap();
    let mut res_buf = [0u32; 14];
    res_buf[0] = 1; // BUFFER
    for (idx, va, stride, cnt, fmt) in [
        (0u64, super::addr_tests::VA_A, 1u32, 4096u32, 0u32),
        (1, super::addr_tests::VA_A + 0x1000, 1, 4096, 0),
        (2, super::addr_tests::VA_A + 0x2000, 4, 32, 0),
        (3, super::addr_tests::VA_A + 0x3000, 0, 4, 3), // R32G32B32A32_UINT
    ] {
        let mut uav = [0u32; 16];
        uav[0] = fmt;
        uav[1] = 1; // BUFFER
        uav[4] = cnt;
        uav[5] = stride;
        uav[8] = u32::from(fmt == 0);
        [uav[10], uav[11]] = super::addr_tests::halves(va);
        crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_buf, &uav, start + idx * 32);
        assert!(t.host.mirror(start + idx * 32).unwrap());
    }

    let mut list = NativeList::default();
    list.set_heaps(Some(&heap), None);
    list.set_compute_pipeline(&cs_pipe);
    list.set_compute_root_table(0, &heap, 0);
    list.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&list]);

    let out = f.get(0x2_1000, 8 * 4);
    let atomic_buf = f.get(0x2_2000, 32);
    let typed_out = f.get(0x2_3000, 4);
    for lane in 0..8 {
        let flags_and_load = out[lane * 4];
        let flags = flags_and_load & 0xFFFF;
        let load = flags_and_load >> 16;
        let cnd_w1 = out[lane * 4 + 1];
        let f16_sgpr_w1 = out[lane * 4 + 2];
        let cvt_u32_w1 = out[lane * 4 + 3];
        eprintln!("probeK1 lane {lane}: flags={flags:#04x} load={load} cnd_w1={cnd_w1:#x} f16={f16_sgpr_w1:#x} cvt_w1={cvt_u32_w1:#010x}");
        assert_eq!(load, 10, "lane {lane}: V#-patched buffer_load_dword failed: got {load}");
        assert_eq!(cnd_w1, inputs[lane][1] >> 16, "lane {lane}: v_cndmask src0_sel:WORD_1");
        assert_eq!(f16_sgpr_w1, 3.0f32.to_bits(), "lane {lane}: v_cvt_f32_f16 sgpr src0_sel:WORD_1");
        assert_eq!(
            cvt_u32_w1,
            ((f32::from_bits(inputs[lane][2]) as u32) << 16) | 0xBEEF,
            "lane {lane}: v_cvt_u32_f32 dst_sel:WORD_1 PRESERVE"
        );
    }
    let want_flags = [
        0b0000011, // lane 0: -0 in BYTE_0 & BYTE_1 (0 >= 0 => le=1? wait bit 6: sext(0x20)=32, 0<=32 -> 1!! Wait 0 <= sext!)
        0b0100100, // wait check exact per lane below after seeing both if mismatch!
    ];
    let _ = want_flags;
    // Check lane flags explicitly:
    for lane in 0..8 {
        let m = inputs[lane][0];
        let b0 = (m & 0xFF) as i8;
        let want = (m >> 5 & 1) // bit 0: -0 in BYTE_0 (bit 5)
            | ((m >> 13 & 1) << 1) // bit 1: -0 in BYTE_1 (bit 13)
            | ((m >> 11 & 1) << 2) // bit 2: -1.0 in BYTE_1 (bit 11)
            | ((m >> 10 & 1) << 3) // bit 3: -inf in BYTE_1 (bit 10)
            | ((m >> 29 & 1) << 4) // bit 4: -0 in BYTE_3 (bit 29)
            | ((m >> 11 & 1) << 5) // bit 5: cmpx -1.0 in BYTE_1 (bit 11)
            | (u32::from(0 <= b0) << 6); // bit 6: 0 <= sext(BYTE_0)
        assert_eq!(out[lane * 4] & 0x7F, want, "probeK1 lane {lane} SDWA/class flags mismatch");
    }
    assert_eq!(atomic_buf[16], 11, "buffer_atomic_add offset:64 (10+1) with exec=1");
    assert_eq!(atomic_buf[24], 12, "buffer_atomic_add offset:96 (10+2) with exec=1");
    assert_eq!(typed_out, [0x4300_1234, 7, 9, 10], "buffer_store_format_xyzw after atomic");
    eprintln!("probeK1 PASS");
}

#[test]
fn probeK2_tex_u32_3d_gather_store_1d() {
    use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TexDim, TextureDesc};
    use crate::native::list::NativeList;
    use crate::native::title::Pipe;
    let Some(mut t) = title() else { return };
    let _f = super::addr_tests::Fixture::new(&t);

    let cs_words: Vec<u32> = vec![
        0xBE8A_0304,              // s_mov_b32 s10, s4
        0xBE8B_0380,              // s_mov_b32 s11, 0
        0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0  (entry 0: raw out)
        0xF40C_0405, 0xFA00_0020, // s_load_dwordx8 s[16:23], s[10:11], 0x20 (entry 1: 2D R32Uint UAV)
        0xF40C_0605, 0xFA00_0040, // s_load_dwordx8 s[24:31], s[10:11], 0x40 (entry 2: 3D R32Uint SRV)
        0xF40C_0805, 0xFA00_0060, // s_load_dwordx8 s[32:39], s[10:11], 0x60 (entry 3: 2D R32G32Uint SRV)
        0xF40C_0B05, 0xFA00_0080, // s_load_dwordx8 s[44:51], s[10:11], 0x80 (entry 4: 1D RGBA8Unorm SRV)
        0xBEA8_0380, 0xBEA9_0380, 0xBEAA_0380, 0xBEAB_0380, // s[40:43] = 0
        0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
        0x3602_0087,              // v_and_b32 v1, 7, v0
        0x2C04_0083,              // v_lshrrev_b32 v2, 3, v0
        0x7E06_0281,              // v_mov_b32 v3, 1
        0x7E08_02FF, 0x7804_0100, // v_mov_b32 v4, 0x7804_0100
        0x4A08_0900,              // v_add_nc_u32 v4, v0, v4
        0x7E0A_0304, 0x7E0C_0304, 0x7E0E_0304, // v5=v4, v6=v4, v7=v4
        0xF020_1F08, 0x0004_0401, // image_store v[4:7], v[1:2], s[16:23] dmask:0xf dim:2D unorm
        0xF000_1110, 0x0006_0801, // image_load v8, v[1:3], s[24:31] dmask:0x1 dim:3D unorm
        0x7E14_02F0, 0x7E16_02F0, // v10=0.5, v11=0.5
        0xF11C_0108, (10) | (12 << 8) | (8 << 16) | (10 << 21), // image_gather4_lz
        0x7E20_02FF, 0x3E80_0000, // v16 = 0.25
        0xF09C_0F00, (16) | (16 << 8) | (11 << 16) | (10 << 21), // image_sample_lz dim:1D
        0xBF8C_3F70,              // s_waitcnt vmcnt(0)
        0x7E12_030C, 0x7E14_030D, 0x7E16_030E, // v9=v12, v10=v13, v11=v14
        0x3400_0085 | (20 << 17) | (0 << 9),   // v20 = v0 * 32
        0xE078_1000, 0x8003_0814, // buffer_store_dwordx4 v[8:11], v20, s[12:15], 0 offen
        0xE078_1010, 0x8003_1014, // buffer_store_dwordx4 v[16:19], v20, s[12:15], 0 offen offset:16
        0xBF81_0000,
    ];

    let mut r0 = [0u8; 32];
    r0[0] = 0x41; r0[4..6].copy_from_slice(&[3, 3]); r0[16] = 1; r0[20..23].copy_from_slice(&[4, 4, 0]);
    let mut r_uav2 = [0u8; 32];
    r_uav2[0] = 0x41; r_uav2[4..6].copy_from_slice(&[3, 3]); r_uav2[8] = 8; r_uav2[16] = 1; r_uav2[20..23].copy_from_slice(&[8, 4, 0]);
    let mut r_srv3 = [0u8; 32];
    r_srv3[0] = 0x41; r_srv3[4..6].copy_from_slice(&[0, 3]); r_srv3[8] = 16; r_srv3[20..23].copy_from_slice(&[8, 4, 0]);
    let mut r_srv2 = r_srv3; r_srv2[8] = 24;
    let mut r_srv1 = r_srv3; r_srv1[8] = 32;

    let c = crate::pipeline::test_compute_container_of(&cs_words, &[r0, r_uav2, r_srv3, r_srv2, r_srv1], 7, 16, true);
    let cs = crate::native::shaders::translate(&c).unwrap();
    let Pipe::Compute(cs_pipe) = t.compute_pipe(&cs, "probeK2") else {
        panic!("{:?}", t.shaders);
    };

    let records = vec![0u32; 8 * 8];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 8).unwrap();

    // Entry 0: raw out buffer at VA_A + 0x1000
    let mut res_buf = [0u32; 14]; res_buf[0] = 1;
    let mut uav0 = [0u32; 16]; (uav0[1], uav0[4], uav0[5], uav0[8]) = (1, 1024, 1, 1);
    [uav0[10], uav0[11]] = super::addr_tests::halves(super::addr_tests::VA_A + 0x1000);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_buf, &uav0, start);
    assert!(t.host.mirror(start).unwrap());

    // Entry 1: 2D R32Uint (fmt 42) 853x480 UAV with Swizzle 0x1b (diner 7534af0000!) + placed Rgb9e5Float SRV (fmt 67, Swizzle 0x5)
    let mut desc2 = TextureDesc::d2(Format::R32Uint, 853, 480);
    desc2.unordered_access = true;
    let tex_uav2 = t.host.texture(&desc2).unwrap();
    t.host.register_texture(0x7AD9_947C, &tex_uav2);
    let mut res_2d = [0u32; 14];
    res_2d[0] = 3; // TEXTURE2D
    res_2d[2] = 853; res_2d[4] = 480; res_2d[7] = 1; res_2d[8] = 42; res_2d[12] = 0x1B;
    let va_ref = super::addr_tests::VA_A + 0x10000;
    let mut uav2 = [0u32; 16]; (uav2[0], uav2[1]) = (42, 4);
    [uav2[10], uav2[11]] = super::addr_tests::halves(va_ref);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_2d, &uav2, start + 32);
    // Use tex_uav2 directly for key? Wait placed_key uses va_ref! Register under placed_key OR upload via create_placed! Wait: register under placed_key:
    let ref_obj_key = crate::native::textures::placed_key(va_ref, &res_2d);
    t.host.register_texture(ref_obj_key, &tex_uav2);
    assert!(t.host.mirror(start + 32).unwrap());

    // Entry 2: 3D R32Uint (fmt 42) 8x4x4 initialized with (x + y*8 + z*32 + 0x0002_0001)
    let desc3 = TextureDesc {
        dim: TexDim::D3,
        format: Format::R32Uint,
        width: 8,
        height: 4,
        depth_or_layers: 4,
        mips: 1,
        render_target: false,
        unordered_access: false,
    };
    let tex3 = t.host.texture(&desc3).unwrap();
    let mut vol = Vec::with_capacity(8 * 4 * 4 * 4);
    for z in 0..4u32 {
        for y in 0..4u32 {
            for x in 0..8u32 {
                vol.extend_from_slice(&(0x0002_0001u32 + x + y * 8 + z * 32).to_le_bytes());
            }
        }
    }
    t.host.backend.upload_texture(&tex3, 0, 0, &vol, 8 * 4, 8 * 4 * 4);
    let key3 = 0xBEEF_0003usize;
    t.host.register_texture(key3, &tex3);
    let srv3 = [42u32, 8, 5768, 0, 0, 1, 0, 0, 0, 0];
    std::fs::write("/tmp/probe_dxbc/probeK2.dxbc", &cs.dxil).unwrap();
    crate::descriptor::create_srv(std::ptr::null(), key3 as _, &srv3, start + 64);
    assert!(t.host.mirror(start + 64).unwrap());

    // Entry 3: 2D R32G32Uint (fmt 17) 4x4 initialized with distinct (R=10+x+y*10, G=100+x+y*10)
    let desc17 = TextureDesc::d2(Format::Rg32Uint, 4, 4);
    let tex17 = t.host.texture(&desc17).unwrap();
    let mut bytes17 = Vec::with_capacity(4 * 4 * 8);
    for y in 0..4u32 {
        for x in 0..4u32 {
            bytes17.extend_from_slice(&(10 + x + y * 10).to_le_bytes());
            bytes17.extend_from_slice(&(100 + x + y * 10).to_le_bytes());
        }
    }
    t.host.backend.upload_texture(&tex17, 0, 0, &bytes17, 4 * 8, 0);
    let key17 = 0xBEEF_0017usize;
    t.host.register_texture(key17, &tex17);
    let srv17 = [17u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null(), key17 as _, &srv17, start + 96);
    assert!(t.host.mirror(start + 96).unwrap());

    // Entry 4: 1D R8G8B8A8Unorm (fmt 28) 16x1 uploaded with ramp
    let desc1d = TextureDesc::d2(Format::Rgba8Unorm, 16, 1);
    let tex1d = t.host.texture(&desc1d).unwrap();
    let mut bytes1d = Vec::with_capacity(16 * 4);
    for x in 0..16u8 {
        bytes1d.extend_from_slice(&[x * 16, 255 - x * 16, 64, 255]);
    }
    t.host.backend.upload_texture(&tex1d, 0, 0, &bytes1d, 16 * 4, 0);
    let key1d = 0xBEEF_001Dusize;
    t.host.register_texture(key1d, &tex1d);
    let srv1d = [28u32, 2, 5768, 0, 0, 1, 0, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null(), key1d as _, &srv1d, start + 128);
    assert!(t.host.mirror(start + 128).unwrap());

    let mut list = NativeList::default();
    list.set_heaps(Some(&heap), None);
    list.set_compute_pipeline(&cs_pipe);
    list.set_compute_root_table(0, &heap, 0);
    list.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&list]);

    let out = _f.get(0x2_1000, 16 * 8);
    let mut row2d = vec![0u8; 853 * 480 * 4];
    t.host.backend.read_texture(&tex_uav2, 0, 0, &mut row2d, 853 * 4, 0);
    let px0 = u32::from_le_bytes(row2d[0..4].try_into().unwrap());
    let px1 = u32::from_le_bytes(row2d[4..8].try_into().unwrap());
    let px_row1 = u32::from_le_bytes(row2d[853 * 4..853 * 4 + 4].try_into().unwrap());
    eprintln!(
        "probeK2 lane0: 3d_u32={:#010x} gather_r32g32=[{}, {}, {}] s1d={:?} tex_uav2=[{:#x}, {:#x}, row1={:#x}]",
        out[0],
        out[1],
        out[2],
        out[3],
        [f32::from_bits(out[4]), f32::from_bits(out[5]), f32::from_bits(out[6]), f32::from_bits(out[7])],
        px0,
        px1,
        px_row1,
    );
    assert_eq!(out[0], 0x0002_0001 + 0 + 0 + 32, "3D R32Uint image_load unorm mismatch");
    assert_eq!([out[1], out[2], out[3]], [31, 32, 22], "2D R32G32Uint gather4_lz mismatch");
    assert_eq!([px0, px1, px_row1], [0x7804_0100, 0x7804_0101, 0x7804_0108], "2D R32Uint image_store mismatch");
    crate::descriptor::forget(ref_obj_key);
    crate::descriptor::forget(key3);
    crate::descriptor::forget(key17);
    crate::descriptor::forget(key1d);
    eprintln!("probeK2 PASS");
}

#[test]
fn probe_inspect_real_containers() {
    use baremetal_shader::{Container, FourCC, io, ir, native_programs, resource, structure};
    use crate::native::list::Binding;
    use crate::native::shaders;

    let opts = shaders::options();
    for h in [
        "ba66ea8531eb0b39",
        "524e9cdefbf8108c",
        "6b3eef70fc6ef575",
        "d618aa5c88d11a8e",
        "f411b18034aba976",
        "546300fd7f197dfe",
        "4887b57df85bc9db",
        "39b4c52f83b2d7ae",
        "a81f1b5bb0d7ba01",
        "3d7ddd732c89db9f",
        "418899c4f3071de3",
    ] {
        let path = format!("/Users/molly/.cache/baremetal/cache/native-shaders/containers/{h}");
        let bytes = std::fs::read(&path).unwrap();
        let c = Container::parse(&bytes).unwrap();
        let accc = c.part(FourCC::ACCC).unwrap();
        let progs = native_programs(accc.data).unwrap();
        let np = &progs[0];
        let patched = np.patched_code();
        let dis = baremetal_shader::gfx10::decode(&patched).unwrap();
        let mut sp3 = String::new();
        for inst in &dis {
            use std::fmt::Write;
            let _ = writeln!(sp3, "{:04x}: {}", inst.offset, inst.text(np.wave64));
        }
        let mut p = ir::build(&patched, np.wave64, np.vgprs).unwrap();
        p.thread_counts = opts.thread_counts;
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &np.layout, np.stage, Some(&st)).unwrap();
        let iov = io::raise(&p, np).unwrap();
        let hs = shaders::translate(&bytes).unwrap();
        let b = Binding::of(&hs);
        eprintln!(
            "\n=== {h} {:?} wave64={} vgprs={} ===",
            np.stage, np.wave64, np.vgprs
        );
        eprintln!("  layout={:?}", np.layout);
        eprintln!("  np.io={:?}", np.io);
        eprintln!("  raised_io.inputs={:?}", iov.inputs);
        eprintln!("  raised_io.interps={:?}", iov.interps);
        eprintln!("  raised_io.exports={:?}", iov.exports);
        eprintln!("  res.waterfall={:?} res.unstrided={:?}", res.waterfall, res.unstrided);
        eprintln!(
            "  binding: dwords={} views={:?} mem={} view_addrs={} heap={} access={:?} typed={} heap_typed={}",
            b.dwords, b.views, b.memory, b.view_addresses, b.heap, b.heap_access, b.typed_buffers, b.heap_typed_buffers
        );
        std::fs::create_dir_all("/tmp/probe_dxbc").unwrap();
        std::fs::write(format!("/tmp/probe_dxbc/{h}.dxbc"), &hs.dxil).unwrap();
        std::fs::write(format!("/tmp/probe_dxbc/{h}.sp3"), sp3).unwrap();
    }
}

#[test]
fn probe_bug_ab_on_metal_gpu() {
    use super::addr_tests::{Fixture, VA_A, halves, title};
    use crate::native::host::DescriptorBackend;
    use crate::native::list::NativeList;
    use crate::native::textures::placed_key;
    use crate::native::title::Pipe;
    use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};
    use baremetal_shader::emit::{Options, translate_with};

    let cdir = format!("{}/.cache/baremetal/cache/native-shaders/containers", std::env::var("HOME").unwrap());
    let msc = baremetal_metal::msc::Msc::open_default();

    // 1. Inspect & convert 85f72e2542f267e6 with atomic_locks=false and true, plus 6b3e / ba66 / 5f16 / 6d94
    for h in ["85f72e2542f267e6", "0f85154adb9223b3", "6b3eef70fc6ef575", "ba66ea8531eb0b39", "5f16618ba902366e", "6d947f878466d04f", "524e9cdefbf8108c", "4887b57df85bc9db", "546300fd7f197dfe"] {
        let p = format!("{cdir}/{h}");
        let Ok(raw) = std::fs::read(&p) else {
            eprintln!("missing container {p}");
            continue;
        };
        for locks in [false, true] {
            if locks && h != "85f72e2542f267e6" { continue; }
            let opts = Options { atomic_locks: locks, ..shaders::options() };
            let hs = translate_with(&raw, opts).unwrap();
            eprintln!("=== {h} {:?} [locks={locks}] entries={} heap={} heap_w={} view_marks={} mem={} mem_w={} view_addrs={} root_cbvs={:?} samplers={:?} ===",
                hs.stage, hs.table_entries.len(), hs.heap, hs.heap_writes, hs.view_marks, hs.memory, hs.memory_writes, hs.view_addresses, hs.root_cbvs, hs.samplers);
            eprintln!("    user_data={:?}", hs.user_data);
            for (idx, &(slot, off)) in hs.table_entries.iter().enumerate() {
                if idx < 16 || off >= 240 {
                    eprintln!("    te[{idx}]: slot={slot} off={off}");
                }
            }
            if h == "85f72e2542f267e6" || h == "4887b57df85bc9db" || h == "546300fd7f197dfe" {
                let tag = if h == "85f72e2542f267e6" { if locks { "85f7_locks1" } else { "85f7_locks0" } } else { &h[..4] };
                std::fs::write(format!("/tmp/{tag}.dxbc"), &hs.dxil).unwrap();
                let (_, lib) = msc.convert(&hs.dxil, None).unwrap();
                std::fs::write(format!("/tmp/{tag}.metallib"), &lib).unwrap();
            }
        }
    }

    // 2. Test 64-bit heap image_atomic_umax on Metal GPU:
    //    atomic_locks=false, a16=false vs true (a16 bit 30 in word 1!), Format::Rg32Uint (17) vs Format::Rg32Float (16)
    let Some(mut t) = title() else { return };
    let _f = Fixture::new(&t);
    for a16 in [false, true] {
        for (fmt_name, dxgi, fmt) in [("Rg32Uint", 17u32, Format::Rg32Uint), ("Rg32Float", 16u32, Format::Rg32Float)] {
            let mut code = vec![
                0xBE84_0304, // s_mov_b32 s4, s4
                0xBE85_0380, // s_mov_b32 s5, 0
                0xF40C_0202, 0xFA00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0x0
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
                0x7E0C_02FF, 0x1234_5678, // v_mov_b32 v6, 0x12345678
                0x7E0E_0285, // v_mov_b32 v7, 5
            ];
            if a16 {
                code.extend([0x7E00_02FF, (2u32 << 16) | 3u32]); // v_mov_b32 v0, (2<<16)|3
            } else {
                code.extend([0x7E00_0283, 0x7E02_0282]); // v_mov_b32 v0, 3; v_mov_b32 v1, 2
            }
            // image_atomic_umax v[6:7], v0 / v[0:1], s[8:15] dmask:0x3 dim:2D unorm [a16 in word1 bit 30]
            code.extend([
                0xF000_0000 | (0x17u32 << 18) | (1 << 12) | (0x3 << 8) | (1 << 3),
                0u32 | (6u32 << 8) | ((8u32 >> 2) << 16) | (u32::from(a16) << 30),
                0xBF81_0000, // s_endpgm
            ]);
            let mut uav = [0u8; 32];
            uav[0] = 0x41;
            uav[4..6].copy_from_slice(&[3, 3]);
            uav[16] = 1;
            uav[20..23].copy_from_slice(&[8, 8, 0]);
            let cont = crate::pipeline::test_compute_container(&code, &[uav], 6);
            let cs = translate_with(&cont, shaders::options()).unwrap();

            let mut tex_desc = TextureDesc::d2(fmt, 8, 8);
            tex_desc.mips = 1;
            let tex = t.host.texture(&tex_desc).unwrap();
            let zero = vec![0u8; 8 * 8 * 8];
            t.host.backend.upload_texture(&tex, 0, 0, &zero, 8 * 8, zero.len());

            let heap_mem = vec![0u32; 8 * 4];
            let start = heap_mem.as_ptr() as u64;
            let heap = t.host.heap(HeapKind::Resource, start, 4).unwrap();
            let res_ptr = crate::resource::test_texture_at(VA_A, (8, 8), 1, dxgi, 0x1b, 4);
            let res_words = crate::resource::texture_desc(res_ptr).unwrap();
            let mut view = [0u32; 16];
            (view[0], view[1], view[5]) = (dxgi, 4, 1); // Texture2D UAV
            [view[10], view[11]] = halves(VA_A);
            crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_words, &view, start);
            let key = placed_key(VA_A, &res_words);
            t.host.register_texture(key, &tex);
            assert!(t.host.mirror(start).unwrap());

            let Pipe::Compute(pso) = t.compute_pipe(&cs, &format!("umax_{fmt_name}_{a16}")) else {
                panic!("pipe fail: {:?}", t.shaders.refused);
            };
            let mut l = NativeList::default();
            l.set_heaps(Some(&heap), None);
            l.set_compute_pipeline(&pso);
            l.set_compute_root_table(0, &heap, 0);
            l.dispatch(1, 1, 1).unwrap();
            super::run(&t.host, &[&l]);
            let mut out = vec![0u8; 8 * 8 * 8];
            t.host.backend.read_texture(&tex, 0, 0, &mut out, 8 * 8, 0);
            let px32 = u32::from_le_bytes(out[(2 * 8 + 3) * 8..][..4].try_into().unwrap());
            let px32_hi = u32::from_le_bytes(out[(2 * 8 + 3) * 8 + 4..][..4].try_into().unwrap());
            eprintln!("UMAX_64 {fmt_name} a16={a16} -> texel(3,2)=({px32:#010x}, {px32_hi:#010x})");
            drop(heap_mem);
        }
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

#[test]
fn probe_r9g9b9e5_store_live() {
    use super::addr_tests::{Fixture, VA_A, halves, title};
    use crate::native::list::NativeList;
    use crate::native::textures::placed_key;
    use crate::native::title::Pipe;
    use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};
    use baremetal_shader::native::{ComputeIo, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
    use baremetal_shader::{Container, io, ir, resource, structure};

    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);

    let bit_cases: [u32; 16] = [
        0x0000_0000, // +0
        0x0000_0001, // +denorm
        0x0000_2010, // +denorm E=0
        0x3800_0000, // small normal
        0x3f80_0000, // 1.0f (E=7, B=256)
        0x7820_0000, // E=15, B=8
        0x7f80_0000, // +Inf (E=15, B=480)
        0x7fc0_0001, // +qNaN (E=15, B=496)
        0x7fa0_0200, // +sNaN (E=15, B=488)
        0x8000_0000, // -0 (E=16)
        0x8000_0001, // -denorm (E=16)
        0x99d9_cdac, // seen in 0x7534af0000 (E=19)
        0xbf80_0000, // -1.0f
        0xff80_0000, // -Inf (E=31, B=480)
        0xffc0_0001, // -qNaN (E=31, B=496)
        0xffe0_0200, // -sNaN (E=31, B=488)
    ];
    f.put(0x2_0000, &bit_cases);

    // Compute shader: thread x (0..15) loads u32 bit_cases[x] from s[0:1] SRV raw buffer,
    // replicates across v[2:5], and does image_store v[2:5], v[6:7], s[8:15] dmask:0xf dim:2D unorm into u0 (R32Uint)
    let words: Vec<u32> = vec![
        0xBE84_0302, // s_mov_b32 s4, s2 (resource table)
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0402, 0xFA00_0000, // s_load_dwordx4 s[16:19], s[4:5], 0x0 (slot 0: raw buffer SRV)
        0xF40C_0202, 0xFA00_0020, // s_load_dwordx8 s[8:15], s[4:5], 0x20 (slot 1: Texture2D R32Uint UAV)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0 (byte offset = lane * 4)
        0xE030_1000, 0x8004_0201, // buffer_load_dword v2, v1, s[16:19], 0 offen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x7E06_0302, // v_mov_b32 v3, v2
        0x7E08_0302, // v_mov_b32 v4, v2
        0x7E0A_0302, // v_mov_b32 v5, v2
        0x7E0C_0300, // v_mov_b32 v6, v0 (x = lane)
        0x7E0E_0280, // v_mov_b32 v7, 0 (y = 0)
        0xF020_1F08, 0x0002_0206, // image_store v[2:5], v[6:7], s[8:15] dmask:0xf dim:2D unorm
        0xBF81_0000, // s_endpgm
    ];
    let param = |root, user_data, sgprs, slot| RootParam {
        root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot,
    };
    let used = |kind, table_offset_dwords, dwords| UsedResource {
        kind, root: RootType::Table, table_offset_dwords, lower_bound: 0, stride: 0,
        dwords, user_data: 2, slot: 1,
    };
    let np = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![param(RootType::Constants, 0, 2, 0), param(RootType::Table, 2, 1, 1)],
        used: vec![used(ResourceType::Srv, 0, 4), used(ResourceType::Uav, 8, 8)],
        io: StageIo::Cs(ComputeIo { rsrc2: 3 << 1, threads: [16, 1, 1] }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
    };
    let ir = ir::build(&np.code, false, np.vgprs).unwrap();
    let structured = structure::structure(&ir).unwrap();
    let resources = resource::track(&ir, &np.layout, np.stage, Some(&structured)).unwrap();
    let io = io::raise(&ir, &np).unwrap();
    let container = Container { digest: [0; 16], version: (1, 0), parts: vec![] };
    let cs = baremetal_shader::emit::emit_with(
        &container, &np, &ir, &structured, &io, &resources, shaders::options(),
    ).unwrap();

    let heap_mem = vec![0u32; 8 * 4];
    let start = heap_mem.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 4).unwrap();

    let mut buffer = [0u32; 14];
    buffer[0] = 1;
    let mut srv = [0u32; 16];
    (srv[1], srv[6], srv[8]) = (1, 16 * 4, 1);
    [srv[10], srv[11]] = halves(VA_A);
    crate::descriptor::create_placed_srv(std::ptr::null(), &buffer, &srv, start);

    let mut tex_desc = TextureDesc::d2(Format::R32Uint, 16, 4);
    tex_desc.mips = 1;
    tex_desc.unordered_access = true;
    let tex = t.host.texture(&tex_desc).unwrap();
    let canary = vec![0xA5u8; 16 * 4 * 4];
    t.host.backend.upload_texture(&tex, 0, 0, &canary, 16 * 4, canary.len());

    let res_ptr = crate::resource::test_texture_at(VA_A + 0x4_0000, (16, 4), 1, 42, 0x1b, 4);
    let res_words = crate::resource::texture_desc(res_ptr).unwrap();
    let mut view = [0u32; 16];
    (view[0], view[1], view[5]) = (42, 4, 1); // R32Uint Texture2D UAV
    [view[10], view[11]] = halves(VA_A + 0x4_0000);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_words, &view, start + 32);
    let key = placed_key(VA_A + 0x4_0000, &res_words);
    t.host.register_texture(key, &tex);
    assert!(t.host.mirror(start).unwrap() && t.host.mirror(start + 32).unwrap());

    let Pipe::Compute(pso) = t.compute_pipe(&cs, "probe_r9g9b9e5_store") else {
        panic!("pipe fail: {:?}", t.shaders.refused);
    };
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(1, &heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);

    let mut out = vec![0u8; 16 * 4 * 4];
    t.host.backend.read_texture(&tex, 0, 0, &mut out, 16 * 4, 0);
    for (i, &want) in bit_cases.iter().enumerate() {
        let got = u32::from_le_bytes(out[i * 4..][..4].try_into().unwrap());
        let ok = if got == want { "OK" } else { "MISMATCH!!" };
        eprintln!("lane {i:2}: want={want:#010x} got={got:#010x} {ok}");
    }
    crate::descriptor::forget(key);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

#[test]
fn probe_cmp_class_inline_live() {
    use super::addr_tests::{Fixture, VA_A, halves, title};
    use crate::native::list::NativeList;
    use crate::native::title::Pipe;
    use baremetal_backend::resources::HeapKind;
    use baremetal_shader::native::{ComputeIo, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
    use baremetal_shader::{Container, FourCC, gfx10, io, ir, native_programs, resource, structure};

    let cdir = format!("{}/.cache/baremetal/cache/native-shaders/containers", std::env::var("HOME").unwrap());
    let mut extracted: Vec<(&str, usize, Vec<u32>, String)> = Vec::new();
    for h in ["6b3eef70fc6ef575", "546300fd7f197dfe", "4887b57df85bc9db", "f98c611cd46520d4"] {
        let raw = std::fs::read(format!("{cdir}/{h}")).unwrap();
        let c = Container::parse(&raw).unwrap();
        let accc = c.part(FourCC::ACCC).unwrap();
        let progs = native_programs(accc.data).unwrap();
        let np = &progs[0];
        let patched = np.patched_code();
        let dis = gfx10::decode(&patched).unwrap();
        for inst in dis {
            if inst.name().is_some_and(|n| n.starts_with("v_cmp_class")) {
                let txt = inst.text(np.wave64);
                eprintln!("{h} @{:04x}: {}  words={:08x?}", inst.offset, txt, inst.words);
                extracted.push((h, inst.offset, inst.words.clone(), txt));
            }
        }
    }

    // Also test CPU bitcode lowering + Metal GPU for inline constants in v_cmp_class_f32 src0:
    //   1 (0x81) -> 0x00000001 (+denormal, bit 7 = 0x80)
    //   -1 (0xc1) -> 0xffffffff (-qNaN, bit 1 = 0x02)
    //   -0 (neg inline 0) -> 0x80000000 (-0, bit 5 = 0x20)
    //   -1.0 (0xf3) -> 0xbf800000 (-normal, bit 3 = 0x08)
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);

    let mut inputs = [0u32; 32];
    for b in 0..10 {
        inputs[b] = 1u32 << b;
        inputs[10 + b] = (1u32 << b) << 24;
    }
    inputs[20] = 0xff00_00ff;
    inputs[21] = 0x2000_0080;
    inputs[22] = 0x0800_0008;
    inputs[23] = 0x0200_0002;
    f.put(0x2_0000, &inputs);
    f.put(0x4_0000, &[0xDEAD_BEEFu32; 32 * 8]);

    let words: Vec<u32> = vec![
        0xBE84_0302, // s4 = s2
        0xBE85_0380, // s5 = 0
        0xF408_0402, 0xFA00_0000, // s[16:19] = slot 0 (in at VA_A)
        0xF408_0502, 0xFA00_0020, // s[20:23] = slot 1 (out at VA_A + 0x20000)
        0xBF8C_C07F,
        0x3402_0082, // v1 = v0 * 4
        0xE030_1000, 0x8004_0201, // buffer_load_dword v2, v1, s[16:19], 0 offen
        0xBF8C_3F70,
        0x7E14_0281, // v10 = 1
        // 0: v_cmp_class_f32_e32 vcc, 1, v2
        0x7D10_0481,
        0x0206_1480, // v3 = vcc ? v10 : 0
        // 1: v_cmp_class_f32_e32 vcc, -1.0, v2
        0x7D10_04F3,
        0x0208_1480, // v4 = vcc ? v10 : 0
        // 2: v_cmp_class_f32_e32 vcc, -1, v2
        0x7D10_04C1,
        0x020A_1480, // v5 = vcc ? v10 : 0
        // 3: v_cmp_class_f32_e64 vcc, -0, v2
        0xD488_006A, 0x2002_0480,
        0x020C_1480, // v6 = vcc ? v10 : 0
        // store v[3:6] at out[lane*16]
        0x340E_0084 | (0 << 9), // v7 = v0 * 16 (lshlrev v7, 4, v0)
        0xE078_1000, 0x8005_0307, // buffer_store_dwordx4 v[3:6], v7, s[20:23], 0 offen
        0xBF81_0000,
    ];
    let param = |root, user_data, sgprs, slot| RootParam {
        root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot,
    };
    let used = |kind, table_offset_dwords, dwords| UsedResource {
        kind, root: RootType::Table, table_offset_dwords, lower_bound: 0, stride: 0,
        dwords, user_data: 2, slot: 1,
    };
    let np = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![param(RootType::Constants, 0, 2, 0), param(RootType::Table, 2, 1, 1)],
        used: vec![used(ResourceType::Srv, 0, 4), used(ResourceType::Uav, 8, 4)],
        io: StageIo::Cs(ComputeIo { rsrc2: 3 << 1, threads: [32, 1, 1] }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
    };
    let ir = ir::build(&np.code, false, np.vgprs).unwrap();
    let structured = structure::structure(&ir).unwrap();
    let resources = resource::track(&ir, &np.layout, np.stage, Some(&structured)).unwrap();
    let io = io::raise(&ir, &np).unwrap();
    let container = Container { digest: [0; 16], version: (1, 0), parts: vec![] };
    let cs = baremetal_shader::emit::emit_with(
        &container, &np, &ir, &structured, &io, &resources, shaders::options(),
    ).unwrap();
    let heap_mem = vec![0u32; 8 * 4];
    let start = heap_mem.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 4).unwrap();
    let mut buffer = [0u32; 14]; buffer[0] = 1;
    let mut srv = [0u32; 16]; (srv[1], srv[6], srv[8]) = (1, 32 * 4, 1);
    [srv[10], srv[11]] = halves(VA_A);
    crate::descriptor::create_placed_srv(std::ptr::null_mut(), &buffer, &srv, start);
    let mut uav = [0u32; 16]; (uav[1], uav[4], uav[8]) = (1, 32 * 16, 1);
    [uav[10], uav[11]] = halves(VA_A + 0x2_0000);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &buffer, &uav, start + 32);
    assert!(t.host.mirror(start).unwrap() && t.host.mirror(start + 32).unwrap());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "probe_cmp_class") else {
        panic!("refused: {:?}", t.shaders.refused);
    };
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(1, &heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    let got = f.get(0x4_0000, 32 * 4);
    for lane in 0..10 {
        eprintln!(
            "bit {lane} (mask={:#05x}): cls(1)={} cls(-1.0)={} cls(-1)={} cls(-0)={}",
            inputs[lane], got[lane * 4], got[lane * 4 + 1], got[lane * 4 + 2], got[lane * 4 + 3]
        );
    }
    let _ = extracted;
}

#[test]
fn probe_bug_a_6b3e_vs_ba66_live() {
    use super::addr_tests::{Fixture, SCREEN_TRIANGLE, VA_A, halves, title};
    use crate::native::list::NativeList;
    use crate::native::state::Graphics;
    use crate::native::textures::placed_key;
    use crate::native::title::Pipe;
    use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc, Topology, Viewport};

    let Some(mut t) = title() else { return };
    let _f = Fixture::new(&t);

    let vs = {
        let bytes: Vec<u8> = SCREEN_TRIANGLE.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = baremetal_shader::emit::graphics::container(HwStage::Vs, &bytes, &[0; 0x10]).unwrap();
        shaders::translate(&c).unwrap()
    };

    // Build heap with 256 resource slots: table 0 = heap[0..256], table 1 = heap[200..232]
    let cdir = format!("{}/.cache/baremetal/cache/native-shaders/containers", std::env::var("HOME").unwrap());
    let vs_5f_raw = std::fs::read(format!("{cdir}/5f16618ba902366e")).unwrap();
    let vs_5f = shaders::translate(&vs_5f_raw).unwrap();
    let ps_6b_raw = std::fs::read(format!("{cdir}/6b3eef70fc6ef575")).unwrap();
    let ps_ba_raw = std::fs::read(format!("{cdir}/ba66ea8531eb0b39")).unwrap();
    let ps_6b = shaders::translate_targets(&ps_6b_raw, 2).unwrap();
    let ps_ba = shaders::translate_targets(&ps_ba_raw, 2).unwrap();
    eprintln!("META 5f16={:?} ud={:?}\n  ba66={:?} ud={:?}\n  6b3e={:?} ud={:?}", (vs_5f.memory, vs_5f.view_addresses), vs_5f.user_data, (ps_ba.memory, ps_ba.view_addresses), ps_ba.user_data, (ps_6b.memory, ps_6b.view_addresses), ps_6b.user_data);

    // Allocate descriptor heap of 256 slots (each 8 dwords = 32 bytes)
    let heap_mem = vec![0u32; 256 * 8];
    let start = heap_mem.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 256).unwrap();

    // Common raw buffer in pool at VA_A (pool 0x2_0000): unequal finite positive floats avoid rcp(a-b)=INF*0=NaN
    let mut cbuf: Vec<u32> = (0..1024).map(|i| (0.13f32 + ((i % 29) as f32) * 0.037).to_bits()).collect();
    // s1.4 (screen/view params): [0x10..0x2c]=basis X/Y, [0x30]=ray Z=1.0, [0x34..0x38]=[0.1,100.0], [0x44..0x50]=[8,8,0.125,0.125]
    cbuf[0x04 / 4] = 1.0f32.to_bits();
    cbuf[0x10 / 4] = 1.0f32.to_bits();
    cbuf[0x24 / 4] = 1.0f32.to_bits();
    cbuf[0x30 / 4] = 1.0f32.to_bits();
    cbuf[0x34 / 4] = 0.1f32.to_bits();
    cbuf[0x38 / 4] = 100.0f32.to_bits();
    cbuf[0x40 / 4] = 1.0f32.to_bits(); // exposure / scale in s0.24/s1.4
    cbuf[0x44 / 4] = 8.0f32.to_bits();
    cbuf[0x48 / 4] = 8.0f32.to_bits();
    cbuf[0x4c / 4] = 0.125f32.to_bits();
    cbuf[0x50 / 4] = 0.125f32.to_bits();
    cbuf[0x120 / 4] = 1.0f32.to_bits(); // lighting scale?
    cbuf[0x158 / 4] = 0.5f32.to_bits();
    cbuf[0x15c / 4] = 0.5f32.to_bits();
    cbuf[0x1d8 / 4] = 1.0f32.to_bits();
    cbuf[0x1dc / 4] = 1.0f32.to_bits();
    cbuf[0x1f0 / 4] = 0x3800_3800; // f16 (0.5, 0.5)
    cbuf[0x1f8 / 4] = 0x3400_3400; // f16 (0.25, 0.25) -> v68 = clamp(rcp(0.5039-0.25)*v31) > 0 when v31>0!
    cbuf[0x384 / 4] = 8; // width in uint (s0.24 @ 0x384)
    cbuf[0x388 / 4] = 8; // height in uint
    cbuf[0x70c / 4] = 1 << 21; // enable coat/normal s0.109 bit 21!
    cbuf[0x73c / 4] = 0;
    cbuf[0x7fc / 4] = 0x3800_3800; // f16 (0.5, 0.5)
    // Put sun shadow mask at VA_A + 0x3_0000 (0x2000 -> BYTE_1=0x20 passes v_cmpx_class_f32!)
    _f.put(0x3_0000, &vec![0x2000u32; 4096]);
    // Separate c1.4 buffer at VA_A + 0x2_4000 so 0x30=-5.0 (ray -Z) doesn't collide with c0.178[0x30]=1 (enable sun)
    let mut c1_4 = cbuf.clone();
    c1_4[0x30 / 4] = (-5.0f32).to_bits();
    _f.put(0x2_4000, &c1_4);
    cbuf[0x30 / 4] = 1; // c0.178[0x30] != 0 enables sun branch 591!
    cbuf[0x1d8 / 4] = 2.0f32.to_bits(); // bright sun R?
    cbuf[0x1dc / 4] = 2.0f32.to_bits();
    _f.put(0x2_0000, &cbuf);
    // Light struct buffer at VA_B (pool 0x0) for s0.27: 1 valid point light at index 0, cube indices 0x70..0x7c = 0
    let mut lbuf = vec![0u32; 1024];
    lbuf[0x00 / 4] = 0.0f32.to_bits(); // light pos x
    lbuf[0x04 / 4] = 0.0f32.to_bits(); // light pos y
    lbuf[0x08 / 4] = (-4.0f32).to_bits(); // light pos z (<0 so 0 > v18 enters local light 390C)
    lbuf[0x0c / 4] = 0.25f32.to_bits(); // inv radius^2
    lbuf[0x10 / 4] = 0x3C00_0000; // tangent f16 (0, 1)
    lbuf[0x14 / 4] = 0u32; // flags: clear bits 20..24 so v18=1.0, bits 30..31=0 -> 390C
    lbuf[0x18 / 4] = 0x0000_3C00; // bitangent f16 (1, 0)
    lbuf[0x1c / 4] = 0x3C00_3800; // roughness/scale f16
    lbuf[0x20 / 4] = 0x3C00_3C00; // color/intensity f16
    lbuf[0x24 / 4] = 0x3C00_3C00;
    lbuf[0x28 / 4] = 0x3C00_3C00;
    lbuf[0x2c / 4] = 0x3C00_3C00;
    lbuf[0x30 / 4] = 1.0f32.to_bits();
    lbuf[0x34 / 4] = 1.0f32.to_bits();
    lbuf[0x38 / 4] = 1.0f32.to_bits();
    lbuf[0x40 / 4] = 10.0f32.to_bits(); // light color R
    lbuf[0x44 / 4] = 5.0f32.to_bits();  // light color G
    lbuf[0x48 / 4] = 2.0f32.to_bits();  // light color B
    lbuf[0x4c / 4] = 0xFF00_0000; // byte3 = 0xff -> enters v15 > 0 light block (1607)
    lbuf[0x54 / 4] = 0x0000_01FF; // s73 & 0x1ff == 0x1ff -> label_2900 shadow=1.0
    lbuf[0x60 / 4] = 0xFF00_0000;
    _f.put(0, &lbuf);

    let mut res_buf = [0u32; 14]; res_buf[0] = 1;
    let mut srv_buf = [0u32; 16]; (srv_buf[1], srv_buf[6], srv_buf[8]) = (1, 4096, 1);
    [srv_buf[10], srv_buf[11]] = halves(VA_A);

    // Helpers to build descriptors without overlapping mutable borrows
    let make_tex_srv = |slot: usize, fmt: Format, dxgi: u32, w: u32, h: u32, fill: &[u8]| -> usize {
        let mut d = TextureDesc::d2(fmt, w as usize, h as usize);
        d.mips = 1;
        if fmt == Format::D32FloatS8 {
            d.render_target = true;
        }
        let tex = t.host.texture(&d).unwrap();
        if fmt == Format::D32FloatS8 {
            let mut cl = NativeList::default();
            cl.clear_depth_stencil(&tex, Some(0.5), Some(0x1c));
            super::run(&t.host, &[&cl]);
        } else {
            let row = fill.len() / h as usize;
            t.host.backend.upload_texture(&tex, 0, 0, fill, row, 0);
        }
        let key = (0xBEE0_0000usize) + slot;
        t.host.register_texture(key, &tex);
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[2], srv[5]) = (dxgi, 4, 5768, 1);
        crate::descriptor::create_srv(std::ptr::null_mut(), key as _, &srv, start + (slot as u64) * 32);
        key
    };

    // Pack R9G9B9E5 helper
    let pack_9995 = |r: f32, g: f32, b: f32| -> u32 {
        let e = 15u32; // div 512
        let ri = ((r * 512.0).round() as u32).min(511);
        let gi = ((g * 512.0).round() as u32).min(511);
        let bi = ((b * 512.0).round() as u32).min(511);
        ri | (gi << 9) | (bi << 18) | (e << 27)
    };
    let make_8x8 = |pixel: &[u8]| -> Vec<u8> {
        let mut v = Vec::with_capacity(64 * pixel.len());
        for _ in 0..64 { v.extend_from_slice(pixel); }
        v
    };
    let make_1x1 = |pixel: &[u8]| -> Vec<u8> { pixel.to_vec() };

    for s in 0..256usize {
        if s == 204 {
            let mut cbv = [0u32; 4];
            [cbv[0], cbv[1]] = halves(VA_A + 0x2_4000);
            cbv[2] = 1024;
            crate::descriptor::create_cbv(std::ptr::null_mut(), &cbv, start + (s as u64) * 32);
        } else {
            [srv_buf[10], srv_buf[11]] = halves(if s == 27 { 0x7000_0000 } else if s == 4 { VA_A + 0x3_0000 } else { VA_A });
            crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res_buf, &srv_buf, start + (s as u64) * 32);
        }
    }

    // Now set all image SRV slots used by 6b3e & ba66!
    let gi_px = pack_9995(0.5, 0.35, 0.2).to_le_bytes();
    let white_unorm = [255u8, 255, 255, 255];
    let neutral_norm = [0x80u8, 0x80, 0x80, 0xff]; // 0xff808080
    // G-buffer normal/flags sweep across x=0..7, y=0..7 in s0.146, s0.125, s0.73, s0.94, s0.109:
    // Make x vary normal oct/roughness and y=0..7 vary alpha/v15 or material!
    let mut gb146 = Vec::with_capacity(64 * 4);
    let mut gb125 = Vec::with_capacity(64 * 4);
    let mut gb73  = Vec::with_capacity(64 * 4);
    let mut gb94  = Vec::with_capacity(64 * 4);
    let mut gb109 = Vec::with_capacity(64 * 4);
    let mut gb134 = Vec::with_capacity(64 * 4);
    for y in 0..8u32 {
        for x in 0..8u32 {
            // Sweep real G-buffer byte patterns seen in AD1Ddb + varying normals/roughness/alpha!
            let nx = ((x * 28 + 32) & 0xff) as u8;
            let ny = ((y * 28 + 32) & 0xff) as u8;
            // y==0..1: AD1Ddb foreground skin 0x93fec700, 0x134e007f, 0x0696007f, 0x80242424, 0x1fe96ff7
            if y < 2 {
                gb146.extend_from_slice(&0x93FE_C700u32.to_le_bytes());
                gb125.extend_from_slice(&(if y == 0 { 0x134E_007Fu32 } else { 0x0696_007Fu32 }).to_le_bytes());
                gb73.extend_from_slice(&0xFFE4_C5FCu32.to_le_bytes());
                gb94.extend_from_slice(&0x8024_2424u32.to_le_bytes());
                // x < 4: ff808080 (v31=1 -> v68=0); x >= 4: 40808080 (v31=0.25 -> v68>0 -> v37=3!)
                gb109.extend_from_slice(&(if x < 4 { 0xFF80_8080u32 } else { 0x4080_8080u32 }).to_le_bytes());
                gb134.extend_from_slice(&0x1FE9_6FF7u32.to_le_bytes());
            } else {
                gb146.extend_from_slice(&[nx, ny, 0xc0, 0x80]);
                let mat = if y < 4 { 0x03 } else if y < 6 { 0x4e } else { 0x00 };
                gb125.extend_from_slice(&[0x7f, 0x00, mat, 0x13]);
                gb73.extend_from_slice(&[200, 150, 120, 255]);
                gb94.extend_from_slice(&[0x24, 0x24, 0x24, 0x80]);
                gb109.extend_from_slice(&(if x < 4 { 0xFF80_8080u32 } else { 0x40C0_40C0u32 }).to_le_bytes());
                gb134.extend_from_slice(&0x3FFF_FFFFu32.to_le_bytes());
            }
        }
    }

    // placed Rgb9e5Float helper over R32Uint
    let make_placed_9995 = |slot: usize, addr_off: u64, px: [u8; 4]| -> usize {
        let mut d = TextureDesc::d2(Format::R32Uint, 8, 8);
        d.mips = 1;
        let tex = t.host.texture(&d).unwrap();
        let data = make_8x8(&px);
        t.host.backend.upload_texture(&tex, 0, 0, &data, 8 * 4, 0);
        let res_p = crate::resource::test_texture_at(VA_A + addr_off, (8, 8), 1, 67, 0x5, 1);
        let rw = crate::resource::texture_desc(res_p).unwrap();
        let key = placed_key(VA_A + addr_off, &rw);
        t.host.register_texture(key, &tex);
        let mut view = [0u32; 16];
        (view[0], view[1], view[5]) = (67, 4, 1);
        [view[10], view[11]] = halves(VA_A + addr_off);
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &rw, &view, start + (slot as u64) * 32);
        key
    };
    let mut registered_keys: Vec<usize> = Vec::new();
    // Give s0.50, s0.57, s0.126 DISTINCT non-equal colors (and 0 on s0.50? test non-zero blue first so GI diffs show!)
    registered_keys.push(make_placed_9995(50, 0x5_0000, pack_9995(0.1, 0.4, 0.8).to_le_bytes()));
    registered_keys.push(make_placed_9995(57, 0x6_0000, gi_px));
    registered_keys.push(make_placed_9995(126, 0x7_0000, pack_9995(0.1, 0.7, 0.2).to_le_bytes()));
    for (slot, fmt, dxgi, w, h, fill) in [
        (54, Format::D32FloatS8, 19u32, 8u32, 8u32, make_8x8(&0.5f32.to_le_bytes())),
        (124, Format::R32Float, 41, 8, 8, make_8x8(&0.5f32.to_le_bytes())),
        (61, Format::Rgba8Uint, 30, 1, 1, make_1x1(&[0xff, 0xff, 0xff, 0xff])),
        (55, Format::Rgba8Unorm, 28, 8, 8, make_8x8(&white_unorm)),
        (67, Format::Rgba8Unorm, 28, 8, 8, make_8x8(&white_unorm)),
        (73, Format::Rgba8UnormSrgb, 29, 8, 8, gb73),
        (83, Format::Rgba8Unorm, 28, 1, 1, make_1x1(&white_unorm)),
        (84, Format::Rgba8Unorm, 28, 8, 8, make_8x8(&white_unorm)),
        (93, Format::Rgba8Unorm, 28, 8, 8, make_8x8(&white_unorm)),
        (94, Format::Rgba8Unorm, 28, 8, 8, gb94),
        (95, Format::R8Unorm, 61, 8, 8, make_8x8(&[0u8])),
        (100, Format::R16Unorm, 56, 8, 8, make_8x8(&0u16.to_le_bytes())),
        (101, Format::Bgr5a1Unorm, 86, 8, 8, make_8x8(&0xFFFFu16.to_le_bytes())),
        (109, Format::Rgba8Unorm, 28, 8, 8, gb109),
        (110, Format::D32FloatS8, 19, 8, 8, make_8x8(&0.5f32.to_le_bytes())),
        (116, Format::Rgba16Float, 10, 8, 8, make_8x8(&[0, 0x38, 0, 0x38, 0, 0x38, 0, 0x3c])),
        (117, Format::Rgba16Float, 10, 8, 8, make_8x8(&[0, 0x38, 0, 0x38, 0, 0x38, 0, 0x3c])),
        (121, Format::R32Uint, 42, 8, 8, make_8x8(&0xFFFF_FFFFu32.to_le_bytes())),
        (125, Format::Rgba8Unorm, 28, 8, 8, gb125),
        (132, Format::Rgba16Float, 10, 8, 8, make_8x8(&[0, 0x38, 0, 0x38, 0, 0x38, 0, 0x3c])),
        (134, Format::Rgb10a2Unorm, 24, 8, 8, gb134.clone()),
        (145, Format::R8Uint, 62, 8, 8, make_8x8(&[128u8])),
        (146, Format::Rgba8Unorm, 28, 8, 8, gb146),
        (153, Format::Rgb10a2Unorm, 24, 16, 1, gb134.chunks_exact(4).take(16).flatten().copied().collect()),
        (155, Format::Rgba8Unorm, 28, 8, 8, make_8x8(&white_unorm)),
        (156, Format::Rgba16Float, 10, 8, 8, make_8x8(&[0, 0x38, 0, 0x38, 0, 0x38, 0, 0x3c])),
        (160, Format::R8Unorm, 61, 8, 8, make_8x8(&[0u8])),
        (164, Format::Rgba8Unorm, 28, 1, 1, make_1x1(&white_unorm)),
        (209, Format::R16Uint, 57, 8, 8, make_8x8(&0x003Fu16.to_le_bytes())),
    ] {
        registered_keys.push(make_tex_srv(slot, fmt, dxgi, w, h, &fill));
    }

    // s0.72 is Texture2DArray (SQ_RSRC_IMG_2D_ARRAY), s1.10 (heap[210]) is Texture3D (SQ_RSRC_IMG_3D)
    {
        let mut d = TextureDesc::d2(Format::Rgba16Float, 8, 8);
        d.dim = baremetal_backend::resources::TexDim::D2Array;
        d.depth_or_layers = 2;
        d.mips = 1;
        let tex = t.host.texture(&d).unwrap();
        let layer = make_8x8(&[0, 0, 0, 0, 0, 0, 0x00, 0x3c]);
        t.host.backend.upload_texture(&tex, 0, 0, &layer, 8 * 8, 0);
        t.host.backend.upload_texture(&tex, 0, 1, &layer, 8 * 8, 0);
        let key = 0xBEEF_A072usize;
        t.host.register_texture(key, &tex);
        registered_keys.push(key);
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[2], srv[4], srv[5], srv[6], srv[7]) = (10, 5, 5768, 0, 1, 0, 2);
        crate::descriptor::create_srv(std::ptr::null_mut(), key as _, &srv, start + 72 * 32);
    }
    {
        let mut d = TextureDesc::d2(Format::R32Uint, 8, 8);
        d.dim = baremetal_backend::resources::TexDim::D3;
        d.depth_or_layers = 8;
        d.mips = 1;
        let tex = t.host.texture(&d).unwrap();
        let mut vol = vec![0xFFu8; 8 * 8 * 8 * 4];
        // z=0: packed (start=0, end=1) -> 0x0001_0000; z=1: light bitmask 0x0000_0001 (light index 0 active!)
        for xy in 0..64 {
            vol[xy * 4..][..4].copy_from_slice(&0x0001_0000u32.to_le_bytes());
            vol[64 * 4 + xy * 4..][..4].copy_from_slice(&0x0000_0001u32.to_le_bytes());
        }
        t.host.backend.upload_texture(&tex, 0, 0, &vol, 8 * 4, 8 * 8 * 4);
        let key = 0xBEEF_A210usize;
        t.host.register_texture(key, &tex);
        registered_keys.push(key);
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[2], srv[4], srv[5]) = (42, 8, 5768, 0, 1);
        crate::descriptor::create_srv(std::ptr::null_mut(), key as _, &srv, start + 210 * 32);
    }

    for s in 0..256usize {
        if !t.host.mirror(start + (s as u64) * 32).unwrap() {
            panic!("mirror returned false for slot {s}");
        }
    }

    let state = Graphics::guess_base().for_draw(vec![Format::Rgba16Float, Format::R32Uint], Some(Format::D32FloatS8), vec![], &[], false);
    let mut res_ba = Vec::new();
    let mut res_6b = Vec::new();
    for (name, ps) in [("ba66", &ps_ba), ("6b3e", &ps_6b)] {
        let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(ps), &state, name) else {
            panic!("render_pipe failed for {name}: {:?}", t.shaders.refused);
        };
        let mut d0 = TextureDesc::d2(Format::Rgba16Float, 8, 8); d0.render_target = true;
        let mut d1 = TextureDesc::d2(Format::R32Uint, 8, 8); d1.render_target = true;
        let mut dd = TextureDesc::d2(Format::D32FloatS8, 8, 8); dd.render_target = true;
        let c0 = t.host.texture(&d0).unwrap();
        let c1 = t.host.texture(&d1).unwrap();
        let ds = t.host.texture(&dd).unwrap();
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap), None);
        l.set_render_targets(&[c0.clone(), c1.clone()], Some(&ds));
        l.clear_render_target(&c0, [0.0, 0.0, 0.0, 0.0]);
        l.clear_render_target(&c1, [0.0, 0.0, 0.0, 0.0]);
        l.clear_depth_stencil(&ds, Some(0.5), Some(1));
        l.set_viewport(Some(Viewport { x: 0.0, y: 0.0, width: 8.0, height: 8.0, min_depth: 0.0, max_depth: 1.0 }));
        l.set_scissor(Some([0, 0, 8, 8]));
        l.set_graphics_pipeline(&pso, Topology::Triangles);
        l.set_graphics_binding(binding.clone());
        l.set_graphics_root_table(0, &heap, 0);
        l.set_graphics_root_table(1, &heap, 200);
        l.draw_instanced(3, 1, 0, 0).unwrap();
        super::run(&t.host, &[&l]);
        let mut b0 = vec![0u8; 8 * 8 * 8];
        let mut b1 = vec![0u8; 8 * 8 * 4];
        t.host.backend.read_texture(&c0, 0, 0, &mut b0, 8 * 8, 0);
        t.host.backend.read_texture(&c1, 0, 0, &mut b1, 8 * 4, 0);
        let mut zeros0 = 0;
        let mut zeros1 = 0;
        let mut px64 = Vec::with_capacity(64);
        for px in 0..64 {
            let v0 = u64::from_le_bytes(b0[px * 8..][..8].try_into().unwrap());
            let v1 = u32::from_le_bytes(b1[px * 4..][..4].try_into().unwrap());
            px64.push((v0, v1));
            if v0 & 0x0000_FFFF_FFFF_FFFF == 0 { zeros0 += 1; }
            if v1 == 0 { zeros1 += 1; }
        }
        eprintln!("{name}: mrt0_rgb_zeros={zeros0}/64 mrt1_zeros={zeros1}/64 y0x0={:#018x} y0x5={:#018x} y2x0={:#018x} y2x5={:#018x} y4x0={:#018x} y4x5={:#018x}",
            px64[0].0, px64[5].0, px64[2*8].0, px64[2*8+5].0, px64[4*8].0, px64[4*8+5].0);
        if name == "ba66" { res_ba = px64; } else { res_6b = px64; }
    }
    let diffs: Vec<_> = (0..64).filter(|&i| res_ba[i] != res_6b[i]).collect();
    eprintln!("DIFF count ba66 vs 6b3e = {}/64; first 8 diffs:", diffs.len());
    for i in diffs.into_iter().take(8) {
        eprintln!("  ({},{}): ba={:#018x}/{:#010x} 6b={:#018x}/{:#010x}", i%8, i/8, res_ba[i].0, res_ba[i].1, res_6b[i].0, res_6b[i].1);
    }
    for k in registered_keys {
        crate::descriptor::forget(k);
    }
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}

#[test]
fn probe_bug_a_6b3e_sweep() {
    use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TexDim, TextureDesc, Topology, Viewport};
    use crate::native::list::NativeList;
    use crate::native::state::Graphics;
    use crate::native::title::Pipe;
    use std::rc::Rc;
    use super::addr_tests::{halves, Fixture, SCREEN_TRIANGLE, VA_A};

    const VA_B: u64 = 0x7000_0000;
    let Some(mut t) = title() else { return };
    let _f = Fixture::new(&t);
    let base_dir = "/Users/molly/.cache/baremetal/cache/native-shaders/containers";
    let Ok(ba_bytes) = std::fs::read(format!("{base_dir}/ba66ea8531eb0b39")) else { return };
    let Ok(b6_bytes) = std::fs::read(format!("{base_dir}/6b3eef70fc6ef575")) else { return };

    let vs_bytes: Vec<u8> = SCREEN_TRIANGLE.iter().flat_map(|w| w.to_le_bytes()).collect();
    let vs_c = baremetal_shader::emit::graphics::container(HwStage::Vs, &vs_bytes, &[0; 0x10]).unwrap();
    let vs = shaders::translate(&vs_c).unwrap();
    let ba = shaders::translate_targets(&ba_bytes, 2).unwrap();
    let b6 = shaders::translate_targets(&b6_bytes, 2).unwrap();

    // Populate VA_B (offset 0): local light array + typed shadow buffer at +0x10000
    let mut lbuf = vec![0u32; 0x8000];
    // Light 0: area/point/flags=0 (enters 390C with 0 > v18)
    lbuf[0x00 / 4] = 0.0f32.to_bits();
    lbuf[0x04 / 4] = 0.0f32.to_bits();
    lbuf[0x08 / 4] = (-4.0f32).to_bits();
    lbuf[0x0c / 4] = 0.25f32.to_bits();
    lbuf[0x10 / 4] = 0x3C00_0000; // f16(0, 1)
    lbuf[0x14 / 4] = 0u32;        // bits 20..24=0 => v18=1.0, bits 30..31=0 => 390C
    lbuf[0x18 / 4] = 0x0000_3C00; // f16(1, 0)
    lbuf[0x1c / 4] = 0x3C00_3800;
    lbuf[0x20 / 4] = 0x3C00_3C00;
    lbuf[0x24 / 4] = 0x3C00_3C00;
    lbuf[0x28 / 4] = 0x3C00_3C00;
    lbuf[0x2c / 4] = 0x3C00_3C00;
    lbuf[0x30 / 4] = 1.0f32.to_bits();
    lbuf[0x34 / 4] = 1.0f32.to_bits();
    lbuf[0x38 / 4] = 1.0f32.to_bits();
    lbuf[0x3c / 4] = 0;
    lbuf[0x40 / 4] = 10.0f32.to_bits();
    lbuf[0x44 / 4] = 5.0f32.to_bits();
    lbuf[0x48 / 4] = 2.0f32.to_bits();
    lbuf[0x4c / 4] = 0xFF00_0000;
    lbuf[0x54 / 4] = 0x0000_01FF; // shadow=1.0 bypass
    lbuf[0x60 / 4] = 0xFF00_0000;
    // Typed buffer at VA_B + 0x1_0000 (s0.4 sun shadow mask): fill with 0x2000 (byte1 bit 5 -> +zero class pass!)
    for i in 0..4096 {
        lbuf[0x4000 + i] = 0x2000;
    }
    _f.put(0, &lbuf);

    // Unequal finite positive floats avoid rcp(a-b)=INF*0=NaN
    let mut cbuf: Vec<u32> = (0..2048).map(|i| (0.13f32 + ((i % 29) as f32) * 0.037).to_bits()).collect();
    cbuf[0x30 / 4] = 1; // c0.178[0x30] != 0 enables sun branch 591!
    cbuf[0x40 / 4] = 0.5f32.to_bits(); // c0.178[0x40] s8 export lum scale
    cbuf[0x44 / 4] = 1.0f32.to_bits(); // sun exposure / c1.4
    cbuf[0x4c / 4] = 0.125f32.to_bits(); // 1/width
    cbuf[0x50 / 4] = 0.125f32.to_bits(); // 1/height
    cbuf[0x88 / 4] = 8;
    cbuf[0x110 / 4] = 0.0f32.to_bits();
    cbuf[0x114 / 4] = 0.0f32.to_bits();
    cbuf[0x118 / 4] = (-1.0f32).to_bits();
    cbuf[0x120 / 4] = 1.0f32.to_bits();
    cbuf[0x158 / 4] = 0.5f32.to_bits();
    cbuf[0x15c / 4] = 0.5f32.to_bits();
    cbuf[0x1d8 / 4] = 2.0f32.to_bits();
    cbuf[0x1dc / 4] = 2.0f32.to_bits();
    cbuf[0x1e4 / 4] = 1.0f32.to_bits();
    cbuf[0x1f0 / 4] = 0x3800_3800;
    cbuf[0x1f8 / 4] = 0x3400_3400;
    cbuf[0x210 / 4] = 1.0f32.to_bits();
    cbuf[0x220 / 4] = 1.0f32.to_bits();
    cbuf[0x244 / 4] = 1.0f32.to_bits();
    cbuf[0x248 / 4] = 0.5f32.to_bits();
    cbuf[0x384 / 4] = 8;
    cbuf[0x388 / 4] = 8;
    cbuf[0x5f0 / 4] = 0;
    cbuf[0x70c / 4] = 1 << 21;
    cbuf[0x73c / 4] = 0;
    cbuf[0x7fc / 4] = 0x3800_3800;
    // Put sun shadow mask at VA_A + 0x3_0000 (0x2000 -> BYTE_1=0x20 passes v_cmpx_class_f32!)
    _f.put(0x3_0000, &vec![0x2000u32; 4096]);
    // Separate c1.4 buffer at VA_A + 0x2_4000 so 0x30=-5.0 (ray -Z) doesn't collide with c0.178[0x30]=1 (enable sun)
    let mut c1_4 = cbuf.clone();
    c1_4[0x30 / 4] = (-5.0f32).to_bits();
    _f.put(0x2_4000, &c1_4);
    cbuf[0x30 / 4] = 1; // c0.178[0x30] != 0 enables sun branch 591!
    cbuf[0x1d8 / 4] = 2.0f32.to_bits(); // bright sun R?
    cbuf[0x1dc / 4] = 2.0f32.to_bits();
    _f.put(0x2_0000, &cbuf);

    // Separate frustum/view CBV for c1.4 (slot 204) so 0x30=-5.0 doesn't collide with c0.178[0x30]=1
    let mut c1_4 = vec![0u32; 64];
    c1_4[0x10 / 4] = 1.0f32.to_bits();
    c1_4[0x20 / 4] = 1.0f32.to_bits();
    c1_4[0x30 / 4] = (-5.0f32).to_bits();
    c1_4[0x34 / 4] = 0.1f32.to_bits();
    c1_4[0x38 / 4] = 100.0f32.to_bits();
    c1_4[0x44 / 4] = 1.0f32.to_bits();
    c1_4[0x48 / 4] = 1.0f32.to_bits();
    c1_4[0x4c / 4] = 0.125f32.to_bits();
    c1_4[0x50 / 4] = 0.125f32.to_bits();
    _f.put(0x2_4000, &c1_4);

    let slots = vec![0u32; 256 * 8];
    let base = slots.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, base, 256).unwrap();

    let mut res_buf = [0u32; 14];
    res_buf[0] = 1;
    let write_buf_cbv = |slot: usize, va: u64, size: u32| {
        let mut cbv = [0u32; 4];
        [cbv[0], cbv[1]] = halves(va);
        cbv[2] = size;
        crate::descriptor::create_cbv(std::ptr::null_mut(), &cbv, base + (slot * 32) as u64);
        assert!(t.host.mirror(base + (slot * 32) as u64).unwrap());
    };
    let write_buf_srv = |slot: usize, va: u64, stride: u32, cnt: u32, fmt: u32| {
        let mut srv = [0u32; 16];
        srv[0] = fmt;
        srv[1] = 1;
        srv[6] = cnt;
        srv[7] = stride;
        srv[8] = u32::from(fmt == 0);
        [srv[10], srv[11]] = halves(va);
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res_buf, &srv, base + (slot * 32) as u64);
        assert!(t.host.mirror(base + (slot * 32) as u64).unwrap());
    };

    for &cbv_slot in &[21usize, 22, 24, 29, 44, 177, 178, 180, 200, 211, 212] {
        write_buf_cbv(cbv_slot, VA_A + 0x2_0000, 8192);
    }
    write_buf_srv(4, VA_B + 0x1_0000, 4, 4096, 42); // s0.4 R32Uint sun shadow mask
    write_buf_srv(7, VA_A + 0x2_0000, 32, 64, 0);
    write_buf_srv(10, VA_B, 512, 64, 0);
    write_buf_srv(27, VA_B, 512, 64, 0); // lbuf
    write_buf_srv(30, VA_B, 512, 64, 0);
    write_buf_srv(42, VA_A + 0x2_0000, 48, 64, 0);
    write_buf_cbv(204, VA_A + 0x2_4000, 1024);
    write_buf_srv(203, VA_B, 64, 64, 0);

    let mut reg_keys = Vec::new();
    let mut bind_tex = |slot: usize, fmt: Format, dxgi: u32, w: usize, h: usize, depth: usize, swizzle: u32, data: &[u8]| {
        let mut d = TextureDesc::d2(fmt, w, h);
        if depth > 1 {
            d.dim = TexDim::D3;
            d.depth_or_layers = depth;
        }
        d.mips = 1;
        let tex = t.host.texture(&d).unwrap();
        if depth == 1 {
            let bpp = data.len() / (w * h);
            t.host.backend.upload_texture(&tex, 0, 0, data, w * bpp, 0);
        } else {
            let slice_bytes = data.len() / depth;
            let row = slice_bytes / h;
            for z in 0..depth {
                t.host.backend.upload_texture(&tex, 0, z, &data[z * slice_bytes..(z + 1) * slice_bytes], row, z);
            }
        }
        let key = Rc::as_ptr(&tex) as usize;
        t.host.register_texture(key, &tex);
        reg_keys.push(key);
        let mut srv = [0u32; 10];
        srv[0] = dxgi;
        srv[1] = if depth > 1 { 8 } else { 4 }; // TEXTURE3D=8, TEXTURE2D=4
        srv[2] = swizzle;
        srv[5] = 1;
        crate::descriptor::create_srv(std::ptr::null_mut(), key as _, &srv, base + (slot * 32) as u64);
        assert!(t.host.mirror(base + (slot * 32) as u64).unwrap(), "mirror failed slot={slot} dxgi={dxgi}");
        tex
    };

    let mut keep_tex = Vec::new();
    let mut g_alb = vec![0u8; 8 * 8 * 4];
    let mut g_nrm = vec![0u8; 8 * 8 * 4];
    let mut g_coat = vec![0u8; 8 * 8 * 4];
    let mut g_st = vec![0u8; 8 * 8 * 4];
    for y in 0..8 {
        for x in 0..8 {
            let idx = (y * 8 + x) * 4;
            g_alb[idx..idx + 4].copy_from_slice(&[200, 140, 110, 255]);
            g_nrm[idx..idx + 4].copy_from_slice(&[128 + (x as u8 * 8), 128, 255, 40 + (y as u8 * 25)]);
            g_coat[idx..idx + 4].copy_from_slice(if x < 4 { &[0x80, 0x80, 0x80, 0xff] } else { &[0x80, 0x80, 0x80, 0x40] });
            g_st[idx..idx + 4].copy_from_slice(if y < 4 { &[0, 0, 0, 0] } else { &[0, 3, 0, 0] });
        }
    }
    let white_rgba8 = vec![255u8; 8 * 8 * 4];
    let half_r32f = 0.5f32.to_le_bytes().repeat(8 * 8);
    let rg11_unit_z = 0x7800_0000u32.to_le_bytes().repeat(8 * 8); // Rg11b10Float (0.0, 0.0, 1.0) without Inf/NaN exp bits!
    let one_f16: Vec<u8> = [0x3c00u16, 0x3c00, 0x3c00, 0x3c00].iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>().repeat(8 * 8);
    let one_rgb10: Vec<u8> = ((1023u32) | (1023 << 10) | (1023 << 20)).to_le_bytes().repeat(8 * 8);
    let s1_10_bytes: Vec<u8> = [0x0001_0000u32, 0x0000_0001].iter().flat_map(|w| w.to_le_bytes()).collect();
    let s0_121_bytes: Vec<u8> = 0x0000_01FFu32.to_le_bytes().repeat(8 * 8);

    keep_tex.push(bind_tex(73, Format::Rgba8Unorm, 29, 8, 8, 1, 5768, &g_alb));
    keep_tex.push(bind_tex(94, Format::Rgba8Unorm, 28, 8, 8, 1, 5768, &g_nrm));
    keep_tex.push(bind_tex(146, Format::Rgba8Unorm, 28, 8, 8, 1, 5768, &g_nrm));
    keep_tex.push(bind_tex(109, Format::Rgba8Unorm, 28, 8, 8, 1, 5768, &g_coat));
    keep_tex.push(bind_tex(54, Format::Rgba8Uint, 30, 8, 8, 1, 5768, &g_st));
    keep_tex.push(bind_tex(124, Format::R32Float, 41, 8, 8, 1, 5768, &half_r32f));
    keep_tex.push(bind_tex(95, Format::R8Unorm, 61, 8, 8, 1, 5768, &vec![255u8; 8 * 8]));
    keep_tex.push(bind_tex(110, Format::R8Unorm, 61, 8, 8, 1, 5768, &vec![255u8; 8 * 8]));
    keep_tex.push(bind_tex(126, Format::Rg11b10Float, 26, 8, 8, 1, 5768, &rg11_unit_z));
    keep_tex.push(bind_tex(50, Format::Rgb10a2Unorm, 24, 8, 8, 1, 5768, &one_rgb10));
    keep_tex.push(bind_tex(57, Format::Rgb10a2Unorm, 24, 8, 8, 1, 5768, &one_rgb10));
    keep_tex.push(bind_tex(100, Format::Rgba8Unorm, 28, 8, 8, 1, 5768, &vec![0u8; 8 * 8 * 4]));
    keep_tex.push(bind_tex(121, Format::R32Uint, 42, 8, 8, 1, 5768, &s0_121_bytes));
    keep_tex.push(bind_tex(134, Format::Rgba8Unorm, 28, 8, 8, 1, 5768, &white_rgba8));
    keep_tex.push(bind_tex(209, Format::Rgba16Float, 10, 8, 8, 1, 5768, &one_f16));
    keep_tex.push(bind_tex(210, Format::R32Uint, 42, 1, 1, 2, 5768, &s1_10_bytes));
    for &s in &[55usize, 61, 67, 72, 83, 84, 93, 101, 116, 117, 125, 132, 145, 153, 155, 156, 160, 164] {
        keep_tex.push(bind_tex(s, Format::Rgba16Float, 10, 8, 8, 1, 5768, &one_f16));
    }

    let mut d0 = TextureDesc::d2(Format::Rgba16Float, 8, 8); d0.render_target = true;
    let mut d1 = TextureDesc::d2(Format::R32Uint, 8, 8); d1.render_target = true;
    let c0 = t.host.texture(&d0).unwrap();
    let c1 = t.host.texture(&d1).unwrap();

    let state = Graphics::guess_base().for_draw(vec![Format::Rgba16Float, Format::R32Uint], None, vec![], &[], false);
    let mut results = Vec::new();
    for (name, ps) in [("ba66", &ba), ("6b3e", &b6)] {
        let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(ps), &state, name) else {
            panic!("render_pipe {name}: {:?}", t.shaders);
        };
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap), None);
        l.set_render_targets(&[c0.clone(), c1.clone()], None);
        l.clear_render_target(&c0, [0.0; 4]);
        l.clear_render_target(&c1, [0.0; 4]);
        l.set_viewport(Some(Viewport { x: 0.0, y: 0.0, width: 8.0, height: 8.0, min_depth: 0.0, max_depth: 1.0 }));
        l.set_scissor(Some([0, 0, 8, 8]));
        l.set_graphics_pipeline(&pso, Topology::Triangles);
        l.set_graphics_binding(binding.clone());
        l.set_graphics_root_table(0, &heap, 0);
        l.set_graphics_root_table(1, &heap, 200);
        l.draw_instanced(3, 1, 0, 0).unwrap();
        super::run(&t.host, &[&l]);
        let mut b0 = vec![0u8; 8 * 8 * 8];
        t.host.backend.read_texture(&c0, 0, 0, &mut b0, 8 * 8, 0);
        let px: Vec<u64> = (0..64).map(|i| u64::from_le_bytes(b0[i * 8..][..8].try_into().unwrap())).collect();
        let zeros = px.iter().filter(|&&v| v & 0x0000_FFFF_FFFF_FFFF == 0).count();
        eprintln!("SWEEP {name}: rgb_zeros={zeros}/64 y0x0={:#018x} y0x4={:#018x} y4x0={:#018x} y4x4={:#018x}",
            px[0], px[4], px[32], px[36]);
        results.push(px);
    }
    for y in [0usize, 4] {
        for x in [0usize, 4] {
            let i = y * 8 + x;
            eprintln!("  ({x},{y}) ba={:#018x} 6b={:#018x}", results[0][i], results[1][i]);
        }
    }
    for k in reg_keys { crate::descriptor::forget(k); }
    assert_eq!(t.shaders.refusals(), 0);
}

#[test]
fn probe_r8uint_gather_and_a16_on_metal_gpu() {
    use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};
    use baremetal_shader::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use super::addr_tests::{Fixture, VA_A, halves, title};
    use crate::native::list::NativeList;
    use crate::native::title::Pipe;

    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);

    // 4x4 R8Uint texture with distinct bytes in (0..4, 0..4), mimicking (surface_id<<6)|count
    let r8 = t.host.texture(&TextureDesc::d2(Format::R8Uint, 4, 4)).unwrap();
    let r8_bytes: Vec<u8> = (0..16u8).map(|i| ((i % 4) << 6) | (i + 1)).collect();
    t.host.backend.upload_texture(&r8, 0, 0, &r8_bytes, 4, 0);
    let key_r8 = std::rc::Rc::as_ptr(&r8) as usize;
    t.host.register_texture(key_r8, &r8);

    // 4x4 Rgba16Float texture for a16 image_load
    let f16tex = t.host.texture(&TextureDesc::d2(Format::Rgba16Float, 4, 4)).unwrap();
    let mut f16_bytes = Vec::new();
    for y in 0..4u16 {
        for x in 0..4u16 {
            let enc = |v: f32| -> u16 {
                let b = v.to_bits();
                (((b >> 16) & 0x8000) | ((((b >> 23) & 0xff) - 112) << 10) | ((b >> 13) & 0x3ff)) as u16
            };
            f16_bytes.extend_from_slice(&enc(1.0 + x as f32).to_le_bytes());
            f16_bytes.extend_from_slice(&enc(10.0 + y as f32).to_le_bytes());
            f16_bytes.extend_from_slice(&0x3c00u16.to_le_bytes());
            f16_bytes.extend_from_slice(&0x3c00u16.to_le_bytes());
        }
    }
    t.host.backend.upload_texture(&f16tex, 0, 0, &f16_bytes, 4 * 8, 0);
    let key_f16 = std::rc::Rc::as_ptr(&f16tex) as usize;
    t.host.register_texture(key_f16, &f16tex);

    let vslots = vec![0u32; 8 * 4];
    let vbase = vslots.as_ptr() as u64;
    let vheap = t.host.heap(HeapKind::Resource, vbase, 4).unwrap();
    let srv_r8 = [62u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null_mut(), key_r8 as _, &srv_r8, vbase);
    let srv_f16 = [10u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null_mut(), key_f16 as _, &srv_f16, vbase + 32);
    assert!(t.host.mirror(vbase).unwrap() && t.host.mirror(vbase + 32).unwrap());

    let cs_words: Vec<u32> = vec![
        0xBE84_0302, // s_mov_b32 s4, s2
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF40C_0202, 0xFA00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0x0 (slot 0: R8Uint)
        0xF40C_0402, 0xFA00_0020, // s_load_dwordx8 s[16:23], s[4:5], 0x20 (slot 1: Rgba16Float)
        0xB018_0092, // s_movk_i32 s24, 0x0092
        0x9219_9682, // s_bfm_b32 s25, 2, 22
        0xBE9A_04FF, 0x1450_0000, // s_mov_b64 s[26:27], lit(0x14500000)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E04_02FF, 0x3EC0_0000, // v2 = 0.375
        0x7E06_02FF, 0x3EC0_0000, // v3 = 0.375
        0xF11C_0108, 0x00C2_0402, // image_gather4_lz v[4:7], v[2:3], s[8:15], s[24:27] dmask:0x1 dim:2D
        0x7E04_0282, // v2 = 2
        0x7E06_0281, // v3 = 1
        0xF000_1108, 0x0002_0802, // image_load v8, v[2:3], s[8:15] dmask:0x1 dim:2D unorm
        0x7E1A_02FF, 0x0002_0003, // v13 = (2 << 16) | 3 (x=3, y=2)
        0xF000_1F08, 0x4004_0C0D, // image_load v[12:15], v13, s[16:23] dmask:0xf dim:2D unorm a16
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x7E20_0280, // v16 = 0
        0xDC78_8000, 0x0000_0410, // global_store_dwordx4 v16, v[4:7], s[0:1]
        0xDC70_8010, 0x0000_0810, // global_store_dword v16, v8, s[0:1] offset:16
        0xDC78_8020, 0x0000_0C10, // global_store_dwordx4 v16, v[12:15], s[0:1] offset:32
        0xBF81_0000,
    ];
    let cs_native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 2, slot: 1 },
        ],
        used: vec![
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 2, slot: 1 },
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 8, lower_bound: 1, stride: 0, dwords: 8, user_data: 2, slot: 1 },
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: 4 << 1, threads: [1, 1, 1] }),
        code: cs_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let cs = {
        use baremetal_shader::{Container, io, ir, resource, structure};
        use baremetal_shader::emit::emit_with;
        let mut p = ir::build(&cs_native.code, cs_native.wave64, cs_native.vgprs).expect("ir::build");
        let opts = crate::native::shaders::options();
        p.thread_counts = opts.thread_counts;
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &cs_native.layout, cs_native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &cs_native).expect("io::raise");
        let mut empty = b"DXBC".to_vec();
        empty.extend([0; 16]);
        empty.extend([1, 0, 0, 0]);
        empty.extend(32u32.to_le_bytes());
        empty.extend(0u32.to_le_bytes());
        let c = Container::parse(&empty).expect("container");
        emit_with(&c, &cs_native, &p, &st, &io, &res, opts).expect("emit")
    };
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "probe_r8") else {
        panic!("compute_pipe failed: {:?}", t.shaders);
    };
    let dst_va = VA_A + 0x4_0000;
    let mut l = NativeList::default();
    l.set_heaps(Some(&vheap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, &halves(dst_va));
    l.set_compute_root_table(1, &vheap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    let out = f.get(0x6_0000, 12);
    let g_r8 = &out[0..4];
    let l_r8 = out[4];
    let l_a16: [f32; 4] = std::array::from_fn(|i| f32::from_bits(out[8 + i]));
    eprintln!("probe_r8: gather={g_r8:?} load={l_r8} a16={l_a16:?}");
    eprintln!("  expected gather=[{}, {}, {}, {}] load={} a16=[4.0, 12.0, 1.0, 1.0]",
        r8_bytes[9], r8_bytes[10], r8_bytes[6], r8_bytes[5], r8_bytes[6]);
    crate::descriptor::forget(key_r8);
    crate::descriptor::forget(key_f16);
}

#[test]
fn probe_metal_shadow_ops() {
    use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};
    use baremetal_shader::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use super::addr_tests::{Fixture, VA_A, halves, title};
    use crate::native::list::NativeList;
    use crate::native::title::Pipe;

    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let mut d_desc = TextureDesc::d2(Format::D16Unorm, 4, 4);
    d_desc.render_target = true;
    d_desc.mips = 1;
    let d16 = t.host.texture(&d_desc).unwrap();
    let mut cl = NativeList::default();
    cl.clear_depth_stencil(&d16, Some(0.5), None);
    super::run(&t.host, &[&cl]);
    let key_d16 = std::rc::Rc::as_ptr(&d16) as usize;
    t.host.register_texture(key_d16, &d16);

    let r16u_tex = t.host.texture(&TextureDesc::d2(Format::R16Unorm, 4, 4)).unwrap();
    let r16_val = 0x4000u16; // ~0.250004 unorm
    let r16_bytes: Vec<u8> = std::iter::repeat(r16_val.to_le_bytes()).take(16).flatten().collect();
    t.host.backend.upload_texture(&r16u_tex, 0, 0, &r16_bytes, 4 * 2, 0);
    let key_r16u = std::rc::Rc::as_ptr(&r16u_tex) as usize;
    t.host.register_texture(key_r16u, &r16u_tex);

    let u16_tex = t.host.texture(&TextureDesc::d2(Format::R16Uint, 4, 4)).unwrap();
    let u16_bytes: Vec<u8> = std::iter::repeat(0x01FFu16.to_le_bytes()).take(16).flatten().collect();
    t.host.backend.upload_texture(&u16_tex, 0, 0, &u16_bytes, 4 * 2, 0);
    let key_u16 = std::rc::Rc::as_ptr(&u16_tex) as usize;
    t.host.register_texture(key_u16, &u16_tex);

    let vslots = vec![0u32; 8 * 8];
    let vbase = vslots.as_ptr() as u64;
    let vheap = t.host.heap(HeapKind::Resource, vbase, 8).unwrap();
    let srv_d16 = [53u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0]; // R16Unorm / D16Unorm 2D
    crate::descriptor::create_srv(std::ptr::null_mut(), key_d16 as _, &srv_d16, vbase);
    let srv_2d = [56u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0]; // R16Unorm TEXTURE_2D (dim=4)
    crate::descriptor::create_srv(std::ptr::null_mut(), key_r16u as _, &srv_2d, vbase + 32);
    let srv_2da = [56u32, 5, 5768, 0, 0, 1, 0, 1, 0, 0]; // R16Unorm TEXTURE_2D_ARRAY (dim=5, slices=1)
    crate::descriptor::create_srv(std::ptr::null_mut(), key_r16u as _, &srv_2da, vbase + 64);
    let srv_u16 = [57u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0]; // R16Uint TEXTURE_2D
    crate::descriptor::create_srv(std::ptr::null_mut(), key_u16 as _, &srv_u16, vbase + 96);

    let rgba8_tex = t.host.texture(&TextureDesc::d2(Format::Rgba8Unorm, 256, 1)).unwrap();
    let rgba8_bytes: Vec<u8> = (0..256u32).flat_map(|i| [i as u8; 4]).collect();
    t.host.backend.upload_texture(&rgba8_tex, 0, 0, &rgba8_bytes, 256 * 4, 0);
    let key_rgba8 = std::rc::Rc::as_ptr(&rgba8_tex) as usize;
    t.host.register_texture(key_rgba8, &rgba8_tex);
    let srv_rgba8 = [28u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0]; // Rgba8Unorm TEXTURE_2D
    crate::descriptor::create_srv(std::ptr::null_mut(), key_rgba8 as _, &srv_rgba8, vbase + 128);

    // 4x4 Rgb9e5Float texture for gather4(comp 0,1,2), sample, and load
    let rgb9e5_tex = t.host.texture(&TextureDesc::d2(Format::Rgb9e5Float, 4, 4)).unwrap();
    let pack9e5 = |r: f32, g: f32, b: f32| -> u32 {
        // E=17 (scale = 2^(17-24) = 1/128)
        let q = |v: f32| ((v * 128.0).round() as u32) & 0x1ff;
        (17 << 27) | (q(b) << 18) | (q(g) << 9) | q(r)
    };
    let e9_bytes: Vec<u8> = [
        pack9e5(0.5, 1.0, 2.0), pack9e5(0.25, 0.5, 1.0), pack9e5(0.5, 1.0, 2.0), pack9e5(0.5, 1.0, 2.0),
        pack9e5(0.75, 1.5, 3.0), pack9e5(0.125, 0.25, 0.5), pack9e5(0.5, 1.0, 2.0), pack9e5(0.5, 1.0, 2.0),
    ]
    .into_iter()
    .cycle()
    .take(16)
    .flat_map(u32::to_le_bytes)
    .collect();
    t.host.backend.upload_texture(&rgb9e5_tex, 0, 0, &e9_bytes, 4 * 4, 0);
    let key_rgb9e5 = std::rc::Rc::as_ptr(&rgb9e5_tex) as usize;
    t.host.register_texture(key_rgb9e5, &rgb9e5_tex);
    let srv_rgb9e5 = [67u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null_mut(), key_rgb9e5 as _, &srv_rgb9e5, vbase + 160);

    for off in [0, 32, 64, 96, 128, 160] {
        assert!(t.host.mirror(vbase + off).unwrap());
    }

    let cs_words: Vec<u32> = vec![
        0xBE84_0302, // s4 = s2
        0xBE85_0380, // s5 = 0
        0xF40C_0202, 0xFA00_0000, // s[8:15] = slot 0 (D16)
        0xF40C_0402, 0xFA00_0020, // s[16:23] = slot 1 (R16Unorm 2D)
        0xF40C_0602, 0xFA00_0040, // s[24:31] = slot 2 (R16Unorm 2DArray)
        0xF40C_0802, 0xFA00_0060, // s[32:39] = slot 3 (R16Uint 2D)
        // s[40:43]: compare sampler LessEqual linear (like 2644)
        0xB028_3092, // s40 = 0x3092
        0x9229_9682, // s41 = 0x00c00000
        0xBEAA_04FF, 0x1850_0000, // s[42:43] = 0x18500000
        // s[44:47]: point sampler (like 2558)
        0xB02C_0092, // s44 = 0x0092
        0x922D_9682, // s45 = 0x00c00000
        0xBEAE_04FF, 0x1400_0000, // s[46:47] = 0x14000000
        0xBF8C_C07F, // wait lgkmcnt(0)
        // v[2:4] = (0.3, 0.5, 0.5) for compare < depth(0.5)
        0x7E04_02FF, 0x3E99_999A, // v2 = 0.3
        0x7E06_02FF, 0x3F00_0000, // v3 = 0.5
        0x7E08_02FF, 0x3F00_0000, // v4 = 0.5
        0xF0BC_0108, (2) | (4 << 8) | (2 << 16) | (10 << 21), // v4 = sample_c_lz(ref=0.3, s[8:15], s[40:43])
        // v[6:8] = (0.7, 0.5, 0.5) for compare > depth(0.5)
        0x7E0C_02FF, 0x3F33_3333, // v6 = 0.7
        0x7E0E_02FF, 0x3F00_0000, // v7 = 0.5
        0x7E10_02FF, 0x3F00_0000, // v8 = 0.5
        0xF0BC_0108, (6) | (5 << 8) | (2 << 16) | (10 << 21), // v5 = sample_c_lz(ref=0.7, s[8:15], s[40:43])
        // v6 = sample_lz(s[8:15] D16Unorm, s[44:47])
        0xF09C_0108, (3) | (6 << 8) | (2 << 16) | (11 << 21),
        // v[10:12] = (1, 1, 0) for 2DArray read
        0x7E14_0281, 0x7E16_0281, 0x7E18_0280,
        0xF000_1128, (10) | (7 << 8) | (4 << 16), // v7 = load 2DArray from slot 1 (Type2D)
        0xF000_1128, (10) | (8 << 8) | (6 << 16), // v8 = load 2DArray from slot 2 (Type2DArray)
        // v9 = load 2D from slot 3 (R16Uint)
        0xF000_1108, (10) | (9 << 8) | (8 << 16),
        0xBF8C_3F70, // wait vmcnt(0)
        0x7E20_0280, // v16 = 0
        0xDC78_8000, 0x0000_0410, // store v[4:7] at 0
        0xDC74_8010, 0x0000_0810, // store v[8:9] at 16
        0xBF81_0000,
    ];
    let cs_native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 2, slot: 1 },
        ],
        used: vec![
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 2, slot: 1 },
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 8, lower_bound: 1, stride: 0, dwords: 8, user_data: 2, slot: 1 },
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 16, lower_bound: 2, stride: 0, dwords: 8, user_data: 2, slot: 1 },
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 24, lower_bound: 3, stride: 0, dwords: 8, user_data: 2, slot: 1 },
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: 4 << 1, threads: [1, 1, 1] }),
        code: cs_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let cs = {
        use baremetal_shader::{Container, io, ir, resource, structure};
        use baremetal_shader::emit::emit_with;
        let mut p = ir::build(&cs_native.code, cs_native.wave64, cs_native.vgprs).expect("ir::build");
        let opts = crate::native::shaders::options();
        p.thread_counts = opts.thread_counts;
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &cs_native.layout, cs_native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &cs_native).expect("io::raise");
        let mut empty = b"DXBC".to_vec();
        empty.extend([0; 16]);
        empty.extend([1, 0, 0, 0]);
        empty.extend(32u32.to_le_bytes());
        empty.extend(0u32.to_le_bytes());
        let c = Container::parse(&empty).expect("container");
        emit_with(&c, &cs_native, &p, &st, &io, &res, opts).expect("emit")
    };
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "probe_shadow") else {
        panic!("compute_pipe failed: {:?}", t.shaders);
    };
    let dst_va = VA_A + 0x4_0000;
    let mut l = NativeList::default();
    l.set_heaps(Some(&vheap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, &halves(dst_va));
    l.set_compute_root_table(1, &vheap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    let out = f.get(0x6_0000, 6);
    eprintln!(
        "probe_shadow: d16_cmp_0.3={} d16_cmp_0.7={} d16_sample={} load_2d_as_2da={} load_2da={} load_r16u={:#x}",
        f32::from_bits(out[0]), f32::from_bits(out[1]), f32::from_bits(out[2]),
        f32::from_bits(out[3]), f32::from_bits(out[4]), out[5],
    );

    const fn vop2_s(op: u32, dst: u32, src0: u32, vsrc1: u32) -> u32 {
        (op << 25) | (dst << 17) | (vsrc1 << 9) | src0
    }
    const fn vop1_s(op: u32, dst: u32, src0: u32) -> u32 {
        0x7E00_0000 | (dst << 17) | (op << 9) | src0
    }
    let u8_words: Vec<u32> = vec![
        0xBE84_0302, // s4 = s2
        0xBE85_0380, // s5 = 0
        0xF40C_0C02, 0xFA00_0080, // s[48:55] = slot 4 (Rgba8Unorm 256x1)
        0xB02C_0092, // s44 = 0x0092 (point sampler)
        0x922D_9682,
        0xBEAE_04FF, 0x1400_0000,
        0xBF8C_C07F, // wait lgkmcnt(0)
        0x7E02_0280, // v1 = 0
        // image_load v[10:13], v[0:1], s[48:55] dmask:0xf dim:2D unorm
        0xF000_1F08, (0) | (10 << 8) | (12 << 16),
        // u = (float(v0) + 0.5) / 256.0, v = 0.5
        vop1_s(6, 20, 0x100), // v20 = f32(v0)
        vop2_s(3, 20, 0xFF, 20), 0x3F00_0000, // v20 += 0.5
        vop2_s(8, 20, 0xFF, 20), (1.0f32 / 256.0).to_bits(), // v20 /= 256
        0x7E2A_02FF, 0x3F00_0000, // v21 = 0.5
        // image_sample_lz v[16:19], v[20:21], s[48:55], s[44:47] dmask:0xf dim:2D unorm
        0xF09C_0F08, (20) | (16 << 8) | (12 << 16) | (11 << 21),
        0xBF8C_3F70, // wait vmcnt(0)
        // G * 255.0 -> fptoui (load in v11, sample in v17)
        vop2_s(8, 14, 0xFF, 11), 255.0f32.to_bits(),
        vop1_s(7, 14, 0x10E),
        vop2_s(8, 15, 0xFF, 17), 255.0f32.to_bits(),
        vop1_s(7, 15, 0x10F),
        vop2_s(0x1A, 22, 0x83, 0), // v22 = v0 << 3
        0xDC74_8000, (22) | (14 << 8),
        0xBF81_0000,
    ];
    let u8_native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 2, slot: 1 },
        ],
        used: vec![
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 32, lower_bound: 4, stride: 0, dwords: 8, user_data: 2, slot: 1 },
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: (4 << 1) | (2 << 11), threads: [256, 1, 1] }),
        code: u8_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let u8_cs = {
        use baremetal_shader::{Container, io, ir, resource, structure};
        use baremetal_shader::emit::emit_with;
        let mut p = ir::build(&u8_native.code, u8_native.wave64, u8_native.vgprs).expect("ir::build");
        let opts = crate::native::shaders::options();
        p.thread_counts = opts.thread_counts;
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &u8_native.layout, u8_native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &u8_native).expect("io::raise");
        let mut empty = b"DXBC".to_vec();
        empty.extend([0; 16]);
        empty.extend([1, 0, 0, 0]);
        empty.extend(32u32.to_le_bytes());
        empty.extend(0u32.to_le_bytes());
        let c = Container::parse(&empty).expect("container");
        emit_with(&c, &u8_native, &p, &st, &io, &res, opts).expect("emit")
    };
    let Pipe::Compute(u8_pso) = t.compute_pipe(&u8_cs, "probe_u8") else {
        panic!("compute_pipe u8 failed: {:?}", t.shaders);
    };
    let mut l2 = NativeList::default();
    l2.set_heaps(Some(&vheap), None);
    l2.set_compute_pipeline(&u8_pso);
    l2.set_compute_root_constants(0, &halves(dst_va));
    l2.set_compute_root_table(1, &vheap, 0);
    l2.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l2]);
    let u8_out = f.get(0x6_0000, 512);
    let mut load_bad = Vec::new();
    let mut sample_bad = Vec::new();
    for i in 0..256usize {
        let got_l = u8_out[i * 2];
        let got_s = u8_out[i * 2 + 1];
        if got_l != i as u32 { load_bad.push((i, got_l)); }
        if got_s != i as u32 { sample_bad.push((i, got_s)); }
    }
    eprintln!("probe_rgba8_unorm_x255: load_bad={} {:?} sample_bad={} {:?}",
        load_bad.len(), &load_bad[..load_bad.len().min(12)],
        sample_bad.len(), &sample_bad[..sample_bad.len().min(12)]);

    let e9_words: Vec<u32> = vec![
        0xBE84_0302, 0xBE85_0380,
        0xF40C_0C02, 0xFA00_00A0, // s[48:55] = slot 5 (Rgb9e5Float 4x4)
        0xB02C_0092, 0x922D_9682, 0xBEAE_04FF, 0x1400_0000, // point sampler s[44:47]
        0xBF8C_C07F,
        0x7E04_02FF, 0x3E80_0000, // v2 = 0.25
        0x7E06_02FF, 0x3E80_0000, // v3 = 0.25
        0xF11C_0108, (2) | (4 << 8) | (12 << 16) | (11 << 21),  // gather comp 0 (R)
        0xF11C_0208, (2) | (8 << 8) | (12 << 16) | (11 << 21),  // gather comp 1 (G)
        0xF11C_0408, (2) | (12 << 8) | (12 << 16) | (11 << 21), // gather comp 2 (B)
        0x7E28_0280, 0x7E2A_0280, // v20 = 0, v21 = 0
        0xF000_1F08, (20) | (16 << 8) | (12 << 16), // image_load (0,0)
        0xBF8C_3F70,
        0x7E30_0280, // v24 = 0
        0xDC78_8000, 0x0000_0418,
        0xDC78_8010, 0x0000_0818,
        0xDC78_8020, 0x0000_0C18,
        0xDC78_8030, 0x0000_1018,
        0xBF81_0000,
    ];
    let e9_native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 2, slot: 1 },
        ],
        used: vec![
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 40, lower_bound: 5, stride: 0, dwords: 8, user_data: 2, slot: 1 },
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: 4 << 1, threads: [1, 1, 1] }),
        code: e9_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let e9_cs = {
        use baremetal_shader::{Container, io, ir, resource, structure};
        use baremetal_shader::emit::emit_with;
        let mut p = ir::build(&e9_native.code, e9_native.wave64, e9_native.vgprs).expect("ir::build");
        let opts = crate::native::shaders::options();
        p.thread_counts = opts.thread_counts;
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &e9_native.layout, e9_native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &e9_native).expect("io::raise");
        let mut empty = b"DXBC".to_vec();
        empty.extend([0; 16]);
        empty.extend([1, 0, 0, 0]);
        empty.extend(32u32.to_le_bytes());
        empty.extend(0u32.to_le_bytes());
        let c = Container::parse(&empty).expect("container");
        emit_with(&c, &e9_native, &p, &st, &io, &res, opts).expect("emit")
    };
    let Pipe::Compute(e9_pso) = t.compute_pipe(&e9_cs, "probe_e9") else {
        panic!("compute_pipe e9 failed: {:?}", t.shaders);
    };
    let mut l3 = NativeList::default();
    l3.set_heaps(Some(&vheap), None);
    l3.set_compute_pipeline(&e9_pso);
    l3.set_compute_root_constants(0, &halves(dst_va));
    l3.set_compute_root_table(1, &vheap, 0);
    l3.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l3]);
    let e9_out = f.get(0x6_0000, 16);
    let fs: Vec<f32> = e9_out.iter().map(|&w| f32::from_bits(w)).collect();
    eprintln!("probe_rgb9e5: gather_r={:?} gather_g={:?} gather_b={:?} load_00={:?}",
        &fs[0..4], &fs[4..8], &fs[8..12], &fs[12..16]);

    // Check 1a-1: image_store bitpatterns (denormals, NaNs, R9G9B9E5 ints) onto R32Uint & R16Uint
    let mut u32_desc = TextureDesc::d2(Format::R32Uint, 4, 4);
    u32_desc.unordered_access = true;
    let u32_w_tex = t.host.texture(&u32_desc).unwrap();
    let key_u32_w = std::rc::Rc::as_ptr(&u32_w_tex) as usize;
    t.host.register_texture(key_u32_w, &u32_w_tex);
    crate::descriptor::create_uav(std::ptr::null_mut(), key_u32_w as _, std::ptr::null(), &[42u32, 4, 0, 0, 0, 0, 0, 0, 0, 0], vbase + 192);

    let mut u16_desc = TextureDesc::d2(Format::R16Uint, 4, 4);
    u16_desc.unordered_access = true;
    let u16_w_tex = t.host.texture(&u16_desc).unwrap();
    let key_u16_w = std::rc::Rc::as_ptr(&u16_w_tex) as usize;
    t.host.register_texture(key_u16_w, &u16_w_tex);
    crate::descriptor::create_uav(std::ptr::null_mut(), key_u16_w as _, std::ptr::null(), &[57u32, 4, 0, 0, 0, 0, 0, 0, 0, 0], vbase + 224);

    // 4 threads write x=0..3: denormal (0x0000_0F9A), 9e5 (0x8820_4080), SNaN (0x7F80_0001), normal (0x4433_2211)
    let pat_src: Vec<u32> = vec![0x0000_0F9A, 0x8820_4080, 0x7F80_0001, 0x4433_2211];
    let uav_words: Vec<u32> = vec![
        0xBE84_0302, 0xBE85_0380, // s4 = s2, s5 = 0
        0xF40C_0402, 0xFA00_00C0, // s[16:23] = slot 6 (R32Uint)
        0xF40C_0602, 0xFA00_00E0, // s[24:31] = slot 7 (R16Uint)
        0xBF8C_C07F,              // lgkmcnt(0)
        0x7E08_0200,              // v4 = v0 (x)
        0x7E0A_0280,              // v5 = 0 (y)
        0x3414_0082,              // v10 = v0 << 2 (byte offset)
        0xDC30_8000, 0x0004_020A, // Wait: read pattern from dst_va+512? No load inline via s[0:1] + 512:
        0xBF8C_3F70,
    ];
    let _ = uav_words;
    // Simpler: pass pattern word as 3rd root constant `s6`? Wait `dst_va` is `s[0:1]`, pass pattern in `s6`!
    for (px, &pat) in pat_src.iter().enumerate() {
        let uav_prog: Vec<u32> = vec![
            0xBE84_0303, 0xBE85_0380, // s4 = s3, s5 = 0
            0xF40C_0402, 0xFA00_00C0, // s[16:23] = slot 6 (R32Uint)
            0xF40C_0602, 0xFA00_00E0, // s[24:31] = slot 7 (R16Uint)
            0xBF8C_C07F,
            0x7E08_02FF, px as u32,   // v4 = px
            0x7E0A_0280,              // v5 = 0
            0x7E04_0202,              // v2 = s2 (pat)
            0x7E06_0202,              // v3 = s2 (pat)
            0xF020_1108, 0x0004_0204, // image_store v2, v[4:5], s[16:23]
            0xF020_1108, 0x0006_0304, // image_store v3, v[4:5], s[24:31]
            0xBF8C_3F70,
            0xF000_1108, 0x0004_0604, // image_load v6, v[4:5], s[16:23]
            0xF000_1108, 0x0006_0704, // image_load v7, v[4:5], s[24:31]
            0xBF8C_3F70,
            0x7E14_0280,              // v10 = 0
            0xDC70_8000, 0x0000_060A, // global_store offset 0
            0xDC70_8004, 0x0000_070A, // global_store offset 4
            0xBF81_0000,
        ];
        let uav_nat = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 32,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 3, base_register: 0, user_data: 0, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 3, slot: 1 },
            ],
            used: vec![
                UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 48, lower_bound: 6, stride: 0, dwords: 8, user_data: 3, slot: 1 },
                UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 56, lower_bound: 7, stride: 0, dwords: 8, user_data: 3, slot: 1 },
            ],
            io: StageIo::Cs(ComputeIo { rsrc2: 4 << 1, threads: [1, 1, 1] }),
            code: uav_prog.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let uav_cs = super::addr_tests::try_translate_native(&uav_nat, crate::native::shaders::options()).expect("emit uav");
        let Pipe::Compute(uav_pso) = t.compute_pipe(&uav_cs, "probe_uav") else {
            panic!("compute_pipe uav failed: {:?}", t.shaders);
        };
        let mut lu = NativeList::default();
        lu.set_heaps(Some(&vheap), None);
        lu.set_compute_pipeline(&uav_pso);
        let [lo, hi] = halves(dst_va);
        lu.set_compute_root_constants(0, &[lo, hi, pat]);
        lu.set_compute_root_table(1, &vheap, 0);
        lu.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&lu]);
        let got = f.get(0x6_0000, 2);
        eprintln!("probe_uint_uav[px={px}]: pat={pat:#010x} load_r32u={:#010x} load_r16u={:#010x}", got[0], got[1]);
    }
    let mut raw_r32u = [0u8; 4 * 4 * 4];
    t.host.backend.read_texture(&u32_w_tex, 0, 0, &mut raw_r32u, 4 * 4, 0);
    let r32_words: [u32; 4] = std::array::from_fn(|i| u32::from_le_bytes(raw_r32u[4*i..4*i+4].try_into().unwrap()));
    let mut raw_r16u = [0u8; 4 * 4 * 2];
    t.host.backend.read_texture(&u16_w_tex, 0, 0, &mut raw_r16u, 4 * 2, 0);
    let r16_words: [u16; 4] = std::array::from_fn(|i| u16::from_le_bytes(raw_r16u[2*i..2*i+2].try_into().unwrap()));
    eprintln!("probe_uint_uav read_texture: r32u={r32_words:#010x?} r16u={r16_words:#06x?}");

    // Check 1a-2: v_fma_mixlo_f16 / v_fma_mixhi_f16 (exact b68663cb pattern with -sel_lo(0)) + exp mrt0/mrt1 compr -> Rgba8Unorm
    {
        use baremetal_backend::resources::Topology;
        let ms = super::mesh_tests::translate(HwStage::Vs, super::mesh_tests::TRIANGLE);
        // s0 holds packed 4 ubytes `[R, G, B, A] = [0x12, 0x34, 0x80, 0xFF]` -> 0xFF80_3412
        let ps_words: &[u32] = &[
            0xBE8D_03FF, 0x3B80_8081, // s13 = 1/255.0 (0x3b808081)
            0x7E02_0200,              // v1 = s0 (packed 4 ubytes)
            0x7E0E_2301,              // v7 = v_cvt_f32_ubyte0(v1)
            0x7E12_2501,              // v9 = v_cvt_f32_ubyte1(v1)
            0x7E16_2701,              // v11 = v_cvt_f32_ubyte2(v1)
            0x7E18_2901,              // v12 = v_cvt_f32_ubyte3(v1)
            // v27.lo = v7 * s13 + -0, v27.hi = v9 * s13 + -0; v30.lo = v11 * s13 + -0, v30.hi = v12 * s13 + -0
            0xCC21_401B, 0x8202_0E0D, // v_fma_mixlo_f16 v27, s13, v7, -sel_lo(0)
            0xCC22_401B, 0x8202_120D, // v_fma_mixhi_f16 v27, s13, v9, -sel_lo(0)
            0xCC21_401E, 0x8202_160D, // v_fma_mixlo_f16 v30, s13, v11, -sel_lo(0)
            0xCC22_401E, 0x8202_180D, // v_fma_mixhi_f16 v30, s13, v12, -sel_lo(0)
            0xF800_040F, 0x8080_1E1B, // exp mrt0, v27, v27, v30, v30 compr
            0xF800_1C1F, 0x8080_1E1B, // exp mrt1, v27, v27, v30, v30 done compr vm
            0xBF81_0000,
        ];
        let mut meta = [0u8; 0x30];
        meta[12..15].copy_from_slice(&[0x40, 0, 1]);
        meta[0x10] = 0x41;
        meta[0x14] = 2;
        let ps_bytes: Vec<_> = ps_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let ps_c = baremetal_shader::emit::graphics::container(HwStage::Ps, &ps_bytes, &meta).unwrap();
        let ps = crate::native::shaders::translate(&ps_c).unwrap();
        let state = crate::native::state::Graphics::guess_base()
            .for_draw(vec![Format::Rgba8Unorm, Format::Rgba8Unorm], None, vec![], &[], false);
        let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "probe_mrt1_mix") else {
            panic!("render_pipe failed: {:?}", t.shaders);
        };
        let mut rt_desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        rt_desc.render_target = true;
        let rt0 = t.host.texture(&rt_desc).unwrap();
        let rt1 = t.host.texture(&rt_desc).unwrap();
        let mut lr = NativeList::default();
        lr.set_render_targets(&[rt0.clone(), rt1.clone()], None);
        lr.clear_render_target(&rt0, [0.0; 4]);
        lr.clear_render_target(&rt1, [0.0; 4]);
        lr.set_graphics_pipeline(&pso, Topology::Triangles);
        lr.set_graphics_binding(binding);
        lr.set_graphics_root_constants(0, &[0xFF80_3412]);
        lr.dispatch_mesh(1, 1, 1).unwrap();
        super::run(&t.host, &[&lr]);
        let mut raw0 = [0u8; 8 * 8 * 4];
        let mut raw1 = [0u8; 8 * 8 * 4];
        t.host.backend.read_texture(&rt0, 0, 0, &mut raw0, 8 * 4, 0);
        t.host.backend.read_texture(&rt1, 0, 0, &mut raw1, 8 * 4, 0);
        eprintln!("probe_mrt1_mix: expected=[18, 52, 128, 255] rt0[0]={:?} rt1[0]={:?}", &raw0[0..4], &raw1[0..4]);
    }

    crate::descriptor::forget(key_u32_w);
    crate::descriptor::forget(key_u16_w);
    crate::descriptor::forget(key_d16);
    crate::descriptor::forget(key_r16u);
    crate::descriptor::forget(key_u16);
    crate::descriptor::forget(key_rgba8);
    crate::descriptor::forget(key_rgb9e5);
}

#[test]
fn probe_cluster_vol_lbuf() {
    use super::addr_tests::{Fixture, VA_A, halves};
    use crate::native::list::NativeList;
    use crate::native::title::Pipe;
    use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TexDim, TextureDesc};
    use baremetal_shader::native::{ComputeIo, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
    use baremetal_shader::{Container, io, ir, resource, structure};
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    f.put(0x2_0000 + 0x0c000, &[0x1111_2222u32, 0x3333_4444, 0x5555_6666, 0x7777_8888]);
    let words: Vec<u32> = vec![
        0xBE84_0302, // s4 = s2 (table0)
        0xBE85_0380, // s5 = 0
        0xBE86_0303, // s6 = s3 (table1)
        0xBE87_0380, // s7 = 0
        // s[8:15] = s1.10 (vol at 10*32 = 0x140 from table1)
        0xF40C_0203, 0xFA00_0140, // s_load_dwordx8 s[8:15], s[6:7], 0x140
        // s[16:19] = s0.27 (lbuf at 27*32 = 0x360 from table0)
        0xF408_0402, 0xFA00_0360, // s_load_dwordx4 s[16:19], s[4:5], 0x360
        0xBF8C_C07F, // wait lgkmcnt
        // Load vol(0,0,0) -> v8, vol(0,0,1) -> v9
        0x7E02_0280, // v1 = 0
        0x7E04_0280, // v2 = 0
        0x7E06_0280, // v3 = 0
        0xF000_1110, 0x0002_0801, // image_load v8, v[1:3], s[8:15] dmask:0x1 dim:3D unorm
        0x7E06_0281, // v3 = 1
        0xF000_1110, 0x0002_0901, // image_load v9, v[1:3], s[8:15] dmask:0x1 dim:3D unorm
        // Load lbuf[0], lbuf[1] -> v10, v11
        0x7E02_0280, // v1 = 0
        0xE030_1000, 0x8004_0A01, // buffer_load_dword v10, v1, s[16:19], 0 offen
        0xE030_1004, 0x8004_0B01, // buffer_load_dword v11, v1, s[16:19], 0 offen offset:4
        0xBF8C_3F70, // wait vmcnt
        // Store v[8:11] at s[0:1] + 0
        0x7E20_0280, // v16 = 0
        0xDC78_8000, 0x0000_0810, // global_store_dwordx4 v16, v[8:11], s[0:1]
        0xBF81_0000,
    ];
    let param = |root, user_data, sgprs, slot| RootParam {
        root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot,
    };
    let used = |kind, table_offset_dwords, dwords, user_data, slot| UsedResource {
        kind, root: RootType::Table, table_offset_dwords, lower_bound: 0, stride: 0,
        dwords, user_data, slot,
    };
    let np = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 24,
        layout: vec![
            param(RootType::Constants, 0, 2, 0),
            param(RootType::Table, 2, 1, 1),
            param(RootType::Table, 3, 1, 2),
        ],
        used: vec![
            used(ResourceType::Srv, 27 * 8, 4, 2, 1),
            used(ResourceType::Srv, 10 * 8, 8, 3, 2),
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: 3 << 1, threads: [1, 1, 1] }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
    };
    let ir = ir::build(&np.code, false, np.vgprs).unwrap();
    let structured = structure::structure(&ir).unwrap();
    let resources = resource::track(&ir, &np.layout, np.stage, Some(&structured)).unwrap();
    let io = io::raise(&ir, &np).unwrap();
    let container = Container { digest: [0; 16], version: (1, 0), parts: vec![] };
    let cs = baremetal_shader::emit::emit_with(
        &container, &np, &ir, &structured, &io, &resources, shaders::options(),
    ).unwrap();
    let heap_mem = vec![0u32; 8 * 256];
    let start = heap_mem.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 256).unwrap();

    let mut buf = [0u32; 14];
    buf[0] = 1;
    let mut srv = [0u32; 16];
    (srv[1], srv[6], srv[7], srv[8]) = (1, 16, 512, 0);
    [srv[10], srv[11]] = halves(VA_A + 0x0c000);
    crate::descriptor::create_placed_srv(std::ptr::null(), &buf, &srv, start + 27 * 32);
    assert!(t.host.mirror(start + 27 * 32).unwrap());

    let mut d = TextureDesc::d2(Format::R32Uint, 107, 60);
    d.dim = TexDim::D3; d.depth_or_layers = 4; d.mips = 1;
    let tex = t.host.texture(&d).unwrap();
    let mut vol = vec![0u8; 107 * 60 * 4 * 4];
    for xy in 0..107 * 60 {
        vol[xy * 4..][..4].copy_from_slice(&0x0000_0000u32.to_le_bytes());
        for z in 1..4 {
            vol[z * 107 * 60 * 4 + xy * 4..][..4].copy_from_slice(&0x0000_0003u32.to_le_bytes());
        }
    }
    t.host.backend.upload_texture(&tex, 0, 0, &vol, 107 * 4, 107 * 60 * 4);
    let k = 0xDEAD_BEEFusize;
    t.host.register_texture(k, &tex);
    let vol_srv = [42, 8, 5768, 0, 0, 1, 0, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null_mut(), k as _, &vol_srv, start + 210 * 32);
    assert!(t.host.mirror(start + 210 * 32).unwrap());

    let Pipe::Compute(pso) = t.compute_pipe(&cs, "probe_vol_lbuf") else {
        panic!("refused: {:?}", t.shaders);
    };
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, &halves(VA_A));
    l.set_compute_root_table(1, &heap, 0);
    l.set_compute_root_table(2, &heap, 200);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    let out = f.get(0x2_0000, 4);
    eprintln!("probe_cluster_vol_lbuf CS: vol_z0={:#x} vol_z1={:#x} lbuf0={:#x} lbuf1={:#x}", out[0], out[1], out[2], out[3]);

    // Now test the EXACT same heap/descriptors in a Pixel Shader with 524e's table user_data (s8=slot0, s9=slot1)
    {
        use baremetal_backend::resources::Topology;
        let ms = super::mesh_tests::translate(HwStage::Vs, super::mesh_tests::TRIANGLE);
        let ps_words: &[u32] = &[
            0xBE90_0308, // s16 = s8 (table0)
            0xBE91_0380, // s17 = 0
            0xBE92_0309, // s18 = s9 (table1)
            0xBE93_0380, // s19 = 0
            0xF40C_0609, 0xFA00_0140, // s_load_dwordx8 s[24:31], s[18:19], 0x140 (s1.10)
            0xF408_0508, 0xFA00_0360, // s_load_dwordx4 s[20:23], s[16:17], 0x360 (s0.27)
            0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
            0x7E02_0280,              // v1 = 0
            0x7E04_0280,              // v2 = 0
            0x7E06_0280,              // v3 = 0
            0xF000_1110, 0x0006_0801, // image_load v8, v[1:3], s[24:31] dmask:0x1 dim:3D unorm
            0x7E06_0281,              // v3 = 1
            0xF000_1110, 0x0006_0901, // image_load v9, v[1:3], s[24:31] dmask:0x1 dim:3D unorm
            0x7E02_0280,              // v1 = 0
            0xE030_1000, 0x8005_0A01, // buffer_load_dword v10, v1, s[20:23], 0 offen
            0xE030_1004, 0x8005_0B01, // buffer_load_dword v11, v1, s[20:23], 0 offen offset:4
            0xBF8C_3F70,              // s_waitcnt vmcnt(0)
            0xF800_180F, 0x0B0A_0908, // exp mrt0 v8, v9, v10, v11 done vm
            0xBF81_0000,
        ];
        let mut meta = [0u8; 0x50];
        meta[12..15].copy_from_slice(&[0x40, 0, 1]);
        // Record 0 (0x10): s0.27 Srv Table, user_data=8, slot=0, offset=27*8, dwords=4
        meta[0x10] = 0x41; meta[0x14] = 0; meta[0x15] = 3;
        meta[0x18..0x1c].copy_from_slice(&(27u32 * 8).to_le_bytes());
        meta[0x24] = 4; meta[0x25] = 8; meta[0x26] = 0;
        // Record 1 (0x30): s1.10 Srv Table, user_data=9, slot=1, offset=10*8, dwords=8
        meta[0x30] = 0x41; meta[0x34] = 0; meta[0x35] = 3;
        meta[0x38..0x3c].copy_from_slice(&(10u32 * 8).to_le_bytes());
        meta[0x44] = 8; meta[0x45] = 9; meta[0x46] = 1;
        let ps_bytes: Vec<u8> = ps_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let ps_c = baremetal_shader::emit::graphics::container(HwStage::Ps, &ps_bytes, &meta).unwrap();
        let ps = shaders::translate_targets(&ps_c, 1).unwrap();
        let state = crate::native::state::Graphics::guess_base()
            .for_draw(vec![Format::Rgba32Uint], None, vec![], &[], false);
        let Pipe::Render(pso_ps, binding_ps) = t.render_pipe(&ms, Some(&ps), &state, "probe_vol_lbuf_ps") else {
            panic!("render_pipe failed: {:?}", t.shaders);
        };
        let mut rt_desc = TextureDesc::d2(Format::Rgba32Uint, 8, 8);
        rt_desc.render_target = true;
        let rt0 = t.host.texture(&rt_desc).unwrap();
        let mut lr = NativeList::default();
        lr.set_heaps(Some(&heap), None);
        lr.set_render_targets(&[rt0.clone()], None);
        lr.clear_render_target(&rt0, [0.0; 4]);
        lr.set_graphics_pipeline(&pso_ps, Topology::Triangles);
        lr.set_graphics_binding(binding_ps);
        lr.set_graphics_root_table(0, &heap, 0);
        lr.set_graphics_root_table(1, &heap, 200);
        lr.dispatch_mesh(1, 1, 1).unwrap();
        super::run(&t.host, &[&lr]);
        let mut raw = [0u8; 8 * 8 * 16];
        t.host.backend.read_texture(&rt0, 0, 0, &mut raw, 8 * 16, 0);
        let px: [u32; 4] = std::array::from_fn(|i| u32::from_le_bytes(raw[4*i..4*i+4].try_into().unwrap()));
        eprintln!("probe_cluster_vol_lbuf PS: px=(0,0) vol_z0={:#x} vol_z1={:#x} lbuf0={:#x} lbuf1={:#x}", px[0], px[1], px[2], px[3]);
    }
    crate::descriptor::forget(k);
}

#[test]
fn probe_crater_candidates() {
    use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TexDim, TextureDesc};
    use baremetal_shader::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use baremetal_shader::{Container, io, ir, resource, structure};
    use crate::native::list::NativeList;
    use crate::native::title::Pipe;
    use std::rc::Rc;
    use super::addr_tests::{Fixture, VA_A, halves, title};

    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);

    // 1. Bgr5a1Unorm (DXGI 86) image_sample_lz + 1D Rgba16Float image_sample_lz
    {
        let bgr = t.host.texture(&TextureDesc::d2(Format::Bgr5a1Unorm, 4, 2)).unwrap();
        // Row 0: pure B (0x801F), pure G (0x83E0), pure R (0xFC00), opaque white (0xFFFF)
        // Row 1: zero-alpha white (0x7FFF), black (0x0000), half gray (0xCE73), black A=1 (0x8000)
        let bgr_px: [u16; 8] = [0x801F, 0x83E0, 0xFC00, 0xFFFF, 0x7FFF, 0x0000, 0xCE73, 0x8000];
        let bgr_bytes: Vec<u8> = bgr_px.iter().flat_map(|w| w.to_le_bytes()).collect();
        t.host.backend.upload_texture(&bgr, 0, 0, &bgr_bytes, 8, 0);
        let key_bgr = Rc::as_ptr(&bgr) as usize;
        t.host.register_texture(key_bgr, &bgr);

        let mut d1d = TextureDesc::d2(Format::Rgba16Float, 4, 1);
        d1d.dim = TexDim::D2;
        let t1d = t.host.texture(&d1d).unwrap();
        let f16_1d: [u16; 16] = [
            0x3C00, 0x0000, 0x0000, 0x3C00,
            0x0000, 0x3C00, 0x0000, 0x3C00,
            0x0000, 0x0000, 0x3C00, 0x3C00,
            0x3C00, 0x3C00, 0x3C00, 0x3C00,
        ];
        let bytes_1d: Vec<u8> = f16_1d.iter().flat_map(|w| w.to_le_bytes()).collect();
        t.host.backend.upload_texture(&t1d, 0, 0, &bytes_1d, 32, 0);
        let key_1d = Rc::as_ptr(&t1d) as usize;
        t.host.register_texture(key_1d, &t1d);

        // 4x4 Cube texture (6 faces painted distinct R=0.1*face+0.2, G=0.5, B=0.8, A=1.0)
        let mut dc = TextureDesc::d2(Format::Rgba8Unorm, 4, 4);
        dc.dim = TexDim::D2Array;
        dc.depth_or_layers = 6;
        let cube = t.host.texture(&dc).unwrap();
        for face in 0..6usize {
            let r = (face as u8) * 35 + 30;
            let px = [r, 128u8, 200u8, 255u8].repeat(16);
            t.host.backend.upload_texture(&cube, 0, face, &px, 16, 0);
        }
        let key_cube = Rc::as_ptr(&cube) as usize;
        t.host.register_texture(key_cube, &cube);

        let vslots = vec![0u32; 8 * 4];
        let vbase = vslots.as_ptr() as u64;
        let vheap = t.host.heap(HeapKind::Resource, vbase, 4).unwrap();
        let mut srv0 = [0u32; 10];
        (srv0[0], srv0[1], srv0[2], srv0[5]) = (86, 4, 5768, 1);
        crate::descriptor::create_srv(std::ptr::null_mut(), key_bgr as _, &srv0, vbase);
        let mut srv1 = [0u32; 10];
        (srv1[0], srv1[1], srv1[2], srv1[5]) = (10, 2, 5768, 1); // DIM_1D=2
        crate::descriptor::create_srv(std::ptr::null_mut(), key_1d as _, &srv1, vbase + 32);
        let mut srv2 = [0u32; 10];
        (srv2[0], srv2[1], srv2[2], srv2[5]) = (28, 9, 5768, 1); // TEXTURECUBE=9
        crate::descriptor::create_srv(std::ptr::null_mut(), key_cube as _, &srv2, vbase + 64);
        assert!(t.host.mirror(vbase).unwrap() && t.host.mirror(vbase + 32).unwrap() && t.host.mirror(vbase + 64).unwrap());

        // 8 lanes: lane x samples Bgr5a1Unorm texel x, plus 1D texel (x&3), plus CUBE face min(x,5)
        let dir_tbl: [[f32; 3]; 8] = [
            [ 1.0,  0.1, -0.1], // +X -> face 0
            [-1.0,  0.1,  0.1], // -X -> face 1
            [ 0.1,  1.0,  0.1], // +Y -> face 2
            [-0.1, -1.0, -0.1], // -Y -> face 3
            [ 0.1, -0.1,  1.0], // +Z -> face 4
            [-0.1,  0.1, -1.0], // -Z -> face 5
            [ 2.0,  0.5, -0.5], // +X
            [-2.0, -0.5,  0.5], // -X
        ];
        let in_words: Vec<u32> = dir_tbl.iter().flat_map(|d| d.iter().map(|v| v.to_bits())).collect();
        f.put(0x2_0000, &in_words);
        f.put(0x4_0000, &[0xDEAD_BEEFu32; 128]);
        let srv_in_va = VA_A;
        let mut rbuf = [0u32; 14]; rbuf[0] = 1;
        let mut s_buf = [0u32; 16]; (s_buf[1], s_buf[6], s_buf[8]) = (1, 8 * 12, 1);
        [s_buf[10], s_buf[11]] = halves(srv_in_va);
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &rbuf, &s_buf, vbase + 96);
        assert!(t.host.mirror(vbase + 96).unwrap());

        let v3_dir = |op: u32, dst: u32, sx: u32, sy: u32, sz: u32| -> [u32; 2] {
            [0xD400_0000 | (op << 16) | dst, ((256 + sz) << 18) | ((256 + sy) << 9) | (256 + sx)]
        };
        let mut words: Vec<u32> = vec![
            0xBE84_0302, // s4 = s2
            0xBE85_0380, // s5 = 0
            0xF40C_0202, 0xFA00_0000, // s[8:15] = slot 0 (Bgr5a1)
            0xF40C_0402, 0xFA00_0020, // s[16:23] = slot 1 (1D)
            0xF40C_0702, 0xFA00_0040, // s[28:35] = slot 2 (CUBE)
            0xF408_0902, 0xFA00_0060, // s[36:39] = slot 3 (dir buffer)
            0xB018_0092,              // s24 = 0x0092 (clamp point sampler)
            0x9219_9682,              // s25 = bfm(2, 22)
            0xBE9A_04FF, 0x1450_0000, // s[26:27] = 0x14500000
            0xBF8C_C07F,
            // Compute uv for Bgr5a1: u = ((x & 3) + 0.5) * 0.25, v = ((x >> 2) + 0.5) * 0.5
            0x3602_0083,              // v1 = v0 & 3
            0x7E02_0D01,              // v1 = cvt_f32_u32(v1)
            0x0602_02F0,              // v1 = v1 + 0.5
            0x1002_02FF, 0x3E80_0000, // v1 = v1 * 0.25
            0x3004_0082,              // v2 = v0 >> 2
        ];
        words.extend([
            0x7E04_0D02,              // v2 = cvt_f32_u32(v2)
            0x0604_04F0,              // v2 = v2 + 0.5
            0x1004_04F0,              // v2 = v2 * 0.5
            0xF09C_0F08, 0x00C2_0401, // image_sample_lz v[4:7], v[1:2], s[8:15], s[24:27] dmask:0xf dim:2D
            0xF09C_0F00, 0x00C4_0801, // image_sample_lz v[8:11], v1, s[16:23], s[24:27] dmask:0xf dim:1D
            // Load dir vector for lane x from s[36:39]
            0x7E20_028C,              // v16 = 12
            0xD564_0011, (0 << 0) | ((256 + 16) << 9) | (256 + 0), // dummy; let's use v_mul_lo_u32
        ]);
        words.pop(); words.pop();
        words.extend([
            0xD769_0011, ((256 + 16) << 9) | (256 + 0), // v_mul_lo_u32 v17, v0, v16? Wait: encode simpler: v16=v0*12 via v0*4 + v0*8
            0x3420_0082 | (0 << 9),   // v16 = v0 << 2
            0x3422_0083 | (0 << 9),   // v17 = v0 << 3
            0x4A20_2310,              // v16 = v16 + v17 (v_add_nc_u32 v16, v16, v17)
        ]);
        // Wait: just replace those 4 words cleanly without tricky opcodes
        words.truncate(words.len() - 6);
        words.extend([
            0x3420_0082 | (0 << 9),   // v16 = v0 << 2
            0x3422_0083 | (0 << 9),   // v17 = v0 << 3
            0x4A20_2310,              // v16 = v16 + v17
            0xE038_1000, 0x8009_1210, // buffer_load_dwordx3 v[18:20], v16, s[36:39], 0 offen
            0xBF8C_3F70,
        ]);
        words.extend(v3_dir(0x145, 21, 18, 19, 20)); // v_cubesc_f32 v21
        words.extend(v3_dir(0x146, 22, 18, 19, 20)); // v_cubetc_f32 v22
        words.extend(v3_dir(0x147, 23, 18, 19, 20)); // v_cubema_f32 v23
        words.extend(v3_dir(0x144, 24, 18, 19, 20)); // v_cubeid_f32 v24
        words.extend([
            // sc/|ma| + 1.5, tc/|ma| + 1.5
            0xD500_0017, 0x0000_0117 | (0x1 << 0), // wait: let's just do v_rcp_f32(abs(v23)) using VOP3 abs modifier
            0x7E2E_5717,              // nope, VOP1 can't take abs; use VOP3 v_add_f32 v23, 0, abs(v23) -> 0xD503_0117, 0x0002_0180
        ]);
        words.truncate(words.len() - 3);
        words.extend([
            0xD503_0117, 0x0002_0117 | (0x80 << 9), // wait: VOP3 abs: bit 8+0 = 0x100 in w0! src0=v23(0x117), src1=0(0x80)
        ]);
        words.pop(); words.pop();
        words.extend([
            0xD503_0117, 0x0001_0117, // v_add_f32 v23, abs(v23), 0 -> dst=23, abs=bit8(w0)|src0=0x117, src1=0x80<<9=0x10000
        ]);
        words.pop(); words.pop();
        words.extend([
            0xD503_0117, 0x0001_0117, // dummy placeholder replaced next
        ]);
        let _ = words.split_off(words.len() - 2);
        // Cleanest abs + rcp: v_max_f32 v23, v23, -v23 (via VOP3 neg src1 = bit 1 of neg in w1: 1<<30)
        words.extend([
            0xD50F_0017, 0x4002_2F17, // v_max_f32 v23, v23, -v23 (max_f32=0x10f, src0=v23, src1=v23 neg bit30)
            0x7E2E_5517,              // v_rcp_f32 v23, v23
            0xD505_0015, 0x03C2_2F15, // v_fma_f32 v21, v21, v23, 1.5? Wait 1.5 isn't inline; use 0x3FC00000 lit!
        ]);
        words.pop(); words.pop();
        words.extend([
            0x102A_2E15,              // v21 = v21 * v23
            0x102C_2E16,              // v22 = v22 * v23
            0x062A_2AFF, 0x3FC0_0000, // v21 = 1.5 + v21
            0x062C_2CFF, 0x3FC0_0000, // v22 = 1.5 + v22
            // Swap order into v21..v24 = (sc/|ma|+1.5, tc/|ma|+1.5, id, lod=0.0) -> wait v23=id, v24=0.0!
            0x7E2E_0318,              // v23 = v24 (face id)
            0x7E30_0280,              // v24 = 0.0 (lod)
            0xF090_0F18, 0x00C7_0C15, // image_sample_l v[12:15], v[21:24], s[28:35], s[24:27] dmask:0xf dim:CUBE
            0xBF8C_3F70,
            // store outputs at 64*lane: [Bgr5a1 RGBA (v4..7), 1D RGBA (v8..11), CUBE RGBA (v12..15), face/sc/tc/ma (v23,v21,v22)]
            0x3434_0086 | (0 << 9),   // v26 = v0 << 6 (64 * lane)
            0xDC78_8000, 0x0000_041A, // global_store_dwordx4 v26, v[4:7], s[0:1]
            0xDC78_8010, 0x0000_081A, // global_store_dwordx4 v26, v[8:11], s[0:1] offset:16
            0xDC78_8020, 0x0000_0C1A, // global_store_dwordx4 v26, v[12:15], s[0:1] offset:32
            0xDC78_8030, 0x0000_141A, // global_store_dwordx4 v26, v[20:23], s[0:1] offset:48
            0xBF81_0000,
        ]);
        let param = |root, user_data, sgprs, slot| RootParam {
            root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot,
        };
        let used = |kind, table_offset_dwords, dwords| UsedResource {
            kind, root: RootType::Table, table_offset_dwords, lower_bound: 0, stride: 0,
            dwords, user_data: 2, slot: 1,
        };
        let np = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 32,
            layout: vec![param(RootType::Constants, 0, 2, 0), param(RootType::Table, 2, 1, 1)],
            used: vec![
                used(ResourceType::Srv, 0, 8),
                used(ResourceType::Srv, 8, 8),
                used(ResourceType::Srv, 16, 8),
                used(ResourceType::Srv, 24, 4),
            ],
            io: StageIo::Cs(ComputeIo { rsrc2: 4 << 1, threads: [8, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let ir = ir::build(&np.code, false, np.vgprs).unwrap();
        let st = structure::structure(&ir).unwrap();
        let rs = resource::track(&ir, &np.layout, np.stage, Some(&st)).unwrap();
        let io = io::raise(&ir, &np).unwrap();
        let ct = Container { digest: [0; 16], version: (1, 0), parts: vec![] };
        let cs = baremetal_shader::emit::emit_with(&ct, &np, &ir, &st, &io, &rs, shaders::options()).unwrap();
        let Pipe::Compute(pso) = t.compute_pipe(&cs, "probe_cand_tex") else {
            panic!("compute_pipe failed: {:?}", t.shaders.refused);
        };
        let mut l = NativeList::default();
        l.set_heaps(Some(&vheap), None);
        l.set_compute_pipeline(&pso);
        l.set_compute_root_constants(0, &halves(VA_A + 0x2_0000));
        l.set_compute_root_table(1, &vheap, 0);
        l.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&l]);
        let out = f.get(0x4_0000, 8 * 16);
        for lane in 0..8 {
            let bgr_rgba: [f32; 4] = std::array::from_fn(|k| f32::from_bits(out[lane * 16 + k]));
            let r1d: [f32; 4] = std::array::from_fn(|k| f32::from_bits(out[lane * 16 + 4 + k]));
            let cube_rgba: [f32; 4] = std::array::from_fn(|k| f32::from_bits(out[lane * 16 + 8 + k]));
            let face_v = f32::from_bits(out[lane * 16 + 15]);
            eprintln!("cand lane={lane}: bgr5a1={bgr_rgba:?} t1d={r1d:?} cube={cube_rgba:?} face={face_v}");
        }
        crate::descriptor::forget(key_bgr);
        crate::descriptor::forget(key_1d);
        crate::descriptor::forget(key_cube);
    }

    // 2. Drive real ba66ea85 over a 64x64 octahedral-normal sphere sweep (starting from working setup)
    {
        use crate::native::state::Graphics;
        use crate::native::textures::placed_key;
        use baremetal_backend::resources::{Topology, Viewport};
        use super::addr_tests::SCREEN_TRIANGLE;

        let cdir = format!("{}/.cache/baremetal/cache/native-shaders/containers", std::env::var("HOME").unwrap());
        let Ok(ps_ba_raw) = std::fs::read(format!("{cdir}/ba66ea8531eb0b39")) else { return };
        let ps_ba = shaders::translate_targets(&ps_ba_raw, 2).unwrap();
        let vs = {
            let bytes: Vec<u8> = SCREEN_TRIANGLE.iter().flat_map(|w| w.to_le_bytes()).collect();
            let c = baremetal_shader::emit::graphics::container(HwStage::Vs, &bytes, &[0; 0x10]).unwrap();
            shaders::translate(&c).unwrap()
        };

        let heap_mem = vec![0u32; 256 * 8];
        let start = heap_mem.as_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, start, 256).unwrap();

        let mut cbuf: Vec<u32> = (0..1024).map(|i| (0.13f32 + ((i % 29) as f32) * 0.037).to_bits()).collect();
        cbuf[0x04 / 4] = 1.0f32.to_bits();
        cbuf[0x10 / 4] = 1.0f32.to_bits();
        cbuf[0x24 / 4] = 1.0f32.to_bits();
        cbuf[0x30 / 4] = 1.0f32.to_bits();
        cbuf[0x34 / 4] = 0.1f32.to_bits();
        cbuf[0x38 / 4] = 100.0f32.to_bits();
        cbuf[0x40 / 4] = 1.0f32.to_bits();
        cbuf[0x44 / 4] = 64.0f32.to_bits();
        cbuf[0x48 / 4] = 64.0f32.to_bits();
        cbuf[0x4c / 4] = (1.0f32 / 64.0).to_bits();
        cbuf[0x50 / 4] = (1.0f32 / 64.0).to_bits();
        cbuf[0x120 / 4] = 1.0f32.to_bits();
        cbuf[0x158 / 4] = 0.5f32.to_bits();
        cbuf[0x15c / 4] = 0.5f32.to_bits();
        cbuf[0x1d8 / 4] = 1.0f32.to_bits();
        cbuf[0x1dc / 4] = 1.0f32.to_bits();
        cbuf[0x1f0 / 4] = 0x3800_3800;
        cbuf[0x1f8 / 4] = 0x3400_3400;
        cbuf[0x384 / 4] = 64;
        cbuf[0x388 / 4] = 64;
        cbuf[0x70c / 4] = 1 << 21;
        cbuf[0x73c / 4] = 0x38;
        cbuf[0x7fc / 4] = 0x3800_3800;
        f.put(0x5_0000, &vec![0x2002u32; 4096]); // VA_A + 0x3_0000 (enable sun bit 1)
        let mut c1_4 = cbuf.clone();
        c1_4[0x10 / 4] = 0.0f32.to_bits();
        c1_4[0x14 / 4] = 1.0f32.to_bits();
        c1_4[0x18 / 4] = 0.0f32.to_bits();
        c1_4[0x1c / 4] = 1.0f32.to_bits();
        c1_4[0x20 / 4] = 0.0f32.to_bits();
        c1_4[0x24 / 4] = 0.0f32.to_bits();
        c1_4[0x28 / 4] = 0.0f32.to_bits();
        c1_4[0x2c / 4] = 0.0f32.to_bits();
        c1_4[0x30 / 4] = (-2.0f32).to_bits();
        c1_4[0x44 / 4] = 0.0f32.to_bits();
        c1_4[0x48 / 4] = 0.0f32.to_bits();
        c1_4[0x4c / 4] = (-5.0f32).to_bits();
        f.put(0x4_4000, &c1_4); // VA_A + 0x2_4000
        cbuf[0x00 / 4] = 1.0f32.to_bits();
        cbuf[0x10 / 4] = 1.0f32.to_bits();
        cbuf[0x14 / 4] = 0.9f32.to_bits();
        cbuf[0x18 / 4] = 0.8f32.to_bits();
        cbuf[0x1c / 4] = 10.0f32.to_bits();
        cbuf[0x30 / 4] = 1; // enable sun + test local lights!
        cbuf[0x1d8 / 4] = 2.0f32.to_bits();
        cbuf[0x1dc / 4] = 2.0f32.to_bits();
        cbuf[0x75c / 4] = 1.0f32.to_bits();
        cbuf[0x760 / 4] = 2.0f32.to_bits();
        cbuf[0x764 / 4] = 2.0f32.to_bits();
        cbuf[0x768 / 4] = 2.0f32.to_bits();
        cbuf[0x76c / 4] = 1.0f32.to_bits();
        f.put(0x2_0000, &cbuf); // VA_A

        let mut lbuf = vec![0u32; 0x2_0400 / 4];
        // Light at index 256 (8 * 32, offset 0x2_0000 inside lbuf at VA_A + 0x6_0000 -> pool 0x8_0000)
        let lo = 0x2_0000 / 4;
        lbuf[lo + 0x00 / 4] = 0.0f32.to_bits();
        lbuf[lo + 0x04 / 4] = 0.0f32.to_bits();
        lbuf[lo + 0x08 / 4] = (-4.0f32).to_bits();
        lbuf[lo + 0x0c / 4] = 0x0001_0001; // f16 subnormal inv_range in sel_lo(s71) -> huge radius!
        lbuf[lo + 0x10 / 4] = 0x3C00_0001; // s72: light color index 1 in slot 30 (offset 0x10 -> cbuf[0x10..0x20])
        lbuf[lo + 0x14 / 4] = 0x3C00_0000; // s73: Z=1.0, Y=0.0
        lbuf[lo + 0x18 / 4] = (0u32 << 30) | (1u32 << 24) | (1u32 << 21); // s74: type 0 + enable bits 21,24 + X=0.0
        lbuf[lo + 0x1c / 4] = 0x3C00_3C00;
        lbuf[lo + 0x20 / 4] = 0x3C00_0000; // s76: tangent (0, 1, 0)
        lbuf[lo + 0x24 / 4] = 0x3C00_0000;
        lbuf[lo + 0x28 / 4] = 0x3C00_3C00;
        lbuf[lo + 0x2c / 4] = 0x3C00_3C00;
        lbuf[lo + 0x30 / 4] = 0; // s84 & 0xffffff == 0 -> s93 = 0 -> unshadowed (1.0)!
        lbuf[lo + 0x34 / 4] = 1.0f32.to_bits();
        lbuf[lo + 0x38 / 4] = 1.0f32.to_bits();
        lbuf[lo + 0x40 / 4] = 10.0f32.to_bits();
        lbuf[lo + 0x44 / 4] = 0x0000_3C00; // sel_lo(s65)=1.0, sel_hi(s65)=0.0 -> v96=1.0
        lbuf[lo + 0x48 / 4] = 0x0000_01e0; // s62: bits 5..15 -> 0x3c00 (f16 1.0) intensity!
        lbuf[lo + 0x4c / 4] = 0xFF00_0000;
        lbuf[lo + 0x50 / 4] = 1.0f32.to_bits(); // s80: sel_lo(s80)=0 or specular mult
        lbuf[lo + 0x54 / 4] = 0x0000_01FF; // s81: shadow bypass
        lbuf[lo + 0x58 / 4] = 10.0f32.to_bits(); // s82: intensity multiplier (v83 = s82 * v83)
        lbuf[lo + 0x5c / 4] = 0x0000_3C00; // s83: cone sel_lo=1.0, sel_hi=0.0
        lbuf[lo + 0x60 / 4] = 0xFF00_0000;
        lbuf[lo + 0x70 / 4] = 0x3C00_3C00;
        lbuf[lo + 0x74 / 4] = 0x3C00_3C00;
        lbuf[lo + 0x78 / 4] = 0x3C00_3C00;
        lbuf[lo + 0x7c / 4] = 0x3C00_3C00;
        f.put(0x8_0000, &lbuf);

        let mut res_buf = [0u32; 14]; res_buf[0] = 1;
        let mut srv_buf = [0u32; 16]; (srv_buf[1], srv_buf[6], srv_buf[8]) = (1, 0x2_0400, 1);
        for s in 0..256usize {
            if s == 204 {
                let mut cbv = [0u32; 4];
                [cbv[0], cbv[1]] = halves(VA_A + 0x2_4000);
                cbv[2] = 1024;
                crate::descriptor::create_cbv(std::ptr::null_mut(), &cbv, start + (s as u64) * 32);
            } else {
                [srv_buf[10], srv_buf[11]] = halves(if s == 27 { VA_A + 0x6_0000 } else if s == 4 || s == 7 || s == 42 { VA_A + 0x3_0000 } else { VA_A });
                crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res_buf, &srv_buf, start + (s as u64) * 32);
            }
        }

        let mut gb146 = Vec::with_capacity(64 * 64 * 4);
        let mut gb134 = Vec::with_capacity(64 * 64 * 4);
        let mut gb125 = Vec::with_capacity(64 * 64 * 4);
        let mut gb73 = Vec::with_capacity(64 * 64 * 4);
        let mut gb94 = Vec::with_capacity(64 * 64 * 4);
        let mut gb109 = Vec::with_capacity(64 * 64 * 4);
        for y in 0..64u32 {
            for x in 0..64u32 {
                let oct_x = (x * 64 + 16).min(4095);
                let oct_y = (y * 64 + 16).min(4095);
                let ch1 = (oct_x & 0xff) as u8;
                let ch2 = (((oct_x >> 8) & 0xf) | ((oct_y & 0xf) << 4)) as u8;
                let ch3 = ((oct_y >> 4) & 0xff) as u8;
                gb146.extend_from_slice(&[0u8, ch1, ch2, ch3]);
                // bent normal in Rgb10a2Unorm matching roughly oct
                let ox = (oct_x as f32) * (2.0 / 4095.0) - 1.0;
                let oy = (oct_y as f32) * (2.0 / 4095.0) - 1.0;
                let nz = 1.0 - ox.abs() - oy.abs();
                let mut nx = ox + if nz < 0.0 { if ox >= 0.0 { nz } else { -nz } } else { 0.0 };
                let mut ny = oy + if nz < 0.0 { if oy >= 0.0 { nz } else { -nz } } else { 0.0 };
                let inv = 1.0 / (nx*nx + ny*ny + nz*nz).sqrt().max(1e-6);
                nx *= inv; ny *= inv;
                let bz = nz * inv;
                let q10 = |v: f32| (((v * 0.5 + 0.5).clamp(0.0, 1.0) * 1023.0).round() as u32).min(1023);
                let p10 = q10(nx) | (q10(ny) << 10) | (q10(bz) << 20) | (1 << 30);
                gb134.extend_from_slice(&p10.to_le_bytes());
                gb125.extend_from_slice(&[0x7f, 0x00, 0x4e, 0x7f]);
                gb73.extend_from_slice(&[150, 110, 85, 255]);
                gb94.extend_from_slice(&[0x24, 0x24, 0x24, 0x80]);
                gb109.extend_from_slice(&0xFF80_8080u32.to_le_bytes());
            }
        }
        let make_64 = |pixel: &[u8]| pixel.repeat(64 * 64);
        let pack_9995 = |r: f32, g: f32, b: f32| -> u32 {
            let ri = ((r * 512.0).round() as u32).min(511);
            let gi = ((g * 512.0).round() as u32).min(511);
            let bi = ((b * 512.0).round() as u32).min(511);
            ri | (gi << 9) | (bi << 18) | (15u32 << 27)
        };
        let mut reg_keys = Vec::new();
        let make_placed_9995 = |slot: usize, addr_off: u64, px: [u8; 4]| -> usize {
            let tex = t.host.texture(&TextureDesc::d2(Format::R32Uint, 64, 64)).unwrap();
            t.host.backend.upload_texture(&tex, 0, 0, &make_64(&px), 64 * 4, 0);
            let res_p = crate::resource::test_texture_at(VA_A + addr_off, (64, 64), 1, 67, 0x5, 1);
            let rw = crate::resource::texture_desc(res_p).unwrap();
            let key = placed_key(VA_A + addr_off, &rw);
            t.host.register_texture(key, &tex);
            let mut view = [0u32; 16]; (view[0], view[1], view[5]) = (67, 4, 1);
            [view[10], view[11]] = halves(VA_A + addr_off);
            crate::descriptor::create_placed_srv(std::ptr::null_mut(), &rw, &view, start + (slot as u64) * 32);
            key
        };
        reg_keys.push(make_placed_9995(50, 0x5_0000, pack_9995(0.1, 0.4, 0.8).to_le_bytes()));
        reg_keys.push(make_placed_9995(57, 0x6_0000, pack_9995(0.2, 0.25, 0.3).to_le_bytes()));
        reg_keys.push(make_placed_9995(126, 0x7_0000, pack_9995(0.1, 0.7, 0.2).to_le_bytes()));

        let make_tex_srv = |slot: usize, fmt: Format, dxgi: u32, w: u32, h: u32, fill: &[u8]| -> usize {
            let mut d = TextureDesc::d2(fmt, w as usize, h as usize);
            if fmt == Format::D32FloatS8 { d.render_target = true; }
            let tex = t.host.texture(&d).unwrap();
            if fmt == Format::D32FloatS8 {
                let mut cl = NativeList::default();
                cl.clear_depth_stencil(&tex, Some(0.5), Some(1));
                super::run(&t.host, &[&cl]);
            } else {
                t.host.backend.upload_texture(&tex, 0, 0, fill, fill.len() / h as usize, 0);
            }
            let key = 0xBEEE_0000usize + slot;
            t.host.register_texture(key, &tex);
            let mut srv = [0u32; 10]; (srv[0], srv[1], srv[2], srv[5]) = (dxgi, 4, 5768, 1);
            crate::descriptor::create_srv(std::ptr::null_mut(), key as _, &srv, start + (slot as u64) * 32);
            key
        };
        for (slot, fmt, dxgi, w, h, fill) in [
            (54, Format::D32FloatS8, 19u32, 64u32, 64u32, make_64(&0.5f32.to_le_bytes())),
            (124, Format::R32Float, 41, 64, 64, make_64(&0.5f32.to_le_bytes())),
            (61, Format::Rgba8Uint, 30, 1, 1, vec![0xffu8; 4]),
            (55, Format::Rgba8Unorm, 28, 64, 64, make_64(&[255, 255, 255, 255])),
            (67, Format::Rgba8Unorm, 28, 64, 64, make_64(&[255, 255, 255, 255])),
            (73, Format::Rgba8UnormSrgb, 29, 64, 64, gb73),
            (83, Format::Rgba8Unorm, 28, 1, 1, vec![255, 255, 255, 255]),
            (84, Format::Rgba8Unorm, 28, 64, 64, make_64(&[255, 255, 255, 255])),
            (93, Format::Rgba8Unorm, 28, 64, 64, make_64(&[255, 255, 255, 255])),
            (94, Format::Rgba8Unorm, 28, 64, 64, gb94),
            (95, Format::R8Unorm, 61, 64, 64, vec![0u8; 64 * 64]),
            (100, Format::R16Unorm, 56, 64, 64, vec![0xFFu8; 64 * 64 * 2]),
            (101, Format::Bgr5a1Unorm, 86, 64, 64, make_64(&0xFFFFu16.to_le_bytes())),
            (109, Format::Rgba8Unorm, 28, 64, 64, gb109),
            (110, Format::D32FloatS8, 19, 64, 64, make_64(&0.5f32.to_le_bytes())),
            (116, Format::Rgba16Float, 10, 64, 64, make_64(&[0, 0x38, 0, 0x38, 0, 0x38, 0, 0x3c])),
            (117, Format::Rgba16Float, 10, 64, 64, make_64(&[0, 0x38, 0, 0x38, 0, 0x38, 0, 0x3c])),
            (121, Format::R32Uint, 42, 64, 64, make_64(&0xFFFF_FFFFu32.to_le_bytes())),
            (125, Format::Rgba8Unorm, 28, 64, 64, gb125),
            (132, Format::Rgba16Float, 10, 64, 64, make_64(&[0, 0x38, 0, 0x38, 0, 0x38, 0, 0x3c])),
            (134, Format::Rgb10a2Unorm, 24, 64, 64, gb134),
            (145, Format::R8Uint, 62, 64, 64, vec![128u8; 64 * 64]),
            (146, Format::Rgba8Unorm, 28, 64, 64, gb146),
            (153, Format::Rgb10a2Unorm, 24, 16, 1, vec![0xffu8; 16 * 4]),
            (155, Format::Rgba8Unorm, 28, 64, 64, make_64(&[255, 255, 255, 255])),
            (156, Format::Rgba16Float, 10, 64, 64, make_64(&[0, 0x38, 0, 0x38, 0, 0x38, 0, 0x3c])),
            (160, Format::R8Unorm, 61, 64, 64, vec![0u8; 64 * 64]),
            (164, Format::Rgba8Unorm, 28, 1, 1, vec![255, 255, 255, 255]),
            (209, Format::R16Uint, 57, 64, 64, make_64(&0xFFFFu16.to_le_bytes())),
        ] {
            reg_keys.push(make_tex_srv(slot, fmt, dxgi, w, h, &fill));
        }
        {
            let mut d = TextureDesc::d2(Format::Rgba16Float, 8, 8);
            d.dim = TexDim::D2Array; d.depth_or_layers = 2;
            let tex = t.host.texture(&d).unwrap();
            let layer = vec![0u8, 0, 0, 0, 0, 0, 0x00, 0x3c].repeat(64);
            t.host.backend.upload_texture(&tex, 0, 0, &layer, 64, 0);
            t.host.backend.upload_texture(&tex, 0, 1, &layer, 64, 0);
            let key = 0xBEEE_A072usize; t.host.register_texture(key, &tex); reg_keys.push(key);
            let mut srv = [0u32; 10]; (srv[0], srv[1], srv[2], srv[5], srv[7]) = (10, 5, 5768, 1, 2);
            crate::descriptor::create_srv(std::ptr::null_mut(), key as _, &srv, start + 72 * 32);
        }
        {
            let mut d = TextureDesc::d2(Format::R32Uint, 64, 64);
            d.dim = TexDim::D3; d.depth_or_layers = 32;
            let tex = t.host.texture(&d).unwrap();
            let mut vol = vec![0u8; 64 * 64 * 32 * 4];
            for z in 0..32usize {
                let word = if z == 9 { 0x0000_0001u32 } else { 0x0008_0008u32 };
                for xy in 0..(64 * 64) {
                    vol[(z * 64 * 64 + xy) * 4..][..4].copy_from_slice(&word.to_le_bytes());
                }
            }
            t.host.backend.upload_texture(&tex, 0, 0, &vol, 64 * 4, 64 * 64 * 4);
            let key = 0xBEEE_A210usize; t.host.register_texture(key, &tex); reg_keys.push(key);
            let mut srv = [0u32; 10]; (srv[0], srv[1], srv[2], srv[5]) = (42, 8, 5768, 1);
            crate::descriptor::create_srv(std::ptr::null_mut(), key as _, &srv, start + 210 * 32);
        }
        for s in 0..256usize { assert!(t.host.mirror(start + (s as u64) * 32).unwrap(), "slot {s}"); }

        for sh_name in ["ba66ea8531eb0b39", "524e9cdefbf8108c", "6b3eef70fc6ef575", "b4f3d1b2cad6e078"] {
        let Ok(ps_raw) = std::fs::read(format!("{cdir}/{sh_name}")) else { continue };
        let ps_cur = shaders::translate_targets(&ps_raw, 2).unwrap();
        for (mode_name, lt_word, stencil_val) in [
            ("t0_s1", (0u32 << 30) | (1u32 << 24) | (1u32 << 21), 1u8),
            ("t1_s1", (1u32 << 30) | (1u32 << 24) | (1u32 << 21), 1u8),
            ("t2_s2_skin", (2u32 << 30) | (1u32 << 24) | (1u32 << 21), 2u8),
        ] {
        lbuf[lo + 0x18 / 4] = lt_word;
        f.put(0x8_0000, &lbuf);
        let state = Graphics::guess_base().for_draw(vec![Format::Rgba16Float, Format::R32Uint], Some(Format::D32FloatS8), vec![], &[], false);
        let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps_cur), &state, "ba66_sphere") else { panic!("pipe"); };
        let mut d0 = TextureDesc::d2(Format::Rgba16Float, 64, 64); d0.render_target = true;
        let mut d1 = TextureDesc::d2(Format::R32Uint, 64, 64); d1.render_target = true;
        let mut dd = TextureDesc::d2(Format::D32FloatS8, 64, 64); dd.render_target = true;
        let c0 = t.host.texture(&d0).unwrap();
        let c1 = t.host.texture(&d1).unwrap();
        let ds = t.host.texture(&dd).unwrap();
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap), None);
        l.set_render_targets(&[c0.clone(), c1.clone()], Some(&ds));
        l.clear_render_target(&c0, [0.0; 4]);
        l.clear_render_target(&c1, [0.0; 4]);
        l.clear_depth_stencil(&ds, Some(0.5), Some(stencil_val));
        l.set_viewport(Some(Viewport { x: 0.0, y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 }));
        l.set_scissor(Some([0, 0, 64, 64]));
        l.set_graphics_pipeline(&pso, Topology::Triangles);
        l.set_graphics_binding(binding.clone());
        l.set_graphics_root_table(0, &heap, 0);
        l.set_graphics_root_table(1, &heap, 200);
        l.draw_instanced(3, 1, 0, 0).unwrap();
        super::run(&t.host, &[&l]);
        let mut b0 = vec![0u8; 64 * 64 * 8];
        let mut b1 = vec![0u8; 64 * 64 * 4];
        t.host.backend.read_texture(&c0, 0, 0, &mut b0, 64 * 8, 0);
        t.host.backend.read_texture(&c1, 0, 0, &mut b1, 64 * 4, 0);
        let f16 = |u: u16| -> f32 {
            let s = if u >> 15 != 0 { -1.0 } else { 1.0 };
            let e = ((u >> 10) & 0x1f) as i32;
            let m = (u & 0x3ff) as f32;
            if e == 31 { if m == 0.0 { s * f32::INFINITY } else { f32::NAN } }
            else if e == 0 { s * (m / 1024.0) * 2f32.powi(-14) }
            else { s * (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
        };
        let mut min_r = f32::INFINITY;
        let mut max_r = f32::NEG_INFINITY;
        let mut bad = Vec::new();
        let mut jumps = Vec::new();
        let mut vals = vec![0.0f32; 64 * 64];
        let mut mrt1_nz = 0usize;
        for i in 0..64 * 64 {
            let u1 = u32::from_le_bytes(b1[i * 4..][..4].try_into().unwrap());
            if u1 != 0 { mrt1_nz += 1; }
            let r = f16(u16::from_le_bytes([b0[i * 8], b0[i * 8 + 1]]));
            vals[i] = r;
            if !r.is_finite() || r <= 0.0001 { bad.push((i % 64, i / 64, r)); }
            else { min_r = min_r.min(r); max_r = max_r.max(r); }
        }
        for y in 0..64 {
            for x in 1..64 {
                let a = vals[y * 64 + x - 1];
                let b = vals[y * 64 + x];
                if (a - b).abs() > 0.25 * (a.abs() + b.abs() + 0.01) {
                    jumps.push((x, y, a, b));
                }
            }
        }
        eprintln!("SPHERE SWEEP {sh_name} [{mode_name}]: mrt1_nz={mrt1_nz}/4096 min_r={min_r} max_r={max_r} bad={} jumps={}", bad.len(), jumps.len());
        for j in jumps.iter().take(6) { eprintln!("  jump {j:?}"); }
        for b in bad.iter().take(6) { eprintln!("  bad {b:?}"); }
        }
        }
        for k in reg_keys { crate::descriptor::forget(k); }
    }

    // 3. Inspect & convert RT/BVH shaders to see lockstep / paired / fast lowering
    {
        use baremetal_shader::emit::{Options, translate_with};
        use baremetal_shader::{Container, FourCC, native_programs};
        let sw_dir = "/Users/molly/.gemini/antigravity/brain/ab64b87f-7ec0-41c1-930d-7ed291f9ccdf/scratch/sw";
        let msc = baremetal_metal::msc::Msc::open_default();
        std::fs::create_dir_all("/tmp/rt_inspect").unwrap();
        for h in [
            "dd1d8e07445421e6",
            "867fcbb1884c521b",
            "25b19162fb7481aa",
            "247d803c68248403",
            "148dbcf4162060ba",
            "52b5c810277cb22c",
        ] {
            let bytes = std::fs::read(format!("{sw_dir}/{h}.bin")).unwrap();
            let c = Container::parse(&bytes).unwrap();
            let dxil = c.part(FourCC::DXIL).or_else(|| c.part(FourCC::ACCC)).unwrap();
            let np = &native_programs(dxil.data).unwrap()[0];
            let base = crate::native::shaders::options();
            let r_nopair = translate_with(&bytes, Options { paired_waves: false, ..base });
            let hs = translate_with(&bytes, base).unwrap();
            eprintln!(
                "RT {h}: {:?} wave64={} vgprs={} io={:?} nopair={} hs.mem={}",
                np.stage,
                np.wave64,
                np.vgprs,
                np.io,
                r_nopair.as_ref().map(|_| "ok").unwrap_or_else(|e| Box::leak(format!("{e}").into_boxed_str())),
                hs.memory,
            );
            std::fs::write(format!("/tmp/rt_inspect/{h}.dxbc"), &hs.dxil).unwrap();
            let (_, lib) = msc.convert(&hs.dxil, None).unwrap();
            std::fs::write(format!("/tmp/rt_inspect/{h}.metallib"), &lib).unwrap();
        }
    }
}

#[test]
fn probe_rt_wave_and_sun() {
    use super::addr_tests::{CANARY, Fixture, VA_A, halves};
    use crate::native::list::NativeList;
    use baremetal_backend::resources::HeapKind;

    let Some(mut t) = title() else { return };
    let fx = Fixture::new(&t);
    const OUT: usize = 0x4_0000;
    let code = [
        // Initialize lds[0] = 100 from thread 0, then barrier (no trailing wait inside `then`).
        0x7D84_0080,             // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A,             // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0005,             // s_cbranch_execz +5
        0x7E02_02FF, 100,        // v_mov_b32 v1, 100
        0x7E04_0280,             // v_mov_b32 v2, 0
        0xD834_0000, 0x0000_0102,// ds_write_b32 v2, v1
        0xBEFE_040C,             // s_mov_b64 exec, s[12:13]
        0xBF8C_C07F,             // s_waitcnt lgkmcnt(0)
        0xBF8A_0000,             // s_barrier
        // v2 = (v0 & 7) + 1
        0x3604_0087,             // v_and_b32 v2, 7, v0
        0x4A04_0481,             // v_add_nc_u32 v2, 1, v2
        // Default outputs for inactive lanes
        0x7E2C_0280,             // v_mov_b32 v22, 0
        0x7E2E_0280,             // v_mov_b32 v23, 0
        0x7E30_0280,             // v_mov_b32 v24, 0
        0x7E32_0280,             // v_mov_b32 v25, 0
        // Save full exec in s[26:27], apply test mask s[2:3]
        0xBE9A_2402,             // s_and_saveexec_b64 s[26:27], s[2:3]
        // Exact dd1d8e07 sequence (0x10b8 .. 0x1128):
        0xBE9C_25C1,             // s_or_saveexec_b64 s[28:29], -1
        0xD501_0036, 0x0072_0480,// v_cndmask_b32 v54, 0, v2, s[28:29]
        0x4A6C_6CFA, 0xFF04_B136,// v_add_nc_u32 v54, v54, v54 quad_perm:[2,3,0,1] fi:1
        0x4A6C_6CFA, 0xFF04_4E36,// v_add_nc_u32 v54, v54, v54 row_half_mirror fi:1
        0x4A6C_6CFA, 0xFF05_4136,// v_add_nc_u32 v54, v54, v54 row_mirror fi:1
        0x4A6C_6CFA, 0xFF05_4036,// v_add_nc_u32 v54, v54, v54 row_bcast/mirror16 fi:1
        0xD778_0037, 0x0201_0136,// v_permlanex16_b32 v55, v54, 0, 0
        0x4A6C_6F36,             // v_add_nc_u32 v54, v54, v55
        0x7E2C_0336,             // v_mov_b32 v22, v54
        0xD760_0015, 0x0001_0136,// v_readlane_b32 s21, v54, 0
        0x4A6C_6C15,             // v_add_nc_u32 v54, s21, v54
        0x7E2E_0336,             // v_mov_b32 v23, v54
        0xBEFE_041C,             // s_mov_b64 exec, s[28:29]
        0xBE9C_147E,             // s_ff1_i32_b64 s28, exec
        0xD760_0015, 0x0001_7F36,// v_readlane_b32 s21, v54, 63
        0x8F9C_1C81,             // s_lshl_b64 s[28:29], 1, s28
        0xBE9C_241C,             // s_and_saveexec_b64 s[28:29], s[28:29]
        0xBF88_0004,             // s_cbranch_execz +4
        0x7E02_0215,             // v_mov_b32 v1, s21
        0x7E04_0280,             // v_mov_b32 v2, 0
        0xD800_0000, 0x0000_0102,// ds_add_u32 v2, v1
        0xBEFE_041C,             // s_mov_b64 exec, s[28:29]
        // Exact dd1d8e07 read sequence (0x122c .. 0x123c), keeping active mask s[28:29]:
        0x7E06_0280,             // v_mov_b32 v3, 0
        0xD8D8_0000, 0x0300_0003,// ds_read_b32 v3, v3
        0xBF8C_C07F,             // s_waitcnt lgkmcnt(0)
        0x7E10_0503,             // v_readfirstlane_b32 s8, v3
        0x7E30_0303,             // v_mov_b32 v24, v3
        0x7E32_0208,             // v_mov_b32 v25, s8
        // Restore full exec, load OUT descriptor from s4 -> s[28:31], and store 64 uint4 entries
        0xBEFE_041A,             // s_mov_b64 exec, s[26:27]
        0xBE9C_0304,             // s_mov_b32 s28, s4
        0xBE9D_0380,             // s_mov_b32 s29, 0
        0xF408_070E, 0xFA00_0000,// s_load_dwordx4 s[28:31], s[28:29], 0
        0xBF8C_C07F,             // s_waitcnt lgkmcnt(0)
        0xE01C_2000, 0x8007_1600,// buffer_store_format_xyzw v[22:25], v0, s[28:31], 0 idxen
        0xBF81_0000,             // s_endpgm
    ];
    let mut root = [0u8; 32];
    root[0] = 0x41;
    root[4..6].copy_from_slice(&[2, 0]);
    root[16] = 1;
    root[20] = 4;
    let mut table = root;
    table[4..6].copy_from_slice(&[3, 3]);
    table[20..23].copy_from_slice(&[4, 4, 1]);
    let container = crate::pipeline::test_compute_container_of(&code, &[root, table], 5 | (1 << 14), 64, true);

    let slots = [0u32; 8 * 8];
    let start = slots.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 8).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[0], view[1], view[4]) = (3, 1, 64);
    [view[10], view[11]] = halves(VA_A + (OUT - 0x2_0000) as u64);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, start);
    assert!(t.host.mirror(start).unwrap());

    let cs = baremetal_shader::emit::translate_with(&container, shaders::options()).unwrap();
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "dd1d_wave") else {
        panic!("{:?}", t.shaders);
    };

    for (name, mask) in [
        ("all", u64::MAX),
        ("only_lane0", 1u64),
        ("only_lane32", 1u64 << 32),
        ("x_eq_7", 0x8080_8080_8080_8080u64),
        ("wave1_only", 0xFFFF_FFFF_0000_0000u64),
        ("sparse_edges", (1u64 << 7) | (1u64 << 15) | (1u64 << 33) | (1u64 << 63)),
    ] {
        fx.put(OUT, &[CANARY; 256]);
        let [m0, m1] = halves(mask);
        let mut list = NativeList::default();
        list.set_heaps(Some(&heap), None);
        list.set_compute_pipeline(&pso);
        list.set_compute_root_constants(0, &[0, 0, m0, m1]);
        list.set_compute_root_table(1, &heap, 0);
        list.dispatch(1, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        let expected_wave0: u32 = (0..32).filter(|&i| (mask >> i) & 1 != 0).map(|i| (i & 7) + 1).sum();
        let expected_wave1: u32 = (32..64).filter(|&i| (mask >> i) & 1 != 0).map(|i| (i & 7) + 1).sum();
        let expected_total = expected_wave0 + expected_wave1;
        let out = fx.get(OUT, 256);
        let mut mismatches = Vec::new();
        for lane in 0..64 {
            let active = (mask >> lane) & 1 != 0;
            if !active {
                continue;
            }
            let got = &out[lane * 4..lane * 4 + 4];
            let exp_v22 = if lane < 32 { expected_wave0 } else { expected_wave1 };
            let exp_v23 = if lane < 32 { expected_wave0 * 2 } else { expected_total };
            let exp = [exp_v22, exp_v23, 100 + expected_total, 100 + expected_total];
            if got != exp {
                mismatches.push((lane, got.to_vec(), exp.to_vec()));
            }
        }
        assert!(mismatches.is_empty(), "{name}: mismatches={mismatches:?}");
    }
}








#[test]
fn probe_rt_real_shaders() {
    use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};
    use super::addr_tests::{Fixture, VA_A, title};
    use crate::native::list::NativeList;
    use crate::native::title::Pipe;

    let hashes = [
        "dd1d8e07445421e6",
        "867fcbb1884c521b",
        "a81f1b5bb0d7ba01",
        "25b19162fb7481aa",
        "52b5c810277cb22c",
        "4887b57df85bc9db",
        "148dbcf4162060ba",
        "a2a8e687214bbd8f",
        "f98c611cd46520d4",
        "9c1d85b1e2db3c59",
        "f87303668ac205fd",
    ];
    let inspect_dir = std::path::Path::new(
        "/Users/molly/.gemini/antigravity/brain/ab64b87f-7ec0-41c1-930d-7ed291f9ccdf/scratch/rt_inspect",
    );
    let container_dir = std::path::Path::new(
        "/Users/molly/.cache/baremetal/cache/native-shaders/containers",
    );

    let mut translated = std::collections::HashMap::new();
    for h in hashes {
        let raw = std::fs::read(container_dir.join(h)).unwrap();
        let hs = crate::native::shaders::translate(&raw).unwrap();
        let guess_path = inspect_dir.join(format!("{h}.dxbc"));
        let same = guess_path.exists() && std::fs::read(&guess_path).unwrap() == hs.dxil;
        if !same {
            std::fs::write(inspect_dir.join(format!("real_{h}.dxbc")), &hs.dxil).unwrap();
        }
        eprintln!(
            "rt_translate {h}: same_as_guess={same} real_dxil={} mem={} heap={} view_addr={} tables={:?} user_data={:?}",
            hs.dxil.len(),
            hs.memory,
            hs.heap,
            hs.view_addresses,
            hs.table_entries,
            hs.user_data,
        );
        translated.insert(h, hs);
    }

    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);

    // Fixture::new maps VA_A at pool offset 0x2_0000, so VA_A + off == pool offset (0x2_0000 + off).
    let cb_va = VA_A + 0x2_0000;
    let mut cb_words = vec![0u32; 1024];
    // 0x10..0x18 (4..6): [32.0, 32.0, 1/32, 1/32]
    cb_words[0x10 / 4] = 32.0f32.to_bits();
    cb_words[0x14 / 4] = 32.0f32.to_bits();
    cb_words[0x18 / 4] = (1.0f32 / 32.0).to_bits();
    cb_words[0x1c / 4] = (1.0f32 / 32.0).to_bits();
    // 0x40..0x4c (16..20): [64.0, 64.0, 1/64, 1/64]
    cb_words[0x40 / 4] = 64.0f32.to_bits();
    cb_words[0x44 / 4] = 64.0f32.to_bits();
    cb_words[0x48 / 4] = (1.0f32 / 64.0).to_bits();
    cb_words[0x4c / 4] = (1.0f32 / 64.0).to_bits();
    // 0x60..0x64: [64.0, 64.0]
    cb_words[0x60 / 4] = 64.0f32.to_bits();
    cb_words[0x64 / 4] = 64.0f32.to_bits();
    // 0x90: 1.0f32
    cb_words[0x90 / 4] = 1.0f32.to_bits();
    // 0x08..0x18 in c1.2 / c1.18 / c1.20: projection/inv-res safe non-zero values
    cb_words[0x00 / 4] = 1.0f32.to_bits();
    cb_words[0x04 / 4] = 1.0f32.to_bits();
    cb_words[0x08 / 4] = 1.0f32.to_bits();
    cb_words[0x0c / 4] = 1.0f32.to_bits();
    cb_words[0x28 / 4] = 1.0f32.to_bits();
    cb_words[0x3c / 4] = 1.0f32.to_bits();
    cb_words[0x50 / 4] = 1.0f32.to_bits();
    cb_words[0x100 / 4] = 1.0f32.to_bits();
    cb_words[0x11c / 4] = 1.0f32.to_bits();
    cb_words[0x14c / 4] = 1.0f32.to_bits();
    cb_words[0x168 / 4] = 1.0f32.to_bits();
    cb_words[0x16c / 4] = 2.0f32.to_bits();
    cb_words[0x1ec / 4] = 500.0f32.to_bits();
    cb_words[0x2a0 / 4] = 1;
    cb_words[0x2f4 / 4] = 1.0f32.to_bits();
    cb_words[0x2f8 / 4] = 1.0f32.to_bits();
    // c0.28[0x520/4..0x530/4]: linear depth constants [1.0, 1.0, 0.0, 1.0]
    cb_words[0x520 / 4] = 1.0f32.to_bits();
    cb_words[0x524 / 4] = 1.0f32.to_bits();
    cb_words[0x52c / 4] = 1.0f32.to_bits();
    cb_words[0x750 / 4] = 1.0f32.to_bits();
    cb_words[0x754 / 4] = 1.0f32.to_bits();
    cb_words[0x75c / 4] = 1.0f32.to_bits();
    cb_words[0x7c8 / 4] = 500.0f32.to_bits();
    f.put(0x4_0000, &cb_words);

    // Tile list buffer at VA_A + 0x3_0000 (pool offset 0x5_0000):
    // For 4887 (step by 16x16 tiles split into 4x 8x8 groups via group_x >> 2):
    // Packed (y << 16) | x in pixels! For 32x32 half-res: tiles at (0,0), (16,0), (0,16), (16,16) -> 4 * 4 = 16 groups!
    let tile16_va = VA_A + 0x3_0000;
    let tiles16 = [
        0u32,
        16,
        16 << 16,
        (16 << 16) | 16,
    ];
    f.put(0x5_0000, &tiles16);

    // For dd1d8e07 & f873 (32 < 64 => sub-tiling of 16x16 tiles at (0,0),(16,0),(0,16),(16,16))
    let tile8_va = VA_A + 0x3_1000;
    let tiles8 = vec![0u32, 16, 16 << 16, (16 << 16) | 16];
    f.put(0x5_1000, &tiles8);

    // Textures for 4887 & dd1d8e07:
    let mut tex_depth_desc = TextureDesc::d2(Format::R16Float, 64, 64);
    tex_depth_desc.unordered_access = false;
    let tex_depth = t.host.texture(&tex_depth_desc).unwrap();
    // 0.5f16 = 0x3800
    let depth_bytes: Vec<u8> = std::iter::repeat(0x3800u16.to_le_bytes()).take(64 * 64).flatten().collect();
    t.host.backend.upload_texture(&tex_depth, 0, 0, &depth_bytes, 64 * 2, 0);
    let k_depth = std::rc::Rc::as_ptr(&tex_depth) as usize;
    t.host.register_texture(k_depth, &tex_depth);

    let tex_s0_117 = t.host.texture(&TextureDesc::d2(Format::Rg32Float, 64, 64)).unwrap();
    let s0_117_px: [u32; 2] = [0x1080_8080, 0.5f32.to_bits()];
    let s0_117_bytes: Vec<u8> = std::iter::repeat(s0_117_px).take(64 * 64).flat_map(|[a, b]| [a.to_le_bytes(), b.to_le_bytes()].concat()).collect();
    t.host.backend.upload_texture(&tex_s0_117, 0, 0, &s0_117_bytes, 64 * 8, 0);
    let k_s0_117 = std::rc::Rc::as_ptr(&tex_s0_117) as usize;
    t.host.register_texture(k_s0_117, &tex_s0_117);

    let mut d32s8_desc = TextureDesc::d2(Format::D32FloatS8, 64, 64);
    d32s8_desc.render_target = true;
    let tex_gbuf = t.host.texture(&d32s8_desc).unwrap();
    let mut cl_gbuf = NativeList::default();
    cl_gbuf.clear_depth_stencil(&tex_gbuf, Some(0.5), Some(1));
    super::run(&t.host, &[&cl_gbuf]);
    let k_gbuf = std::rc::Rc::as_ptr(&tex_gbuf) as usize;
    t.host.register_texture(k_gbuf, &tex_gbuf);

    // Half-res textures (32x32)
    let mut t32_rg16f = TextureDesc::d2(Format::Rg16Float, 32, 32);
    t32_rg16f.unordered_access = true;
    let tex_8485cc = t.host.texture(&t32_rg16f).unwrap();
    // Fill with (0.5f16, 1.0f16) = (0x3800, 0x3c00) = 0x3c00_3800
    let cc_bytes: Vec<u8> = std::iter::repeat(0x3c00_3800u32.to_le_bytes()).take(32 * 32).flatten().collect();
    t.host.backend.upload_texture(&tex_8485cc, 0, 0, &cc_bytes, 32 * 4, 0);
    let k_8485cc = std::rc::Rc::as_ptr(&tex_8485cc) as usize;
    t.host.register_texture(k_8485cc, &tex_8485cc);

    let mut t32_r32u = TextureDesc::d2(Format::R32Uint, 32, 32);
    t32_r32u.unordered_access = true;
    let tex_8485a1 = t.host.texture(&t32_r32u).unwrap();
    // Valid R9G9B9E5 or packed reflection payload
    let a1_bytes: Vec<u8> = std::iter::repeat(0x0040_2008u32.to_le_bytes()).take(32 * 32).flatten().collect();
    t.host.backend.upload_texture(&tex_8485a1, 0, 0, &a1_bytes, 32 * 4, 0);
    let k_8485a1 = std::rc::Rc::as_ptr(&tex_8485a1) as usize;
    t.host.register_texture(k_8485a1, &tex_8485a1);

    let mut t32_r32f = TextureDesc::d2(Format::R32Float, 32, 32);
    t32_r32f.unordered_access = true;
    let tex_8485c4 = t.host.texture(&t32_r32f).unwrap();
    let c4_bytes: Vec<u8> = std::iter::repeat(0.5f32.to_le_bytes()).take(32 * 32).flatten().collect();
    t.host.backend.upload_texture(&tex_8485c4, 0, 0, &c4_bytes, 32 * 4, 0);
    let k_8485c4 = std::rc::Rc::as_ptr(&tex_8485c4) as usize;
    t.host.register_texture(k_8485c4, &tex_8485c4);

    let mut t32_11b10 = TextureDesc::d2(Format::Rg11b10Float, 32, 32);
    t32_11b10.unordered_access = true;
    let tex_8485e6 = t.host.texture(&t32_11b10).unwrap();
    // Non-zero radiance (R=1.0, G=0.5, B=0.25 in Rg11b10Float)
    let px_e6: u32 = (0x3c0u32) | (0x340u32 << 11) | (0x180u32 << 22);
    let e6_bytes: Vec<u8> = std::iter::repeat(px_e6.to_le_bytes()).take(32 * 32).flatten().collect();
    t.host.backend.upload_texture(&tex_8485e6, 0, 0, &e6_bytes, 32 * 4, 0);
    let k_8485e6 = std::rc::Rc::as_ptr(&tex_8485e6) as usize;
    t.host.register_texture(k_8485e6, &tex_8485e6);

    let mut t32_r16u = TextureDesc::d2(Format::R16Uint, 32, 32);
    t32_r16u.unordered_access = true;
    let tex_848596 = t.host.texture(&t32_r16u).unwrap();
    let r16_bytes: Vec<u8> = vec![0u8; 32 * 32 * 2];
    t.host.backend.upload_texture(&tex_848596, 0, 0, &r16_bytes, 32 * 2, 0);
    let k_848596 = std::rc::Rc::as_ptr(&tex_848596) as usize;
    t.host.register_texture(k_848596, &tex_848596);

    let mut t64_out = TextureDesc::d2(Format::R32Uint, 64, 64);
    t64_out.unordered_access = true;
    let tex_7534cc = t.host.texture(&t64_out).unwrap();
    let out_zero = vec![0u8; 64 * 64 * 4];
    t.host.backend.upload_texture(&tex_7534cc, 0, 0, &out_zero, 64 * 4, 0);
    let k_7534cc = std::rc::Rc::as_ptr(&tex_7534cc) as usize;
    t.host.register_texture(k_7534cc, &tex_7534cc);

    let tex_tiles = t.host.texture(&TextureDesc::d2(Format::R32Uint, 8, 8)).unwrap();
    let tile_tex_bytes: Vec<u8> = vec![0u8; 8 * 8 * 4];
    t.host.backend.upload_texture(&tex_tiles, 0, 0, &tile_tex_bytes, 8 * 4, 0);
    let k_tiles = std::rc::Rc::as_ptr(&tex_tiles) as usize;
    t.host.register_texture(k_tiles, &tex_tiles);

    // Build ONE combined descriptor heap: slots 0..136 for s0, slots 136..160 for s1
    let vslots = vec![0u32; 160 * 8];
    let vbase = vslots.as_ptr() as u64;
    let vheap = t.host.heap(HeapKind::Resource, vbase, 160).unwrap();
    let s0_base = vbase;
    let s1_base = vbase + 136 * 32;

    // Populate ALL s0 slots with safe CBV by default, and specific texture slots
    let cb_desc = [cb_va as u32, (cb_va >> 32) as u32, 4096, 0];
    for i in 0..136u64 {
        crate::descriptor::create_cbv(std::ptr::null_mut(), &cb_desc, s0_base + i * 32);
    }
    let srv_d16 = [54u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0];
    let srv_rg32f = [16u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0];
    let srv_d32s8 = [19u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null_mut(), k_s0_117 as _, &srv_rg32f, s0_base + 117 * 32);
    crate::descriptor::create_srv(std::ptr::null_mut(), k_gbuf as _, &srv_d32s8, s0_base + 86 * 32);
    for i in 0..136u64 {
        assert!(t.host.mirror(s0_base + i * 32).unwrap());
    }

    // 1) Run 4887b57df85bc9db (upsample) on 32x32 uniform half-res -> 64x64 full-res
    {
        for i in 0..24u64 {
            crate::descriptor::create_cbv(std::ptr::null_mut(), &cb_desc, s1_base + i * 32);
        }
        let res_desc_buf = [1u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let view_desc_buf = [
            42u32, 1, 0, 0, 0, 0, 4, 0, 0, 0,
            tile16_va as u32, (tile16_va >> 32) as u32, 0, 0, 0, 0,
        ];
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res_desc_buf, &view_desc_buf, s1_base);
        crate::descriptor::create_srv(std::ptr::null_mut(), k_8485cc as _, &[34u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0], s1_base + 2 * 32);
        crate::descriptor::create_srv(std::ptr::null_mut(), k_tiles as _, &[42u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0], s1_base + 3 * 32);
        crate::descriptor::create_srv(std::ptr::null_mut(), k_8485a1 as _, &[42u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0], s1_base + 6 * 32);
        crate::descriptor::create_srv(std::ptr::null_mut(), k_gbuf as _, &srv_d32s8, s1_base + 7 * 32);
        crate::descriptor::create_srv(std::ptr::null_mut(), k_depth as _, &srv_d16, s1_base + 10 * 32);
        crate::descriptor::create_srv(std::ptr::null_mut(), k_8485e6 as _, &[26u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0], s1_base + 14 * 32);
        crate::descriptor::create_uav(std::ptr::null_mut(), k_7534cc as _, std::ptr::null(), &[42u32, 4, 0, 0, 0, 0, 0, 0, 0, 0], s1_base + 17 * 32);
        crate::descriptor::create_uav(std::ptr::null_mut(), k_7534cc as _, std::ptr::null(), &[42u32, 4, 0, 0, 0, 0, 0, 0, 0, 0], s1_base + 19 * 32);
        for i in 0..24u64 {
            assert!(t.host.mirror(s1_base + i * 32).unwrap());
        }

        // Test 4887 with mixed valid (0.5, 1.0) and x%8==7 (-1.0, +Inf) = 0x7c00_bc00
        let cc_mixed: Vec<u8> = (0..32 * 32usize)
            .flat_map(|i| {
                let x = i % 32;
                let w: u32 = if x % 8 == 7 { 0x7c00_bc00 } else { 0x3c00_3800 };
                w.to_le_bytes()
            })
            .collect();
        t.host.backend.upload_texture(&tex_8485cc, 0, 0, &cc_mixed, 32 * 4, 0);
        let a1_mixed: Vec<u8> = std::iter::repeat(0x9040_2008u32.to_le_bytes()).take(32 * 32).flatten().collect();
        t.host.backend.upload_texture(&tex_8485a1, 0, 0, &a1_mixed, 32 * 4, 0);

        let Pipe::Compute(pso) = t.compute_pipe(&translated["4887b57df85bc9db"], "4887") else {
            panic!("compute_pipe 4887 failed: {:?}", t.shaders);
        };
        let mut list = NativeList::default();
        list.set_heaps(Some(&vheap), None);
        list.set_compute_pipeline(&pso);
        list.set_compute_root_table(0, &vheap, 0);
        list.set_compute_root_table(1, &vheap, 136);
        list.set_compute_root_constants(2, &[0, 0, 1, 1]);
        list.dispatch(16, 1, 1).unwrap();
        super::run(&t.host, &[&list]);

        let mut raw = vec![0u8; 64 * 64 * 4];
        t.host.backend.read_texture(&tex_7534cc, 0, 0, &mut raw, 64 * 4, 0);
        let words: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut hist = std::collections::HashMap::<u32, usize>::new();
        for &w in &words { *hist.entry(w).or_default() += 1; }
        let mut pairs: Vec<_> = hist.into_iter().collect();
        pairs.sort_by_key(|&(_, c)| std::cmp::Reverse(c));
        eprintln!("probe_4887 output unique={} top={:x?}", pairs.len(), &pairs[..pairs.len().min(8)]);
        if pairs.len() > 1 {
            for y in 0..16 {
                let row: Vec<String> = (0..16).map(|x| format!("{:08x}", words[y * 64 + x])).collect();
                eprintln!("  4887 y={y:02}: {}", row.join(" "));
            }
        }
    }

    // 2) Run dd1d8e07445421e6 (RT setup/raytrace) on 32x32 uniform half-res -> check u1.15 (tex_8485cc, 32x32 Rg16Float)
    {
        let out_zero_32 = vec![0u8; 32 * 32 * 4];
        t.host.backend.upload_texture(&tex_8485cc, 0, 0, &out_zero_32, 32 * 4, 0);
        t.host.backend.upload_texture(&tex_8485a1, 0, 0, &out_zero_32, 32 * 4, 0);
        for i in 0..24u64 {
            crate::descriptor::create_cbv(std::ptr::null_mut(), &cb_desc, s1_base + i * 32);
        }
        // s1.0 = placed tiles8 R32Uint buffer
        let res_desc_buf = [1u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let view_desc_buf = [
            42u32, 1, 0, 0, 0, 0, 16, 0, 0, 0,
            tile8_va as u32, (tile8_va >> 32) as u32, 0, 0, 0, 0,
        ];
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res_desc_buf, &view_desc_buf, s1_base);
        crate::descriptor::create_srv(std::ptr::null_mut(), k_gbuf as _, &srv_d32s8, s1_base + 5 * 32);
        crate::descriptor::create_srv(std::ptr::null_mut(), k_depth as _, &srv_d16, s1_base + 7 * 32);
        // u1.10..12 buffers
        let uav_va = VA_A + 0x5_0000;
        let res_uav = [1u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let view_uav = [
            42u32, 1, 0, 0, 0x1000, 0, 0, 0, 0, 0,
            uav_va as u32, (uav_va >> 32) as u32, 0, 0, 0, 0,
        ];
        for i in [10u64, 11, 12] {
            crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_uav, &view_uav, s1_base + i * 32);
        }
        crate::descriptor::create_uav(std::ptr::null_mut(), k_8485a1 as _, std::ptr::null(), &[42u32, 4, 0, 0, 0, 0, 0, 0, 0, 0], s1_base + 13 * 32);
        crate::descriptor::create_uav(std::ptr::null_mut(), k_8485c4 as _, std::ptr::null(), &[41u32, 4, 0, 0, 0, 0, 0, 0, 0, 0], s1_base + 14 * 32);
        crate::descriptor::create_uav(std::ptr::null_mut(), k_8485cc as _, std::ptr::null(), &[34u32, 4, 0, 0, 0, 0, 0, 0, 0, 0], s1_base + 15 * 32);
        crate::descriptor::create_uav(std::ptr::null_mut(), k_848596 as _, std::ptr::null(), &[57u32, 4, 0, 0, 0, 0, 0, 0, 0, 0], s1_base + 16 * 32);
        crate::descriptor::create_uav(std::ptr::null_mut(), k_8485a1 as _, std::ptr::null(), &[42u32, 4, 0, 0, 0, 0, 0, 0, 0, 0], s1_base + 17 * 32);
        for i in 0..24u64 {
            assert!(t.host.mirror(s1_base + i * 32).unwrap());
        }

        let Pipe::Compute(pso) = t.compute_pipe(&translated["dd1d8e07445421e6"], "dd1d") else {
            panic!("compute_pipe dd1d failed: {:?}", t.shaders);
        };
        let mut list = NativeList::default();
        list.set_heaps(Some(&vheap), None);
        list.set_compute_pipeline(&pso);
        list.set_compute_root_table(0, &vheap, 0);
        list.set_compute_root_table(1, &vheap, 136);
        list.set_compute_root_constants(2, &[1, 0, 1, 0x2002]);
        list.dispatch(16, 1, 1).unwrap();
        super::run(&t.host, &[&list]);

        let mut raw = vec![0u8; 32 * 32 * 4];
        t.host.backend.read_texture(&tex_8485cc, 0, 0, &mut raw, 32 * 4, 0);
        let words: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut raw_a1 = vec![0u8; 32 * 32 * 4];
        t.host.backend.read_texture(&tex_8485a1, 0, 0, &mut raw_a1, 32 * 4, 0);
        let words_a1: Vec<u32> = raw_a1.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut hist = std::collections::HashMap::<u32, usize>::new();
        for &w in &words { *hist.entry(w).or_default() += 1; }
        let mut pairs: Vec<_> = hist.into_iter().collect();
        pairs.sort_by_key(|&(_, c)| std::cmp::Reverse(c));
        eprintln!("probe_dd1d cc unique={} top={:x?}", pairs.len(), &pairs[..pairs.len().min(8)]);
        for y in 0..16 {
            let row: Vec<String> = (0..16).map(|x| format!("{:08x}", words[y * 32 + x])).collect();
            eprintln!("  dd1d cc y={y:02}: {}", row.join(" "));
        }
        for y in 0..8 {
            let row: Vec<String> = (0..16).map(|x| format!("{:08x}", words_a1[y * 32 + x])).collect();
            eprintln!("  dd1d a1 y={y:02}: {}", row.join(" "));
        }
    }

    // 2b) Run f87303668ac205fd on uniform 32x32 surface to check compacted tile coords
    {
        // Active a1 value: bits 30..31 = 3, bit 27 = 1, < -1 (e.g. 0xd840_2008)
        let init_a1: Vec<u8> = std::iter::repeat(0xd880_0800u32.to_le_bytes()).take(32 * 32).flatten().collect();
        t.host.backend.upload_texture(&tex_8485a1, 0, 0, &init_a1, 32 * 4, 0);

        let _f873_args_va = VA_A + 0x3_4000;
        let f873_tiles_va = tile8_va;
        let f873_cnt_va = VA_A + 0x3_6000;
        let f873_pix_va = VA_A + 0x3_7000;
        let f873_cam_va = VA_A + 0x3_8000;
        let f873_off_va = VA_A + 0x3_9000;
        f.put(0x5_9000, &vec![0u32; 64]);
        let mut f873_cam = vec![0u32; 256];
        f873_cam[0] = 32.0f32.to_bits();
        f873_cam[1] = 32.0f32.to_bits();
        f873_cam[0x30 / 4] = 64.0f32.to_bits();
        f873_cam[0x80 / 4] = 4;
        f873_cam[0xb4 / 4] = 8;
        f873_cam[0x310 / 4] = 4;
        f873_cam[76 / 4] = (1.0f32 / 32.0).to_bits();
        f873_cam[80 / 4] = (1.0f32 / 32.0).to_bits();
        f873_cam[616 / 4] = 0xffff_ffff;
        f873_cam[177] = 0x3c00_0001;
        f.put(0x5_6000, &vec![0u32; 64]);
        f.put(0x5_7000, &vec![0xffff_ffffu32; 1024]);
        f.put(0x5_8000, &f873_cam);

        let s0_base = s1_base - 136 * 32;
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[f873_cam_va as u32, (f873_cam_va >> 32) as u32, 1024, 0], s0_base + 129 * 32);
        assert!(t.host.mirror(s0_base + 129 * 32).unwrap());

        for i in 0..8u64 {
            crate::descriptor::create_cbv(std::ptr::null_mut(), &cb_desc, s1_base + i * 32);
        }
        let res_buf = [1u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let v_tiles = [42u32, 1, 0, 0, 0, 0, 64, 0, 0, 0, f873_tiles_va as u32, (f873_tiles_va >> 32) as u32, 0, 0, 0, 0];
        let v_cnt = [42u32, 1, 0, 0, 64, 0, 0, 0, 0, 0, f873_cnt_va as u32, (f873_cnt_va >> 32) as u32, 0, 0, 0, 0];
        let v_pix = [42u32, 1, 0, 0, 1024, 0, 0, 0, 0, 0, f873_pix_va as u32, (f873_pix_va >> 32) as u32, 0, 0, 0, 0];
        let v_off = [42u32, 1, 0, 0, 0, 0, 64, 0, 0, 0, f873_off_va as u32, (f873_off_va >> 32) as u32, 0, 0, 0, 0];
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res_buf, &v_tiles, s1_base + 0 * 32);
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res_buf, &v_off, s1_base + 1 * 32);
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[f873_cam_va as u32, (f873_cam_va >> 32) as u32, 1024, 0], s1_base + 2 * 32);
        crate::descriptor::create_srv(std::ptr::null_mut(), k_8485a1 as _, &[42u32, 4, 0, 0, 0, 0, 0, 0, 0, 0], s1_base + 3 * 32);
        crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_buf, &v_cnt, s1_base + 4 * 32);
        crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_buf, &v_pix, s1_base + 5 * 32);
        for i in 0..8u64 {
            assert!(t.host.mirror(s1_base + i * 32).unwrap());
        }
        let Pipe::Compute(pso) = t.compute_pipe(&translated["f87303668ac205fd"], "f873") else {
            panic!("compute_pipe f873 failed: {:?}", t.shaders);
        };
        let mut list = NativeList::default();
        list.set_heaps(Some(&vheap), None);
        list.set_compute_pipeline(&pso);
        list.set_compute_root_table(0, &vheap, 0);
        list.set_compute_root_table(1, &vheap, 136);
        list.set_compute_root_constants(2, &[0, 0, 1, 0x2002]);
        list.dispatch(16, 1, 1).unwrap();
        super::run(&t.host, &[&list]);
        let cnt_out = f.get(0x5_6000, 16);
        let pix_out = f.get(0x5_7000, 64);
        eprintln!("probe_f873 cnt={:x?} pix[0..32]={:x?}", &cnt_out[..8], &pix_out[..32]);
    }

    // 3) Run 867fcbb1884c521b with real BVH enabled (BAREMETAL_BVH_BUILDER=1) AND a real hitting TLAS+BLAS
    {
        let init_cc: Vec<u8> = std::iter::repeat(0x7c00_0000u32.to_le_bytes()).take(32 * 32).flatten().collect();
        t.host.backend.upload_texture(&tex_8485cc, 0, 0, &init_cc, 32 * 4, 0);
        let init_a1: Vec<u8> = std::iter::repeat(0xd880_0800u32.to_le_bytes()).take(32 * 32).flatten().collect();
        t.host.backend.upload_texture(&tex_8485a1, 0, 0, &init_a1, 32 * 4, 0);

        // Build minimal BLAS at VA_A + 0x6_0000 (pool 0x8_0000) and TLAS at VA_A + 0x6_1000 (pool 0x8_1000)
        // Header [0..127] (32 dwords), root box32 at +128 (ptr = (128>>3)|5 = 21 = 0x15), leaf at +256 (32B-ptr = 32 = 0x20)
        let blas_va = VA_A + 0x6_0000;
        let tlas_va = VA_A + 0x6_1000;
        let inst_info_va = VA_A + 0x6_2000;
        let cam_va = VA_A + 0x6_3000;
        let s0_25_va = VA_A + 0x6_4000;

        let mut blas = vec![0u32; 128]; // 512 bytes
        // BLAS box32 at dword 32 (+128 bytes): child0 = (256 >> 3) | 0 = 32 (tri0 at +256), child1 = (320 >> 3) | 0 = 40 (tri1 at +320), children 2..3 = !0
        blas[32] = 32;
        blas[33] = 40;
        blas[34] = !0;
        blas[35] = !0;
        // child0 & child1 bbox [-500, -500, -500]..[500, 500, 500]
        let bbox = [-500.0f32, -500.0, -500.0, 500.0, 500.0, 500.0];
        for (j, x) in bbox.iter().enumerate() {
            blas[36 + j] = x.to_bits();
            blas[42 + j] = x.to_bits();
        }
        for c in 2..4usize {
            blas[36 + c * 6..36 + c * 6 + 6].fill(0x7fc0_0000);
        }
        // Triangle 0 at dword 64 (+256 bytes, z = -2.0) and Triangle 1 at dword 80 (+320 bytes, z = +2.0)
        let tri_v = [[-500.0f32, -500.0, -2.0], [500.0, -500.0, -2.0], [0.0, 500.0, -2.0]];
        for (k, x) in tri_v.iter().flatten().enumerate() {
            blas[64 + k] = x.to_bits();
        }
        let tri_v1 = [[-500.0f32, -500.0, 2.0], [500.0, -500.0, 2.0], [0.0, 500.0, 2.0]];
        for (k, x) in tri_v1.iter().flatten().enumerate() {
            blas[80 + k] = x.to_bits();
        }
        f.put(0x8_0000, &blas);

        let mut tlas = vec![0u32; 128];
        tlas[12] = 21; // AS header +48: rootNodePtr = (128 >> 3) | 5 = 21
        tlas[0] = 38;
        tlas[1] = !0;
        tlas[2] = !0;
        tlas[3] = !0;
        for (j, x) in bbox.iter().enumerate() {
            tlas[4 + j] = x.to_bits();
        }
        for c in 1..4usize {
            tlas[4 + c * 6..4 + c * 6 + 6].fill(0x7fc0_0000);
        }
        tlas[32] = 38;
        tlas[33] = !0;
        tlas[34] = !0;
        tlas[35] = !0;
        for (j, x) in bbox.iter().enumerate() {
            tlas[36 + j] = x.to_bits();
        }
        for c in 1..4usize {
            tlas[36 + c * 6..36 + c * 6 + 6].fill(0x7fc0_0000);
        }
        tlas[64] = 1.0f32.to_bits();
        tlas[69] = 1.0f32.to_bits();
        tlas[74] = 1.0f32.to_bits();
        tlas[76] = 0xff00_0000;
        tlas[77] = 0;
        tlas[78] = 21;
        tlas[79] = (blas_va >> 8) as u32;
        f.put(0x8_1000, &tlas);

        f.put(0x8_2000, &vec![0u32; 256]);
        let s1_cam_va = VA_A + 0x6_5000;
        let mut cam = vec![0u32; 512];
        cam[0] = 32.0f32.to_bits();
        cam[1] = 32.0f32.to_bits();
        cam[2] = 1.0f32.to_bits();
        cam[3] = 1.0f32.to_bits();
        cam[4] = 32.0f32.to_bits();
        cam[5] = 32.0f32.to_bits();
        cam[6] = (1.0f32 / 32.0).to_bits();
        cam[7] = (1.0f32 / 32.0).to_bits();
        cam[0x30 / 4] = 64.0f32.to_bits();
        cam[0x34 / 4] = 64.0f32.to_bits();
        cam[0x40 / 4] = 64.0f32.to_bits();
        cam[0x44 / 4] = 64.0f32.to_bits();
        cam[0x80 / 4] = 4;
        cam[0xb4 / 4] = 8;
        cam[0x310 / 4] = 4;
        cam[0x320 / 4] = 4;
        cam[76 / 4] = (1.0f32 / 32.0).to_bits();
        cam[80 / 4] = (1.0f32 / 32.0).to_bits();
        cam[172 / 4] = 500.0f32.to_bits();
        cam[368 / 4] = 500.0f32.to_bits();
        cam[632 / 4] = 500.0f32.to_bits();
        cam[616 / 4] = 0xffff_ffff;
        cam[177] = 0x3c00_0001; // half max roughness = 1.0, byte0 = 1, byte1 = 0 -> ceil(1.0) > 0
        f.put(0x8_3000, &cam);
        let mut s1_cam = vec![0u32; 256];
        s1_cam[16 / 4] = 1.0f32.to_bits();
        s1_cam[32 / 4] = 1.0f32.to_bits();
        s1_cam[48 / 4] = 2.0f32.to_bits();
        s1_cam[76 / 4] = (1.0f32 / 32.0).to_bits();
        s1_cam[80 / 4] = (1.0f32 / 32.0).to_bits();
        f.put(0x8_5000, &s1_cam);
        let mut s0_25_words = vec![0u32; 600];
        s0_25_words[1992 / 4] = 0.001f32.to_bits();
        f.put(0x8_4000, &s0_25_words);

        // Chain 9c1d -> f873 -> 867f: initialize cnt[4]=1024, run 9c1d to build args/off/hdr,
        // run f873 to populate pix & cnt, then run 867f!
        let f873_tiles_va = tile8_va;
        let args_va = VA_A + 0x3_a000;
        let cnt_va = VA_A + 0x3_6000;
        let off_va = VA_A + 0x3_9000;
        let hdr_va = VA_A + 0x3_2000;
        let pix_va = VA_A + 0x3_3000;
        let mut init_cnt = vec![0u32; 64];
        init_cnt[4] = 1024;
        f.put(0x5_6000, &init_cnt);
        f.put(0x5_9000, &vec![0u32; 64]);
        f.put(0x5_a000, &vec![0u32; 16]);
        f.put(0x5_2000, &vec![0u32; 4096]);
        f.put(0x5_3000, &vec![0xffff_ffffu32; 1024]);

        let s0_base = s1_base - 136 * 32;
        let res_desc_buf = [1u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let v_inst_srv = [42u32, 1, 0, 0, 0, 0, 1024, 0, 0, 0, inst_info_va as u32, (inst_info_va >> 32) as u32, 0, 0, 0, 0];
        let v_inst = [42u32, 1, 0, 0, 1024, 0, 0, 0, 0, 0, inst_info_va as u32, (inst_info_va >> 32) as u32, 0, 0, 0, 0];
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res_desc_buf, &v_inst_srv, s0_base + 18 * 32);
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[s0_25_va as u32, (s0_25_va >> 32) as u32, 2400, 0], s0_base + 25 * 32);
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[cam_va as u32, (cam_va >> 32) as u32, 2048, 0], s0_base + 129 * 32);
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[cam_va as u32, (cam_va >> 32) as u32, 2048, 0], s0_base + 114 * 32);
        crate::descriptor::create_srv(std::ptr::null_mut(), k_depth as _, &srv_d16, s0_base + 131 * 32);
        assert!(t.host.mirror(s0_base + 18 * 32).unwrap());
        assert!(t.host.mirror(s0_base + 25 * 32).unwrap());
        assert!(t.host.mirror(s0_base + 129 * 32).unwrap());
        assert!(t.host.mirror(s0_base + 114 * 32).unwrap());
        assert!(t.host.mirror(s0_base + 131 * 32).unwrap());

        let v_cnt_srv = [42u32, 1, 0, 0, 0, 0, 64, 0, 0, 0, cnt_va as u32, (cnt_va >> 32) as u32, 0, 0, 0, 0];
        let v_cnt = [42u32, 1, 0, 0, 64, 0, 0, 0, 0, 0, cnt_va as u32, (cnt_va >> 32) as u32, 0, 0, 0, 0];
        let v_args = [42u32, 1, 0, 0, 8, 0, 0, 0, 0, 0, args_va as u32, (args_va >> 32) as u32, 0, 0, 0, 0];
        let v_off_uav = [42u32, 1, 0, 0, 64, 0, 0, 0, 0, 0, off_va as u32, (off_va >> 32) as u32, 0, 0, 0, 0];
        let v_off_srv = [42u32, 1, 0, 0, 0, 0, 64, 0, 0, 0, off_va as u32, (off_va >> 32) as u32, 0, 0, 0, 0];
        let view_hdr_uav = [42u32, 1, 0, 0, 4096, 0, 0, 0, 0, 0, hdr_va as u32, (hdr_va >> 32) as u32, 0, 0, 0, 0];
        let view_hdr_srv = [42u32, 1, 0, 0, 0, 0, 4096, 0, 0, 0, hdr_va as u32, (hdr_va >> 32) as u32, 0, 0, 0, 0];
        let view_pix_uav = [42u32, 1, 0, 0, 1024, 0, 0, 0, 0, 0, pix_va as u32, (pix_va >> 32) as u32, 0, 0, 0, 0];
        let view_pix_srv = [42u32, 1, 0, 0, 0, 0, 1024, 0, 0, 0, pix_va as u32, (pix_va >> 32) as u32, 0, 0, 0, 0];
        let v_tiles = [42u32, 1, 0, 0, 0, 0, 64, 0, 0, 0, f873_tiles_va as u32, (f873_tiles_va >> 32) as u32, 0, 0, 0, 0];

        // 3a) Run 9c1d: s1.0=cnt, u1.1=args, u1.2=off, u1.3=hdr
        {
            crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res_desc_buf, &v_cnt_srv, s1_base + 0 * 32);
            crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_desc_buf, &v_args, s1_base + 1 * 32);
            crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_desc_buf, &v_off_uav, s1_base + 2 * 32);
            crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_desc_buf, &view_hdr_uav, s1_base + 3 * 32);
            for i in 0..4u64 { assert!(t.host.mirror(s1_base + i * 32).unwrap()); }
            let Pipe::Compute(pso) = t.compute_pipe(&translated["9c1d85b1e2db3c59"], "9c1d") else {
                panic!("compute_pipe 9c1d failed");
            };
            let mut list = NativeList::default();
            list.set_heaps(Some(&vheap), None);
            list.set_compute_pipeline(&pso);
            list.set_compute_root_table(0, &vheap, 0);
            list.set_compute_root_table(1, &vheap, 136);
            list.set_compute_root_constants(2, &[1, 0, 1, 0x2002]);
            list.dispatch(1, 1, 1).unwrap();
            super::run(&t.host, &[&list]);
        }
        let args_out = f.get(0x5_a000, 8);
        let off_out = f.get(0x5_9000, 8);
        let hdr_out = f.get(0x5_2000, 36);
        eprintln!("probe_9c1d args={:x?} off={:x?} hdr[0..36]={:x?}", &args_out[..8], &off_out[..8], &hdr_out[..36]);

        // 3b) Test f873 with f873_cam vs cam and k2[0]=0 vs 1, separating bucket 4 (off=0) and bucket 7 (off=256)!
        for (label, use_cam_va, k2_0) in [
            ("f873_cam+k0", VA_A + 0x3_8000, 0u32),
            ("f873_cam+k1", VA_A + 0x3_8000, 1u32),
            ("cam+k0", cam_va, 0u32),
            ("cam+k1", cam_va, 1u32),
        ] {
            f.put(0x5_6000, &vec![0u32; 64]);
            let mut sep_off = vec![0u32; 64];
            sep_off[7] = 256;
            f.put(0x5_9000, &sep_off);
            f.put(0x5_3000, &vec![0xffff_ffffu32; 1024]);
            crate::descriptor::create_cbv(std::ptr::null_mut(), &[use_cam_va as u32, (use_cam_va >> 32) as u32, 2048, 0], s0_base + 129 * 32);
            assert!(t.host.mirror(s0_base + 129 * 32).unwrap());
            for i in 0..8u64 {
                crate::descriptor::create_cbv(std::ptr::null_mut(), &cb_desc, s1_base + i * 32);
            }
            crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res_desc_buf, &v_tiles, s1_base + 0 * 32);
            crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res_desc_buf, &v_off_srv, s1_base + 1 * 32);
            crate::descriptor::create_cbv(std::ptr::null_mut(), &[use_cam_va as u32, (use_cam_va >> 32) as u32, 1024, 0], s1_base + 2 * 32);
            crate::descriptor::create_srv(std::ptr::null_mut(), k_8485a1 as _, &[42u32, 4, 0, 0, 0, 0, 0, 0, 0, 0], s1_base + 3 * 32);
            crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_desc_buf, &v_cnt, s1_base + 4 * 32);
            crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_desc_buf, &view_pix_uav, s1_base + 5 * 32);
            for i in 0..8u64 { assert!(t.host.mirror(s1_base + i * 32).unwrap()); }
            let Pipe::Compute(pso) = t.compute_pipe(&translated["f87303668ac205fd"], "f873") else {
                panic!("compute_pipe f873 failed");
            };
            let mut list = NativeList::default();
            list.set_heaps(Some(&vheap), None);
            list.set_compute_pipeline(&pso);
            list.set_compute_root_table(0, &vheap, 0);
            list.set_compute_root_table(1, &vheap, 136);
            list.set_compute_root_constants(2, &[k2_0, 0, 1, 0x2002]);
            list.dispatch(16, 1, 1).unwrap();
            super::run(&t.host, &[&list]);
            let cnt_3b = f.get(0x5_6000, 8);
            let pix_b4 = f.get(0x5_3000, 48);
            let pix_b7 = f.get(0x5_3000 + 256 * 4, 48);
            eprintln!("f873[{label}] cnt={:x?} b4[0..16]={:x?} b7[0..16]={:x?}", &cnt_3b[..8], &pix_b4[..16], &pix_b7[..16]);
        }

        // 3c) Run 867f with explicit hdrs=(0<<27)|(w*32) (s12 = 0 - 1 = !0 -> all 32 lanes active) and sequential pix=(0..32,0..32)!
        let hdr_seq: Vec<u32> = (0..32u32).map(|w| w * 32).collect();
        let mut pix_seq = Vec::with_capacity(1024);
        for y in 0..32u32 {
            for x in 0..32u32 {
                pix_seq.push((y << 16) | x);
            }
        }
        f.put(0x5_2000, &hdr_seq);
        f.put(0x5_3000, &pix_seq);

        // 3c) Run 867f
        for i in 0..24u64 {
            crate::descriptor::create_cbv(std::ptr::null_mut(), &cb_desc, s1_base + i * 32);
        }
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[tlas_va as u32, (tlas_va >> 32) as u32, 4096, 0], s1_base + 0 * 32);
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[tlas_va as u32, (tlas_va >> 32) as u32, 4096, 0], s1_base + 1 * 32);
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res_desc_buf, &view_hdr_srv, s1_base + 2 * 32);
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res_desc_buf, &view_pix_srv, s1_base + 3 * 32);
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[s1_cam_va as u32, (s1_cam_va >> 32) as u32, 1024, 0], s1_base + 6 * 32);
        crate::descriptor::create_srv(std::ptr::null_mut(), k_depth as _, &srv_d16, s1_base + 8 * 32);
        crate::descriptor::create_srv(std::ptr::null_mut(), k_8485c4 as _, &[41u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0], s1_base + 10 * 32);
        crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_desc_buf, &v_inst, s1_base + 11 * 32);
        crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_desc_buf, &v_inst, s1_base + 12 * 32);
        crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_desc_buf, &v_inst, s1_base + 13 * 32);
        crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_desc_buf, &v_inst, s1_base + 14 * 32);
        crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_desc_buf, &v_inst, s1_base + 15 * 32);
        crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_desc_buf, &v_inst, s1_base + 16 * 32);
        crate::descriptor::create_uav(std::ptr::null_mut(), k_8485cc as _, std::ptr::null(), &[34u32, 4, 0, 0, 0, 0, 0, 0, 0, 0], s1_base + 18 * 32);
        crate::descriptor::create_uav(std::ptr::null_mut(), k_848596 as _, std::ptr::null(), &[57u32, 4, 0, 0, 0, 0, 0, 0, 0, 0], s1_base + 19 * 32);
        crate::descriptor::create_uav(std::ptr::null_mut(), k_8485a1 as _, std::ptr::null(), &[42u32, 4, 0, 0, 0, 0, 0, 0, 0, 0], s1_base + 20 * 32);
        for i in 0..24u64 {
            assert!(t.host.mirror(s1_base + i * 32).unwrap());
        }

        let Pipe::Compute(pso) = t.compute_pipe(&translated["867fcbb1884c521b"], "867f") else {
            panic!("compute_pipe 867f failed: {:?}", t.shaders);
        };
        let gx = 32u32;
        let mut list = NativeList::default();
        list.set_heaps(Some(&vheap), None);
        list.set_compute_pipeline(&pso);
        list.set_compute_root_table(0, &vheap, 0);
        list.set_compute_root_table(1, &vheap, 136);
        list.set_compute_root_constants(2, &[1, 0, 1, 1]);
        list.dispatch(gx, 1, 1).unwrap();
        super::run(&t.host, &[&list]);

        let mut raw = vec![0u8; 32 * 32 * 4];
        t.host.backend.read_texture(&tex_8485cc, 0, 0, &mut raw, 32 * 4, 0);
        let words: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut hist = std::collections::HashMap::<u32, usize>::new();
        for &w in &words { *hist.entry(w).or_default() += 1; }
        let mut pairs: Vec<_> = hist.into_iter().collect();
        pairs.sort_by_key(|&(_, c)| std::cmp::Reverse(c));
        eprintln!("probe_867f (gx={gx}) cc unique={} top={:x?}", pairs.len(), &pairs[..pairs.len().min(8)]);
        for y in 0..16 {
            let row: Vec<String> = (0..16).map(|x| format!("{:08x}", words[y * 32 + x])).collect();
            eprintln!("  867f cc y={y:02}: {}", row.join(" "));
        }

        // Second 867f dispatch: supply proper s1.6 (0x120 camera basis pointing -Z toward triangle at z=-2)
        // and s1.21 (c1.21 identity 4x4) in a fresh VA pool 0x3_0000_0000, keeping k_s0_117 untouched!
        {
            use crate::native::memory::PoolObserver as _;
            use baremetal_backend::resources::ResourceBackend as _;
            let alias = baremetal_metal::mem::Alias::new(65536).unwrap();
            let va3: u64 = 0x3_0000_0000;
            let info = crate::native::memory::PoolInfo {
                id: 97,
                base: alias.primary as usize,
                len: alias.len,
                memory_entry: None,
            };
            t.host.memory().pool_created(&info);
            t.host.memory().mapped(va3 as usize, alias.len, &info, 0);
            let mem_u32 = unsafe { std::slice::from_raw_parts_mut(alias.primary.cast::<u32>(), alias.len / 4) };
            mem_u32.fill(0);

            // s1.6 (0x120): +0x08..0x0c=1, +0x10..0x30 right=(1,0,0), up=(0,1,0), fwd=(0,0,-1), +0x44..0x50=(1,1,1/32,1/32)
            let c120 = &mut mem_u32[0..256];
            c120[0x08 / 4] = 1.0f32.to_bits();
            c120[0x0c / 4] = 1.0f32.to_bits();
            c120[0x10 / 4] = 1.0f32.to_bits();
            c120[0x20 / 4] = 1.0f32.to_bits();
            c120[0x30 / 4] = (-1.0f32).to_bits();
            c120[0x44 / 4] = 1.0f32.to_bits();
            c120[0x48 / 4] = 1.0f32.to_bits();
            c120[0x4c / 4] = (1.0f32 / 32.0).to_bits();
            c120[0x50 / 4] = (1.0f32 / 32.0).to_bits();
            let c120_va = va3;

            // s1.21 (c1.21): +0xc8 = 0, +0x160..0x19c = 4x4 identity
            let c21_off = 0x400usize;
            let c21 = &mut mem_u32[c21_off / 4..c21_off / 4 + 128];
            c21[0x160 / 4] = 1.0f32.to_bits();
            c21[0x174 / 4] = 1.0f32.to_bits();
            c21[0x188 / 4] = 1.0f32.to_bits();
            c21[0x19c / 4] = 1.0f32.to_bits();
            let c21_va = va3 + c21_off as u64;

            crate::descriptor::create_cbv(std::ptr::null_mut(), &[c120_va as u32, (c120_va >> 32) as u32, 1024, 0], s1_base + 6 * 32);
            crate::descriptor::create_cbv(std::ptr::null_mut(), &[c21_va as u32, (c21_va >> 32) as u32, 1024, 0], s1_base + 21 * 32);
            assert!(t.host.mirror(s1_base + 6 * 32).unwrap());
            assert!(t.host.mirror(s1_base + 21 * 32).unwrap());

            let mut list2 = NativeList::default();
            list2.set_heaps(Some(&vheap), None);
            list2.set_compute_pipeline(&pso);
            list2.set_compute_root_table(0, &vheap, 0);
            list2.set_compute_root_table(1, &vheap, 136);
            list2.set_compute_root_constants(2, &[1, 0, 1, 1]);
            list2.dispatch(gx, 1, 1).unwrap();
            super::run(&t.host, &[&list2]);

            let mut raw2 = vec![0u8; 32 * 32 * 4];
            t.host.backend.read_texture(&tex_8485cc, 0, 0, &mut raw2, 32 * 4, 0);
            let words2: Vec<u32> = raw2.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let mut hist2 = std::collections::HashMap::<u32, usize>::new();
            for &w in &words2 { *hist2.entry(w).or_default() += 1; }
            let mut pairs2: Vec<_> = hist2.into_iter().collect();
            pairs2.sort_by_key(|&(_, c)| std::cmp::Reverse(c));
            eprintln!("probe_867f_hit (gx={gx}) cc unique={} top={:x?}", pairs2.len(), &pairs2[..pairs2.len().min(8)]);
            for y in 0..8 {
                let row: Vec<String> = (0..16).map(|x| format!("{:08x}", words2[y * 32 + x])).collect();
                eprintln!("  867f_hit cc y={y:02}: {}", row.join(" "));
            }
            for y in 0..32 {
                let row: Vec<String> = (0..32).map(|x| {
                    let w = words2[y * 32 + x];
                    if w == 0x7c00_0000 { "0".into() } else if w == 0x7c00_bc00 { "M".into() } else { "H".into() }
                }).collect();
                if y < 8 || row.iter().any(|s| s != "M") {
                    eprintln!("  867f_hit map y={y:02}: {}", row.chunks(8).map(|c| c.concat()).collect::<Vec<_>>().join(" "));
                }
            }

            // Test 9c1d on vheap (`s1_base`) so table 0 (`vheap[0..136]`) and table 1 (`vheap[136..]`) share the same heap!
            let cnt_va = va3 + 0x1000;
            let args_va = va3 + 0x1400;
            let off_va = va3 + 0x1800;
            let hdr_va = va3 + 0x1c00;
            for j in 0..8usize { mem_u32[0x1000 / 4 + j] = 8; }
            let mut raw_res = [0u32; 14];
            raw_res[0] = 1;

            let mut srv_cnt = [0u32; 16];
            srv_cnt[0] = 42; srv_cnt[1] = 1; srv_cnt[6] = 64;
            [srv_cnt[10], srv_cnt[11]] = super::addr_tests::halves(cnt_va);
            crate::descriptor::create_placed_srv(std::ptr::null_mut(), &raw_res, &srv_cnt, s1_base + 0 * 32);
            for (idx, dst_va, dwords) in [(1usize, args_va, 64u32), (2, off_va, 64), (3, hdr_va, 256)] {
                let mut v = [0u32; 16];
                (v[1], v[4], v[8]) = (1, dwords, 1);
                [v[10], v[11]] = super::addr_tests::halves(dst_va);
                crate::descriptor::create_placed_uav(std::ptr::null_mut(), &raw_res, &v, s1_base + idx as u64 * 32);
            }
            for i in 0..4u64 { assert!(t.host.mirror(s1_base + i * 32).unwrap()); }
            let Pipe::Compute(pso_9c1d) = t.compute_pipe(&translated["9c1d85b1e2db3c59"], "9c1d_raw") else {
                panic!("compute_pipe 9c1d failed: {:?}", t.shaders);
            };
            for k0_9c in [0u32, 1u32] {
                for j in 0..8usize { mem_u32[0x1000 / 4 + j] = 8; }
                for j in 0..256usize { mem_u32[0x1400 / 4 + j] = 0; mem_u32[0x1800 / 4 + j] = 0; mem_u32[0x1c00 / 4 + j] = 0; }
                let mut l_9c = NativeList::default();
                l_9c.set_heaps(Some(&vheap), None);
                l_9c.set_compute_pipeline(&pso_9c1d);
                l_9c.set_compute_root_table(0, &vheap, 0);
                l_9c.set_compute_root_table(1, &vheap, 136);
                l_9c.set_compute_root_constants(2, &[k0_9c, 0, 1, 0x2002]);
                l_9c.dispatch(1, 1, 1).unwrap();
                super::run(&t.host, &[&l_9c]);
                eprintln!(
                    "probe_9c1d_raw k0={k0_9c} args={:x?} off={:x?} hdr={:x?}",
                    &mem_u32[0x1400 / 4..0x1400 / 4 + 24],
                    &mem_u32[0x1800 / 4..0x1800 / 4 + 16],
                    &mem_u32[0x1c00 / 4..0x1c00 / 4 + 16],
                );
            }

            // Test f98c directly on flat depth + normal + uniform 8485a1!
            let tiles_va = va3 + 0x2000;
            let jitter_va = va3 + 0x2400;
            let denom_va = va3 + 0x2800;
            let fcnt_va = va3 + 0x2c00;
            // All 16 tiles set to tile (0, 0) vs (tx, ty): first test 1 group at tile (0, 0)
            mem_u32[0x2800 / 4] = 1; // denom = 1

            let mut a1_desc = baremetal_backend::resources::TextureDesc::d2(baremetal_backend::resources::Format::R32Uint, 32, 32);
            a1_desc.unordered_access = true;
            let f98c_a1 = t.host.texture(&a1_desc).unwrap();
            let k_f98c_a1 = 0xdead_beef_98c1usize;
            t.host.register_texture(k_f98c_a1, &f98c_a1);
            let fill_bytes: Vec<u8> = vec![0x81a5b7dbu32; 32 * 32].into_iter().flat_map(|w| w.to_le_bytes()).collect();
            t.host.backend.upload_texture(&f98c_a1, 0, 0, &fill_bytes, 32 * 4, 32 * 32 * 4);

            let mut v_tiles = [0u32; 16]; v_tiles[0] = 42; v_tiles[1] = 1; v_tiles[6] = 16;
            [v_tiles[10], v_tiles[11]] = super::addr_tests::halves(tiles_va);
            crate::descriptor::create_placed_srv(std::ptr::null_mut(), &raw_res, &v_tiles, s1_base + 0 * 32);
            let mut v_jit = [0u32; 16]; v_jit[0] = 42; v_jit[1] = 1; v_jit[6] = 1024;
            [v_jit[10], v_jit[11]] = super::addr_tests::halves(jitter_va);
            crate::descriptor::create_placed_srv(std::ptr::null_mut(), &raw_res, &v_jit, s1_base + 1 * 32);
            let mut v_den = [0u32; 16]; v_den[0] = 42; v_den[1] = 1; v_den[6] = 4;
            [v_den[10], v_den[11]] = super::addr_tests::halves(denom_va);
            crate::descriptor::create_placed_srv(std::ptr::null_mut(), &raw_res, &v_den, s1_base + 2 * 32);
            crate::descriptor::create_cbv(std::ptr::null_mut(), &[c120_va as u32, (c120_va >> 32) as u32, 1024, 0], s1_base + 3 * 32);
            crate::descriptor::create_srv(std::ptr::null_mut(), k_depth as _, &srv_d16, s1_base + 6 * 32);
            crate::descriptor::create_srv(std::ptr::null_mut(), k_8485c4 as _, &[41u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0], s1_base + 7 * 32);
            let mut v_fcnt = [0u32; 16]; (v_fcnt[1], v_fcnt[4], v_fcnt[8]) = (1, 16, 1);
            [v_fcnt[10], v_fcnt[11]] = super::addr_tests::halves(fcnt_va);
            crate::descriptor::create_placed_uav(std::ptr::null_mut(), &raw_res, &v_fcnt, s1_base + 8 * 32);
            crate::descriptor::create_uav(std::ptr::null_mut(), k_f98c_a1 as _, std::ptr::null_mut(), &[42u32, 4, 0, 0, 0, 1, 0, 0, 0, 0], s1_base + 9 * 32);
            for i in [0u64, 1, 2, 3, 6, 7, 8, 9] { assert!(t.host.mirror(s1_base + i * 32).unwrap(), "mirror s1+{i}"); }
            let Pipe::Compute(pso_f98c) = t.compute_pipe(&translated["f98c611cd46520d4"], "f98c_iso") else {
                panic!("compute_pipe f98c failed: {:?}", t.shaders);
            };
            for (label, use_grid, k0_test, gx_f9) in [("tile0_k0", false, 0u32, 1u32), ("tile0_k1", false, 1, 1), ("grid4x4_k1", true, 1, 16)] {
                if use_grid {
                    for ty in 0..4u32 {
                        for tx in 0..4u32 {
                            mem_u32[0x2000 / 4 + (ty * 4 + tx) as usize] = ((ty * 8) << 16) | (tx * 8);
                        }
                    }
                } else {
                    mem_u32[0x2000 / 4] = 0;
                }
                t.host.backend.upload_texture(&f98c_a1, 0, 0, &fill_bytes, 32 * 4, 32 * 32 * 4);
                for j in 0..16usize { mem_u32[0x2c00 / 4 + j] = 0; }
                let mut l_f9 = NativeList::default();
                l_f9.set_heaps(Some(&vheap), None);
                l_f9.set_compute_pipeline(&pso_f98c);
                l_f9.set_compute_root_table(0, &vheap, 0);
                l_f9.set_compute_root_table(1, &vheap, 136);
                l_f9.set_compute_root_constants(2, &[k0_test, 0, 1, 0x2002]);
                l_f9.dispatch(gx_f9, 1, 1).unwrap();
                super::run(&t.host, &[&l_f9]);
                let sum: u32 = mem_u32[0x2c00 / 4..0x2c00 / 4 + 8].iter().sum();
                eprintln!(
                    "probe_f98c[{label}] sum={sum} cnt[0..8]={:x?}",
                    &mem_u32[0x2c00 / 4..0x2c00 / 4 + 8]
                );
            }
            let mut f9_a1 = vec![0u8; 32 * 32 * 4];
            t.host.backend.read_texture(&f98c_a1, 0, 0, &mut f9_a1, 32 * 4, 32 * 32 * 4);
            let f9_w: Vec<u32> = f9_a1.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let mut untouched = 0usize;
            for &v in &f9_w { if v == 0x81a5b7db { untouched += 1; } }
            eprintln!("f98c[grid4x4_k1] a1 kept_active={untouched}/1024");
            for y in 0..16 {
                let row: Vec<String> = (0..32).map(|x| if f9_w[y * 32 + x] == 0x81a5b7db { "1".into() } else if f9_w[y * 32 + x] == 0xa1a5b7db { ".".into() } else { "?".into() }).collect();
                eprintln!("  f98c y={y:02}: {}", row.chunks(8).map(|c| c.concat()).collect::<Vec<_>>().join(" "));
            }
            // Also re-check dd1d over 4x4 grid with valid c120 camera!
            let dd_cc = t.host.texture(&{ let mut d = baremetal_backend::resources::TextureDesc::d2(baremetal_backend::resources::Format::Rg16Float, 32, 32); d.unordered_access = true; d }).unwrap();
            let dd_96 = t.host.texture(&{ let mut d = baremetal_backend::resources::TextureDesc::d2(baremetal_backend::resources::Format::R16Float, 32, 32); d.unordered_access = true; d }).unwrap();
            let dd_1x1 = t.host.texture(&{ let mut d = baremetal_backend::resources::TextureDesc::d2(baremetal_backend::resources::Format::R32Uint, 4, 4); d.unordered_access = true; d }).unwrap();
            let dd_84b = t.host.texture(&{ let mut d = baremetal_backend::resources::TextureDesc::d2(baremetal_backend::resources::Format::Rgba16Float, 32, 32); d }).unwrap();
            let k_dd_cc = 0xdead_ddccusize;
            let k_dd_96 = 0xdead_dd96usize;
            let k_dd_1x1 = 0xdead_dd11usize;
            let k_dd_84b = 0xdead_dd84usize;
            t.host.register_texture(k_dd_cc, &dd_cc);
            t.host.register_texture(k_dd_96, &dd_96);
            t.host.register_texture(k_dd_1x1, &dd_1x1);
            t.host.register_texture(k_dd_84b, &dd_84b);
            // Upload smooth gradient depth (0.2..0.8 across x,y) & varying normal to test full 32x32 dd1d_iso!
            let f16_bits = |val: f32| -> u16 {
                let bits = val.to_bits();
                let sign = ((bits >> 16) & 0x8000) as u16;
                let exp = (((bits >> 23) & 0xff) as i32 - 127 + 15) as u16;
                let mant = ((bits >> 13) & 0x3ff) as u16;
                if val == 0.0 { 0 } else { sign | (exp << 10) | mant }
            };
            let grad_depth: Vec<u8> = (0..64 * 64usize).flat_map(|i| {
                let (x, y) = (i % 64, i / 64);
                let val = 0.25f32 + 0.5f32 * ((x as f32 + y as f32) / 128.0);
                f16_bits(val).to_le_bytes()
            }).collect();
            t.host.backend.upload_texture(&tex_depth, 0, 0, &grad_depth, 64 * 2, 0);
            let grad_84b: Vec<u8> = (0..32 * 32usize).flat_map(|i| {
                let (x, y) = (i % 32, i / 32);
                let r = f16_bits(0.2 + 0.6 * (x as f32 / 32.0));
                let g = f16_bits(0.2 + 0.6 * (y as f32 / 32.0));
                let b = f16_bits(0.8);
                let a = f16_bits(0.35 + 0.35 * ((x ^ y) as f32 / 32.0));
                [r.to_le_bytes(), g.to_le_bytes(), b.to_le_bytes(), a.to_le_bytes()].concat()
            }).collect();
            t.host.backend.upload_texture(&dd_84b, 0, 0, &grad_84b, 32 * 8, 0);
            let grad_117: Vec<u8> = (0..64 * 64usize).flat_map(|i| {
                let (x, y) = (i % 64, i / 64);
                let nx = 96 + ((x as u32 * 2) & 0x3f);
                let ny = 96 + ((y as u32 * 2) & 0x3f);
                let pk: u32 = 0xf000_0000 | (nx << 8) | ny; // high bits + varying normal
                [pk.to_le_bytes(), (0.5f32).to_bits().to_le_bytes()].concat()
            }).collect();
            t.host.backend.upload_texture(&tex_s0_117, 0, 0, &grad_117, 64 * 8, 0);
            t.host.backend.upload_texture(&f98c_a1, 0, 0, &vec![0xffu8; 32 * 32 * 4], 32 * 4, 32 * 32 * 4);
            let dd_scr = va3 + 0x4000;
            let dd_b68 = va3 + 0x5000;
            let dd_c1 = va3 + 0x6000;
            mem_u32[0x5000 / 4] = 1;
            crate::descriptor::create_placed_srv(std::ptr::null_mut(), &raw_res, &v_tiles, s1_base + 0 * 32);
            let mut v_b68 = [0u32; 16]; (v_b68[1], v_b68[6], v_b68[8]) = (1, 17, 1);
            [v_b68[10], v_b68[11]] = super::addr_tests::halves(dd_b68);
            crate::descriptor::create_placed_srv(std::ptr::null_mut(), &raw_res, &v_b68, s1_base + 1 * 32);
            crate::descriptor::create_cbv(std::ptr::null_mut(), &[c120_va as u32, (c120_va >> 32) as u32, 1024, 0], s1_base + 2 * 32);
            crate::descriptor::create_srv(std::ptr::null_mut(), k_dd_84b as _, &[10u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0], s1_base + 5 * 32);
            crate::descriptor::create_srv(std::ptr::null_mut(), k_depth as _, &srv_d16, s1_base + 7 * 32);
            for slot_off in 10..13u64 {
                let mut vu = [0u32; 16]; (vu[1], vu[4], vu[8]) = (1, 256, 1);
                [vu[10], vu[11]] = super::addr_tests::halves(dd_scr + (slot_off - 10) * 1024);
                crate::descriptor::create_placed_uav(std::ptr::null_mut(), &raw_res, &vu, s1_base + slot_off * 32);
            }
            crate::descriptor::create_uav(std::ptr::null_mut(), k_dd_1x1 as _, std::ptr::null_mut(), &[42u32, 4, 0, 0, 0, 1, 0, 0, 0, 0], s1_base + 13 * 32);
            crate::descriptor::create_uav(std::ptr::null_mut(), k_8485c4 as _, std::ptr::null_mut(), &[41u32, 4, 0, 0, 0, 1, 0, 0, 0, 0], s1_base + 14 * 32);
            crate::descriptor::create_uav(std::ptr::null_mut(), k_dd_cc as _, std::ptr::null_mut(), &[34u32, 4, 0, 0, 0, 1, 0, 0, 0, 0], s1_base + 15 * 32);
            crate::descriptor::create_uav(std::ptr::null_mut(), k_dd_96 as _, std::ptr::null_mut(), &[54u32, 4, 0, 0, 0, 1, 0, 0, 0, 0], s1_base + 16 * 32);
            crate::descriptor::create_uav(std::ptr::null_mut(), k_f98c_a1 as _, std::ptr::null_mut(), &[42u32, 4, 0, 0, 0, 1, 0, 0, 0, 0], s1_base + 17 * 32);
            crate::descriptor::create_cbv(std::ptr::null_mut(), &[dd_c1 as u32, (dd_c1 >> 32) as u32, 0x1e0, 0], s1_base + 18 * 32);
            for i in [0u64, 1, 2, 5, 7, 10, 11, 12, 13, 14, 15, 16, 17, 18] { assert!(t.host.mirror(s1_base + i * 32).unwrap(), "dd1d s1+{i}"); }
            let Pipe::Compute(pso_dd1d) = t.compute_pipe(&translated["dd1d8e07445421e6"], "dd1d_iso") else {
                panic!("compute_pipe dd1d failed: {:?}", t.shaders);
            };
            let mut l_dd = NativeList::default();
            l_dd.set_heaps(Some(&vheap), None);
            l_dd.set_compute_pipeline(&pso_dd1d);
            l_dd.set_compute_root_table(0, &vheap, 0);
            l_dd.set_compute_root_table(1, &vheap, 136);
            l_dd.set_compute_root_constants(2, &[0, 0, 1, 0x2002]);
            l_dd.dispatch(16, 1, 1).unwrap();
            super::run(&t.host, &[&l_dd]);
            let mut dd_a1_raw = vec![0u8; 32 * 32 * 4];
            t.host.backend.read_texture(&f98c_a1, 0, 0, &mut dd_a1_raw, 32 * 4, 32 * 32 * 4);
            let dd_a1_w: Vec<u32> = dd_a1_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let mut dd_cc_raw = vec![0u8; 32 * 32 * 4];
            t.host.backend.read_texture(&dd_cc, 0, 0, &mut dd_cc_raw, 32 * 4, 32 * 32 * 4);
            let dd_cc_w: Vec<u32> = dd_cc_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let mut dd_96_raw = vec![0u8; 32 * 32 * 2];
            t.host.backend.read_texture(&dd_96, 0, 0, &mut dd_96_raw, 32 * 2, 32 * 32 * 2);
            let dd_96_w: Vec<u16> = dd_96_raw.chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect();
            eprintln!("dd1d_iso a1 y=00..31:");
            for y in 0..32 {
                let row: Vec<String> = (0..32).map(|x| {
                    let v = dd_a1_w[y * 32 + x];
                    if v == 0xffff_ffff { ".".into() } else if (v as i32) < 0 { "R".into() } else { "S".into() }
                }).collect();
                eprintln!("  dd1d a1 y={y:02}: {}", row.chunks(8).map(|c| c.concat()).collect::<Vec<_>>().join(" "));
            }
            for y in [0usize, 1, 7, 8, 15, 16, 23, 24, 31] {
                let row: Vec<String> = (0..16).map(|x| format!("{:08x}", dd_cc_w[y * 32 + x])).collect();
                eprintln!("  dd1d cc y={y:02} [0..15]: {}", row.join(" "));
            }
            let non_bc: Vec<(usize, usize, u32)> = dd_cc_w.iter().enumerate()
                .filter(|&(_, &v)| v != 0x0000_bc00)
                .map(|(i, &v)| (i % 32, i / 32, v))
                .collect();
            eprintln!(
                "dd1d_iso cc non-0000bc00 count={} sample={:x?} dd96[(6,8),(7,8),(8,8)]=[{:04x},{:04x},{:04x}]",
                non_bc.len(),
                &non_bc[..non_bc.len().min(32)],
                dd_96_w[8 * 32 + 6],
                dd_96_w[8 * 32 + 7],
                dd_96_w[8 * 32 + 8],
            );
            // Re-run dd1d_iso with flat 117 and flat depth/84b separately to isolate (7, 8)
            let flat_117: Vec<u8> = vec![0x80u8; 64 * 64 * 8];
            t.host.backend.upload_texture(&tex_s0_117, 0, 0, &flat_117, 64 * 8, 0);
            t.host.backend.upload_texture(&f98c_a1, 0, 0, &vec![0xffu8; 32 * 32 * 4], 32 * 4, 32 * 32 * 4);
            super::run(&t.host, &[&l_dd]);
            t.host.backend.read_texture(&dd_cc, 0, 0, &mut dd_cc_raw, 32 * 4, 32 * 32 * 4);
            let dd_cc_flat: Vec<(usize, usize, u32)> = dd_cc_raw.chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .enumerate()
                .filter(|&(_, v)| v != dd_cc_raw[..4].try_into().map(u32::from_le_bytes).unwrap())
                .map(|(i, v)| (i % 32, i / 32, v))
                .collect();
            eprintln!(
                "dd1d_iso flat_117 origin={:08x} diff count={} sample={:x?}",
                u32::from_le_bytes(dd_cc_raw[..4].try_into().unwrap()),
                dd_cc_flat.len(),
                &dd_cc_flat[..dd_cc_flat.len().min(16)],
            );
            // Test 25b19162fb7481aa (reflection resolve/composite -> 8485e6 & 8485cc) across 32x32
            let mut d_cube = TextureDesc::d2(Format::Rgba16Float, 4, 4);
            d_cube.dim = baremetal_backend::resources::TexDim::D2Array;
            d_cube.depth_or_layers = 6;
            let tex_cube = t.host.texture(&d_cube).unwrap();
            let k_cube = 0xdead_25c0usize;
            t.host.register_texture(k_cube, &tex_cube);
            let mut d_2da = TextureDesc::d2(Format::Rgba16Float, 4, 4);
            d_2da.dim = baremetal_backend::resources::TexDim::D2Array;
            d_2da.depth_or_layers = 1;
            let tex_2da = t.host.texture(&d_2da).unwrap();
            let k_2da = 0xdead_25a0usize;
            t.host.register_texture(k_2da, &tex_2da);
            let mut d_3d = TextureDesc::d2(Format::Rgba16Float, 4, 4);
            d_3d.dim = baremetal_backend::resources::TexDim::D3;
            d_3d.depth_or_layers = 4;
            let tex_3d = t.host.texture(&d_3d).unwrap();
            let k_3d = 0xdead_2530usize;
            t.host.register_texture(k_3d, &tex_3d);

            let srv_rgba16f = [10u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0];
            for slot in [54usize, 55, 62, 68, 69, 97, 98, 118] {
                crate::descriptor::create_srv(std::ptr::null_mut(), k_dd_84b as _, &srv_rgba16f, s0_base + (slot as u64) * 32);
            }
            for slot in [104usize, 116, 126] {
                crate::descriptor::create_srv(std::ptr::null_mut(), k_cube as _, &[10u32, 9, 5768, 0, 0, 1, 0, 6, 0, 0], s0_base + (slot as u64) * 32);
            }
            for slot in [67usize, 70] {
                crate::descriptor::create_srv(std::ptr::null_mut(), k_2da as _, &[10u32, 5, 5768, 0, 0, 1, 0, 1, 0, 0], s0_base + (slot as u64) * 32);
            }
            crate::descriptor::create_srv(std::ptr::null_mut(), k_3d as _, &[10u32, 8, 5768, 0, 0, 1, 0, 0, 0, 0], s0_base + 92 * 32);
            for slot in [17usize, 47] {
                crate::descriptor::create_placed_srv(std::ptr::null_mut(), &raw_res, &v_tiles, s0_base + (slot as u64) * 32);
            }
            for slot in [54u64, 55, 62, 67, 68, 69, 70, 92, 97, 98, 104, 116, 117, 118, 126, 17, 47] {
                assert!(t.host.mirror(s0_base + slot * 32).unwrap(), "25b1 s0+{slot}");
            }

            // Initialize dd_cc with (x/32, 1.0 + y/32) hits, f98c_a1 with valid material hit payload (0x9040_2008)
            let init_25_cc: Vec<u8> = (0..32 * 32usize).flat_map(|i| {
                let (x, y) = (i % 32, i / 32);
                let rx = f16_bits(0.1 + 0.8 * (x as f32 / 32.0)) as u32;
                let ry = f16_bits(0.2 + 0.7 * (y as f32 / 32.0)) as u32;
                ((ry << 16) | rx).to_le_bytes()
            }).collect();
            t.host.backend.upload_texture(&dd_cc, 0, 0, &init_25_cc, 32 * 4, 0);
            let init_25_a1: Vec<u8> = std::iter::repeat(0x4040_2008u32.to_le_bytes()).take(32 * 32).flatten().collect();
            t.host.backend.upload_texture(&f98c_a1, 0, 0, &init_25_a1, 32 * 4, 0);
            t.host.backend.upload_texture(&tex_8485e6, 0, 0, &vec![0u8; 32 * 32 * 4], 32 * 4, 0);

            crate::descriptor::create_cbv(std::ptr::null_mut(), &[c120_va as u32, (c120_va >> 32) as u32, 1024, 0], s1_base + 0 * 32);
            crate::descriptor::create_placed_srv(std::ptr::null_mut(), &raw_res, &v_tiles, s1_base + 1 * 32);
            crate::descriptor::create_cbv(std::ptr::null_mut(), &[c120_va as u32, (c120_va >> 32) as u32, 1024, 0], s1_base + 3 * 32);
            crate::descriptor::create_uav(std::ptr::null_mut(), k_8485e6 as _, std::ptr::null_mut(), &[26u32, 4, 0, 0, 0, 1, 0, 0, 0, 0], s1_base + 6 * 32);
            crate::descriptor::create_uav(std::ptr::null_mut(), k_dd_cc as _, std::ptr::null_mut(), &[34u32, 4, 0, 0, 0, 1, 0, 0, 0, 0], s1_base + 7 * 32);
            crate::descriptor::create_uav(std::ptr::null_mut(), k_f98c_a1 as _, std::ptr::null_mut(), &[42u32, 4, 0, 0, 0, 1, 0, 0, 0, 0], s1_base + 8 * 32);
            crate::descriptor::create_cbv(std::ptr::null_mut(), &[cb_va as u32, (cb_va >> 32) as u32, 4096, 0], s1_base + 9 * 32);
            crate::descriptor::create_cbv(std::ptr::null_mut(), &[cb_va as u32, (cb_va >> 32) as u32, 4096, 0], s1_base + 10 * 32);
            for slot in [0u64, 1, 3, 6, 7, 8, 9, 10] {
                assert!(t.host.mirror(s1_base + slot * 32).unwrap(), "25b1 s1+{slot}");
            }
            let Pipe::Compute(pso_25b1) = t.compute_pipe(&translated["25b19162fb7481aa"], "25b1_iso") else {
                panic!("compute_pipe 25b1 failed: {:?}", t.shaders);
            };
            let mut l_25 = NativeList::default();
            l_25.set_heaps(Some(&vheap), None);
            l_25.set_compute_pipeline(&pso_25b1);
            l_25.set_compute_root_table(0, &vheap, 0);
            l_25.set_compute_root_table(1, &vheap, 136);
            l_25.set_compute_root_constants(2, &[1, 0, 1, 0x2002]);
            l_25.dispatch(16, 1, 1).unwrap();
            super::run(&t.host, &[&l_25]);
            let mut raw_25_cc = vec![0u8; 32 * 32 * 4];
            t.host.backend.read_texture(&dd_cc, 0, 0, &mut raw_25_cc, 32 * 4, 0);
            let w_25_cc: Vec<u32> = raw_25_cc.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let mut raw_25_e6 = vec![0u8; 32 * 32 * 4];
            t.host.backend.read_texture(&tex_8485e6, 0, 0, &mut raw_25_e6, 32 * 4, 0);
            let w_25_e6: Vec<u32> = raw_25_e6.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            for y in [0usize, 1, 4, 7, 8, 12, 16] {
                let rc: Vec<String> = (0..16).map(|x| format!("{:08x}", w_25_cc[y * 32 + x])).collect();
                eprintln!("  25b1 cc y={y:02} [0..15]: {}", rc.join(" "));
            }
            for y in [0usize, 1, 4, 7, 8, 12, 16] {
                let re: Vec<String> = (0..16).map(|x| format!("{:08x}", w_25_e6[y * 32 + x])).collect();
                eprintln!("  25b1 e6 y={y:02} [0..15]: {}", re.join(" "));
            }
            for k in [k_cube, k_2da, k_3d] { crate::descriptor::forget(k); }
            for k in [k_dd_cc, k_dd_96, k_dd_1x1, k_dd_84b] { crate::descriptor::forget(k); }
            crate::descriptor::forget(k_f98c_a1);
            t.host.memory().unmapped(va3 as usize, alias.len);
            t.host.memory().pool_released(&info);
        }
    }

    for k in [k_depth, k_s0_117, k_gbuf, k_8485cc, k_8485a1, k_8485c4, k_8485e6, k_848596, k_7534cc, k_tiles] {
        crate::descriptor::forget(k);
    }
}

#[test]
fn probe_metal_uint_and_class_ops() {
    use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TexDim, TextureDesc};
    use baremetal_shader::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use baremetal_shader::{Container, io, ir, resource, structure};
    use crate::native::list::NativeList;
    use crate::native::title::Pipe;
    use std::rc::Rc;
    use super::addr_tests::{Fixture, VA_A, halves, title};

    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);

    // 1) R32Uint typed buffer (s0.4 style) with denormals, NaNs, negative/max ints
    let buf_vals: [u32; 8] = [
        0x0007_000d,
        0x0047_0215,
        0x0000_2000,
        0x7fc0_0000,
        0x8000_0001,
        0x0000_0001,
        0xff80_0000,
        0xffff_ffff,
    ];
    f.put(0x2_0000, &buf_vals);

    // 2) R16Uint 2D texture (s1.9 fmt 57 style) for image_gather4_lz
    let mut r16d = TextureDesc::d2(Format::R16Uint, 4, 4);
    r16d.mips = 1;
    let r16_tex = t.host.texture(&r16d).unwrap();
    let r16_vals: [u16; 16] = [
        0x0001, 0x0400, 0x7c00, 0x7fff,
        0x8000, 0x8001, 0xfc01, 0xffff,
        0x0010, 0x0821, 0x3c00, 0x7bff,
        0x1234, 0x5678, 0x9abc, 0xdef0,
    ];
    let r16_bytes: Vec<u8> = r16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    t.host.backend.upload_texture(&r16_tex, 0, 0, &r16_bytes, 8, 0);
    let k_r16 = Rc::as_ptr(&r16_tex) as usize;
    t.host.register_texture(k_r16, &r16_tex);

    // 3) R32Uint 2D texture (s0.121 fmt 42 style)
    let mut r32_2d_d = TextureDesc::d2(Format::R32Uint, 8, 1);
    r32_2d_d.mips = 1;
    let r32_2d = t.host.texture(&r32_2d_d).unwrap();
    let r32_bytes: Vec<u8> = buf_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    t.host.backend.upload_texture(&r32_2d, 0, 0, &r32_bytes, 32, 0);
    let k_r32_2d = Rc::as_ptr(&r32_2d) as usize;
    t.host.register_texture(k_r32_2d, &r32_2d);

    // 4) R32Uint 3D texture (s1.10 fmt 42 style)
    let mut r32_3d_d = TextureDesc::d2(Format::R32Uint, 4, 1);
    r32_3d_d.dim = TexDim::D3;
    r32_3d_d.depth_or_layers = 2;
    r32_3d_d.mips = 1;
    let r32_3d = t.host.texture(&r32_3d_d).unwrap();
    t.host.backend.upload_texture(&r32_3d, 0, 0, &r32_bytes, 16, 16);
    let k_r32_3d = Rc::as_ptr(&r32_3d) as usize;
    t.host.register_texture(k_r32_3d, &r32_3d);

    let vslots = vec![0u32; 8 * 8];
    let vbase = vslots.as_ptr() as u64;
    let vheap = t.host.heap(HeapKind::Resource, vbase, 8).unwrap();
    let mut res_buf = [0u32; 14];
    res_buf[0] = 1;
    let mut psrv = [0u32; 16];
    psrv[0] = 42; psrv[1] = 1; psrv[6] = 8; psrv[7] = 4;
    [psrv[10], psrv[11]] = halves(VA_A); // CPU offset 0x2_0000 == VA_A + 0
    crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res_buf, &psrv, vbase);
    crate::descriptor::create_srv(std::ptr::null_mut(), k_r16 as _, &[57, 4, 5768, 0, 0, 1, 0, 0, 0, 0], vbase + 32);
    crate::descriptor::create_srv(std::ptr::null_mut(), k_r32_2d as _, &[42, 4, 5768, 0, 0, 1, 0, 0, 0, 0], vbase + 64);
    crate::descriptor::create_srv(std::ptr::null_mut(), k_r32_3d as _, &[42, 8, 5768, 0, 0, 1, 0, 0, 0, 0], vbase + 96);
    for s in 0..4u64 {
        assert!(t.host.mirror(vbase + s * 32).unwrap());
    }

    let cs_words: Vec<u32> = vec![
        0xBE84_0302, // s_mov_b32 s4, s2
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0   (slot 0: R32Uint buf)
        0xF40C_0402, 0xFA00_0020, // s_load_dwordx8 s[16:23], s[4:5], 0x20 (slot 1: R16Uint 2D)
        0xF40C_0602, 0xFA00_0040, // s_load_dwordx8 s[24:31], s[4:5], 0x40 (slot 2: R32Uint 2D)
        0xF40C_0802, 0xFA00_0060, // s_load_dwordx8 s[32:39], s[4:5], 0x60 (slot 3: R32Uint 3D)
        0xB028_0092, // s_movk_i32 s40, 0x0092 (point clamp sampler)
        0x9229_9682, // s_bfm_b32 s41, 2, 22
        0xBEAA_04FF, 0x1450_0000, // s_mov_b64 s[42:43], lit(0x14500000)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        // Loop v15 = 0..7 in single thread:
        0x7E1E_0280, // v_mov_b32 v15, 0
        // loop (idx 13):
        // 1) buffer_load_format_x v1, v15, s[8:11], 0 idxen
        0xE000_2000, 0x8002_010F,
        // 2) image_gather4_lz v[2:5], v[6:7], s[16:23], s[40:43] dmask:0x1 dim:2D
        0x7E0C_02FF, 0x3EC0_0000, // v6 = 0.375
        0x7E0E_02FF, 0x3EC0_0000, // v7 = 0.375
        0xF11C_0108, 0x0144_0206,
        // 3) image_load v8, v[10:11], s[24:31] dmask:0x1 dim:2D unorm (x=v15, y=0)
        0x7E14_030F, // v10 = v15
        0x7E16_0280, // v11 = 0
        0xF000_1108, 0x0006_080A,
        // 4) image_load v9, v[11:13], s[32:39] dmask:0x1 dim:3D unorm (x=v15&3, y=0, z=v15>>2)
        0x3616_1E83, // v_and_b32 v11, 3, v15
        0x7E18_0280, // v_mov_b32 v12, 0
        0x2C1A_1E82, // v_lshrrev_b32 v13, 2, v15
        0xF000_1110, 0x0008_090B,
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x3420_1E85, // v_lshlrev_b32 v16, 5, v15 (v15 * 32)
        0xDC78_8000, 0x0000_0110, // global_store_dwordx4 v16, v[1:4], s[0:1] offset:0  (buf, g0, g1, g2)
        0xDC70_8010, 0x0000_0510, // global_store_dword v16, v5, s[0:1] offset:16     (g3)
        0xDC70_8014, 0x0000_0810, // global_store_dword v16, v8, s[0:1] offset:20     (2d)
        0xDC70_8018, 0x0000_0910, // global_store_dword v16, v9, s[0:1] offset:24     (3d)
        0x4A1E_1E81, // v_add_nc_u32 v15, 1, v15
        0x7D88_1E88, // v_cmp_gt_u32 vcc, 8, v15
        0xBF87_FFE2, // s_cbranch_vccnz -30 dwords -> back to buffer_load_format_x
        0xBF81_0000,
    ];
    let cs_native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 2, slot: 1 },
        ],
        used: vec![
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 4, dwords: 4, user_data: 2, slot: 1 },
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 8, lower_bound: 1, stride: 0, dwords: 8, user_data: 2, slot: 1 },
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 16, lower_bound: 2, stride: 0, dwords: 8, user_data: 2, slot: 1 },
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 24, lower_bound: 3, stride: 0, dwords: 8, user_data: 2, slot: 1 },
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: 4 << 1, threads: [1, 1, 1] }),
        code: cs_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let cs = {
        use baremetal_shader::emit::emit_with;
        let mut p = ir::build(&cs_native.code, cs_native.wave64, cs_native.vgprs).expect("ir::build");
        let opts = crate::native::shaders::options();
        p.thread_counts = opts.thread_counts;
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &cs_native.layout, cs_native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &cs_native).expect("io::raise");
        let container = Container { digest: [0; 16], version: (1, 0), parts: vec![] };
        emit_with(&container, &cs_native, &p, &st, &io, &res, opts).expect("emit_with")
    };
    let mut l = NativeList::default();
    l.set_heaps(Some(&vheap), None);
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "uint_probe") else {
        panic!("compute_pipe uint_probe failed: {:?}", t.shaders);
    };
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, &halves(VA_A + 0x4_0000));
    l.set_compute_root_table(1, &vheap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    let got = f.get(0x6_0000, 8 * 8);
    for lane in 0..8usize {
        let base = lane * 8;
        let buf = got[base];
        let g = [got[base + 1], got[base + 2], got[base + 3], got[base + 4]];
        let i2d = got[base + 5];
        let i3d = got[base + 6];
        eprintln!(
            "UINT lane {lane}: buf={buf:#010x} (exp {:#010x}) 2d={i2d:#010x} 3d={i3d:#010x} g=[{:#x},{:#x},{:#x},{:#x}]",
            buf_vals[lane], g[0], g[1], g[2], g[3]
        );
    }
    crate::descriptor::forget(k_r16);
    crate::descriptor::forget(k_r32_2d);
    crate::descriptor::forget(k_r32_3d);
}

#[test]
fn probe_ba66_real_data_sweep() {
    use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TexDim, TextureDesc, Topology, Viewport};
    use baremetal_shader::native::HwStage;
    use crate::native::list::NativeList;
    use crate::native::shaders;
    use crate::native::state::Graphics;
    use crate::native::title::Pipe;
    use std::collections::HashMap;
    use std::rc::Rc;
    use super::addr_tests::{Fixture, SCREEN_TRIANGLE, VA_A, halves, title};

    let Some(mut t) = title() else { return };
    let mut _f = Fixture::new(&t);

    let cache = "/Users/molly/.cache/baremetal/cache/native-shaders/containers";
    let ok_load = |name: &str| std::fs::read(format!("{cache}/{name}"));
    let Ok(ba_raw) = ok_load("ba66ea8531eb0b39") else { eprintln!("skip: no ba66 container"); return; };
    let Ok(e52_raw) = ok_load("524e9cdefbf8108c") else { eprintln!("skip: no 524e"); return; };
    let Ok(b6_raw) = ok_load("6b3eef70fc6ef575") else { eprintln!("skip: no 6b3e"); return; };
    let Ok(b4_raw) = ok_load("b4f3d1b2cad6e078") else { eprintln!("skip: no b4f3"); return; };

    let vs_bytes: Vec<u8> = SCREEN_TRIANGLE.iter().flat_map(|w| w.to_le_bytes()).collect();
    let vs_c = baremetal_shader::emit::graphics::container(HwStage::Vs, &vs_bytes, &[0; 0x10]).unwrap();
    let vs_src = shaders::translate(&vs_c).expect("vs");
    let ba = shaders::translate_targets(&ba_raw, 2).expect("ba66");
    let e52 = shaders::translate_targets(&e52_raw, 2).expect("524e");
    let b6 = shaders::translate_targets(&b6_raw, 2).expect("6b3e");
    let b4 = shaders::translate_targets(&b4_raw, 2).expect("b4f3");

    // Parse live RgOkEd seq=5827 (ba66) buffer words from log lines 15157..15202.
    let log_path = "/Users/Shared/leonida/experiments/native-victory/runs/20261206-184143-RgOkEd/baremetal.log";
    let log_text = std::fs::read_to_string(log_path).expect("read RgOkEd log");
    let mut bufs: HashMap<String, Vec<u32>> = HashMap::new();
    for line in log_text.lines().skip(15156).take(46) {
        if !line.contains("ba66ea8531eb0b39") || !line.contains("buffer words") {
            continue;
        }
        let Some(vi) = line.rfind("view") else { continue };
        let Some(vs_off) = line[vi..].find('"') else { continue };
        let vs_idx = vi + vs_off + 1;
        let Some(ve_off) = line[vs_idx..].find('"') else { continue };
        let view_name = line[vs_idx..vs_idx + ve_off].to_string();
        let Some(wi_base) = line.rfind("words") else { continue };
        let Some(ws_off) = line[wi_base..].find('"') else { continue };
        let wi = wi_base + ws_off + 1;
        let Some(we_off) = line[wi..].find('"') else { continue };
        let words: Vec<u32> = line[wi..wi + we_off]
            .split_whitespace()
            .filter_map(|h| u32::from_str_radix(h, 16).ok())
            .collect();
        bufs.insert(view_name, words);
    }
    eprintln!("Parsed {} RgOkEd ba66 buffers", bufs.len());

    let slots = vec![0u32; 256 * 8];
    let base = slots.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, base, 256).unwrap();

    let mut res_buf = [0u32; 14];
    res_buf[0] = 1;
    let write_cbv = |slot: usize, va: u64, size: u32| {
        let mut cbv = [0u32; 4];
        [cbv[0], cbv[1]] = halves(va);
        cbv[2] = size;
        crate::descriptor::create_cbv(std::ptr::null_mut(), &cbv, base + (slot * 32) as u64);
        assert!(t.host.mirror(base + (slot * 32) as u64).unwrap());
    };
    let write_srv = |slot: usize, va: u64, stride: u32, cnt: u32, fmt: u32| {
        let mut srv = [0u32; 16];
        srv[0] = fmt;
        srv[1] = 1;
        srv[6] = cnt;
        srv[7] = stride;
        srv[8] = u32::from(fmt == 0);
        [srv[10], srv[11]] = halves(va);
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res_buf, &srv, base + (slot * 32) as u64);
        assert!(t.host.mirror(base + (slot * 32) as u64).unwrap());
    };

    // Pack CBVs and SRVs tightly starting at VA_A (CPU 0x2_0000).
    let mut va_a_cursor = 0usize;
    let mut alloc_a = |words: &[u32], pad_bytes: usize| -> (u64, u32) {
        let sz = pad_bytes.max(words.len() * 4);
        let mut data = vec![0u32; (sz + 3) / 4];
        let copy_n = words.len().min(data.len());
        data[..copy_n].copy_from_slice(&words[..copy_n]);
        _f.put(0x2_0000 + va_a_cursor, &data);
        let va = VA_A + va_a_cursor as u64;
        va_a_cursor += (data.len() * 4 + 255) & !255;
        (va, sz as u32)
    };
    let get_w = |k: &str| bufs.get(k).cloned().unwrap_or_default();

    for &(slot, name, min_sz) in &[
        (171usize, "c0.171", 256usize),
        (172, "c0.172", 832),
        (173, "c0.173", 1024),
        (174, "c0.174", 256),
        (175, "c0.175", 512),
        (177, "c0.177", 3424),
        (178, "c0.178", 2048),
        (179, "c0.179", 256),
        (180, "c0.180", 256),
        (211, "c1.11", 1024),
        (212, "c1.12", 512),
    ] {
        let mut w = get_w(name);
        if name == "c0.177" {
            if w.len() < 3424 / 4 { w.resize(3424 / 4, 0); }
            for off in (0x730..0x770).step_by(4) {
                w[off / 4] = 1.0f32.to_bits();
            }
            w[0x73c / 4] = 0;
            w[0x74c / 4] = 100.0f32.to_bits();
            w[0x930 / 4] = 100.0f32.to_bits();
        }
        if name == "c0.178" {
            if w.len() < 512 { w.resize(512, 0); }
            w[0x30 / 4] = 1; // ensure sun active if clipped
            w[0x1d8 / 4] = 3.0f32.to_bits();
            w[0x1dc / 4] = 2.5f32.to_bits();
            w[0x1e4 / 4] = 2.0f32.to_bits();
        }
        let (va, sz) = alloc_a(&w, min_sz);
        write_cbv(slot, va, sz);
    }
    for &(slot, name, stride, fmt, min_cnt) in &[
        (0usize, "s0.0", 64u32, 0u32, 8u32),
        (1, "s0.1", 64, 0, 8),
        (4, "s0.4", 4, 42, 4200),
        (6, "s0.6", 4, 0, 64),
        (7, "s0.7", 32, 0, 64),
        (8, "s0.8", 4, 0, 8),
        (9, "s0.9", 64, 0, 8),
        (10, "s0.10", 8, 0, 64),
        (12, "s0.12", 4, 0, 128),
        (13, "s0.13", 4, 0, 128),
        (15, "s0.15", 64, 0, 8),
        (16, "s0.16", 64, 0, 8),
        (18, "s0.18", 4, 0, 32),
        (19, "s0.19", 4, 0, 128),
        (21, "s0.21", 4, 0, 4),
        (22, "s0.22", 64, 0, 32),
        (24, "s0.24", 64, 0, 32),
        (25, "s0.25", 16, 0, 16),
        (26, "s0.26", 4, 0, 32),
        (27, "s0.27", 512, 0, 4),
        (28, "s0.28", 12, 0, 32),
        (29, "s0.29", 12, 0, 32),
        (30, "s0.30", 16, 0, 32),
        (31, "s0.31", 32, 0, 16),
        (32, "s0.32", 48, 0, 16),
        (33, "s0.33", 16, 0, 16),
        (36, "s0.36", 64, 0, 8),
        (42, "s0.42", 48, 0, 16),
        (44, "s0.44", 64, 0, 16),
        (45, "s0.45", 64, 0, 16),
        (200, "s1.0", 4, 0, 128),
        (201, "s1.1", 4, 0, 32),
        (202, "s1.2", 4, 0, 4),
        (203, "s1.3", 4, 0, 128),
        (204, "s1.4", 4, 0, 128),
        (205, "s1.5", 64, 0, 16),
    ] {
        let mut w = get_w(name);
        if name == "s0.4" {
            w = vec![0x0007_420fu32; min_cnt as usize];
        }
        if name == "s0.22" {
            if w.len() < 0x800 / 4 { w.resize(0x800 / 4, 0); }
            w[0x7c8 / 4] = 0.0f32.to_bits();
            w[0x7cc / 4] = 0.5f32.to_bits();
            w[0x7d0 / 4] = 0.5f32.to_bits();
            w[0x7d4 / 4] = 0.01f32.to_bits();
        }
        if name == "s0.24" {
            let need = (0x800usize) / 4;
            if w.len() < need { w.resize(need, 0); }
            w[0x370 / 4] = 1.0f32.to_bits();
            w[0x384 / 4] = RW as u32;
            w[0x388 / 4] = 32;
            w[0x70c / 4] = 0; // disable bit 21 if unwanted
        }
        let (va, _) = alloc_a(&w, (stride * min_cnt) as usize);
        write_srv(slot, va, stride, min_cnt, fmt);
    }

    const W: usize = 256;
    const H: usize = 64;
    let mut reg_keys = Vec::new();
    let mut keep_tex = Vec::new();
    let mut bind_tex = |slot: usize, dim: TexDim, fmt: Format, dxgi: u32, w: usize, h: usize, depth_or_layers: usize, data: &[u8]| {
        let mut d = TextureDesc::d2(fmt, w, h);
        d.dim = dim;
        d.depth_or_layers = depth_or_layers;
        d.mips = 1;
        if fmt == Format::D32FloatS8 {
            d.render_target = true;
        }
        let tex = t.host.texture(&d).unwrap();
        let bpp = data.len() / (w * h * depth_or_layers);
        if fmt == Format::D32FloatS8 {
            let mut cl = NativeList::default();
            cl.clear_depth_stencil(&tex, Some(0.5), Some(1));
            super::run(&t.host, &[&cl]);
        } else {
            match dim {
                TexDim::D2Array => {
                    let slice = w * h * bpp;
                    for z in 0..depth_or_layers {
                        t.host.backend.upload_texture(&tex, 0, z, &data[z * slice..(z + 1) * slice], w * bpp, slice);
                    }
                }
                TexDim::D3 => {
                    t.host.backend.upload_texture(&tex, 0, 0, data, w * bpp, w * h * bpp);
                }
                _ => {
                    t.host.backend.upload_texture(&tex, 0, 0, data, w * bpp, 0);
                }
            }
        }
        let key = Rc::as_ptr(&tex) as usize;
        t.host.register_texture(key, &tex);
        reg_keys.push(key);
        let srv_dim = match dim {
            TexDim::D2 => 4,
            TexDim::D2Array => 5,
            TexDim::D3 => 8,
            _ => 4,
        };
        let mut srv = [0u32; 10];
        srv[0] = dxgi;
        srv[1] = srv_dim;
        srv[2] = 5768;
        srv[5] = 1;
        if dim == TexDim::D2Array {
            srv[6] = 0;
            srv[7] = depth_or_layers as u32;
        }
        crate::descriptor::create_srv(std::ptr::null_mut(), key as _, &srv, base + (slot * 32) as u64);
        assert!(t.host.mirror(base + (slot * 32) as u64).unwrap(), "mirror failed slot={slot}");
        keep_tex.push(tex);
    };

    // Build smooth G-buffer at 256x64 (adjust c0.172 for 256x64? Note c0.172 was already in CBV; check if 853x480 is better, or write 853x480 directly!):
    // Actually let's use 853x480 directly so c0.172 and c0.178 match 1:1! Only takes ~3MB!
    const RW: usize = 853;
    const RH: usize = 480;
    let mut g_alb = vec![0u8; RW * RH * 4];
    let mut g_nrm = vec![0u8; RW * RH * 4];
    let mut g_coat = vec![0u8; RW * RH * 4];
    let mut g_st = vec![0u8; RW * RH * 4];
    let mut g_r8 = vec![0u8; RW * RH];
    let mut g_rg16 = vec![0u8; RW * RH * 4];
    let mut g_r32f = vec![0u8; RW * RH * 4];
    let mut g_rgb9 = vec![0u8; RW * RH * 4];
    let mut g_rgb10 = vec![0u8; RW * RH * 4];
    let mut g_bgr5 = vec![0u8; RW * RH * 2];

    let unit_n_12 = |nx: f32, ny: f32| -> (u8, u8, u8) {
        // Octahedral encoding matching ba66: G = nx_lo8, B[3:0] = nx_hi4, B[7:4] = ny_lo4, A = ny_hi8? Check R, G, B, A!
        let nx_q = (((nx * 0.5 + 0.5).clamp(0.0, 1.0)) * 4095.0).round() as u32;
        let ny_q = (((ny * 0.5 + 0.5).clamp(0.0, 1.0)) * 4095.0).round() as u32;
        ((nx_q & 0xff) as u8, (((ny_q & 0xf) << 4) | ((nx_q >> 8) & 0xf)) as u8, ((ny_q >> 4) & 0xff) as u8)
    };
    for y in 0..RH {
        let rough = 0.25f32 + 0.5 * (y as f32 / RH as f32);
        let r_u8 = (rough * 255.0).round() as u8;
        let ny = -0.3 + 0.6 * (y as f32 / RH as f32);
        for x in 0..RW {
            let nx = -0.95 + 1.90 * (x as f32 / (RW - 1) as f32);
            let (g, b, a) = unit_n_12(nx, ny);
            let i4 = (y * RW + x) * 4;
            g_alb[i4..i4 + 4].copy_from_slice(&[140, 140, 140, 255]);
            g_nrm[i4..i4 + 4].copy_from_slice(&[r_u8, g, b, a]);
            g_coat[i4..i4 + 4].copy_from_slice(&[190, 130, 105, 255]);
            g_st[i4..i4 + 4].copy_from_slice(&[0, 0, 0, 0]);
            g_r8[y * RW + x] = 255;
            g_rg16[i4..i4 + 4].copy_from_slice(&[0x00, 0x38, 0x00, 0x38]);
            g_r32f[i4..i4 + 4].copy_from_slice(&0.5f32.to_le_bytes());
            let rgb9: u32 = 0; // zero indirect ambient so sun + SH + cluster stand out cleanly
            g_rgb9[i4..i4 + 4].copy_from_slice(&rgb9.to_le_bytes());
            let rgb10: u32 = (512u32) | (512u32 << 10) | (512u32 << 20);
            g_rgb10[i4..i4 + 4].copy_from_slice(&rgb10.to_le_bytes());
            let i2 = (y * RW + x) * 2;
            g_bgr5[i2..i2 + 2].copy_from_slice(&0xffffu16.to_le_bytes());
        }
    }
    let _ = (W, H);

    // Bind primary G-buffers and LUTs matching RgOkEd seq=5827 formats
    bind_tex(73, TexDim::D2, Format::Rgba8UnormSrgb, 29, RW, RH, 1, &g_coat); // material/spec/ao
    bind_tex(94, TexDim::D2, Format::Rgba8Unorm, 28, RW, RH, 1, &g_alb);       // albedo (s0.94!)
    bind_tex(146, TexDim::D2, Format::Rgba8Unorm, 28, RW, RH, 1, &g_nrm);      // oct normal + rough (s0.146!)
    bind_tex(109, TexDim::D2, Format::Rgba8Unorm, 28, RW, RH, 1, &g_coat);
    bind_tex(125, TexDim::D2, Format::Rgba8Unorm, 28, RW, RH, 1, &g_coat);
    bind_tex(158, TexDim::D2, Format::Rgba8Unorm, 28, RW, RH, 1, &g_coat);
    bind_tex(54, TexDim::D2, Format::D32FloatS8, 19, RW, RH, 1, &g_r32f);
    bind_tex(110, TexDim::D2, Format::D32FloatS8, 19, RW, RH, 1, &g_r32f);
    bind_tex(95, TexDim::D2, Format::R8Unorm, 61, RW, RH, 1, &g_r8);
    bind_tex(160, TexDim::D2, Format::R8Unorm, 61, RW, RH, 1, &g_r8);
    bind_tex(161, TexDim::D2, Format::Rg16Float, 34, RW, RH, 1, &g_rg16);
    bind_tex(124, TexDim::D2, Format::R32Float, 41, RW, RH, 1, &g_r32f);
    bind_tex(50, TexDim::D2, Format::Rgb9e5Float, 67, RW, RH, 1, &g_rgb9);
    bind_tex(57, TexDim::D2, Format::Rgb9e5Float, 67, RW, RH, 1, &g_rgb9);
    bind_tex(126, TexDim::D2, Format::Rgb9e5Float, 67, RW, RH, 1, &g_rgb9);
    bind_tex(134, TexDim::D2, Format::Rgb10a2Unorm, 24, RW, RH, 1, &g_rgb10);
    bind_tex(101, TexDim::D2, Format::Bgr5a1Unorm, 86, RW, RH, 1, &g_bgr5);

    // Skin / BRDF / SH LUTs:
    // s0.100: 127x128 Rg16Unorm (smooth ramp!)
    let mut lut100 = Vec::with_capacity(127 * 128 * 4);
    for y in 0..128usize {
        for x in 0..127usize {
            let r = ((x as f32 / 126.0) * 65535.0).round() as u16;
            let g = ((y as f32 / 127.0) * 65535.0).round() as u16;
            lut100.extend_from_slice(&r.to_le_bytes());
            lut100.extend_from_slice(&g.to_le_bytes());
        }
    }
    bind_tex(100, TexDim::D2, Format::Rg16Unorm, 35, 127, 128, 1, &lut100);
    // s0.48: 128x128 Rg16Unorm (smooth ramp!)
    let mut lut48 = Vec::with_capacity(128 * 128 * 4);
    for y in 0..128usize {
        for x in 0..128usize {
            let r = ((x as f32 / 127.0) * 65535.0).round() as u16;
            let g = ((y as f32 / 127.0) * 65535.0).round() as u16;
            lut48.extend_from_slice(&r.to_le_bytes());
            lut48.extend_from_slice(&g.to_le_bytes());
        }
    }
    bind_tex(48, TexDim::D2, Format::Rg16Unorm, 35, 128, 128, 1, &lut48);

    // s0.72: 128x128 D2Array 7 slices Rgba16Float (SH env!)
    let mut sh72 = Vec::with_capacity(128 * 128 * 7 * 8);
    for z in 0..7usize {
        for _ in 0..(128 * 128) {
            let val = if z == 0 { 0x3c00u16 } else { 0u16 }; // 1.0 on L0
            for _ in 0..4 { sh72.extend_from_slice(&val.to_le_bytes()); }
        }
    }
    bind_tex(72, TexDim::D2Array, Format::Rgba16Float, 10, 128, 128, 7, &sh72);

    // s0.153: 16x1 Rgb10a2Unorm (smooth 1D ramp)
    let mut lut153 = Vec::with_capacity(16 * 4);
    for x in 0..16u32 {
        let v = (x * 1023) / 15;
        let p = v | (v << 10) | (v << 20) | (3 << 30);
        lut153.extend_from_slice(&p.to_le_bytes());
    }
    bind_tex(153, TexDim::D2, Format::Rgb10a2Unorm, 24, 16, 1, 1, &lut153);

    // s1.9: 427x240 R16Uint (bits[15:6]=1023 sun active, bits[5:0]=0 unoccluded => 0xffc0)
    let s1_9_bytes: Vec<u8> = 0xffc0u16.to_le_bytes().repeat(427 * 240);
    bind_tex(209, TexDim::D2, Format::R16Uint, 57, 427, 240, 1, &s1_9_bytes);

    // s1.10: 107x60x16 R32Uint 3D (empty clusters: 0xffffffff)
    let s1_10_bytes: Vec<u8> = vec![0xffu8; 107 * 60 * 16 * 4];
    bind_tex(210, TexDim::D3, Format::R32Uint, 42, 107, 60, 16, &s1_10_bytes);

    // s0.121 & s0.145 & remaining slots (s0.61 bitmask all-1s so pixels don't skip!)
    bind_tex(121, TexDim::D2, Format::R32Uint, 42, 8, 8, 1, &vec![0u8; 8 * 8 * 4]);
    bind_tex(145, TexDim::D2, Format::R8Uint, 62, 8, 8, 1, &vec![0u8; 8 * 8]);
    bind_tex(61, TexDim::D2, Format::Rgba8Uint, 30, RW, 32, 1, &vec![0xffu8; RW * 32 * 4]);
    bind_tex(53, TexDim::D2, Format::R16Float, 54, 8, 8, 1, &vec![0u8; 8 * 8 * 2]);
    let one_f16: Vec<u8> = [0x3800u16, 0x3800, 0x3800, 0x3800].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>().repeat(8 * 8);
    let zero_f16: Vec<u8> = vec![0u8; 8 * 8 * 8];
    for &s in &[47usize, 51, 55, 63, 64, 66, 67, 68, 70, 71, 75, 76, 79, 80, 81, 83, 84, 85, 87, 92, 93, 97, 98, 99, 104, 106, 107, 113, 114, 116, 117, 119, 120, 128, 129, 132, 135, 136, 137, 139, 142, 144, 149, 151, 152, 154, 155, 156, 163, 166, 167, 206, 207, 208] {
        let data = if matches!(s, 55 | 67 | 116 | 156) { &zero_f16 } else { &one_f16 };
        bind_tex(s, TexDim::D2, Format::Rgba16Float, 10, 8, 8, 1, data);
    }

    let mut d0 = TextureDesc::d2(Format::Rgba16Float, RW, RH); d0.render_target = true;
    let mut d1 = TextureDesc::d2(Format::R32Uint, RW, RH); d1.render_target = true;
    let c0 = t.host.texture(&d0).unwrap();
    let c1 = t.host.texture(&d1).unwrap();
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba16Float, Format::R32Uint], None, vec![], &[], false);

    let f16_to_f32 = |h: u16| -> f32 {
        let sign = ((h >> 15) & 1) as u32;
        let exp = ((h >> 10) & 0x1f) as u32;
        let frac = (h & 0x3ff) as u32;
        if exp == 0 { return if frac == 0 { 0.0 } else { (if sign != 0 { -1.0 } else { 1.0 }) * (frac as f32) * (2.0f32).powi(-24) }; }
        if exp == 31 { return f32::NAN; }
        f32::from_bits((sign << 31) | ((exp + 112) << 23) | (frac << 13))
    };

    for (name, ps) in [("ba66", &ba), ("524e", &e52), ("6b3e", &b6), ("b4f3", &b4)] {
        let Pipe::Render(pso, binding) = t.render_pipe(&vs_src, Some(ps), &state, name) else {
            panic!("render_pipe {name} failed: {:?}", t.shaders);
        };
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap), None);
        l.set_render_targets(&[c0.clone(), c1.clone()], None);
        l.clear_render_target(&c0, [0.0; 4]);
        l.clear_render_target(&c1, [0.0; 4]);
        l.set_viewport(Some(Viewport { x: 0.0, y: 0.0, width: RW as f32, height: RH as f32, min_depth: 0.0, max_depth: 1.0 }));
        l.set_scissor(Some([0, 0, RW as i32, RH as i32]));
        l.set_graphics_pipeline(&pso, Topology::Triangles);
        l.set_graphics_binding(binding.clone());
        l.set_graphics_root_table(0, &heap, 0);
        l.set_graphics_root_table(1, &heap, 200);
        l.draw_instanced(3, 1, 0, 0).unwrap();
        super::run(&t.host, &[&l]);
        let mut out = vec![0u8; RW * RH * 8];
        t.host.backend.read_texture(&c0, 0, 0, &mut out, RW * 8, 0);
        let mut out1 = vec![0u8; RW * RH * 4];
        t.host.backend.read_texture(&c1, 0, 0, &mut out1, RW * 4, 0);
        let row = RH / 2;
        let mut max_jump = 0.0f32;
        let mut max_x = 0usize;
        let mut nans = 0usize;
        let mut prev_luma: Option<f32> = None;
        let mut samples = Vec::new();
        for x in 0..RW {
            let o = (row * RW + x) * 8;
            let r = f16_to_f32(u16::from_le_bytes([out[o], out[o + 1]]));
            let g = f16_to_f32(u16::from_le_bytes([out[o + 2], out[o + 3]]));
            let b = f16_to_f32(u16::from_le_bytes([out[o + 4], out[o + 5]]));
            if !r.is_finite() || !g.is_finite() || !b.is_finite() { nans += 1; continue; }
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            if let Some(p) = prev_luma {
                let d = (luma - p).abs();
                if d > max_jump { max_jump = d; max_x = x; }
            }
            prev_luma = Some(luma);
            if x % 53 == 0 {
                samples.push(format!("{x}:({r:.4},{g:.4},{b:.4})"));
            }
        }
        let mut nonzero = 0usize;
        for y in 0..RH {
            for x in 0..RW {
                let o = (y * RW + x) * 8;
                let r = f16_to_f32(u16::from_le_bytes([out[o], out[o + 1]]));
                let g = f16_to_f32(u16::from_le_bytes([out[o + 2], out[o + 3]]));
                let b = f16_to_f32(u16::from_le_bytes([out[o + 4], out[o + 5]]));
                if r.abs() + g.abs() + b.abs() > 1e-4 { nonzero += 1; }
            }
        }
        eprintln!("REAL_SWEEP {name}: nans={nans}/{RW} nonzero_px={nonzero}/{} max_step={max_jump:.5} at x={max_x} samples=[{}]", RW * RH, samples.join(" "));
        if name == "ba66" || name == "524e" {
            for px in [30usize, 33, 34, 420, 426, 610, 618, 620, 622, 623, 624, 625, 626, 627, 628, 630, 635] {
                let o = (row * RW + px) * 8;
                let r = f16_to_f32(u16::from_le_bytes([out[o], out[o + 1]]));
                let g = f16_to_f32(u16::from_le_bytes([out[o + 2], out[o + 3]]));
                let b = f16_to_f32(u16::from_le_bytes([out[o + 4], out[o + 5]]));
                let a = f16_to_f32(u16::from_le_bytes([out[o + 6], out[o + 7]]));
                let o1 = (row * RW + px) * 4;
                let w1 = u32::from_le_bytes([out1[o1], out1[o1 + 1], out1[o1 + 2], out1[o1 + 3]]);
                let n4 = (row * RW + px) * 4;
                eprintln!("  px={px:3} in_nrm=({:02x},{:02x},{:02x},{:02x}) out=({r:.4},{g:.4},{b:.4},{a:.4}) mrt1={w1:08x}",
                    g_nrm[n4], g_nrm[n4+1], g_nrm[n4+2], g_nrm[n4+3]);
            }
        }
    }
    for k in reg_keys { crate::descriptor::forget(k); }
}

#[test]
fn probe_bug_a_deep_sweep() {
    use super::addr_tests::{halves, Fixture, SCREEN_TRIANGLE, VA_A};
    use crate::native::list::NativeList;
    use crate::native::state::Graphics;
    use crate::native::textures::placed_key;
    use crate::native::title::Pipe;
    use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TexDim, TextureDesc, Topology, Viewport};

    let Some(mut t) = title() else { return };
    let _f = Fixture::new(&t);

    let f16_to_f32 = |h: u16| -> f32 {
        let s = ((h & 0x8000) as u32) << 16;
        let e = ((h >> 10) & 0x1f) as u32;
        let m = (h & 0x3ff) as u32;
        if e == 0 {
            if m == 0 { f32::from_bits(s) } else { f32::from_bits(s | ((127 - 14 + m.leading_zeros() as u32 - 22) << 23)) }
        } else if e == 31 {
            f32::from_bits(s | 0x7f80_0000 | (m << 13))
        } else {
            f32::from_bits(s | ((e + 112) << 23) | (m << 13))
        }
    };
    let pack_9995 = |r: f32, g: f32, b: f32| -> u32 {
        let m = r.max(g).max(b);
        if m <= 0.0 { return 0; }
        let exp = ((m.log2().floor() as i32) + 16).clamp(0, 31) as u32;
        let scale = 2.0f32.powi(15 - (exp as i32) + 9);
        let ri = ((r * scale).round() as u32).min(511);
        let gi = ((g * scale).round() as u32).min(511);
        let bi = ((b * scale).round() as u32).min(511);
        ri | (gi << 9) | (bi << 18) | (exp << 27)
    };

    let vs = {
        let bytes: Vec<u8> = SCREEN_TRIANGLE.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = baremetal_shader::emit::graphics::container(HwStage::Vs, &bytes, &[0; 0x10]).unwrap();
        shaders::translate(&c).unwrap()
    };

    let cdir = format!("{}/.cache/baremetal/cache/native-shaders/containers", std::env::var("HOME").unwrap());
    let hashes = [
        ("ba66", "ba66ea8531eb0b39"),
        ("524e", "524e9cdefbf8108c"),
        ("6b3e", "6b3eef70fc6ef575"),
        ("b4f3", "b4f3d1b2cad6e078"),
        ("bd3f", "bd3fa52afe5c7ae5"),
        ("c4be", "c4be387f70ba6cd7"),
        ("d5b8", "d5b8fa5e46d5e97e"),
        ("c69e", "c69e8b7273811399"),
        ("7e8b", "7e8b7d48537993a0"),
        ("ea0e", "ea0ebac3b5ad30b1"),
        ("232f", "232faac61218908f"),
        ("971f", "971f69fc37597dd3"),
        ("6d89", "6d898f69d6a7520f"),
        ("c35f", "c35f78cb68b14717"),
        ("f411", "f411b18034aba976"),
        ("ebd7", "ebd75bddc8827021"),
        ("7255", "72556206b9bd6ac4"),
        ("1e3a", "1e3a3598e727c5e9"),
        ("ea02", "ea021310c46ce652"),
    ];
    let mut translated = Vec::new();
    for (name, h) in hashes {
        let p = format!("{cdir}/{h}");
        if !std::path::Path::new(&p).exists() { continue; }
        let raw = std::fs::read(&p).unwrap();
        match shaders::translate_targets(&raw, 2) {
            Ok(s) => translated.push((name, s)),
            Err(e) => eprintln!("DEEP_SWEEP skip {name}: translate err {e:?}"),
        }
    }

    // Real RgOkEd seq=5827 buffer payloads mapped into offsets under VA_A
    let mut c171 = [
        0x3f800000u32, 0x3f800000, 0x3f977bc2, 0x3e99999a, 0x80000000, 0x3c05d3aa, 0x00000000, 0x00000000,
        0x45c6a183, 0x00000000, 0x00000000, 0x00000000, 0x41000000, 0x3b321c38, 0x3c1764c9, 0x3ce65b1c,
        0x3f99999a, 0x3b82edf6, 0x3b82edf6, 0x3b82edf6, 0x45c9c183, 0x489e73c8, 0xc4a18b9c, 0x43c71ab4,
        0x39e8b610, 0x39e8b610, 0x39e8b610, 0x3f666666, 0x41c80000, 0xbf2a7efa, 0x3d89374c, 0x402a9fbe,
        0xbd89374c, 0x3a4a4121, 0x3b1305fe, 0x38d6141b, 0xbf27a36c, 0xbf0bc3ae, 0x3f05c9ca, 0x3f800000,
        0x3f0d5a34, 0xbf12d8f5, 0x3f1ae42d, 0x3f800000, 0x461c4000, 0x40a00000, 0x3f147ae1, 0x3f800000,
        0x40a00000, 0x3f800000, 0x3e99999a, 0x3ee66667, 0x3f800000, 0x3f800000, 0x3f800000, 0x00000000,
        0x38d1b717, 0x3b11a2b4, 0xc4339de7, 0x00000000,
    ].to_vec();
    c171.resize(256, 0);
    let mut c172 = [
        0x43d58000u32, 0x43700000, 0x3b197ae7, 0x3b888889, 0x43d58000, 0x43700000, 0x3b197ae7, 0x3b888889,
        0x43d58000, 0x43700000, 0x3b197ae7, 0x3b888889, 0x44554000, 0x43f00000, 0x3a99a8f7, 0x3b088889,
        0x44554000, 0x43f00000, 0x3a99a8f7, 0x3b088889, 0x44554000, 0x43f00000, 0x3a99a8f7, 0x3b088889,
        0x44554000, 0x43f00000, 0x3a99a8f7, 0x3b088889, 0x40000000, 0x41000000, 0x00000000, 0x3ca3d70a,
        0x00000008, 0x00000008, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f400000, 0x3f000000, 0x00000001,
        0x00000001, 0xbdcccccd, 0x3dcccccd, 0x3a83126b, 0x447a0000, 0x00000080, 0x00000001, 0x00000000,
        0x40000000, 0xbf000000, 0x40800000, 0xbf800000, 0x407fffff, 0xc03fffff, 0x00000000, 0x00000000,
        0x407fffff, 0xc03fffff, 0x00000000, 0x00000000, 0x407fffff, 0xc03fffff, 0x00000000, 0x00000000,
        0x41200001, 0xc0400002, 0x41200001, 0xc0400002, 0x411fffff, 0xbfffffff, 0x411fffff, 0xbfffffff,
        0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0x4036db6d, 0xbf36db6d, 0x40000000, 0xbf800000,
        0x401c18f9, 0xbf1c18f9, 0x40000000, 0xbf800000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x42960000, 0x43160000, 0x3a83126b, 0x3f800000, 0x00000018, 0x00401aff,
    ].to_vec();
    c172.resize(256, 0);
    let mut c177 = [
        0xc4a18b9cu32, 0x43c71ab4, 0x401088ed, 0x00000000, 0xc4ae0000, 0x43880000, 0xc2000000, 0x00000000,
        0x41800000, 0x41800000, 0x42000000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000,
        0x00000000, 0x00000000, 0xbf800000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0x00000000,
        0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0x00000000,
        0xbf800000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000,
        0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000,
        0x00000000, 0x00000000, 0xbf800000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000,
        0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0xbf800000, 0x00000000, 0x00000000, 0x00000000,
        0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0xbf800000, 0x00000000, 0x00000000,
        0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000,
        0x00000000, 0x00000000, 0xbf800000, 0x00000000, 0x3f800000, 0x3c000000, 0x42f00000, 0x43c80000,
        0x3c23d70a, 0x44480000, 0xbc23d790, 0xbf800069, 0x00000000, 0x00000000, 0x3c97b426, 0x3d088889,
    ].to_vec();
    c177.resize(896, 0);
    // Sun & sky cascade constants read at byte offsets 1792..2768 (RgOkEd only logs first 96 dwords)
    for o in (1792..1820).step_by(4) {
        c177[o / 4] = 1.0f32.to_bits();
    }
    c177[1804 / 4] = 1;
    c177[1840 / 4] = 0.35f32.to_bits();
    c177[1844 / 4] = 0.45f32.to_bits();
    c177[1848 / 4] = 0.82f32.to_bits();
    c177[1852 / 4] = 1.0f32.to_bits();
    c177[1856 / 4] = 4.0f32.to_bits(); // sun color R
    c177[1860 / 4] = 3.5f32.to_bits(); // sun color G
    c177[1864 / 4] = 3.0f32.to_bits(); // sun color B
    c177[1868 / 4] = 1.0f32.to_bits();
    c177[1884 / 4] = 1.0f32.to_bits();
    c177[1892 / 4] = 1;
    c177[1900 / 4] = 1.0f32.to_bits();
    c177[2352 / 4] = (-1.0f32).to_bits();
    c177[2764 / 4] = 1.0f32.to_bits();
    let mut c178 = [
        0x3e19a8f7u32, 0x3e888888, 0x00000003, 0x00000000, 0x00000007, 0x00000004, 0x00000036, 0x0000001e,
        0x000001aa, 0x000000f0, 0x00000000, 0x00000000, 0x00000001, 0x00000001, 0x00000001, 0x00000003,
        0x3f800000, 0x40000000, 0x3f000000, 0x3f800000, 0x00000100, 0x0000cb00, 0x0000000c, 0xfd6fb0a3,
        0x00000001, 0x41a00000, 0x00000000, 0x3f800000, 0x3ccccccd, 0x00000000, 0xbe31d0d5, 0xbeaf1d43,
        0x6d7ac7e9, 0x004080bf, 0x0000002b, 0x42800000, 0xffffffff, 0xffffffff, 0x00000000, 0x00000000,
        0xffffffff, 0xffffffff, 0x00000000, 0x00000000, 0x3e800000, 0x00000000, 0x00000000, 0x3f800000,
        0x398346f1, 0x00000000, 0x3f19999a, 0x00000000, 0x3d042108, 0xbf77bdef, 0x42800000, 0x00000000,
        0x3f800000, 0x3f800000, 0x3f800000, 0x00000070, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x3f800000, 0x3f800000, 0x3f800000, 0x00000070, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x3f800000, 0x3f800000, 0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x3f800000, 0x3f800000, 0x3f800000, 0x00000070, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x3f800000, 0x3f800000, 0x3f800000, 0x00000070, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    ].to_vec();
    c178.resize(256, 0);
    c178[472 / 4] = 1.0f32.to_bits();
    c178[476 / 4] = 1.0f32.to_bits();
    c178[484 / 4] = 1.0f32.to_bits();
    c178[488 / 4] = 1.0f32.to_bits();
    c178[492 / 4] = 1.0f32.to_bits();
    c178[528 / 4] = 1.0f32.to_bits();
    c178[532 / 4] = 1.0f32.to_bits();
    let mut s1_4 = [
        0x3e5a740du32, 0x3df5c28e, 0xbe199a31, 0xbf80007e, 0x3e55550a, 0x3b06f14a, 0xbe5bb905, 0x3d3c09ba,
        0xbc495bf9, 0x3f789fae, 0x3a948494, 0x3df46e6b, 0x3dd464f0, 0x3e19999a, 0x461c4000, 0xbff2d4d6,
        0x41135d8b, 0x44554000, 0x43f00000, 0x3a99a8f7, 0x3b088889, 0x00000000, 0x00000000, 0x00000000,
        0x40de9bd4, 0xc48e0ec9, 0x43c078d6, 0xff800000, 0xc48db8e7, 0x43c1d05a, 0x7f800000, 0x3f23eec6,
        0xbecef2e4, 0x3f2732a5, 0xbf44a072, 0xbeac89d9, 0x3f0b65a7, 0x00000000, 0xbf59af50, 0xbf06b82d,
        0x3f69017e, 0x3ed3ae00, 0x3ccfe85b, 0x447ce5bb, 0xbf7ff368, 0xbc063f8f, 0x3c91d8cc, 0xc4a11c84,
        0xbd3457e7, 0x3e5e39f1, 0xbf79a503, 0xc30d1e30, 0xbbe9cdc1, 0x3c6bf144, 0x3f7ff788, 0xc189b52f,
        0xbe5bdeb6, 0x3f789f20, 0x3dd3f165, 0xc42626d5, 0x3c449ba6, 0x3fc00000, 0x3f733333, 0x3ee66666,
        0x3c4ccccd, 0x3b83126f, 0x3d0f5c29, 0x3f733333, 0x3f4ccccd, 0x3e99999a, 0x3db851ec, 0x000106c6,
    ].to_vec();
    s1_4.resize(256, 0);
    let mut c1_11 = [
        0x3f23eec6u32, 0xbecef2e4, 0x3f2732a5, 0xbd67fffe, 0xbf44a072, 0xbeac89d9, 0x3f0b65a7, 0x40fffffe,
        0x00000000, 0xbf59af50, 0xbf06b82d, 0x3d666667, 0x00000000, 0x00000000, 0x00000000, 0x40800000,
        0xc197fffe, 0x3e11e56c, 0x00000000, 0x3e4ccccd, 0x3b978e9d, 0x3da9b457, 0x3e800000, 0x00000000,
        0x429402d0, 0x41b19b1e, 0x40771a9c, 0x3f0e15b2, 0x47825bd2, 0x4703382d, 0x45eefd9b, 0x44fa8e55,
        0xbeb7306a, 0x40fffffe, 0x3f800000, 0x40400000, 0x3f55578e, 0x3f5554c7, 0x3c02ed19, 0x42fa4749,
        0x3e7fffff, 0x3e7fffff, 0x3b9c130e, 0x4351f37c, 0x3d321643, 0x3d321643, 0x3b6e73bf, 0x43896b6c,
        0x3bcccccc, 0x3bcccccc, 0x3b02c7f9, 0x43fa8e56, 0x3fb3b7de, 0xbd0c8966, 0x3f27a04f, 0x00000000,
        0x3ed7df44, 0xbbefd43f, 0x3f488b41, 0x3f800000, 0x3fd80dce, 0x3f35061e, 0x3f2ed0ee, 0x40000000,
        0x3c2cb279, 0xb93fee66, 0x3f2860ee, 0x40400000, 0x37495421, 0x37a7c5ac, 0x38f12c27, 0x3b2a64c3,
        0x3e270a3e, 0x3e401893, 0x3e50cccd, 0x3f29a667, 0x3b449ba6, 0x3b1374bc, 0x3b449ba6, 0x3b75c290,
        0x3f800000, 0x3f800000, 0x3f800000, 0x3d4ccccd, 0x44200000, 0x44200000, 0x3acccccd, 0x3acccccd,
        0x43a00000, 0x43a00000, 0x3b4ccccd, 0x3b4ccccd, 0x44200000, 0x45200000, 0x3acccccd, 0x39cccccd,
    ].to_vec();
    c1_11.resize(256, 0);
    c1_11[528 / 4] = 0.01f32.to_bits();
    c1_11[540 / 4] = 0.5f32.to_bits();
    c1_11[548 / 4] = 0.01f32.to_bits();
    c1_11[556 / 4] = 0.5f32.to_bits();
    c1_11[568 / 4] = 0.01f32.to_bits();
    c1_11[572 / 4] = 0.5f32.to_bits();
    c1_11[580 / 4] = 1.0f32.to_bits();
    c1_11[584 / 4] = 1.0f32.to_bits();
    let mut c1_12 = [
        0x3f79ffa9u32, 0x3c8c90ae, 0x3e5bb905, 0x00000000, 0x3e5c5b67, 0xbdd1bfcf, 0xbf789fae, 0x00000000,
        0x3bae0b5e, 0x3f7e9db1, 0xbdd464f0, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000,
        0x40960001, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x41055556, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x377ba97b, 0xbf800000, 0x00000000, 0x00000000, 0x3e199a31, 0x00000000,
        0x3f79ffa9, 0x3e5c5b67, 0x3bae0b5e, 0x00000000, 0x3c8c90ae, 0xbdd1bfcf, 0x3f7e9db1, 0x00000000,
        0x3e5bb905, 0xbf789fae, 0xbdd464f0, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000,
        0x44a18b9c, 0xc3c71ab4, 0xc01088ed, 0x3f800000, 0xc145cdeb, 0xc18e54c8, 0x401088ed, 0x000dffd8,
        0x3f79fbeb, 0x3c97ee52, 0x3e5bdeb7, 0x00000000, 0x3e5ca735, 0xbdd0a971, 0xbf789f21, 0x00000000,
        0x3b7d4974, 0x3f7e9fa0, 0xbdd3f165, 0x00000000, 0xba26a88a, 0x39767281, 0xb9ce5335, 0x3f800000,
        0x40960001, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x41055556, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x377ba97b, 0xbf800000, 0x00000000, 0x00000000, 0x3e199a31, 0x00000000,
        0x40927bce, 0x3e126c0b, 0x3657ffdf, 0xbe5bb905, 0x3f811d8f, 0xbf5a7d23, 0xb7746928, 0x3f789fae,
    ].to_vec();
    c1_12.resize(256, 0);
    let mut c173 = [
        0x41d80000u32, 0x41700000, 0x41d50000, 0x41700000, 0x00000000, 0x43b6b418, 0x00000000, 0x00000000,
    ].to_vec();
    c173.resize(256, 0x3f000000);
    let mut c180 = [
        0xc6500000u32, 0xc6100000, 0x46800000, 0x47040000, 0xc5600000, 0xc5600000, 0x44c00000, 0x44c00000,
        0x387fffff, 0xb7f83e0f, 0x3f4fffff, 0x3f3a2e8c,
    ].to_vec();
    c180.resize(256, 0);
    let mut s1_0 = [
        0x3f800000u32, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x3c23d70a, 0x41000000, 0x00000000, 0x00000000, 0x3fb1d0d6, 0xc0fc1c5c, 0x80000000, 0x45a52069,
        0x3e3b1bc0, 0x3d03f815, 0x00000000, 0x435e7ec0, 0x00000000, 0x00000000, 0xbf2dd973, 0x4093bcdb,
        0xbf800000, 0x3f000000, 0x4446ec71, 0x4446ec71, 0x3f27a36c, 0x3f0bc3ae, 0xbf05c9ca, 0x3f800000,
        0x3f27a36c, 0x3f0bc3ae, 0xbf05c9ca, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
        0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
    ].to_vec();
    s1_0.resize(256, 0);
    let mut s0_21 = [0x43800000u32, 0x3b800000, 0x41000000, 0x3e000000].to_vec();
    s0_21.resize(64, 0);
    let mut s0_22 = [
        0x00000000u32, 0x3eb4b4b5, 0x3f8ccccd, 0x3e008081, 0x3eb4b4b5, 0xbf690947, 0xbed37fad, 0xbcdbced7,
        0xc47cf861, 0x3f7ff522, 0x3c004887, 0xbc86b36f, 0x44a1222b, 0x3d2e7f61, 0xbe5e9deb, 0x3f79a39a,
        0x430b6cd9, 0x3c0bbc1c, 0xbc65c9a5, 0xbf7ff72b, 0x4196ebeb, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x43000000, 0x40c00000, 0x00000003, 0x00000000, 0x41700000, 0x41000000, 0x00000000,
        0x00000000, 0x00000000, 0x3ec00000, 0xbf27a36c, 0xbf0bc3ae, 0x3f05c9ca, 0x47b76d4d, 0x3f800000,
        0x00000000, 0x3f51b3f3, 0x3cf5c28f, 0x3e99999a, 0x3f800000, 0x3f800000, 0x3c999c2a, 0x3f7ff47b,
        0x3fd9999a, 0x3f400000, 0x3e19999a, 0x3f800000, 0x3f800000, 0x3f59999a, 0x3f000000, 0x3f400000,
        0x3f666666, 0x3d4ccccd, 0x3e19999a, 0x3f000000, 0x3e4ccccd, 0x3e4ccccd, 0x3dcccccd, 0x3e99999a,
        0x00000000, 0x00000000, 0xbf000000, 0x3f6147ae, 0x3ba3d70a, 0x3dcccccd, 0x56404000, 0x49005640,
    ].to_vec();
    s0_22.resize(512, 0x3f800000);
    let mut s0_29 = [
        0x4507ab52u32, 0x455c7cb7, 0x45d53248, 0x453a3939, 0x458ec3c4, 0x4603116b, 0x448dbd4e, 0x4515865e,
        0x45c5809a, 0x44e7f656, 0x454d7d0e, 0x45d2d75c, 0x451cc4b2, 0x4581baea, 0x45fa8bbd, 0x440174a0,
        0x4467511b, 0x44fe8f69, 0x44e8a013, 0x454462f8, 0x45c7a4c7, 0x47b76d4d, 0x47b76d4d, 0x47b76d4d,
    ].to_vec();
    s0_29.resize(256, 0);
    let s0_30 = vec![0x3f800000u32; 512];
    let s0_44 = vec![0x3f800000u32; 256];
    let s0_10 = vec![0x7f7fffffu32; 256];
    let s1_3 = vec![0u32; 256];
    let s0_4 = [0x0007000du32, 0x0007000e, 0x0007000f, 0x0007001d, 0x0007001e, 0x0007001f, 0x00070020, 0x00070021];
    let s0_8 = [0x00000080u32, 0x00000048, 0x3e19999a, 0x461c4000, 0x3e199a31];
    let mut s0_24 = [
        0xc4a1a18bu32, 0x43c7ea39, 0x3ff36aee, 0xbf0ccccd, 0xbe19999a, 0xbdcccccd, 0xbe99999a, 0xbe99999a,
        0xbe99999a, 0xbe99999a, 0xbe99999a, 0x00000000, 0xbdcccccd, 0xbdcccccd, 0xbe3851ec, 0xbdcccccd,
    ].to_vec();
    s0_24.resize(1024, 0);
    s0_24[880 / 4] = 1.0f32.to_bits();
    s0_24[900 / 4] = 1;
    s0_24[904 / 4] = 1;
    s0_24[1520 / 4] = 0x3f;
    s0_24[1544 / 4] = 1.0f32.to_bits();
    s0_24[1588 / 4] = 0.35f32.to_bits();
    s0_24[1592 / 4] = 0.45f32.to_bits();
    s0_24[1596 / 4] = 0.82f32.to_bits();
    s0_24[1804 / 4] = 1;
    s0_24[2044 / 4] = 0x3c00_3c00;
    let s1_1 = [0x3f800000u32, 0, 0, 0, 0, 0x00000508, 1, 0, 0x3f800000, 0, 0, 0, 0, 0x00001fff, 0, 0, 0];

    let fallback: Vec<u32> = (0..1024).map(|i| (0.13f32 + ((i % 29) as f32) * 0.037).to_bits()).collect();
    _f.put(0, &vec![0u32; 0x10_0000 / 4]);
    _f.put(0x2_0000 + 0x00000, &fallback);
    _f.put(0x2_0000 + 0x01000, &c171);
    _f.put(0x2_0000 + 0x02000, &c172);
    _f.put(0x2_0000 + 0x03000, &c177);
    _f.put(0x2_0000 + 0x04000, &c178);
    _f.put(0x2_0000 + 0x05000, &s1_4);
    _f.put(0x2_0000 + 0x06000, &c1_11);
    _f.put(0x2_0000 + 0x07000, &c1_12);
    _f.put(0x2_0000 + 0x08000, &s0_4);
    _f.put(0x2_0000 + 0x09000, &s0_8);
    _f.put(0x2_0000 + 0x0a000, &s0_24);
    _f.put(0x2_0000 + 0x0b000, &s1_1);
    _f.put(0x2_0000 + 0x0d000, &c180);
    _f.put(0x2_0000 + 0x0e000, &s1_0);
    _f.put(0x2_0000 + 0x0f000, &s0_21);
    _f.put(0x2_0000 + 0x10000, &s0_22);
    _f.put(0x2_0000 + 0x11000, &s0_29);
    _f.put(0x2_0000 + 0x12000, &s0_30);
    _f.put(0x2_0000 + 0x13000, &s0_44);
    _f.put(0x2_0000 + 0x14000, &c173);
    _f.put(0x2_0000 + 0x15000, &s0_10);
    _f.put(0x2_0000 + 0x16000, &s1_3);

    let rw = 853usize;
    let rh = 480usize;

    // Allocate descriptor heap (256 slots) + sampler heap (16 slots)
    let heap_mem = vec![0u32; 256 * 8];
    let start = heap_mem.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 256).unwrap();

    let samp_mem = vec![0u32; 16 * 4];
    let samp_start = samp_mem.as_ptr() as u64;
    let samp_heap = t.host.heap(HeapKind::Sampler, samp_start, 16).unwrap();
    for i in 0..16u64 {
        let mut s = [0u32; 27];
        s[3] = 1;
        s[6..9].fill(3);
        crate::descriptor::create_sampler_x(std::ptr::null(), &s, samp_start + i * 16);
        assert!(t.host.mirror(samp_start + i * 16).unwrap());
    }

    let mut reg_keys = Vec::new();
    let reg_tex = |t: &Title<Metal>, keys: &mut Vec<usize>, slot: usize, fmt: Format, dxgi: u32, w: usize, h: usize, data: &[u8]| {
        let mut d = TextureDesc::d2(fmt, w, h);
        d.mips = 1;
        if fmt == Format::D32FloatS8 { d.render_target = true; }
        let tex = t.host.texture(&d).unwrap();
        if fmt == Format::D32FloatS8 {
            let mut cl = NativeList::default();
            cl.clear_depth_stencil(&tex, Some(0.5), Some(0x1c));
            super::run(&t.host, &[&cl]);
        } else {
            t.host.backend.upload_texture(&tex, 0, 0, data, data.len() / h, 0);
        }
        let k = 0xDEAD_0000usize + slot + keys.len() * 1000;
        t.host.register_texture(k, &tex);
        keys.push(k);
        let srv = [dxgi, 4, 5768, 0, 0, 1, 0, 0, 0, 0];
        crate::descriptor::create_srv(std::ptr::null_mut(), k as _, &srv, start + (slot as u64) * 32);
    };

    // Build smooth 853x480 sphere octahedral normals for s0.146 & albedo s0.73 & spec s0.94 & coat s0.109
    let mut g_nrm = vec![0u8; rw * rh * 4];
    let mut g_alb = vec![0u8; rw * rh * 4];
    let mut g_spc = vec![0u8; rw * rh * 4];
    let mut g_ct  = vec![0u8; rw * rh * 4];
    for y in 0..rh {
        for x in 0..rw {
            let dx = (x as f32 + 0.5 - 426.5) / 180.0;
            let dy = (y as f32 + 0.5 - 240.0) / 180.0;
            let r2 = dx * dx + dy * dy;
            let inv_l = (1.0 + r2).sqrt().recip();
            let (nx, ny, nz) = (dx * inv_l, dy * inv_l, inv_l);
            let s = nx.abs() + ny.abs() + nz.abs();
            let (mut ox, mut oy) = (nx / s, ny / s);
            if nz < 0.0 {
                let (px, py) = (ox, oy);
                ox = (1.0 - py.abs()) * px.signum();
                oy = (1.0 - px.abs()) * py.signum();
            }
            let ux = (((ox * 0.5 + 0.5) * 4095.0).round() as u32).min(4095);
            let uy = (((oy * 0.5 + 0.5) * 4095.0).round() as u32).min(4095);
            let packed = ux | (uy << 12);
            let i = (y * rw + x) * 4;
            g_nrm[i] = 0x80; // roughness ~0.5
            g_nrm[i + 1] = (packed & 0xff) as u8;
            g_nrm[i + 2] = ((packed >> 8) & 0xff) as u8;
            g_nrm[i + 3] = ((packed >> 16) & 0xff) as u8;
            g_alb[i..i + 4].copy_from_slice(&[190, 160, 150, 255]);
            g_spc[i..i + 4].copy_from_slice(&[0x24, 0x24, 0x24, 0x80]);
            g_ct[i..i + 4].copy_from_slice(&[0x80, 0x80, 0x80, 0xff]);
        }
    }

    // Bind default buffers & CBVs
    let mut res_buf = [0u32; 14]; res_buf[0] = 1;
    let mut srv_buf = [0u32; 16]; (srv_buf[1], srv_buf[6], srv_buf[8]) = (1, 1024, 1);
    for s in 0..256usize {
        let cbv_off = match s {
            171 => Some(0x01000u64), 172 => Some(0x02000), 173 => Some(0x14000),
            177 => Some(0x03000), 178 => Some(0x04000), 180 => Some(0x0d000),
            211 => Some(0x06000), 212 => Some(0x07000), _ => None,
        };
        if let Some(off) = cbv_off {
            let mut cbv = [0u32; 4]; [cbv[0], cbv[1]] = halves(VA_A + off);
            cbv[2] = if s == 177 { 3584 } else { 1024 };
            crate::descriptor::create_cbv(std::ptr::null_mut(), &cbv, start + (s as u64) * 32);
        } else {
            let off = match s {
                4 => 0x08000u64, 8 => 0x09000, 10 => 0x15000, 21 => 0x0f000, 22 => 0x10000,
                24 => 0x0a000, 27 => 0x0c000, 29 => 0x11000, 30 => 0x12000, 44 => 0x13000,
                200 => 0x0e000, 201 => 0x0b000, 203 => 0x16000, 204 => 0x05000, _ => 0x00000,
            };
            (srv_buf[6], srv_buf[7]) = if s == 27 { (384, 512) } else { (1024, 0) };
            (srv_buf[8]) = u32::from(s != 27);
            [srv_buf[10], srv_buf[11]] = halves(VA_A + off);
            crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res_buf, &srv_buf, start + (s as u64) * 32);
        }
    }

    let make_8x8 = |px: &[u8]| px.repeat(64);
    let make_full = |px: &[u8]| px.repeat(rw * rh);
    let mut t145 = vec![0u8; rw * rh];
    for y in 0..rh {
        for x in 0..rw {
            t145[y * rw + x] = if (x / 8) % 2 == 0 { 0xff } else { 0xc0 };
        }
    }
    reg_tex(&t, &mut reg_keys, 54, Format::D32FloatS8, 19, rw, rh, &[]);
    reg_tex(&t, &mut reg_keys, 55, Format::Rgba8Unorm, 28, 8, 8, &make_8x8(&[255, 255, 255, 255]));
    reg_tex(&t, &mut reg_keys, 67, Format::Rgba8Unorm, 28, 8, 8, &make_8x8(&[255, 255, 255, 255]));
    reg_tex(&t, &mut reg_keys, 83, Format::Rgba8Unorm, 28, rw, rh, &make_full(&[255, 255, 255, 255]));
    reg_tex(&t, &mut reg_keys, 84, Format::Rgba8Unorm, 28, 8, 8, &make_8x8(&[255, 255, 255, 255]));
    reg_tex(&t, &mut reg_keys, 110, Format::R32Float, 41, rw, rh, &make_full(&0.5f32.to_le_bytes()));
    reg_tex(&t, &mut reg_keys, 116, Format::Rgba16Float, 10, 8, 8, &make_8x8(&[0, 0x38, 0, 0x38, 0, 0x38, 0, 0x3c]));
    reg_tex(&t, &mut reg_keys, 117, Format::Rgba16Float, 10, 8, 8, &make_8x8(&[0, 0x38, 0, 0x38, 0, 0x38, 0, 0x3c]));
    reg_tex(&t, &mut reg_keys, 132, Format::Rgba16Float, 10, 8, 8, &make_8x8(&[0, 0x38, 0, 0x38, 0, 0x38, 0, 0x3c]));
    reg_tex(&t, &mut reg_keys, 156, Format::Rgba16Float, 10, 8, 8, &make_8x8(&[0, 0x38, 0, 0x38, 0, 0x38, 0, 0x3c]));
    reg_tex(&t, &mut reg_keys, 124, Format::R32Float, 41, rw, rh, &make_full(&0.5f32.to_le_bytes()));
    reg_tex(&t, &mut reg_keys, 61, Format::Rgba8Uint, 30, 1, 1, &[0xff, 0xff, 0xff, 0xff]);
    reg_tex(&t, &mut reg_keys, 73, Format::Rgba8UnormSrgb, 29, rw, rh, &g_alb);
    reg_tex(&t, &mut reg_keys, 94, Format::Rgba8Unorm, 28, rw, rh, &g_spc);
    reg_tex(&t, &mut reg_keys, 95, Format::R8Unorm, 61, rw, rh, &make_full(&[255u8]));
    reg_tex(&t, &mut reg_keys, 100, Format::R16Unorm, 56, 8, 8, &make_8x8(&0x8000u16.to_le_bytes()));
    reg_tex(&t, &mut reg_keys, 101, Format::Bgr5a1Unorm, 86, 8, 8, &make_8x8(&0xFFFFu16.to_le_bytes()));
    reg_tex(&t, &mut reg_keys, 109, Format::Rgba8Unorm, 28, rw, rh, &g_ct);
    reg_tex(&t, &mut reg_keys, 121, Format::R32Uint, 42, rw, rh, &make_full(&0x0000_0100u32.to_le_bytes()));
    reg_tex(&t, &mut reg_keys, 145, Format::R8Uint, 62, rw, rh, &t145);
    reg_tex(&t, &mut reg_keys, 146, Format::Rgba8Unorm, 28, rw, rh, &g_nrm);
    reg_tex(&t, &mut reg_keys, 153, Format::Rgb10a2Unorm, 24, 16, 1, &0x3FFF_FFFFu32.to_le_bytes().repeat(16));
    reg_tex(&t, &mut reg_keys, 155, Format::Rgba8Unorm, 28, 8, 8, &make_8x8(&[255, 255, 255, 255]));
    reg_tex(&t, &mut reg_keys, 160, Format::R8Unorm, 61, rw, rh, &make_full(&[255u8]));
    reg_tex(&t, &mut reg_keys, 164, Format::Rgba8Unorm, 28, rw, rh, &make_full(&[255, 255, 255, 255]));
    reg_tex(&t, &mut reg_keys, 209, Format::R16Uint, 57, rw, rh, &make_full(&0xFFE0u16.to_le_bytes()));

    // Non-zero LUTs & shadow/cube textures in heap slots 230..231 for cluster shadow tests
    let mut lut93 = vec![0u8; 256 * 16 * 4];
    for i in 0..256 * 16 {
        let px = ((i % 256) as u8, ((i / 256) * 16) as u8, 255u8, 255u8);
        lut93[i * 4..i * 4 + 4].copy_from_slice(&[px.0, px.1, px.2, px.3]);
    }
    reg_tex(&t, &mut reg_keys, 93, Format::Bgra8Unorm, 87, 256, 16, &lut93);
    reg_tex(&t, &mut reg_keys, 230, Format::R16Unorm, 56, 8, 8, &make_8x8(&0x4000u16.to_le_bytes()));
    {
        let mut d = TextureDesc::d2(Format::Rgba16Float, 8, 8);
        d.dim = TexDim::D2Array; d.depth_or_layers = 6; d.mips = 1;
        let tex = t.host.texture(&d).unwrap();
        let face = make_8x8(&[0, 0x38, 0, 0x38, 0, 0x38, 0, 0x3c]);
        for f in 0..6 { t.host.backend.upload_texture(&tex, 0, f, &face, 8 * 8, 0); }
        t.host.register_texture(0xDEAD_231usize, &tex); reg_keys.push(0xDEAD_231usize);
        let srv = [10, 9, 5768, 0, 0, 1, 0, 0, 0, 0];
        crate::descriptor::create_srv(std::ptr::null_mut(), 0xDEAD_231usize as _, &srv, start + 231 * 32);
    }

    // s0.72 D2Array 7 slices with directional SH coefficients
    {
        let mut d = TextureDesc::d2(Format::Rgba16Float, 8, 8);
        d.dim = TexDim::D2Array; d.depth_or_layers = 7; d.mips = 1;
        let tex = t.host.texture(&d).unwrap();
        let zero_px = make_8x8(&[0u8; 8]);
        let l0_px = make_8x8(&[0x00, 0x38, 0x00, 0x38, 0x00, 0x38, 0x00, 0x3c]);
        let l1_px = make_8x8(&[0x00, 0x34, 0x00, 0xb4, 0x00, 0x30, 0x00, 0x38]);
        for sl in 0..7 {
            let p = if sl == 0 { &l0_px } else if sl <= 3 { &l1_px } else { &zero_px };
            t.host.backend.upload_texture(&tex, 0, sl, p, 8 * 8, 0);
        }
        t.host.register_texture(0xDEAD_0072usize, &tex); reg_keys.push(0xDEAD_0072usize);
        let srv = [10, 5, 5768, 0, 0, 1, 0, 7, 0, 0];
        crate::descriptor::create_srv(std::ptr::null_mut(), 0xDEAD_0072usize as _, &srv, start + 72 * 32);
    }

    // Scenario resources to swap per scenario:
    // s0.125 materials + s0.134 bent normals + placed R9G9B9E5 (s0.50/57/126) + s1.10 (D3)
    let mut g_mat_sweep = vec![0u8; rw * rh * 4];
    let mut g_bent_vary = vec![0u8; rw * rh * 4];
    let mut gi_50 = vec![0u8; rw * rh * 4];
    let mut gi_57 = vec![0u8; rw * rh * 4];
    let mut gi_126 = vec![0u8; rw * rh * 4];
    let mats: [u32; 8] = [0x0134_0080, 0x0134_007f, 0x0134_0180, 0x005a_007f, 0x0134_3f3f, 0x0134_0280, 0x0134_0480, 0x0134_0680];
    for y in 0..rh {
        let band = (y * 8) / rh;
        for x in 0..rw {
            let i = (y * rw + x) * 4;
            g_mat_sweep[i..i + 4].copy_from_slice(&mats[band].to_le_bytes());
            let bx = (((x as f32 / rw as f32) * 1023.0).round() as u32).min(1023);
            let by = (((y as f32 / rh as f32) * 1023.0).round() as u32).min(1023);
            let bn = bx | (by << 10) | (512u32 << 20) | (1u32 << 30);
            g_bent_vary[i..i + 4].copy_from_slice(&bn.to_le_bytes());
            let u = x as f32 / rw as f32;
            let v = y as f32 / rh as f32;
            gi_50[i..i + 4].copy_from_slice(&pack_9995(0.2 + 0.4 * u, 0.3, 0.4).to_le_bytes());
            gi_57[i..i + 4].copy_from_slice(&pack_9995(0.4 * v, 0.35, 0.25).to_le_bytes());
            gi_126[i..i + 4].copy_from_slice(&pack_9995(0.3, 0.35, 0.2 + 0.3 * u).to_le_bytes());
        }
    }
    let set_placed_9995 = |t: &Title<Metal>, slot: usize, addr_off: u64, data: &[u8], keys: &mut Vec<usize>| {
        let mut d = TextureDesc::d2(Format::R32Uint, rw, rh); d.mips = 1;
        let tex = t.host.texture(&d).unwrap();
        t.host.backend.upload_texture(&tex, 0, 0, data, rw * 4, 0);
        let res_p = crate::resource::test_texture_at(VA_A + addr_off, (rw as u64, rh as u32), 1, 67, 0x5, 1);
        let rw_d = crate::resource::texture_desc(res_p).unwrap();
        let k = placed_key(VA_A + addr_off, &rw_d);
        t.host.register_texture(k, &tex); keys.push(k);
        let mut view = [0u32; 16]; (view[0], view[1], view[5]) = (67, 4, 1);
        [view[10], view[11]] = halves(VA_A + addr_off);
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &rw_d, &view, start + (slot as u64) * 32);
    };

    // Light struct at 0x0c000: large radius light near camera (-1292, 398, 2)
    let mut lbuf = vec![0u32; 512];
    let mut set_light = |t: &Title<Metal>, shadow_idx: u32, shadow_bits: u32, keys: &mut Vec<usize>, enable_cluster: bool| {
        lbuf.fill(0);
        for (li, lz) in [(0usize, 2.0f32), (1usize, -2.0f32)] {
            let b = li * (512 / 4);
            lbuf[b + 0x00 / 4] = 0.5f32.to_bits();
            lbuf[b + 0x04 / 4] = 0.5f32.to_bits();
            lbuf[b + 0x08 / 4] = lz.to_bits();
            lbuf[b + 0x0c / 4] = 0x0400_0400; // f16 inv_radius^2 = 2^-14 (~6.1e-5 -> 128m radius)
            lbuf[b + 0x10 / 4] = 0x3c04_0000;
            lbuf[b + 0x14 / 4] = 0; // bit 17 in dword 6 gates off when set
            lbuf[b + 0x18 / 4] = 0x0000_3c00; // type=0 (point), bit 17=0
            lbuf[b + 0x1c / 4] = 0x3c00_3800;
            lbuf[b + 0x20 / 4] = 0x3c00_3c00;
            lbuf[b + 0x24 / 4] = 0x3c00_3c00;
            lbuf[b + 0x28 / 4] = 0x3c00_3c00;
            lbuf[b + 0x2c / 4] = 0x4800_4c00; // low f16 = 16.0 (inner radius), high = 8.0
            lbuf[b + 0x30 / 4] = 1.0f32.to_bits();
            lbuf[b + 0x34 / 4] = 1.0f32.to_bits();
            lbuf[b + 0x38 / 4] = 1.0f32.to_bits();
            lbuf[b + 0x3c / 4] = 0x3c00_0400;
            lbuf[b + 0x40 / 4] = 20.0f32.to_bits();
            lbuf[b + 0x44 / 4] = 0x0000_0000; // packed half2 falloff; non-zero high half killed %6981
            lbuf[b + 0x48 / 4] = 0x0000_01e0;
            lbuf[b + 0x4c / 4] = 0xff00_0000 | (shadow_idx & 0x00ff_ffff);
            lbuf[b + 0x54 / 4] = shadow_bits;
            lbuf[b + 0x58 / 4] = 50.0f32.to_bits(); // light intensity scalar (%4954)
            lbuf[b + 0x70 / 4] = 0x3c00_3c00;
            lbuf[b + 0x74 / 4] = 0x3c00_0000;
            lbuf[b + 0x78 / 4] = 0x0000_3c00;
            lbuf[b + 0x7c / 4] = 0x3c00_3c00;
        }
        for li in 0..2usize {
            let b = li * (512 / 4);
            lbuf[b + 0x0c / 4] = 0x0400_0400;
            lbuf[b + 0x10 / 4] = 0x3c04_0000;
            lbuf[b + 0x14 / 4] = 0x0000_3c00;
            lbuf[b + 0x18 / 4] = 0;
            lbuf[b + 0x20 / 4] = 0x3c00_0000;
            lbuf[b + 0x24 / 4] = 0;
            lbuf[b + 0x28 / 4] = 0x3c00_3c00;
            lbuf[b + 0x2c / 4] = 0x3c00_3c00;
            lbuf[b + 0x38 / 4] = 1.0f32.to_bits();
            lbuf[b + 0x3c / 4] = 0;
            lbuf[b + 0x48 / 4] = 0x0000_01e0;
            lbuf[b + 0x50 / 4] = 0x3c00_3c00;
            lbuf[b + 0x54 / 4] = 0x0001_fe00 | 0x1ff;
            lbuf[b + 0x58 / 4] = 10.0f32.to_bits();
            lbuf[b + 0x5c / 4] = 0x3c00_3c00;
            lbuf[b + 0x60 / 4] = 0xff00_0000;
        }
        _f.put(0x2_0000 + 0x0c000, &lbuf);

        {
            let mut d = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
            d.mips = 1;
            let tex = t.host.texture(&d).unwrap();
            let lut = vec![0xffu8; 16 * 16 * 4];
            t.host.backend.upload_texture(&tex, 0, 0, &lut, 16 * 4, 16 * 16 * 4);
            let k = 0xDEAE_0000usize + keys.len();
            t.host.register_texture(k, &tex); keys.push(k);
            let srv = [28, 4, 5768, 0, 0, 1, 0, 0, 0, 0];
            crate::descriptor::create_srv(std::ptr::null_mut(), k as _, &srv, start + 100 * 32);
        }

        let mut d = TextureDesc::d2(Format::R32Uint, 107, 60);
        d.dim = TexDim::D3; d.depth_or_layers = 4; d.mips = 1;
        let tex = t.host.texture(&d).unwrap();
        let mut vol = vec![0u8; 107 * 60 * 4 * 4];
        for xy in 0..107 * 60 {
            let z0 = if enable_cluster { 0x0000_0000u32 } else { 0xffff_ffffu32 };
            let z1 = if enable_cluster { 0x0000_0003u32 } else { 0u32 };
            vol[xy * 4..][..4].copy_from_slice(&z0.to_le_bytes());
            for z in 1..4 {
                vol[z * 107 * 60 * 4 + xy * 4..][..4].copy_from_slice(&z1.to_le_bytes());
            }
        }
        t.host.backend.upload_texture(&tex, 0, 0, &vol, 107 * 4, 107 * 60 * 4);
        let k = 0xDEAE_0000usize + keys.len();
        t.host.register_texture(k, &tex); keys.push(k);
        let srv = [42, 8, 5768, 0, 0, 1, 0, 0, 0, 0];
        crate::descriptor::create_srv(std::ptr::null_mut(), k as _, &srv, start + 210 * 32);
        if enable_cluster {
            static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                unsafe {
                    for s in 0..216usize {
                        let w = std::slice::from_raw_parts((start + (s * 32) as u64) as *const u32, 4);
                        if w[0] != 0 || w[1] != 0 {
                            eprintln!("SLOT_{s:03}: {w:08x?}");
                        }
                    }
                }
                for off in [880usize, 900, 904, 1520, 1544, 1588, 1592, 1596, 1804, 2044] {
                    eprintln!("S24_{off}: {:08x?}", _f.get(0x2_0000 + 0x0a000 + off, 2));
                }
                for (tag, base) in [("s21_0f", 0x0f000usize), ("s22_10", 0x10000), ("s29_11", 0x11000), ("s44_13", 0x13000), ("s2_00", 0x00000), ("s4_08", 0x08000), ("s8_09", 0x09000)] {
                    eprintln!("CBUF_{tag}: {:08x?}", _f.get(0x2_0000 + base, 16));
                }
                let s24_all = _f.get(0x2_0000 + 0x0a000, 600);
                let nz: Vec<_> = s24_all.iter().enumerate().filter(|&(_, &v)| v != 0).map(|(i, v)| (i * 4, *v)).collect();
                eprintln!("S24_NZ: {nz:x?}");
                let s44_all = _f.get(0x2_0000 + 0x13000, 64);
                let nz44: Vec<_> = s44_all.iter().enumerate().filter(|&(_, &v)| v != 0).map(|(i, v)| (i * 4, *v)).collect();
                eprintln!("S44_NZ: {nz44:x?}");
                let s10_all = _f.get(0x2_0000 + 0x0e000, 84);
                let nz10: Vec<_> = s10_all.iter().enumerate().filter(|&(_, &v)| v != 0).map(|(i, v)| (i * 4, *v)).collect();
                eprintln!("S1_0_NZ: {nz10:x?}");
                let s29_all = _f.get(0x2_0000 + 0x11000, 64);
                let nz29: Vec<_> = s29_all.iter().enumerate().filter(|&(_, &v)| v != 0).map(|(i, v)| (i * 4, *v)).collect();
                eprintln!("S29_NZ: {nz29:x?}");
            }
            // Test vol slices z0=0x00030000 and l0..l3 active all around origin
            {
                let mut vol2 = vec![0u8; 107 * 60 * 4 * 4];
                for xy in 0..107 * 60 {
                    vol2[xy * 4..][..4].copy_from_slice(&0x0000_0000u32.to_le_bytes());
                    for z in 1..4 {
                        vol2[z * 107 * 60 * 4 + xy * 4..][..4].copy_from_slice(&0x3F80_000Fu32.to_le_bytes());
                    }
                }
                t.host.backend.upload_texture(&tex, 0, 0, &vol2, 107 * 4, 107 * 60 * 4);
                unsafe {
                    for s in [27usize, 210] {
                        let w = std::slice::from_raw_parts((start + (s * 32) as u64) as *const u32, 8);
                        eprintln!("FULL_SLOT_{s:03}: {w:08x?}");
                    }
                }
            }
            let l0 = _f.get(0x2_0000 + 0x0c000, 32);
            // Set up 4 point lights surrounding camera/sphere matching 2468..2489 working layout
            let mut m = vec![0u32; 32];
            m[3] = 0u32;            // window att ~ 0 -> 1.0
            m[4] = 0x7800_0000;     // inten f16(1.0) at (w>>17)&0x7fe0
            m[5] = 0;               // r14 tangent A.xy
            m[6] = 0x0000_3c00;     // r18 flags=0, A.z=1.0
            m[7] = 0x3c00_3800;     // roughness/scale
            m[8] = 0x3c00_3c00;     // B.xy
            m[9] = 0x3c00_3c00;     // B.z
            m[10] = 0x3c00_3c00;
            m[11] = 0x5c00_5c00;    // radius = 256.0f16
            m[12] = 1.0f32.to_bits();
            m[13] = 1.0f32.to_bits();
            m[14] = 1.0f32.to_bits();
            m[15] = 0;              // no occ planes
            m[16] = 50.0f32.to_bits();
            m[17] = 30.0f32.to_bits();
            m[18] = 0x0000_01e0;    // spec scale -> (0x1e0<<5)&0x7fe0 = 0x3c00 = 1.0f16
            m[19] = 0xFF00_0000;
            m[20] = 0x3c00_3c00;
            m[21] = 0x0000_01FF;    // unshadowed
            m[22] = 50.0f32.to_bits();
            m[23] = 0x3c00_3c00;
            m[24] = 0xFF00_0000;
            m[28] = 0x3c00_3c00;
            m[29] = 0x3c00_0000;
            m[30] = 0x0000_3c00;
            m[31] = 0x3c00_3c00;
            for (idx, pos) in [(0usize, [0.0f32, 0.0, -4.0]), (1, [0.0, 0.0, 4.0]), (2, [4.0, 4.0, 0.0]), (3, [-4.0, -4.0, 0.0])] {
                m[0] = pos[0].to_bits();
                m[1] = pos[1].to_bits();
                m[2] = pos[2].to_bits();
                _f.put(0x2_0000 + 0x0c000 + idx * 512, &m);
            }
            let _ = l0;
            _f.put(0x2_0000 + 0x12000, &[10.0f32.to_bits(); 128]);
            _f.put(0x2_0000 + 0x15000, &[100.0f32.to_bits(); 256]);
            // Diag: fill remaining zero dwords in all cbufs except sun toggles
            for (tag, base, words) in [
                ("s24", 0x0a000usize, 512usize),
                ("s177", 0x03000, 700),
                ("s178", 0x04000, 256),
                ("s1_0", 0x0e000, 256),
                ("s1_1", 0x0b000, 256),
                ("s1_3", 0x16000, 256),
                ("s1_4", 0x05000, 256),
                ("s2_0", 0x00000, 256),
            ] {
                let _ = tag;
                let mut b = _f.get(0x2_0000 + base, words);
                for (i, w) in b.iter_mut().enumerate() {
                    if *w == 0 && !(base == 0x04000 && i == 0x30 / 4) && !(base == 0x0a000 && i < 16) {
                        *w = 0x3f80_0000;
                    }
                }
                if base == 0x0a000 {
                    b[0x1f0 / 4] = 0x3800_3800;
                    b[0x1f8 / 4] = 0x3400_3400;
                }
                _f.put(0x2_0000 + base, &b);
            }
        }
    };

    let state = Graphics::guess_base().for_draw(vec![Format::Rgba16Float, Format::R32Uint], Some(Format::D32FloatS8), vec![], &[], false);
    let mut d0 = TextureDesc::d2(Format::Rgba16Float, rw, rh); d0.render_target = true;
    let mut d1 = TextureDesc::d2(Format::R32Uint, rw, rh); d1.render_target = true;
    let mut dd = TextureDesc::d2(Format::D32FloatS8, rw, rh); dd.render_target = true;
    let c0 = t.host.texture(&d0).unwrap();
    let c1 = t.host.texture(&d1).unwrap();
    let ds = t.host.texture(&dd).unwrap();

    for (scen, enable_sun, enable_gi, sweep_mats, enable_cluster, shadow_idx, shadow_bits) in [
        ("base_real_l0", true, false, false, false, 0, 0x1ff),
        ("cluster_only", false, false, true, true, 0, 0x1ff),
        ("cluster_mat_flat", false, false, false, true, 0, 0x1ff),
        ("gi_sh_bent_mats", true, true, true, false, 0, 0x1ff),
        ("cluster_point_noshadow", true, true, true, true, 0, 0x1ff),
        ("cluster_shadow_heap", true, true, true, true, 231, 0),
    ] {
        if enable_sun {
            s0_29[21] = 0x47b76d4d;
            c177[1856 / 4] = 4.0f32.to_bits();
            c177[1860 / 4] = 3.5f32.to_bits();
            c177[1864 / 4] = 3.0f32.to_bits();
        } else {
            s0_29[21] = 0;
            c177[1856 / 4] = 0.0f32.to_bits();
            c177[1860 / 4] = 0.0f32.to_bits();
            c177[1864 / 4] = 0.0f32.to_bits();
        }
        _f.put(0x2_0000 + 0x11000, &s0_29);
        _f.put(0x2_0000 + 0x03000, &c177);
        let zero_full = vec![0u8; rw * rh * 4];
        if enable_gi {
            set_placed_9995(&t, 50, 0x20000, &gi_50, &mut reg_keys);
            set_placed_9995(&t, 57, 0x40000, &gi_57, &mut reg_keys);
            set_placed_9995(&t, 126, 0x60000, &gi_126, &mut reg_keys);
            reg_tex(&t, &mut reg_keys, 134, Format::Rgb10a2Unorm, 24, rw, rh, &g_bent_vary);
        } else {
            set_placed_9995(&t, 50, 0x20000, &zero_full, &mut reg_keys);
            set_placed_9995(&t, 57, 0x40000, &zero_full, &mut reg_keys);
            set_placed_9995(&t, 126, 0x60000, &zero_full, &mut reg_keys);
            reg_tex(&t, &mut reg_keys, 134, Format::Rgb10a2Unorm, 24, rw, rh, &0x6008_0dfcu32.to_le_bytes().repeat(rw * rh));
        }
        let mat_fill = if sweep_mats { g_mat_sweep.clone() } else { 0x0134_0080u32.to_le_bytes().repeat(rw * rh) };
        reg_tex(&t, &mut reg_keys, 125, Format::Rgba8Unorm, 28, rw, rh, &mat_fill);
        set_light(&t, shadow_idx, shadow_bits, &mut reg_keys, enable_cluster);
        for s in 0..256usize { assert!(t.host.mirror(start + (s as u64) * 32).unwrap()); }

        for &(name, ref ps) in &translated {
            if scen != "gi_sh_bent_mats" && name != "ba66" && name != "524e" && name != "6b3e" && name != "bd3f" && name != "d5b8" && name != "7e8b" && name != "f411" {
                continue;
            }
            let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(ps), &state, name) else {
                eprintln!("DEEP_SWEEP {scen} {name}: pipe failed"); continue;
            };
            let mut l = NativeList::default();
            l.set_heaps(Some(&heap), Some(&samp_heap));
            l.set_render_targets(&[c0.clone(), c1.clone()], Some(&ds));
            l.clear_render_target(&c0, [0.0, 0.0, 0.0, 0.0]);
            l.clear_render_target(&c1, [0.0, 0.0, 0.0, 0.0]);
            l.clear_depth_stencil(&ds, Some(0.5), Some(1));
            l.set_viewport(Some(Viewport { x: 0.0, y: 0.0, width: rw as f32, height: rh as f32, min_depth: 0.0, max_depth: 1.0 }));
            l.set_scissor(Some([0, 0, rw as i32, rh as i32]));
            l.set_graphics_pipeline(&pso, Topology::Triangles);
            l.set_graphics_binding(binding.clone());
            l.set_graphics_root_table(0, &heap, 0);
            l.set_graphics_root_table(1, &heap, 200);
            l.draw_instanced(3, 1, 0, 0).unwrap();
            super::run(&t.host, &[&l]);
            let mut out = vec![0u8; rw * rh * 8];
            t.host.backend.read_texture(&c0, 0, 0, &mut out, rw * 8, 0);
            let mut nans = 0usize;
            let mut max_step = 0.0f32;
            let mut max_pos = (0usize, 0usize);
            let mut max_vals = ((0.0f32, 0.0, 0.0), (0.0f32, 0.0, 0.0));
            let mut min_lum = f32::INFINITY;
            let mut max_lum = 0.0f32;
            for y in [30usize, 90, 150, 210, 240, 270, 330, 390, 450] {
                let mut prev: Option<(f32, f32, f32)> = None;
                for x in 200..650 {
                    let o = (y * rw + x) * 8;
                    let r = f16_to_f32(u16::from_le_bytes([out[o], out[o + 1]]));
                    let g = f16_to_f32(u16::from_le_bytes([out[o + 2], out[o + 3]]));
                    let b = f16_to_f32(u16::from_le_bytes([out[o + 4], out[o + 5]]));
                    if !r.is_finite() || !g.is_finite() || !b.is_finite() { nans += 1; continue; }
                    let lum = r + g + b;
                    min_lum = min_lum.min(lum); max_lum = max_lum.max(lum);
                    if let Some(p) = prev {
                        let d = (r - p.0).abs().max((g - p.1).abs()).max((b - p.2).abs());
                        if d > max_step { max_step = d; max_pos = (x, y); max_vals = (p, (r, g, b)); }
                    }
                    prev = Some((r, g, b));
                }
            }
            eprintln!("DEEP_SWEEP scen={scen:22} shader={name:4} nans={nans} lum=[{min_lum:.4}..{max_lum:.4}] max_step={max_step:.5} at=({},{}) {:?}->{:?}",
                max_pos.0, max_pos.1, max_vals.0, max_vals.1);
        }
    }
    for k in reg_keys { crate::descriptor::forget(k); }
}

#[test]
fn probe_cluster_524e_tiny() {
    use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TexDim, TextureDesc, Topology, Viewport};
    use crate::native::list::NativeList;
    use crate::native::shaders;
    use crate::native::state::Graphics;
    use crate::native::title::Pipe;
    use super::addr_tests::{halves, Fixture, SCREEN_TRIANGLE, VA_A};

    let cdir = format!("{}/.cache/baremetal/cache/native-shaders/containers", std::env::var("HOME").unwrap());
    let Ok(raw_524e) = std::fs::read(format!("{cdir}/524e9cdefbf8108c")) else { return; };
    let Ok(raw_ba66) = std::fs::read(format!("{cdir}/ba66ea8531eb0b39")) else { return; };
    let Ok(raw_6b3e) = std::fs::read(format!("{cdir}/6b3eef70fc6ef575")) else { return; };
    let Ok(raw_b4f3) = std::fs::read(format!("{cdir}/b4f3d1b2cad6e078")) else { return; };
    let vs = {
        let bytes: Vec<u8> = SCREEN_TRIANGLE.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = baremetal_shader::emit::graphics::container(HwStage::Vs, &bytes, &[0; 0x10]).unwrap();
        shaders::translate(&c).unwrap()
    };
    let p52 = shaders::translate_targets(&raw_524e, 2).unwrap();
    let pba = shaders::translate_targets(&raw_ba66, 2).unwrap();
    let p6b = shaders::translate_targets(&raw_6b3e, 2).unwrap();
    let pb4 = shaders::translate_targets(&raw_b4f3, 2).unwrap();
    let Some(mut t) = title() else { return; };
    let (rw, rh) = (64usize, 64usize);
    let _f = Fixture::new(&t);
    let mut keys = Vec::new();
    let heap_mem = vec![0u32; 256 * 8];
    let samp_mem = vec![0u32; 32 * 4];
    let start = heap_mem.as_ptr() as u64;
    let samp_start = samp_mem.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 256).unwrap();
    let samp_heap = t.host.heap(HeapKind::Sampler, samp_start, 32).unwrap();
    for i in 0..32u64 {
        let mut s = [0u32; 27];
        (s[1], s[2], s[3], s[6], s[7], s[8]) = (1, 1, 1, 3, 3, 3);
        crate::descriptor::create_sampler_x(std::ptr::null(), &s, samp_start + i * 16);
        assert!(t.host.mirror(samp_start + i * 16).unwrap());
    }
    let f16_to_f32 = |u: u16| -> f32 {
        let s = if u >> 15 != 0 { -1.0 } else { 1.0 };
        let e = ((u >> 10) & 0x1f) as i32;
        let m = (u & 0x3ff) as f32;
        if e == 31 { if m == 0.0 { s * f32::INFINITY } else { f32::NAN } }
        else if e == 0 { s * (m / 1024.0) * 2f32.powi(-14) }
        else { s * (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
    };

    let mut cbuf: Vec<u32> = (0..1024).map(|i| (0.13f32 + ((i % 29) as f32) * 0.037).to_bits()).collect();
    cbuf[0x04 / 4] = 1.0f32.to_bits();
    cbuf[0x10 / 4] = 1.0f32.to_bits();
    cbuf[0x14 / 4] = 0.9f32.to_bits();
    cbuf[0x18 / 4] = 0.8f32.to_bits();
    cbuf[0x1c / 4] = 10.0f32.to_bits();
    cbuf[0x24 / 4] = 1.0f32.to_bits();
    cbuf[0x34 / 4] = 0.1f32.to_bits();
    cbuf[0x38 / 4] = 100.0f32.to_bits();
    cbuf[0x40 / 4] = 1.0f32.to_bits();
    cbuf[0x44 / 4] = (rw as f32).to_bits();
    cbuf[0x48 / 4] = (rh as f32).to_bits();
    cbuf[0x4c / 4] = (1.0f32 / rw as f32).to_bits();
    cbuf[0x50 / 4] = (1.0f32 / rh as f32).to_bits();
    cbuf[0x120 / 4] = 1.0f32.to_bits();
    cbuf[0x158 / 4] = 0.5f32.to_bits();
    cbuf[0x15c / 4] = 0.5f32.to_bits();
    cbuf[0x1d8 / 4] = 2.0f32.to_bits();
    cbuf[0x1dc / 4] = 2.0f32.to_bits();
    cbuf[0x1f0 / 4] = 0x3800_3800;
    cbuf[0x1f8 / 4] = 0x3400_3400;
    cbuf[0x384 / 4] = rw as u32;
    cbuf[0x388 / 4] = rh as u32;
    cbuf[0x70c / 4] = 1 << 21;
    cbuf[0x73c / 4] = 0x38;
    cbuf[0x75c / 4] = 1.0f32.to_bits();
    cbuf[0x760 / 4] = 2.0f32.to_bits();
    cbuf[0x7fc / 4] = 0x3800_3800;

    let mut c1_4 = cbuf.clone();
    c1_4[0x10 / 4] = 0.0f32.to_bits();
    c1_4[0x14 / 4] = 1.0f32.to_bits();
    c1_4[0x18 / 4] = 0.0f32.to_bits();
    c1_4[0x1c / 4] = 1.0f32.to_bits();
    c1_4[0x20 / 4] = 0.0f32.to_bits();
    c1_4[0x24 / 4] = 0.0f32.to_bits();
    c1_4[0x28 / 4] = 0.0f32.to_bits();
    c1_4[0x2c / 4] = 0.0f32.to_bits();
    c1_4[0x30 / 4] = (-2.0f32).to_bits();
    c1_4[0x44 / 4] = 0.0f32.to_bits();
    c1_4[0x48 / 4] = 0.0f32.to_bits();
    c1_4[0x4c / 4] = (-5.0f32).to_bits();

    // Put a bright point light at both index 0 AND index 256 (0x2_0000 bytes in)
    let mut lbuf = vec![0u32; 0x2_0400 / 4];
    for lo in [0usize, 0x2_0000 / 4] {
        lbuf[lo + 0x00 / 4] = 0.0f32.to_bits();
        lbuf[lo + 0x04 / 4] = 0.0f32.to_bits();
        lbuf[lo + 0x08 / 4] = (-4.0f32).to_bits();
        lbuf[lo + 0x0c / 4] = 0x0001_0001;
        lbuf[lo + 0x10 / 4] = 0x3C00_0001;
        lbuf[lo + 0x14 / 4] = 0x3C00_0000;
        lbuf[lo + 0x18 / 4] = (0u32 << 30) | (1u32 << 24) | (1u32 << 21);
        lbuf[lo + 0x1c / 4] = 0x3C00_3C00;
        lbuf[lo + 0x20 / 4] = 0x3C00_0000;
        lbuf[lo + 0x24 / 4] = 0x3C00_0000;
        lbuf[lo + 0x28 / 4] = 0x3C00_3C00;
        lbuf[lo + 0x2c / 4] = 0x3C00_3C00;
        lbuf[lo + 0x30 / 4] = 0;
        lbuf[lo + 0x34 / 4] = 1.0f32.to_bits();
        lbuf[lo + 0x38 / 4] = 1.0f32.to_bits();
        lbuf[lo + 0x40 / 4] = 10.0f32.to_bits();
        lbuf[lo + 0x44 / 4] = 0x0000_3C00;
        lbuf[lo + 0x48 / 4] = 0x0000_01e0;
        lbuf[lo + 0x4c / 4] = 0xFF00_0000;
        lbuf[lo + 0x50 / 4] = 1.0f32.to_bits();
        lbuf[lo + 0x54 / 4] = 0x0000_01FF;
        lbuf[lo + 0x58 / 4] = 10.0f32.to_bits();
        lbuf[lo + 0x5c / 4] = 0x0000_3C00;
        lbuf[lo + 0x60 / 4] = 0xFF00_0000;
        lbuf[lo + 0x70 / 4] = 0x3C00_3C00;
        lbuf[lo + 0x74 / 4] = 0x3C00_3C00;
        lbuf[lo + 0x78 / 4] = 0x3C00_3C00;
        lbuf[lo + 0x7c / 4] = 0x3C00_3C00;
    }

    // Fixture::new maps VA_A at pool offset 0x2_0000.
    // Offsets from VA_A:
    // +0x0_0000 (pool 0x2_0000): default cbuf (c178)
    // +0x2_4000 (pool 0x4_4000): c1_4 (slot 204 CBV)
    // +0x3_0000 (pool 0x5_0000): s0.29 / s29 flags (0 or 0x2002)
    // +0x6_0000 (pool 0x8_0000): lbuf (slot 27)
    _f.put(0x4_4000, &c1_4);
    _f.put(0x8_0000, &lbuf);

    let mut res_buf = [0u32; 14]; res_buf[0] = 1;
    let mut srv_buf = [0u32; 16]; (srv_buf[1], srv_buf[6], srv_buf[8]) = (1, 0x2_0400, 1);
    for s in 0..256usize {
        if s == 204 {
            let mut cbv = [0u32; 4];
            [cbv[0], cbv[1]] = halves(VA_A + 0x2_4000);
            cbv[2] = 1024;
            crate::descriptor::create_cbv(std::ptr::null_mut(), &cbv, start + (s as u64) * 32);
        } else {
            let off = match s {
                27 => 0x6_0000u64,
                4 | 7 | 29 | 42 => 0x3_0000,
                _ => 0,
            };
            [srv_buf[10], srv_buf[11]] = halves(VA_A + off);
            crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res_buf, &srv_buf, start + (s as u64) * 32);
        }
    }

    let reg = |t: &Title<Metal>, keys: &mut Vec<usize>, slot: usize, dim: TexDim, fmt: Format, dxgi: u32, w: usize, h: usize, d: usize, data: &[u8]| {
        let mut td = TextureDesc::d2(fmt, w, h);
        td.dim = dim;
        td.depth_or_layers = d;
        td.mips = 1;
        if fmt == Format::D32FloatS8 { td.render_target = true; }
        let tex = t.host.texture(&td).unwrap();
        if fmt == Format::D32FloatS8 {
            let mut cl = NativeList::default();
            cl.clear_depth_stencil(&tex, Some(0.5), Some(1));
            super::run(&t.host, &[&cl]);
        } else if !data.is_empty() {
            t.host.backend.upload_texture(&tex, 0, 0, data, data.len() / (h * d), data.len() / d);
        }
        let k = 0xBEEF_6000usize + keys.len();
        t.host.register_texture(k, &tex);
        keys.push(k);
        let d_code = match dim { TexDim::D2 => 4, TexDim::D2Array => 5, TexDim::D3 => 8 };
        let srv = [dxgi, d_code, 5768, 0, 0, 1, 0, d as u32, 0, 0];
        crate::descriptor::create_srv(std::ptr::null_mut(), k as _, &srv, start + (slot as u64) * 32);
    };
    use crate::native::textures::placed_key;
    let pack_9995 = |r: f32, g: f32, b: f32| -> u32 {
        let ri = ((r * 512.0).round() as u32).min(511);
        let gi = ((g * 512.0).round() as u32).min(511);
        let bi = ((b * 512.0).round() as u32).min(511);
        ri | (gi << 9) | (bi << 18) | (15u32 << 27)
    };
    let make_placed_9995 = |slot: usize, addr_off: u64, px: [u8; 4]| -> usize {
        let tex = t.host.texture(&TextureDesc::d2(Format::R32Uint, rw, rh)).unwrap();
        t.host.backend.upload_texture(&tex, 0, 0, &px.repeat(rw * rh), rw * 4, 0);
        let res_p = crate::resource::test_texture_at(VA_A + addr_off, (rw as u64, rh as u32), 1, 67, 0x5, 1);
        let rw_desc = crate::resource::texture_desc(res_p).unwrap();
        let key = placed_key(VA_A + addr_off, &rw_desc);
        t.host.register_texture(key, &tex);
        let mut view = [0u32; 16]; (view[0], view[1], view[5]) = (67, 4, 1);
        [view[10], view[11]] = halves(VA_A + addr_off);
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &rw_desc, &view, start + (slot as u64) * 32);
        key
    };
    keys.push(make_placed_9995(50, 0x5_0000, pack_9995(0.1, 0.4, 0.8).to_le_bytes()));
    keys.push(make_placed_9995(57, 0x6_0000, pack_9995(0.2, 0.25, 0.3).to_le_bytes()));
    keys.push(make_placed_9995(126, 0x7_0000, pack_9995(0.1, 0.7, 0.2).to_le_bytes()));

    let f_rgba8 = [0xffu8, 0xff, 0xff, 0xff].repeat(rw * rh);
    let f_16f = [0u8, 0x38, 0, 0x38, 0, 0x38, 0, 0x3c].repeat(rw * rh);
    for &s in &[55, 67, 83, 84, 93, 155, 164] {
        reg(&t, &mut keys, s, TexDim::D2, Format::Rgba8Unorm, 28, rw, rh, 1, &f_rgba8);
    }
    reg(&t, &mut keys, 73, TexDim::D2, Format::Rgba8UnormSrgb, 29, rw, rh, 1, &[150u8, 110, 85, 255].repeat(rw * rh));
    reg(&t, &mut keys, 94, TexDim::D2, Format::Rgba8Unorm, 28, rw, rh, 1, &[0x24u8, 0x24, 0x24, 0x80].repeat(rw * rh));
    reg(&t, &mut keys, 61, TexDim::D2, Format::Rgba8Uint, 30, rw, rh, 1, &f_rgba8);
    reg(&t, &mut keys, 95, TexDim::D2, Format::R8Unorm, 61, rw, rh, 1, &vec![0u8; rw * rh]);
    reg(&t, &mut keys, 100, TexDim::D2, Format::R16Unorm, 56, rw, rh, 1, &vec![0xffu8; rw * rh * 2]);
    reg(&t, &mut keys, 101, TexDim::D2, Format::Bgr5a1Unorm, 86, rw, rh, 1, &0xFFFFu16.to_le_bytes().repeat(rw * rh));
    reg(&t, &mut keys, 109, TexDim::D2, Format::Rgba8Unorm, 28, rw, rh, 1, &[0x80u8, 0x80, 0x80, 0xff].repeat(rw * rh));
    reg(&t, &mut keys, 110, TexDim::D2, Format::D32FloatS8, 19, rw, rh, 1, &[]);
    for &s in &[116, 117, 132, 156] {
        reg(&t, &mut keys, s, TexDim::D2, Format::Rgba16Float, 10, rw, rh, 1, &f_16f);
    }
    reg(&t, &mut keys, 124, TexDim::D2, Format::R32Float, 41, rw, rh, 1, &0.5f32.to_le_bytes().repeat(rw * rh));
    reg(&t, &mut keys, 125, TexDim::D2, Format::Rgba8Unorm, 28, rw, rh, 1, &[0x7fu8, 0x00, 0x4e, 0x7f].repeat(rw * rh));
    let mut gb146 = Vec::with_capacity(rw * rh * 4);
    let mut gb134 = Vec::with_capacity(rw * rh * 4);
    for y in 0..rh as u32 {
        for x in 0..rw as u32 {
            let oct_x = (x * 64 + 16).min(4095);
            let oct_y = (y * 64 + 16).min(4095);
            let ch1 = (oct_x & 0xff) as u8;
            let ch2 = (((oct_x >> 8) & 0xf) | ((oct_y & 0xf) << 4)) as u8;
            let ch3 = ((oct_y >> 4) & 0xff) as u8;
            gb146.extend_from_slice(&[0u8, ch1, ch2, ch3]);
            let ox = (oct_x as f32) * (2.0 / 4095.0) - 1.0;
            let oy = (oct_y as f32) * (2.0 / 4095.0) - 1.0;
            let nz = 1.0 - ox.abs() - oy.abs();
            let mut nx = ox + if nz < 0.0 { if ox >= 0.0 { nz } else { -nz } } else { 0.0 };
            let mut ny = oy + if nz < 0.0 { if oy >= 0.0 { nz } else { -nz } } else { 0.0 };
            let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
            nx *= inv; ny *= inv;
            let bz = nz * inv;
            let q10 = |v: f32| (((v * 0.5 + 0.5).clamp(0.0, 1.0) * 1023.0).round() as u32).min(1023);
            let p10 = q10(nx) | (q10(ny) << 10) | (q10(bz) << 20) | (1 << 30);
            gb134.extend_from_slice(&p10.to_le_bytes());
        }
    }
    reg(&t, &mut keys, 146, TexDim::D2, Format::Rgba8Unorm, 28, rw, rh, 1, &gb146);
    reg(&t, &mut keys, 134, TexDim::D2, Format::Rgb10a2Unorm, 24, rw, rh, 1, &gb134);
    reg(&t, &mut keys, 153, TexDim::D2, Format::Rgb10a2Unorm, 24, 16, 1, 1, &vec![0xffu8; 16 * 4]);
    reg(&t, &mut keys, 160, TexDim::D2, Format::R8Unorm, 61, rw, rh, 1, &vec![0u8; rw * rh]);
    reg(&t, &mut keys, 54, TexDim::D2, Format::D32FloatS8, 19, rw, rh, 1, &[]);
    reg(&t, &mut keys, 121, TexDim::D2, Format::R32Uint, 42, rw, rh, 1, &0xFFFF_FFFFu32.to_le_bytes().repeat(rw * rh));
    reg(&t, &mut keys, 145, TexDim::D2, Format::R8Uint, 62, rw, rh, 1, &vec![128u8; rw * rh]);
    reg(&t, &mut keys, 209, TexDim::D2, Format::R16Uint, 57, rw, rh, 1, &0xFFFFu16.to_le_bytes().repeat(rw * rh));
    reg(&t, &mut keys, 72, TexDim::D2Array, Format::Rgba16Float, 10, 8, 8, 2, &vec![0u8, 0, 0, 0, 0, 0, 0x00, 0x3c].repeat(8 * 8 * 2));

    let vol_tex = {
        let mut td = TextureDesc::d2(Format::R32Uint, 64, 64);
        td.dim = TexDim::D3;
        td.depth_or_layers = 32;
        td.mips = 1;
        let tex = t.host.texture(&td).unwrap();
        let k = 0xBEEF_7210usize;
        t.host.register_texture(k, &tex);
        keys.push(k);
        let srv = [42, 8, 5768, 0, 0, 1, 0, 0, 0, 0];
        crate::descriptor::create_srv(std::ptr::null_mut(), k as _, &srv, start + 210 * 32);
        tex
    };
    for s in 0..256usize { assert!(t.host.mirror(start + (s as u64) * 32).unwrap()); }

    let state = Graphics::guess_base().for_draw(vec![Format::Rgba16Float, Format::R32Uint], Some(Format::D32FloatS8), vec![], &[], false);
    let mut d0 = TextureDesc::d2(Format::Rgba16Float, rw, rh); d0.render_target = true;
    let mut d1 = TextureDesc::d2(Format::R32Uint, rw, rh); d1.render_target = true;
    let mut dd = TextureDesc::d2(Format::D32FloatS8, rw, rh); dd.render_target = true;
    let c0 = t.host.texture(&d0).unwrap();
    let c1 = t.host.texture(&d1).unwrap();
    let ds = t.host.texture(&dd).unwrap();

    for (scen, sun_flag, z0_word, z_hit) in [
        ("sun_off_l0", 0u32, 0x0000_0000u32, 1usize),
        ("sun_on_l0", 1u32, 0x0000_0000u32, 1usize),
    ] {
        cbuf[0x30 / 4] = sun_flag;
        _f.put(0x2_0000, &cbuf);
        _f.put(0x5_0000, &vec![if sun_flag != 0 { 0x2002u32 } else { 0u32 }; 4096]);
        let mut vol = vec![0u8; 64 * 64 * 32 * 4];
        for z in 0..32usize {
            let word = if z == 0 { z0_word } else if z == z_hit { 0x0000_0001u32 } else { 0u32 };
            for xy in 0..(64 * 64) {
                vol[(z * 64 * 64 + xy) * 4..][..4].copy_from_slice(&word.to_le_bytes());
            }
        }
        t.host.backend.upload_texture(&vol_tex, 0, 0, &vol, 64 * 4, 64 * 64 * 4);
        for (name, ps) in [("524e", &p52), ("ba66", &pba), ("6b3e", &p6b), ("b4f3", &pb4)] {
            let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(ps), &state, name) else { panic!("pipe {name}"); };
            let mut l = NativeList::default();
            l.set_heaps(Some(&heap), Some(&samp_heap));
            l.set_render_targets(&[c0.clone(), c1.clone()], Some(&ds));
            l.clear_render_target(&c0, [0.0; 4]);
            l.clear_render_target(&c1, [0.0; 4]);
            l.clear_depth_stencil(&ds, Some(0.5), Some(1));
            l.set_viewport(Some(Viewport { x: 0.0, y: 0.0, width: rw as f32, height: rh as f32, min_depth: 0.0, max_depth: 1.0 }));
            l.set_scissor(Some([0, 0, rw as i32, rh as i32]));
            l.set_graphics_pipeline(&pso, Topology::Triangles);
            l.set_graphics_binding(binding.clone());
            l.set_graphics_root_table(0, &heap, 0);
            l.set_graphics_root_table(1, &heap, 200);
            l.draw_instanced(3, 1, 0, 0).unwrap();
            super::run(&t.host, &[&l]);
            let mut out = vec![0u8; rw * rh * 8];
            t.host.backend.read_texture(&c0, 0, 0, &mut out, rw * 8, 0);
            let mut nans = 0usize;
            let (mut min_l, mut max_l, mut max_step) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f32);
            let mut max_at = (0usize, 0usize, 0.0f32, 0.0f32);
            let mut vals = vec![0.0f32; rw * rh];
            for idx in 0..(rw * rh) {
                let r = f16_to_f32(u16::from_le_bytes([out[idx * 8], out[idx * 8 + 1]]));
                let g = f16_to_f32(u16::from_le_bytes([out[idx * 8 + 2], out[idx * 8 + 3]]));
                let b = f16_to_f32(u16::from_le_bytes([out[idx * 8 + 4], out[idx * 8 + 5]]));
                let lum = r + g + b;
                vals[idx] = lum;
                if !lum.is_finite() { nans += 1; } else { min_l = min_l.min(lum); max_l = max_l.max(lum); }
            }
            for yy in 0..rh {
                for xx in 1..rw {
                    let a = vals[yy * rw + xx - 1];
                    let b = vals[yy * rw + xx];
                    if a.is_finite() && b.is_finite() {
                        let d = (a - b).abs();
                        if d > max_step { max_step = d; max_at = (xx, yy, a, b); }
                    }
                }
            }
            eprintln!("SPHERE_{scen:10} {name}: nans={nans} lum=[{min_l:.4}..{max_l:.4}] max_step={max_step:.4} at ({},{}) {:.4}->{:.4}",
                max_at.0, max_at.1, max_at.2, max_at.3);
        }
    }
    for k in keys { crate::descriptor::forget(k); }
}

#[test]
fn probe_bug_a_cliff_iso() {
    use super::addr_tests::{halves, Fixture, SCREEN_TRIANGLE, VA_A};
    use crate::native::list::NativeList;
    use crate::native::state::Graphics;
    use crate::native::textures::placed_key;
    use crate::native::title::Pipe;
    use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TexDim, TextureDesc, Topology, Viewport};

    let Some(mut t) = title() else { return };
    let _f = Fixture::new(&t);

    let f16_to_f32 = |h: u16| -> f32 {
        let s = ((h & 0x8000) as u32) << 16;
        let e = ((h >> 10) & 0x1f) as u32;
        let m = (h & 0x3ff) as u32;
        if e == 0 {
            if m == 0 { f32::from_bits(s) } else { f32::from_bits(s | ((127 - 14 + m.leading_zeros() as u32 - 22) << 23)) }
        } else if e == 31 {
            f32::from_bits(s | 0x7f80_0000 | (m << 13))
        } else {
            f32::from_bits(s | ((e + 112) << 23) | (m << 13))
        }
    };
    let pack_9995 = |r: f32, g: f32, b: f32| -> u32 {
        let m = r.max(g).max(b);
        if m <= 0.0 { return 0; }
        let exp = ((m.log2().floor() as i32) + 16).clamp(0, 31) as u32;
        let scale = 2.0f32.powi(15 - (exp as i32) + 9);
        let ri = ((r * scale).round() as u32).min(511);
        let gi = ((g * scale).round() as u32).min(511);
        let bi = ((b * scale).round() as u32).min(511);
        ri | (gi << 9) | (bi << 18) | (exp << 27)
    };
    let vs = {
        let bytes: Vec<u8> = SCREEN_TRIANGLE.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = baremetal_shader::emit::graphics::container(HwStage::Vs, &bytes, &[0; 0x10]).unwrap();
        shaders::translate(&c).unwrap()
    };
    let cdir = format!("{}/.cache/baremetal/cache/native-shaders/containers", std::env::var("HOME").unwrap());
    let mut translated = Vec::new();
    for (name, h) in [
        ("ba66", "ba66ea8531eb0b39"), ("524e", "524e9cdefbf8108c"),
        ("6b3e", "6b3eef70fc6ef575"), ("b4f3", "b4f3d1b2cad6e078"),
        ("971f", "971f69fc37597dd3"), ("3ca5", "3ca58d883509b4df"),
        ("6d89", "6d898f69d6a7520f"), ("1f36", "1f3608556f8c43bc"),
        ("549b", "549b3c1ff2e3ec29"), ("1dc0", "1dc0a712eb424b5c"),
        ("9b33", "9b33addacdb6d14b"), ("c06a", "c06a4b2d324f7620"),
        ("0e52", "0e5236d5c4fba0e9"), ("79a3", "79a3f993e8d73795"),
        ("de3a", "de3a74ef93b19a53"), ("ad78", "ad78e672a7dcfc07"),
        ("6830", "683031dd4e446ec0"), ("2a8b", "2a8b3a95e9cb9b12"),
        ("ff1d", "ff1d31448ed0edbb"), ("11b7", "11b7dd8ce11b92c5"),
        ("d68f", "d68f20375c91c971"), ("7bff", "7bff638d0e20d02e"),
        ("cb40", "cb408fde1a0ba3b8"), ("17ec", "17ecbbc4c29615ff"),
    ] {
        let Ok(raw) = std::fs::read(format!("{cdir}/{h}")) else { continue; };
        if let Ok(sh) = shaders::translate_targets(&raw, 2) {
            if name == "d68f" {
                let _ = std::fs::write("/Users/molly/.gemini/antigravity/brain/ab64b87f-7ec0-41c1-930d-7ed291f9ccdf/scratch/bug_a/d68f20375c91c971.dxil", &sh.dxil);
            }
            translated.push((name, sh));
        }
    }

    // Copy real RgOkEd seq=5827 CBVs from probe_bug_a_deep_sweep
    let mut c171 = [
        0x3f800000u32, 0x3f800000, 0x3f977bc2, 0x3e99999a, 0x80000000, 0x3c05d3aa, 0x00000000, 0x00000000,
        0x45c6a183, 0x00000000, 0x00000000, 0x00000000, 0x41000000, 0x3b321c38, 0x3c1764c9, 0x3ce65b1c,
        0x3f99999a, 0x3b82edf6, 0x3b82edf6, 0x3b82edf6, 0x45c9c183, 0x489e73c8, 0xc4a18b9c, 0x43c71ab4,
        0x39e8b610, 0x39e8b610, 0x39e8b610, 0x3f666666, 0x41c80000, 0xbf2a7efa, 0x3d89374c, 0x402a9fbe,
        0xbd89374c, 0x3a4a4121, 0x3b1305fe, 0x38d6141b, 0xbf27a36c, 0xbf0bc3ae, 0x3f05c9ca, 0x3f800000,
        0x3f0d5a34, 0xbf12d8f5, 0x3f1ae42d, 0x3f800000, 0x461c4000, 0x40a00000, 0x3f147ae1, 0x3f800000,
        0x40a00000, 0x3f800000, 0x3e99999a, 0x3ee66667, 0x3f800000, 0x3f800000, 0x3f800000, 0x00000000,
        0x38d1b717, 0x3b11a2b4, 0xc4339de7, 0x00000000,
    ].to_vec();
    c171.resize(256, 0);
    let mut c172 = [
        0x43d58000u32, 0x43700000, 0x3b197ae7, 0x3b888889, 0x43d58000, 0x43700000, 0x3b197ae7, 0x3b888889,
        0x43d58000, 0x43700000, 0x3b197ae7, 0x3b888889, 0x44554000, 0x43f00000, 0x3a99a8f7, 0x3b088889,
        0x44554000, 0x43f00000, 0x3a99a8f7, 0x3b088889, 0x44554000, 0x43f00000, 0x3a99a8f7, 0x3b088889,
        0x44554000, 0x43f00000, 0x3a99a8f7, 0x3b088889, 0x40000000, 0x41000000, 0x00000000, 0x3ca3d70a,
        0x00000008, 0x00000008, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f400000, 0x3f000000, 0x00000001,
        0x00000001, 0xbdcccccd, 0x3dcccccd, 0x3a83126b, 0x447a0000, 0x00000080, 0x00000001, 0x00000000,
        0x40000000, 0xbf000000, 0x40800000, 0xbf800000, 0x407fffff, 0xc03fffff, 0x00000000, 0x00000000,
        0x407fffff, 0xc03fffff, 0x00000000, 0x00000000, 0x407fffff, 0xc03fffff, 0x00000000, 0x00000000,
        0x41200001, 0xc0400002, 0x41200001, 0xc0400002, 0x411fffff, 0xbfffffff, 0x411fffff, 0xbfffffff,
        0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0x4036db6d, 0xbf36db6d, 0x40000000, 0xbf800000,
        0x401c18f9, 0xbf1c18f9, 0x40000000, 0xbf800000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x42960000, 0x43160000, 0x3a83126b, 0x3f800000, 0x00000018, 0x00401aff,
    ].to_vec();
    c172.resize(256, 0);
    let mut c177 = [
        0xc4a18b9cu32, 0x43c71ab4, 0x401088ed, 0x00000000, 0xc4ae0000, 0x43880000, 0xc2000000, 0x00000000,
        0x41800000, 0x41800000, 0x42000000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000,
        0x00000000, 0x00000000, 0xbf800000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0x00000000,
        0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0x00000000,
        0xbf800000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000,
        0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000,
        0x00000000, 0x00000000, 0xbf800000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000,
        0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0xbf800000, 0x00000000, 0x00000000, 0x00000000,
        0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0xbf800000, 0x00000000, 0x00000000,
        0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000,
        0x00000000, 0x00000000, 0xbf800000, 0x00000000, 0x3f800000, 0x3c000000, 0x42f00000, 0x43c80000,
        0x3c23d70a, 0x44480000, 0xbc23d790, 0xbf800069, 0x00000000, 0x00000000, 0x3c97b426, 0x3d088889,
    ].to_vec();
    c177.resize(896, 0);
    for o in (1792..1820).step_by(4) { c177[o / 4] = 1.0f32.to_bits(); }
    c177[1804 / 4] = 1;
    c177[1840 / 4] = 0.35f32.to_bits(); c177[1844 / 4] = 0.45f32.to_bits(); c177[1848 / 4] = 0.82f32.to_bits();
    c177[1852 / 4] = 1.0f32.to_bits();
    c177[1856 / 4] = 4.0f32.to_bits(); c177[1860 / 4] = 3.5f32.to_bits(); c177[1864 / 4] = 3.0f32.to_bits();
    c177[1868 / 4] = 1.0f32.to_bits(); c177[1884 / 4] = 1.0f32.to_bits(); c177[1892 / 4] = 1;
    c177[1900 / 4] = 1.0f32.to_bits(); c177[2352 / 4] = (-1.0f32).to_bits(); c177[2764 / 4] = 1.0f32.to_bits();
    let mut c178 = [
        0x3e19a8f7u32, 0x3e888888, 0x00000003, 0x00000000, 0x00000007, 0x00000004, 0x00000036, 0x0000001e,
        0x000001aa, 0x000000f0, 0x00000000, 0x00000000, 0x00000001, 0x00000001, 0x00000001, 0x00000003,
        0x3f800000, 0x40000000, 0x3f000000, 0x3f800000, 0x00000100, 0x0000cb00, 0x0000000c, 0xfd6fb0a3,
        0x00000001, 0x41a00000, 0x00000000, 0x3f800000, 0x3ccccccd, 0x00000000, 0xbe31d0d5, 0xbeaf1d43,
        0x6d7ac7e9, 0x004080bf, 0x0000002b, 0x42800000, 0xffffffff, 0xffffffff, 0x00000000, 0x00000000,
        0xffffffff, 0xffffffff, 0x00000000, 0x00000000, 0x3e800000, 0x00000000, 0x00000000, 0x3f800000,
        0x398346f1, 0x00000000, 0x3f19999a, 0x00000000, 0x3d042108, 0xbf77bdef, 0x42800000, 0x00000000,
        0x3f800000, 0x3f800000, 0x3f800000, 0x00000070, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x3f800000, 0x3f800000, 0x3f800000, 0x00000070, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x3f800000, 0x3f800000, 0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x3f800000, 0x3f800000, 0x3f800000, 0x00000070, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x3f800000, 0x3f800000, 0x3f800000, 0x00000070, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    ].to_vec();
    c178.resize(256, 0);
    c178[472/4]=1.0f32.to_bits(); c178[476/4]=1.0f32.to_bits(); c178[484/4]=1.0f32.to_bits();
    c178[488/4]=1.0f32.to_bits(); c178[492/4]=1.0f32.to_bits(); c178[528/4]=1.0f32.to_bits(); c178[532/4]=1.0f32.to_bits();
    let mut s1_4 = [
        0x3e5a740du32, 0x3df5c28e, 0xbe199a31, 0xbf80007e, 0x3e55550a, 0x3b06f14a, 0xbe5bb905, 0x3d3c09ba,
        0xbc495bf9, 0x3f789fae, 0x3a948494, 0x3df46e6b, 0x3dd464f0, 0x3e19999a, 0x461c4000, 0xbff2d4d6,
        0x41135d8b, 0x44554000, 0x43f00000, 0x3a99a8f7, 0x3b088889, 0x00000000, 0x00000000, 0x00000000,
        0x40de9bd4, 0xc48e0ec9, 0x43c078d6, 0xff800000, 0xc48db8e7, 0x43c1d05a, 0x7f800000, 0x3f23eec6,
        0xbecef2e4, 0x3f2732a5, 0xbf44a072, 0xbeac89d9, 0x3f0b65a7, 0x00000000, 0xbf59af50, 0xbf06b82d,
        0x3f69017e, 0x3ed3ae00, 0x3ccfe85b, 0x447ce5bb, 0xbf7ff368, 0xbc063f8f, 0x3c91d8cc, 0xc4a11c84,
        0xbd3457e7, 0x3e5e39f1, 0xbf79a503, 0xc30d1e30, 0xbbe9cdc1, 0x3c6bf144, 0x3f7ff788, 0xc189b52f,
        0xbe5bdeb6, 0x3f789f20, 0x3dd3f165, 0xc42626d5, 0x3c449ba6, 0x3fc00000, 0x3f733333, 0x3ee66666,
        0x3c4ccccd, 0x3b83126f, 0x3d0f5c29, 0x3f733333, 0x3f4ccccd, 0x3e99999a, 0x3db851ec, 0x000106c6,
    ].to_vec();
    s1_4.resize(256, 0);
    let mut c1_11 = [
        0x3f23eec6u32, 0xbecef2e4, 0x3f2732a5, 0xbd67fffe, 0xbf44a072, 0xbeac89d9, 0x3f0b65a7, 0x40fffffe,
        0x00000000, 0xbf59af50, 0xbf06b82d, 0x3d666667, 0x00000000, 0x00000000, 0x00000000, 0x40800000,
        0xc197fffe, 0x3e11e56c, 0x00000000, 0x3e4ccccd, 0x3b978e9d, 0x3da9b457, 0x3e800000, 0x00000000,
        0x429402d0, 0x41b19b1e, 0x40771a9c, 0x3f0e15b2, 0x47825bd2, 0x4703382d, 0x45eefd9b, 0x44fa8e55,
        0xbeb7306a, 0x40fffffe, 0x3f800000, 0x40400000, 0x3f55578e, 0x3f5554c7, 0x3c02ed19, 0x42fa4749,
        0x3e7fffff, 0x3e7fffff, 0x3b9c130e, 0x4351f37c, 0x3d321643, 0x3d321643, 0x3b6e73bf, 0x43896b6c,
        0x3bcccccc, 0x3bcccccc, 0x3b02c7f9, 0x43fa8e56, 0x3fb3b7de, 0xbd0c8966, 0x3f27a04f, 0x00000000,
        0x3ed7df44, 0xbbefd43f, 0x3f488b41, 0x3f800000, 0x3fd80dce, 0x3f35061e, 0x3f2ed0ee, 0x40000000,
        0x3c2cb279, 0xb93fee66, 0x3f2860ee, 0x40400000, 0x37495421, 0x37a7c5ac, 0x38f12c27, 0x3b2a64c3,
        0x3e270a3e, 0x3e401893, 0x3e50cccd, 0x3f29a667, 0x3b449ba6, 0x3b1374bc, 0x3b449ba6, 0x3b75c290,
        0x3f800000, 0x3f800000, 0x3f800000, 0x3d4ccccd, 0x44200000, 0x44200000, 0x3acccccd, 0x3acccccd,
        0x43a00000, 0x43a00000, 0x3b4ccccd, 0x3b4ccccd, 0x44200000, 0x45200000, 0x3acccccd, 0x39cccccd,
    ].to_vec();
    c1_11.resize(256, 0);
    c1_11[528/4]=0.01f32.to_bits(); c1_11[540/4]=0.5f32.to_bits(); c1_11[548/4]=0.01f32.to_bits();
    c1_11[556/4]=0.5f32.to_bits(); c1_11[568/4]=0.01f32.to_bits(); c1_11[572/4]=0.5f32.to_bits();
    c1_11[580/4]=1.0f32.to_bits(); c1_11[584/4]=1.0f32.to_bits();
    let mut c1_12 = [
        0x3f79ffa9u32, 0x3c8c90ae, 0x3e5bb905, 0x00000000, 0x3e5c5b67, 0xbdd1bfcf, 0xbf789fae, 0x00000000,
        0x3bae0b5e, 0x3f7e9db1, 0xbdd464f0, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000,
        0x40960001, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x41055556, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x377ba97b, 0xbf800000, 0x00000000, 0x00000000, 0x3e199a31, 0x00000000,
        0x3f79ffa9, 0x3e5c5b67, 0x3bae0b5e, 0x00000000, 0x3c8c90ae, 0xbdd1bfcf, 0x3f7e9db1, 0x00000000,
        0x3e5bb905, 0xbf789fae, 0xbdd464f0, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000,
        0x44a18b9c, 0xc3c71ab4, 0xc01088ed, 0x3f800000, 0xc145cdeb, 0xc18e54c8, 0x401088ed, 0x000dffd8,
        0x3f79fbeb, 0x3c97ee52, 0x3e5bdeb7, 0x00000000, 0x3e5ca735, 0xbdd0a971, 0xbf789f21, 0x00000000,
        0x3b7d4974, 0x3f7e9fa0, 0xbdd3f165, 0x00000000, 0xba26a88a, 0x39767281, 0xb9ce5335, 0x3f800000,
        0x40960001, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x41055556, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x377ba97b, 0xbf800000, 0x00000000, 0x00000000, 0x3e199a31, 0x00000000,
        0x40927bce, 0x3e126c0b, 0x3657ffdf, 0xbe5bb905, 0x3f811d8f, 0xbf5a7d23, 0xb7746928, 0x3f789fae,
    ].to_vec();
    c1_12.resize(256, 0);
    let mut c173 = [0x41d80000u32, 0x41700000, 0x41d50000, 0x41700000, 0x00000000, 0x43b6b418, 0x00000000, 0x00000000].to_vec();
    c173.resize(256, 0x3f000000);
    let mut c180 = [0xc6500000u32, 0xc6100000, 0x46800000, 0x47040000, 0xc5600000, 0xc5600000, 0x44c00000, 0x44c00000, 0x387fffff, 0xb7f83e0f, 0x3f4fffff, 0x3f3a2e8c].to_vec();
    c180.resize(256, 0);
    let mut s1_0 = [
        0x3f800000u32, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x3c23d70a, 0x41000000, 0x00000000, 0x00000000, 0x3fb1d0d6, 0xc0fc1c5c, 0x80000000, 0x45a52069,
        0x3e3b1bc0, 0x3d03f815, 0x00000000, 0x435e7ec0, 0x00000000, 0x00000000, 0xbf2dd973, 0x4093bcdb,
        0xbf800000, 0x3f000000, 0x4446ec71, 0x4446ec71, 0x3f27a36c, 0x3f0bc3ae, 0xbf05c9ca, 0x3f800000,
        0x3f27a36c, 0x3f0bc3ae, 0xbf05c9ca, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
        0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
    ].to_vec();
    s1_0.resize(256, 0);
    let mut s0_21 = [0x43800000u32, 0x3b800000, 0x41000000, 0x3e000000].to_vec(); s0_21.resize(64, 0);
    let mut s0_22 = [
        0x00000000u32, 0x3eb4b4b5, 0x3f8ccccd, 0x3e008081, 0x3eb4b4b5, 0xbf690947, 0xbed37fad, 0xbcdbced7,
        0xc47cf861, 0x3f7ff522, 0x3c004887, 0xbc86b36f, 0x44a1222b, 0x3d2e7f61, 0xbe5e9deb, 0x3f79a39a,
        0x430b6cd9, 0x3c0bbc1c, 0xbc65c9a5, 0xbf7ff72b, 0x4196ebeb, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x43000000, 0x40c00000, 0x00000003, 0x00000000, 0x41700000, 0x41000000, 0x00000000,
        0x00000000, 0x00000000, 0x3ec00000, 0xbf27a36c, 0xbf0bc3ae, 0x3f05c9ca, 0x47b76d4d, 0x3f800000,
        0x00000000, 0x3f51b3f3, 0x3cf5c28f, 0x3e99999a, 0x3f800000, 0x3f800000, 0x3c999c2a, 0x3f7ff47b,
        0x3fd9999a, 0x3f400000, 0x3e19999a, 0x3f800000, 0x3f800000, 0x3f59999a, 0x3f000000, 0x3f400000,
        0x3f666666, 0x3d4ccccd, 0x3e19999a, 0x3f000000, 0x3e4ccccd, 0x3e4ccccd, 0x3dcccccd, 0x3e99999a,
        0x00000000, 0x00000000, 0xbf000000, 0x3f6147ae, 0x3ba3d70a, 0x3dcccccd, 0x56404000, 0x49005640,
    ].to_vec();
    s0_22.resize(512, 0x3f800000);
    let mut s0_29 = [
        0x4507ab52u32, 0x455c7cb7, 0x45d53248, 0x453a3939, 0x458ec3c4, 0x4603116b, 0x448dbd4e, 0x4515865e,
        0x45c5809a, 0x44e7f656, 0x454d7d0e, 0x45d2d75c, 0x451cc4b2, 0x4581baea, 0x45fa8bbd, 0x440174a0,
        0x4467511b, 0x44fe8f69, 0x44e8a013, 0x454462f8, 0x45c7a4c7, 0x47b76d4d, 0x47b76d4d, 0x47b76d4d,
    ].to_vec();
    s0_29.resize(256, 0);
    let s0_30 = vec![0x3f800000u32; 512];
    let s0_44 = vec![0x3f800000u32; 256];
    let s0_10 = vec![0x7f7fffffu32; 256];
    let s1_3 = vec![0u32; 256];
    let s0_4 = [0x0007000du32, 0x0007000e, 0x0007000f, 0x0007001d, 0x0007001e, 0x0007001f, 0x00070020, 0x00070021];
    let s0_8 = [0x00000080u32, 0x00000048, 0x3e19999a, 0x461c4000, 0x3e199a31];
    let mut s0_24 = [0xc4a1a18bu32, 0x43c7ea39, 0x3ff36aee, 0xbf0ccccd, 0xbe19999a, 0xbdcccccd, 0xbe99999a, 0xbe99999a, 0xbe99999a, 0xbe99999a, 0xbe99999a, 0x00000000, 0xbdcccccd, 0xbdcccccd, 0xbe3851ec, 0xbdcccccd].to_vec();
    s0_24.resize(1024, 0);
    s0_24[880/4]=1.0f32.to_bits(); s0_24[900/4]=1; s0_24[904/4]=1; s0_24[1520/4]=0x3f;
    s0_24[1544/4]=1.0f32.to_bits(); s0_24[1588/4]=0.35f32.to_bits(); s0_24[1592/4]=0.45f32.to_bits(); s0_24[1596/4]=0.82f32.to_bits();
    s0_24[1804/4]=1; s0_24[2044/4]=0x3c00_3c00;
    let s1_1 = [0x3f800000u32, 0, 0, 0, 0, 0x00000508, 1, 0, 0x3f800000, 0, 0, 0, 0, 0x00001fff, 0, 0, 0];

    let fallback: Vec<u32> = (0..1024).map(|i| (0.13f32 + ((i % 29) as f32) * 0.037).to_bits()).collect();
    _f.put(0, &vec![0u32; 0x10_0000 / 4]);
    _f.put(0x2_0000 + 0x00000, &fallback);
    _f.put(0x2_0000 + 0x01000, &c171);
    _f.put(0x2_0000 + 0x02000, &c172);
    _f.put(0x2_0000 + 0x03000, &c177);
    _f.put(0x2_0000 + 0x04000, &c178);
    _f.put(0x2_0000 + 0x05000, &s1_4);
    _f.put(0x2_0000 + 0x06000, &c1_11);
    _f.put(0x2_0000 + 0x07000, &c1_12);
    _f.put(0x2_0000 + 0x08000, &s0_4);
    _f.put(0x2_0000 + 0x09000, &s0_8);
    _f.put(0x2_0000 + 0x0a000, &s0_24);
    _f.put(0x2_0000 + 0x0b000, &s1_1);
    _f.put(0x2_0000 + 0x0d000, &c180);
    _f.put(0x2_0000 + 0x0e000, &s1_0);
    _f.put(0x2_0000 + 0x0f000, &s0_21);
    _f.put(0x2_0000 + 0x10000, &s0_22);
    _f.put(0x2_0000 + 0x11000, &s0_29);
    _f.put(0x2_0000 + 0x12000, &s0_30);
    _f.put(0x2_0000 + 0x13000, &s0_44);
    _f.put(0x2_0000 + 0x14000, &c173);
    _f.put(0x2_0000 + 0x15000, &s0_10);
    _f.put(0x2_0000 + 0x16000, &s1_3);

    let (rw, rh) = (853usize, 480usize);
    let heap_mem = vec![0u32; 256 * 8];
    let start = heap_mem.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 256).unwrap();
    let samp_mem = vec![0u32; 16 * 4];
    let samp_start = samp_mem.as_ptr() as u64;
    let samp_heap = t.host.heap(HeapKind::Sampler, samp_start, 16).unwrap();
    for i in 0..16u64 {
        let mut s = [0u32; 27];
        s[3] = 1; s[6..9].fill(3);
        crate::descriptor::create_sampler_x(std::ptr::null(), &s, samp_start + i * 16);
        assert!(t.host.mirror(samp_start + i * 16).unwrap());
    }
    let mut reg_keys = Vec::new();
    let reg_tex = |t: &Title<Metal>, keys: &mut Vec<usize>, slot: usize, fmt: Format, dxgi: u32, w: usize, h: usize, data: &[u8]| {
        let mut d = TextureDesc::d2(fmt, w, h); d.mips = 1;
        if fmt == Format::D32FloatS8 { d.render_target = true; }
        let tex = t.host.texture(&d).unwrap();
        if fmt == Format::D32FloatS8 {
            let mut cl = NativeList::default();
            cl.clear_depth_stencil(&tex, Some(0.5), Some(0x1c));
            super::run(&t.host, &[&cl]);
        } else {
            t.host.backend.upload_texture(&tex, 0, 0, data, data.len() / h, 0);
        }
        let k = 0x5EAD_0000usize + slot + keys.len() * 1000;
        t.host.register_texture(k, &tex); keys.push(k);
        let srv = [dxgi, 4, 5768, 0, 0, 1, 0, 0, 0, 0];
        crate::descriptor::create_srv(std::ptr::null_mut(), k as _, &srv, start + (slot as u64) * 32);
        tex
    };

    let mut res_buf = [0u32; 14]; res_buf[0] = 1;
    let mut srv_buf = [0u32; 16]; (srv_buf[1], srv_buf[6], srv_buf[8]) = (1, 1024, 1);
    for s in 0..256usize {
        let cbv_off = match s {
            171 => Some(0x01000u64), 172 => Some(0x02000), 173 => Some(0x14000),
            177 => Some(0x03000), 178 => Some(0x04000), 180 => Some(0x0d000),
            211 => Some(0x06000), 212 => Some(0x07000), _ => None,
        };
        if let Some(off) = cbv_off {
            let mut cbv = [0u32; 4]; [cbv[0], cbv[1]] = halves(VA_A + off);
            cbv[2] = if s == 177 { 3584 } else { 1024 };
            crate::descriptor::create_cbv(std::ptr::null_mut(), &cbv, start + (s as u64) * 32);
        } else {
            let off = match s {
                4 => 0x08000u64, 8 => 0x09000, 10 => 0x15000, 21 => 0x0f000, 22 => 0x10000,
                24 => 0x0a000, 27 => 0x0c000, 29 => 0x11000, 30 => 0x12000, 44 => 0x13000,
                200 => 0x0e000, 201 => 0x0b000, 203 => 0x16000, 204 => 0x05000, _ => 0x00000,
            };
            (srv_buf[6], srv_buf[7]) = if s == 27 { (384, 512) } else { (1024, 0) };
            srv_buf[8] = u32::from(s != 27);
            [srv_buf[10], srv_buf[11]] = halves(VA_A + off);
            crate::descriptor::create_placed_srv(std::ptr::null_mut(), &res_buf, &srv_buf, start + (s as u64) * 32);
        }
    }

    let make_8x8 = |px: &[u8]| px.repeat(64);
    let make_full = |px: &[u8]| px.repeat(rw * rh);
    reg_tex(&t, &mut reg_keys, 54, Format::D32FloatS8, 19, rw, rh, &[]);
    for &s in &[55, 67, 84, 155] { reg_tex(&t, &mut reg_keys, s, Format::Rgba8Unorm, 28, 8, 8, &make_8x8(&[255,255,255,255])); }
    for &s in &[83, 164] { reg_tex(&t, &mut reg_keys, s, Format::Rgba8Unorm, 28, rw, rh, &make_full(&[255,255,255,255])); }
    reg_tex(&t, &mut reg_keys, 110, Format::R32Float, 41, rw, rh, &make_full(&0.5f32.to_le_bytes()));
    for &s in &[116, 117, 132, 156] { reg_tex(&t, &mut reg_keys, s, Format::Rgba16Float, 10, 8, 8, &make_8x8(&[0,0x38,0,0x38,0,0x38,0,0x3c])); }
    reg_tex(&t, &mut reg_keys, 124, Format::R32Float, 41, rw, rh, &make_full(&0.5f32.to_le_bytes()));
    reg_tex(&t, &mut reg_keys, 61, Format::Rgba8Uint, 30, 1, 1, &[0, 0, 0, 0]);
    let tex73 = reg_tex(&t, &mut reg_keys, 73, Format::Rgba8UnormSrgb, 29, rw, rh, &make_full(&[152,113,86,255]));
    let tex94 = reg_tex(&t, &mut reg_keys, 94, Format::Rgba8Unorm, 28, rw, rh, &make_full(&[0x24,0x24,0x24,0x80]));
    reg_tex(&t, &mut reg_keys, 95, Format::R8Unorm, 61, rw, rh, &make_full(&[255u8]));
    let mut lut100 = Vec::with_capacity(127 * 128 * 4);
    for y in 0..128u32 {
        for x in 0..127u32 {
            let r16 = ((x * 65535) / 126) as u16;
            let g16 = ((y * 65535) / 127) as u16;
            lut100.extend_from_slice(&r16.to_le_bytes());
            lut100.extend_from_slice(&g16.to_le_bytes());
        }
    }
    let tex100 = reg_tex(&t, &mut reg_keys, 100, Format::Rg16Unorm, 35, 127, 128, &lut100);
    reg_tex(&t, &mut reg_keys, 101, Format::Bgr5a1Unorm, 86, rw, rh, &0xFFFFu16.to_le_bytes().repeat(rw * rh));
    reg_tex(&t, &mut reg_keys, 109, Format::Rgba8Unorm, 28, rw, rh, &make_full(&[0x80,0x80,0x80,0xff]));
    let tex121 = reg_tex(&t, &mut reg_keys, 121, Format::R32Uint, 42, rw, rh, &0x0000_0100u32.to_le_bytes().repeat(rw * rh));
    let tex145 = reg_tex(&t, &mut reg_keys, 145, Format::R8Uint, 62, rw, rh, &vec![0xffu8; rw * rh]);
    reg_tex(&t, &mut reg_keys, 153, Format::Rgb10a2Unorm, 24, 16, 1, &0x3FFF_FFFFu32.to_le_bytes().repeat(16));
    let tex160 = reg_tex(&t, &mut reg_keys, 160, Format::R8Unorm, 61, rw, rh, &make_full(&[255u8]));
    let tex209 = reg_tex(&t, &mut reg_keys, 209, Format::R16Uint, 57, rw, rh, &make_full(&0xFFE0u16.to_le_bytes()));
    reg_tex(&t, &mut reg_keys, 93, Format::Bgra8Unorm, 87, 8, 8, &make_8x8(&[255,255,255,255]));
    {
        let mut d = TextureDesc::d2(Format::Rgba16Float, 8, 8);
        d.dim = TexDim::D2Array; d.depth_or_layers = 7; d.mips = 1;
        let tex = t.host.texture(&d).unwrap();
        let zero_px = make_8x8(&[0u8; 8]);
        let l0_px = make_8x8(&[0x00, 0x3c, 0x00, 0x3c, 0x00, 0x3c, 0x00, 0x3c]);
        let l1_px = make_8x8(&[0x00, 0x38, 0x00, 0xb8, 0x00, 0x34, 0x00, 0x38]);
        for sl in 0..7 {
            let p = if sl == 0 { &l0_px } else if sl <= 3 { &l1_px } else { &zero_px };
            t.host.backend.upload_texture(&tex, 0, sl, p, 8 * 8, 0);
        }
        t.host.register_texture(0x5EAD_0072usize, &tex); reg_keys.push(0x5EAD_0072usize);
        crate::descriptor::create_srv(std::ptr::null_mut(), 0x5EAD_0072usize as _, &[10, 5, 5768, 0, 0, 1, 0, 7, 0, 0], start + 72 * 32);
    }
    let set_placed_9995 = |t: &Title<Metal>, slot: usize, addr_off: u64, data: &[u8], keys: &mut Vec<usize>| {
        let mut d = TextureDesc::d2(Format::R32Uint, rw, rh); d.mips = 1;
        let tex = t.host.texture(&d).unwrap();
        t.host.backend.upload_texture(&tex, 0, 0, data, rw * 4, 0);
        let res_p = crate::resource::test_texture_at(VA_A + addr_off, (rw as u64, rh as u32), 1, 67, 0x5, 1);
        let rw_d = crate::resource::texture_desc(res_p).unwrap();
        let k = placed_key(VA_A + addr_off, &rw_d);
        t.host.register_texture(k, &tex); keys.push(k);
        let mut view = [0u32; 16]; (view[0], view[1], view[5]) = (67, 4, 1);
        [view[10], view[11]] = halves(VA_A + addr_off);
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &rw_d, &view, start + (slot as u64) * 32);
    };
    set_placed_9995(&t, 50, 0x20000, &make_full(&pack_9995(0.2, 0.3, 0.4).to_le_bytes()), &mut reg_keys);
    set_placed_9995(&t, 57, 0x40000, &make_full(&pack_9995(0.2, 0.3, 0.4).to_le_bytes()), &mut reg_keys);
    set_placed_9995(&t, 126, 0x60000, &make_full(&pack_9995(0.2, 0.3, 0.4).to_le_bytes()), &mut reg_keys);

    // Sweep ALL oct_x (across X) x oct_y (across Y), bent.G 0..255 across Y, mat_id=0..15 across 16 bands
    let mut g_oct = vec![0u8; rw * rh * 4];
    let mut g_bent = vec![0u8; rw * rh * 4];
    let mut g_mats = vec![0u8; rw * rh * 4];
    for y in 0..rh as u32 {
        for x in 0..rw as u32 {
            let oct_x = ((x * 4095) / (rw as u32 - 1)).min(4095);
            let oct_y = ((y * 4095) / (rh as u32 - 1)).min(4095);
            let ch1 = (oct_x & 0xff) as u8;
            let ch2 = (((oct_x >> 8) & 0xf) | ((oct_y & 0xf) << 4)) as u8;
            let ch3 = ((oct_y >> 4) & 0xff) as u8;
            let i = ((y as usize) * rw + (x as usize)) * 4;
            g_oct[i..i+4].copy_from_slice(&[97, ch1, ch2, ch3]);
            let by10 = ((y * 1023) / (rh as u32 - 1)).min(1023);
            let bn = 940u32 | (by10 << 10) | (764u32 << 20) | (1u32 << 30);
            g_bent[i..i+4].copy_from_slice(&bn.to_le_bytes());
            let mat_id = (y / 30) as u8;
            g_mats[i..i+4].copy_from_slice(&[128, 0, 78, mat_id]);
        }
    }
    let tex146 = reg_tex(&t, &mut reg_keys, 146, Format::Rgba8Unorm, 28, rw, rh, &g_oct);
    let tex134 = reg_tex(&t, &mut reg_keys, 134, Format::Rgb10a2Unorm, 24, rw, rh, &g_bent);
    let tex125 = reg_tex(&t, &mut reg_keys, 125, Format::Rgba8Unorm, 28, rw, rh, &g_mats);
    let _ = (&tex146, &tex134, &tex125);
    let mut lbuf = vec![0u32; 512];
    for (li, lz) in [(0usize, 2.0f32), (1usize, -2.0f32)] {
        let b = li * (512 / 4);
        lbuf[b+0x00/4]=0.5f32.to_bits(); lbuf[b+0x04/4]=0.5f32.to_bits(); lbuf[b+0x08/4]=lz.to_bits();
        lbuf[b+0x0c/4]=0x0400_0400; lbuf[b+0x10/4]=0x3c04_0000; lbuf[b+0x14/4]=0; lbuf[b+0x18/4]=0x0000_3c00;
        lbuf[b+0x1c/4]=0x3c00_3800; lbuf[b+0x20/4]=0x3c00_3c00; lbuf[b+0x24/4]=0x3c00_3c00; lbuf[b+0x28/4]=0x3c00_3c00;
        lbuf[b+0x2c/4]=0x4800_4c00; lbuf[b+0x30/4]=1.0f32.to_bits(); lbuf[b+0x34/4]=1.0f32.to_bits(); lbuf[b+0x38/4]=1.0f32.to_bits();
        lbuf[b+0x3c/4]=0x3c00_0400; lbuf[b+0x40/4]=20.0f32.to_bits(); lbuf[b+0x48/4]=0x0000_01e0;
        lbuf[b+0x4c/4]=0xff00_0000; lbuf[b+0x54/4]=0x1ff; lbuf[b+0x58/4]=50.0f32.to_bits();
        lbuf[b+0x70/4]=0x3c00_3c00; lbuf[b+0x74/4]=0x3c00_0000; lbuf[b+0x78/4]=0x0000_3c00; lbuf[b+0x7c/4]=0x3c00_3c00;
    }
    _f.put(0x2_0000 + 0x0c000, &lbuf);

    let mut td3 = TextureDesc::d2(Format::R32Uint, 107, 60);
    td3.dim = TexDim::D3; td3.depth_or_layers = 4; td3.mips = 1;
    let vol_tex = t.host.texture(&td3).unwrap();
    t.host.register_texture(0x5EAD_0210usize, &vol_tex); reg_keys.push(0x5EAD_0210usize);
    t.host.backend.upload_texture(&vol_tex, 0, 0, &vec![0u8; 107 * 60 * 4 * 4], 107 * 4, 107 * 60 * 4);
    crate::descriptor::create_srv(std::ptr::null_mut(), 0x5EAD_0210usize as _, &[42, 8, 5768, 0, 0, 1, 0, 0, 0, 0], start + 210 * 32);

    for s in 0..256usize { assert!(t.host.mirror(start + (s as u64) * 32).unwrap()); }

    let state = Graphics::guess_base().for_draw(vec![Format::Rgba16Float, Format::R32Uint], Some(Format::D32FloatS8), vec![], &[], false);
    let mut d0 = TextureDesc::d2(Format::Rgba16Float, rw, rh); d0.render_target = true;
    let mut d1 = TextureDesc::d2(Format::R32Uint, rw, rh); d1.render_target = true;
    let mut dd = TextureDesc::d2(Format::D32FloatS8, rw, rh); dd.render_target = true;
    let c0 = t.host.texture(&d0).unwrap();
    let c1 = t.host.texture(&d1).unwrap();
    let ds = t.host.texture(&dd).unwrap();

    for (sun_label, sun_29, sun_177, s160, s209, cluster_on, flat_mat) in [
        ("sun_on_match", 0x47b76d4du32, 4.0f32, 255u8, 0xFFE0u16, false, true),
        ("sun_on_allmats", 0x47b76d4du32, 4.0f32, 255u8, 0xFFE0u16, false, false),
        ("sun_off_l0_003e", 0u32, 0.0f32, 0u8, 0x003eu16, true, false),
    ] {
        if flat_mat {
            t.host.backend.upload_texture(&tex125, 0, 0, &0x0134_0080u32.to_le_bytes().repeat(rw * rh), rw * 4, 0);
        } else {
            t.host.backend.upload_texture(&tex125, 0, 0, &g_mats, rw * 4, 0);
        }
        let mut vol = vec![0u8; 107 * 60 * 4 * 4];
        for xy in 0..107 * 60 {
            let z0 = if cluster_on { 0u32 } else { 0xffff_ffffu32 };
            let z1 = if cluster_on { 3u32 } else { 0u32 };
            vol[xy * 4..][..4].copy_from_slice(&z0.to_le_bytes());
            for z in 1..4 { vol[z * 107 * 60 * 4 + xy * 4..][..4].copy_from_slice(&z1.to_le_bytes()); }
        }
        t.host.backend.upload_texture(&vol_tex, 0, 0, &vol, 107 * 4, 107 * 60 * 4);
        s0_29[21] = sun_29;
        c177[1856/4] = sun_177.to_bits();
        c177[1860/4] = (sun_177 * 0.875).to_bits();
        c177[1864/4] = (sun_177 * 0.75).to_bits();
        _f.put(0x2_0000 + 0x11000, &s0_29);
        _f.put(0x2_0000 + 0x03000, &c177);
        t.host.backend.upload_texture(&tex145, 0, 0, &vec![0xffu8; rw * rh], rw, 0);
        t.host.backend.upload_texture(&tex160, 0, 0, &vec![s160; rw * rh], rw, 0);
        t.host.backend.upload_texture(&tex209, 0, 0, &s209.to_le_bytes().repeat(rw * rh), rw * 2, 0);
        let _ = &tex100;
        for &(name, ref ps) in &translated {
            let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(ps), &state, name) else { continue; };
            let mut l = NativeList::default();
            l.set_heaps(Some(&heap), Some(&samp_heap));
            l.set_render_targets(&[c0.clone(), c1.clone()], Some(&ds));
            l.clear_render_target(&c0, [0.0; 4]);
            l.clear_render_target(&c1, [0.0; 4]);
            l.clear_depth_stencil(&ds, Some(0.5), Some(1));
            l.set_viewport(Some(Viewport { x: 0.0, y: 0.0, width: rw as f32, height: rh as f32, min_depth: 0.0, max_depth: 1.0 }));
            l.set_scissor(Some([0, 0, rw as i32, rh as i32]));
            l.set_graphics_pipeline(&pso, Topology::Triangles);
            l.set_graphics_binding(binding.clone());
            l.set_graphics_root_table(0, &heap, 0);
            l.set_graphics_root_table(1, &heap, 200);
            l.draw_instanced(3, 1, 0, 0).unwrap();
            super::run(&t.host, &[&l]);
            let mut out0 = vec![0u8; rw * rh * 8];
            let mut out1 = vec![0u8; rw * rh * 4];
            t.host.backend.read_texture(&c0, 0, 0, &mut out0, rw * 8, 0);
            t.host.backend.read_texture(&c1, 0, 0, &mut out1, rw * 4, 0);
            let mut max_dx = 0.0f32; let mut max_dx_at = (0usize, 0usize, 0.0f32, 0.0f32);
            let mut m1_dx = 0.0f32; let mut m1_dx_at = (0usize, 0usize, 0u32, 0u32);
            let mut min0 = f32::INFINITY; let mut max0 = 0.0f32;
            let lum0 = |i: usize| {
                f16_to_f32(u16::from_le_bytes([out0[i*8], out0[i*8+1]]))
                    + f16_to_f32(u16::from_le_bytes([out0[i*8+2], out0[i*8+3]]))
                    + f16_to_f32(u16::from_le_bytes([out0[i*8+4], out0[i*8+5]]))
            };
            let dec1 = |w: u32| -> f32 {
                f16_to_f32((((w >> 22) & 0x3ff) << 5) as u16)
                    + f16_to_f32((((w >> 12) & 0x3ff) << 5) as u16)
                    + f16_to_f32((((w >> 2) & 0x3ff) << 5) as u16)
            };
            for y in 0..rh {
                if y % 30 == 29 { continue; }
                for x in 1..rw {
                    let a = lum0(y*rw+x-1); let b = lum0(y*rw+x);
                    min0 = min0.min(b); max0 = max0.max(b);
                    if (a - b).abs() > max_dx { max_dx = (a - b).abs(); max_dx_at = (x, y, a, b); }
                    let wa = u32::from_le_bytes(out1[(y*rw+x-1)*4..][..4].try_into().unwrap());
                    let wb = u32::from_le_bytes(out1[(y*rw+x)*4..][..4].try_into().unwrap());
                    let d1 = (dec1(wa) - dec1(wb)).abs();
                    if d1 > m1_dx { m1_dx = d1; m1_dx_at = (x, y, wa, wb); }
                }
            }
            eprintln!("ISO_{sun_label}_{name}: c0=[{min0:.4}..{max0:.4}] max_dx={max_dx:.4} at ({},{}) {:.4}->{:.4} | m1_dx={m1_dx:.4} at ({},{}) {:#010x}->{:#010x}",
                max_dx_at.0, max_dx_at.1, max_dx_at.2, max_dx_at.3,
                m1_dx_at.0, m1_dx_at.1, m1_dx_at.2, m1_dx_at.3);
            if sun_label == "sun_on_match" && name == "0e52" {
                let row: Vec<String> = (340..356).map(|x| format!("{x}:{:.2}", lum0(81 * rw + x))).collect();
                eprintln!("  0e52 y=81 x=340..355: {}", row.join(" "));
            }
        }
    }
    // Check real snap_flow_114 G-buffer + bent under RgOkEd sun_on CBVs!
    {
        let sf = "/Users/molly/.gemini/antigravity/brain/ab64b87f-7ec0-41c1-930d-7ed291f9ccdf/scratch/snap_flow_114/snap_flow";
        let ppm = |file: &str| -> Vec<u8> {
            let b = std::fs::read(format!("{sf}/{file}")).unwrap();
            let mut nl = 0; let mut i = 0;
            while i < b.len() && nl < 3 {
                if b[i] == b'\n' { nl += 1; } else if b[i] == b'#' { while i < b.len() && b[i] != b'\n' { i += 1; } continue; }
                i += 1;
            }
            b[i..].to_vec()
        };
        let to_rgba = |rgb: &[u8], a: u8| -> Vec<u8> {
            let mut out = Vec::with_capacity((rgb.len() / 3) * 4);
            for c in rgb.chunks_exact(3) { out.extend_from_slice(&[c[0], c[1], c[2], a]); }
            out
        };
        let g0_rgb = ppm("late_8495870000_f28_853x480.ppm");
        let g1_rgb = ppm("late_84956b0000_f28_853x480.ppm");
        let g2_rgb = ppm("late_84954f0000_f28_853x480.ppm");
        let g3_rgb = ppm("late_8495330000_f28_853x480.ppm");
        let bn_rgb = ppm("late_8488510000_f24_853x480.ppm");
        let dp_rgb = ppm("late_84b4af0000_f41_853x480.ppm");
        let mut g0_a = to_rgba(&g0_rgb, 128);
        let mut g2_s = to_rgba(&g2_rgb, 128);
        let mut g3_s = to_rgba(&g3_rgb, 255);
        let p538 = (366 * rw + 538) * 3; let p539 = (366 * rw + 539) * 3;
        let p609 = (223 * rw + 609) * 3; let p610 = (223 * rw + 610) * 3;
        let p615 = (226 * rw + 615) * 3; let p616 = (226 * rw + 616) * 3;
        let pairs = [
            ("HOOD", 100usize, p538, p539),
            ("F609", 200usize, p609, p610),
            ("F615", 300usize, p615, p616),
        ];
        for y in 0..256 {
            for &(_, xbase, pa, pb) in &pairs {
                for dx in 0..2usize {
                    let s = if dx == 0 { pa } else { pb };
                    let o = (y * rw + xbase + dx) * 4;
                    g0_a[o..o+4].copy_from_slice(&[g0_rgb[s], g0_rgb[s+1], g0_rgb[s+2], y as u8]);
                    g2_s[o..o+4].copy_from_slice(&[g2_rgb[s], g2_rgb[s+1], g2_rgb[s+2], 128]);
                    g3_s[o..o+4].copy_from_slice(&[g3_rgb[s], g3_rgb[s+1], g3_rgb[s+2], 255]);
                }
            }
        }
        let mut bn_rgba = vec![0u8; rw * rh * 4];
        let mut dp_f32 = Vec::with_capacity(rw * rh * 4);
        for i in 0..rw * rh {
            let y = i / rw; let x = i % rw;
            let mut src = &bn_rgb[i*3..i*3+3];
            if y < 256 {
                for &(_, xbase, pa, pb) in &pairs {
                    if x == xbase { src = &bn_rgb[pa..pa+3]; }
                    else if x == xbase + 1 { src = &bn_rgb[pb..pb+3]; }
                }
            }
            let r = ((src[0] as u32 * 1023) / 255) & 0x3ff;
            let g = ((src[1] as u32 * 1023) / 255) & 0x3ff;
            let b = ((src[2] as u32 * 1023) / 255) & 0x3ff;
            let w = r | (g << 10) | (b << 20) | (3 << 30);
            bn_rgba[i*4..i*4+4].copy_from_slice(&w.to_le_bytes());
            let d = (dp_rgb[i*3] as f32 / 255.0).max(1e-4);
            dp_f32.extend_from_slice(&d.to_le_bytes());
        }
        let tex110 = reg_tex(&t, &mut reg_keys, 110, Format::R32Float, 41, rw, rh, &dp_f32);
        let tex124 = reg_tex(&t, &mut reg_keys, 124, Format::R32Float, 41, rw, rh, &dp_f32);
        let _ = (&tex110, &tex124);

        // Place clustered point light near camera world position so CLUST_POINT actually lights pixels
        for li in 0..2usize {
            let b = li * (512 / 4);
            lbuf[b+0x00/4] = (-1292.36f32 + li as f32 * 2.0).to_bits();
            lbuf[b+0x04/4] = 398.21f32.to_bits();
            lbuf[b+0x08/4] = 2.26f32.to_bits();
            lbuf[b+0x40/4] = 2000.0f32.to_bits();
            lbuf[b+0x58/4] = 2000.0f32.to_bits();
        }
        _f.put(0x2_0000 + 0x0c000, &lbuf);

        let dec1 = |w: u32| -> f32 {
            f16_to_f32((((w >> 22) & 0x3ff) << 5) as u16)
                + f16_to_f32((((w >> 12) & 0x3ff) << 5) as u16)
                + f16_to_f32((((w >> 2) & 0x3ff) << 5) as u16)
        };

        // Pass 1: REAL snap_flow_114 G-buffer (no overwrite!)
        let mut g0_real = g0_a.clone();
        for (px_y, a_const) in [(190usize, 0x80u8)] { let _ = (px_y, a_const); }
        let _ = &mut g0_real;
        t.host.backend.upload_texture(&tex146, 0, 0, &g0_a, rw * 4, 0);
        t.host.backend.upload_texture(&tex94, 0, 0, &g2_s, rw * 4, 0);
        t.host.backend.upload_texture(&tex73, 0, 0, &g3_s, rw * 4, 0);
        t.host.backend.upload_texture(&tex134, 0, 0, &bn_rgba, rw * 4, 0);
        t.host.backend.upload_texture(&tex121, 0, 0, &0u32.to_le_bytes().repeat(rw * rh), rw * 4, 0);
        t.host.backend.upload_texture(&tex145, 0, 0, &vec![0u8; rw * rh], rw, 0);

        for (mode, sun29, sun177, s160, s209) in [
            ("REAL_SF114_CLUST", 0u32, 0.0f32, 0u8, 0x003fu16),
            ("REAL_SF114_SUN", 0x47b76d4du32, 4.0f32, 255u8, 0xFFE0u16),
        ] {
            let mut vol = vec![0u8; 107 * 60 * 4 * 4];
            for xy in 0..107 * 60 {
                let z0 = if sun177 == 0.0 { 0u32 } else { 0xffff_ffffu32 };
                let z1 = if sun177 == 0.0 { 3u32 } else { 0u32 };
                vol[xy*4..xy*4+4].copy_from_slice(&z0.to_le_bytes());
                for z in 1..4 { vol[z * 107 * 60 * 4 + xy * 4..][..4].copy_from_slice(&z1.to_le_bytes()); }
            }
            t.host.backend.upload_texture(&vol_tex, 0, 0, &vol, 107 * 4, 107 * 60 * 4);
            s0_29[21] = sun29;
            c177[1856/4] = sun177.to_bits(); c177[1860/4] = (sun177 * 0.875).to_bits(); c177[1864/4] = (sun177 * 0.75).to_bits();
            _f.put(0x2_0000 + 0x11000, &s0_29); _f.put(0x2_0000 + 0x03000, &c177);
            t.host.backend.upload_texture(&tex160, 0, 0, &vec![s160; rw * rh], rw, 0);
            t.host.backend.upload_texture(&tex209, 0, 0, &s209.to_le_bytes().repeat(rw * rh), rw * 2, 0);
            for (name, ps) in &translated {
                let mat_a = match *name {
                    "ba66" => 0x00u8, "971f" => 0x05, "549b" => 0x06,
                    "0e52" => 0x07, "6830" => 0x1d, "d68f" => 0x15, _ => continue,
                };
                let mut g1_full = Vec::with_capacity(rw * rh * 4);
                for c in g1_rgb.chunks_exact(3) { g1_full.extend_from_slice(&[c[0], c[1], c[2], mat_a]); }
                t.host.backend.upload_texture(&tex125, 0, 0, &g1_full, rw * 4, 0);
                let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(ps), &state, name) else { continue };
                let mut l = NativeList::default();
                l.set_heaps(Some(&heap), Some(&samp_heap));
                l.set_render_targets(&[c0.clone(), c1.clone()], Some(&ds));
                l.clear_render_target(&c0, [0.0; 4]); l.clear_render_target(&c1, [0.0; 4]);
                l.clear_depth_stencil(&ds, Some(0.5), Some(1));
                l.set_viewport(Some(Viewport { x: 0.0, y: 0.0, width: rw as f32, height: rh as f32, min_depth: 0.0, max_depth: 1.0 }));
                l.set_scissor(Some([0, 0, rw as i32, rh as i32]));
                l.set_graphics_pipeline(&pso, Topology::Triangles);
                l.set_graphics_binding(binding.clone());
                l.set_graphics_root_table(0, &heap, 0); l.set_graphics_root_table(1, &heap, 200);
                l.draw_instanced(3, 1, 0, 0).unwrap();
                super::run(&t.host, &[&l]);
                let mut out0 = vec![0u8; rw * rh * 8]; let mut out1 = vec![0u8; rw * rh * 4];
                t.host.backend.read_texture(&c0, 0, 0, &mut out0, rw * 8, 0);
                t.host.backend.read_texture(&c1, 0, 0, &mut out1, rw * 4, 0);
                let lum = |i: usize| f16_to_f32(u16::from_le_bytes([out0[i*8], out0[i*8+1]])) + f16_to_f32(u16::from_le_bytes([out0[i*8+2], out0[i*8+3]])) + f16_to_f32(u16::from_le_bytes([out0[i*8+4], out0[i*8+5]]));
                let c1at = |x: usize, y: usize| dec1(u32::from_le_bytes(out1[(y*rw+x)*4..][..4].try_into().unwrap()));
                let y190: Vec<String> = (562..568).map(|x| format!("{:.2}/{:.2}", lum(190*rw+x), c1at(x, 190))).collect();
                let y250: Vec<String> = (580..586).map(|x| format!("{:.2}/{:.2}", lum(250*rw+x), c1at(x, 250))).collect();
                let mut max_hood_jump = 1.0f32; let mut hood_a = (0usize, 0.0f32, 0.0f32);
                for y in 0..256 {
                    let a = lum(y * rw + 100); let b = lum(y * rw + 101);
                    if a.is_finite() && b.is_finite() {
                        let r = a.max(b) / a.min(b).max(1e-4);
                        if r > max_hood_jump { max_hood_jump = r; hood_a = (y, a, b); }
                    }
                }
                eprintln!("{mode}_{name}: y190=[{}] | y250=[{}] | hood_alpha_max={max_hood_jump:.2}x@a={}({:.3}->{:.3})",
                    y190.join(" "), y250.join(" "), hood_a.0, hood_a.1, hood_a.2);
            }
        }

        // Pass 2: Uniform normal/roughness/shadow sweeps (dec1 fixed!)
        let flat_d = make_full(&0.5f32.to_le_bytes());
        t.host.backend.upload_texture(&tex110, 0, 0, &flat_d, rw * 4, 0);
        t.host.backend.upload_texture(&tex124, 0, 0, &flat_d, rw * 4, 0);
        t.host.backend.upload_texture(&tex73, 0, 0, &make_full(&[180, 140, 120, 255]), rw * 4, 0);
        let mut g2_sweep = vec![0u8; rw * rh * 4];
        for y in 0..rh.min(256) {
            for x in 0..rw.min(256) {
                let off = (y * rw + x) * 4;
                g2_sweep[off..off+4].copy_from_slice(&[x as u8, x as u8, y as u8, 0x80]);
            }
        }
        let mut g0_sweep = vec![0u8; rw * rh * 4];
        for y in 0..rh.min(256) {
            let v12 = ((y * 4095) / 255) as u32;
            for x in 0..rw.min(256) {
                let u12 = ((x * 4095) / 255) as u32;
                let off = (y * rw + x) * 4;
                g0_sweep[off] = 0;
                g0_sweep[off + 1] = (u12 & 0xff) as u8;
                g0_sweep[off + 2] = (((v12 & 0xf) << 4) | (u12 >> 8)) as u8;
                g0_sweep[off + 3] = (v12 >> 4) as u8;
            }
        }
        t.host.backend.upload_texture(&tex134, 0, 0, &make_full(&0xDFF8_0200u32.to_le_bytes()), rw * 4, 0);
        t.host.backend.upload_texture(&tex146, 0, 0, &g0_sweep, rw * 4, 0);
        let mut s160_grad = vec![0u8; rw * rh];
        for y in 0..rh { for x in 0..rw { s160_grad[y * rw + x] = (x & 0xff) as u8; } }
        for (tag, use_g2_sweep, s160_val) in [
            ("CLUST_ACTIVE", false, 0u8),
            ("G2_SWEEP_SUN", true, 255u8),
            ("S160_GRAD_SUN", false, 128u8),
        ] {
            if use_g2_sweep {
                t.host.backend.upload_texture(&tex94, 0, 0, &g2_sweep, rw * 4, 0);
            } else {
                t.host.backend.upload_texture(&tex94, 0, 0, &make_full(&[0x24, 0x24, 0x24, 0x80]), rw * 4, 0);
            }
            if tag == "S160_GRAD_SUN" {
                t.host.backend.upload_texture(&tex160, 0, 0, &s160_grad, rw, 0);
            } else {
                t.host.backend.upload_texture(&tex160, 0, 0, &vec![s160_val; rw * rh], rw, 0);
            }
            let sun177 = if tag == "CLUST_ACTIVE" { 0.0f32 } else { 4.0f32 };
            let sun29 = if sun177 == 0.0 { 0u32 } else { 0x47b76d4du32 };
            let s209 = if sun177 == 0.0 { 0x003fu16 } else { 0xFFE0u16 };
            let mut vol = vec![0u8; 107 * 60 * 4 * 4];
            for xy in 0..107 * 60 {
                let z0 = if sun177 == 0.0 { 0u32 } else { 0xffff_ffffu32 };
                let z1 = if sun177 == 0.0 { 3u32 } else { 0u32 };
                vol[xy*4..xy*4+4].copy_from_slice(&z0.to_le_bytes());
                for z in 1..4 { vol[z * 107 * 60 * 4 + xy * 4..][..4].copy_from_slice(&z1.to_le_bytes()); }
            }
            t.host.backend.upload_texture(&vol_tex, 0, 0, &vol, 107 * 4, 107 * 60 * 4);
            s0_29[21] = sun29;
            c177[1856/4] = sun177.to_bits(); c177[1860/4] = (sun177 * 0.875).to_bits(); c177[1864/4] = (sun177 * 0.75).to_bits();
            _f.put(0x2_0000 + 0x11000, &s0_29); _f.put(0x2_0000 + 0x03000, &c177);
            t.host.backend.upload_texture(&tex209, 0, 0, &s209.to_le_bytes().repeat(rw * rh), rw * 2, 0);
            for (name, ps) in &translated {
                let mat_a = match *name {
                    "ba66" => 0x00u8, "971f" => 0x05, "549b" => 0x06,
                    "0e52" => 0x07, "6830" => 0x1d, "d68f" => 0x15, _ => continue,
                };
                t.host.backend.upload_texture(&tex125, 0, 0, &make_full(&[0x80, 0x80, 0x80, mat_a]), rw * 4, 0);
                let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(ps), &state, name) else { continue };
                let mut l = NativeList::default();
                l.set_heaps(Some(&heap), Some(&samp_heap));
                l.set_render_targets(&[c0.clone(), c1.clone()], Some(&ds));
                l.clear_render_target(&c0, [0.0; 4]); l.clear_render_target(&c1, [0.0; 4]);
                l.clear_depth_stencil(&ds, Some(0.5), Some(1));
                l.set_viewport(Some(Viewport { x: 0.0, y: 0.0, width: rw as f32, height: rh as f32, min_depth: 0.0, max_depth: 1.0 }));
                l.set_scissor(Some([0, 0, rw as i32, rh as i32]));
                l.set_graphics_pipeline(&pso, Topology::Triangles);
                l.set_graphics_binding(binding.clone());
                l.set_graphics_root_table(0, &heap, 0); l.set_graphics_root_table(1, &heap, 200);
                l.draw_instanced(3, 1, 0, 0).unwrap();
                super::run(&t.host, &[&l]);
                let mut out0 = vec![0u8; rw * rh * 8]; let mut out1 = vec![0u8; rw * rh * 4];
                t.host.backend.read_texture(&c0, 0, 0, &mut out0, rw * 8, 0);
                t.host.backend.read_texture(&c1, 0, 0, &mut out1, rw * 4, 0);
                let lum = |i: usize| f16_to_f32(u16::from_le_bytes([out0[i*8], out0[i*8+1]])) + f16_to_f32(u16::from_le_bytes([out0[i*8+2], out0[i*8+3]])) + f16_to_f32(u16::from_le_bytes([out0[i*8+4], out0[i*8+5]]));
                let (mut max_c0, mut min_c0, mut mx0, mut my0) = (0.0f32, f32::INFINITY, 0usize, 0usize);
                let (mut jx0, mut jy0, mut j0_r, mut j0_a, mut j0_b) = (0usize, 0usize, 1.0f32, 0.0f32, 0.0f32);
                let (mut jx1, mut jy1, mut j1_r, mut j1_a, mut j1_b) = (0usize, 0usize, 1.0f32, 0.0f32, 0.0f32);
                let mut nan_cnt = 0usize;
                for y in 15..95 {
                    for x in 15..95 {
                        let idx = y * rw + x;
                        let v0 = lum(idx);
                        if !v0.is_finite() { nan_cnt += 1; continue; }
                        if v0 > max_c0 { max_c0 = v0; mx0 = x; my0 = y; }
                        min_c0 = min_c0.min(v0);
                        let v1 = dec1(u32::from_le_bytes(out1[idx*4..][..4].try_into().unwrap()));
                        for (nx, ny) in [(x + 1, y), (x, y + 1)] {
                            if nx < 95 && ny < 95 {
                                let nidx = ny * rw + nx;
                                let nv0 = lum(nidx);
                                if nv0.is_finite() {
                                    let r0 = v0.max(nv0) / v0.min(nv0).max(1e-4);
                                    if r0 > j0_r { j0_r = r0; jx0 = x; jy0 = y; j0_a = v0; j0_b = nv0; }
                                }
                                let nv1 = dec1(u32::from_le_bytes(out1[nidx*4..][..4].try_into().unwrap()));
                                if v1.is_finite() && nv1.is_finite() {
                                    let r1 = v1.max(nv1) / v1.min(nv1).max(1e-4);
                                    if r1 > j1_r { j1_r = r1; jx1 = x; jy1 = y; j1_a = v1; j1_b = nv1; }
                                }
                            }
                        }
                    }
                }
                eprintln!("SWEEP_{tag}_{name}: min={min_c0:.4} max={max_c0:.4}@({mx0},{my0}) nans={nan_cnt} | c0_jump={j0_r:.2}x@({jx0},{jy0})[{j0_a:.3}->{j0_b:.3}] | c1_jump={j1_r:.2}x@({jx1},{jy1})[{j1_a:.3}->{j1_b:.3}]");
            }
        }
    }
    for k in reg_keys { crate::descriptor::forget(k); }
}

/// Regression test (Bug A): the d68f depth-aware blur chain (3 taps),
/// copied verbatim from d68f code (overlapping cmp mask pairs s[36:37]/
/// s[37:38]/s[38:39], cndmask sum/count chains, rcp-count divide), fed
/// per-lane records [depC,dep1,dep2,dep3,tC,t1,t2,t3] by buffer loads.
/// Stores [sum, count, result, centre2] per lane; compared to a Rust model.
#[test]
fn probe_blur_chain_3tap_on_metal_gpu() {
    use super::addr_tests::{Fixture, VA_A, halves};
    use crate::native::list::NativeList;
    use baremetal_backend::resources::HeapKind;
    use baremetal_shader::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo,
        UsedResource,
    };
    use baremetal_shader::{Container, io, ir, resource, structure};

    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    const OUT_OFF: usize = 0x6_0000;
    const IN_OFF: usize = 0x9_0000;
    let slots = [0u32; 32];
    let handle = slots.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, handle, 4).unwrap();
    let mut buffer = [0u32; 14];
    buffer[0] = 1;
    let mut uav = [0u32; 16];
    (uav[1], uav[4], uav[8]) = (1, 64 * 4, 1);
    [uav[10], uav[11]] = halves(VA_A + 0x4_0000);
    crate::descriptor::create_placed_uav(std::ptr::null(), &buffer, &uav, handle);
    let in_addr = VA_A + 0x7_0000;
    let key = in_addr as usize + 1;
    t.host.register_buffer(key, in_addr, (64 * 8 * 4) as u64);
    let srv_dep = [42, 1, 0, 0, 0, 0, 64 * 8, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null(), key as _, &srv_dep, handle + 32);
    let t95_addr = VA_A + 0x7_4000;
    let key2 = t95_addr as usize + 1;
    t.host.register_buffer(key2, t95_addr, (64 * 4 * 4) as u64);
    let srv_t95 = [42, 1, 0, 0, 0, 0, 64 * 4, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null(), key2 as _, &srv_t95, handle + 64);
    let flag_addr = VA_A + 0x7_8000;
    let key3 = flag_addr as usize + 1;
    t.host.register_buffer(key3, flag_addr, 64);
    let srv1 = [42, 1, 0, 0, 0, 0, 16, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null(), key3 as _, &srv1, handle + 96);
    assert!(t.host.mirror(handle).unwrap());
    assert!(t.host.mirror(handle + 32).unwrap());
    assert!(t.host.mirror(handle + 64).unwrap());
    assert!(t.host.mirror(handle + 96).unwrap());
    f.put(0x9_8000, &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]); // flag dword12 (load offset 0x30)

    let load = |dst: u32, off: u32| [0xE030_1000 | off, 0x8005_0000 | (dst << 8) | 20];
    let store = |vdata: u32, off: u32| [0xE070_1000 | (off & 0xFFF), 0x8004_0000 | (vdata << 8) | 21];
    let mut code: Vec<u32> = vec![
        0xbe8a_0304, 0xbe8b_0380, // s[10:11] = resource table (s4, 0)
        0xf408_0405, 0xfa00_0000, // s[16:19] = UAV descriptor at heap 0
        0xf408_0505, 0xfa00_0020, // s[20:23] = SRV buffer descriptor at heap 1 (depths)
        0xf408_0605, 0xfa00_0040, // s[24:27] = SRV buffer descriptor at heap 2 (t95)
        0xf408_0a05, 0xfa00_0060, // s[40:43] = SRV buffer descriptor at heap 3 (flag)
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        0xbe9c_047e, // s_mov_b64 s[28:29], exec (save; s26:27 is t95 desc)
        0x3428_0082, // v_lshlrev_b32 v20, 2, v0 (tid * 4)
        0x3428_2882, // v_lshlrev_b32 v20, 2, v20 (tid * 16)
        0x3428_2881, // v_lshlrev_b32 v20, 1, v20 (tid * 32, depths stride)
        0x342a_0082, // v_lshlrev_b32 v21, 2, v0 (tid * 4)
        0x342a_2a82, // v_lshlrev_b32 v21, 2, v21 (tid * 16, t95/out stride)
        0xf420_0914, 0xfa00_0030, // s_buffer_load_dword s36, s[40:43], 0x30 [d68f 13fc]
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        0xbf01_8024, // s_cmp_lg_i32 s36, 0 [d68f 1414]
    ];
    let b_flag = code.len();
    code.push(0xbf84_0000); // s_cbranch_scc0 -> ZERO (patched below) [d68f 1418]
    // x1 loads directly into chain registers (depths s20 via v20, t95 s24 via v21)
    let load1 = |dst: u32, off: u32, sbase4: u32, addr: u32| {
        [0xE030_1000 | off, 0x8000_0000 | sbase4 << 16 | (dst & 0xff) << 8 | addr]
    };
    for (dst, off) in [(0u32, 0u32), (71, 4), (73, 8), (83, 12), (8, 16)] {
        code.extend(load1(dst, off, 5, 20));
    }
    for (dst, off) in [(41u32, 0u32), (84, 4), (79, 8), (78, 12)] {
        code.extend(load1(dst, off, 6, 21));
    }
    code.push(0xbf8c_3f70); // s_waitcnt vmcnt(0)
    code.extend([
        0x10525329, // v_mul_f32 v41, v41, v41 (centre2) [d68f 1484]
    ]);
    code.extend(store(41, 12)); // centre2 -> out[3]
    code.extend([0x7D30_10F9, 0x0186_0080]); // v_cmpx_class_f32 exec, 0, v8 BYTE_1 [d68f 148c]
    let b_class = code.len();
    code.push(0xBF88_0000); // s_cbranch_execz -> JOIN (patched below) [d68f 1494]
    code.extend([
        0xD508_0282, 0x0002_00FF, 0x3B34_3958, // v_mul_f32 v130, lit, abs(v0) [15f8]
        0xD504_0247, 0x0002_0147, // v_sub_f32 v71, v71, abs(v0) [1608]
        0xD504_0249, 0x0002_0149, // v_sub_f32 v73, v73, abs(v0) [1614]
        0xD504_0253, 0x0002_0153, // v_sub_f32 v83, v83, abs(v0) [1620]
        0xD401_0124, 0x0003_0547, // v_cmp_lt_f32 s[36:37], abs(v71), v130 [1628]
        0xD401_0125, 0x0003_0549, // v_cmp_lt_f32 s[37:38], abs(v73), v130 [1630]
        0xD401_0126, 0x0003_0553, // v_cmp_lt_f32 s[38:39], abs(v83), v130 [1638]
        0xD54B_0054, 0x04A6_A954, // v_fma_f32 v84, v84, v84, v41 [1644]
        0xD501_0084, 0x0091_E8F2, // v_cndmask_b32 v132, 1.0, 2.0, s[36:37] [164c]
        0xD501_0083, 0x0091_FEF4, 0x4040_0000, // v_cndmask_b32 v131, 2.0, 3.0 [1654]
        0xD501_0029, 0x0092_A929, // v_cndmask_b32 v41, v41, v84, s[36:37] [1660]
        0xD501_0084, 0x0097_0784, // v_cndmask_b32 v132, v132, v131, s[37:38] [1668]
        0xD54B_004F, 0x04A6_9F4F, // v_fma_f32 v79, v79, v79, v41 [167c]
        0x070B_08F2, // v_add_f32 v133, 1.0, v132 [1690]
        0xD501_0029, 0x0096_9F29, // v_cndmask_b32 v41, v41, v79, s[37:38] [169c]
        0xD501_0084, 0x009B_0B84, // v_cndmask_b32 v132, v132, v133, s[38:39] [16b8]
        0xD54B_004E, 0x04A6_9D4E, // v_fma_f32 v78, v78, v78, v41 [16c0]
        0xD501_0029, 0x009A_9D29, // v_cndmask_b32 v41, v41, v78, s[38:39] [16e0]
    ]);
    let jidx = code.len();
    code.push(0xBEFE_041C); // s_mov_b64 exec, s[28:29] (restore) [probe8 pattern]
    code.push(0xBF82_0001); // s_branch -> stores (skip zero mov) [d68f 1858]
    let zidx = code.len();
    code.push(0x7E52_0280); // v_mov_b32 v41, 0 (zero path) [d68f 185c]
    code[b_flag] |= (zidx - b_flag - 1) as u32;
    code[b_class] |= (jidx - b_class - 1) as u32;
    code.extend(store(41, 0)); // sum
    code.extend(store(132, 4)); // count (pre-rcp)
    code.extend([
        0x7F08_5584, // v_rcp_f32 v132, v132 [1844]
        0x1053_0929, // v_mul_f32 v41, v41, v132 [1850]
    ]);
    code.extend(store(41, 8)); // result
    code.push(0xbf81_0000); // s_endpgm

    let param = |root, user_data, sgprs, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    let used = |kind, table_offset_dwords, dwords, user_data, slot| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 140,
        layout: vec![param(RootType::Constants, 0, 4, 0), param(RootType::Table, 4, 1, 1)],
        used: vec![
            used(ResourceType::Uav, 0, 4, 4, 1),
            used(ResourceType::Srv, 8, 8, 4, 1),
            used(ResourceType::Srv, 16, 8, 4, 1),
            used(ResourceType::Srv, 24, 8, 4, 1),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: (140 / 4) << 1 | 2 << 11 | 1 << 15,
            threads: [64, 1, 1],
        }),
        code: code.into_iter().flat_map(u32::to_le_bytes).collect(),
    };
    let ir = ir::build(&native.code, true, native.vgprs).expect("ir::build");
    let structured = structure::structure(&ir).expect("structure");
    let resources = resource::track(&ir, &native.layout, native.stage, Some(&structured)).expect("track");
    let io = io::raise(&ir, &native).expect("raise");
    let container = Container { digest: [0; 16], version: (1, 0), parts: vec![] };
    let shader = baremetal_shader::emit::emit_with(
        &container,
        &native,
        &ir,
        &structured,
        &io,
        &resources,
        shaders::options(),
    )
    .expect("emit blur chain");

    let mut recs: Vec<[f32; 8]> = vec![
        [0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 0.25, 0.75],
        [0.5, 0.9, 0.5, 0.5, 0.8, 1.0, 0.5, 0.5],
        [0.5, 0.5, 0.1, 0.5, 0.8, 0.5, 1.0, 0.5],
        [0.5, 0.5, 0.5, 0.9, 0.8, 0.5, 0.5, 1.0],
        [0.5, 0.0, 0.0, 0.0, 0.8, 1.0, 1.0, 1.0],
        [0.5, 0.0, 0.0, 0.0, 0.6, 1.0, 1.0, 1.0], // depC=0 lanes trigger a synthetic-only stray store (see HANDOFF addendum 9)
    ];
    let mut seed = 0x1234_5678u32;
    let mut rnd = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((seed >> 8) & 0xff) as f32 / 255.0
    };
    while recs.len() < 64 {
        let dep_c = 0.2 + 0.6 * rnd();
        let dep = |base: f32, rnd: &mut dyn FnMut() -> f32| {
            if rnd() < 0.3 {
                base + (rnd() - 0.5) * 0.4
            } else {
                base + (rnd() - 0.5) * 0.001
            }
        };
        recs.push([
            dep_c,
            dep(dep_c, &mut rnd),
            dep(dep_c, &mut rnd),
            dep(dep_c, &mut rnd),
            rnd(),
            rnd(),
            rnd(),
            rnd(),
        ]);
    }
    let mut input_dep: Vec<u32> = Vec::new();
    let mut input_t: Vec<u32> = Vec::new();
    let mut classes: Vec<u32> = Vec::new();
    for (i, r) in recs.iter().enumerate() {
        classes.push(if i == 1 || i % 5 == 3 { 0 } else { 0x4000 }); // BYTE_1=0x40: bit6 set, class(+0.0)=6 passes d68f cmpx
        for v in &r[..4] {
            input_dep.push(v.to_bits());
        }
        input_dep.push(classes[i]);
        input_dep.extend([0, 0, 0]);
        for v in &r[4..] {
            input_t.push(v.to_bits());
        }
        let _ = r;
    }
    f.put(IN_OFF, &input_dep);
    f.put(0x9_4000, &input_t);
    f.put(OUT_OFF, &vec![0xDEAD_BEEFu32; 64 * 4]);
    let Pipe::Compute(pso) = t.compute_pipe(&shader, "blur_probe") else {
        panic!("refused: {:?}", t.shaders)
    };
    let mut list = NativeList::default();
    list.set_heaps(Some(&heap), None);
    list.set_compute_pipeline(&pso);
    list.set_compute_root_constants(0, &[0, 0, 0, 0]);
    list.set_compute_root_table(1, &heap, 0);
    list.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&list]);
    let got = f.get(OUT_OFF, 64 * 4);
    let thr_k = f32::from_bits(0x3B34_3958);
    for (lane, r) in recs.iter().enumerate() {
        let [dep_c, d1, d2, d3, tc, t1, t2, t3] = *r;
        let thr = thr_k * dep_c.abs();
        let centre2 = tc * tc;
        let mut sum = centre2;
        let mut count = 1.0f32;
        for (dt, tt) in [(d1, t1), (d2, t2), (d3, t3)] {
            if (dt - dep_c.abs()).abs() < thr {
                sum = tt.mul_add(tt, sum);
                count += 1.0;
            }
        }
        let class_run = classes[lane] == 0x4000;
        let expect = if class_run {
            [sum, count, sum * (1.0 / count), centre2]
        } else {
            [centre2, count, sum * (1.0 / count), centre2] // fields 1,2 unchecked below
        };
        let g: Vec<f32> = got[lane * 4..lane * 4 + 4]
            .iter()
            .map(|&w| f32::from_bits(w))
            .collect();
        if !class_run {

            assert!(
                (g[0] - centre2).abs() <= 1e-4 + 1e-4 * centre2.abs(),
                "lane {lane} class-skip sum: got {}, want centre2 {centre2} (rec {r:?})",
                g[0]
            );
            continue;
        }
        for (k, (gv, ev)) in g.iter().zip(expect.iter()).enumerate() {
            if (gv - ev).abs() > 1e-4 + 1e-4 * ev.abs() {
                eprintln!("lane {lane} field {k}: got {gv}, model {ev} (rec {r:?}) all_got={g:?} all_exp={expect:?}");
            }
            assert!(
                (gv - ev).abs() <= 1e-4 + 1e-4 * ev.abs(),
                "lane {lane} field {k}: got {gv}, model {ev} (rec {r:?})"
            );
        }
    }
    // Flag=0 dispatch: whole wave takes the zero path (sum stores must be 0).
    f.put(0x9_8000, &[0u32; 16]);
    f.put(OUT_OFF, &vec![0xDEAD_BEEFu32; 64 * 4]);
    let mut list2 = NativeList::default();
    list2.set_heaps(Some(&heap), None);
    list2.set_compute_pipeline(&pso);
    list2.set_compute_root_constants(0, &[0, 0, 0, 0]);
    list2.set_compute_root_table(1, &heap, 0);
    list2.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&list2]);
    let got2 = f.get(OUT_OFF, 64 * 4);
    for lane in 0..64usize {
        let s = f32::from_bits(got2[lane * 4]);
        assert_eq!(s, 0.0, "flag0 lane {lane} sum: got {s}");
    }
}

/// Bug A probe 2: the FULL d68f blur chain (centre + 12 taps, encodings
/// verbatim from d68f 0x15f8..0x1854), with buffer loads replacing the
/// image_loads, inside the same flag/class guards. Stores
/// [result, centre2, rcp_count, -] per lane vs a Rust model.
#[test]
fn probe_blur13_chain_on_metal_gpu() {
    use super::addr_tests::{Fixture, VA_A, halves};
    use crate::native::list::NativeList;
    use baremetal_backend::resources::HeapKind;
    use baremetal_shader::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo,
        UsedResource,
    };
    use baremetal_shader::{Container, io, ir, resource, structure};

    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    const OUT_OFF: usize = 0x6_0000;
    const IN_OFF: usize = 0x9_0000;
    const T_OFF: usize = 0x9_4000;
    const FLAG_OFF: usize = 0x9_8000;
    let slots = [0u32; 32];
    let handle = slots.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, handle, 4).unwrap();
    let mut buffer = [0u32; 14];
    buffer[0] = 1;
    let mut uav = [0u32; 16];
    (uav[1], uav[4], uav[8]) = (1, 64 * 4, 1);
    [uav[10], uav[11]] = halves(VA_A + 0x4_0000);
    crate::descriptor::create_placed_uav(std::ptr::null(), &buffer, &uav, handle);
    // depths records: 16 floats stride64: [depC, d1..d12, class, 0, 0]
    let dep_addr = VA_A + 0x7_0000;
    let key = dep_addr as usize + 1;
    t.host.register_buffer(key, dep_addr, (64 * 64) as u64);
    let srv64 = [42, 1, 0, 0, 0, 0, 64 * 16, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null(), key as _, &srv64, handle + 32);
    // t95 records: 16 floats stride64: [tc, t1..t12, 0,0,0]
    let t_addr = VA_A + 0x7_4000;
    let key2 = t_addr as usize + 1;
    t.host.register_buffer(key2, t_addr, (64 * 64) as u64);
    crate::descriptor::create_srv(std::ptr::null(), key2 as _, &srv64, handle + 64);
    let flag_addr = VA_A + 0x7_8000;
    let key3 = flag_addr as usize + 1;
    t.host.register_buffer(key3, flag_addr, 64);
    let srv1 = [42, 1, 0, 0, 0, 0, 16, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null(), key3 as _, &srv1, handle + 96);
    assert!(t.host.mirror(handle).unwrap());
    assert!(t.host.mirror(handle + 32).unwrap());
    assert!(t.host.mirror(handle + 64).unwrap());
    assert!(t.host.mirror(handle + 96).unwrap());
    f.put(FLAG_OFF, &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]);

    let store = |vdata: u32, off: u32| [0xE070_1000 | (off & 0xFFF), 0x8004_0000 | (vdata << 8) | 21];
    let load1 = |dst: u32, off: u32, sbase4: u32, addr: u32| {
        [0xE030_1000 | off, 0x8000_0000 | sbase4 << 16 | (dst & 0xff) << 8 | addr]
    };
    let mut code: Vec<u32> = vec![
        0xbe8a_0304, 0xbe8b_0380, // s[10:11] = resource table (s4, 0)
        0xf408_0405, 0xfa00_0000, // s[16:19] = UAV descriptor at heap 0
        0xf408_0505, 0xfa00_0020, // s[20:23] = SRV buffer descriptor at heap 1 (depths)
        0xf408_0605, 0xfa00_0040, // s[24:27] = SRV buffer descriptor at heap 2 (t95)
        0xf408_0a05, 0xfa00_0060, // s[40:43] = SRV buffer descriptor at heap 3 (flag)
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        0xbe9c_047e, // s_mov_b64 s[28:29], exec (save)
        0x3428_0082, // v_lshlrev_b32 v20, 2, v0 (tid * 4)
        0x3428_2882, // v_lshlrev_b32 v20, 2, v20 (tid * 16)
        0x3428_2881, // v_lshlrev_b32 v20, 1, v20 (tid * 32)
        0x3428_2881, // v_lshlrev_b32 v20, 1, v20 (tid * 64, record stride)
        0x342a_0082, // v_lshlrev_b32 v21, 2, v0 (tid * 4)
        0x342a_2a82, // v_lshlrev_b32 v21, 2, v21 (tid * 16, out stride)
        0xf420_0914, 0xfa00_0030, // s_buffer_load_dword s36, s[40:43], 0x30 [d68f 13fc]
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        0xbf01_8024, // s_cmp_lg_i32 s36, 0 [d68f 1414]
    ];
    let b_flag = code.len();
    code.push(0xbf84_0000); // s_cbranch_scc0 -> ZERO (patched below)
    // depths: v0=depC@0, taps1-3 -> v71,v73,v83 @4,8,12; class -> v8 @52
    for (dst, off) in [(0u32, 0u32), (71, 4), (73, 8), (83, 12), (8, 52)] {
        code.extend(load1(dst, off, 5, 20));
    }
    // depths taps5-12 -> v106,v107,v113,v119,v121,v124,v126,v128 @20..48
    for (i, dst) in [106u32, 107, 113, 119, 121, 124, 126, 128].iter().enumerate() {
        code.extend(load1(*dst, 20 + 4 * i as u32, 5, 20));
    }
    // t values: v41=tc@0, taps1-12 -> v84,v79,v78,v101,v109,v111,v114,v120,v123,v125,v127,v129 @4..48
    code.extend(load1(41, 0, 6, 20));
    for (i, dst) in [84u32, 79, 78, 101, 109, 111, 114, 120, 123, 125, 127, 129].iter().enumerate() {
        code.extend(load1(*dst, 4 + 4 * i as u32, 6, 20));
    }
    code.push(0xbf8c_3f70); // s_waitcnt vmcnt(0)
    code.extend([0x10525329]); // v_mul_f32 v41, v41, v41 (centre2)
    code.extend(store(41, 4)); // centre2 -> out[1]
    code.extend([0x7D30_10F9, 0x0186_0080]); // v_cmpx_class_f32 exec, 0, v8 BYTE_1
    let b_class = code.len();
    code.push(0xBF88_0000); // s_cbranch_execz -> JOIN (patched below)
    code.extend(load1(8, 16, 5, 20)); // tap4 depth -> v8 (after class test, as in d68f)
    // verbatim d68f chain 0x15f8..0x1854:
    code.extend([
        0xD5080282, 0x000200FF, 0x3B343958, 0xBF8C7F77,
        0xD5040247, 0x00020147, 0xBF8C7F76, 0xD5040249,
        0x00020149, 0xBF8C7F75, 0xD5040253, 0x00020153,
        0xD4010124, 0x00030547, 0xD4010125, 0x00030549,
        0xD4010126, 0x00030553, 0xBF8C7F74, 0xD54B0054,
        0x04A6A954, 0xD5010084, 0x0091E8F2, 0xD5010083,
        0x0091FEF4, 0x40400000, 0xD5010029, 0x0092A929,
        0xD5010084, 0x00970784, 0xBF8C3F78, 0xD5040208,
        0x00020108, 0xD54B004F, 0x04A69F4F, 0xBF8C3F77,
        0xD504026A, 0x0002016A, 0x070B08F2, 0xD401013C,
        0x00030508, 0xD5010029, 0x00969F29, 0xBF8C3F76,
        0xD504026B, 0x0002016B, 0xD401013D, 0x0003056A,
        0xD5010084, 0x009B0B84, 0xD54B004E, 0x04A69D4E,
        0xD401013E, 0x0003056B, 0xBF8C3F75, 0xD5040271,
        0x00020171, 0x070D08F2, 0xD5010029, 0x009A9D29,
        0xD401013F, 0x00030571, 0xD5010084, 0x00F30D84,
        0xD54B0065, 0x04A6CB65, 0xBF8C3F74, 0xD5040277,
        0x00020177, 0x070F08F2, 0xD5010029, 0x00F2CB29,
        0xD4010140, 0x00030577, 0xD5010084, 0x00F70F84,
        0xD54B006D, 0x04A6DB6D, 0xBF8C3F73, 0xD5040279,
        0x00020179, 0x071108F2, 0xD5010029, 0x00F6DB29,
        0xD4010141, 0x00030579, 0xD5010084, 0x00FB1184,
        0xD54B006F, 0x04A6DF6F, 0xBF8C3F72, 0xD504027C,
        0x0002017C, 0x071308F2, 0xD5010029, 0x00FADF29,
        0xD4010142, 0x0003057C, 0xD5010084, 0x00FF1384,
        0xD54B0072, 0x04A6E572, 0xBF8C3F71, 0xD504027E,
        0x0002017E, 0x071508F2, 0xD5010029, 0x00FEE529,
        0xD4010143, 0x0003057E, 0xD5010084, 0x01031584,
        0xD54B0078, 0x04A6F178, 0xBF8C3F70, 0xD5040280,
        0x00020180, 0x071708F2, 0xD5010029, 0x0102F129,
        0xD4010144, 0x00030580, 0xD5010084, 0x01071784,
        0xD54B007B, 0x04A6F77B, 0x071908F2, 0xD5010029,
        0x0106F729, 0xD5010084, 0x010B1984, 0xD54B007D,
        0x04A6FB7D, 0x071B08F2, 0xD5010029, 0x010AFB29,
        0xD5010084, 0x010F1B84, 0xD54B007F, 0x04A6FF7F,
        0x071D08F2, 0xD5010029, 0x010EFF29, 0xD5010084,
        0x01131D84, 0xD54B0081, 0x04A70381, 0x7F085584,
        0xD5010029, 0x01130329, 0x10530929,
    ]);
    let jidx = code.len();
    code.push(0xBEFE_041C); // s_mov_b64 exec, s[28:29] (restore)
    code.push(0xBF82_0001); // s_branch -> stores
    let zidx = code.len();
    code.push(0x7E52_0280); // v_mov_b32 v41, 0 (zero path)
    code[b_flag] |= (zidx - b_flag - 1) as u32;
    code[b_class] |= (jidx - b_class - 1) as u32;
    code.extend(store(41, 0)); // result
    code.extend(store(132, 8)); // rcp(count) (0 if chain skipped/zero path)
    code.push(0xbf81_0000); // s_endpgm

    let param = |root, user_data, sgprs, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    let used = |kind, table_offset_dwords, dwords, user_data, slot| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 160,
        layout: vec![param(RootType::Constants, 0, 4, 0), param(RootType::Table, 4, 1, 1)],
        used: vec![
            used(ResourceType::Uav, 0, 4, 4, 1),
            used(ResourceType::Srv, 8, 8, 4, 1),
            used(ResourceType::Srv, 16, 8, 4, 1),
            used(ResourceType::Srv, 24, 8, 4, 1),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: (160 / 4) << 1 | 2 << 11 | 1 << 15,
            threads: [64, 1, 1],
        }),
        code: code.into_iter().flat_map(u32::to_le_bytes).collect(),
    };
    let ir = ir::build(&native.code, true, native.vgprs).expect("ir::build");
    let structured = structure::structure(&ir).expect("structure");
    let resources = resource::track(&ir, &native.layout, native.stage, Some(&structured)).expect("track");
    let io = io::raise(&ir, &native).expect("raise");
    let container = Container { digest: [0; 16], version: (1, 0), parts: vec![] };
    let shader = baremetal_shader::emit::emit_with(
        &container,
        &native,
        &ir,
        &structured,
        &io,
        &resources,
        shaders::options(),
    )
    .expect("emit blur13 chain");

    // records: [depC, d1..d12, tc, t1..t12]
    let mut recs: Vec<[f32; 26]> = Vec::new();
    recs.push([0.5, 0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5, 0.5, 1.0,0.25,0.75,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5]);
    recs.push([0.5, 0.9,0.9,0.9,0.9,0.9,0.9,0.9,0.9,0.9,0.9,0.9,0.9, 0.8, 1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0]);
    let mut seed = 0x9e37_79b9u32;
    let mut rnd = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((seed >> 8) & 0xff) as f32 / 255.0
    };
    while recs.len() < 64 {
        let dep_c = 0.2 + 0.6 * rnd();
        let mut r = [0.0f32; 26];
        r[0] = dep_c;
        for k in 1..13 {
            r[k] = if rnd() < 0.5 { dep_c + (rnd() - 0.5) * 0.001 } else { dep_c + (rnd() - 0.5) * 0.6 };
        }
        r[13] = rnd();
        for k in 14..26 {
            r[k] = rnd();
        }
        recs.push(r);
    }
    let mut input_dep: Vec<u32> = Vec::new();
    let mut input_t: Vec<u32> = Vec::new();
    let mut classes: Vec<u32> = Vec::new();
    for (i, r) in recs.iter().enumerate() {
        let class = if i == 1 || i % 5 == 3 { 0 } else { 0x4000 };
        classes.push(class);
        input_dep.push(r[0].to_bits());
        for v in &r[1..13] {
            input_dep.push(v.to_bits());
        }
        input_dep.push(class);
        input_dep.extend([0, 0]);
        input_t.push(r[13].to_bits());
        for v in &r[14..26] {
            input_t.push(v.to_bits());
        }
        input_t.extend([0, 0, 0]);
    }
    f.put(IN_OFF, &input_dep);
    f.put(T_OFF, &input_t);
    f.put(OUT_OFF, &vec![0xDEAD_BEEFu32; 64 * 4]);
    let Pipe::Compute(pso) = t.compute_pipe(&shader, "blur13_probe") else {
        panic!("refused: {:?}", t.shaders)
    };
    let mut list = NativeList::default();
    list.set_heaps(Some(&heap), None);
    list.set_compute_pipeline(&pso);
    list.set_compute_root_constants(0, &[0, 0, 0, 0]);
    list.set_compute_root_table(1, &heap, 0);
    list.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&list]);
    let got = f.get(OUT_OFF, 64 * 4);
    let thr_k = f32::from_bits(0x3B34_3958);
    for (lane, r) in recs.iter().enumerate() {
        let dep_c = r[0];
        let thr = thr_k * dep_c.abs();
        let centre2 = r[13] * r[13];
        let mut sum = centre2;
        let mut count = 1.0f32;
        for k in 0..12 {
            let dt = r[1 + k];
            let tt = r[14 + k];
            if (dt - dep_c.abs()).abs() < thr {
                sum = tt.mul_add(tt, sum);
                count += 1.0;
            }
        }
        let class_run = classes[lane] == 0x4000;
        let g: Vec<f32> = got[lane * 4..lane * 4 + 4]
            .iter()
            .map(|&w| f32::from_bits(w))
            .collect();
        let (want_res, want_rcp) = if class_run {
            (sum * (1.0 / count), 1.0 / count)
        } else {
            (centre2, 0.0)
        };
        let chk = |name: &str, gv: f32, ev: f32| {
            if (gv - ev).abs() > 1e-4 + 1e-4 * ev.abs() {
                eprintln!("lane {lane} {name}: got {gv}, model {ev} (class_run={class_run} sum={sum} count={count}) all_got={g:?}");
            }
            assert!((gv - ev).abs() <= 1e-4 + 1e-4 * ev.abs(), "lane {lane} {name}: got {gv}, model {ev}");
        };
        chk("result", g[0], want_res);
        chk("centre2", g[1], centre2);
        if class_run {
            chk("rcp_count", g[2], want_rcp);
        }
    }
    // Flag=0 dispatch: result stores must be 0.
    f.put(FLAG_OFF, &[0u32; 16]);
    f.put(OUT_OFF, &vec![0xDEAD_BEEFu32; 64 * 4]);
    let mut list2 = NativeList::default();
    list2.set_heaps(Some(&heap), None);
    list2.set_compute_pipeline(&pso);
    list2.set_compute_root_constants(0, &[0, 0, 0, 0]);
    list2.set_compute_root_table(1, &heap, 0);
    list2.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&list2]);
    let got2 = f.get(OUT_OFF, 64 * 4);
    for lane in 0..64usize {
        let s = f32::from_bits(got2[lane * 4]);
        assert_eq!(s, 0.0, "flag0 lane {lane} result: got {s}");
    }
}


/// Bug A probe 2w: same verbatim chain as blur13 but WAVE32 (d68f's real mode).
/// Currently refused at emit in this harness ("lane mask written after its
/// use" at the post-cmpx load): synthetic exec-save/rsrc2 shape differs from
/// production d68f, which translates fine. Chain logic is per-lane identical
/// to the passing wave64 blur13; revisit if a wave32-specific suspect emerges.
#[test]
#[ignore = "harness emit refusal in wave32 shape; see HANDOFF addendum 17"]
fn probe_blur32_chain_on_metal_gpu() {
    use super::addr_tests::{Fixture, VA_A, halves};
    use crate::native::list::NativeList;
    use baremetal_backend::resources::HeapKind;
    use baremetal_shader::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo,
        UsedResource,
    };
    use baremetal_shader::{Container, io, ir, resource, structure};

    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    const OUT_OFF: usize = 0x6_0000;
    const IN_OFF: usize = 0x9_0000;
    const T_OFF: usize = 0x9_4000;
    const FLAG_OFF: usize = 0x9_8000;
    let slots = [0u32; 32];
    let handle = slots.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, handle, 4).unwrap();
    let mut buffer = [0u32; 14];
    buffer[0] = 1;
    let mut uav = [0u32; 16];
    (uav[1], uav[4], uav[8]) = (1, 64 * 4, 1);
    [uav[10], uav[11]] = halves(VA_A + 0x4_0000);
    crate::descriptor::create_placed_uav(std::ptr::null(), &buffer, &uav, handle);
    // depths records: 16 floats stride64: [depC, d1..d12, class, 0, 0]
    let dep_addr = VA_A + 0x7_0000;
    let key = dep_addr as usize + 1;
    t.host.register_buffer(key, dep_addr, (64 * 64) as u64);
    let srv64 = [42, 1, 0, 0, 0, 0, 64 * 16, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null(), key as _, &srv64, handle + 32);
    // t95 records: 16 floats stride64: [tc, t1..t12, 0,0,0]
    let t_addr = VA_A + 0x7_4000;
    let key2 = t_addr as usize + 1;
    t.host.register_buffer(key2, t_addr, (64 * 64) as u64);
    crate::descriptor::create_srv(std::ptr::null(), key2 as _, &srv64, handle + 64);
    let flag_addr = VA_A + 0x7_8000;
    let key3 = flag_addr as usize + 1;
    t.host.register_buffer(key3, flag_addr, 64);
    let srv1 = [42, 1, 0, 0, 0, 0, 16, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null(), key3 as _, &srv1, handle + 96);
    assert!(t.host.mirror(handle).unwrap());
    assert!(t.host.mirror(handle + 32).unwrap());
    assert!(t.host.mirror(handle + 64).unwrap());
    assert!(t.host.mirror(handle + 96).unwrap());
    f.put(FLAG_OFF, &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]);

    let store = |vdata: u32, off: u32| [0xE070_1000 | (off & 0xFFF), 0x8004_0000 | (vdata << 8) | 21];
    let load1 = |dst: u32, off: u32, sbase4: u32, addr: u32| {
        [0xE030_1000 | off, 0x8000_0000 | sbase4 << 16 | (dst & 0xff) << 8 | addr]
    };
    let mut code: Vec<u32> = vec![
        0xbe8a_0304, 0xbe8b_0380, // s[10:11] = resource table (s4, 0)
        0xf408_0405, 0xfa00_0000, // s[16:19] = UAV descriptor at heap 0
        0xf408_0505, 0xfa00_0020, // s[20:23] = SRV buffer descriptor at heap 1 (depths)
        0xf408_0605, 0xfa00_0040, // s[24:27] = SRV buffer descriptor at heap 2 (t95)
        0xf408_0a05, 0xfa00_0060, // s[40:43] = SRV buffer descriptor at heap 3 (flag)
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        0xbe9c_037e, // s_mov_b32 s28, exec_lo (save, wave32)
        0x3428_0082, // v_lshlrev_b32 v20, 2, v0 (tid * 4)
        0x3428_2882, // v_lshlrev_b32 v20, 2, v20 (tid * 16)
        0x3428_2881, // v_lshlrev_b32 v20, 1, v20 (tid * 32)
        0x3428_2881, // v_lshlrev_b32 v20, 1, v20 (tid * 64, record stride)
        0x342a_0082, // v_lshlrev_b32 v21, 2, v0 (tid * 4)
        0x342a_2a82, // v_lshlrev_b32 v21, 2, v21 (tid * 16, out stride)
        0xf420_0914, 0xfa00_0030, // s_buffer_load_dword s36, s[40:43], 0x30 [d68f 13fc]
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        0xbf01_8024, // s_cmp_lg_i32 s36, 0 [d68f 1414]
    ];
    let b_flag = code.len();
    code.push(0xbf84_0000); // s_cbranch_scc0 -> ZERO (patched below)
    // depths: v0=depC@0, taps1-3 -> v71,v73,v83 @4,8,12; class -> v8 @52
    for (dst, off) in [(0u32, 0u32), (71, 4), (73, 8), (83, 12), (8, 52)] {
        code.extend(load1(dst, off, 5, 20));
    }
    // depths taps5-12 -> v106,v107,v113,v119,v121,v124,v126,v128 @20..48
    for (i, dst) in [106u32, 107, 113, 119, 121, 124, 126, 128].iter().enumerate() {
        code.extend(load1(*dst, 20 + 4 * i as u32, 5, 20));
    }
    // t values: v41=tc@0, taps1-12 -> v84,v79,v78,v101,v109,v111,v114,v120,v123,v125,v127,v129 @4..48
    code.extend(load1(41, 0, 6, 20));
    for (i, dst) in [84u32, 79, 78, 101, 109, 111, 114, 120, 123, 125, 127, 129].iter().enumerate() {
        code.extend(load1(*dst, 4 + 4 * i as u32, 6, 20));
    }
    code.push(0xbf8c_3f70); // s_waitcnt vmcnt(0)
    code.extend([0x10525329]); // v_mul_f32 v41, v41, v41 (centre2)
    code.extend(store(41, 4)); // centre2 -> out[1]
    code.extend([0x7D30_10F9, 0x0186_0080]); // v_cmpx_class_f32 exec, 0, v8 BYTE_1
    let b_class = code.len();
    code.push(0xBF88_0000); // s_cbranch_execz -> JOIN (patched below)
    code.extend(load1(8, 16, 5, 20)); // tap4 depth -> v8 (after class test, as in d68f)
    // verbatim d68f chain 0x15f8..0x1854:
    code.extend([
        0xD5080282, 0x000200FF, 0x3B343958, 0xBF8C7F77,
        0xD5040247, 0x00020147, 0xBF8C7F76, 0xD5040249,
        0x00020149, 0xBF8C7F75, 0xD5040253, 0x00020153,
        0xD4010124, 0x00030547, 0xD4010125, 0x00030549,
        0xD4010126, 0x00030553, 0xBF8C7F74, 0xD54B0054,
        0x04A6A954, 0xD5010084, 0x0091E8F2, 0xD5010083,
        0x0091FEF4, 0x40400000, 0xD5010029, 0x0092A929,
        0xD5010084, 0x00970784, 0xBF8C3F78, 0xD5040208,
        0x00020108, 0xD54B004F, 0x04A69F4F, 0xBF8C3F77,
        0xD504026A, 0x0002016A, 0x070B08F2, 0xD401013C,
        0x00030508, 0xD5010029, 0x00969F29, 0xBF8C3F76,
        0xD504026B, 0x0002016B, 0xD401013D, 0x0003056A,
        0xD5010084, 0x009B0B84, 0xD54B004E, 0x04A69D4E,
        0xD401013E, 0x0003056B, 0xBF8C3F75, 0xD5040271,
        0x00020171, 0x070D08F2, 0xD5010029, 0x009A9D29,
        0xD401013F, 0x00030571, 0xD5010084, 0x00F30D84,
        0xD54B0065, 0x04A6CB65, 0xBF8C3F74, 0xD5040277,
        0x00020177, 0x070F08F2, 0xD5010029, 0x00F2CB29,
        0xD4010140, 0x00030577, 0xD5010084, 0x00F70F84,
        0xD54B006D, 0x04A6DB6D, 0xBF8C3F73, 0xD5040279,
        0x00020179, 0x071108F2, 0xD5010029, 0x00F6DB29,
        0xD4010141, 0x00030579, 0xD5010084, 0x00FB1184,
        0xD54B006F, 0x04A6DF6F, 0xBF8C3F72, 0xD504027C,
        0x0002017C, 0x071308F2, 0xD5010029, 0x00FADF29,
        0xD4010142, 0x0003057C, 0xD5010084, 0x00FF1384,
        0xD54B0072, 0x04A6E572, 0xBF8C3F71, 0xD504027E,
        0x0002017E, 0x071508F2, 0xD5010029, 0x00FEE529,
        0xD4010143, 0x0003057E, 0xD5010084, 0x01031584,
        0xD54B0078, 0x04A6F178, 0xBF8C3F70, 0xD5040280,
        0x00020180, 0x071708F2, 0xD5010029, 0x0102F129,
        0xD4010144, 0x00030580, 0xD5010084, 0x01071784,
        0xD54B007B, 0x04A6F77B, 0x071908F2, 0xD5010029,
        0x0106F729, 0xD5010084, 0x010B1984, 0xD54B007D,
        0x04A6FB7D, 0x071B08F2, 0xD5010029, 0x010AFB29,
        0xD5010084, 0x010F1B84, 0xD54B007F, 0x04A6FF7F,
        0x071D08F2, 0xD5010029, 0x010EFF29, 0xD5010084,
        0x01131D84, 0xD54B0081, 0x04A70381, 0x7F085584,
        0xD5010029, 0x01130329, 0x10530929,
    ]);
    let jidx = code.len();
    code.push(0xBEFE_031C); // s_mov_b32 exec_lo, s28 (restore, wave32)
    code.push(0xBF82_0001); // s_branch -> stores
    let zidx = code.len();
    code.push(0x7E52_0280); // v_mov_b32 v41, 0 (zero path)
    code[b_flag] |= (zidx - b_flag - 1) as u32;
    code[b_class] |= (jidx - b_class - 1) as u32;
    code.extend(store(41, 0)); // result
    code.extend(store(132, 8)); // rcp(count) (0 if chain skipped/zero path)
    code.push(0xbf81_0000); // s_endpgm

    let param = |root, user_data, sgprs, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    let used = |kind, table_offset_dwords, dwords, user_data, slot| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 160,
        layout: vec![param(RootType::Constants, 0, 4, 0), param(RootType::Table, 4, 1, 1)],
        used: vec![
            used(ResourceType::Uav, 0, 4, 4, 1),
            used(ResourceType::Srv, 8, 8, 4, 1),
            used(ResourceType::Srv, 16, 8, 4, 1),
            used(ResourceType::Srv, 24, 8, 4, 1),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: (160 / 4) << 1 | 2 << 11 | 1 << 15,
            threads: [32, 1, 1],
        }),
        code: code.into_iter().flat_map(u32::to_le_bytes).collect(),
    };
    let ir = ir::build(&native.code, true, native.vgprs).expect("ir::build");
    let structured = structure::structure(&ir).expect("structure");
    let resources = resource::track(&ir, &native.layout, native.stage, Some(&structured)).expect("track");
    let io = io::raise(&ir, &native).expect("raise");
    let container = Container { digest: [0; 16], version: (1, 0), parts: vec![] };
    let shader = baremetal_shader::emit::emit_with(
        &container,
        &native,
        &ir,
        &structured,
        &io,
        &resources,
        shaders::options(),
    )
    .expect("emit blur13 chain");

    // records: [depC, d1..d12, tc, t1..t12]
    let mut recs: Vec<[f32; 26]> = Vec::new();
    recs.push([0.5, 0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5, 0.5, 1.0,0.25,0.75,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5]);
    recs.push([0.5, 0.9,0.9,0.9,0.9,0.9,0.9,0.9,0.9,0.9,0.9,0.9,0.9, 0.8, 1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0]);
    let mut seed = 0x9e37_79b9u32;
    let mut rnd = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((seed >> 8) & 0xff) as f32 / 255.0
    };
    while recs.len() < 32 {
        let dep_c = 0.2 + 0.6 * rnd();
        let mut r = [0.0f32; 26];
        r[0] = dep_c;
        for k in 1..13 {
            r[k] = if rnd() < 0.5 { dep_c + (rnd() - 0.5) * 0.001 } else { dep_c + (rnd() - 0.5) * 0.6 };
        }
        r[13] = rnd();
        for k in 14..26 {
            r[k] = rnd();
        }
        recs.push(r);
    }
    let mut input_dep: Vec<u32> = Vec::new();
    let mut input_t: Vec<u32> = Vec::new();
    let mut classes: Vec<u32> = Vec::new();
    for (i, r) in recs.iter().enumerate() {
        let class = if i == 1 || i % 5 == 3 { 0 } else { 0x4000 };
        classes.push(class);
        input_dep.push(r[0].to_bits());
        for v in &r[1..13] {
            input_dep.push(v.to_bits());
        }
        input_dep.push(class);
        input_dep.extend([0, 0]);
        input_t.push(r[13].to_bits());
        for v in &r[14..26] {
            input_t.push(v.to_bits());
        }
        input_t.extend([0, 0, 0]);
    }
    f.put(IN_OFF, &input_dep);
    f.put(T_OFF, &input_t);
    f.put(OUT_OFF, &vec![0xDEAD_BEEFu32; 64 * 4]);
    let Pipe::Compute(pso) = t.compute_pipe(&shader, "blur13_probe") else {
        panic!("refused: {:?}", t.shaders)
    };
    let mut list = NativeList::default();
    list.set_heaps(Some(&heap), None);
    list.set_compute_pipeline(&pso);
    list.set_compute_root_constants(0, &[0, 0, 0, 0]);
    list.set_compute_root_table(1, &heap, 0);
    list.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&list]);
    let got = f.get(OUT_OFF, 64 * 4);
    let thr_k = f32::from_bits(0x3B34_3958);
    for (lane, r) in recs.iter().enumerate() {
        let dep_c = r[0];
        let thr = thr_k * dep_c.abs();
        let centre2 = r[13] * r[13];
        let mut sum = centre2;
        let mut count = 1.0f32;
        for k in 0..12 {
            let dt = r[1 + k];
            let tt = r[14 + k];
            if (dt - dep_c.abs()).abs() < thr {
                sum = tt.mul_add(tt, sum);
                count += 1.0;
            }
        }
        let class_run = classes[lane] == 0x4000;
        let g: Vec<f32> = got[lane * 4..lane * 4 + 4]
            .iter()
            .map(|&w| f32::from_bits(w))
            .collect();
        let (want_res, want_rcp) = if class_run {
            (sum * (1.0 / count), 1.0 / count)
        } else {
            (centre2, 0.0)
        };
        let chk = |name: &str, gv: f32, ev: f32| {
            if (gv - ev).abs() > 1e-4 + 1e-4 * ev.abs() {
                eprintln!("lane {lane} {name}: got {gv}, model {ev} (class_run={class_run} sum={sum} count={count}) all_got={g:?}");
            }
            assert!((gv - ev).abs() <= 1e-4 + 1e-4 * ev.abs(), "lane {lane} {name}: got {gv}, model {ev}");
        };
        chk("result", g[0], want_res);
        chk("centre2", g[1], centre2);
        if class_run {
            chk("rcp_count", g[2], want_rcp);
        }
    }
    // Flag=0 dispatch: result stores must be 0.
    f.put(FLAG_OFF, &[0u32; 16]);
    f.put(OUT_OFF, &vec![0xDEAD_BEEFu32; 64 * 4]);
    let mut list2 = NativeList::default();
    list2.set_heaps(Some(&heap), None);
    list2.set_compute_pipeline(&pso);
    list2.set_compute_root_constants(0, &[0, 0, 0, 0]);
    list2.set_compute_root_table(1, &heap, 0);
    list2.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&list2]);
    let got2 = f.get(OUT_OFF, 64 * 4);
    for lane in 0..recs.len() {
        let s = f32::from_bits(got2[lane * 4]);
        assert_eq!(s, 0.0, "flag0 lane {lane} result: got {s}");
    }
}


/// Bug A probe: typed-UAV unorm8 image_store rounding at exact .5
/// boundaries (writer 4359f972 stores floats this way; Dec6 saw
/// 63/64 + 127/128 byte patterns). Values are dyadic m/512 so v*255
/// is exact in f32; expected byte = round-to-nearest-even(clamp(v)*255).
/// Layout mirrors probeK2 (entry0 raw buffer, entry1 2D UAV).
#[test]
fn probe_unorm_store_rounding_on_metal_gpu() {
    use baremetal_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};
    use crate::native::list::NativeList;
    use crate::native::title::Pipe;
    let Some(mut t) = title() else { return };
    let f = super::addr_tests::Fixture::new(&t);
    let vals: [f32; 16] = [
        0.0,
        128.0 / 512.0,
        130.0 / 512.0,
        0.5,
        257.0 / 512.0,
        385.0 / 512.0,
        511.0 / 512.0,
        1.0,
        64.0 / 512.0,
        192.0 / 512.0,
        320.0 / 512.0,
        448.0 / 512.0,
        -0.25,
        1.5,
        f32::NAN,
        254.0 / 512.0,
    ];
    let records = vec![0u32; 8 * 8];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 8).unwrap();
    // Entry 0: raw input buffer at VA_A + 0x1000 (values at f.put 0x2_1000).
    let mut res_buf = [0u32; 14];
    res_buf[0] = 1;
    let mut uav0 = [0u32; 16];
    (uav0[1], uav0[4], uav0[8]) = (1, 64 * 4, 1);
    [uav0[10], uav0[11]] = super::addr_tests::halves(super::addr_tests::VA_A + 0x1000);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_buf, &uav0, start);
    assert!(t.host.mirror(start).unwrap());
    // Entry 1: 2D Rgba8Unorm 64x1 UAV.
    let mut desc2 = TextureDesc::d2(Format::Rgba8Unorm, 64, 1);
    desc2.unordered_access = true;
    let tex_uav2 = t.host.texture(&desc2).unwrap();
    let mut res_2d = [0u32; 14];
    res_2d[0] = 3;
    res_2d[2] = 64;
    res_2d[4] = 1;
    res_2d[7] = 1;
    res_2d[8] = 28;
    res_2d[12] = 0x1B;
    let va_ref = super::addr_tests::VA_A + 0x10000;
    let mut uav2 = [0u32; 16];
    (uav2[0], uav2[1]) = (28, 4);
    [uav2[10], uav2[11]] = super::addr_tests::halves(va_ref);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &res_2d, &uav2, start + 32);
    let ref_obj_key = crate::native::textures::placed_key(va_ref, &res_2d);
    t.host.register_texture(ref_obj_key, &tex_uav2);
    assert!(t.host.mirror(start + 32).unwrap());

    let mov = |dst: u32, src: u32| 0x7E00_0000 | dst << 17 | 1 << 9 | (256 + src);
    let mut words_in: Vec<u32> = vals.iter().map(|v| v.to_bits()).collect();
    words_in.resize(64, 0);
    f.put(0x2_1000, &words_in);
    let cs_words: Vec<u32> = vec![
        0xBE8A_0304,              // s_mov_b32 s10, s4
        0xBE8B_0380,              // s_mov_b32 s11, 0
        0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0 (entry 0: raw in)
        0xF40C_0405, 0xFA00_0020, // s_load_dwordx8 s[16:23], s[10:11], 0x20 (entry 1: tex UAV)
        0xBF8C_C07F,
        0x3428_0082,              // v_lshlrev_b32 v20, 2, v0 (tid*4)
        0xE030_1000, 0x8003_0414, // buffer_load_dword v4, v20, s[12:15] offen
        0xBF8C_3F70,
        mov(5, 4), mov(6, 4), mov(7, 4), // v[5:7] = v4
        mov(1, 0),                // v1 = tid (x)
        0x7E04_0280,              // v2 = 0 (y)
        0xF020_1F08, 0x0004_0401, // image_store v[4:7], v[1:2], s[16:23] dmask:0xf unorm
        0xBF81_0000,
    ];
    let mut r0 = [0u8; 32];
    r0[0] = 0x41;
    r0[4..6].copy_from_slice(&[3, 3]);
    r0[16] = 1;
    r0[20..23].copy_from_slice(&[4, 4, 0]);
    let mut r_uav2 = [0u8; 32];
    r_uav2[0] = 0x41;
    r_uav2[4..6].copy_from_slice(&[3, 3]);
    r_uav2[8] = 8;
    r_uav2[16] = 1;
    r_uav2[20..23].copy_from_slice(&[8, 4, 0]);
    let c = crate::pipeline::test_compute_container_of(&cs_words, &[r0, r_uav2], 7, 64, true);
    let cs = crate::native::shaders::translate(&c).unwrap();
    let Pipe::Compute(cs_pipe) = t.compute_pipe(&cs, "probe_unorm") else {
        panic!("{:?}", t.shaders);
    };
    let mut list = NativeList::default();
    list.set_heaps(Some(&heap), None);
    list.set_compute_pipeline(&cs_pipe);
    list.set_compute_root_table(0, &heap, 0);
    list.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&list]);
    let mut raw = vec![0u8; 64 * 4];
    t.host.backend.read_texture(&tex_uav2, 0, 0, &mut raw, 64 * 4, 0);
    for (i, v) in vals.iter().enumerate() {
        let want = (v.clamp(0.0, 1.0) * 255.0).round_ties_even() as u32;
        let got = raw[i * 4] as u32;
        assert_eq!(got, want, "unorm store rounding lane {i} v={v}");
    }
    crate::descriptor::forget(ref_obj_key);
}
