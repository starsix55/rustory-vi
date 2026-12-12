//! Wave64 compute proven not to need 64-lane waves, run as 32-lane host waves
//! (`lower/native32.rs` in `baremetal_shader`, #745 C3.1). Synthetic GFX10 programs of our own
//! (assembled with `llvm-mc -arch=amdgcn -mcpu=gfx1030 -mattr=+wavefrontsize64`), one console
//! wave a group: `s[2:3]` is `dst`, `s4` a flag. Skipped without the Metal Shader Converter.

use super::addr_tests::{CANARY, Fixture, VA_A, dispatch, halves, title, translate_io};
use crate::native::shaders;
use baremetal_shader::emit::HostShader;

/// Pool offset of `dst`, at `VA_A + 0x4_0000`.
const DST: usize = 0x6_0000;
const FLAG: u32 = 7;

/// `first` (one instruction writing `s6` from a first-lane read), then: lanes 40 and up leave,
/// and each lane left stores `s6 + lane`.
fn program(first: u32) -> Vec<u32> {
    vec![
        0x7E0A_0204, // v_mov_b32 v5, s4
        first,
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0xBF88_0004, // s_cbranch_execz 4
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x4A04_0006, // v_add_nc_u32 v2, s6, v0
        // global_store_dword v1, v2, s[2:3]
        0xDC70_8000,
        0x0002_0201,
        0xBF81_0000, // s_endpgm
    ]
}

fn translate(words: &[u32], native_wave32: bool) -> HostShader {
    translate_io(
        words,
        5,
        0,
        64,
        baremetal_shader::emit::Options {
            native_wave32,
            ..shaders::options()
        },
    )
}

fn run(s: &HostShader) -> Vec<u32> {
    let Some(mut t) = title() else {
        return Vec::new();
    };
    let f = Fixture::new(&t);
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, s, &[0, 0, c, d, FLAG], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    f.get(DST, 64)
}

#[test]
fn a_first_lane_read_of_a_value_both_halves_hold_runs_as_two_32_lane_waves() {
    // `v_readfirstlane_b32 s6, v5`: the flag, the same in every lane. The usual lowering takes the
    // console flow for it (a group vote with barriers at the branch); the proven one does not.
    let words = program(0x7E0C_0505);
    let (usual, native) = (translate(&words, false), translate(&words, true));
    assert_ne!(
        usual.dxil, native.dxil,
        "the proven program lowers its own way"
    );
    let want: Vec<u32> = (0..64)
        .map(|i| if i < 40 { FLAG + i } else { CANARY })
        .collect();
    for s in [&usual, &native] {
        let got = run(s);
        if got.is_empty() {
            return;
        }
        assert_eq!(got, want);
    }
}

#[test]
fn a_first_lane_read_of_each_lanes_own_value_keeps_the_console_wave() {
    // `v_readfirstlane_b32 s6, v0`: lane 0's id, also in lanes 32 to 39. As two 32-lane waves the
    // upper one would read lane 32's, so the option leaves this program on the usual path.
    let words = program(0x7E0C_0500);
    let native = translate(&words, true);
    assert_eq!(
        native.dxil,
        translate(&words, false).dxil,
        "not proven: the usual lowering"
    );
    let got = run(&native);
    if got.is_empty() {
        return;
    }
    let want: Vec<u32> = (0..64).map(|i| if i < 40 { i } else { CANARY }).collect();
    assert_eq!(got, want);
}

/// Bug A probe: the wave-reduction idiom from 7bff638d's tile-range
/// setup (@1b54-1bbc): DPP quad_perm/row_mirror mins, permlanex16
/// broadcast, readlane. Per-lane values are lane+1 with lane 17 set
/// to 0; after the reduction every lane must hold 0.
#[test]
fn wave32_dpp_min_reduction_on_metal_gpu() {
    use super::addr_tests::{Fixture, VA_A, dispatch, halves, title, translate_wave};
    use baremetal_shader::emit::Options;
    use crate::native::shaders;

    let words: [u32; 26] = [
        0x7d840091, 0x7e020300, 0x4a020281, 0x02020280, 0x260202fa, 0xff04b101, 0x260202fa, 0xff044e01,
        0x260202fa, 0xff014101, 0x260202fa, 0xff014001, 0xd7780002, 0x02010101, 0x26020501, 0xd7600000,
        0x02013f01, 0x34060082, 0xdc708000, 0x00020103, 0x7e080200, 0x4a0606ff, 0x00000080, 0xdc708000,
        0x00020403, 0xbf810000,
    ];
    let s = translate_wave(&words, 5, 0, 32, false, Options { ..shaders::options() });
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &s, &[0, 0, c, d, 0], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let got = f.get(0x6_0000, 64);
    eprintln!("dpp_reduction per-lane first8={:?} uniform@128={:?}", &got[..8], &got[32..36]);
    assert!(got[..32].iter().all(|&v| v == 0), "every lane must reduce to the wave min 0: {:?}", &got[..32]);
    assert!(got[32..64].iter().all(|&v| v == 0), "readlane uniform must be 0");
}

/// Bug A probe: `v_cndmask_b32` with a saved-exec SGPR condition
/// (7bff638d @1b60 idiom). Lane 17 (saved-exec bit set) must select
/// 222; every other lane 111.
#[test]
fn wave32_cndmask_saved_exec_cond_on_metal_gpu() {
    use super::addr_tests::{Fixture, VA_A, dispatch, halves, title, translate_wave};
    use baremetal_shader::emit::Options;
    use crate::native::shaders;

    let words: [u32; 11] = [
        0x7d840091, 0xbe8c036a, 0x7e0202ff, 0x0000006f, 0xd5010001, 0x003202ff, 0x000000de, 0x34060082,
        0xdc708000, 0x00020103, 0xbf810000,
    ];
    let s = translate_wave(&words, 5, 0, 32, false, Options { ..shaders::options() });
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &s, &[0, 0, c, d, 0], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let got = f.get(0x6_0000, 32);
    eprintln!("cndmask_sgpr_cond lane17={} lane0={} lane31={}", got[17], got[0], got[31]);
    assert_eq!(got[17], 111, "cond lane must select src1 (hardware cndmask order)");
    assert!(got.iter().enumerate().all(|(i, &v)| i == 17 || v == 222), "other lanes must select src0: {got:?}");
}

/// Bug A probe: divergent-exit loop with carried accumulator/counter,
/// mirroring 7bff638d's tile loop shape (per-lane hit exit).
/// Lane L must exit with acc == counter == (L % 4) + 1.
#[test]
fn wave32_divergent_loop_carried_values_on_metal_gpu() {
    use super::addr_tests::{Fixture, VA_A, dispatch, halves, title, translate_wave};
    use baremetal_shader::emit::Options;
    use crate::native::shaders;

    let words: [u32; 18] = [
        0x36020083, 0x4a020281, 0x7e040280, 0x7e060280, 0x4a060681, 0x4a040481, 0x7d820303, 0xbf860001,
        0xbf82fffb, 0x34080082, 0xdc708000, 0x00020204, 0x7e0a0303, 0x4a0808ff, 0x00000080, 0xdc708000,
        0x00020504, 0xbf810000,
    ];
    let s = translate_wave(&words, 5, 0, 32, false, Options { ..shaders::options() });
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &s, &[0, 0, c, d, 0], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let got = f.get(0x6_0000, 64);
    eprintln!("divergent_loop acc[0..8]={:?} cnt[0..8]={:?}", &got[..8], &got[32..40]);
    for lane in 0..32u32 {
        let want = lane % 4 + 1;
        assert_eq!(got[lane as usize], want, "acc lane {lane}");
        assert_eq!(got[32 + lane as usize], want, "counter lane {lane}");
    }
}

/// Bug A probe: three-way loop exit (per-lane hit, exhaust, join)
/// with 8 carried values, mirroring 7bff638d's tile loop exits.
/// thr=(lane%4)+1; hit lanes tag=1 at cnt=thr, others exhaust
/// at cnt=3 with tag=2. Carried: acc1=cnt, acc2=100+2cnt,
/// acc6=6+6cnt.
#[test]
fn wave32_loop_three_way_exit_carried_on_metal_gpu() {
    use super::addr_tests::{Fixture, VA_A, dispatch, halves, title, translate_wave};
    use baremetal_shader::emit::Options;
    use crate::native::shaders;

    let words: [u32; 43] = [
        0x36020083, 0x4a020281, 0x7e040280, 0x7e060280, 0x7e0802ff, 0x00000064, 0x7e0a0280, 0x7e0c02b2,
        0x7e100280, 0x7e120286, 0x7d820303, 0xbf86000a, 0xbe8c3d6a, 0x4a060681, 0x4a040481, 0x4a080882,
        0x4a0a0a83, 0x4a0c0cc1, 0x4a101085, 0x4a121286, 0xbefe030c, 0xbf82fff4, 0x7e0e0281, 0xd4c6006a,
        0x02010903, 0xd5010007, 0x001a90507, 0x34140082, 0xdc708000, 0x0002020a, 0x4a1414ff, 0x00000080,
        0xdc708000, 0x0002040a, 0x4a1414ff, 0x00000080, 0xdc708000, 0x0002090a, 0x4a1414ff, 0x00000080,
        0xdc708000, 0x0002070a, 0xbf810000,
    ];
    let s = translate_wave(&words, 5, 0, 32, false, Options { ..shaders::options() });
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &s, &[0, 0, c, d, 0], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let got = f.get(0x6_0000, 128);
    let (a1, a2, a6, tag) = (&got[0..32], &got[32..64], &got[64..96], &got[96..128]);
    eprintln!("loop3w acc1[0..8]={:?} tag[0..8]={:?}", &a1[..8], &tag[..8]);
    for lane in 0..32u32 {
        let thr = lane % 4 + 1;
        let iters = thr;
        let want_tag = if thr == 4 { 2 } else { 1 };
        assert_eq!(a1[lane as usize], iters, "acc1 lane {lane}");
        assert_eq!(a2[lane as usize], 100 + 2 * iters, "acc2 lane {lane}");
        assert_eq!(a6[lane as usize], 6 + 6 * iters, "acc6 lane {lane}");
        assert_eq!(tag[lane as usize], want_tag, "tag lane {lane}");
    }
}

/// Bug A probe: `v_cvt_f32_ubyte3` with the exact encoding used at
/// 7bff638d @1d0c (0x7ec2284b, dst patched to v2, src to s0).
/// Byte 3 of 0xA1B2C3D4 is 0xA1 = 161.0 must be stored.
#[test]
fn wave32_cvt_ubyte3_game_encoding_on_metal_gpu() {
    use super::addr_tests::{Fixture, VA_A, dispatch, halves, title, translate_wave};
    use baremetal_shader::emit::Options;
    use crate::native::shaders;

    let words: [u32; 7] = [
        0xbe8003ff, 0xa1b2c3d4, 0x7e042800, 0x34080082, 0xdc708000, 0x00020204, 0xbf810000,
    ];
    let s = translate_wave(&words, 5, 0, 32, false, Options { ..shaders::options() });
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &s, &[0, 0, c, d, 0], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let got = f.get(0x6_0000, 32);
    let v = f32::from_bits(got[0]);
    eprintln!("ubyte3_game lane0 bits={:#x} float={v}", got[0]);
    assert_eq!(got[0], 161.0f32.to_bits(), "ubyte3 of 0xA1B2C3D4 must be 161.0, got {v}");
}

/// Bug A probe (scaled): structured loop with 12 carried values,
/// per-lane hit exit (thr=lane%4+1 capped at 3) mirroring
/// 7bff638d's tile loop phis at scale.
#[test]
fn wave32_loop12_carried_exhaust_on_metal_gpu() {
    use super::addr_tests::{Fixture, VA_A, dispatch, halves, title, translate_wave};
    use baremetal_shader::emit::Options;
    use crate::native::shaders;

    let words: [u32; 67] = [
        0x36020083, 0x4a020281, 0xd5130001, 0x02010701, 0x7e040280, 0x7e0602ff, 0x00000064, 0x7e0802ff,
        0x000000c8, 0x7e0a02ff, 0x0000012c, 0x7e0c02ff, 0x00000190, 0x7e0e02ff, 0x000001f4, 0x7e1002ff,
        0x00000258, 0x7e1202ff, 0x000002bc, 0x7e1402ff, 0x00000320, 0x7e1602ff, 0x00000384, 0x7e1802ff,
        0x000003e8, 0x7e1a02ff, 0x0000044c, 0x7e1c0280, 0x7d82030e, 0xbf860010, 0xbe8c3d6a, 0x4a1c1c81,
        // (continued)
        0x4a040481, 0x4a060682, 0x4a080883, 0x4a0a0a84, 0x4a0c0c85, 0x4a0e0e86, 0x4a101087, 0x4a121288,
        0x4a141489, 0x4a16168a, 0x4a18188b, 0x4a1a1a8c, 0xbefe030c, 0xbf82ffee, 0x7e1e0281, 0xd4c6006a,
        0x0201070e, 0xd501000f, 0x001a9050f, 0x34000082, 0xdc708000, 0x00020200, 0x4a0000ff, 0x00000080,
        0xdc708000, 0x00020700, 0x4a0000ff, 0x00000080, 0xdc708000, 0x00020d00, 0x4a0000ff, 0x00000080,
        0xdc708000, 0x00020f00, 0xbf810000,
    ];
    let s = translate_wave(&words, 5, 0, 32, false, Options { ..shaders::options() });
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &s, &[0, 0, c, d, 0], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let got = f.get(0x6_0000, 128);
    let (a0, a5, a11, tag) = (&got[0..32], &got[32..64], &got[64..96], &got[96..128]);
    eprintln!("loop12 acc0[0..8]={:?} tag[0..8]={:?}", &a0[..8], &tag[..8]);
    for lane in 0..32u32 {
        let iters = (lane % 4 + 1).min(3);
        assert_eq!(a0[lane as usize], iters, "acc0 lane {lane}");
        assert_eq!(a5[lane as usize], 500 + 6 * iters, "acc5 lane {lane}");
        assert_eq!(a11[lane as usize], 1100 + 12 * iters, "acc11 lane {lane}");
        assert_eq!(tag[lane as usize], if iters == 3 { 2 } else { 1 }, "tag lane {lane}");
    }
}
