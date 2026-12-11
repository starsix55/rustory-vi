# BAREMETAL_SHADER_OPT

`BAREMETAL_SHADER_OPT` is a bitmask of exact translator speed-ups, decimal or `0x` hex. It is an experiment, off by default, and part of the shader cache key: the first run with a new value translates every program again, so warm the cache before you time it.

| Bit | What changes | Source |
|---|---|---|
| 64 | The dwords of one console load (`s_buffer_load_dwordx2` to `x16` from a raw view, `global_load_dwordx2` to `x4`) are read by one `rawBufferLoad` for every four, where the offset is a constant whose bytes lie below 2^32. Elsewhere each dword is one call, as before. Each dword still comes from the next title page where it lies there (`tail_pick`). | 64bitMango `759c4d6b`, carried by the Halfwave fork line (0xjohnnydev/VIctory-macOS-halfwave50, `VICTORY_SHADER_OPT=64` in its launcher). |
| 128 | A constant quad permutation in a pixel or mesh program (DPP `quad_perm`, `ds_swizzle_b32` in its quad mode or in a bit-mask mode that stays in the quad) is one quad operation when it is the identity (no read), a broadcast (one `QuadReadLaneAt`) or a swap across X, Y or the diagonal (one `QuadReadAcross*`). Other patterns keep the four `QuadReadLaneAt`s and selects. | notmytempo's `quad_pick` (credit ryriiiigh), carried by the same fork as `VICTORY_QUAD_SWAP=1`. |
| 256 | Try the paired translation first for two profiled wave64 compute programs with many exchange barriers. | #732 |
| 512 | Use `ForceEarlyDepthStencil` for pixel programs that explicitly declare depth-before-shader and have compatible inputs and outputs. Guessed shaders and rasterizer-ordered views keep their ordinary path. | Halfwave's early-depth lowering, restricted to the declared order. |
| 1024 | Simplify min/max and legacy multiply using known operands. Keep the ordinary behavior for signed-zero ties and values whose treatment depends on the host's denormal mode. | Halfwave's `fast_math`, restricted to the semantics of this lowering. |
| 2048 | Fold a constant flush and bypass a second flush on a value already known to have no denormals. | Halfwave's `fast_flush`. |
| 8192 | Translate a wave64 compute group of one console wave (33 to 64 threads) with LDS and no atomic in lockstep too, and keep lockstep's program where it writes strictly fewer group barriers than the fast path. | #745 (B3.3, moved from 512 in #829). |
| 16384 | Group aligned dynamic-offset scalar raw loads in wave32 compute when the full range lies inside the bound view. Partial views and wrapping offsets keep the individual dword reads. | #745 / #885 (expires 2026-12-16). |
| 65536 | Correct signed zero once at the end of dynamic `v_min3_f32` and `v_max3_f32` results. | #907 |
| 131072 | Share one split-wave group barrier across consecutive plain LDS reads in the same block. | #901 |
| 262144 | A wave64 compute program proven not to need 64-lane waves runs as 32-lane host waves, each a wave of its own, on the per-lane path. The proof refuses a program that reads other lanes or a lane mask as a number, branches on VCC or on a mask-made SCC, writes scalar memory, sends messages, reads the group info, keeps a scalar from a loop lanes leave apart, has a title barrier some thread skips, or passes LDS between lanes of one console wave. A first-lane read must read a value the same in both halves. Elsewhere the output is as before. On a 21,579-program corpus 65 compute programs change, all from console flow taken only for their first-lane reads. | #745 (C3.1) |

These bits preserve the ordinary lowering's inputs, outputs, and lane selection (or declared depth order for bit 512). Code: `crates/baremetal-shader/src/emit/lower/shader_opt.rs`.

## How to judge it

The world frame is CPU-bound, so a GPU saving does not show in FPS. Compare the median of the frame line's `gpu` field (`BAREMETAL_TRACE_FRAME_TIME=1`) between runs with the switch unset and set, each on its own warm cache. `BAREMETAL_PASS_TIMING=1` shows which passes changed.

The fork line measured 19 to 29 ms less GPU time a frame for bit 64 on its Wine and D3DMetal route. No measurement exists for this host yet. The experiment ends on 2026-12-15 with a bench verdict in #627.
