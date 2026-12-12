//! Full clears that can be expressed as load actions on the very next render pass.

use super::*;
use objc2_foundation::NSObjectProtocol;

#[derive(Default)]
pub(super) struct ClearLoads {
    pub color: [Option<[f64; 4]>; 8],
    pub depth: Option<f32>,
    pub stencil: Option<u8>,
}

/// `clear` and `draw` must be adjacent in the same command buffer. The caller uses serial
/// encoder ordering. All clears and stores still cover the same subresources and extents.
pub(super) fn loads(
    clear: &RenderPass<'_, Metal>,
    draw: &RenderPass<'_, Metal>,
) -> Option<ClearLoads> {
    if !clear.draws.is_empty()
        || draw.draws.is_empty()
        || draw.barrier_before
        || draw.color.len() > 8
    {
        return None;
    }
    let mut loads = ClearLoads::default();
    for c in &clear.color {
        let value = c.clear?;
        let slot = draw
            .color
            .iter()
            .position(|d| Retained::as_ptr(&d.texture.tex) == Retained::as_ptr(&c.texture.tex))?;
        if draw.color[slot].clear.is_some() || loads.color[slot].replace(value).is_some() {
            return None;
        }
    }
    if let Some(c) = &clear.depth {
        let d = draw.depth.as_ref()?;
        if Retained::as_ptr(&d.texture.tex) != Retained::as_ptr(&c.texture.tex)
            || d.clear.is_some()
            || d.clear_stencil.is_some()
            || (c.clear_stencil.is_some()
                && c.texture.tex.pixelFormat() != MTLPixelFormat::Depth32Float_Stencil8)
        {
            return None;
        }
        loads.depth = c.clear;
        loads.stencil = c.clear_stencil;
    }
    if clear.color.is_empty() && loads.depth.is_none() && loads.stencil.is_none() {
        return None;
    }
    // Gate encoders have their own ordering. Keep them and draws that can be refused after
    // encoding starts on the separate path, so a failed fold can retry the original clear.
    if draw.draws.iter().any(|d| {
        d.indirect.is_some()
            || (d.topology == Topology::Rectangles && !matches!(d.call, DrawCall::Arrays { .. }))
    }) {
        return None;
    }
    let mut extent = None;
    let mut roots = Vec::<(TextureObject, bool)>::with_capacity(
        draw.color.len() + usize::from(draw.depth.is_some()),
    );
    let colors = draw
        .color
        .iter()
        .enumerate()
        .map(|(i, c)| (c.texture, loads.color[i].is_some()));
    let depth = draw
        .depth
        .iter()
        .map(|d| (d.texture, loads.depth.is_some() || loads.stencil.is_some()));
    for (t, cleared) in colors.chain(depth) {
        let size = (
            t.tex.width(),
            t.tex.height(),
            t.tex.sampleCount(),
            t.target_layers,
        );
        if extent.is_some_and(|first| first != size) {
            return None;
        }
        extent = Some(size);
        // A distinct, standalone allocation per attachment rules out attachment aliases.
        // Decline nested views and buffer or heap textures, whose storage may be shared.
        let root = t.tex.parentTexture().unwrap_or_else(|| t.tex.clone());
        if root.parentTexture().is_some()
            || root.buffer().is_some()
            || root.heap().is_some()
            || roots
                .iter()
                .any(|(r, _)| Retained::as_ptr(r) == Retained::as_ptr(&root))
        {
            return None;
        }
        roots.push((root, cleared));
    }
    // A shader reading the cleared attachment through a descriptor could still see the old
    // memory contents while the tile holds the clear. Decline unbounded reads and cap CPU work.
    const MAX_INSPECTED_SLOTS: usize = 1024;
    let mut remaining_slots = MAX_INSPECTED_SLOTS;
    let mut bound_heap = false;
    for d in &draw.draws {
        let Some(heap) = d.heaps.resource else {
            // An absent heap does not unbind the previous draw's heap in the render encoder.
            if bound_heap {
                return None;
            }
            continue;
        };
        bound_heap = true;
        if d.heap_access.all_stages != 0 {
            return None;
        }
        for range in d.heap_access.ranges {
            let slots = range.start.min(heap.count)..range.end.min(heap.count);
            remaining_slots = remaining_slots.checked_sub(slots.len())?;
            if slots.filter_map(|i| heap.entry_resource(i)).any(|p| {
                // SAFETY: the heap owns the referenced resource for this entire encode.
                let r = unsafe { p.as_ref() };
                if !r.respondsToSelector(objc2::sel!(textureType)) {
                    return false;
                }
                // SAFETY: only an MTLTexture responds to `textureType` among heap resources.
                let mut t: TextureObject = unsafe { Retained::cast_unchecked(r.retain()) };
                while let Some(parent) = t.parentTexture() {
                    t = parent;
                }
                roots.iter().any(|(root, cleared)| {
                    *cleared && Retained::as_ptr(root) == Retained::as_ptr(&t)
                })
            }) {
                return None;
            }
        }
    }
    Some(loads)
}
