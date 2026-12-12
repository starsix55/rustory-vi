use super::*;

pub(super) struct MaskUses {
    unused: Set<(Value, usize)>,
    reads: Map<Value, Vec<(usize, usize)>>,
    // Source value -> (destination block, phi value, incoming edge).
    relays: Map<Value, Vec<(usize, Value, usize)>>,
}

/// Incoming SGPR bits that cannot reach an observable use. A same-block
/// AND with EXEC discards the bits of lanes excluded from that edge's EXEC.
/// A conditional vector select reads the predicate bit only in active lanes.
/// A phi that forwards the value also needs it unless the outgoing edge
/// excludes those lanes or that phi itself discards the incoming bits.
impl Lower<'_> {
    pub(super) fn unused_mask_input(&self, block: usize, edge: usize, value: Value) -> bool {
        if self
            .phi_at
            .get(&value)
            .is_some_and(|&(pb, pi)| {
                matches!(self.x.p.blocks[pb].phis[pi].reg, Reg::S(s) if s == EXEC || s == EXEC + 1)
            })
        {
            return false;
        }
        let uses = self.mask_uses.get_or_init(|| self.mask_uses());
        if uses.unused.contains(&(value, edge)) {
            return true;
        }

        // Keep this particular incoming edge's lane conditions through later
        // joins. A predicate defined inside a loop can change on the next
        // iteration, so only carry conditions fixed for the invocation.
        if uses.reads.contains_key(&value) {
            return false;
        }
        let p = self.x.p;
        let origin = self.lane_edge(p.blocks[block].preds[edge], block);
        let mut checked = Set::default();
        for &(condition, _) in &origin {
            for atom in self.x.st.bools.support(condition) {
                let v = match atom {
                    Atom::Constant(_) | Atom::HostBranch(_) => continue,
                    Atom::Lane(v)
                    | Atom::Uniform(v)
                    | Atom::Phi(v)
                    | Atom::Opaque(v)
                    | Atom::Split(v)
                    | Atom::Quad(v) => v,
                };
                let defined = self
                    .phi_at
                    .get(&v)
                    .map(|&(b, _)| b)
                    .or_else(|| self.def_block.get(&v).copied());
                match defined {
                    Some(b) if checked.insert(b) && self.on_cycle(b) => return false,
                    None if !p.inputs.iter().any(|&(_, input)| input == v) => return false,
                    _ => {}
                }
            }
        }

        // Every use reached along a compatible edge needs the value. Following
        // only phi arguments makes this a per-value walk even for cyclic SSA.
        let mut pending = vec![value];
        let mut seen = Set::default();
        while let Some(v) = pending.pop() {
            if !seen.insert(v) {
                continue;
            }
            if uses.reads.contains_key(&v) {
                return false;
            }
            for &(next, result, edge) in uses.relays.get(&v).into_iter().flatten() {
                let mut conditions = self.lane_edge(p.blocks[next].preds[edge], next);
                conditions.extend_from_slice(&origin);
                if self.x.st.bools.meet(&conditions) {
                    pending.push(result);
                }
            }
        }
        true
    }

    fn mask_uses(&self) -> MaskUses {
        let (p, st) = (self.x.p, self.x.st);
        let mut reads: Map<Value, Vec<(usize, usize)>> = Map::default();
        let mut uses: Map<Value, Vec<(usize, Value, usize)>> = Map::default();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, value) in &inst.reads {
                    reads.entry(value).or_default().push((b, i));
                }
            }
            for phi in &block.phis {
                for (edge, &arg) in phi.args.iter().enumerate() {
                    uses.entry(arg).or_default().push((b, phi.value, edge));
                }
            }
        }

        let mut unused = Set::default();
        let mut required_by: Map<(Value, usize), Vec<(Value, usize)>> = Map::default();
        let mut regions = Map::default();
        let mut single_visit = |b: usize, end: usize| {
            *regions.entry((b, end)).or_insert_with(|| {
                b <= end
                    && (b + 1..=end).all(|at| {
                        let preds = &p.blocks[at].preds;
                        !preds.is_empty() && preds.iter().all(|&q| b <= q && q < at)
                    })
            })
        };
        let mut cyclic = vec![None; p.blocks.len()];
        struct SpillTraceCtx<'r> {
            p: &'r crate::ir::Program,
            reads: &'r crate::structure::Map<Value, Vec<(usize, usize)>>,
            vgpr_phis: crate::structure::Map<Value, Vec<(usize, usize, usize)>>,
            sgpr_phis: crate::structure::Map<Value, Vec<(usize, usize, usize)>>,
        }

        impl<'r> SpillTraceCtx<'r> {
            fn new(
                p: &'r crate::ir::Program,
                reads: &'r crate::structure::Map<Value, Vec<(usize, usize)>>,
            ) -> Self {
                let mut vgpr_phis: crate::structure::Map<Value, Vec<(usize, usize, usize)>> =
                    Default::default();
                let mut sgpr_phis: crate::structure::Map<Value, Vec<(usize, usize, usize)>> =
                    Default::default();
                for (jb, block) in p.blocks.iter().enumerate() {
                    for (ji, phi) in block.phis.iter().enumerate() {
                        let map = match phi.reg {
                            Reg::V(_) => &mut vgpr_phis,
                            Reg::S(_) => &mut sgpr_phis,
                            _ => continue,
                        };
                        for (je, &arg) in phi.args.iter().enumerate() {
                            map.entry(arg).or_default().push((jb, ji, je));
                        }
                    }
                }
                Self { p, reads, vgpr_phis, sgpr_phis }
            }
        }

        #[derive(Clone, Copy)]
        struct LdsWriteInfo {
            block: usize,
            inst_idx: usize,
            data_val: Value,
        }

        fn push_edge_wave_facts(
            emit: &super::Lower<'_>,
            q: usize,
            next: usize,
            facts: &mut Vec<(crate::structure::Bool, bool)>,
        ) {
            let (p, st) = (emit.x.p, emit.x.st);
            if let crate::ir::Exit::Branch { taken, not_taken } = p.blocks[q].exit
                && taken != not_taken
                && let Some(br) = p.blocks[q].insts.last()
            {
                let empties = (br.name() == "s_cbranch_execz" && next == taken)
                    || (br.name() == "s_cbranch_execnz" && next == not_taken);
                if empties
                    && let Some(ev) = br.read(Reg::S(EXEC))
                    && let Some(&m) = st.masks.get(&ev)
                {
                    facts.push((m, false));
                }
            }
            if let crate::structure::LaneExit::Branch { when, taken, not_taken } = st.exits[q]
                && taken != not_taken
                && st
                    .bools
                    .support(when)
                    .iter()
                    .all(|a| matches!(a, crate::structure::Atom::Uniform(_)))
            {
                facts.push((when, taken == next));
            }
        }

        fn collect_entry_wave_facts(
            emit: &super::Lower<'_>,
            pred: usize,
            b: usize,
        ) -> Vec<(crate::structure::Bool, bool)> {
            let p = emit.x.p;
            let mut facts = Vec::new();
            let (mut q, mut next) = (pred, b);
            for _ in 0..16 {
                push_edge_wave_facts(emit, q, next, &mut facts);
                if p.blocks[q].preds.len() != 1 {
                    break;
                }
                let prev = p.blocks[q].preds[0];
                if emit.rpo[prev] >= emit.rpo[q] {
                    break;
                }
                next = q;
                q = prev;
            }
            facts
        }

        fn collect_dead_paths(
            emit: &super::Lower<'_>,
            cur: usize,
            target: usize,
            b: usize,
            single_visit: &mut dyn FnMut(usize, usize) -> bool,
            lanes: &mut Vec<(crate::structure::Bool, bool)>,
            wave: &mut Vec<(crate::structure::Bool, bool)>,
            out: &mut Vec<Vec<(crate::structure::Bool, bool)>>,
        ) -> bool {
            if out.len() >= 32 {
                return false;
            }
            let st = emit.x.st;
            if cur == target {
                if st.bools.meet(lanes) {
                    return false;
                }
                if st.bools.meet(wave) {
                    out.push(wave.clone());
                }
                return true;
            }
            let succs: [Option<usize>; 2] = match emit.x.p.blocks[cur].exit {
                crate::ir::Exit::Jump(next) => [Some(next), None],
                crate::ir::Exit::Branch { taken, not_taken } => {
                    [Some(taken), (taken != not_taken).then_some(not_taken)]
                }
                crate::ir::Exit::End | crate::ir::Exit::Indirect => return false,
            };
            for succ in succs.into_iter().flatten() {
                if emit.rpo[succ] <= emit.rpo[cur] || emit.rpo[succ] > emit.rpo[target] {
                    continue;
                }
                if succ != target && !single_visit(b, succ) {
                    continue;
                }
                let old_l = lanes.len();
                let old_w = wave.len();
                lanes.extend(emit.lane_edge(cur, succ));
                push_edge_wave_facts(emit, cur, succ, wave);
                let ok = if !st.bools.meet(wave) {
                    true
                } else {
                    collect_dead_paths(emit, succ, target, b, single_visit, lanes, wave, out)
                };
                lanes.truncate(old_l);
                wave.truncate(old_w);
                if !ok {
                    return false;
                }
            }
            true
        }

        fn collect_wave_only_paths(
            emit: &super::Lower<'_>,
            cur: usize,
            target: usize,
            dom_root: usize,
            single_visit: &mut dyn FnMut(usize, usize) -> bool,
            wave: &mut Vec<(crate::structure::Bool, bool)>,
            out: &mut Vec<Vec<(crate::structure::Bool, bool)>>,
        ) -> bool {
            if out.len() >= 32 {
                return false;
            }
            let st = emit.x.st;
            if cur == target {
                if st.bools.meet(wave) {
                    out.push(wave.clone());
                }
                return true;
            }
            let succs: [Option<usize>; 2] = match emit.x.p.blocks[cur].exit {
                crate::ir::Exit::Jump(next) => [Some(next), None],
                crate::ir::Exit::Branch { taken, not_taken } => {
                    [Some(taken), (taken != not_taken).then_some(not_taken)]
                }
                crate::ir::Exit::End | crate::ir::Exit::Indirect => return false,
            };
            for succ in succs.into_iter().flatten() {
                if emit.rpo[succ] <= emit.rpo[cur] || emit.rpo[succ] > emit.rpo[target] {
                    continue;
                }
                if succ != target && !single_visit(dom_root, succ) {
                    continue;
                }
                let old_w = wave.len();
                push_edge_wave_facts(emit, cur, succ, wave);
                let ok = if !st.bools.meet(wave) {
                    true
                } else {
                    collect_wave_only_paths(emit, succ, target, dom_root, single_visit, wave, out)
                };
                wave.truncate(old_w);
                if !ok {
                    return false;
                }
            }
            true
        }

        fn vgpr_lane_dead(ctx: &SpillTraceCtx<'_>, start: Value, lane: u32) -> bool {
            let p = ctx.p;
            let mut work = vec![start];
            let mut seen = Vec::new();
            while let Some(v) = work.pop() {
                if seen.contains(&v) {
                    continue;
                }
                seen.push(v);
                for &(ub, ui) in ctx.reads.get(&v).map_or(&[][..], Vec::as_slice) {
                    let u_inst = &p.blocks[ub].insts[ui];
                    let crate::gfx10::Fields::Valu(uw) = &u_inst.fields else {
                        return false;
                    };
                    match (u_inst.name(), uw.dst, &uw.src[..]) {
                        (
                            "v_writelane_b32",
                            Some(Operand::Vector { reg: uvreg, dwords: 1 }),
                            [_, ulane_op],
                        ) if u_inst.reads.iter().filter(|r| r.1 == v).all(|r| r.0 == Reg::V(uvreg)) => {
                            let Some(ulane) = crate::resource::lane_of(*ulane_op, p.wave64) else {
                                return false;
                            };
                            if ulane != lane {
                                let Some(next_v) = u_inst.write(Reg::V(uvreg)) else {
                                    return false;
                                };
                                work.push(next_v);
                            }
                        }
                        (
                            "v_readlane_b32",
                            Some(Operand::Scalar { code: sd_reg, dwords: 1 }),
                            [Operand::Vector { reg: rvreg, dwords: 1 }, rlane_op],
                        ) if sd_reg != crate::gfx10::NULL
                            && u_inst.read(Reg::V(*rvreg)) == Some(v)
                            && u_inst.reads.iter().filter(|r| r.1 == v).all(|r| r.0 == Reg::V(*rvreg)) =>
                        {
                            let Some(rlane) = crate::resource::lane_of(*rlane_op, p.wave64) else {
                                return false;
                            };
                            if rlane == lane {
                                return false;
                            }
                        }
                        _ => return false,
                    }
                }
                for &(jb, ji, _) in ctx.vgpr_phis.get(&v).map_or(&[][..], Vec::as_slice) {
                    work.push(p.blocks[jb].phis[ji].value);
                }
            }
            true
        }

        fn trace_vgpr_respill(
            emit: &super::Lower<'_>,
            b: usize,
            vdst: Value,
            lane: u32,
            from_b: usize,
            wave_facts: &[(crate::structure::Bool, bool)],
            ctx: &SpillTraceCtx<'_>,
            single_visit: &mut dyn FnMut(usize, usize) -> bool,
            cyclic: &mut [Option<bool>],
            depth: u8,
        ) -> bool {
            if depth >= 4 {
                return false;
            }
            let p = ctx.p;
            let mut work = vec![vdst];
            let mut seen = Vec::new();
            while let Some(v) = work.pop() {
                if seen.contains(&v) {
                    continue;
                }
                seen.push(v);
                for &(ub, ui) in ctx.reads.get(&v).map_or(&[][..], Vec::as_slice) {
                    let u_inst = &p.blocks[ub].insts[ui];
                    let crate::gfx10::Fields::Valu(uw) = &u_inst.fields else {
                        return false;
                    };
                    match (u_inst.name(), uw.dst, &uw.src[..]) {
                        (
                            "v_writelane_b32",
                            Some(Operand::Vector { reg: uvreg, dwords: 1 }),
                            [_, ulane_op],
                        ) => {
                            if !u_inst.reads.iter().filter(|r| r.1 == v).all(|r| r.0 == Reg::V(uvreg)) {
                                return false;
                            }
                            let Some(ulane) = crate::resource::lane_of(*ulane_op, p.wave64) else {
                                return false;
                            };
                            if ulane != lane {
                                let Some(next_v) = u_inst.write(Reg::V(uvreg)) else {
                                    return false;
                                };
                                work.push(next_v);
                            }
                        }
                        (
                            "v_readlane_b32",
                            Some(Operand::Scalar { code: sd_reg, dwords: 1 }),
                            [Operand::Vector { reg: rvreg, dwords: 1 }, rlane_op],
                        ) if sd_reg != crate::gfx10::NULL
                            && u_inst.read(Reg::V(*rvreg)) == Some(v) =>
                        {
                            let Some(rlane) = crate::resource::lane_of(*rlane_op, p.wave64) else {
                                return false;
                            };
                            if rlane != lane {
                                continue;
                            }
                            if ub == from_b
                                || emit.rpo[ub] <= emit.rpo[from_b]
                                || !single_visit(b, ub)
                                || *cyclic[b].get_or_insert_with(|| emit.on_cycle(b))
                            {
                                return false;
                            }
                            let Some(sd_val) = u_inst.write(Reg::S(sd_reg)) else {
                                return false;
                            };
                            if !sgpr_readlane_killed(
                                emit,
                                b,
                                sd_val,
                                ub,
                                wave_facts,
                                ctx,
                                single_visit,
                                cyclic,
                                depth + 1,
                            ) {
                                let mut w_conds = wave_facts.to_vec();
                                let mut dead_waves = Vec::new();
                                if !collect_wave_only_paths(
                                    emit,
                                    from_b,
                                    ub,
                                    b,
                                    single_visit,
                                    &mut w_conds,
                                    &mut dead_waves,
                                ) {
                                    return false;
                                }
                                if !dead_waves.iter().all(|wf| {
                                    sgpr_readlane_killed(
                                        emit,
                                        b,
                                        sd_val,
                                        ub,
                                        wf,
                                        ctx,
                                        single_visit,
                                        cyclic,
                                        depth + 1,
                                    )
                                }) {
                                    return false;
                                }
                            }
                        }
                        _ => return false,
                    }
                }
                for &(jb, ji, je) in ctx.vgpr_phis.get(&v).map_or(&[][..], Vec::as_slice) {
                    let phi_v = p.blocks[jb].phis[ji].value;
                    if vgpr_lane_dead(ctx, phi_v, lane) {
                        continue;
                    }
                    let jpred = p.blocks[jb].preds[je];
                    if jb == from_b
                        || emit.rpo[jb] <= emit.rpo[from_b]
                        || !single_visit(b, jb)
                        || *cyclic[b].get_or_insert_with(|| emit.on_cycle(b))
                        || emit.rpo[jpred] >= emit.rpo[jb]
                    {
                        return false;
                    }
                    work.push(phi_v);
                }
            }
            true
        }

        fn sgpr_readlane_killed(
            emit: &super::Lower<'_>,
            b: usize,
            s_val: Value,
            rb: usize,
            wave_facts: &[(crate::structure::Bool, bool)],
            ctx: &SpillTraceCtx<'_>,
            single_visit: &mut dyn FnMut(usize, usize) -> bool,
            cyclic: &mut [Option<bool>],
            depth: u8,
        ) -> bool {
            let (p, st) = (ctx.p, emit.x.st);
            let mut work = vec![(s_val, rb, 0u8)];
            let mut seen = Vec::new();
            while let Some((cur, from_b, phi_depth)) = work.pop() {
                if seen.contains(&cur) {
                    continue;
                }
                seen.push(cur);
                for &(cb, ci) in ctx.reads.get(&cur).map_or(&[][..], Vec::as_slice) {
                    if cb != from_b && emit.rpo[cb] < emit.rpo[from_b] {
                        return false;
                    }
                    let c_inst = &p.blocks[cb].insts[ci];
                    if c_inst.name() == "v_writelane_b32"
                        && (cb == b || (emit.rpo[cb] >= emit.rpo[from_b] && single_visit(b, cb) && !*cyclic[b].get_or_insert_with(|| emit.on_cycle(b))))
                        && let crate::gfx10::Fields::Valu(w) = &c_inst.fields
                        && let (Some(Operand::Vector { reg: vreg, dwords: 1 }), [val_op, lane_op]) =
                            (w.dst, &w.src[..])
                        && let Operand::Scalar { code, .. } = val_op
                        && *code != crate::gfx10::NULL
                        && c_inst.read(Reg::S(*code)) == Some(cur)
                        && c_inst.reads.iter().filter(|r| r.1 == cur).count() == 1
                        && let Some(next_lane) = crate::resource::lane_of(*lane_op, p.wave64)
                        && let Some(next_vdst) = c_inst.write(Reg::V(vreg))
                    {
                        if trace_vgpr_respill(
                            emit,
                            b,
                            next_vdst,
                            next_lane,
                            cb,
                            wave_facts,
                            ctx,
                            single_visit,
                            cyclic,
                            depth + 1,
                        ) {
                            continue;
                        }
                        if cb != rb && cb != b && single_visit(rb, cb) {
                            let mut wf_cb = wave_facts.to_vec();
                            let mut cb_waves = Vec::new();
                            if collect_wave_only_paths(
                                emit,
                                rb,
                                cb,
                                rb,
                                single_visit,
                                &mut wf_cb,
                                &mut cb_waves,
                            ) && cb_waves.iter().all(|wf| {
                                trace_vgpr_respill(
                                    emit,
                                    b,
                                    next_vdst,
                                    next_lane,
                                    cb,
                                    wf,
                                    ctx,
                                    single_visit,
                                    cyclic,
                                    depth + 1,
                                )
                            }) {
                                continue;
                            }
                        }
                        return false;
                    }
                    let and_with_exec = matches!(c_inst.name(), "s_and_b32" | "s_and_b64")
                        && c_inst.read(Reg::S(EXEC)).is_some()
                        && c_inst
                            .reads
                            .iter()
                            .filter(|&&(_, rv)| rv == cur)
                            .all(|&(r, _)| !matches!(r, Reg::S(s) if s == EXEC || s == EXEC + 1));
                    if !and_with_exec && !filtered_by_exec(c_inst, cur, cb == from_b) {
                        return false;
                    }
                    let Some(c_exec) = c_inst.read(Reg::S(EXEC)) else {
                        return false;
                    };
                    let Some(&e_c) = st.masks.get(&c_exec) else {
                        return false;
                    };
                    let mut conds = wave_facts.to_vec();
                    conds.push((e_c, true));
                    if st.bools.meet(&conds) {
                        return false;
                    }
                }
                for &(jb, ji, _je) in ctx.sgpr_phis.get(&cur).map_or(&[][..], Vec::as_slice) {
                    if phi_depth >= 4 || jb == from_b || emit.rpo[jb] <= emit.rpo[from_b] {
                        return false;
                    }
                    work.push((p.blocks[jb].phis[ji].value, jb, phi_depth + 1));
                }
            }
            true
        }

        fn spill_excluded(
            emit: &super::Lower<'_>,
            b: usize,
            pred: usize,
            phi_val: Value,
            bb: usize,
            i: usize,
            ctx: &SpillTraceCtx<'_>,
            single_visit: &mut dyn FnMut(usize, usize) -> bool,
            cyclic: &mut [Option<bool>],
        ) -> bool {
            if bb != b && (!single_visit(b, bb) || *cyclic[b].get_or_insert_with(|| emit.on_cycle(b))) {
                return false;
            }
            let p = ctx.p;
            let inst = &p.blocks[bb].insts[i];
            if inst.name() != "v_writelane_b32" {
                return false;
            }
            let crate::gfx10::Fields::Valu(w) = &inst.fields else {
                return false;
            };
            let (Some(Operand::Vector { reg: vreg, dwords: 1 }), [val_op, lane_op]) =
                (w.dst, &w.src[..])
            else {
                return false;
            };
            let Operand::Scalar { code, .. } = val_op else {
                return false;
            };
            if *code == crate::gfx10::NULL
                || inst.read(Reg::S(*code)) != Some(phi_val)
                || inst.reads.iter().filter(|r| r.1 == phi_val).count() != 1
            {
                return false;
            }
            let Some(lane) = crate::resource::lane_of(*lane_op, p.wave64) else {
                return false;
            };
            let Some(vdst) = inst.write(Reg::V(vreg)) else {
                return false;
            };
            let init_wave = collect_entry_wave_facts(emit, pred, b);
            let mut work = vec![vdst];
            let mut seen = Vec::new();
            while let Some(v) = work.pop() {
                if seen.contains(&v) {
                    continue;
                }
                seen.push(v);
                for &(ub, ui) in ctx.reads.get(&v).map_or(&[][..], Vec::as_slice) {
                    let u_inst = &p.blocks[ub].insts[ui];
                    let crate::gfx10::Fields::Valu(uw) = &u_inst.fields else {
                        return false;
                    };
                    match (u_inst.name(), uw.dst, &uw.src[..]) {
                        (
                            "v_writelane_b32",
                            Some(Operand::Vector { reg: uvreg, dwords: 1 }),
                            [_, ulane_op],
                        ) => {
                            if !u_inst.reads.iter().filter(|r| r.1 == v).all(|r| r.0 == Reg::V(uvreg)) {
                                return false;
                            }
                            let Some(ulane) = crate::resource::lane_of(*ulane_op, p.wave64) else {
                                return false;
                            };
                            if ulane != lane {
                                let Some(next_v) = u_inst.write(Reg::V(uvreg)) else {
                                    return false;
                                };
                                work.push(next_v);
                            }
                        }
                        (
                            "v_readlane_b32",
                            Some(Operand::Scalar { code: sd_reg, dwords: 1 }),
                            [Operand::Vector { reg: rvreg, dwords: 1 }, rlane_op],
                        ) if sd_reg != crate::gfx10::NULL
                            && u_inst.read(Reg::V(*rvreg)) == Some(v) =>
                        {
                            let Some(rlane) = crate::resource::lane_of(*rlane_op, p.wave64) else {
                                return false;
                            };
                            if rlane != lane {
                                continue;
                            }
                            if ub == b
                                || !single_visit(b, ub)
                                || *cyclic[b].get_or_insert_with(|| emit.on_cycle(b))
                            {
                                return false;
                            }
                            let Some(sd_val) = u_inst.write(Reg::S(sd_reg)) else {
                                return false;
                            };
                            let mut l_conds = emit.lane_edge(pred, b);
                            let mut w_conds = init_wave.clone();
                            let mut dead_waves = Vec::new();
                            if !collect_dead_paths(
                                emit,
                                b,
                                ub,
                                b,
                                single_visit,
                                &mut l_conds,
                                &mut w_conds,
                                &mut dead_waves,
                            ) {
                                return false;
                            }
                            if !dead_waves.iter().all(|wf| {
                                sgpr_readlane_killed(
                                    emit,
                                    b,
                                    sd_val,
                                    ub,
                                    wf,
                                    ctx,
                                    single_visit,
                                    cyclic,
                                    0,
                                )
                            }) {
                                return false;
                            }
                        }
                        _ => return false,
                    }
                }
                for &(jb, ji, je) in ctx.vgpr_phis.get(&v).map_or(&[][..], Vec::as_slice) {
                    let phi_v = p.blocks[jb].phis[ji].value;
                    if vgpr_lane_dead(ctx, phi_v, lane) {
                        continue;
                    }
                    let jpred = p.blocks[jb].preds[je];
                    if jb == b
                        || !single_visit(b, jb)
                        || *cyclic[b].get_or_insert_with(|| emit.on_cycle(b))
                        || emit.rpo[jpred] >= emit.rpo[jb]
                    {
                        return false;
                    }
                    work.push(phi_v);
                }
            }
            true
        }

        fn const_vgpr_u32(emit: &super::Lower<'_>, mut v: Value) -> Option<u32> {
            for _ in 0..8 {
                let def = emit.def_inst(v)?;
                let crate::gfx10::Fields::Valu(f) = &def.fields else {
                    return None;
                };
                if def.name() != "v_mov_b32"
                    || f.neg != 0
                    || f.abs != 0
                    || f.opsel != 0
                    || f.sdwa.is_some()
                    || f.dpp.is_some()
                {
                    return None;
                }
                let op = *f.src.first()?;
                if let Some(k) = super::scalar_constant(op) {
                    return Some(k);
                }
                if let Operand::Vector { reg, dwords: 1 } = op {
                    v = def.read(Reg::V(reg))?;
                    continue;
                }
                return None;
            }
            None
        }

        fn build_lds_writers(emit: &super::Lower<'_>) -> Option<Vec<Option<LdsWriteInfo>>> {
            let mut slots = vec![None; 16];
            let mut conflicted = [false; 16];
            for (b, block) in emit.x.p.blocks.iter().enumerate() {
                for (i, inst) in block.insts.iter().enumerate() {
                    let is_ds = matches!(inst.fields, crate::gfx10::Fields::Ds { gds: false, .. });
                    let is_flat_lds =
                        matches!(inst.fields, crate::gfx10::Fields::Flat { lds: true, .. });
                    if !is_ds && !is_flat_lds {
                        continue;
                    }
                    let n = inst.name();
                    if is_ds
                        && (n.starts_with("ds_read")
                            || n.starts_with("ds_swizzle")
                            || n.contains("permute"))
                    {
                        continue;
                    }
                    let crate::gfx10::Fields::Ds {
                        addr: Some(Operand::Vector { reg: ar, dwords: 1 }),
                        data,
                        offset0,
                        offset1,
                        gds: false,
                        ..
                    } = &inst.fields
                    else {
                        return None;
                    };
                    if n != "ds_write_b32" || data.len() != 1 {
                        return None;
                    }
                    let base = inst.read(Reg::V(*ar)).and_then(|av| const_vgpr_u32(emit, av))?;
                    let byte_off = base.checked_add((u32::from(*offset1) << 8) | u32::from(*offset0))?;
                    if byte_off >= 64 || byte_off % 4 != 0 {
                        return None;
                    }
                    let Operand::Vector { reg: dr, dwords: 1 } = data[0] else {
                        return None;
                    };
                    let data_val = inst.read(Reg::V(dr))?;
                    let slot = (byte_off / 4) as usize;
                    if slots[slot].is_some() || conflicted[slot] {
                        conflicted[slot] = true;
                        slots[slot] = None;
                    } else {
                        slots[slot] = Some(LdsWriteInfo { block: b, inst_idx: i, data_val });
                    }
                }
            }
            Some(slots)
        }

        fn max_u32(emit: &super::Lower<'_>, v: Value, depth: u8) -> Option<u32> {
            if depth > 16 {
                return None;
            }
            let def = emit.def_inst(v)?;
            let crate::gfx10::Fields::Sop { src, .. } = &def.fields else {
                return None;
            };
            let op_max = |op: Operand| -> Option<u32> {
                super::scalar_constant(op).or_else(|| match op {
                    Operand::Scalar { code, .. } if code != crate::gfx10::NULL => {
                        def.read(Reg::S(code)).and_then(|x| max_u32(emit, x, depth + 1))
                    }
                    _ => None,
                })
            };
            match (def.name(), src.as_slice()) {
                ("s_mov_b32", [a]) => op_max(*a),
                ("s_and_b32", [a, b]) => match (op_max(*a), op_max(*b)) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x),
                    (None, None) => None,
                },
                ("s_add_u32", [a, b]) => op_max(*a)?.checked_add(op_max(*b)?),
                ("s_min_u32", [a, b]) => match (op_max(*a), op_max(*b)) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x),
                    (None, None) => None,
                },
                ("s_lshl_b32", [a, sh]) => {
                    let s = super::scalar_constant(*sh)?;
                    (s < 32).then(|| op_max(*a)?.checked_shl(s)).flatten()
                }
                ("s_bfe_u32", [_a, bits]) => {
                    let k = super::scalar_constant(*bits)?;
                    let width = (k >> 16) & 0x7f;
                    if width == 0 {
                        Some(0)
                    } else if width < 32 {
                        Some((1u32 << width) - 1)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }

        fn is_bounded_tid(emit: &super::Lower<'_>, tid: Value) -> bool {
            let is_mbcnt_lo = |v: Value| -> bool {
                let Some(inst) = emit.def_inst(v) else {
                    return false;
                };
                if inst.name() != "v_mbcnt_lo_u32_b32" {
                    return false;
                }
                let crate::gfx10::Fields::Valu(f) = &inst.fields else {
                    return false;
                };
                if f.neg != 0 || f.abs != 0 || f.opsel != 0 || f.sdwa.is_some() || f.dpp.is_some() {
                    return false;
                }
                let [s0, s1] = f.src.as_slice() else {
                    return false;
                };
                if super::scalar_constant(*s0) != Some(u32::MAX) {
                    return false;
                }
                match *s1 {
                    Operand::Scalar { code, .. } if code != crate::gfx10::NULL => inst
                        .read(Reg::S(code))
                        .and_then(|v| max_u32(emit, v, 0))
                        .is_some_and(|m| m <= 0x1000_0000),
                    _ => super::scalar_constant(*s1).is_some_and(|m| m <= 0x1000_0000),
                }
            };
            if !emit.x.p.wave64 {
                return is_mbcnt_lo(tid);
            }
            let Some(inst) = emit.def_inst(tid) else {
                return false;
            };
            if inst.name() != "v_mbcnt_hi_u32_b32" {
                return false;
            }
            let crate::gfx10::Fields::Valu(f) = &inst.fields else {
                return false;
            };
            if f.neg != 0 || f.abs != 0 || f.opsel != 0 || f.sdwa.is_some() || f.dpp.is_some() {
                return false;
            }
            let [s0, Operand::Vector { reg, dwords: 1 }] = f.src.as_slice() else {
                return false;
            };
            super::scalar_constant(*s0) == Some(u32::MAX)
                && inst.read(Reg::V(*reg)).is_some_and(is_mbcnt_lo)
        }

        fn is_wave0_guarded(emit: &super::Lower<'_>, b: usize, _i: usize, exec_val: Value) -> bool {
            let p = emit.x.p;
            let Some(exec_def) = emit.def_inst(exec_val) else {
                return false;
            };
            let is_one = exec_def.name() == "s_mov_b64"
                && matches!(exec_def.fields, crate::gfx10::Fields::Sop { ref src, .. }
                    if src.len() == 1 && super::scalar_constant(src[0]) == Some(1));
            if !is_one || p.blocks[b].preds.len() != 1 {
                return false;
            }
            let q = p.blocks[b].preds[0];
            let crate::ir::Exit::Branch { taken, not_taken } = p.blocks[q].exit else {
                return false;
            };
            if taken == not_taken || b != not_taken {
                return false;
            }
            let Some(br) = p.blocks[q].insts.last() else {
                return false;
            };
            if br.name() != "s_cbranch_scc1" {
                return false;
            }
            let Some(scc_def) = br.read(Reg::Scc).and_then(|v| emit.def_inst(v)) else {
                return false;
            };
            let crate::gfx10::Fields::Sop { src, .. } = &scc_def.fields else {
                return false;
            };
            scc_def.name() == "s_and_b32"
                && src.iter().any(|op| super::scalar_constant(*op) == Some(0x0f00_0000))
                && src.iter().any(|op| {
                    matches!(*op, Operand::Scalar { code, .. } if code != crate::gfx10::NULL
                        && scc_def.read(Reg::S(code)).is_some_and(|sv| {
                            emit.def_inst(sv).is_none()
                                && !emit.phi_at.contains_key(&sv)
                                && scc_def.reads.iter().any(|&(r, v)| r == Reg::S(3) && v == sv)
                        }))
                })
        }

        fn is_wg_uniform(
            emit: &super::Lower<'_>,
            v: Value,
            slots: &[Option<LdsWriteInfo>],
            seen: &mut Vec<Value>,
        ) -> bool {
            if seen.contains(&v) {
                return true;
            }
            seen.push(v);
            let res = (|| -> bool {
                let p = emit.x.p;
                if let Some(&(pb, pi)) = emit.phi_at.get(&v) {
                    let phi = &p.blocks[pb].phis[pi];
                    if !matches!(phi.reg, Reg::S(c) if c != EXEC && c != EXEC + 1 && c != crate::ir::VCC && c != crate::ir::VCC + 1) {
                        return false;
                    }
                    if phi.args.len() != 2 {
                        return false;
                    }
                    let mut split_checked = false;
                    for &pr in &p.blocks[pb].preds {
                        let mut cur = pr;
                        for _ in 0..8 {
                            if let crate::ir::Exit::Branch { .. } = p.blocks[cur].exit {
                                let Some(br) = p.blocks[cur].insts.last() else {
                                    return false;
                                };
                                if matches!(br.name(), "s_cbranch_scc0" | "s_cbranch_scc1")
                                    && br.read(Reg::Scc).is_some_and(|s| is_wg_uniform(emit, s, slots, seen))
                                {
                                    split_checked = true;
                                }
                                break;
                            }
                            if p.blocks[cur].preds.len() != 1 {
                                break;
                            }
                            let up = p.blocks[cur].preds[0];
                            if emit.rpo[up] >= emit.rpo[cur] {
                                break;
                            }
                            cur = up;
                        }
                    }
                    return split_checked && phi.args.iter().all(|&a| is_wg_uniform(emit, a, slots, seen));
                }
                let Some(def) = emit.def_inst(v) else {
                    return def_is_uniform_entry(emit, v);
                };
                let op_u = |op: Operand, seen: &mut Vec<Value>| -> bool {
                    if super::scalar_constant(op).is_some() {
                        return true;
                    }
                    match op {
                        Operand::Scalar { code: crate::gfx10::NULL, .. } => true,
                        Operand::Scalar { code, dwords } if code != EXEC && code != EXEC + 1 && code != crate::ir::VCC && code != crate::ir::VCC + 1 => {
                            (0..dwords).all(|k| {
                                def.read(Reg::S(code + k))
                                    .is_some_and(|x| is_wg_uniform(emit, x, slots, seen))
                            })
                        }
                        Operand::Const(253) => {
                            def.read(Reg::Scc).is_some_and(|x| is_wg_uniform(emit, x, slots, seen))
                        }
                        _ => false,
                    }
                };
                match &def.fields {
                    crate::gfx10::Fields::Sop { src, .. } => {
                        let n = def.name();
                        n.starts_with("s_")
                            && !n.contains("read")
                            && !n.contains("atomic")
                            && !n.contains("getreg")
                            && !n.contains("memtime")
                            && def.reads.iter().all(|&(r, x)| {
                                matches!(r, Reg::Scc)
                                    || (matches!(r, Reg::S(c) if c != EXEC && c != EXEC + 1 && c != crate::ir::VCC && c != crate::ir::VCC + 1)
                                        && is_wg_uniform(emit, x, slots, seen))
                            })
                            && src.iter().all(|&op| op_u(op, seen))
                    }
                    crate::gfx10::Fields::Smem { base, soffset, .. } => {
                        op_u(*base, seen) && op_u(*soffset, seen)
                    }
                    crate::gfx10::Fields::Valu(f) if def.name() == "v_readfirstlane_b32" => {
                        let [Operand::Vector { reg, dwords: 1 }] = f.src.as_slice() else {
                            return false;
                        };
                        def.read(Reg::V(*reg))
                            .is_some_and(|vx| is_wg_uniform_vgpr(emit, vx, slots, seen))
                    }
                    _ => false,
                }
            })();
            seen.pop();
            res
        }

        fn def_is_uniform_entry(emit: &super::Lower<'_>, v: Value) -> bool {
            let p = emit.x.p;
            let mut found = false;
            for block in &p.blocks {
                for inst in &block.insts {
                    for &(r, rv) in &inst.reads {
                        if rv == v {
                            if !matches!(r, Reg::S(c) if c < 40 && c != 3) {
                                return false;
                            }
                            found = true;
                        }
                    }
                }
            }
            found
        }

        fn wave0_broadcast_slot(emit: &super::Lower<'_>, v: Value, slots: &[Option<LdsWriteInfo>]) -> Option<usize> {
            let def = emit.def_inst(v)?;
            let crate::gfx10::Fields::Ds {
                addr: Some(Operand::Vector { reg: ar, dwords: 1 }),
                offset0,
                offset1,
                gds: false,
                ..
            } = &def.fields
            else {
                return None;
            };
            if def.name() != "ds_read_b32" {
                return None;
            }
            let base = def.read(Reg::V(*ar)).and_then(|av| const_vgpr_u32(emit, av))?;
            let byte_off = base.checked_add((u32::from(*offset1) << 8) | u32::from(*offset0))?;
            if byte_off >= 64 || byte_off % 4 != 0 {
                return None;
            }
            let slot = (byte_off / 4) as usize;
            let w = slots[slot]?;
            let w_exec = emit.x.p.blocks[w.block].insts[w.inst_idx].read(Reg::S(EXEC))?;
            is_wave0_guarded(emit, w.block, w.inst_idx, w_exec).then_some(slot)
        }

        fn is_wg_uniform_vgpr(
            emit: &super::Lower<'_>,
            v: Value,
            slots: &[Option<LdsWriteInfo>],
            seen: &mut Vec<Value>,
        ) -> bool {
            if let Some(&(pb, pi)) = emit.phi_at.get(&v) {
                let args = &emit.x.p.blocks[pb].phis[pi].args;
                let Some(slot) = args.iter().find_map(|&a| wave0_broadcast_slot(emit, a, slots)) else {
                    return false;
                };
                let w = slots[slot].expect("validated slot");
                return args.iter().all(|&a| {
                    a == w.data_val || wave0_broadcast_slot(emit, a, slots) == Some(slot)
                });
            }
            let Some(def) = emit.def_inst(v) else {
                return false;
            };
                    match &def.fields {
                        crate::gfx10::Fields::Valu(f)
                            if f.sdwa.is_none()
                                && f.dpp.is_none()
                                && matches!(
                                    def.name(),
                                    "v_mov_b32" | "v_cvt_f32_u32" | "v_rcp_f32" | "v_mul_f32" | "v_cvt_u32_f32"
                                ) =>
                        {
                            f.src.iter().all(|&op| match op {
                                Operand::Scalar { code, .. } if code != crate::gfx10::NULL => def
                                    .read(Reg::S(code))
                                    .is_some_and(|x| is_wg_uniform(emit, x, slots, seen)),
                                Operand::Vector { reg, dwords: 1 } => def
                                    .read(Reg::V(reg))
                                    .is_some_and(|x| is_wg_uniform_vgpr(emit, x, slots, seen)),
                                _ => super::scalar_constant(op).is_some(),
                            })
                        }
                        crate::gfx10::Fields::Buffer {
                            addr: Operand::Vector { reg: ar, dwords: 1 },
                            rsrc: Operand::Scalar { code: rr, dwords: 4 },
                            soffset,
                            tfe: false,
                            lds: false,
                            ..
                        } if def.name().starts_with("buffer_load") => {
                            def.read(Reg::V(*ar))
                                .is_some_and(|av| is_wg_uniform_vgpr(emit, av, slots, seen))
                                && (0..4).all(|k| {
                                    def.read(Reg::S(*rr + k))
                                        .is_some_and(|rv| is_wg_uniform(emit, rv, slots, seen))
                                })
                                && match *soffset {
                                    Operand::Scalar { code, .. } if code != crate::gfx10::NULL => def
                                        .read(Reg::S(code))
                                        .is_some_and(|sv| is_wg_uniform(emit, sv, slots, seen)),
                                    op => super::scalar_constant(op).is_some(),
                                }
                        }
                        crate::gfx10::Fields::Ds {
                            addr: Some(Operand::Vector { reg: ar, dwords: 1 }),
                            offset0,
                            offset1,
                            gds: false,
                            ..
                        } if def.name() == "ds_read_b32" => {
                            let Some(base) = def.read(Reg::V(*ar)).and_then(|av| const_vgpr_u32(emit, av)) else {
                                return false;
                            };
                            let Some(byte_off) =
                                base.checked_add((u32::from(*offset1) << 8) | u32::from(*offset0))
                            else {
                                return false;
                            };
                            if byte_off >= 64 || byte_off % 4 != 0 {
                                return false;
                            }
                            let Some(w) = slots[(byte_off / 4) as usize] else {
                                return false;
                            };
                            let w_inst = &emit.x.p.blocks[w.block].insts[w.inst_idx];
                            let Some(w_exec) = w_inst.read(Reg::S(EXEC)) else {
                                return false;
                            };
                            is_wave0_guarded(emit, w.block, w.inst_idx, w_exec)
                                || is_wg_uniform_vgpr(emit, w.data_val, slots, seen)
                        }
                        _ => false,
                    }
        }

        fn le_count_a(
            emit: &super::Lower<'_>,
            v: Value,
            count_a: Value,
            slots: &[Option<LdsWriteInfo>],
            seen: &mut Vec<Value>,
        ) -> bool {
            if v == count_a {
                return true;
            }
            if seen.contains(&v) {
                return false;
            }
            seen.push(v);
            let res = (|| -> bool {
                if let Some(&(pb, pi)) = emit.phi_at.get(&v) {
                    return emit.x.p.blocks[pb].phis[pi]
                        .args
                        .iter()
                        .all(|&a| le_count_a(emit, a, count_a, slots, seen));
                }
                let Some(def) = emit.def_inst(v) else {
                    return false;
                };
                match &def.fields {
                    crate::gfx10::Fields::Sop { src, .. } if def.name() == "s_cselect_b32" => {
                        let [a, b] = src.as_slice() else {
                            return false;
                        };
                        [a, b].into_iter().all(|&op| {
                            super::scalar_constant(op) == Some(0)
                                || matches!(op, Operand::Scalar { code, .. } if code != crate::gfx10::NULL
                                    && def.read(Reg::S(code)).is_some_and(|x| le_count_a(emit, x, count_a, slots, seen)))
                        })
                    }
                    crate::gfx10::Fields::Sop { src, .. } if def.name() == "s_mov_b32" => {
                        let [op] = src.as_slice() else {
                            return false;
                        };
                        super::scalar_constant(*op) == Some(0)
                            || matches!(*op, Operand::Scalar { code, .. } if code != crate::gfx10::NULL
                                && def.read(Reg::S(code)).is_some_and(|x| le_count_a(emit, x, count_a, slots, seen)))
                    }
                    crate::gfx10::Fields::Valu(f) if def.name() == "v_readfirstlane_b32" => {
                        let [Operand::Vector { reg, dwords: 1 }] = f.src.as_slice() else {
                            return false;
                        };
                        let Some(vx) = def.read(Reg::V(*reg)) else {
                            return false;
                        };
                        let Some(rdef) = emit.def_inst(vx) else {
                            return false;
                        };
                        let crate::gfx10::Fields::Ds {
                            addr: Some(Operand::Vector { reg: ar, dwords: 1 }),
                            offset0,
                            offset1,
                            gds: false,
                            ..
                        } = &rdef.fields
                        else {
                            return false;
                        };
                        if rdef.name() != "ds_read_b32" {
                            return false;
                        }
                        let Some(base) = rdef.read(Reg::V(*ar)).and_then(|av| const_vgpr_u32(emit, av)) else {
                            return false;
                        };
                        let Some(byte_off) =
                            base.checked_add((u32::from(*offset1) << 8) | u32::from(*offset0))
                        else {
                            return false;
                        };
                        if byte_off >= 64 || byte_off % 4 != 0 {
                            return false;
                        }
                        let Some(w) = slots[(byte_off / 4) as usize] else {
                            return false;
                        };
                        let Some(wdef) = emit.def_inst(w.data_val) else {
                            return false;
                        };
                        let crate::gfx10::Fields::Valu(wf) = &wdef.fields else {
                            return false;
                        };
                        if wdef.name() != "v_mov_b32" || wf.sdwa.is_some() || wf.dpp.is_some() {
                            return false;
                        }
                        let [Operand::Scalar { code, .. }] = wf.src.as_slice() else {
                            return false;
                        };
                        *code != crate::gfx10::NULL
                            && wdef.read(Reg::S(*code)).is_some_and(|sv| le_count_a(emit, sv, count_a, slots, seen))
                    }
                    _ => false,
                }
            })();
            seen.pop();
            res
        }

        fn mesh_vertex_guard(
            emit: &super::Lower<'_>,
            b: usize,
            pred: usize,
            bb: usize,
            consumer_exec: Value,
            lds_writers: &mut Option<Option<Vec<Option<LdsWriteInfo>>>>,
        ) -> bool {
            if !matches!(emit.x.native.io, crate::native::StageIo::Ms(_)) || bb == b {
                return false;
            }
            let p = emit.x.p;
            let crate::ir::Exit::Branch { taken, not_taken } = p.blocks[pred].exit else {
                return false;
            };
            if taken != b || not_taken == b {
                return false;
            }
            let Some(br) = p.blocks[pred].insts.last() else {
                return false;
            };
            if br.name() != "s_cbranch_execz" {
                return false;
            }
            let Some(br_exec) = br.read(Reg::S(EXEC)) else {
                return false;
            };
            if emit.def_block.get(&br_exec) != Some(&pred) {
                return false;
            }
            let Some(cmpx1) = emit.def_inst(br_exec) else {
                return false;
            };
            if cmpx1.name() != "v_cmpx_gt_u32" {
                return false;
            }
            let crate::gfx10::Fields::Valu(cv1) = &cmpx1.fields else {
                return false;
            };
            if cv1.neg != 0
                || cv1.abs != 0
                || cv1.opsel != 0
                || cv1.sdwa.is_some()
                || cv1.dpp.is_some()
            {
                return false;
            }
            let [
                Operand::Scalar { code: ca_reg, .. },
                Operand::Vector { reg: tid1_reg, dwords: 1 },
            ] = cv1.src.as_slice()
            else {
                return false;
            };
            if *ca_reg == crate::gfx10::NULL {
                return false;
            }
            let (Some(count_a), Some(tid)) =
                (cmpx1.read(Reg::S(*ca_reg)), cmpx1.read(Reg::V(*tid1_reg)))
            else {
                return false;
            };
            if !is_bounded_tid(emit, tid)
                || !max_u32(emit, count_a, 0).is_some_and(|m| m < 0x8000_0000)
            {
                return false;
            }
            let Some(cmpx2) = emit.def_inst(consumer_exec) else {
                return false;
            };
            if !matches!(cmpx2.name(), "v_cmpx_gt_i32" | "v_cmpx_gt_u32") {
                return false;
            }
            let crate::gfx10::Fields::Valu(cv2) = &cmpx2.fields else {
                return false;
            };
            if cv2.neg != 0
                || cv2.abs != 0
                || cv2.opsel != 0
                || cv2.sdwa.is_some()
                || cv2.dpp.is_some()
            {
                return false;
            }
            let [
                Operand::Scalar { code: co_reg, .. },
                Operand::Vector { reg: tid2_reg, dwords: 1 },
            ] = cv2.src.as_slice()
            else {
                return false;
            };
            if *co_reg == crate::gfx10::NULL || cmpx2.read(Reg::V(*tid2_reg)) != Some(tid) {
                return false;
            }
            let Some(count_out) = cmpx2.read(Reg::S(*co_reg)) else {
                return false;
            };
            let Some(slots) = lds_writers.get_or_insert_with(|| build_lds_writers(emit)).as_deref() else {
                return false;
            };
            is_wg_uniform(emit, count_a, slots, &mut Vec::new())
                && le_count_a(emit, count_out, count_a, slots, &mut Vec::new())
        }

        let mut spill_ctx: Option<SpillTraceCtx<'_>> = None;
        let mut lds_writers: Option<Option<Vec<Option<LdsWriteInfo>>>> = None;
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                if !matches!(phi.reg, Reg::S(s) if s != EXEC && s != EXEC + 1) {
                    continue;
                }
                for (edge, &pred) in block.preds.iter().enumerate() {
                    let input = (phi.value, edge);
                    let excluded = reads.get(&phi.value).into_iter().flatten().all(|&(bb, i)| {
                        let inst = &p.blocks[bb].insts[i];
                        if !filtered_by_exec(inst, phi.value, bb == b) {
                            let ctx = spill_ctx.get_or_insert_with(|| SpillTraceCtx::new(p, &reads));
                            return spill_excluded(
                                self,
                                b,
                                pred,
                                phi.value,
                                bb,
                                i,
                                ctx,
                                &mut single_visit,
                                &mut cyclic,
                            );
                        }
                        if bb != b {
                            // Compare lane facts across blocks only within a single
                            // visit to this join. Reject back edges or outside entries.
                            if !single_visit(b, bb)
                                || *cyclic[b].get_or_insert_with(|| self.on_cycle(b))
                            {
                                return false;
                            }
                        }
                        let Some(exec) = inst.read(Reg::S(EXEC)) else {
                            return false;
                        };
                        let incoming_exec = self
                            .phi_at
                            .get(&exec)
                            .filter(|&&(pb, _)| pb == b)
                            .map_or(exec, |&(_, i)| block.phis[i].args[edge]);
                        let Some(&mask) = st.masks.get(&incoming_exec) else {
                            return false;
                        };
                        let mut lanes = self.lane_edge(pred, b);
                        lanes.push((mask, true));
                        if !st.bools.meet(&lanes) {
                            return true;
                        }
                        mesh_vertex_guard(self, b, pred, bb, exec, &mut lds_writers)
                    });
                    if !excluded {
                        continue;
                    }
                    unused.insert(input);
                    for &(next, value, next_edge) in uses.get(&phi.value).into_iter().flatten() {
                        let via = p.blocks[next].preds[next_edge];
                        if single_visit(b, via)
                            && !*cyclic[b].get_or_insert_with(|| self.on_cycle(b))
                        {
                            let mut lanes = self.lane_edge(pred, b);
                            lanes.extend(self.lane_edge(via, next));
                            if !st.bools.meet(&lanes) {
                                continue;
                            }
                        }
                        required_by
                            .entry((value, next_edge))
                            .or_default()
                            .push(input);
                    }
                }
            }
        }

        // Propagate every observable use backwards, including through
        // cycles. Each removed input enters the worklist once.
        let mut live: Vec<_> = required_by
            .keys()
            .filter(|k| !unused.contains(*k))
            .copied()
            .collect();
        while let Some(edge) = live.pop() {
            for &parent in required_by.get(&edge).into_iter().flatten() {
                if unused.remove(&parent) {
                    live.push(parent);
                }
            }
        }
        MaskUses {
            unused,
            reads,
            relays: uses,
        }
    }
}

/// Whether this instruction can observe the value only in EXEC's active bits.
fn filtered_by_exec(inst: &Inst, value: Value, same_block: bool) -> bool {
    match &inst.fields {
        Fields::Valu(v) if inst.name() == "v_cndmask_b32" => {
            let reads_value = |op: &Operand| {
                matches!(*op, Operand::Scalar { code, .. }
                if inst.read(Reg::S(code)) == Some(value))
            };
            v.sdwa.is_none()
                && v.dpp.is_none()
                && matches!(&v.src[..], [a, b, cond]
                if reads_value(cond) && !reads_value(a) && !reads_value(b))
        }
        Fields::Sop { src, .. } if same_block => {
            let exec_arg = |i| matches!(src.get(i), Some(Operand::Scalar { code: EXEC, .. }));
            match inst.name() {
                "s_and_b32" | "s_nand_b32" => exec_arg(0) || exec_arg(1),
                "s_orn2_b32" => exec_arg(1),
                _ => false,
            }
        }
        _ => false,
    }
}
