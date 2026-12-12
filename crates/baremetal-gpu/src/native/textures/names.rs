use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use baremetal_backend::resources::PresentBackend;
use baremetal_metal::metal::Metal;

use super::super::FxSet;
use super::super::host::DescriptorBackend;
use super::Title;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::native) enum Mode {
    Off,
    On,
    Verify,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match baremetal_core::switches::NAMES_ONCE_A_FRAME
            .var()
            .as_deref()
        {
            Ok("1") => Mode::On,
            Ok("verify") => Mode::Verify,
            _ => Mode::Off,
        }
    })
}

#[derive(Default)]
pub(super) struct FrameNames {
    frame: u64,
    give_ups: u64,
    keys: FxSet<usize>,
    // SUBMIT_ORDER permits only one cached submission between sync and queue handoff.
    pub(super) in_flight: bool,
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    pub(in crate::native) fn names_for_frame(
        &mut self,
        frame: u64,
        mode: Mode,
        scan: impl FnOnce(&Self) -> FxSet<usize>,
    ) -> FxSet<usize> {
        let give_ups = self.host.texture_give_ups();
        let budget = &mut self.budget;
        let budget_due = budget.limit > 0
            && budget.live > budget.limit
            && budget.serial.saturating_add(1) >= budget.next_check;
        let cached = &budget.frame_names;
        if frame == 0
            || frame != cached.frame
            || give_ups != cached.give_ups
            || budget_due
            || budget.trace_due()
        {
            let keys = scan(self);
            self.realize_names(&keys);
            self.pin_names(&keys);
            let cached = &mut self.budget.frame_names;
            cached.frame = frame;
            cached.give_ups = give_ups;
            cached.keys.clone_from(&keys);
            return keys;
        }

        if mode == Mode::Verify {
            let full = scan(self);
            let cached = &self.budget.frame_names.keys;
            let missing = full.difference(cached).count();
            static WARNED: AtomicBool = AtomicBool::new(false);
            if missing > 0 && !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    missing,
                    full = full.len(),
                    cached = cached.len(),
                    "frame texture names omitted keys from the full scan"
                );
            }
        }

        // Plain stores can add names without any host notification. Protect unknown names by
        // deferring reclamation through queue handoff, even if sync brings us over budget.
        // Bindless discovery and the existing wanted queue still make textures during sync.
        self.budget.frame_names.in_flight = true;
        let keys = self.budget.frame_names.keys.clone();
        self.pin_names(&keys);
        keys
    }

    pub(in crate::native) fn finish_submission_names(&mut self, named: FxSet<usize>) {
        self.let_named_go(named);
        self.budget.frame_names.in_flight = false;
    }

    #[cfg(test)]
    pub(in crate::native) fn name_pins(&self, key: usize) -> u32 {
        self.budget.named.get(&key).copied().unwrap_or(0)
    }
}

impl Title<Metal> {
    pub(in crate::native) fn keep_submission_names(
        &mut self,
        lists: &super::super::glue::Lists<'_>,
    ) -> FxSet<usize> {
        let mode = mode();
        if mode == Mode::Off {
            let _tables = baremetal_metal::frame_time::Timer::new(
                baremetal_metal::frame_time::Metric::SyncNamedTables,
            );
            super::super::list_local::keep_named_for_lists(self, lists)
        } else {
            self.names_for_frame(crate::frame::current(), mode, |t| {
                let _tables = baremetal_metal::frame_time::Timer::new(
                    baremetal_metal::frame_time::Metric::SyncNamedTables,
                );
                if !t.names_wanted() {
                    return FxSet::default();
                }
                let since = std::time::Instant::now();
                let keys = super::super::list_local::scan_named_for_lists(t, lists);
                if super::lock_traced() {
                    super::SYNC_PHASES[0].fetch_add(
                        since.elapsed().as_micros() as u64,
                        Ordering::Relaxed,
                    );
                }
                keys
            })
        }
    }
}
