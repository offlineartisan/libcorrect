//! Minimal GEDK inspection view for `libcorrect_gedk`.

use gedk::prelude::*;

pub struct LibCorrectView {
    pub conv_rate: usize,
    pub conv_order: usize,
    pub rs_nroots: usize,
}

impl Default for LibCorrectView {
    fn default() -> Self {
        Self {
            conv_rate: 2,
            conv_order: 7,
            rs_nroots: 32,
        }
    }
}

impl Render for LibCorrectView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div().child(format!(
            "libcorrect FEC 1/{} K={} · RS(255, {})",
            self.conv_rate,
            self.conv_order,
            255usize.saturating_sub(self.rs_nroots)
        ))
    }
}
