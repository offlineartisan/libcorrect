//! Optional FFI bridge to the proved Rattle `libcorrect` Regime A kernels.
//!
//! Runtime selection via `LIBCORRECT_RATTLE`:
//! - `rust` (default): pure-Rust implementation
//! - `base` / `all`: proved baseline Rattle kernels (`libcorrect_base`)
//! - `opt`: proved AVX2 SIMD Rattle kernels (`libcorrect_opt`)

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RattleMode {
    Rust,
    Base,
    Opt,
    All,
}

#[inline]
pub fn current_mode() -> RattleMode {
    static MODE: OnceLock<RattleMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("LIBCORRECT_RATTLE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("base") => RattleMode::Base,
            Some("opt") => RattleMode::Opt,
            Some("all") => RattleMode::All,
            _ => RattleMode::Rust,
        }
    })
}

unsafe extern "C" {
    fn libcorrect_rattle_viterbi_acs_step_base(
        read_errors_ptr: *const u16,
        read_errors_len: usize,
        write_errors_ptr: *mut u16,
        write_errors_len: usize,
        history_ptr: *mut u8,
        history_len: usize,
        low_sym_ptr: *const u8,
        low_sym_len: usize,
        high_sym_ptr: *const u8,
        high_sym_len: usize,
        distances_ptr: *const u16,
        distances_len: usize,
        highbit: usize,
    );

    fn libcorrect_rattle_renormalize_u16_base(
        distances_ptr: *mut u16,
        distances_len: usize,
        n: usize,
        min_val: u16,
    );

    fn libcorrect_rattle_branch_metric_soft_r2_base(
        s0: u8,
        s1: u8,
        out_ptr: *mut u16,
        out_len: usize,
    );

    fn libcorrect_rattle_branch_metric_soft_r3_base(
        s0: u8,
        s1: u8,
        s2: u8,
        out_ptr: *mut u16,
        out_len: usize,
    );

    fn libcorrect_rattle_rs_syndromes_base(
        received_ptr: *const u8,
        received_len: usize,
        exp_tbl_ptr: *const u8,
        exp_tbl_len: usize,
        log_tbl_ptr: *const u8,
        log_tbl_len: usize,
        gen_root_exp_ptr: *const u8,
        gen_root_exp_len: usize,
        syndromes_ptr: *mut u8,
        syndromes_len: usize,
        block_len: usize,
        min_dist: usize,
    ) -> u8;

    fn libcorrect_rattle_rs_chien_search_base(
        locator_log_ptr: *const u8,
        locator_log_len: usize,
        order: usize,
        exp_tbl_ptr: *const u8,
        exp_tbl_len: usize,
        elem_exp_ptr: *const u8,
        elem_exp_len: usize,
        min_dist: usize,
        roots_out_ptr: *mut u8,
        roots_out_len: usize,
        num_skip: usize,
    ) -> usize;

    fn libcorrect_rattle_rs_poly_mod_base(
        dividend_ptr: *const u8,
        dividend_len: usize,
        div_order: usize,
        divisor_ptr: *const u8,
        divisor_len: usize,
        dsor_order: usize,
        exp_tbl_ptr: *const u8,
        exp_tbl_len: usize,
        log_tbl_ptr: *const u8,
        log_tbl_len: usize,
        rem_ptr: *mut u8,
        rem_len: usize,
    );

    fn libcorrect_rattle_conv_encode_bits_base(
        msg_ptr: *const u8,
        msg_len: usize,
        table_ptr: *const u8,
        table_len: usize,
        rate: usize,
        order: usize,
        encoded_ptr: *mut u8,
        encoded_len: usize,
    ) -> usize;

    fn libcorrect_rattle_viterbi_inner_block_soft_opt(
        soft_ptr: *const u8,
        soft_len: usize,
        rate: usize,
        low_sym_ptr: *const u8,
        low_sym_len: usize,
        high_sym_ptr: *const u8,
        high_sym_len: usize,
        errors_a_ptr: *mut u16,
        errors_a_len: usize,
        errors_b_ptr: *mut u16,
        errors_b_len: usize,
        history_ptr: *mut u8,
        history_len: usize,
        highbit: usize,
        hist_index: usize,
        cap: usize,
        steps: usize,
        read_is_a_in: u8,
    ) -> u8;

    fn libcorrect_rattle_viterbi_inner_block_hard_opt(
        hard_syms_ptr: *const u8,
        hard_syms_len: usize,
        rate: usize,
        low_sym_ptr: *const u8,
        low_sym_len: usize,
        high_sym_ptr: *const u8,
        high_sym_len: usize,
        errors_a_ptr: *mut u16,
        errors_a_len: usize,
        errors_b_ptr: *mut u16,
        errors_b_len: usize,
        history_ptr: *mut u8,
        history_len: usize,
        highbit: usize,
        hist_index: usize,
        cap: usize,
        steps: usize,
        read_is_a_in: u8,
    ) -> u8;

    fn libcorrect_rattle_viterbi_inner_k7_soft_opt(
        soft_ptr: *const u8,
        soft_len: usize,
        sym_b_ptr: *const u8,
        sym_b_len: usize,
        errors_ptr: *mut u16,
        errors_len: usize,
        history_ptr: *mut u8,
        history_len: usize,
        rate: usize,
        hist_index: usize,
        cap: usize,
        steps: usize,
    );

    fn libcorrect_rattle_viterbi_inner_k7_hard_opt(
        hard_syms_ptr: *const u8,
        hard_syms_len: usize,
        sym_u8_ptr: *const u8,
        sym_u8_len: usize,
        errors_ptr: *mut u16,
        errors_len: usize,
        history_ptr: *mut u8,
        history_len: usize,
        rate: usize,
        hist_index: usize,
        cap: usize,
        steps: usize,
    );

    fn libcorrect_rattle_viterbi_inner_k9_soft_r2_opt(
        soft_ptr: *const u8,
        soft_len: usize,
        sym_b_ptr: *const u8,
        sym_b_len: usize,
        errors_a_ptr: *mut u16,
        errors_a_len: usize,
        errors_b_ptr: *mut u16,
        errors_b_len: usize,
        history_ptr: *mut u8,
        history_len: usize,
        hist_index: usize,
        cap: usize,
        steps: usize,
        read_is_a_in: u8,
    ) -> u8;

    fn libcorrect_rattle_viterbi_search_and_renorm_opt(
        distances_ptr: *mut u16,
        distances_len: usize,
        n: usize,
        do_renorm: u8,
    ) -> usize;

    fn libcorrect_rattle_rs_syndromes_opt(
        received_ptr: *const u8,
        received_len: usize,
        gf_mul_lo_ptr: *const u8,
        gf_mul_lo_len: usize,
        gf_mul_hi_ptr: *const u8,
        gf_mul_hi_len: usize,
        root_pow_t_ptr: *const u8,
        root_pow_t_len: usize,
        syndromes_ptr: *mut u8,
        syndromes_len: usize,
        block_len: usize,
        min_dist: usize,
    ) -> u8;

    fn libcorrect_rattle_rs_chien_search_opt(
        locator_ptr: *const u8,
        locator_len: usize,
        order: usize,
        gf_mul_lo_ptr: *const u8,
        gf_mul_lo_len: usize,
        gf_mul_hi_ptr: *const u8,
        gf_mul_hi_len: usize,
        elem_pow_t_ptr: *const u8,
        elem_pow_t_len: usize,
        roots_out_ptr: *mut u8,
        roots_out_len: usize,
        num_skip: usize,
    ) -> usize;

    fn libcorrect_rattle_rs_encode_lfsr_opt(
        msg_ptr: *const u8,
        msg_len: usize,
        gen_mul_ptr: *const u8,
        gen_mul_len: usize,
        min_dist: usize,
        encoded_ptr: *mut u8,
        encoded_len: usize,
    );

    fn libcorrect_rattle_conv_encode_bits_opt(
        msg_ptr: *const u8,
        msg_len: usize,
        rev_table_ptr: *const u8,
        rev_table_len: usize,
        rate: usize,
        order: usize,
        encoded_ptr: *mut u8,
        encoded_len: usize,
    ) -> usize;
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn viterbi_acs_step_base(
    read_errors: &[u16],
    write_errors: &mut [u16],
    history: &mut [u8],
    low_sym: &[u8],
    high_sym: &[u8],
    distances: &[u16],
    highbit: usize,
) {
    unsafe {
        libcorrect_rattle_viterbi_acs_step_base(
            read_errors.as_ptr(),
            read_errors.len(),
            write_errors.as_mut_ptr(),
            write_errors.len(),
            history.as_mut_ptr(),
            history.len(),
            low_sym.as_ptr(),
            low_sym.len(),
            high_sym.as_ptr(),
            high_sym.len(),
            distances.as_ptr(),
            distances.len(),
            highbit,
        );
    }
}

#[inline]
pub fn renormalize_u16_base(distances: &mut [u16], n: usize, min_val: u16) {
    unsafe {
        libcorrect_rattle_renormalize_u16_base(distances.as_mut_ptr(), distances.len(), n, min_val);
    }
}

#[inline]
pub fn branch_metric_soft_r2_base(s0: u8, s1: u8, out: &mut [u16]) {
    unsafe {
        libcorrect_rattle_branch_metric_soft_r2_base(s0, s1, out.as_mut_ptr(), out.len());
    }
}

#[inline]
pub fn branch_metric_soft_r3_base(s0: u8, s1: u8, s2: u8, out: &mut [u16]) {
    unsafe {
        libcorrect_rattle_branch_metric_soft_r3_base(s0, s1, s2, out.as_mut_ptr(), out.len());
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn rs_syndromes_base(
    received: &[u8],
    exp_tbl: &[u8],
    log_tbl: &[u8],
    gen_root_exp: &[u8],
    syndromes: &mut [u8],
    block_len: usize,
    min_dist: usize,
) -> bool {
    unsafe {
        libcorrect_rattle_rs_syndromes_base(
            received.as_ptr(),
            received.len(),
            exp_tbl.as_ptr(),
            exp_tbl.len(),
            log_tbl.as_ptr(),
            log_tbl.len(),
            gen_root_exp.as_ptr(),
            gen_root_exp.len(),
            syndromes.as_mut_ptr(),
            syndromes.len(),
            block_len,
            min_dist,
        ) != 0
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn rs_chien_search_base(
    locator_log: &[u8],
    order: usize,
    exp_tbl: &[u8],
    elem_exp: &[u8],
    min_dist: usize,
    roots_out: &mut [u8],
    num_skip: usize,
) -> usize {
    unsafe {
        libcorrect_rattle_rs_chien_search_base(
            locator_log.as_ptr(),
            locator_log.len(),
            order,
            exp_tbl.as_ptr(),
            exp_tbl.len(),
            elem_exp.as_ptr(),
            elem_exp.len(),
            min_dist,
            roots_out.as_mut_ptr(),
            roots_out.len(),
            num_skip,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn rs_poly_mod_base(
    dividend: &[u8],
    div_order: usize,
    divisor: &[u8],
    dsor_order: usize,
    exp_tbl: &[u8],
    log_tbl: &[u8],
    rem: &mut [u8],
) {
    unsafe {
        libcorrect_rattle_rs_poly_mod_base(
            dividend.as_ptr(),
            dividend.len(),
            div_order,
            divisor.as_ptr(),
            divisor.len(),
            dsor_order,
            exp_tbl.as_ptr(),
            exp_tbl.len(),
            log_tbl.as_ptr(),
            log_tbl.len(),
            rem.as_mut_ptr(),
            rem.len(),
        );
    }
}

#[inline]
pub fn conv_encode_bits_base(
    msg: &[u8],
    table: &[u8],
    rate: usize,
    order: usize,
    encoded: &mut [u8],
) -> usize {
    unsafe {
        libcorrect_rattle_conv_encode_bits_base(
            msg.as_ptr(),
            msg.len(),
            table.as_ptr(),
            table.len(),
            rate,
            order,
            encoded.as_mut_ptr(),
            encoded.len(),
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn viterbi_inner_block_soft_opt(
    soft: &[u8],
    rate: usize,
    low_sym: &[u8],
    high_sym: &[u8],
    errors_a: &mut [u16],
    errors_b: &mut [u16],
    history: &mut [u8],
    highbit: usize,
    hist_index: usize,
    cap: usize,
    steps: usize,
    read_is_a_in: bool,
) -> bool {
    unsafe {
        libcorrect_rattle_viterbi_inner_block_soft_opt(
            soft.as_ptr(),
            soft.len(),
            rate,
            low_sym.as_ptr(),
            low_sym.len(),
            high_sym.as_ptr(),
            high_sym.len(),
            errors_a.as_mut_ptr(),
            errors_a.len(),
            errors_b.as_mut_ptr(),
            errors_b.len(),
            history.as_mut_ptr(),
            history.len(),
            highbit,
            hist_index,
            cap,
            steps,
            u8::from(read_is_a_in),
        ) != 0
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn viterbi_inner_block_hard_opt(
    hard_syms: &[u8],
    rate: usize,
    low_sym: &[u8],
    high_sym: &[u8],
    errors_a: &mut [u16],
    errors_b: &mut [u16],
    history: &mut [u8],
    highbit: usize,
    hist_index: usize,
    cap: usize,
    steps: usize,
    read_is_a_in: bool,
) -> bool {
    unsafe {
        libcorrect_rattle_viterbi_inner_block_hard_opt(
            hard_syms.as_ptr(),
            hard_syms.len(),
            rate,
            low_sym.as_ptr(),
            low_sym.len(),
            high_sym.as_ptr(),
            high_sym.len(),
            errors_a.as_mut_ptr(),
            errors_a.len(),
            errors_b.as_mut_ptr(),
            errors_b.len(),
            history.as_mut_ptr(),
            history.len(),
            highbit,
            hist_index,
            cap,
            steps,
            u8::from(read_is_a_in),
        ) != 0
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn viterbi_inner_k7_soft_opt(
    soft: &[u8],
    sym_b: &[u8],
    errors: &mut [u16],
    history: &mut [u8],
    rate: usize,
    hist_index: usize,
    cap: usize,
    steps: usize,
) {
    unsafe {
        libcorrect_rattle_viterbi_inner_k7_soft_opt(
            soft.as_ptr(),
            soft.len(),
            sym_b.as_ptr(),
            sym_b.len(),
            errors.as_mut_ptr(),
            errors.len(),
            history.as_mut_ptr(),
            history.len(),
            rate,
            hist_index,
            cap,
            steps,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn viterbi_inner_k7_hard_opt(
    hard_syms: &[u8],
    sym_u8: &[u8],
    errors: &mut [u16],
    history: &mut [u8],
    rate: usize,
    hist_index: usize,
    cap: usize,
    steps: usize,
) {
    unsafe {
        libcorrect_rattle_viterbi_inner_k7_hard_opt(
            hard_syms.as_ptr(),
            hard_syms.len(),
            sym_u8.as_ptr(),
            sym_u8.len(),
            errors.as_mut_ptr(),
            errors.len(),
            history.as_mut_ptr(),
            history.len(),
            rate,
            hist_index,
            cap,
            steps,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn viterbi_inner_k9_soft_r2_opt(
    soft: &[u8],
    sym_b: &[u8],
    errors_a: &mut [u16],
    errors_b: &mut [u16],
    history: &mut [u8],
    hist_index: usize,
    cap: usize,
    steps: usize,
    read_is_a_in: bool,
) -> bool {
    unsafe {
        libcorrect_rattle_viterbi_inner_k9_soft_r2_opt(
            soft.as_ptr(),
            soft.len(),
            sym_b.as_ptr(),
            sym_b.len(),
            errors_a.as_mut_ptr(),
            errors_a.len(),
            errors_b.as_mut_ptr(),
            errors_b.len(),
            history.as_mut_ptr(),
            history.len(),
            hist_index,
            cap,
            steps,
            u8::from(read_is_a_in),
        ) != 0
    }
}

#[inline]
pub fn viterbi_search_and_renorm_opt(distances: &mut [u16], n: usize, do_renorm: bool) -> usize {
    unsafe {
        libcorrect_rattle_viterbi_search_and_renorm_opt(
            distances.as_mut_ptr(),
            distances.len(),
            n,
            u8::from(do_renorm),
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn rs_syndromes_opt(
    received: &[u8],
    gf_mul_lo: &[u8],
    gf_mul_hi: &[u8],
    root_pow_t: &[u8],
    syndromes: &mut [u8],
    block_len: usize,
    min_dist: usize,
) -> bool {
    unsafe {
        libcorrect_rattle_rs_syndromes_opt(
            received.as_ptr(),
            received.len(),
            gf_mul_lo.as_ptr(),
            gf_mul_lo.len(),
            gf_mul_hi.as_ptr(),
            gf_mul_hi.len(),
            root_pow_t.as_ptr(),
            root_pow_t.len(),
            syndromes.as_mut_ptr(),
            syndromes.len(),
            block_len,
            min_dist,
        ) != 0
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn rs_chien_search_opt(
    locator: &[u8],
    order: usize,
    gf_mul_lo: &[u8],
    gf_mul_hi: &[u8],
    elem_pow_t: &[u8],
    roots_out: &mut [u8],
    num_skip: usize,
) -> usize {
    unsafe {
        libcorrect_rattle_rs_chien_search_opt(
            locator.as_ptr(),
            locator.len(),
            order,
            gf_mul_lo.as_ptr(),
            gf_mul_lo.len(),
            gf_mul_hi.as_ptr(),
            gf_mul_hi.len(),
            elem_pow_t.as_ptr(),
            elem_pow_t.len(),
            roots_out.as_mut_ptr(),
            roots_out.len(),
            num_skip,
        )
    }
}

#[inline]
pub fn rs_encode_lfsr_opt(msg: &[u8], gen_mul: &[u8], min_dist: usize, encoded: &mut [u8]) {
    unsafe {
        libcorrect_rattle_rs_encode_lfsr_opt(
            msg.as_ptr(),
            msg.len(),
            gen_mul.as_ptr(),
            gen_mul.len(),
            min_dist,
            encoded.as_mut_ptr(),
            encoded.len(),
        );
    }
}

#[inline]
pub fn conv_encode_bits_opt(
    msg: &[u8],
    rev_table: &[u8],
    rate: usize,
    order: usize,
    encoded: &mut [u8],
) -> usize {
    unsafe {
        libcorrect_rattle_conv_encode_bits_opt(
            msg.as_ptr(),
            msg.len(),
            rev_table.as_ptr(),
            rev_table.len(),
            rate,
            order,
            encoded.as_mut_ptr(),
            encoded.len(),
        )
    }
}
