//! The part of the libfec C ABI declared by `fec_shim.h`.
#![deny(unsafe_op_in_unsafe_fn)]

use libcorrect::{Convolutional, ReedSolomon};
use std::ffi::{c_int, c_uint};
use std::ptr;
use std::slice;

pub struct ReedSolomonShim {
    rs: ReedSolomon,
    /// Virtual leading zeros. libfec counts them in erasure locations.
    pad: usize,
}

/// Creates a codec for blocks shortened by `pad`, or returns null if the
/// parameters are not supported.
#[unsafe(no_mangle)]
pub extern "C" fn init_rs_char(
    symbol_size: c_int,
    primitive_polynomial: c_int,
    first_consecutive_root: c_int,
    root_gap: c_int,
    number_roots: c_int,
    pad: c_uint,
) -> *mut ReedSolomonShim {
    let create = || {
        // The root parameters only matter modulo 255. The C library truncates them to
        // 8 bits, and so does this.
        let rs = ReedSolomon::new(
            primitive_polynomial.try_into().ok()?,
            first_consecutive_root as u8,
            root_gap as u8,
            number_roots.try_into().ok()?,
        )
        .ok()?;
        let pad = usize::try_from(pad).ok()?;
        (symbol_size == 8 && pad <= rs.max_message_len()).then_some(ReedSolomonShim { rs, pad })
    };
    create().map_or(ptr::null_mut(), |shim| Box::into_raw(Box::new(shim)))
}

/// # Safety
///
/// `rs` must be null or a live codec from [`init_rs_char`], which this call ends.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn free_rs_char(rs: *mut ReedSolomonShim) {
    if !rs.is_null() {
        // SAFETY: guaranteed by the caller.
        drop(unsafe { Box::from_raw(rs) });
    }
}

/// # Safety
///
/// `rs` must be a live codec, `msg` must hold a full message, and `parity` must have
/// room for the parity bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn encode_rs_char(
    rs: *const ReedSolomonShim,
    msg: *const u8,
    parity: *mut u8,
) {
    // SAFETY: guaranteed by the caller. The parity goes through a local buffer, so the
    // two may overlap.
    unsafe {
        let ReedSolomonShim { rs, pad } = &*rs;
        let mut buffer = [0; 255];
        let buffer = &mut buffer[..rs.num_roots()];
        let msg = slice::from_raw_parts(msg, rs.max_message_len() - pad);
        rs.parity(msg, buffer).expect("lengths match the code");
        ptr::copy_nonoverlapping(buffer.as_ptr(), parity, buffer.len());
    }
}

/// Corrects the message part of `block` in place, and leaves it unchanged if it is
/// not correctable. Like the C shim, this reports nothing and does not repair the
/// parity.
///
/// # Safety
///
/// `rs` must be a live codec, `block` must hold a full block, and
/// `erasure_locations` must hold `num_erasures` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn decode_rs_char(
    rs: *const ReedSolomonShim,
    block: *mut u8,
    erasure_locations: *const c_int,
    num_erasures: c_int,
) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let ReedSolomonShim { rs, pad } = &*rs;
        let count = usize::try_from(num_erasures).unwrap_or(0);
        if count > rs.num_roots() {
            return;
        }
        let mut erasures = [0; 255];
        for (i, erasure) in erasures[..count].iter_mut().enumerate() {
            *erasure = (*erasure_locations.add(i) as u8).wrapping_sub(*pad as u8);
        }
        let block = slice::from_raw_parts_mut(block, 255 - pad);
        let mut msg = [0; 255];
        if let Ok(len) = rs.decode_with_erasures(block, &erasures[..count], &mut msg) {
            block[..len].copy_from_slice(&msg[..len]);
        }
    }
}

/// A decoder with a buffer between `update` and `chainback`.
pub struct ViterbiShim {
    conv: Convolutional,
    decoded: Vec<u8>,
    read: usize,
    written: usize,
}

impl ViterbiShim {
    fn create(decoded_bits: c_int, order: usize, polynomials: &[u16]) -> *mut Self {
        let Ok(bits) = usize::try_from(decoded_bits) else { return ptr::null_mut() };
        let conv = Convolutional::new(order, polynomials).expect("constant codes are valid");
        let decoded = vec![0; bits.div_ceil(8)];
        Box::into_raw(Box::new(Self { conv, decoded, read: 0, written: 0 }))
    }

    /// Decodes `groups` symbols, or as many as the buffer has room for.
    ///
    /// # Safety
    ///
    /// `soft` must hold `groups * rate` bytes.
    unsafe fn update(&mut self, soft: *const u8, groups: c_int) {
        let warmup = self.conv.order() - 1;
        let Some(bits) = usize::try_from(groups).ok().and_then(|groups| groups.checked_sub(warmup))
        else {
            return;
        };
        let room = &mut self.decoded[self.written..];
        let bits = bits.min(8 * room.len());
        let len = (bits + warmup) * self.conv.rate();
        // SAFETY: `len` is at most `groups * rate`.
        let soft = unsafe { slice::from_raw_parts(soft, len) };
        // libfec does not report failures here.
        let _ = self.conv.decode_soft(soft, room);
        self.written += bits / 8;
    }

    /// Moves decoded bytes to `decoded`, up to `bits` bits.
    ///
    /// # Safety
    ///
    /// `decoded` must have room for `bits` bits.
    unsafe fn chainback(&mut self, decoded: *mut u8, bits: c_uint) {
        let available = &self.decoded[self.read..self.written];
        let len = (bits as usize).div_ceil(8).min(available.len());
        // SAFETY: `len` bytes fit `bits` bits, rounded up. `available` is private.
        unsafe { ptr::copy_nonoverlapping(available.as_ptr(), decoded, len) };
        self.read += len;
    }
}

/// Defines the five functions for one code.
macro_rules! viterbi_api {
    (
        $order:literal, $polynomials:expr,
        $create:ident, $init:ident, $update:ident, $chainback:ident, $delete:ident
    ) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn $create(num_decoded_bits: c_int) -> *mut ViterbiShim {
            ViterbiShim::create(num_decoded_bits, $order, &$polynomials)
        }

        /// # Safety
        ///
        /// `vit` must be a live decoder.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $init(vit: *mut ViterbiShim, _start_state: c_int) -> c_int {
            // SAFETY: guaranteed by the caller.
            let vit = unsafe { &mut *vit };
            (vit.read, vit.written) = (0, 0);
            0
        }

        /// # Safety
        ///
        /// `vit` must be a live decoder, and `encoded_soft` must hold
        /// `n_encoded_groups` symbols.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $update(
            vit: *mut ViterbiShim,
            encoded_soft: *const u8,
            n_encoded_groups: c_int,
        ) -> c_int {
            // SAFETY: guaranteed by the caller.
            unsafe { (*vit).update(encoded_soft, n_encoded_groups) };
            0
        }

        /// # Safety
        ///
        /// `vit` must be a live decoder, and `decoded` must have room for
        /// `n_decoded_bits`.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $chainback(
            vit: *mut ViterbiShim,
            decoded: *mut u8,
            n_decoded_bits: c_uint,
            _end_state: c_uint,
        ) -> c_int {
            // SAFETY: guaranteed by the caller.
            unsafe { (*vit).chainback(decoded, n_decoded_bits) };
            0
        }

        /// # Safety
        ///
        /// `vit` must be null or a live decoder, which this call ends.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $delete(vit: *mut ViterbiShim) {
            if !vit.is_null() {
                // SAFETY: guaranteed by the caller.
                drop(unsafe { Box::from_raw(vit) });
            }
        }
    };
}

// These are the polynomials that libfec uses, so that either library can decode what
// the other encodes.
viterbi_api!(
    7,
    [0o155, 0o117],
    create_viterbi27,
    init_viterbi27,
    update_viterbi27_blk,
    chainback_viterbi27,
    delete_viterbi27
);
viterbi_api!(
    9,
    [0o657, 0o435],
    create_viterbi29,
    init_viterbi29,
    update_viterbi29_blk,
    chainback_viterbi29,
    delete_viterbi29
);
viterbi_api!(
    9,
    [0o755, 0o633, 0o447],
    create_viterbi39,
    init_viterbi39,
    update_viterbi39_blk,
    chainback_viterbi39,
    delete_viterbi39
);
viterbi_api!(
    15,
    [0o42631, 0o47245, 0o56507, 0o73363, 0o77267, 0o64537],
    create_viterbi615,
    init_viterbi615,
    update_viterbi615_blk,
    chainback_viterbi615,
    delete_viterbi615
);
