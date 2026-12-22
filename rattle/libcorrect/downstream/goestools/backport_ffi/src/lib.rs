//! Zero-Rattle pure-Rust FFI wrapper around `libcorrect_gedk` for Gate A / Gate M Arm B2.

use libcorrect_gedk::dsp::{Convolutional, ReedSolomon};
use std::slice;

#[no_mangle]
pub extern "C" fn lc_bp_has_avx2() -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return 1;
        }
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn lc_bp_conv_create(
    inv_rate: usize,
    order: usize,
    poly_ptr: *const u16,
) -> *mut Convolutional {
    if poly_ptr.is_null() || inv_rate < 2 || order < 2 || order > 16 {
        return std::ptr::null_mut();
    }
    let poly = slice::from_raw_parts(poly_ptr, inv_rate);
    Box::into_raw(Box::new(Convolutional::new(inv_rate, order, poly)))
}

#[no_mangle]
pub unsafe extern "C" fn lc_bp_conv_destroy(conv: *mut Convolutional) {
    if !conv.is_null() {
        drop(Box::from_raw(conv));
    }
}

#[no_mangle]
pub unsafe extern "C" fn lc_bp_conv_encode_len(
    conv: *const Convolutional,
    msg_len: usize,
) -> usize {
    if conv.is_null() {
        return 0;
    }
    (*conv).encode_len(msg_len)
}

#[no_mangle]
pub unsafe extern "C" fn lc_bp_conv_encode(
    conv: *const Convolutional,
    msg_ptr: *const u8,
    msg_len: usize,
    encoded_ptr: *mut u8,
) -> usize {
    if conv.is_null() || encoded_ptr.is_null() || (msg_len > 0 && msg_ptr.is_null()) {
        return 0;
    }
    let c = &*conv;
    let enc_bits = c.encode_len(msg_len);
    let enc_bytes = enc_bits.div_ceil(8);
    let msg = if msg_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(msg_ptr, msg_len)
    };
    let encoded = slice::from_raw_parts_mut(encoded_ptr, enc_bytes);
    c.encode(msg, encoded)
}

#[no_mangle]
pub unsafe extern "C" fn lc_bp_conv_decode(
    conv: *mut Convolutional,
    encoded_ptr: *const u8,
    num_encoded_bits: usize,
    msg_ptr: *mut u8,
) -> isize {
    if conv.is_null() || encoded_ptr.is_null() || msg_ptr.is_null() {
        return -1;
    }
    let c = &mut *conv;
    let enc_bytes = num_encoded_bits.div_ceil(8);
    let encoded = slice::from_raw_parts(encoded_ptr, enc_bytes);
    // Conservative capacity matching libcorrect's bit_writer_reconfigure(num_encoded_bytes)
    let msg = slice::from_raw_parts_mut(msg_ptr, enc_bytes);
    c.decode_hard(encoded, num_encoded_bits, msg)
}

#[no_mangle]
pub unsafe extern "C" fn lc_bp_conv_decode_soft(
    conv: *mut Convolutional,
    soft_ptr: *const u8,
    num_encoded_bits: usize,
    msg_ptr: *mut u8,
) -> isize {
    if conv.is_null() || soft_ptr.is_null() || msg_ptr.is_null() {
        return -1;
    }
    let c = &mut *conv;
    let soft = slice::from_raw_parts(soft_ptr, num_encoded_bits);
    let enc_bytes = num_encoded_bits.div_ceil(8);
    let msg = slice::from_raw_parts_mut(msg_ptr, enc_bytes);
    c.decode_soft(soft, num_encoded_bits, msg)
}

pub struct BpRs {
    inner: ReedSolomon,
    min_distance: usize,
}

#[no_mangle]
pub unsafe extern "C" fn lc_bp_rs_create(
    primitive_polynomial: u16,
    first_consecutive_root: u8,
    generator_root_gap: u8,
    num_roots: usize,
) -> *mut BpRs {
    if num_roots == 0 || num_roots >= 255 {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(BpRs {
        inner: ReedSolomon::new(
            primitive_polynomial,
            first_consecutive_root,
            generator_root_gap,
            num_roots,
        ),
        min_distance: num_roots,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn lc_bp_rs_destroy(rs: *mut BpRs) {
    if !rs.is_null() {
        drop(Box::from_raw(rs));
    }
}

#[no_mangle]
pub unsafe extern "C" fn lc_bp_rs_encode(
    rs: *mut BpRs,
    msg_ptr: *const u8,
    msg_len: usize,
    encoded_ptr: *mut u8,
) -> isize {
    if rs.is_null() || encoded_ptr.is_null() || msg_len > 255 || (msg_len > 0 && msg_ptr.is_null()) {
        return -1;
    }
    // Copy msg to stack buffer to safely allow msg == encoded aliasing per correct.h
    let mut msg_buf = [0u8; 255];
    if msg_len > 0 {
        std::ptr::copy_nonoverlapping(msg_ptr, msg_buf.as_mut_ptr(), msg_len);
    }
    let r = &mut *rs;
    let out_len = msg_len + r.min_distance;
    if out_len > 255 {
        return -1;
    }
    let encoded = slice::from_raw_parts_mut(encoded_ptr, out_len);
    r.inner.encode(&msg_buf[..msg_len], encoded)
}

#[no_mangle]
pub unsafe extern "C" fn lc_bp_rs_decode(
    rs: *mut BpRs,
    encoded_ptr: *const u8,
    encoded_len: usize,
    msg_ptr: *mut u8,
) -> isize {
    if rs.is_null() || encoded_ptr.is_null() || msg_ptr.is_null() || encoded_len > 255 {
        return -1;
    }
    let mut enc_buf = [0u8; 255];
    if encoded_len > 0 {
        std::ptr::copy_nonoverlapping(encoded_ptr, enc_buf.as_mut_ptr(), encoded_len);
    }
    let r = &mut *rs;
    let d = r.min_distance;
    if encoded_len < d {
        return -1;
    }
    let msg = slice::from_raw_parts_mut(msg_ptr, encoded_len - d);
    r.inner.decode(&enc_buf[..encoded_len], msg)
}

#[no_mangle]
pub unsafe extern "C" fn lc_bp_rs_decode_with_erasures(
    rs: *mut BpRs,
    encoded_ptr: *const u8,
    encoded_len: usize,
    erasure_ptr: *const u8,
    erasure_len: usize,
    msg_ptr: *mut u8,
) -> isize {
    if rs.is_null()
        || encoded_ptr.is_null()
        || msg_ptr.is_null()
        || encoded_len > 255
        || (erasure_len > 0 && erasure_ptr.is_null())
    {
        return -1;
    }
    let mut enc_buf = [0u8; 255];
    if encoded_len > 0 {
        std::ptr::copy_nonoverlapping(encoded_ptr, enc_buf.as_mut_ptr(), encoded_len);
    }
    let erasures = if erasure_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(erasure_ptr, erasure_len)
    };
    let r = &mut *rs;
    let d = r.min_distance;
    if encoded_len < d {
        return -1;
    }
    let msg = slice::from_raw_parts_mut(msg_ptr, encoded_len - d);
    r.inner.decode_with_erasures(&enc_buf[..encoded_len], erasures, msg)
}
