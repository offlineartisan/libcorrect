//! The C ABI declared by `correct.h` and `correct-sse.h`.
//!
//! Functions return the same values as the C library. Where the C code would read
//! or write out of bounds, these return an error (`-1` or a null pointer) instead.
//! Input and output buffers may overlap in every function.
#![deny(unsafe_op_in_unsafe_fn)]

use libcorrect::convolutional::Traceback;
use libcorrect::{Convolutional, Error, ReedSolomon};
use std::borrow::Cow;
use std::ptr;
use std::slice;

fn status(result: Result<usize, Error>) -> isize {
    result.map_or(-1, |len| len as isize)
}

/// Views an input buffer. A null pointer is allowed if `len` is zero.
///
/// # Safety
///
/// `data` must be readable for `len` bytes for the lifetime of the result.
unsafe fn input<'a>(data: *const u8, len: usize) -> &'a [u8] {
    if len == 0 {
        return &[];
    }
    // SAFETY: guaranteed by the caller.
    unsafe { slice::from_raw_parts(data, len) }
}

/// Views an input buffer that will be read while `output` is written, copying it
/// if the two overlap.
///
/// # Safety
///
/// `data` must be readable for `len` bytes until the output is written.
unsafe fn input_beside<'a>(
    data: *const u8,
    len: usize,
    output: *const u8,
    output_len: usize,
) -> Cow<'a, [u8]> {
    // SAFETY: guaranteed by the caller.
    let bytes = unsafe { input(data, len) };
    let (start, output_start) = (data.addr(), output.addr());
    if start < output_start + output_len && output_start < start + len {
        Cow::Owned(bytes.to_vec())
    } else {
        Cow::Borrowed(bytes)
    }
}

/// Views an output buffer. A null pointer is allowed if `len` is zero.
///
/// # Safety
///
/// `data` must be writable for `len` bytes, and nothing else may access those
/// bytes for the lifetime of the result.
unsafe fn output<'a>(data: *mut u8, len: usize) -> &'a mut [u8] {
    if len == 0 {
        return &mut [];
    }
    // SAFETY: guaranteed by the caller.
    unsafe { slice::from_raw_parts_mut(data, len) }
}

unsafe fn conv_create(
    rate: usize,
    order: usize,
    poly: *const u16,
    traceback: Traceback,
) -> *mut Convolutional {
    if poly.is_null() || rate > 8 {
        return ptr::null_mut();
    }
    // SAFETY: the C contract requires `rate` polynomials at `poly`.
    let polynomials = unsafe { slice::from_raw_parts(poly, rate) };
    match Convolutional::with_traceback(order, polynomials, traceback) {
        Ok(conv) => Box::into_raw(Box::new(conv)),
        Err(_) => ptr::null_mut(),
    }
}

unsafe fn destroy<T>(codec: *mut T) {
    if !codec.is_null() {
        // SAFETY: the C contract requires a pointer from the matching `create`
        // function that has not been destroyed yet.
        drop(unsafe { Box::from_raw(codec) });
    }
}

unsafe fn conv_encode(
    conv: *const Convolutional,
    msg: *const u8,
    msg_len: usize,
    encoded: *mut u8,
) -> usize {
    // SAFETY: the C contract requires a live codec, `msg_len` bytes at `msg`, and
    // room at `encoded` for the encoded length.
    unsafe {
        let conv = &*conv;
        let len = conv.encoded_bits(msg_len).div_ceil(8);
        let msg = input_beside(msg, msg_len, encoded, len);
        conv.encode(&msg, output(encoded, len)).unwrap_or(0)
    }
}

unsafe fn conv_decode(
    conv: *mut Convolutional,
    encoded: *const u8,
    bits: usize,
    msg: *mut u8,
    soft: bool,
) -> isize {
    // SAFETY: the C contract requires a live codec that no other thread is using,
    // `bits` input symbols at `encoded`, and room at `msg` for the decoded message.
    unsafe {
        let conv = &mut *conv;
        let Ok(msg_len) = conv.decoded_len(bits) else { return -1 };
        let encoded_len = if soft { bits } else { bits.div_ceil(8) };
        let encoded = input_beside(encoded, encoded_len, msg, msg_len);
        let msg = output(msg, msg_len);
        status(if soft {
            conv.decode_soft(&encoded, msg)
        } else {
            conv.decode(&encoded, bits, msg)
        })
    }
}

/// Defines one family of convolutional functions.
macro_rules! convolutional_api {
    (
        $traceback:expr,
        $create:ident, $destroy:ident, $encode_len:ident, $encode:ident, $decode:ident,
        $decode_soft:ident
    ) => {
        /// # Safety
        ///
        /// `poly` must be null or point to `rate` polynomials.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $create(
            rate: usize,
            order: usize,
            poly: *const u16,
        ) -> *mut Convolutional {
            // SAFETY: forwarded from the caller.
            unsafe { conv_create(rate, order, poly, $traceback) }
        }

        /// # Safety
        ///
        /// `conv` must be null or a live codec, which this call ends.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $destroy(conv: *mut Convolutional) {
            // SAFETY: forwarded from the caller.
            unsafe { destroy(conv) }
        }

        /// # Safety
        ///
        /// `conv` must be a live codec.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $encode_len(conv: *mut Convolutional, msg_len: usize) -> usize {
            // SAFETY: forwarded from the caller.
            unsafe { (*conv).encoded_bits(msg_len) }
        }

        /// # Safety
        ///
        /// `conv` must be a live codec, `msg` readable for `msg_len` bytes, and
        /// `encoded` writable for the encoded length.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $encode(
            conv: *mut Convolutional,
            msg: *const u8,
            msg_len: usize,
            encoded: *mut u8,
        ) -> usize {
            // SAFETY: forwarded from the caller.
            unsafe { conv_encode(conv, msg, msg_len, encoded) }
        }

        /// # Safety
        ///
        /// `conv` must be a live codec that no other thread is using, `encoded` must
        /// hold `num_encoded_bits` packed bits, and `msg` must have room for the
        /// decoded message.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $decode(
            conv: *mut Convolutional,
            encoded: *const u8,
            num_encoded_bits: usize,
            msg: *mut u8,
        ) -> isize {
            // SAFETY: forwarded from the caller.
            unsafe { conv_decode(conv, encoded, num_encoded_bits, msg, false) }
        }

        /// # Safety
        ///
        /// As for the hard decoder, with one byte per encoded bit.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $decode_soft(
            conv: *mut Convolutional,
            encoded: *const u8,
            num_encoded_bits: usize,
            msg: *mut u8,
        ) -> isize {
            // SAFETY: forwarded from the caller.
            unsafe { conv_decode(conv, encoded, num_encoded_bits, msg, true) }
        }
    };
}

convolutional_api!(
    Traceback::Short,
    correct_convolutional_create,
    correct_convolutional_destroy,
    correct_convolutional_encode_len,
    correct_convolutional_encode,
    correct_convolutional_decode,
    correct_convolutional_decode_soft
);

// The names promise SSE, but the implementation picks the best available kernel.
convolutional_api!(
    Traceback::Long,
    correct_convolutional_sse_create,
    correct_convolutional_sse_destroy,
    correct_convolutional_sse_encode_len,
    correct_convolutional_sse_encode,
    correct_convolutional_sse_decode,
    correct_convolutional_sse_decode_soft
);

/// Creates a Reed-Solomon codec, or returns null if the parameters are invalid.
#[unsafe(no_mangle)]
pub extern "C" fn correct_reed_solomon_create(
    primitive_polynomial: u16,
    first_consecutive_root: u8,
    generator_root_gap: u8,
    num_roots: usize,
) -> *mut ReedSolomon {
    let codec = ReedSolomon::new(
        primitive_polynomial,
        first_consecutive_root,
        generator_root_gap,
        num_roots,
    );
    codec.map_or(ptr::null_mut(), |rs| Box::into_raw(Box::new(rs)))
}

/// # Safety
///
/// `rs` must be null or a live codec, which this call ends.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn correct_reed_solomon_destroy(rs: *mut ReedSolomon) {
    // SAFETY: forwarded from the caller.
    unsafe { destroy(rs) }
}

/// Returns 255 on success even for shortened blocks, as the C library does.
///
/// # Safety
///
/// `rs` must be a live codec, `msg` readable for `msg_length` bytes, and `encoded`
/// writable for `msg_length` bytes plus the parity.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn correct_reed_solomon_encode(
    rs: *mut ReedSolomon,
    msg: *const u8,
    msg_length: usize,
    encoded: *mut u8,
) -> isize {
    // SAFETY: guaranteed by the caller. The length check keeps an invalid length from
    // being used to access memory.
    unsafe {
        let rs = &*rs;
        if msg_length > rs.max_message_len() {
            return -1;
        }
        let len = msg_length + rs.num_roots();
        let msg = input_beside(msg, msg_length, encoded, len);
        rs.encode(&msg, output(encoded, len)).map_or(-1, |_| 255)
    }
}

/// # Safety
///
/// `rs` must be a live codec, `encoded` readable for `encoded_length` bytes, and
/// `msg` writable for `encoded_length` bytes less the parity.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn correct_reed_solomon_decode(
    rs: *mut ReedSolomon,
    encoded: *const u8,
    encoded_length: usize,
    msg: *mut u8,
) -> isize {
    // SAFETY: forwarded from the caller.
    unsafe {
        correct_reed_solomon_decode_with_erasures(rs, encoded, encoded_length, ptr::null(), 0, msg)
    }
}

/// # Safety
///
/// As for [`correct_reed_solomon_decode`], and `erasure_locations` must be readable
/// for `erasure_length` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn correct_reed_solomon_decode_with_erasures(
    rs: *mut ReedSolomon,
    encoded: *const u8,
    encoded_length: usize,
    erasure_locations: *const u8,
    erasure_length: usize,
    msg: *mut u8,
) -> isize {
    // SAFETY: guaranteed by the caller. The length checks keep invalid lengths from
    // being used to access memory.
    unsafe {
        let rs = &*rs;
        let parity = rs.num_roots();
        if !(parity..=255).contains(&encoded_length) || erasure_length > parity {
            return -1;
        }
        let msg_length = encoded_length - parity;
        let encoded = input_beside(encoded, encoded_length, msg, msg_length);
        let erasures = input_beside(erasure_locations, erasure_length, msg, msg_length);
        status(rs.decode_with_erasures(&encoded, &erasures, output(msg, msg_length)))
    }
}
