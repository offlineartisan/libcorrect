//! Zero-initialised heap buffers aligned for 512-bit loads.

use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::slice;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u8; 64]);

/// Integers for which every bit pattern is valid.
pub(crate) trait Int: Copy {}
impl Int for u8 {}
impl Int for u16 {}

pub(crate) struct AlignedBuf<T: Int> {
    lines: Vec<Line>,
    len: usize,
    _elements: PhantomData<T>,
}

impl<T: Int> AlignedBuf<T> {
    pub(crate) fn zeroed(len: usize) -> Self {
        let lines = (len * size_of::<T>()).div_ceil(64);
        Self { lines: vec![Line([0; 64]); lines], len, _elements: PhantomData }
    }
}

impl<T: Int> Deref for AlignedBuf<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        // SAFETY: `lines` owns at least `len * size_of::<T>()` initialised bytes at 64-byte
        // alignment, and `Int` types accept every bit pattern.
        unsafe { slice::from_raw_parts(self.lines.as_ptr().cast(), self.len) }
    }
}

impl<T: Int> DerefMut for AlignedBuf<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as in `deref`, and `&mut self` makes the access unique.
        unsafe { slice::from_raw_parts_mut(self.lines.as_mut_ptr().cast(), self.len) }
    }
}
