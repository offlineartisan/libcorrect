//! Calls either build of the C ABI through `dlopen`.

use difftest::fec::{self, Call, RsParams};
use difftest::{Conv, Library, Rs};
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::mem;

// These are part of the C library that `std` links.
unsafe extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

const RTLD_NOW: c_int = 2;

/// Filler for output buffers. The part after the output must keep it.
const CANARY: u8 = 0xa5;
const SLACK: usize = 64;

type Handle = *mut c_void;
type Create = unsafe extern "C" fn(usize, usize, *const u16) -> Handle;
type Destroy = unsafe extern "C" fn(Handle);
type EncodeLen = unsafe extern "C" fn(Handle, usize) -> usize;
type Encode = unsafe extern "C" fn(Handle, *const u8, usize, *mut u8) -> usize;
type Decode = unsafe extern "C" fn(Handle, *const u8, usize, *mut u8) -> isize;

pub struct ConvApi {
    pub create: Create,
    pub destroy: Destroy,
    pub encode_len: EncodeLen,
    pub encode: Encode,
    pub decode: Decode,
    pub decode_soft: Decode,
}

pub struct RsApi {
    pub create: unsafe extern "C" fn(u16, u8, u8, usize) -> Handle,
    pub destroy: Destroy,
    pub encode: Decode,
    pub decode: Decode,
    pub decode_with_erasures:
        unsafe extern "C" fn(Handle, *const u8, usize, *const u8, usize, *mut u8) -> isize,
}

struct FecRsApi {
    init: unsafe extern "C" fn(c_int, c_int, c_int, c_int, c_int, c_uint) -> Handle,
    free: Destroy,
    encode: unsafe extern "C" fn(Handle, *const u8, *mut u8),
    decode: unsafe extern "C" fn(Handle, *mut u8, *const c_int, c_int),
}

struct FecViterbiApi {
    create: unsafe extern "C" fn(c_int) -> Handle,
    init: unsafe extern "C" fn(Handle, c_int) -> c_int,
    update: unsafe extern "C" fn(Handle, *const u8, c_int) -> c_int,
    chainback: unsafe extern "C" fn(Handle, *mut u8, c_uint, c_uint) -> c_int,
    delete: Destroy,
}

/// `libcorrect.so` and `libfec.so` from one directory.
pub struct SharedLibrary {
    conv: ConvApi,
    pub conv_sse: ConvApi,
    pub rs: RsApi,
    fec_rs: FecRsApi,
    fec_viterbi: [FecViterbiApi; 4],
    /// Whether to fail if the library writes past its documented output. The C library
    /// may use spare room.
    strict: bool,
}

struct Object(Handle);

impl Object {
    fn open(path: &str) -> Self {
        let c_path = CString::new(path).expect("path without NUL");
        // SAFETY: the path is a valid string, and libraries stay loaded forever. Their
        // symbols stay local, so two builds can be loaded side by side.
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            // SAFETY: `dlopen` just failed, so there is a message.
            let error = unsafe { CStr::from_ptr(dlerror()) };
            panic!("cannot load {path}: {}", error.to_string_lossy());
        }
        Self(handle)
    }

    /// # Safety
    ///
    /// `F` must be the function pointer type of the symbol.
    unsafe fn symbol<F: Copy>(&self, name: &str) -> F {
        let c_name = CString::new(name).expect("name without NUL");
        // SAFETY: the handle is open and the name is a valid string.
        let address = unsafe { dlsym(self.0, c_name.as_ptr()) };
        assert!(!address.is_null(), "missing symbol {name}");
        assert_eq!(size_of::<F>(), size_of::<Handle>());
        // SAFETY: guaranteed by the caller.
        unsafe { mem::transmute_copy(&address) }
    }
}

impl SharedLibrary {
    pub fn open(directory: &str, strict: bool) -> Self {
        let correct = Object::open(&format!("{directory}/libcorrect.so"));
        let fec = Object::open(&format!("{directory}/libfec.so"));
        // SAFETY: the field types match the declarations in the C headers.
        unsafe {
            let conv = |prefix: &str| {
                let name = |function: &str| format!("{prefix}_{function}");
                ConvApi {
                    create: correct.symbol(&name("create")),
                    destroy: correct.symbol(&name("destroy")),
                    encode_len: correct.symbol(&name("encode_len")),
                    encode: correct.symbol(&name("encode")),
                    decode: correct.symbol(&name("decode")),
                    decode_soft: correct.symbol(&name("decode_soft")),
                }
            };
            let viterbi = |code: &str| FecViterbiApi {
                create: fec.symbol(&format!("create_viterbi{code}")),
                init: fec.symbol(&format!("init_viterbi{code}")),
                update: fec.symbol(&format!("update_viterbi{code}_blk")),
                chainback: fec.symbol(&format!("chainback_viterbi{code}")),
                delete: fec.symbol(&format!("delete_viterbi{code}")),
            };
            Self {
                conv: conv("correct_convolutional"),
                conv_sse: conv("correct_convolutional_sse"),
                rs: RsApi {
                    create: correct.symbol("correct_reed_solomon_create"),
                    destroy: correct.symbol("correct_reed_solomon_destroy"),
                    encode: correct.symbol("correct_reed_solomon_encode"),
                    decode: correct.symbol("correct_reed_solomon_decode"),
                    decode_with_erasures: correct
                        .symbol("correct_reed_solomon_decode_with_erasures"),
                },
                fec_rs: FecRsApi {
                    init: fec.symbol("init_rs_char"),
                    free: fec.symbol("free_rs_char"),
                    encode: fec.symbol("encode_rs_char"),
                    decode: fec.symbol("decode_rs_char"),
                },
                fec_viterbi: ["27", "29", "39", "615"].map(viterbi),
                strict,
            }
        }
    }

    /// Splits off the output of a call that reported `result`.
    fn output(&self, result: isize, mut buffer: Vec<u8>) -> (isize, Vec<u8>) {
        let len = usize::try_from(result).unwrap_or(0);
        if self.strict {
            assert!(buffer[len..].iter().all(|&byte| byte == CANARY), "wrote past the output");
        }
        buffer.truncate(len);
        (result, buffer)
    }
}

struct SharedConv<'a> {
    library: &'a SharedLibrary,
    api: &'a ConvApi,
    handle: Handle,
}

impl Conv for SharedConv<'_> {
    fn encode(&mut self, msg: &[u8]) -> (usize, Vec<u8>) {
        // SAFETY: the handle is live, and the buffer holds the encoded length.
        unsafe {
            let len = (self.api.encode_len)(self.handle, msg.len()).div_ceil(8);
            let mut encoded = vec![CANARY; len + SLACK];
            let bits =
                (self.api.encode)(self.handle, msg.as_ptr(), msg.len(), encoded.as_mut_ptr());
            assert_eq!(bits.div_ceil(8), len);
            (bits, self.library.output(len as isize, encoded).1)
        }
    }

    fn decode(&mut self, encoded: &[u8], bits: usize, soft: bool) -> (isize, Vec<u8>) {
        let mut msg = vec![CANARY; bits.div_ceil(8) + SLACK];
        let decode = if soft { self.api.decode_soft } else { self.api.decode };
        // SAFETY: the handle is live, the input holds `bits` symbols, and the output is
        // as large as a hard-decision input.
        let result = unsafe { decode(self.handle, encoded.as_ptr(), bits, msg.as_mut_ptr()) };
        self.library.output(result, msg)
    }
}

impl Drop for SharedConv<'_> {
    fn drop(&mut self) {
        // SAFETY: the handle is live and not used again.
        unsafe { (self.api.destroy)(self.handle) }
    }
}

struct SharedRs<'a> {
    library: &'a SharedLibrary,
    handle: Handle,
    num_roots: usize,
}

impl Rs for SharedRs<'_> {
    fn encode(&mut self, msg: &[u8]) -> (isize, Vec<u8>) {
        let len = msg.len() + self.num_roots;
        let mut encoded = vec![CANARY; len + SLACK];
        // SAFETY: the handle is live, and the buffer has room for the parity.
        let result = unsafe {
            (self.library.rs.encode)(self.handle, msg.as_ptr(), msg.len(), encoded.as_mut_ptr())
        };
        (result, self.library.output(len as isize, encoded).1)
    }

    fn decode(&mut self, encoded: &[u8], erasures: Option<&[u8]>) -> (isize, Vec<u8>) {
        let mut msg = vec![CANARY; encoded.len() + SLACK];
        let api = &self.library.rs;
        // SAFETY: the handle is live, and the output is as large as the input.
        let result = unsafe {
            match erasures {
                None => {
                    (api.decode)(self.handle, encoded.as_ptr(), encoded.len(), msg.as_mut_ptr())
                }
                Some(erasures) => (api.decode_with_erasures)(
                    self.handle,
                    encoded.as_ptr(),
                    encoded.len(),
                    erasures.as_ptr(),
                    erasures.len(),
                    msg.as_mut_ptr(),
                ),
            }
        };
        self.library.output(result, msg)
    }
}

impl Drop for SharedRs<'_> {
    fn drop(&mut self) {
        // SAFETY: the handle is live and not used again.
        unsafe { (self.library.rs.destroy)(self.handle) }
    }
}

impl Library for SharedLibrary {
    fn conv(&self, order: usize, polynomials: &[u16], long: bool) -> Option<Box<dyn Conv + '_>> {
        let api = if long { &self.conv_sse } else { &self.conv };
        // SAFETY: the pointer covers `rate` polynomials.
        let handle = unsafe { (api.create)(polynomials.len(), order, polynomials.as_ptr()) };
        (!handle.is_null())
            .then(|| Box::new(SharedConv { library: self, api, handle }) as Box<dyn Conv>)
    }

    fn rs(&self, poly: u16, first_root: u8, gap: u8, num_roots: usize) -> Option<Box<dyn Rs + '_>> {
        // SAFETY: this function takes no pointers.
        let handle = unsafe { (self.rs.create)(poly, first_root, gap, num_roots) };
        (!handle.is_null())
            .then(|| Box::new(SharedRs { library: self, handle, num_roots }) as Box<dyn Rs>)
    }
}

impl fec::Library for SharedLibrary {
    fn rs(&self, params: &RsParams, msg: &[u8], damage: &[u8], erasures: &[i32]) -> Vec<u8> {
        let api = &self.fec_rs;
        let num_roots = params.num_roots;
        // SAFETY: the block holds the message and the parity.
        unsafe {
            let handle = (api.init)(
                8,
                params.poly.into(),
                params.first_root.into(),
                params.gap.into(),
                num_roots as c_int,
                params.pad as c_uint,
            );
            assert!(!handle.is_null());
            let mut block = msg.to_vec();
            block.resize(msg.len() + num_roots, 0);
            (api.encode)(handle, msg.as_ptr(), block[msg.len()..].as_mut_ptr());
            let mut out = block[msg.len()..].to_vec();
            for (byte, damage) in block.iter_mut().zip(damage) {
                *byte ^= damage;
            }
            (api.decode)(handle, block.as_mut_ptr(), erasures.as_ptr(), erasures.len() as c_int);
            (api.free)(handle);
            out.extend(block);
            out
        }
    }

    fn viterbi(&self, code: usize, bits: usize, calls: &[Call]) -> Vec<u8> {
        let api = &self.fec_viterbi[code];
        let rate = fec::CODES[code].1.len();
        let mut out = vec![];
        // SAFETY: the decoder is live until `delete`, and buffers hold as many symbols
        // or bits as the calls say.
        unsafe {
            let handle = (api.create)(bits as c_int);
            for call in calls {
                match call {
                    Call::Init => {
                        out.push((api.init)(handle, 0) as u8);
                    }
                    Call::Update(soft) => {
                        let groups = (soft.len() / rate) as c_int;
                        out.push((api.update)(handle, soft.as_ptr(), groups) as u8);
                    }
                    &Call::Chainback(bits) => {
                        let mut decoded = vec![CANARY; bits / 8 + SLACK];
                        let result =
                            (api.chainback)(handle, decoded.as_mut_ptr(), bits as c_uint, 0);
                        out.push(result as u8);
                        out.extend(decoded);
                    }
                }
            }
            (api.delete)(handle);
        }
        out
    }
}
