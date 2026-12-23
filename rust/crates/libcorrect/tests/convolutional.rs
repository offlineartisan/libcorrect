use libcorrect::convolutional::{self as codes, Traceback};
use libcorrect::{Convolutional, Error};

const CODES: [(usize, &[u16]); 8] = [
    (6, &codes::R12_6),
    (7, &codes::R12_7),
    (8, &codes::R12_8),
    (9, &codes::R12_9),
    (6, &codes::R13_6),
    (7, &codes::R13_7),
    (8, &codes::R13_8),
    (9, &codes::R13_9),
];

fn message(len: usize) -> Vec<u8> {
    (0..len as u32).map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8).collect()
}

fn encode(conv: &Convolutional, msg: &[u8]) -> (Vec<u8>, usize) {
    let mut encoded = vec![0; conv.encoded_bits(msg.len()).div_ceil(8)];
    let bits = conv.encode(msg, &mut encoded).unwrap();
    (encoded, bits)
}

fn soften(encoded: &[u8], bits: usize) -> Vec<u8> {
    (0..bits).map(|bit| if encoded[bit / 8] >> (7 - bit % 8) & 1 == 1 { 255 } else { 0 }).collect()
}

#[test]
fn round_trips_at_every_length() {
    for (order, polynomials) in CODES {
        for traceback in [Traceback::Short, Traceback::Long] {
            let mut conv = Convolutional::with_traceback(order, polynomials, traceback).unwrap();
            for len in (1..150).chain([999, 5000]) {
                let msg = message(len);
                let (encoded, bits) = encode(&conv, &msg);
                let mut decoded = vec![0; len];
                assert_eq!(conv.decode(&encoded, bits, &mut decoded), Ok(len));
                assert_eq!(decoded, msg, "hard, order {order}, length {len}");
                decoded.fill(0);
                assert_eq!(conv.decode_soft(&soften(&encoded, bits), &mut decoded), Ok(len));
                assert_eq!(decoded, msg, "soft, order {order}, length {len}");
            }
        }
    }
}

#[test]
fn corrects_scattered_errors() {
    for (order, polynomials) in CODES {
        let mut conv = Convolutional::new(order, polynomials).unwrap();
        let msg = message(500);
        let (mut encoded, bits) = encode(&conv, &msg);
        // Isolated errors, further apart than the memory of any of these codes.
        for bit in (10..bits).step_by(61) {
            encoded[bit / 8] ^= 0x80 >> (bit % 8);
        }
        let mut decoded = vec![0; 500];
        conv.decode(&encoded, bits, &mut decoded).unwrap();
        assert_eq!(decoded, msg, "order {order}");
    }
}

#[test]
fn supports_every_order_and_rate() {
    for order in 2..=16 {
        for rate in 2..=8 {
            // Sending the message itself rules out a catastrophic code, in which a few
            // channel errors can cause endless decoding errors.
            let ends = 1 | 1 << (order - 1);
            let polynomials: Vec<u16> = (0..rate)
                .map(|i| if i == 0 { 1 } else { ends | (0x5a3d >> i) as u16 & (ends - 1) })
                .collect();
            let mut conv = Convolutional::new(order, &polynomials).unwrap();
            assert_eq!((conv.order(), conv.rate()), (order, rate));
            let msg = message(20);
            let (encoded, bits) = encode(&conv, &msg);
            assert_eq!(bits, rate * (160 + order + 1));
            let mut decoded = [0; 20];
            conv.decode(&encoded, bits, &mut decoded).unwrap();
            assert_eq!(decoded[..], msg, "order {order} rate {rate}");
        }
    }
}

#[test]
fn rejects_invalid_codes() {
    let invalid = |order, polynomials: &[u16]| {
        assert_eq!(Convolutional::new(order, polynomials).err(), Some(Error::InvalidParameters));
    };
    invalid(1, &[1, 1]);
    invalid(17, &[1, 1]);
    invalid(7, &[]);
    invalid(7, &[0o161]);
    invalid(7, &[1; 9]);
}

#[test]
fn rejects_invalid_lengths() {
    let mut conv = Convolutional::new(7, &codes::R12_7).unwrap();
    let mut msg = [0; 64];
    assert_eq!(conv.encode(&[0; 4], &mut [0; 9]), Err(Error::OutputTooSmall));
    assert_eq!(conv.decode(&[0; 10], 79, &mut msg), Err(Error::InvalidLength));
    assert_eq!(conv.decode(&[0; 9], 80, &mut msg), Err(Error::InvalidLength));
    assert_eq!(conv.decode(&[0; 10], 80, &mut msg[..3]), Err(Error::OutputTooSmall));
    assert_eq!(conv.decode_soft(&[0; 79], &mut msg), Err(Error::InvalidLength));
    // Too short to load the shift register.
    assert_eq!(conv.decode_soft(&[0; 10], &mut msg), Err(Error::InvalidLength));
    assert_eq!(conv.decode_soft(&[], &mut msg), Err(Error::InvalidLength));
    for symbols in 6..60 {
        let len = conv.decoded_len(2 * symbols).unwrap();
        assert_eq!(conv.decode(&[0; 15], 2 * symbols, &mut msg), Ok(len));
        assert_eq!(conv.decode_soft(&vec![0; 2 * symbols], &mut msg), Ok(len));
    }
}

#[test]
fn empty_message() {
    let mut conv = Convolutional::new(7, &codes::R12_7).unwrap();
    let (encoded, bits) = encode(&conv, &[]);
    assert_eq!((&encoded[..], bits), (&[0, 0][..], 16));
    assert_eq!(conv.decode(&encoded, bits, &mut []), Ok(0));
}
