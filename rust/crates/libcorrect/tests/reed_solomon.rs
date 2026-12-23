use libcorrect::reed_solomon::{CCSDS, PRIMITIVE_POLYNOMIALS, STANDARD};
use libcorrect::{Error, ReedSolomon};
use std::thread;

fn message(len: usize) -> Vec<u8> {
    (0..len as u32).map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8).collect()
}

fn encode(rs: &ReedSolomon, msg: &[u8]) -> Vec<u8> {
    let mut encoded = vec![0; msg.len() + rs.num_roots()];
    assert_eq!(rs.encode(msg, &mut encoded), Ok(encoded.len()));
    encoded
}

#[test]
fn corrects_up_to_capacity() {
    for poly in PRIMITIVE_POLYNOMIALS {
        for num_roots in [1, 2, 3, 8, 32, 33, 64, 100, 254] {
            let rs = ReedSolomon::new(poly, 1, 1, num_roots).unwrap();
            for len in [1, rs.max_message_len().div_ceil(2), rs.max_message_len()] {
                let msg = message(len);
                let sent = encode(&rs, &msg);
                let total = sent.len();
                for erasures in [0, 1, num_roots / 2, num_roots] {
                    // Distinct positions, because 101 is coprime to every length here.
                    let positions: Vec<usize> = (0..255)
                        .map(|i| i * 101 % 255)
                        .filter(|&position| position < total)
                        .take(erasures + (num_roots - erasures) / 2)
                        .collect();
                    let mut received = sent.clone();
                    for &position in &positions {
                        received[position] ^= position as u8 | 1;
                    }
                    let known: Vec<u8> =
                        positions.iter().take(erasures).map(|&position| position as u8).collect();
                    let mut decoded = vec![0; len];
                    assert_eq!(rs.decode_with_erasures(&received, &known, &mut decoded), Ok(len));
                    assert_eq!(decoded, msg, "{poly:#x} {num_roots} {len} {erasures}");
                }
            }
        }
    }
}

#[test]
fn corrects_a_single_error_anywhere() {
    let rs = ReedSolomon::new(CCSDS, 112, 11, 32).unwrap();
    let msg = message(223);
    let sent = encode(&rs, &msg);
    for position in 0..255 {
        let mut received = sent.clone();
        received[position] ^= 0x40;
        let mut decoded = [0; 223];
        assert_eq!(rs.decode(&received, &mut decoded), Ok(223));
        assert_eq!(decoded[..], msg, "position {position}");
    }
}

#[test]
fn reports_uncorrectable_blocks() {
    let rs = ReedSolomon::new(STANDARD, 1, 1, 32).unwrap();
    let mut received = encode(&rs, &message(223));
    for (i, byte) in received.iter_mut().step_by(5).enumerate() {
        *byte ^= i as u8 | 1;
    }
    let mut decoded = [7; 223];
    assert_eq!(rs.decode(&received, &mut decoded), Err(Error::Uncorrectable));
    assert_eq!(decoded, [7; 223], "a failed decode leaves the output alone");
}

#[test]
fn rejects_invalid_parameters() {
    let invalid = |poly, num_roots| {
        assert_eq!(
            ReedSolomon::new(poly, 1, 1, num_roots).err(),
            Some(Error::InvalidParameters),
            "{poly:#x} {num_roots}"
        );
    };
    invalid(STANDARD, 0);
    invalid(STANDARD, 255);
    // Irreducible, but x does not generate the whole field.
    invalid(0x11b, 32);
    invalid(0x1d, 32);
    invalid(0x100, 32);
}

#[test]
fn rejects_invalid_lengths() {
    let rs = ReedSolomon::new(STANDARD, 1, 1, 32).unwrap();
    let mut out = [0; 256];
    assert_eq!(rs.encode(&[0; 224], &mut out), Err(Error::InvalidLength));
    assert_eq!(rs.encode(&[0; 223], &mut out[..254]), Err(Error::OutputTooSmall));
    assert_eq!(rs.parity(&[0; 224], &mut out[..32]), Err(Error::InvalidLength));
    assert_eq!(rs.parity(&[0; 223], &mut out[..31]), Err(Error::OutputTooSmall));
    assert_eq!(rs.decode(&[0; 256], &mut out), Err(Error::InvalidLength));
    assert_eq!(rs.decode(&[0; 31], &mut out), Err(Error::InvalidLength));
    assert_eq!(rs.decode(&[0; 255], &mut out[..222]), Err(Error::OutputTooSmall));
    assert_eq!(rs.decode_with_erasures(&[0; 255], &[0; 33], &mut out), Err(Error::InvalidLength));
}

#[test]
fn empty_message() {
    let rs = ReedSolomon::new(STANDARD, 1, 1, 32).unwrap();
    let mut encoded = encode(&rs, &[]);
    assert_eq!(encoded, [0; 32]);
    encoded[3] = 1;
    assert_eq!(rs.decode(&encoded, &mut []), Ok(0));
}

#[test]
fn one_codec_serves_many_threads() {
    let rs = ReedSolomon::new(CCSDS, 1, 1, 32).unwrap();
    thread::scope(|scope| {
        for id in 0..8u8 {
            let rs = &rs;
            scope.spawn(move || {
                let msg = vec![id; 223];
                let mut received = encode(rs, &msg);
                received[usize::from(id)] ^= 0xff;
                let mut decoded = [0; 223];
                rs.decode(&received, &mut decoded).unwrap();
                assert_eq!(decoded[..], msg);
            });
        }
    });
}
