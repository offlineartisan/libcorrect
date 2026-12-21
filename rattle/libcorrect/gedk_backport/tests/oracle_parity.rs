use std::fs;
use std::path::PathBuf;

use libcorrect_gedk::dsp::{
    Convolutional, ReedSolomon, CONV_R12_7_POLY, CONV_R12_9_POLY, CONV_R13_7_POLY, RS_POLY_CCSDS,
    RS_POLY_STD,
};
use libcorrect_gedk::ui::LibCorrectView;

fn oracle_path(sub: &str, file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(sub)
        .join(file)
}

fn read_bin(sub: &str, file: &str) -> Vec<u8> {
    let p = oracle_path(sub, file);
    fs::read(&p).unwrap_or_else(|e| panic!("failed to read {}: {}", p.display(), e))
}

fn check_conv(tag: &str, inv_rate: usize, order: usize, poly: &[u16], enc_bits: usize) {
    let msg = read_bin("inputs", &format!("{tag}_msg.bin"));
    let enc_hard_noisy = read_bin("inputs", &format!("{tag}_enc_hard_noisy.bin"));
    let soft_noisy = read_bin("inputs", &format!("{tag}_soft_noisy.bin"));

    let golden_enc = read_bin("golden", &format!("{tag}_encoded.bin"));
    let golden_hard = read_bin("golden", &format!("{tag}_decoded_hard.bin"));
    let golden_soft = read_bin("golden", &format!("{tag}_decoded_soft.bin"));

    let mut conv = Convolutional::new(inv_rate, order, poly);
    assert_eq!(conv.encode_len(msg.len()), enc_bits);

    let mut enc = vec![0u8; golden_enc.len()];
    let written = conv.encode(&msg, &mut enc);
    assert_eq!(written, enc_bits);
    assert_eq!(enc, golden_enc, "{tag}: encode mismatch");

    let mut dec_hard = vec![0u8; golden_enc.len()];
    let hard_len = conv.decode_hard(&enc_hard_noisy, enc_bits, &mut dec_hard);
    assert_eq!(hard_len as usize, golden_hard.len(), "{tag}: hard_len");
    assert_eq!(
        &dec_hard[..golden_hard.len()],
        &golden_hard[..],
        "{tag}: hard decode mismatch"
    );

    let mut dec_soft = vec![0u8; golden_enc.len()];
    let soft_len = conv.decode_soft(&soft_noisy, enc_bits, &mut dec_soft);
    assert_eq!(soft_len as usize, golden_soft.len(), "{tag}: soft_len");
    assert_eq!(
        &dec_soft[..golden_soft.len()],
        &golden_soft[..],
        "{tag}: soft decode mismatch"
    );
}

fn check_rs(
    tag: &str,
    poly: u16,
    fcr: u8,
    gap: u8,
    nroots: usize,
    has_erasures: bool,
    has_uncorr: bool,
) {
    let msg = read_bin("inputs", &format!("{tag}_msg.bin"));
    let corrupt_err = read_bin("inputs", &format!("{tag}_corrupt_err.bin"));
    let corrupt_er = read_bin("inputs", &format!("{tag}_corrupt_er.bin"));

    let golden_enc = read_bin("golden", &format!("{tag}_encoded.bin"));
    let golden_err = read_bin("golden", &format!("{tag}_decoded_err.bin"));
    let golden_er = read_bin("golden", &format!("{tag}_decoded_er.bin"));

    let mut rs = ReedSolomon::new(poly, fcr, gap, nroots);
    let mut enc = vec![0u8; golden_enc.len()];
    assert_eq!(rs.encode(&msg, &mut enc), 255);
    assert_eq!(enc, golden_enc, "{tag}: rs encode mismatch");

    let mut dec_err = vec![0u8; msg.len()];
    assert_eq!(rs.decode(&corrupt_err, &mut dec_err), msg.len() as isize);
    assert_eq!(dec_err, golden_err, "{tag}: rs decode_err mismatch");

    let erasures = if has_erasures {
        read_bin("inputs", &format!("{tag}_erasures.bin"))
    } else {
        Vec::new()
    };
    let mut dec_er = vec![0u8; msg.len()];
    assert_eq!(
        rs.decode_with_erasures(&corrupt_er, &erasures, &mut dec_er),
        msg.len() as isize
    );
    assert_eq!(dec_er, golden_er, "{tag}: rs decode_er mismatch");

    if has_uncorr {
        let corrupt_uncorr = read_bin("inputs", &format!("{tag}_corrupt_uncorr.bin"));
        let mut tmp = vec![0u8; msg.len()];
        assert_eq!(
            rs.decode(&corrupt_uncorr, &mut tmp),
            -1,
            "{tag}: expected -1"
        );
    }
}

#[test]
fn gedk_ui_anchor() {
    let v = LibCorrectView::default();
    assert_eq!(v.conv_order, 7);
    assert_eq!(v.rs_nroots, 32);
}

#[test]
fn conv_r12_k7_parity() {
    check_conv("conv_r12_k7", 2, 7, &CONV_R12_7_POLY, 4112);
    check_conv("conv_r12_k7_z", 2, 7, &CONV_R12_7_POLY, 1040);
}

#[test]
fn conv_r13_k7_parity() {
    check_conv("conv_r13_k7", 3, 7, &CONV_R13_7_POLY, 6168);
}

#[test]
fn conv_r12_k9_parity() {
    check_conv("conv_r12_k9", 2, 9, &CONV_R12_9_POLY, 2068);
}

#[test]
fn rs_255_223_std_and_short_parity() {
    check_rs("rs_255_223_std", RS_POLY_STD, 1, 1, 32, true, true);
    check_rs("rs_short_111", RS_POLY_STD, 1, 1, 32, true, false);
    check_rs("rs_255_223_zero", RS_POLY_STD, 1, 1, 32, false, false);
}

#[test]
fn rs_ccsds_and_239_parity() {
    check_rs("rs_255_223_ccsds", RS_POLY_CCSDS, 112, 11, 32, true, false);
    check_rs("rs_255_239_std", RS_POLY_STD, 1, 1, 16, true, true);
}
