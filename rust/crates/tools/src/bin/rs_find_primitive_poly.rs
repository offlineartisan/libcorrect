//! Lists the primitive polynomials of degree 8 over GF(2).

/// Whether repeated multiplication by x visits every nonzero field element.
fn is_primitive(poly: u16) -> bool {
    let mut element = 1;
    for power in 1..=255 {
        element <<= 1;
        if element > 0xff {
            element ^= poly;
        }
        if element == 1 {
            return power == 255;
        }
    }
    false
}

fn main() {
    for poly in (0x100..0x200).filter(|&poly| is_primitive(poly)) {
        let terms: Vec<String> = (0..=8)
            .rev()
            .filter(|power| poly >> power & 1 == 1)
            .map(|power| match power {
                0 => "1".into(),
                1 => "x".into(),
                _ => format!("x^{power}"),
            })
            .collect();
        println!("{poly:#x} valid: {}", terms.join(" + "));
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn finds_the_polynomials_that_the_library_accepts() {
        let found: Vec<u16> = (0x100..0x200).filter(|&poly| super::is_primitive(poly)).collect();
        assert_eq!(found, libcorrect::reed_solomon::PRIMITIVE_POLYNOMIALS);
    }
}
