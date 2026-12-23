/// GF(2⁸) as powers of a primitive element α.
pub(super) struct Field {
    /// α^i for i in 0..510, which covers any sum of two logarithms.
    exp: [u8; 510],
    /// Logarithms of nonzero elements, in 0..255.
    log: [u8; 256],
}

impl Field {
    /// Returns `None` unless `polynomial` has degree 8 and is primitive, so that
    /// the powers of α reach every nonzero element.
    pub(super) fn new(polynomial: u16) -> Option<Self> {
        if polynomial >> 8 != 1 {
            return None;
        }
        let (mut exp, mut log) = ([0; 510], [0; 256]);
        let mut element = 1u16;
        for i in 0..255 {
            if element == 0 || (i > 0 && element == 1) {
                return None;
            }
            exp[i] = element as u8;
            exp[i + 255] = element as u8;
            log[usize::from(element)] = i as u8;
            element <<= 1;
            if element > 255 {
                element ^= polynomial;
            }
        }
        (element == 1).then_some(Self { exp, log })
    }

    /// α^`power`.
    pub(super) fn exp(&self, power: usize) -> u8 {
        self.exp[power % 255]
    }

    /// The logarithm of a nonzero element.
    pub(super) fn log(&self, element: u8) -> usize {
        debug_assert_ne!(element, 0);
        usize::from(self.log[usize::from(element)])
    }

    pub(super) fn mul(&self, a: u8, b: u8) -> u8 {
        if a == 0 || b == 0 { 0 } else { self.exp[self.log(a) + self.log(b)] }
    }

    /// `a / b`, or zero if either is zero.
    pub(super) fn div(&self, a: u8, b: u8) -> u8 {
        if a == 0 || b == 0 { 0 } else { self.exp[self.log(a) + 255 - self.log(b)] }
    }

    /// A nonzero element raised to `power`.
    pub(super) fn pow(&self, element: u8, power: usize) -> u8 {
        self.exp(self.log(element) * power)
    }
}

#[cfg(test)]
mod tests {
    use super::super::PRIMITIVE_POLYNOMIALS;
    use super::*;

    /// Shift-and-add multiplication, with no tables.
    fn mul_reference(a: u8, b: u8, polynomial: u16) -> u8 {
        let mut product = 0u16;
        for bit in (0..8).rev() {
            product <<= 1;
            if product > 255 {
                product ^= polynomial;
            }
            if b >> bit & 1 == 1 {
                product ^= u16::from(a);
            }
        }
        product as u8
    }

    #[test]
    fn accepts_exactly_the_primitive_polynomials() {
        let accepted: Vec<u16> = (0..=u16::MAX).filter(|&p| Field::new(p).is_some()).collect();
        assert_eq!(accepted, PRIMITIVE_POLYNOMIALS);
    }

    #[test]
    fn arithmetic_is_exhaustively_correct() {
        for polynomial in PRIMITIVE_POLYNOMIALS {
            let field = Field::new(polynomial).unwrap();
            for a in 0..=255 {
                for b in 0..=255 {
                    let product = field.mul(a, b);
                    assert_eq!(product, mul_reference(a, b, polynomial));
                    if b != 0 {
                        assert_eq!(field.div(product, b), a);
                    }
                }
            }
        }
    }
}
