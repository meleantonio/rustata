//! A number of 128 bits that stands for the cells of a column: equal numbers mean equal bits in
//! every row, `-0`, the 27 missing values and texts included.
//!
//! The mixing is that of XXH3, whose long inputs also go through eight sums of products of 32 bits.
//! A column of a million numbers takes less than a millisecond, on every processor and in the
//! browser. It is no protection against somebody who looks for two columns with the same number, and
//! need not be: a session compares only its own columns.

use super::types::{ColumnData, StrLValue};

const LANES: usize = 8;
const STRIPE: usize = LANES * size_of::<u64>();
/// Stripes until the sums are mixed.
const BLOCK: usize = 16;

/// Bits without a pattern: the first numbers of SplitMix64.
const SECRET: [u64; LANES + BLOCK + LANES] = {
    let mut secret = [0; LANES + BLOCK + LANES];
    let (mut state, mut i) = (0x5275_7374_6174_6121u64, 0);
    while i < secret.len() {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        secret[i] = z ^ (z >> 31);
        i += 1;
    }
    secret
};

struct Mixer {
    sums: [u64; LANES],
    /// Stripes since the sums were mixed.
    stripes: usize,
    /// What does not fill a stripe yet.
    rest: [u8; STRIPE],
    filled: usize,
    length: u64,
}

impl Mixer {
    fn new() -> Self {
        let mut sums = [0; LANES];
        sums.copy_from_slice(&SECRET[BLOCK..BLOCK + LANES]);
        Self {
            sums,
            stripes: 0,
            rest: [0; STRIPE],
            filled: 0,
            length: 0,
        }
    }

    #[inline]
    fn add_stripe(&mut self, stripe: &[u8; STRIPE]) {
        let mut cells = [0u64; LANES];
        for (cell, bytes) in cells.iter_mut().zip(stripe.as_chunks().0) {
            *cell = u64::from_le_bytes(*bytes);
        }
        let secret = &SECRET[self.stripes..self.stripes + LANES];
        for lane in 0..LANES {
            let keyed = cells[lane] ^ secret[lane];
            // The cell itself goes to the neighbour: a product of zero forgets one of its halves.
            self.sums[lane] = self.sums[lane]
                .wrapping_add(cells[lane ^ 1])
                .wrapping_add((keyed & 0xffff_ffff).wrapping_mul(keyed >> 32));
        }
        self.stripes += 1;
        if self.stripes == BLOCK {
            self.stripes = 0;
            for (sum, secret) in self.sums.iter_mut().zip(&SECRET[BLOCK..]) {
                *sum = (*sum ^ (*sum >> 47) ^ secret).wrapping_mul(0x9e37_79b1);
            }
        }
    }

    fn add(&mut self, mut bytes: &[u8]) {
        self.length = self.length.wrapping_add(bytes.len() as u64);
        if self.filled > 0 {
            let (head, tail) = bytes.split_at(bytes.len().min(STRIPE - self.filled));
            self.rest[self.filled..self.filled + head.len()].copy_from_slice(head);
            self.filled += head.len();
            bytes = tail;
            if self.filled < STRIPE {
                return;
            }
            self.filled = 0;
            let full = self.rest;
            self.add_stripe(&full);
        }
        let (stripes, rest) = bytes.as_chunks();
        for stripe in stripes {
            self.add_stripe(stripe);
        }
        self.rest[..rest.len()].copy_from_slice(rest);
        self.filled = rest.len();
    }

    /// A text with its length, so that `"ab", "c"` is not `"a", "bc"`.
    fn add_text(&mut self, text: &[u8]) {
        self.add(&(text.len() as u64).to_le_bytes());
        self.add(text);
    }

    fn end(mut self) -> u128 {
        let length = self.length;
        self.rest[self.filled..].fill(0);
        let last = self.rest;
        self.add_stripe(&last);
        let half = |from: usize, start: u64| {
            let pairs = self.sums.as_chunks::<2>().0.iter();
            let secrets = SECRET[from..].as_chunks::<2>().0;
            let sum = pairs.zip(secrets).fold(start, |all, (pair, secret)| {
                let product = u128::from(pair[0] ^ secret[0]) * u128::from(pair[1] ^ secret[1]);
                all.wrapping_add(product as u64 ^ (product >> 64) as u64)
            });
            let sum = (sum ^ (sum >> 37)).wrapping_mul(0x1656_6791_9e37_79f9);
            sum ^ (sum >> 32)
        };
        let low = half(3, length.wrapping_mul(0x9e37_79b1_85eb_ca87));
        let high = half(LANES + 7, !length.wrapping_mul(0xc2b2_ae3d_27d4_eb4f));
        u128::from(low) | u128::from(high) << 64
    }
}

impl ColumnData {
    /// See the module. The type of the column is part of it, also the length of a `str#`.
    pub(crate) fn fingerprint(&self) -> u128 {
        let mut mixer = Mixer::new();
        // `str8` and `strL` have no number in common with the other types.
        mixer.add_text(self.storage_type().to_string().as_bytes());
        match self {
            Self::Byte(cells) => mixer.add(cells.as_raw_bytes()),
            Self::Int(cells) => mixer.add(cells.as_raw_bytes()),
            Self::Long(cells) => mixer.add(cells.as_raw_bytes()),
            Self::Float(cells) => mixer.add(cells.as_raw_bytes()),
            Self::Double(cells) => mixer.add(cells.as_raw_bytes()),
            Self::Str(texts) => {
                (0..texts.len()).for_each(|row| mixer.add_text(texts.bytes_at(row)))
            }
            Self::StrL(texts) => {
                for text in texts {
                    mixer.add(&[u8::from(matches!(text, StrLValue::Binary(_)))]);
                    mixer.add_text(text.as_bytes());
                }
            }
        }
        mixer.end()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::{BLOCK, Mixer, STRIPE};
    use crate::dataset::{
        ColumnData, FixedStrColumn, PackedByte, PackedDouble, PackedFloat, PackedInt, PackedLong,
        StrLValue,
    };

    fn of_bytes(bytes: &[u8]) -> u128 {
        let mut mixer = Mixer::new();
        mixer.add(bytes);
        mixer.end()
    }

    fn doubles(values: &[f64]) -> u128 {
        let cells = values.iter().map(|&value| PackedDouble::from_raw(value));
        ColumnData::Double(cells.collect()).fingerprint()
    }

    #[test]
    fn it_does_not_matter_in_which_parts_the_bytes_come() {
        let bytes: Vec<u8> = (0..5000u32).map(|i| (i * i % 251) as u8).collect();
        let at_once = of_bytes(&bytes);
        for step in [1, 3, 63, 64, 65, 1000] {
            let mut mixer = Mixer::new();
            bytes.chunks(step).for_each(|part| mixer.add(part));
            assert_eq!(mixer.end(), at_once, "{step}");
        }
    }

    /// Whatever bit changes, about half of the bits of the result do.
    #[test]
    fn every_bit_counts() {
        for length in [1, 8, 63, 64, 65, STRIPE * BLOCK, 3 * STRIPE * BLOCK + 17] {
            let mut bytes: Vec<u8> = (0..length).map(|i| (i % 7) as u8).collect();
            let before = of_bytes(&bytes);
            let (mut fewest, mut all, mut flips) = (u32::MAX, 0, 0);
            for bit in (0..8 * length).step_by(1 + length / 300) {
                bytes[bit / 8] ^= 1 << (bit % 8);
                let changed = (of_bytes(&bytes) ^ before).count_ones();
                bytes[bit / 8] ^= 1 << (bit % 8);
                fewest = fewest.min(changed);
                (all, flips) = (all + changed, flips + 1);
            }
            assert!(fewest > 25, "{length}: {fewest} bits");
            let mean = f64::from(all) / f64::from(flips);
            assert!((mean - 64.0).abs() < 4.0, "{length}: {mean} bits");
        }
    }

    /// Small whole numbers in other orders, as data have them, with all zeros but one.
    #[test]
    fn similar_columns_differ() {
        let mut found = HashSet::new();
        let mut columns = 0;
        for rows in [3, 7, 8, 9, 40, 200] {
            let plain: Vec<f64> = (0..rows).map(|row| f64::from(row % 5)).collect();
            assert!(found.insert(doubles(&plain)));
            columns += 1;
            for a in 0..rows as usize {
                let mut one = vec![0.0; rows as usize];
                for value in [1.0, 2.0, -0.0, f64::from_bits(1)] {
                    one[a] = value;
                    assert!(found.insert(doubles(&one)), "{rows} rows, {value} in {a}");
                    columns += 1;
                }
                for b in 0..a {
                    if plain[a] != plain[b] {
                        let mut swapped = plain.clone();
                        swapped.swap(a, b);
                        assert!(found.insert(doubles(&swapped)), "{rows} rows, {a} and {b}");
                        columns += 1;
                    }
                }
            }
            assert!(found.insert(doubles(&vec![0.0; rows as usize])));
            columns += 1;
        }
        assert!(found.len() == columns && columns > 10_000);
        // Each half alone is a good number, too.
        for half in [0, 64] {
            let halves: HashSet<u64> = found.iter().map(|all| (all >> half) as u64).collect();
            assert_eq!(halves.len(), columns);
        }
    }

    #[test]
    fn types_and_texts_differ() {
        let texts = |width, texts: &[&str]| {
            let mut column = FixedStrColumn::with_capacity(width, texts.len());
            texts
                .iter()
                .for_each(|text| column.push_bytes(text.as_bytes()));
            ColumnData::Str(column)
        };
        let long = |texts: &[&str]| {
            let texts = texts.iter().map(|text| StrLValue::Text(text.to_string()));
            ColumnData::StrL(texts.collect())
        };
        let columns = [
            ColumnData::Byte(
                [0, 0, 0, 0, 0, 0, 0, 0]
                    .map(PackedByte::finite)
                    .into_iter()
                    .collect(),
            ),
            ColumnData::Int([0, 0, 0, 0].map(PackedInt::finite).into_iter().collect()),
            ColumnData::Long([0, 0].map(PackedLong::finite).into_iter().collect()),
            ColumnData::Float([0.0, 0.0].map(PackedFloat::from_raw).into_iter().collect()),
            ColumnData::Double([0.0].map(PackedDouble::from_raw).into_iter().collect()),
            ColumnData::Double([-0.0].map(PackedDouble::from_raw).into_iter().collect()),
            texts(3, &["ab", "c"]),
            texts(3, &["a", "bc"]),
            texts(4, &["ab", "c"]),
            texts(3, &["ab", "c", ""]),
            texts(40, &["ab", "c"]),
            texts(40, &["a", "bc"]),
            long(&["ab", "c"]),
            long(&["a", "bc"]),
            ColumnData::StrL(vec![
                StrLValue::Binary(b"ab".to_vec()),
                StrLValue::Text("c".to_string()),
            ]),
        ];
        let found: HashSet<u128> = columns.iter().map(ColumnData::fingerprint).collect();
        assert_eq!(found.len(), columns.len());
        let copy = columns[6].clone();
        assert_eq!(copy.fingerprint(), columns[6].fingerprint());
    }
}
