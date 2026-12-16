//! The byte reader every harness of this repository decodes its input
//! with, the Rust side of the C++ harnesses' `ByteReader`: reads past the
//! end return 0, and multi-byte values are little-endian.

pub(crate) struct Reader<'a> {
    data: &'a [u8],
    next: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Reader { data, next: 0 }
    }

    pub(crate) fn u8(&mut self) -> u8 {
        let b = self.data.get(self.next).copied().unwrap_or(0);
        if self.next < self.data.len() {
            self.next += 1;
        }
        b
    }

    pub(crate) fn i8(&mut self) -> i8 {
        self.u8() as i8
    }

    pub(crate) fn u16(&mut self) -> u16 {
        u16::from_le_bytes([self.u8(), self.u8()])
    }

    pub(crate) fn i16(&mut self) -> i16 {
        self.u16() as i16
    }

    pub(crate) fn u32(&mut self) -> u32 {
        u32::from_le_bytes([self.u8(), self.u8(), self.u8(), self.u8()])
    }

    pub(crate) fn u64(&mut self) -> u64 {
        u64::from(self.u32()) | (u64::from(self.u32()) << 32)
    }

    pub(crate) fn fill(&mut self, out: &mut [i8]) {
        for v in out {
            *v = self.i8();
        }
    }

    pub(crate) fn fill_i16(&mut self, out: &mut [i16]) {
        for v in out {
            *v = self.i16();
        }
    }
}

/// Inside the C++ contract (`Contract`), or anywhere (`Wide`, Rust only).
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Mode {
    Contract,
    Wide,
}
