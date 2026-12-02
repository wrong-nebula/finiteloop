#![no_std]
#![crate_type = "lib"]

#[no_mangle]
pub unsafe extern "C" fn ct_cmov_buf32(dst: *mut u8, src: *const u8, cond: u64) {
    let mask = (0u64.wrapping_sub(cond & 1)) as u8;
    let mut i = 0usize;
    while i < 32 {
        let dv = *dst.add(i);
        let sv = *src.add(i);
        *dst.add(i) = (dv & !mask) | (sv & mask);
        i += 1;
    }
}
