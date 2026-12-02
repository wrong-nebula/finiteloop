#![no_std]
#![crate_type = "lib"]

#[no_mangle]
pub unsafe extern "C" fn ct_cmov_xor32(dst: *mut u8, src: *const u8, choice: u8) {
    let m = 0u8.wrapping_sub(choice & 1);
    let mut i = 0usize;
    while i < 32 {
        let a = *dst.add(i);
        let b = *src.add(i);
        *dst.add(i) = a ^ (m & (a ^ b));
        i += 1;
    }
}
