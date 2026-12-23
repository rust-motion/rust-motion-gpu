#![allow(dead_code)]

use rust_motion_gpu::{Device, Error};

/// The system Metal device, or `None` when there is none and `RUST_MOTION_REQUIRE_GPU` is unset.
pub fn device() -> Option<Device> {
    let required =
        std::env::var_os("RUST_MOTION_REQUIRE_GPU").is_some_and(|v| !v.is_empty() && v != "0");
    match Device::system_default() {
        Ok(device) => Some(device),
        Err(Error::NoDevice) if !required => {
            eprintln!("skipped: no Metal device");
            None
        }
        Err(error) => panic!("{error}"),
    }
}
