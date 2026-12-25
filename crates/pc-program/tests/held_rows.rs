//! PC_STREAM_HELD=auto: the streamed weight rows a session's devices keep.
#![cfg(feature = "gpu")]
use pc_program::replica::{held_room, held_share, set_auto_share};

/// One device: every row kept when they all fit, else weight frames; two: the share there is room for.
#[test]
fn one_device_keeps_all_or_none() {
    std::env::set_var("PC_STREAM_HELD", "auto");
    set_auto_share(1.0);
    assert_eq!(held_share(1), Some(1.0));
    assert_eq!(held_room(100, 1)[0], 128);
    assert_eq!(held_share(2), Some(0.5));
    set_auto_share(0.3);
    assert_eq!(held_share(1), None);
    assert_eq!(held_share(2), Some(0.3));
    assert_eq!(held_room(100, 2)[..2], [32, 96]);
    set_auto_share(1.0);
    std::env::remove_var("PC_STREAM_HELD");
    assert_eq!(held_share(1), None);
}
