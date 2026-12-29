use glim_graph::Key;

/// A variable name made of a letter and a number, such as `x12` for the pose of frame 12.
/// GTSAM: `Symbol`.
///
/// GLIM uses `x` for poses, `v` for velocities, `b` for IMU biases and `e` for the poses at the ends
/// of a submap. The letter is in the highest byte. This decides the numeric order of the keys (all
/// biases, then all velocities, then all poses), which breaks ties in the elimination order.
pub fn symbol(letter: char, index: u64) -> Key {
    let letter = u8::try_from(letter).expect("the letter has to fit into one byte");
    (u64::from(letter) << 56) | index
}

/// The letter of a [`symbol`].
pub fn symbol_letter(key: Key) -> char {
    char::from((key >> 56) as u8)
}
