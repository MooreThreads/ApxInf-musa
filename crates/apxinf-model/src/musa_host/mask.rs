pub(super) fn inference_prefixes(
    prefix: usize,
    frame: usize,
    video_end: usize,
    total: usize,
) -> [(usize, usize); 5] {
    let first_frame_end = prefix + frame;
    [
        (1, video_end),
        (prefix, prefix),
        (first_frame_end, first_frame_end),
        (video_end, video_end),
        (total, total),
    ]
}
