# Contracts
Coordinates are finite original-image pixels in xyxy order. Left and top edges are inclusive and right and bottom edges exclusive. Width and height must be positive. Confidence lies in [0,1]. Frame images are nonempty uint8 BGR arrays. The renderer owns its output copy. Stages treat source arrays as read-only.

Source indices are zero-based. Timestamps are elapsed source seconds. Use monotonic presentation timestamps when available, falling back to index differences at nominal source FPS. MP4 output uses constant nominal FPS. Variable-frame-rate playback timing can therefore change.

Detector input is one original image and output is a sequence of canonical detections, possibly empty. Tracker input is one detection sequence and its timestamp per processed frame. Outputs include only observed positions. A missed update consumes one tolerance unit regardless of elapsed time. Skipped frames increase centroid displacement and can break association. Crossing and occlusion can switch or fragment identities. Reset begins a new identity namespace.

Processing errors propagate to the composition root. No file is published until the encoder closes and verification succeeds. The CLI reports failure or interruption through its process exit code.
