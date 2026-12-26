# MVP acceptance criteria and implementation order
1. Establish domain, configuration and adapter contracts. Reject malformed settings before processing.
2. Convert YOLO26n predictions for person, bicycle, car, motorcycle, bus and truck into independent detections. Keep model resizing inside the adapter.
3. Associate detections deterministically by class and centroid distance. Retain unmatched identities for a configurable number of updates.
4. Stream local video, annotate observed objects, and produce an MP4 at source dimensions and nominal FPS. Handle ordinary completion, failures and interruption.
5. Expose both modes through a headless CLI. Record measured source rate, throughput and stage latencies.
6. Exercise offline tests, generated video integration and an optional explicit real-checkpoint test. Check formatting and lint.

ByteTrack, trajectory analysis, ROI, structured exports, hardware comparisons and Streamlit belong to subsequent releases.
