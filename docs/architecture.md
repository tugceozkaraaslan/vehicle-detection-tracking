# Architecture
The CLI is the composition root. It owns video resource lifetimes and supplies the pipeline with an iterable source, detector, optional tracker, renderer and sink. Only the pipeline orders stages.

```mermaid
flowchart LR
 CLI --> Pipeline
 Source -->|FrameData| Pipeline
 Pipeline -->|BGR image| Detector
 Detector -->|detections| Pipeline
 Pipeline -->|detections and source time| Tracker
 Tracker -->|observed tracks| Pipeline
 Pipeline --> Renderer
 Pipeline --> Writer
```

```mermaid
classDiagram
 ObjectDetector <|.. YoloDetector
 ObjectTracker <|.. CentroidTracker
 VideoSource <|.. OpenCVVideoSource
 Detection *-- BoundingBox
 TrackedObject *-- Detection
 Pipeline o-- ObjectDetector
 Pipeline o-- ObjectTracker
```

Composition keeps inference replaceable in offline tests. The source performs no resizing. Delegating letterboxing to the detector avoids a second coordinate transform. Global greedy distance matching prioritizes simplicity and reproducibility over optimal assignment. The tracker stores only the last observation and miss count. A temporary MP4 and verification pass cost additional disk I/O but keep incomplete output out of the destination.
