# Senior-Level Interview Questions and Answers

## Purpose

This document is a project-specific senior-level interview preparation pack. The questions and answers are written to help explain the design, tradeoffs, and production thinking behind this robotic vacuum perception system.

The answers are intentionally opinionated and tied to this repository rather than generic textbook responses.

## 1. What problem is this system solving?

This system solves floor-level obstacle perception for a robotic vacuum cleaner using a low-angle RGB camera. It detects household obstacles, estimates approximate distance and relative position, and emits structured outputs for a navigation controller. The important part is that the system is not just an object detector. It is a perception-to-navigation adapter built for a specific robotics use case.

## 2. Why did you choose YOLOv8 for this project?

YOLOv8 is a practical choice because it offers strong real-time detection performance, a mature training/export toolchain, and several model sizes that map well to edge constraints. The project compares `yolov8n`, `yolov8s`, and `yolov8m` because deployment is not just about maximizing mAP. It is about balancing accuracy, FPS, memory, and thermal behavior on likely target hardware.

## 3. Why is a standard object detection dataset not enough for this use case?

Because the robot’s camera viewpoint is unusual. Most public datasets are collected from human eye level or generic web imagery. A robotic vacuum uses a near-floor camera with different occlusions, perspective distortion, scale distribution, motion blur, floor texture dominance, and low-light behavior. Public datasets are useful for transfer learning, but they are not sufficient alone. That is why this project combines public sources with a custom low-angle data collection strategy.

## 4. How is the repository structured like a production ML system rather than a notebook demo?

It separates concerns into packages: data engineering, preprocessing, geometry, inference, navigation, training, evaluation, deployment, and utilities. Configs are externalized into YAML. The CLI orchestrates workflows rather than hiding logic in notebooks. Shared schemas standardize outputs across modules. This is closer to a production system because behavior is reproducible, auditable, and testable.

## 5. Explain the role of `utils/schemas.py`.

`utils/schemas.py` defines the shared contract for detections, frame predictions, navigation commands, camera intrinsics, object-size priors, and benchmark results. In a senior design review, I would call this one of the most important files because it prevents every subsystem from inventing its own representation. That improves maintainability and makes API outputs stable.

## 6. How does the dataset preparation pipeline work?

The dataset pipeline is orchestrated in `data/prepare_dataset.py`. It reads a public dataset registry, loads the canonical label taxonomy, converts or ingests datasets into a staging area, performs source-to-target class mapping, and then creates a unified YOLO-format train/val/test dataset with an Ultralytics `dataset.yaml`. This gives the team a repeatable pipeline for data integration instead of hand-curated folders.

## 7. Why is duplicate detection important in this project?

Near-duplicate leakage can inflate validation metrics, especially in robotics where video frames are highly correlated. If frames from the same short sequence appear in both training and validation, the model may look better than it really is. The duplicate detection module helps identify both exact file duplicates and perceptual near duplicates.

## 8. How do you handle label taxonomy mismatches across public datasets?

The project uses a canonical target taxonomy in `configs/labels.yaml` and example dataset-to-target mappings. This reflects a production truth: public datasets rarely match the exact label space you need. We solve that by defining project labels such as `charging_cable`, `human_foot`, `floor_clutter`, and `water_spill`, then mapping source labels into these target classes when semantically appropriate.

## 9. Why not do perfect depth estimation instead of heuristic distance estimation?

Because the stated goal is practical local navigation support, not metrically perfect 3D reconstruction. Monocular RGB depth is fundamentally ambiguous without stronger assumptions or a learned depth model. This project intentionally uses a blended heuristic based on size priors and ground-plane geometry. It is explainable, lightweight, and easy to deploy. In a more advanced version, I would evaluate learned monocular depth or depth sensor fusion, but the current choice is a deliberate engineering tradeoff.

## 10. Explain the distance estimation strategy.

`geometry/distance.py` blends two estimates. First, a size-based estimate uses object-size priors and the pinhole camera model. Second, a ground-plane estimate uses camera pitch, mounting height, and the bottom-center of the bounding box as an approximate floor contact point. The estimator then blends these values and clamps them to a safe operating range. This is not perfect, but it is more robust than using either signal alone.

## 11. How are relative coordinates estimated?

The coordinate estimator computes the horizontal viewing angle from the detection’s bottom-center pixel and the camera intrinsics. From that, it estimates lateral displacement `x` and forward distance `y` in meters relative to the robot frame. This is enough for a mock navigation controller to choose between stop, avoid, or turn behaviors.

## 12. Why separate navigation from perception?

Perception should produce evidence, not control policy. The navigation adapter consumes detections and risk levels to produce actions. This separation makes the system easier to validate and replace. For example, a future planner could use the same perception output but apply a richer multi-object obstacle avoidance policy.

## 13. What makes the low-light strategy realistic?

It has two layers. First, runtime preprocessing can enhance dark frames with gamma correction, CLAHE, and denoising. Second, phase-2 training fine-tunes on synthetic or real low-light data. That separation is important because enhancement alone is not enough, and fine-tuning alone may still underperform in extreme darkness. The project explicitly recommends comparing raw input, enhanced input, low-light-trained model, and combined enhancement plus training.

## 14. How would you evaluate whether the low-light pipeline is actually helping?

I would create a dedicated low-light evaluation slice and compare at least four conditions: base model raw input, base model enhanced input, low-light fine-tuned model raw input, and low-light fine-tuned model enhanced input. I would measure mAP, recall, and F1 overall, but I would focus especially on safety-critical or hard classes like `pet`, `human_foot`, `charging_cable`, and `water_spill`. I would also compare latency because enhancement adds compute overhead.

## 15. Why include experiment tracking in a project of this size?

Because once you do transfer learning, ablations, and deployment tradeoff analysis, it becomes very easy to lose lineage. Experiment tracking is what lets you explain why a specific checkpoint was chosen, which hyperparameters produced it, and whether a benchmark result corresponds to the correct dataset version. That matters in interviews and matters even more in real teams.

## 16. What is the value of config inheritance in training?

Config inheritance allows phase-2 low-light training to extend phase-1 settings without copy-pasting the full training config. That reduces duplication and makes experiment intent clearer. In a senior-level system, configuration is part of the product. Clean config layering is a sign of maintainable ML engineering.

## 17. How do you think about optimization tradeoffs between YOLOv8n, YOLOv8s, and YOLOv8m?

I would not choose purely from benchmark headlines. I would benchmark all three on target hardware, measure p50 and p95 latency, sustained FPS, memory, and the recall of critical small-object classes. `yolov8n` is likely the deployment default if it preserves enough recall. `yolov8s` is often the best practical balance. `yolov8m` is useful when stronger hardware is available or when the accuracy gains justify the cost.

## 18. How does the benchmarking subsystem reflect production thinking?

It does not stop at validation mAP. It also benchmarks latency, FPS, CPU use, and memory across devices, precisions, and backends. That is important because many ML projects optimize for offline accuracy and ignore deployment constraints. Production systems need accuracy-runtime tradeoff analysis, not a single scalar metric.

## 19. How would you improve the current API for production?

I would add structured request logging, Prometheus metrics, authentication, rate limiting, backpressure controls, timeout management, and separate worker pools for live stream traffic versus offline video processing. I would also make model version and config hash visible in operational logs. The current API is a good functional boundary, but production readiness requires stronger observability and concurrency controls.

## 20. What would you monitor in production?

I would monitor four layers. Infrastructure: CPU, GPU, memory, thermal behavior, disk, network. Service runtime: request counts, errors, p95 latency, stream counts, decode time, preprocessing time, inference time. Model behavior: confidence distributions, class distribution shifts, enhancement activation rate, no-detection rate. Robotics outcomes: stop events, avoid-obstacle frequency, false-stop rate, override rate, and near-collision incidents.

## 21. How would you detect model drift in this system?

Drift would show up as changes in class distribution, confidence collapse, rising no-detection rate, or changes in navigation action distribution. For example, a sudden increase in `floor_clutter` predictions or a collapse in `charging_cable` detections might indicate domain shift. I would also monitor night-time versus daytime performance separately because lighting drift is a first-class risk in this project.

## 22. What are the biggest limitations of the current implementation?

The current system uses heuristic monocular distance estimation, a mock rather than real navigation planner, a single-service API deployment model, and placeholder production observability. It is a strong engineering foundation, but not the end of the roadmap. I would be explicit about that in an interview because production maturity comes partly from knowing what is still missing.

## 23. If you had to productionize this in six weeks, what would your priorities be?

First, lock the label taxonomy and annotation guidelines. Second, collect real low-angle custom footage and build a robust holdout set. Third, benchmark the model variants on target edge hardware. Fourth, add metrics and structured logging to the API. Fifth, implement rollout discipline with model versioning and benchmark gates. Sixth, validate the perception-to-navigation handoff with simulator scenarios covering pets, feet, water, and cables.

## 24. How would you make this system safer?

I would make the system conservative around uncertainty. If a nearby object has low confidence but is large or centrally located, I would rather slow down or stop than assume it is harmless. I would also attach confidence-aware or uncertainty-aware navigation rules, maintain a hard stop policy for humans and pets, and add shadow testing of new models before deployment.

## 25. Why is `floor_clutter` both useful and dangerous as a class?

It is useful because real homes contain many miscellaneous hazards that are too expensive to enumerate one by one early in the project. It is dangerous because catch-all classes can absorb labeling inconsistency and hide model confusion. In a mature system, I would monitor how often `floor_clutter` is used and gradually split it if certain subtypes become frequent or safety-critical.

## 26. How would you discuss false positives versus false negatives here?

For robotics safety, false negatives on `pet`, `human_foot`, `charging_cable`, and `water_spill` are often more dangerous than false positives. A false positive may cause an unnecessary stop or avoidance maneuver. A false negative could mean collision, entanglement, or unsafe mopping. So I would bias evaluation and threshold tuning toward recall on safety-critical classes, while still managing nuisance-stop rates.

## 27. What is the difference between a research prototype and the current repository?

A research prototype often proves that a model can work. This repository is structured to show how the model would actually be developed and operated: data ingestion, validation, config-driven training, tracking, benchmarking, structured inference outputs, API deployment, and documentation. That difference is important at senior level because industry systems are judged by maintainability and operational clarity as much as by raw model quality.

## 28. Suppose inference latency regresses after a model update. How would you debug it?

I would break the pipeline into stages: decode, preprocessing, inference, geometry, serialization. Then I would compare the old and new model across the same hardware, same frame set, same precision, and same runtime backend. I would check whether the regression came from model size, image size, preprocessing frequency, export/runtime mismatch, or resource pressure such as GPU memory. That is why per-stage timing is worth instrumenting.

## 29. How would you explain the importance of dataset validation to an interviewer?

Dataset validation is one of the highest-leverage engineering steps because a broken dataset can invalidate every experiment downstream. Missing labels, bad coordinates, corrupt images, duplicate leakage, and taxonomy inconsistency all produce misleading results. The validation layer is therefore not just hygiene. It is a scientific integrity mechanism for the project.

## 30. How would you evolve the geometry subsystem if more hardware became available?

If I could add a depth sensor, I would fuse RGB detection with depth-based ranging. If I stayed monocular but had more compute, I would evaluate a learned monocular depth estimator or a detection-head extension that predicts distance directly. I would still keep the current heuristic path as a fallback because it is simple, explainable, and robust to many deployment constraints.

## 31. What would you say is the single strongest architectural decision in this project?

The strongest decision is the separation between reusable domain modules with shared typed schemas. That makes the system easy to reason about end to end. The detector, geometry estimator, navigation adapter, training pipeline, evaluation code, and API all speak a common language. That is what gives the project senior-level structure instead of a collection of scripts.

## 32. What follow-up questions should you expect in a senior interview?

Likely follow-ups:

- how would you collect and prioritize custom data?
- how would you define rollout gates for a new model?
- how would you detect and handle drift?
- how would you validate distance estimation quality?
- how would you tune thresholds to reduce nuisance stops?
- how would you scale this for a fleet?
- how would you structure ownership between ML, platform, and robotics teams?

The best answers stay grounded in the current system and then extend it with realistic production practices.
