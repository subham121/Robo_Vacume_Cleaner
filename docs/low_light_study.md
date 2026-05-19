# Low-Light Study

## Objective

Understand how much of night-time robustness comes from:

- input enhancement
- low-light fine-tuning
- the combination of both

## Compared Configurations

1. Raw low-light input with base phase-1 model
2. Enhanced low-light input with base phase-1 model
3. Raw low-light input with low-light fine-tuned model
4. Enhanced low-light input with low-light fine-tuned model

## Implemented Methods

Enhancement methods live in [src/robotic_vacuum_ai/preprocessing/low_light.py](/Users/subhasishmishra/Robo_Vacume_Cleaner/src/robotic_vacuum_ai/preprocessing/low_light.py):

- gamma correction
- CLAHE on luminance
- histogram equalization
- denoising
- combined `gamma_clahe_denoise`

Training-set synthesis lives in [src/robotic_vacuum_ai/training/low_light_dataset.py](/Users/subhasishmishra/Robo_Vacume_Cleaner/src/robotic_vacuum_ai/training/low_light_dataset.py).

## Experimental Hypothesis

- enhancement alone improves visibility but may amplify noise and artifacts
- low-light fine-tuning alone improves detector robustness but may still miss extremely dark scenes
- the combined approach usually offers the best recall for floor hazards

## Evaluation Slice Design

Build a dedicated low-light validation slice with:

- lights-off hallway scenes
- dim under-bed or sofa-edge scenes
- reflective wet floors
- dark pets and dark footwear on dark floors
- blurred motion turns in low exposure

## Metrics to Compare

- mAP50
- mAP50-95
- precision
- recall
- F1 score
- per-class recall for `charging_cable`, `sock`, `pet`, `human_foot`, and `water_spill`
- average latency with and without enhancement

## Recommended Ablation Table

| Variant | Enhancement | Low-light fine-tune | mAP50 | Recall | F1 | Latency ms | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| Base raw | no | no | - | - | - | - | reference |
| Base enhanced | yes | no | - | - | - | - | cost of preprocessing |
| Low-light raw | no | yes | - | - | - | - | robustness from data |
| Low-light enhanced | yes | yes | - | - | - | - | likely deployment candidate |

## Failure Modes to Inspect

- dark cable on dark floor
- black pet against shadowed furniture
- specular water spill confused with floor reflection
- slippers merged into background texture
- motion blur plus low exposure destroying edges

## Deployment Recommendation

Default recommendation:

- use the low-light fine-tuned model
- enable automatic low-light detection
- apply `gamma_clahe_denoise` only when the frame brightness score falls below threshold

Reason:

- avoids unnecessary preprocessing latency on well-lit frames
- keeps robustness in dim scenes
- limits over-enhancement artifacts during daytime inference
