# Dataset Strategy

## Goal

Create a realistic training corpus for low-angle robotic floor perception without pretending one public dataset already solves the full problem.

The strategy is intentionally hybrid:

- use public datasets for object diversity, low-light exposure, and robotics context
- add a custom collection plan to bridge the low-angle robot-camera domain gap
- unify everything into a single YOLO training layout with a project-specific label taxonomy

## Public Dataset Integration

The manifest in [configs/public_datasets.yaml](/Users/subhasishmishra/Robo_Vacume_Cleaner/configs/public_datasets.yaml) captures source metadata, expected format, purpose, and target classes.

| Dataset | Official Link | Why It Helps | Integration Mode |
|---|---|---|---|
| Open Images V7 | [link](https://docs.ultralytics.com/datasets/detect/open-images-v7/) | broad object coverage, footwear, pets, human-foot categories | export subset to YOLO |
| COCO 2017 | [link](https://cocodataset.org/dataset/detection-2017.htm) | generic objectness, pet and person negatives, contextual regularization | COCO to YOLO conversion |
| TACO | [link](https://github.com/pedropro/TACO) | clutter, deformable objects, plastic-like trash | COCO to YOLO conversion |
| ExDark | [link](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) | low-light robustness and dark-scene evaluation | YOLO-ready or adapted import |
| OCID | [link](https://www.acin.tuwien.ac.at/en/vision-for-robotics/software-tools/object-clutter-indoor-dataset/) | cluttered robotics scenes and indoor domain references | robotics context and optional derived labels |
| OpenLORIS-Object | [link](https://lifelong-robotic-vision.github.io/dataset/Data_Object-Recognition.html) | robot-mounted viewpoint variation, illumination, and occlusion | robotics domain references and subset adaptation |

## Target Label Taxonomy

Canonical labels are stored in [configs/labels.yaml](/Users/subhasishmishra/Robo_Vacume_Cleaner/configs/labels.yaml):

- `shoe`
- `slipper`
- `toy`
- `charging_cable`
- `sock`
- `plastic_bag`
- `furniture_leg`
- `pet`
- `water_spill`
- `small_obstacle`
- `human_foot`
- `floor_clutter`

### Label-mapping philosophy

- map semantically close categories into a project label when navigation behavior is the same
- keep a catch-all `floor_clutter` label for hard-to-taxonomize but navigation-relevant debris
- prefer under-merging to over-merging for safety-critical classes like `pet`, `human_foot`, and `water_spill`

## Custom Collection Strategy

Public data alone will not match a robot-mounted near-floor camera. The custom collection phase should capture:

- camera height close to real vacuum mounting height
- common residential floor materials: tile, wood, laminate, carpet, rugs
- morning, daytime, evening, and lights-off scenes
- objects placed at short, medium, and long navigation ranges
- cluttered crossings with several objects at once
- motion blur from robot movement and turning
- partial occlusion from table legs, chair legs, and walls
- reflective and dark floors

### Suggested capture protocol

1. Mount an RGB camera 6 to 10 cm above the floor.
2. Record at least three homes or room styles if possible.
3. Collect both static and rolling sequences.
4. Capture with and without auxiliary LED illumination.
5. Log environment metadata per sequence:
   - room type
   - floor type
   - lighting condition
   - blur level
   - occlusion level
   - presence of reflective surfaces

## Split Strategy

Use scene-level rather than frame-level splitting when possible.

Reason:

- consecutive frames from the same run leak near-duplicate visual context
- frame-level random splits can inflate validation performance

Recommended split:

- 70% train
- 20% validation
- 10% test

Keep separate challenge slices for:

- low-light only
- motion blur only
- occlusion heavy
- tiny obstacles

## Annotation Pipeline

Implemented components:

- YOLO annotation parser and writer:
  [src/robotic_vacuum_ai/data/annotation.py](/Users/subhasishmishra/Robo_Vacume_Cleaner/src/robotic_vacuum_ai/data/annotation.py)
- dataset validation:
  [src/robotic_vacuum_ai/data/validation.py](/Users/subhasishmishra/Robo_Vacume_Cleaner/src/robotic_vacuum_ai/data/validation.py)
- duplicate detection:
  [src/robotic_vacuum_ai/data/duplicates.py](/Users/subhasishmishra/Robo_Vacume_Cleaner/src/robotic_vacuum_ai/data/duplicates.py)
- Open Images subset export:
  [src/robotic_vacuum_ai/data/open_images.py](/Users/subhasishmishra/Robo_Vacume_Cleaner/src/robotic_vacuum_ai/data/open_images.py)

Recommended tooling for manual annotation:

- CVAT
- Label Studio
- Roboflow Annotate

## Quality Checks

The validation pipeline checks:

- missing labels
- out-of-range YOLO coordinates
- invalid class IDs
- degenerate boxes
- corrupt images
- exact duplicates and near duplicates

Recommended human QA:

- review at least 10% of annotations per source
- inspect all samples containing `charging_cable`, `water_spill`, and `human_foot`
- sample edge cases from low-light and reflective floors separately

## Water Spill Handling

Water spills are difficult for pure RGB detection because appearance changes with:

- floor reflectance
- lighting angle
- camera auto-exposure

Recommendation:

- treat `water_spill` as a custom-data-heavy class
- annotate conservative visible spill extents
- collect with multiple floor types and incident lighting angles

## Charging Cable Handling

Cables are thin and often partially occluded.

Recommendation:

- oversample cable scenes
- annotate the full visible cable footprint, not only the connector
- consider tiling or higher image size during training
- inspect false negatives by cable color and floor texture
