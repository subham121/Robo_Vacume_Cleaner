# Annotation Guidelines

## Objective

Create consistent labels for low-angle robotic floor perception where navigation relevance matters as much as classic object taxonomy.

## General Rules

- annotate every obstacle that could change robot motion
- prioritize visible footprint on the floor over semantic completeness
- use tight boxes around visible object extent
- avoid including large empty background margins
- do not annotate wall-mounted or elevated objects unless they are clearly floor contact hazards in the robot view

## Class Definitions

### `shoe`

- athletic shoes, formal shoes, sandals if clearly shoe-like rather than slipper-like
- if two shoes are separated, annotate separately
- if heavily touching, annotate separately when possible

### `slipper`

- flip-flops, house slippers, open-toe indoor footwear
- use this class when the navigation response differs from generic clutter and you want cleaner footwear analytics

### `toy`

- toy blocks, plush toys, small toy cars, figurines, balls
- if the toy is very large furniture-sized, use `floor_clutter` only if the target taxonomy demands it

### `charging_cable`

- visible cable segments on the floor
- include the connector if present
- annotate the entire visible cable extent even if thin

### `sock`

- single socks or bundled socks on the floor
- if mixed with other laundry and impossible to isolate, use `floor_clutter`

### `plastic_bag`

- grocery bags, packaging bags, small plastic wrappers with clear bag-like structure

### `furniture_leg`

- chair legs, table legs, stool legs, stand poles
- annotate the leg only when it intrudes into the robot path in the camera view

### `pet`

- cat or dog body parts visible near the floor
- include paws and legs if the animal is clearly present
- do not split the same animal into many tiny boxes unless only one body part is visible

### `water_spill`

- visible liquid spread or wet patch likely to affect mopping or suction safety
- annotate conservative visible extent only

### `small_obstacle`

- miscellaneous rigid small hazards such as blocks, charging bricks, bottle caps, screws, pebbles

### `human_foot`

- barefoot, socks on feet, slippers-on-feet only if the foot is the primary moving hazard
- annotate both feet separately when separated

### `floor_clutter`

- catch-all only for unlabeled but navigation-relevant debris
- avoid using it if a more specific label clearly applies

## Low-Angle View Rules

- prefer the bottom contact extent when perspective makes the top visually ambiguous
- for truncated objects at image borders, annotate only the visible portion
- for heavily foreshortened objects, keep the box tight to the visible footprint

## Occlusion Rules

- annotate partially visible obstacles if at least 20% of the object is visible and still navigation-relevant
- if only a tiny ambiguous fragment is visible, skip unless sequence context confirms the label

## Motion Blur Rules

- annotate blurred objects when location is still unambiguous
- skip extremely smeared instances when label identity is unreliable

## Difficult Cases

### Overlapping items

- annotate each instance separately if the contour is distinguishable
- otherwise annotate the merged obstacle as `floor_clutter`

### Reflections

- annotate the physical object, not its reflection
- for water spills, the reflective patch itself is the target if it represents the spill

### Dark scenes

- if the object is visible enough for a human annotator to localize, annotate it
- do not brighten images manually during annotation without recording that intervention

## File and Naming Conventions

- image file names should encode scene and frame identity
- metadata CSV should optionally store:
  - `scene_id`
  - `room_type`
  - `lighting_condition`
  - `motion_blur`
  - `occlusion_level`
  - `floor_type`

## Review Checklist

- box tightly encloses the visible obstacle
- class matches project taxonomy
- label file exists even for empty scenes
- tiny objects remain readable at target training resolution
- safety-critical classes are not mislabeled as `floor_clutter`
