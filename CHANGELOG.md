# Changelog

## Unreleased

- Replaced Z-Image's fixed square edit-image resize with the shared DiffSynth
  dynamic-resolution path (`max_pixels=589824`, 16-pixel alignment,
  aspect-preserving resize and center crop).
- Edit rollouts now inherit the source-image latent dimensions, while
  prompt-only T2I keeps the configured 1024x1024 / 128x128-latent default.
- Documented that OmniEdit preparation preserves source/target dimensions and
  that the paper's fixed 1024x1024 setting applies to evaluation, not all
  training images.

## [0.2.0] - 2026-08-15
### Features
- Added task-bound teacher routing and structured edit samples.
- Added DanceOPD, DiffusionOPD, and FlowOPD modes for SD3.5-M and Z-Image.
- Added runnable public configs, paper-aligned templates, checkpoint resume, dual-LoRA support, and CFG-field training options.
- Consolidated method, configuration, data-preparation, teacher, and backend-extension documentation into `README.md`.

### Design Rationale
- Route selection happens before data sampling so each task is supervised by its matching teacher.
- Downloadable fallback assets are separated from paper templates to avoid presenting substitute weights as exact reproduction assets.
- A single README avoids duplicated documentation drifting out of sync.

### Notes & Caveats
- Paper metrics require compatible teacher fields and evaluation assets.
- SD3.5-M requires access to the upstream gated checkpoint.
- Z-Image requires the documented DiffSynth-Studio interface.
