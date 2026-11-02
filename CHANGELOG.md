# 0.5.0

- Expose motion scale, maximum translation in native voxels and per-fragment XYZ translation targets.
- Honor feasible manual targets; report requested and anatomy-bounded actual values.
- Zero automatic scale keeps fragments still, with optional manual overrides.

# 0.4.0

- Constrain rigid fragments to native FOV and inferred tissue envelope.
- Skin-anchored smooth soft-tissue motion and local harmonic vacancy repair.
- Remove repeated padding planes and nearest-neighbor fill artifacts.
- Explicit image support map, reconstruction mask, displacement field and narrow-cut voxel accounting.

# 0.3.0

- Default recipe6: original local-few BDRD partition and integer opening.
- Full native CT background retained; paired CT/label motion.
- Approved historical comparisons and current CT slices, with measured replay errors.

# 0.2.0

- Standalone array and NIfTI APIs.
- Candidate results with heuristic confidence, without quality rejection gates.
- Reproducible phantom examples and CT-derived result figures.
