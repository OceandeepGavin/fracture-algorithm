# 0.9.0

- Increase default motion (opening 0.30, translation cap 8 voxels) and add automatic opposing fragment rotations (axis cap 12 degrees), with actual anatomy-bounded transforms.
- Replace morphology-only smooth vacancy fill with cortical-halo exclusion and overlapping observed local soft-tissue residual patches; export the tissue synthesis mask.

- Add independent non-force `simulate_morphology` and `simulate_morphology_files`: seven named femoral-shaft morphology targets guided by clinical geometry and original BDRD cell basins.
- Preserve native CT with transported bone gray, local soft-tissue motion, per-fragment translations/rotations and confidence returned without quality gates.
- Add `fracture-morphology` CLI and `save_morphology_result` with native aligned CT/label/crack/confidence NIfTI exports.
- Use a stable physical frame for arbitrary bone directions; report volume-weighted component connectivity and actual geometry diagnostics.
- Add explicit all-source transfer gallery runner with provenance and separate resampling/reorientation stress trials.

# 0.8.0

- Add within-scan relative CT-density material fields for stiffness and tensile/compressive failure, reproducible stratified non-Cartesian material points, and per-point material field serialization.
- Add native image-density geodesic component reconstruction and shared component-preserving CT motion transport; keep all calculated fragments, source gray and overlap/coverage diagnostics.
- Real F_110_1 same-load rerun: old 4-voxel-plane boundary fraction 96.1% to 56.5%; fine fragmentation remains (263 to 291 components). 45 tests pass.

# 0.7.0

- Added independent force-driven 3D peridynamic impact API and NIfTI/JSON CLI: finite-mass spherical impactors, LPS elastic materials, CT density-to-modulus calibration, coupled tissue motion, irreversible fracture and post-fracture contact.
- Added force/energy/impulse histories, bone fragment components and measured rigid/velocity/rotation summaries, transported CT with coverage and overlap diagnostics, and numerical consistency confidence without quality rejection.
- Added 17 physical/API tests (36 package tests total), runnable parameterized synthetic impact examples and explicit material/model documentation.

# 0.6.0

- Per-fragment XYZ rotations in degrees, physical centroid pivots and optional source-grid rotation centers.
- Shared inverse rigid map for trilinear CT and nearest-neighbor labels.
- Native FOV/body angle projection, rigid cut-gap transport and rotation-driven tissue motion.
- Requested/actual transform metadata, rotation CLI files and fixed-seed angle galleries.
- Zero rotation retains the integer-translation path.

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
