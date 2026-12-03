# Legacy browser-only simulation (retained, not routed)

The original single-page prototype. It runs a JavaScript re-implementation of the pipeline on synthetic sample
slices and computes a combined reliability score and verdict. It is **not** connected to the Python backend and is
excluded from the application build and from `tsconfig.json` because it conflicts with the project's rules
(no simulated predictions, no combined reliability score). Kept here unchanged for reference; it is also in git history.
