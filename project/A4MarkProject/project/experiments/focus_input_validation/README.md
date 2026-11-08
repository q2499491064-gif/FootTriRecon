# Phase 4: FOCUS data-interface validation

## Result

**Phase status: PASS. FIND was not invoked.**

The validated boundary is `Foot3D RGB + supplied camera -> official FOCUS persisted
prediction`. The complete 24-view sample `0037` was inspected independently with the
project validator, and one view was loaded directly through official FOCUS functions
to confirm runtime semantics.

## Validated contract

- OpenCV input decoding converts BGR to RGB and yields `uint8 [H,W,3]`.
- Official preprocessing preserves aspect ratio in a black `480 x 640` canvas,
  applies no crop, divides by 255, and permutes to `float32 [3,640,480]`.
- The model applies ImageNet mean/std normalization internally.
- All 24 source images already have the target size, so no resize or padding occurred;
  every serialized `rgb.png` matches its decoded source pixels exactly.
- TOC is masked 8-bit RGB storing normalized FIND-template XYZ. Official loading
  returns `float32 [640,480,3]` divided by 255.
- `mask.png` is the quantized sigmoid heatmap. The predictor masks TOC using `>0.5`
  plus the largest connected component, while `load_view` later interprets stored
  mask bytes with `>0`.
- Dataset camera JSON is already the upstream COLMAP-to-PyTorch3D export. The official
  loader transposes `R` and preserves `T`/`C`; A4Scale-Foot adds no coordinate change.
- Pixel/keypoint order is `(x,y)` from a top-left origin, with +x right and +y down.
- All views predict `L`. Foot3D provides no explicit side ground truth in this sample,
  and official FOCUS-O does not consume the predicted side, so this remains a risk.

## Observed serialization boundary

Across 24 views, 29 foreground pixels in 16 views have stored mask byte value `127`.
Those are consistent with probabilities just above 0.5 truncated during uint8
serialization. The TOC correctly retains them. The validator therefore treats byte
127 as an ambiguous threshold boundary, while still rejecting TOC pixels outside the
quantized mask support.

## Evidence

- tracked sample metadata: `datasets/focus_test/sample_0037.json`
- full ignored report: `outputs/focus_input_validation/0037/interface_report.json`
- project validation log: `outputs/focus_input_validation/0037/log.txt`
- official runtime cross-check: `outputs/focus_input_validation/0037/official_runtime_check.log`
- source predictions: `outputs/focus_demo/multiview_0037/prediction/`

No TOC orientation, camera, mask, label, checkpoint, network, loss, or third-party
source was corrected or changed in this phase.
