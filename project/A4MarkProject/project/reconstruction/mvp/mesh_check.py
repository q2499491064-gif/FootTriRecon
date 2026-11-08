"""Mesh check of a solved start (see ``reconstruction.mvp.selection``): the exported mesh measured again with the measurement code of the evaluation.

The sizes a fit reports (``M``) come from the specification prototype that runs inside the fit; the evaluation measures the exported mesh with ``measurement.foot_measure`` (spec 2.5 and later,
which limits the heel search by the calcaneus cap). On a foot-shaped mesh the two agree to the millimetre; on a mesh whose heel has no concavity they can differ by tens of millimetres, and then
the constraints were satisfied on a size that the evaluation does not find on the mesh. ``remeasure`` returns the evaluation's FL and FW (None where the measurement fails) and the spec version used.
"""
from measurement.foot_measure import SPEC_VERSION, measure_foot
from measurement.objio import load_obj


def remeasure(obj_path, footedness, scale=1.0):
    """FL / FW (mm) of the mesh in ``obj_path`` (vertices times ``scale`` must be in mm, floor at z = 0) with the evaluation's measurement code."""
    vertices, faces = load_obj(obj_path)
    try:
        out = measure_foot(vertices * scale, faces, footedness=footedness)
        return dict(FL=float(out['FL']), FW=float(out['FW']), spec=SPEC_VERSION)
    except Exception as error:  # noqa: BLE001 - a mesh that cannot be measured is reported, not raised: the selection treats it as inconsistent
        return dict(FL=None, FW=None, spec=SPEC_VERSION, error=f'{type(error).__name__}: {str(error)[:120]}')
