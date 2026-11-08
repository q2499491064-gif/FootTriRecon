from pathlib import Path
import numpy as np
import pytest

from reconstruction.marked_a4.prediction_evidence import load_float_evidence,decode_float_toc


def test_uncertainty_above_display_range_is_not_wrapped(tmp_path):
    toc=np.full((3,2,2),.4,np.float32)
    variance=np.full_like(toc,np.log(.2**2))
    path=tmp_path/'float.npz';np.savez(path,TOC=toc,TOC_unc_log_var=variance,hm=np.ones((1,2,2)),norm_rgb=toc,rgb=toc)
    data=load_float_evidence(path)
    np.testing.assert_allclose(data['toc_std'],.2,rtol=1e-6)
    # PNG's display conversion would incorrectly turn this into a small value.
    wrapped=(data['toc_std']/.05*255).astype(np.uint8)/255*.05
    assert np.max(wrapped)<.05
    assert np.min(data['toc_std'])>.1


def test_float_toc_decode_keeps_subpixel_coordinates_and_metric_basis(tmp_path):
    toc=np.array([[[.12345]],[[.54321]],[[.76543]]],np.float32)
    path=tmp_path/'float.npz';np.savez(path,TOC=toc,TOC_unc_log_var=np.log(np.full_like(toc,.01**2)),hm=np.ones((1,1,1)),norm_rgb=toc,rgb=toc)
    points,pixels,std=decode_float_toc(load_float_evidence(path),np.ones((1,1),bool),np.array([-1,-2,-3]),np.array([1,2,3]))
    np.testing.assert_allclose(points[0],toc[:,0,0]*[2,4,6]+[-1,-2,-3])
    np.testing.assert_allclose(std[0],[.02,.04,.06],rtol=1e-6)
    np.testing.assert_array_equal(pixels,[[0,0]])


def test_float_evidence_rejects_nan_variance(tmp_path):
    a=np.zeros((3,2,2));path=tmp_path/'bad.npz'
    np.savez(path,TOC=a,TOC_unc_log_var=np.full_like(a,np.nan),hm=np.ones((1,2,2)),norm_rgb=a,rgb=a)
    with pytest.raises(ValueError,match='finite'):load_float_evidence(path)


def test_float_evidence_rejects_invalid_normal_concentration(tmp_path):
    a=np.full((3,2,2),.6);path=tmp_path/'bad_normal.npz'
    np.savez(path,TOC=a,TOC_unc_log_var=np.full_like(a,-8.),hm=np.ones((1,2,2)),
             norm_rgb=a,rgb=a,norm_unc=np.full((1,2,2),np.nan))
    with pytest.raises(ValueError,match='normal concentration'):load_float_evidence(path)
