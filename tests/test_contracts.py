import numpy as np
import pytest
from noharm_piil.audit import certify_field, certify_holdout, certified_mosaic


def test_empty_region_and_unmeasured_values():
    b=np.array([2.,.0,2.,.0]); c=np.array([1.,.0,1.,.0])
    mask=np.array([True,True,False,False])
    out,certs=certified_mosaic(c,b,None,np.array([0,0,1,1]),bounds=(0.,1.),eligible=mask)
    assert set(certs)=={0} and certs[0].accepted and certs[0].identical
    assert out.tolist()==[1.,0.,2.,0.]


@pytest.mark.parametrize('kw',[{'eligible':np.array([True])},{'max_reads':-1},{'design':'invalid'},{'noise_bound':np.nan},{'epsilon':np.inf}])
def test_invalid_contract_fails_even_if_identical(kw):
    with pytest.raises(ValueError):
        certify_field([0.,1.],[0.,1.],None,bounds=(0.,1.),**kw)


def test_nonfinite_holdout_and_positive_mosaic_margin():
    with pytest.raises(ValueError):
        certify_holdout([0.],[1.],[np.nan],bounds=(0.,1.),max_change=1.)
    with pytest.raises(ValueError):
        certified_mosaic([0.],[1.],lambda i:0.,np.array([0]),bounds=(0.,1.),epsilon=.1)
