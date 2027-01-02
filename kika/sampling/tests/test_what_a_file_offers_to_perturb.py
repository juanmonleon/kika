"""``perturbableReactions``: what a file offers, asked without its cross sections."""
import dataclasses
from pathlib import Path

import numpy as np
import pytest

import kika
from kika.endf import read_endf
from kika.endf.model_adapter import decodeCovarianceSuite
from kika.nuclear_data.model import CovarianceMatrix, Mixed
from kika.sampling.joint_blocks import collectEntries, perturbableReactions
from kika.sampling.mf33_sampling import collapseComponentForms
from kika.sampling.model_blocks import _is_endf_mf

DATA = Path(kika.__file__).parent / "endf" / "tests" / "data"


def suite(name):
    return decodeCovarianceSuite(read_endf(str(DATA / name)))[0]


def with_form(covariances, change):
    return dataclasses.replace(covariances, covarianceSections=[
        dataclasses.replace(s, form=change(s.form)) for s in covariances.covarianceSections])


def test_a_covariance_in_several_matrices_is_offered():
    covariances = suite("micro_f19_mixed_mf33.endf")
    with pytest.raises(ValueError, match="<mixed>"):
        collectEntries(covariances, {33: None})
    assert perturbableReactions(covariances, 33)


def test_it_lists_what_the_draw_gets_once_the_matrices_are_added():
    plain = suite("micro_fe56_xs_and_angular.endf")
    offered = perturbableReactions(plain, 33)
    assert offered == {k.mt: [0] for k, *_ in collectEntries(plain, {33: None})}

    split = dataclasses.replace(plain, covarianceSections=[
        dataclasses.replace(s, form=Mixed(components=[s.form, s.form], label="eval"))
        if _is_endf_mf(s.rowData, 33) else s for s in plain.covarianceSections])
    assert perturbableReactions(split, 33) == offered
    added, unresolved = collapseComponentForms(split)
    assert not unresolved
    twice, once = (collectEntries(c, {33: None}) for c in (added, plain))
    assert np.allclose(twice[0][2], 2 * once[0][2])


def test_an_absolute_covariance_is_offered_for_a_cross_section_only():
    absolute = with_form(suite("micro_fe56_xs_and_angular.endf"),
                         lambda form: dataclasses.replace(form, isRelative=False))
    assert isinstance(absolute.covarianceSections[0].form, CovarianceMatrix)
    assert perturbableReactions(absolute, 33)
    with pytest.raises(ValueError, match="absolute"):
        perturbableReactions(absolute, 34)


def test_orders_bands_and_nothing():
    covariances = suite("micro_fe56_xs_and_angular.endf")
    assert all(0 not in orders for orders in perturbableReactions(covariances, 34).values())
    assert perturbableReactions(covariances, 35) == perturbableReactions(covariances, 31) == {}
    assert perturbableReactions(suite("micro_cf252_pfns.endf"), 35)
