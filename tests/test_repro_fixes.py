"""Regression tests for the inpainting kernel on a modern NumPy/SciPy stack.

Each test pins down one of the bugs that previously broke the **T-only** path
(the notebooks only ever exercised T/Q/U, so these shipped unnoticed):

  * ``inpaint.calccov``            -- ``np.mat`` removed in NumPy 2.0
  * ``inpaint.get_covariance``     -- ``scipy.linalg.pinv2`` removed in SciPy >= 1.8
  * ``flatsky.get_lpf_hpf``        -- indexed ``lmin_lmax[0]`` on a scalar argument
  * ``flatsky.make_gaussian_realisation`` -- T-only branch left ``sim_map_arr`` unset
  * ``tools.get_bl``               -- did not exist (callers used the missing name)
  * ``tools.get_nl``               -- referenced an undefined ``use_beam_window``
  * ``inpaint.inpainting``         -- sigma_dic=None path passed undefined kwargs

The final two tests run the full constrained-Gaussian inpaint end-to-end and
check that the residual inside R1 is small -- the paper's qualitative result.
"""
import os

import numpy as np
import pytest

import flatsky
import tools
import inpaint

# small, fast flat-sky geometry: 60' box at 2'/pix
NX = 30
DX = 2.0
MAPPARAMS = [NX, NX, DX, DX]
EL = np.arange(0, 6000)
TCMB = 2.73
DATA_FILE = os.path.join(os.path.dirname(__file__), "..", "data",
                         "output_planck_r_0.0_2015_cosmo_lensedCls.dat")


def _grids():
    x = np.linspace(-NX / 2.0 * DX, NX / 2.0 * DX, NX)
    return np.meshgrid(x, x)


def _lensed_cl_tt():
    """Lensed Planck Cl_TT (uK^2) from the shipped Dl file, capped at l<=5999."""
    el, dl_tt = np.loadtxt(DATA_FILE, usecols=(0, 1), unpack=True)
    keep = el <= EL[-1]
    el, dl_tt = el[keep], dl_tt[keep]
    cl_tt = (TCMB**2 * dl_tt) / (el * (el + 1) / 2.0 / np.pi) * 1e12
    return el, cl_tt


# --------------------------------------------------------------------------- #
# unit-level regressions, one per defect
# --------------------------------------------------------------------------- #
def test_calccov_does_matrix_multiply():
    """np.mat -> np.asmatrix must keep `*` as matrix-multiply (not elementwise)."""
    rng = np.random.default_rng(0)
    nsims, npix = 64, 9
    sim_mat = rng.standard_normal((nsims, npix))
    cov = np.asarray(inpaint.calccov(sim_mat, nsims, npix))
    assert cov.shape == (npix, npix)
    expected = sim_mat.T @ sim_mat / (nsims - 1)   # un-centred 2nd moment
    assert np.allclose(cov, expected)


def test_get_lpf_hpf_accepts_scalar_and_list():
    """get_lpf_hpf was called with a scalar lmax but indexed lmin_lmax[0]."""
    lpf_scalar = flatsky.get_lpf_hpf(MAPPARAMS, 2000, filter_type=0)
    lpf_list = flatsky.get_lpf_hpf(MAPPARAMS, [2000], filter_type=0)
    assert np.array_equal(lpf_scalar, lpf_list)
    assert set(np.unique(lpf_scalar)) <= {0.0, 1.0}   # it is a top-hat mask
    assert lpf_scalar.max() == 1.0 and lpf_scalar.min() == 0.0


def test_make_gaussian_realisation_tonly_with_and_without_beam():
    """T-only branch previously raised UnboundLocalError (sim_map_arr unset)."""
    np.random.seed(1)
    cl = np.full(EL.shape, 1e-3)
    m = flatsky.make_gaussian_realisation(MAPPARAMS, EL, cl)
    assert m.shape == (NX, NX)
    assert np.isfinite(m).all()

    bl = tools.get_bl(1.4, EL)                       # exercises the bl branch too
    m_beamed = flatsky.make_gaussian_realisation(MAPPARAMS, EL, cl, bl=bl)
    assert m_beamed.shape == (NX, NX)
    assert np.isfinite(m_beamed).all()
    assert abs(np.mean(m_beamed)) < 1e-6             # map is demeaned


def test_make_gaussian_realisation_tqu_unchanged():
    """The T/Q/U path the notebooks use must keep working (no regression)."""
    np.random.seed(2)
    cl_tt = np.full(EL.shape, 1e-3)
    cl_ee = np.full(EL.shape, 5e-4)
    cl_te = np.full(EL.shape, 2e-4)
    arr = flatsky.make_gaussian_realisation(MAPPARAMS, EL, cl_tt, cl2=cl_ee, cl12=cl_te)
    assert arr.shape == (3, NX, NX)
    assert np.isfinite(arr).all()


def test_get_bl_exists_and_is_a_beam():
    """example_*.py call tools.get_bl; it must exist and return Bl (not 1/Bl^2)."""
    bl = tools.get_bl(1.4, EL)
    assert bl.shape == EL.shape
    assert np.isclose(bl[0], 1.0)                    # Bl(l=0) = 1
    assert np.all(np.diff(bl) <= 0)                  # monotonically decreasing
    assert 0.0 < bl[-1] < 1.0
    bl2d = tools.get_bl(1.4, EL, make_2d=1, mapparams=MAPPARAMS)
    assert bl2d.shape == (NX, NX)


def test_get_nl_runs_and_is_white():
    """get_nl referenced an undefined `use_beam_window` -> NameError on every call."""
    noise = 1.5  # uK-arcmin
    expected = (noise * np.radians(1.0 / 60.0)) ** 2
    nl = tools.get_nl(noise, EL)
    assert nl.shape == EL.shape
    assert np.allclose(nl, expected)                 # flat white spectrum

    nl_beam = tools.get_nl(noise, EL, beamval=1.4)   # beam-deconvolved branch
    assert nl_beam.shape == EL.shape
    assert np.isclose(nl_beam[0], expected)          # 1/Bl^2(l=0) = 1
    assert nl_beam[-1] > nl_beam[0]                  # deconvolution lifts high-l


# --------------------------------------------------------------------------- #
# end-to-end: the constrained-Gaussian inpaint actually reconstructs R1
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def tonly_setup():
    el, cl_tt = _lensed_cl_tt()
    ra_grid, dec_grid = _grids()
    cl_dic = {"TT": cl_tt}
    nl_dic = {"T": tools.get_nl(1.5, el)}
    bl = tools.get_bl(1.4, el)
    r1, r2 = 6.0, 14.0
    return el, ra_grid, dec_grid, cl_dic, nl_dic, bl, r1, r2


def test_tonly_inpainting_residual_small(tonly_setup):
    """Full T-only inpaint with a precomputed covariance: residual inside R1
    must be small relative to the (low-pass-filtered) map -- the paper's Fig-1
    qualitative result. Touches pinv (#1), calccov/asmatrix (#2),
    get_lpf_hpf scalar (#3) and the T-only realisation (#4) in one path."""
    el, ra_grid, dec_grid, cl_dic, nl_dic, bl, r1, r2 = tonly_setup
    np.random.seed(0)
    sigma_dic = inpaint.get_covariance(
        ra_grid, dec_grid, MAPPARAMS, el, cl_dic, bl, nl_dic,
        2000, r1, r2, low_pass_cutoff=1)
    assert "sigma_22_inv" in sigma_dic and "sigma_12" in sigma_dic

    np.random.seed(1)
    cmb = np.asarray(flatsky.make_gaussian_realisation(MAPPARAMS, el, cl_dic["TT"], bl=bl))
    noise = np.asarray(flatsky.make_gaussian_realisation(MAPPARAMS, el, nl_dic["T"]))
    sim_map = cmb + noise

    _, inpainted, filtered = inpaint.inpainting(
        {"T": sim_map}, ra_grid, dec_grid, MAPPARAMS, el, cl_dic, bl, nl_dic,
        2000, r1, r2, low_pass_cutoff=1, sigma_dic=sigma_dic)
    inpainted, filtered = inpainted[0], filtered[0]

    inds_inner, _ = inpaint.get_mask_indices(ra_grid, dec_grid, r1, r2)
    residual = (filtered - inpainted)[inds_inner[0], inds_inner[1]]
    assert np.isfinite(residual).all()
    assert np.any(residual != 0.0)                   # R1 was actually refilled
    rms_ratio = np.sqrt(np.mean(residual**2)) / np.std(filtered)
    assert rms_ratio < 0.1                           # paper's falsification bar

    # Control: it is the R1-R2 cross-covariance that reconstructs R1. With sigma_12
    # zeroed, the Eq.-36 correction term vanishes and R1 is filled with an unrelated
    # constrained draw -> the residual must blow past the same bar. This proves the
    # test genuinely exercises the covariance and is not trivially satisfied.
    sigma_broken = {"sigma_22_inv": sigma_dic["sigma_22_inv"],
                    "sigma_12": np.zeros_like(sigma_dic["sigma_12"])}
    _, inpainted_b, filtered_b = inpaint.inpainting(
        {"T": sim_map}, ra_grid, dec_grid, MAPPARAMS, el, cl_dic, bl, nl_dic,
        2000, r1, r2, low_pass_cutoff=1, sigma_dic=sigma_broken)
    residual_b = (filtered_b[0] - inpainted_b[0])[inds_inner[0], inds_inner[1]]
    ratio_broken = np.sqrt(np.mean(residual_b**2)) / np.std(filtered_b[0])
    assert ratio_broken > 0.1


def test_inpainting_auto_covariance_path(tonly_setup):
    """sigma_dic=None must compute the covariance internally (regression for the
    undefined cltwod/tf/nltwod kwargs that broke inpaint.py's auto path)."""
    el, ra_grid, dec_grid, cl_dic, nl_dic, bl, r1, r2 = tonly_setup
    np.random.seed(3)
    cmb = np.asarray(flatsky.make_gaussian_realisation(MAPPARAMS, el, cl_dic["TT"], bl=bl))
    noise = np.asarray(flatsky.make_gaussian_realisation(MAPPARAMS, el, nl_dic["T"]))
    sim_map = cmb + noise

    cmb_inp, inpainted, filtered = inpaint.inpainting(
        {"T": sim_map}, ra_grid, dec_grid, MAPPARAMS, el, cl_dic, bl, nl_dic,
        500, r1, r2, low_pass_cutoff=1, sigma_dic=None)
    assert inpainted.shape == (1, NX, NX)
    assert np.isfinite(inpainted).all()
