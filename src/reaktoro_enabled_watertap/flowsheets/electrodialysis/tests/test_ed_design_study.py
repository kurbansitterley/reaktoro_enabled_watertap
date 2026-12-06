#################################################################################
# WaterTAP Copyright (c) 2020-2026, The Regents of the University of California,
# through Lawrence Berkeley National Laboratory, Oak Ridge National Laboratory,
# National Laboratory of the Rockies, and National Energy Technology
# Laboratory (subject to receipt of any required approvals from the U.S. Dept.
# of Energy). All rights reserved.
#
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license
# information, respectively. These files are also available online at the URL
# "https://https://github.com/watertap-org/reaktoro_enabled_watertap"
#################################################################################
import pytest
from pyomo.environ import value

from reaktoro_enabled_watertap.flowsheets.electrodialysis import (
    ed_design_study as eds,
)


@pytest.mark.flowsheets
def test_base_stack_reaches_target():
    m, res = eds.run_scenario("base")
    r = res["metrics"]
    assert res["status"] == "reached"
    assert r["product_salinity_g_L"] == pytest.approx(0.5, rel=1e-6)
    assert r["voltage_V"] == pytest.approx(22.894, rel=1e-3)
    assert r["max_i_over_ilim"] == pytest.approx(0.7262, rel=1e-3)
    assert r["current_efficiency"] == pytest.approx(0.8781, rel=1e-3)
    assert r["brine_salinity_g_L"] == pytest.approx(19.949, rel=1e-3)
    assert r["stack_SEC_kWh_m3"] == pytest.approx(1.2745, rel=1e-3)
    assert r["membrane_area_m2"] == pytest.approx(15.8, rel=1e-6)
    assert r["productivity_LMH"] == pytest.approx(9.355, rel=1e-3)
    assert r["salt_removal_flux_eq_m2_h"] == pytest.approx(3.412, rel=1e-3)

    # doubling the empirical limiting-current coefficient roughly halves i/i_lim
    unit = m.fs.ed.unit
    unit.limiting_current_coeff.fix(50)
    result = eds.get_study_solver(m).solve(m)
    assert eds.check_optimal_termination(result)
    r2 = eds.collect_metrics(m)
    assert r2["product_salinity_g_L"] == pytest.approx(0.5, rel=1e-6)
    assert r2["max_i_over_ilim"] == pytest.approx(0.5 * r["max_i_over_ilim"], rel=0.1)


@pytest.mark.flowsheets
def test_design_continuation_same_area_higher_velocity():
    # same membrane area as the base stack, twice the flow-path length and velocity
    m, res = eds.run_scenario("L_2x_N_50")
    r = res["metrics"]
    assert res["status"] == "reached"
    assert value(m.fs.ed.unit.cell_pair_num) == 50
    assert r["cell_pair_area_m2"] == pytest.approx(7.9, rel=1e-6)
    assert r["membrane_area_m2"] == pytest.approx(15.8, rel=1e-6)
    assert r["diluate_velocity_cm_s"] == pytest.approx(3.232, rel=1e-3)
    assert r["voltage_V"] == pytest.approx(10.711, rel=1e-3)
    assert r["max_i_over_ilim"] == pytest.approx(0.5352, rel=1e-3)


@pytest.mark.flowsheets
def test_lcow_optimization():
    m, res = eds.run_optimization("opt_L_1.58")
    r = res["metrics"]
    assert res["status"] == "optimal/optimal"
    assert r["cell_pairs"] == 24  # continuous optimum rounded up
    assert r["max_i_over_ilim"] == pytest.approx(0.6855, rel=1e-3)
    assert r["max_i_over_ilim"] <= 0.7 + 1e-6
    assert r["product_salinity_g_L"] == pytest.approx(0.5, rel=1e-6)
    assert r["LCOW_usd_m3"] == pytest.approx(0.8414, rel=1e-3)
    assert r["LCOW_usd_m3"] < res["start"]["LCOW_usd_m3"]
