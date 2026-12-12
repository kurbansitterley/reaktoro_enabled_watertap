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
from reaktoro_enabled_watertap.unit_models.precipitation_unit import (
    PrecipitationUnit,
)
from reaktoro_enabled_watertap.utils.reaktoro_utils import (
    ViableReagents,
    ViablePrecipitants,
)

from reaktoro_enabled_watertap.unit_models.tests.test_multi_comp_feed_product import (
    build_case,
)
from reaktoro_pse.core.util_classes.cyipopt_solver import (
    get_cyipopt_watertap_solver,
)
from pyomo.environ import (
    assert_optimal_termination,
)
from idaes.core.util.model_statistics import degrees_of_freedom

import idaes.core.util.scaling as iscale
from pyomo.environ import (
    TransformationFactory,
    units as pyunits,
)
from watertap.costing import WaterTAPCosting

__author__ = "Alexander V. Dudchenko"


@pytest.mark.core
@pytest.mark.component
def test_precip_default():
    m = build_case("USDA_brackish", True)
    m.fs.precipitation = PrecipitationUnit(
        default_property_package=m.fs.properties,
    )
    m.fs.precipitation.fix_and_scale()

    m.fs.feed.outlet.connect_to(m.fs.precipitation.inlet)
    TransformationFactory("network.expand_arcs").apply_to(m)
    iscale.calculate_scaling_factors(m)

    m.fs.feed.initialize()
    m.fs.precipitation.initialize()
    m.fs.precipitation.report()

    assert degrees_of_freedom(m) == 0

    solver = get_cyipopt_watertap_solver()
    result = solver.solve(m, tee=True)
    assert_optimal_termination(result)
    m.fs.precipitation.report()
    assert degrees_of_freedom(m) == 0
    assert (
        pytest.approx(
            m.fs.precipitation.precipitation_reactor.flow_mass_precipitate[
                "Calcite"
            ].value,
            1e-5,
        )
        == 4.2934097847089723e-05
    )


@pytest.mark.core
@pytest.mark.component
def test_precip_no_reaktoro_default():
    m = build_case("USDA_brackish", True)
    m.fs.precipitation = PrecipitationUnit(
        default_property_package=m.fs.properties,
        add_reaktoro_chemistry=False,
    )
    m.fs.precipitation.fix_and_scale()

    m.fs.feed.outlet.connect_to(m.fs.precipitation.inlet)
    TransformationFactory("network.expand_arcs").apply_to(m)
    iscale.calculate_scaling_factors(m)

    m.fs.feed.initialize()
    m.fs.precipitation.initialize()
    m.fs.precipitation.report()

    assert degrees_of_freedom(m) == 0

    solver = get_cyipopt_watertap_solver()
    result = solver.solve(m, tee=True)
    assert_optimal_termination(result)
    m.fs.precipitation.report()
    assert degrees_of_freedom(m) == 0
    assert (
        pytest.approx(
            m.fs.precipitation.precipitation_reactor.flow_mass_precipitate[
                "Calcite"
            ].value,
            1e-3,
        )
        == 6.443e-08
    )


@pytest.mark.core
@pytest.mark.component
def test_costing():
    m = build_case("USDA_brackish", True)
    m.fs.costing = WaterTAPCosting()
    m.fs.precipitation = PrecipitationUnit(
        default_property_package=m.fs.properties,
        default_costing_package=m.fs.costing,
    )
    m.fs.precipitation.fix_and_scale()

    m.fs.feed.outlet.connect_to(m.fs.precipitation.inlet)
    m.fs.costing.cost_process()
    TransformationFactory("network.expand_arcs").apply_to(m)
    iscale.calculate_scaling_factors(m)
    m.fs.costing.initialize()
    m.fs.feed.initialize()
    m.fs.precipitation.initialize()
    m.fs.precipitation.report()

    assert degrees_of_freedom(m) == 0

    solver = get_cyipopt_watertap_solver()
    result = solver.solve(m, tee=True)
    assert_optimal_termination(result)
    m.fs.precipitation.report()
    assert degrees_of_freedom(m) == 0
    assert (
        pytest.approx(
            m.fs.precipitation.precipitation_reactor.costing.capital_cost.value,
            1e-1,
        )
        == 2433.2
    )
    assert (
        pytest.approx(
            m.fs.costing.aggregate_flow_costs["fs_precipitation_reagent_CaO"].value,
            1e-1,
        )
        == 48.914
    )

    assert (
        pytest.approx(
            m.fs.costing.aggregate_flow_costs["fs_precipitation_reagent_Na2CO3"].value,
            1e-1,
        )
        == 59.959
    )


@pytest.mark.core
@pytest.mark.component
def test_precipitation_with_all_options():
    m = build_case("USDA_brackish", True)
    m.fs.precipitation = PrecipitationUnit(
        default_property_package=m.fs.properties,
        selected_precipitants=ViablePrecipitants().keys(),
        selected_reagents=["CaO", "Na2CO3"],
    )
    m.fs.precipitation.fix_and_scale()

    m.fs.feed.outlet.connect_to(m.fs.precipitation.inlet)
    TransformationFactory("network.expand_arcs").apply_to(m)
    iscale.calculate_scaling_factors(m)

    m.fs.feed.initialize()
    m.fs.precipitation.initialize()
    m.fs.precipitation.report()

    assert degrees_of_freedom(m) == 0

    solver = get_cyipopt_watertap_solver()
    result = solver.solve(m, tee=True)
    assert_optimal_termination(result)
    m.fs.precipitation.report()
    assert degrees_of_freedom(m) == 0
    assert (
        pytest.approx(
            m.fs.precipitation.precipitation_reactor.flow_mass_precipitate[
                "Calcite"
            ].value,
            1e-5,
        )
        == 4.293409784706255e-05
    )
    assert (
        pytest.approx(
            m.fs.precipitation.precipitation_reactor.flow_mass_precipitate[
                "Gypsum"
            ].value,
            abs=1e-6,
        )
        == 0  # absent, sits at reaktoro-pse species_amount_zero_offset floor
    )
    assert (
        pytest.approx(
            m.fs.precipitation.precipitation_reactor.flow_mass_precipitate[
                "Brucite"
            ].value,
            abs=1e-6,
        )
        == 0  # absent, sits at reaktoro-pse species_amount_zero_offset floor
    )


@pytest.mark.core
@pytest.mark.component
def test_precipitation_with_custom_options():
    m = build_case("USDA_brackish", True)
    viable_precipitants = ViablePrecipitants()
    viable_precipitants.register_solid(
        "Anhydrite",
        172.17 * pyunits.g / pyunits.mol,
        {"Ca_2+": 1, "SO4_2-": 1},
        "Ca_2+",
    )
    viable_precipitants.register_solid(
        "Aragonite",
        100.09 * pyunits.g / pyunits.mol,
        {"Ca_2+": 1, "HCO3_-": 1},
        "Ca_2+",
    )
    viable_reagents = ViableReagents()
    viable_reagents.register_reagent(
        "NaOH",
        39.9971 * pyunits.g / pyunits.mol,
        {"Na_+": 1, "H2O": 1},
        solvent=("H2O", 18.01 * pyunits.g / pyunits.mol),
        purity=0.8,
    )
    m.fs.precipitation = PrecipitationUnit(
        default_property_package=m.fs.properties,
        selected_precipitants=["Anhydrite", "Aragonite"],
        viable_reagents=viable_reagents,
        viable_precipitants=viable_precipitants,
        selected_reagents=["NaOH"],
    )
    m.fs.precipitation.fix_and_scale()

    m.fs.feed.outlet.connect_to(m.fs.precipitation.inlet)
    TransformationFactory("network.expand_arcs").apply_to(m)
    iscale.calculate_scaling_factors(m)

    m.fs.feed.initialize()
    m.fs.precipitation.initialize()
    m.fs.precipitation.report()

    assert degrees_of_freedom(m) == 0

    solver = get_cyipopt_watertap_solver()
    result = solver.solve(m, tee=True)
    assert_optimal_termination(result)
    m.fs.precipitation.report()

    print(m.fs.precipitation.config.viable_reagents.solvents)

    mols_reagent = 0.8 / 39.9971
    mols_solvent = (1 - 0.8) / 18.01
    ratio = mols_solvent / mols_reagent
    assert degrees_of_freedom(m) == 0
    assert (
        pytest.approx(
            m.fs.precipitation.precipitation_reactor.flow_mol_solvent["H2O"].value,
            1e-5,
        )
        == 0.00011104941 * 2
    )
    assert (
        pytest.approx(
            m.fs.precipitation.precipitation_reactor.flow_mol_reagent["NaOH"].value,
            1e-5,
        )
        == 0.00020001450105132612 * 2
    )
    assert (
        pytest.approx(
            m.fs.precipitation.config.viable_reagents.solvents["NaOH"]["solvent_ratio"],
            1e-2,
        )
        == ratio
    )
    assert (
        pytest.approx(
            m.fs.precipitation.precipitation_reactor.flow_mol_solvent["H2O"].value
            / m.fs.precipitation.precipitation_reactor.flow_mol_reagent["NaOH"].value,
            1e-5,
        )
        == m.fs.precipitation.config.viable_reagents.solvents["NaOH"]["solvent_ratio"]
    )
    assert (
        pytest.approx(
            m.fs.precipitation.precipitation_reactor.flow_mass_precipitate[
                "Anhydrite"
            ].value,
            abs=1e-6,
        )
        == 0  # absent, sits at reaktoro-pse species_amount_zero_offset floor
    )
    assert (
        pytest.approx(
            m.fs.precipitation.precipitation_reactor.flow_mass_precipitate[
                "Aragonite"
            ].value,
            1e-5,
        )
        == 1.71429198660e-05
    )
