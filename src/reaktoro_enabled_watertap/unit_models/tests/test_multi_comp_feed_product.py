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
from reaktoro_enabled_watertap.unit_models.multi_comp_feed_unit import (
    MultiCompFeed,
)
from reaktoro_enabled_watertap.unit_models.multi_comp_product_unit import (
    MultiCompProduct,
)
from reaktoro_enabled_watertap.water_sources.source_water_importer import (
    get_source_water_data,
)
from pyomo.environ import ConcreteModel
from idaes.core import (
    FlowsheetBlock,
)

from watertap.property_models.multicomp_aq_sol_prop_pack import (
    MCASParameterBlock,
    ActivityCoefficientModel,
    DensityCalculation,
)


from pyomo.environ import (
    TransformationFactory,
    units as pyunits,
    value,
)
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.core.util.exceptions import ConfigurationError

import idaes.core.util.scaling as iscale


__author__ = "Alexander V. Dudchenko"


def build_case(water, reconcile_using_reaktoro=False, **feed_options):
    mcas_props, feed_specs = get_source_water_data(f"{water}.yaml")
    m = ConcreteModel()
    m.fs = FlowsheetBlock()

    mcas_props["activity_coefficient_model"] = ActivityCoefficientModel.ideal
    mcas_props["density_calculation"] = DensityCalculation.constant

    m.fs.properties = MCASParameterBlock(**mcas_props)
    m.fs.feed = MultiCompFeed(
        default_property_package=m.fs.properties,
        reconcile_using_reaktoro=reconcile_using_reaktoro,
        **feed_specs,
        **feed_options,
    )
    m.fs.feed.fix_and_scale()
    m.fs.feed.report()
    return m


def build_case_with_alk(water, reconcile_using_reaktoro=False):
    mcas_props, feed_specs = get_source_water_data(f"{water}.yaml")
    feed_specs["alkalinity_as_CaCO3"] = 200 * pyunits.mg / pyunits.L

    m = ConcreteModel()
    m.fs = FlowsheetBlock()

    mcas_props["activity_coefficient_model"] = ActivityCoefficientModel.ideal
    mcas_props["density_calculation"] = DensityCalculation.constant

    m.fs.properties = MCASParameterBlock(**mcas_props)
    m.fs.feed = MultiCompFeed(
        default_property_package=m.fs.properties,
        reconcile_using_reaktoro=reconcile_using_reaktoro,
        **feed_specs,
    )
    m.fs.feed.fix_and_scale()
    m.fs.feed.report()
    return m


@pytest.mark.core
@pytest.mark.component
def test_mc_feed():
    m = build_case("USDA_brackish", False)
    m.fs.feed.report(use_default_units=True)
    assert degrees_of_freedom(m) == 0
    iscale.calculate_scaling_factors(m)
    m.fs.feed.initialize()
    assert pytest.approx(m.fs.feed.feed.pH.value, 1e-1) == 7
    assert (
        pytest.approx(
            m.fs.feed.feed.properties[0].flow_mass_phase_comp["Liq", "H2O"].value, 1e-2
        )
        == 0.99663795
    )
    assert (
        pytest.approx(
            m.fs.feed.feed.properties[0].flow_mass_phase_comp["Liq", "Ca_2+"].value,
            1e-2,
        )
        == 0.0002580
    )


@pytest.mark.core
@pytest.mark.component
def test_mc_feed_with_alk():
    m = build_case_with_alk("USDA_brackish", True)
    m.fs.feed.report(use_default_units=True)
    assert degrees_of_freedom(m) == 0
    iscale.calculate_scaling_factors(m)
    m.fs.feed.initialize()
    m.fs.feed.report()
    assert pytest.approx(m.fs.feed.feed.pH.value, 1e-1) == 7
    assert (
        pytest.approx(
            m.fs.feed.feed.properties[0].flow_mass_phase_comp["Liq", "H2O"].value, 1e-2
        )
        == 0.99663795
    )
    assert (
        pytest.approx(
            m.fs.feed.feed.properties[0].conc_mass_phase_comp["Liq", "HCO3_-"].value,
            1e-2,
        )
        == 0.28530949258756755
    )
    assert (
        m.fs.feed.feed.properties[0].conc_mass_phase_comp["Liq", "HCO3_-"].fixed == True
    )


@pytest.mark.core
@pytest.mark.component
def test_product():
    m = build_case("USDA_brackish", False)
    m.fs.feed.report(use_default_units=True)
    m.fs.product = MultiCompProduct(
        default_property_package=m.fs.properties,
    )

    m.fs.feed.outlet.connect_to(m.fs.product.inlet)
    TransformationFactory("network.expand_arcs").apply_to(m)
    assert degrees_of_freedom(m) == 0
    iscale.calculate_scaling_factors(m)
    m.fs.feed.initialize()
    m.fs.product.initialize()
    assert pytest.approx(m.fs.product.product.pH.value, 1e-1) == 7
    assert (
        pytest.approx(
            m.fs.product.product.properties[0].flow_mass_phase_comp["Liq", "H2O"].value,
            1e-2,
        )
        == 0.99663795
    )
    assert (
        pytest.approx(
            m.fs.product.product.properties[0]
            .flow_mass_phase_comp["Liq", "Ca_2+"]
            .value,
            1e-2,
        )
        == 0.0002580
    )


@pytest.mark.core
@pytest.mark.component
def test_with_reaktoro_intialization_feed():
    test_results = {
        "USDA_brackish": {
            "pH": 7.07,
            "H2O": 0.9965786471316685,
            "Cl_-": 0.9293536926966417,
        },
        "Seawater": {
            "pH": 7.56,
            "H2O": 0.9656354752143796,
            "Cl_-": 18.97752498232188,
        },
    }
    for watertype, results in test_results.items():
        m = build_case(watertype, True)
        print(m)
        iscale.calculate_scaling_factors(m)
        assert degrees_of_freedom(m) == 0
        m.fs.feed.initialize()
        assert degrees_of_freedom(m) == 0
        assert pytest.approx(m.fs.feed.feed.pH.value, 1e-3) == results["pH"]
        assert (
            pytest.approx(
                m.fs.feed.feed.properties[0].flow_mass_phase_comp["Liq", "H2O"].value,
                1e-5,
            )
            == results["H2O"]
        )
        assert (
            pytest.approx(
                m.fs.feed.feed.properties[0].conc_mass_phase_comp["Liq", "Cl_-"].value,
                1e-3,
            )
            == results["Cl_-"]
        )


@pytest.mark.core
@pytest.mark.component
def test_reaktoro_reconciliation_carbonate_species():
    """EMWD lists CO2 at 0 mg/L; the reconciliation solves the dissolved CO2 that puts
    the feed at its pH (6.1) without acid, so HCO3_- (the alkalinity) is kept"""
    m = build_case("EMWD", True, reconcile_carbonate_species=True)
    iscale.calculate_scaling_factors(m)
    assert degrees_of_freedom(m) == 0
    m.fs.feed.initialize()
    assert degrees_of_freedom(m) == 0
    feed = m.fs.feed.feed
    props = feed.properties[0]
    pkg = m.fs.properties
    co2 = props.conc_mass_phase_comp["Liq", "CO2"]
    assert co2.fixed
    assert pytest.approx(value(feed.pH), 1e-6) == 6.1
    # HCO3_- is not changed by the reconciliation
    assert (
        pytest.approx(value(props.conc_mass_phase_comp["Liq", "HCO3_-"]), 1e-6) == 0.662
    )
    assert pytest.approx(value(co2), 1e-3) == 0.7647879554946904  # kg/m3
    assert (
        pytest.approx(value(props.conc_mass_phase_comp["Liq", "Cl_-"]), 1e-3)
        == 0.5490069823543476  # 0.565 given
    )
    # the alkalinity Reaktoro computes is the reported 537.5 mg/L as CaCO3 (within
    # the 1-2% of a lab charge balance), not the ~40% left without CO2
    assert pytest.approx(value(feed.alkalinity_as_CaCO3), rel=0.02) == 537.5
    # the apparent (MCAS) composition is electroneutral
    c = {
        j: value(props.conc_mass_phase_comp["Liq", j] / pkg.mw_comp[j])
        for j in pkg.ion_set
    }
    net = sum(value(pkg.charge_comp[j]) * c[j] for j in pkg.ion_set)
    total = sum(abs(value(pkg.charge_comp[j])) * c[j] for j in pkg.ion_set)
    assert abs(net / total) < 1e-6


@pytest.mark.core
@pytest.mark.unit
def test_reconcile_carbonate_species_config_errors():
    # needs the Reaktoro reconciliation
    with pytest.raises(ConfigurationError, match="reconcile_using_reaktoro"):
        build_case("EMWD", False, reconcile_carbonate_species=True)
    # needs CO2 in the property package
    with pytest.raises(ConfigurationError, match="neutral solute 'CO2'"):
        build_case("USDA_brackish", True, reconcile_carbonate_species=True)
