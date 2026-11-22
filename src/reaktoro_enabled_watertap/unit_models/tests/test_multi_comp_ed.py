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
import pprint
import pytest

from reaktoro_enabled_watertap.unit_models.multi_comp_ed_unit import (
    MultiCompEDUnit,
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
    value,
    assert_optimal_termination,
    units as pyunits,
)
from watertap.property_models.multicomp_aq_sol_prop_pack import (
    MCASParameterBlock,
    ActivityCoefficientModel,
    DensityCalculation,
)
from watertap.costing import WaterTAPCosting
import watertap.property_models.seawater_prop_pack as sea_water_props


from reaktoro_enabled_watertap.water_sources.source_water_importer import (
    get_source_water_data,
)
########################################################
# For build_case
from reaktoro_enabled_watertap.unit_models.multi_comp_feed_unit import (
    MultiCompFeed,
)
from reaktoro_enabled_watertap.unit_models.multi_comp_product_unit import (
    MultiCompProduct,
)
from pyomo.environ import ConcreteModel
from idaes.core import FlowsheetBlock

########################################################
# For pure watertap model
import pytest
import re
from watertap.property_models.multicomp_aq_sol_prop_pack import MCASParameterBlock
from watertap.unit_models.electrodialysis_1D import (
    ElectricalOperationMode,
    Electrodialysis1D,
    PressureDropMethod,
    FrictionFactorMethod,
    HydraulicDiameterMethod,
    LimitingCurrentDensityMethod,
)
from watertap.costing import WaterTAPCosting
from pyomo.environ import (
    ConcreteModel,
    assert_optimal_termination,
    value,
    Set,
    Var,
    Constraint,
)
from idaes.core import (
    FlowsheetBlock,
    EnergyBalanceType,
    MaterialBalanceType,
    MomentumBalanceType,
    UnitModelCostingBlock,
)
from idaes.core.util.model_statistics import degrees_of_freedom
from pyomo.util.check_units import assert_units_consistent
import idaes.core.util.scaling as iscale
from idaes.core.util.testing import initialization_tester
from watertap.core.solvers import get_solver
from idaes.core.util.exceptions import ConfigurationError
import idaes.logger as idaeslog

wt_solver = get_solver()


def build_case_ed(water="ed_test", reconcile_using_reaktoro=False):
    mcas_props, feed_specs = get_source_water_data(f"{water}.yaml")
    m = ConcreteModel()
    m.fs = FlowsheetBlock()

    mcas_props["activity_coefficient_model"] = ActivityCoefficientModel.ideal
    mcas_props["density_calculation"] = DensityCalculation.constant
    # pprint.pprint(mcas_props)
    # pprint.pprint(feed_specs)

    m.fs.properties = MCASParameterBlock(**mcas_props)
    m.fs.feed = MultiCompFeed(
        default_property_package=m.fs.properties,
        reconcile_using_reaktoro=reconcile_using_reaktoro,
        **feed_specs,
    )
    m.fs.feed.fix_and_scale()
    m.fs.feed.report()
    return m



def build_ed():
    # from ED1D test in watertap
    m = ConcreteModel()

    m.fs = FlowsheetBlock(dynamic=False)
    ion_dict = {
        "solute_list": ["Na_+", "Cl_-"],
        "mw_data": {"H2O": 18e-3, "Na_+": 23e-3, "Cl_-": 35.5e-3},
        "elec_mobility_data": {("Liq", "Na_+"): 5.19e-8, ("Liq", "Cl_-"): 7.92e-8},
        "charge": {"Na_+": 1, "Cl_-": -1},
    }
    m.fs.properties = MCASParameterBlock(**ion_dict)
    m.fs.unit = Electrodialysis1D(
        property_package=m.fs.properties,
        operation_mode=ElectricalOperationMode.Constant_Voltage,
        finite_elements=20,
        pressure_drop_method=PressureDropMethod.none,
    )
    return m



def set_ed_operation(m):
    assert_units_consistent(m)
    assert degrees_of_freedom(m) == 37
    # Specify a system
    # Note: Testing scenarios in this file are primarily in accord with an experimental
    # setup reported by Campione et al. in Desalination 465 (2019): 79-93.
    # set the operational parameters
    m.fs.unit.water_trans_number_membrane["cem"].fix(5.8)
    m.fs.unit.water_trans_number_membrane["aem"].fix(4.3)
    m.fs.unit.water_permeability_membrane["cem"].fix(2.16e-14)
    m.fs.unit.water_permeability_membrane["aem"].fix(1.75e-14)
    m.fs.unit.voltage_applied.fix(0.5)
    m.fs.unit.electrodes_resistance.fix(0)
    m.fs.unit.cell_pair_num.fix(10)
    m.fs.unit.current_utilization.fix(1)
    m.fs.unit.channel_height.fix(2.7e-4)
    m.fs.unit.membrane_areal_resistance["cem"].fix(1.89e-4)
    m.fs.unit.membrane_areal_resistance["aem"].fix(1.77e-4)
    m.fs.unit.membrane_areal_resistance_coef["cem"].fix(0)
    m.fs.unit.membrane_areal_resistance_coef["aem"].fix(0)
    m.fs.unit.cell_width.fix(0.1)
    m.fs.unit.cell_length.fix(0.79)
    m.fs.unit.membrane_thickness["aem"].fix(1.3e-4)
    m.fs.unit.membrane_thickness["cem"].fix(1.3e-4)
    m.fs.unit.solute_diffusivity_membrane["cem", "Na_+"].fix(1.8e-10)
    m.fs.unit.solute_diffusivity_membrane["aem", "Na_+"].fix(1.25e-10)
    m.fs.unit.solute_diffusivity_membrane["cem", "Cl_-"].fix(1.8e-10)
    m.fs.unit.solute_diffusivity_membrane["aem", "Cl_-"].fix(1.25e-10)
    m.fs.unit.ion_trans_number_membrane["cem", "Na_+"].fix(1)
    m.fs.unit.ion_trans_number_membrane["aem", "Na_+"].fix(0)
    m.fs.unit.ion_trans_number_membrane["cem", "Cl_-"].fix(0)
    m.fs.unit.ion_trans_number_membrane["aem", "Cl_-"].fix(1)
    m.fs.unit.spacer_porosity.fix(1)
    m.fs.unit.spacer_conductivity_coefficient.fix(1)


    # set the inlet stream
    m.fs.unit.inlet_diluate.pressure.fix(101325)
    m.fs.unit.inlet_diluate.temperature.fix(298.15)
    m.fs.unit.inlet_diluate.flow_mol_phase_comp[0, "Liq", "H2O"].fix(2.40e-1)
    m.fs.unit.inlet_diluate.flow_mol_phase_comp[0, "Liq", "Na_+"].fix(7.38e-4)
    m.fs.unit.inlet_diluate.flow_mol_phase_comp[0, "Liq", "Cl_-"].fix(7.38e-4)
    m.fs.unit.inlet_concentrate.pressure.fix(101325)
    m.fs.unit.inlet_concentrate.temperature.fix(298.15)
    m.fs.unit.inlet_concentrate.flow_mol_phase_comp[0, "Liq", "H2O"].fix(2.40e-1)
    m.fs.unit.inlet_concentrate.flow_mol_phase_comp[0, "Liq", "Na_+"].fix(7.38e-4)
    m.fs.unit.inlet_concentrate.flow_mol_phase_comp[0, "Liq", "Cl_-"].fix(7.38e-4)

    m.fs.properties.set_default_scaling(
        "flow_mol_phase_comp", 1e1, index=("Liq", "H2O")
    )
    m.fs.properties.set_default_scaling(
        "flow_mol_phase_comp", 5e1, index=("Liq", "Na_+")
    )
    m.fs.properties.set_default_scaling(
        "flow_mol_phase_comp", 5e1, index=("Liq", "Cl_-")
    )
    # set scaling factors for some vars
    iscale.set_scaling_factor(m.fs.unit.cell_width, 100)
    iscale.set_scaling_factor(m.fs.unit.cell_length, 10)
    iscale.calculate_scaling_factors(m.fs)

def build_and_solve_wt_ed():
    m = build_ed()
    set_ed_operation(m)
    print(f"dof = {degrees_of_freedom(m)}")
    m.fs.unit.initialize()
    results = wt_solver.solve(m, tee=True)
    print(f"Solver status: {results.solver.status}")
    return m, results


if __name__ == "__main__":
    from reaktoro_enabled_watertap.kurby import *
    import pprint
    m = build_case_ed()
    # m.fs.properties.display()
    # pprint.pprint(m.fs.feed.config)
    # for k, v in m.fs.properties.config.items():
    #     print(f"{k}: {v}")
    m.fs.ed = MultiCompEDUnit(
        default_property_package=m.fs.properties
    )
    m.fs.product = MultiCompProduct(
        default_property_package=m.fs.properties
    )
    m.fs.brine = MultiCompProduct(
        default_property_package=m.fs.properties
    )
    m.fs.feed.outlet.connect_to(m.fs.ed.inlet)
    m.fs.ed.outlet_diluate.connect_to(m.fs.product.inlet)
    m.fs.ed.outlet_concentrate.connect_to(m.fs.brine.inlet)

    TransformationFactory("network.expand_arcs").apply_to(m)
    m.fs.properties.set_default_scaling(
        "flow_mol_phase_comp", 1e1, index=("Liq", "H2O")
    )
    m.fs.properties.set_default_scaling(
        "flow_mol_phase_comp", 5e1, index=("Liq", "Na_+")
    )
    m.fs.properties.set_default_scaling(
        "flow_mol_phase_comp", 5e1, index=("Liq", "Cl_-")
    )
    m.fs.ed.fix_and_scale()
    print(f"dof = {degrees_of_freedom(m)}")
    iscale.calculate_scaling_factors(m)
    m.fs.feed.initialize()
    m.fs.ed.initialize()
    m.fs.product.initialize()
    m.fs.brine.initialize()
    results = wt_solver.solve(m, tee=True)
    assert_optimal_termination(results)
    # m.fs.feed.feed.properties[0].conc_mass_phase_comp.display()
    # m.fs.feed.feed.properties[0].flow_vol_phase.display()
    m.fs.ed.unit.diluate.properties[0, m.fs.ed.unit.diluate.length_domain.last()].conc_mass_phase_comp.display()
    # m.fs.ed.unit.diluate.properties[0, :].conc_mass_phase_comp.display()
    # m.fs.ed.unit.report()
    # print_results(m.fs.feed.feed.properties[0], descend_into=False)
    # print_results(m.fs.ed.splitter.mixed_state[0], descend_into=False)
    # print_results(m.fs.ed.unit, descend_into=False)
    # print_results(m.fs.ed.unit.diluate, descend_into=False)
    # for k, v in m.fs.ed.unit.config.items():
    #     print(f"{k}: {v}")
    #     if k == "property_package_args":
    #         for arg_k, arg_v in m.fs.properties.config.items():
    #             print(f"  {arg_k}: {arg_v}")
    # m.fs.ed.length_domain.display()
    # m.fs.ed.product_salinity.display()
    # m.fs.ed.splitter.mixed_state[0].display()
    # print(*dir(m.fs.ed.unit.diluate), sep="\n")
    # print(m.fs.ed.unit.diluate.index_set().first())
    # print(m.fs.ed.unit.diluate.index_set().last())
    # for k in m.fs.ed.unit.diluate.index_set():
    #     print(k)
    # water = "ed_test"
    # mcas_props, feed_specs = get_source_water_data(f"{water}.yaml")
    # pprint.pprint(mcas_props)
    # pprint.pprint(feed_specs)
    # m, results = build_and_solve_wt_ed()
    # m.fs.unit.diluate.properties[0, 0].display()