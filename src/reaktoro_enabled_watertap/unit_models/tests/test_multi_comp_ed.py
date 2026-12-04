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
from pyomo.environ import ConcreteModel, Var, Expression
from idaes.core import FlowsheetBlock
from watertap.core.solvers import get_solver

wt_solver = get_solver()


ION_PROPERTIES = {
    "Na_+": {
        "charge": 1,
        "molar_mass": 22.99,  # g/mol
        "equivalent_conductivity": 50.1,  # S cm2/eq
        "diffusion_coefficient": 1.33,  # 10^-9 m2/s (bulk aqueous)
        "membrane_diffusion_coefficient": 0.60,  # 10^-10 m2/s (membrane-phase)
        "drag_factor": 22.2,  # D_aq / D_m
        "electrical_mobility": 5.19,  # 10^-8 m2/(V s)
        "selectivity_ref": 1.0,  # Reference cation
    },
    "Mg_2+": {
        "charge": 2,
        "molar_mass": 24.31,
        "equivalent_conductivity": 53.0,
        "diffusion_coefficient": 0.71,
        "membrane_diffusion_coefficient": 0.16,
        "drag_factor": 44.4,
        "electrical_mobility": 2.75,
        "selectivity_ref": 1.8,
    },
    "Ca_2+": {
        "charge": 2,
        "molar_mass": 40.08,
        "equivalent_conductivity": 59.5,
        "diffusion_coefficient": 0.79,
        "membrane_diffusion_coefficient": 0.18,
        "drag_factor": 44.4,
        "electrical_mobility": 3.08,
        "selectivity_ref": 2.3,
    },
    "K_+": {
        "charge": 1,
        "molar_mass": 39.10,
        "equivalent_conductivity": 73.5,
        "diffusion_coefficient": 1.96,
        "membrane_diffusion_coefficient": 0.88,
        "drag_factor": 22.2,
        "electrical_mobility": 7.62,
        "selectivity_ref": 1.2,
    },
    "H_+": {
        "charge": 1,
        "molar_mass": 1.008,
        "equivalent_conductivity": 350.0,
        "diffusion_coefficient": 9.31,
        "membrane_diffusion_coefficient": 4.19,
        "drag_factor": 22.2,
        "electrical_mobility": 36.25,
        "selectivity_ref": 2.5,
    },
    "Cl_-": {
        "charge": -1,
        "molar_mass": 35.45,
        "equivalent_conductivity": 76.3,
        "diffusion_coefficient": 2.03,
        "membrane_diffusion_coefficient": 0.91,
        "drag_factor": 22.2,
        "electrical_mobility": 7.91,
        "selectivity_ref": 1.0,
    },
    "SO4_2-": {
        "charge": -2,
        "molar_mass": 96.06,
        "equivalent_conductivity": 80.0,
        "diffusion_coefficient": 1.06,
        "membrane_diffusion_coefficient": 0.24,
        "drag_factor": 44.4,
        "electrical_mobility": 4.15,
        "selectivity_ref": 1.6,
    },
    "HCO3_-": {
        "charge": -1,
        "molar_mass": 61.02,
        "equivalent_conductivity": 44.5,
        "diffusion_coefficient": 1.19,
        "membrane_diffusion_coefficient": 0.54,
        "drag_factor": 22.2,
        "electrical_mobility": 4.61,
        "selectivity_ref": 0.8,
    },
    "CO3_2-": {
        "charge": -2,
        "molar_mass": 60.01,
        "equivalent_conductivity": 69.3,
        "diffusion_coefficient": 0.92,
        "membrane_diffusion_coefficient": 0.21,
        "drag_factor": 44.4,
        "electrical_mobility": 3.59,
        "selectivity_ref": 1.3,
    },
    "OH_-": {
        "charge": -1,
        "molar_mass": 17.01,
        "equivalent_conductivity": 198.0,
        "diffusion_coefficient": 5.27,
        "membrane_diffusion_coefficient": 2.37,
        "drag_factor": 22.2,
        "electrical_mobility": 20.55,
        "selectivity_ref": 1.5,
    },
}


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


def calculate_membrane_transport_numbers(
    concentrations, units="mg/L", ref_cation="Na_+", ref_anion="Cl_-"
):
    """
    Calculates fixed, physically consistent membrane transport numbers (t_m)
    and extracts solute diffusivities in the membrane phase (D_m,i) from embedded parameters.

    Parameters:
    -----------
    concentrations : dict
        A dictionary of species concentrations (e.g., {'Na_+': 10500.0, 'Ca_2+': 400.0, ...})
    units : str, optional
        Units of input concentrations. Must be 'mg/L' or 'mol/m3' (default 'mg/L').
    ref_cation : str, optional
        The designated reference cation (default 'Na_+').
    ref_anion : str, optional
        The designated reference anion (default 'Cl_-').

    Returns:
    --------
    dict
        A dictionary containing:
        - 'CEM': solved CEM transport numbers for each ion (sum to 1.0, co-ions = 0.0)
        - 'AEM': solved AEM transport numbers for each ion (sum to 1.0, co-ions = 0.0)
        - 'D_m_si': membrane-phase diffusion coefficients (D_m,i) in SI units (m^2/s)
        - 'D_m_scaled': membrane-phase diffusion coefficients (D_m,i) in 10^-10 m^2/s units
    """
    # Convert input concentrations to mol/m^3 if they are provided in mg/L
    converted_concentrations = {}
    for ion, val in concentrations.items():
        if ion not in ION_PROPERTIES:
            continue
        if units.lower() == "mg/l":
            # mol/m^3 = (mg/L) / (g/mol)
            molar_mass = ION_PROPERTIES[ion]["molar_mass"]
            converted_concentrations[ion] = val / molar_mass
        elif units.lower() in ["mol/m3", "mol/m^3"]:
            converted_concentrations[ion] = val
        else:
            raise ValueError("Unsupported units. Please use 'mg/L' or 'mol/m3'.")

    # Classify active ions from concentrations dictionary
    active_ions = [ion for ion in converted_concentrations]
    cations = [ion for ion in active_ions if ION_PROPERTIES[ion]["charge"] > 0]
    anions = [ion for ion in active_ions if ION_PROPERTIES[ion]["charge"] < 0]

    t_cem = {ion: 0.0 for ion in active_ions}
    t_aem = {ion: 0.0 for ion in active_ions}

    # -------------------------------------------------------------------------
    # Solve Cation Exchange Membrane (CEM)
    # -------------------------------------------------------------------------
    if ref_cation in cations:
        c_ref_cat = converted_concentrations[ref_cation]
        z_ref_cat = abs(ION_PROPERTIES[ref_cation]["charge"])

        cem_sum = 0.0
        for cat in cations:
            if cat == ref_cation:
                continue
            k_sel = ION_PROPERTIES[cat]["selectivity_ref"]
            c_j = converted_concentrations[cat]
            z_j = abs(ION_PROPERTIES[cat]["charge"])
            cem_sum += k_sel * ((z_j * c_j) / (z_ref_cat * c_ref_cat))

        t_ref_cat = 1.0 / (1.0 + cem_sum)
        t_cem[ref_cation] = round(t_ref_cat, 4)

        for cat in cations:
            if cat == ref_cation:
                continue
            k_sel = ION_PROPERTIES[cat]["selectivity_ref"]
            c_j = converted_concentrations[cat]
            z_j = abs(ION_PROPERTIES[cat]["charge"])
            ratio = (z_j * c_j) / (z_ref_cat * c_ref_cat)
            t_cem[cat] = round(t_ref_cat * k_sel * ratio, 4)

    # -------------------------------------------------------------------------
    # Solve Anion Exchange Membrane (AEM)
    # -------------------------------------------------------------------------
    if ref_anion in anions:
        c_ref_ani = converted_concentrations[ref_anion]
        z_ref_ani = abs(ION_PROPERTIES[ref_anion]["charge"])

        aem_sum = 0.0
        for ani in anions:
            if ani == ref_anion:
                continue
            k_sel = ION_PROPERTIES[ani]["selectivity_ref"]
            c_j = converted_concentrations[ani]
            z_j = abs(ION_PROPERTIES[ani]["charge"])
            aem_sum += k_sel * ((z_j * c_j) / (z_ref_ani * c_ref_ani))

        t_ref_ani = 1.0 / (1.0 + aem_sum)
        t_aem[ref_anion] = round(t_ref_ani, 4)

        for ani in anions:
            if ani == ref_anion:
                continue
            k_sel = ION_PROPERTIES[ani]["selectivity_ref"]
            c_j = converted_concentrations[ani]
            z_j = abs(ION_PROPERTIES[ani]["charge"])
            ratio = (z_j * c_j) / (z_ref_ani * c_ref_ani)
            t_aem[ani] = round(t_ref_ani * k_sel * ratio, 4)

    # -------------------------------------------------------------------------
    # Extract Membrane Diffusivities (D_m,i)
    # -------------------------------------------------------------------------
    d_m_scaled = {}
    d_m_si = {}
    for ion in ION_PROPERTIES:
        val_scaled = ION_PROPERTIES[ion]["membrane_diffusion_coefficient"]
        d_m_scaled[ion] = val_scaled
        d_m_si[ion] = val_scaled * 1e-10  # Convert 10^-10 m^2/s to m^2/s

    return {"cem": t_cem, "aem": t_aem, "D_m_scaled": d_m_scaled, "D_m_si": d_m_si}


if __name__ == "__main__":
    from reaktoro_enabled_watertap.kurby import *
    import pprint

    print(10**-8.1)
    assert False
    m = build_case_ed()
    # m.fs.properties.display()
    # pprint.pprint(m.fs.feed.config)
    # for k, v in m.fs.properties.config.items():
    #     print(f"{k}: {v}")
    m.fs.ed = MultiCompEDUnit(default_property_package=m.fs.properties)
    m.fs.product = MultiCompProduct(default_property_package=m.fs.properties)
    m.fs.brine = MultiCompProduct(default_property_package=m.fs.properties)
    m.fs.feed.outlet.connect_to(m.fs.ed.inlet)
    m.fs.ed.outlet_diluate.connect_to(m.fs.product.inlet)
    print(m.fs.product.inlet)
    print(m.fs.ed.outlet_diluate)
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
    m.fs.ed.unit.voltage_applied.fix(6)
    iscale.calculate_scaling_factors(m)
    m.fs.feed.initialize()
    # m.fs.ed.initialize()
    # m.fs.product.initialize()
    # m.fs.brine.initialize()
    print(f"dof = {degrees_of_freedom(m)}")
    conc_ppm = dict()
    # for ion in ION_PROPERTIES:
    for ion in m.fs.ed.unit.ion_set:
        # c = pyunits.convert(m.fs.ed.unit.diluate.properties[0, m.fs.ed.unit.diluate.length_domain.first()].conc_mass_phase_comp["Liq", ion], pyunits.mg/pyunits.L)
        c = pyunits.convert(
            m.fs.feed.feed.properties[0].conc_mass_phase_comp["Liq", ion],
            pyunits.mg / pyunits.L,
        )
        # print(ion, value(c))
        conc_ppm[ion] = value(c)
        # conc_ppm[ion] = m.fs.feed.feed.properties[0].conc_mass_phase_comp["Liq", ion]() * 1e3  # mg/L

    t_n = calculate_membrane_transport_numbers(conc_ppm)
    pprint.pprint(t_n)
    m.fs.ed.unit.ion_trans_number_membrane.display()
    for (mem, ion), v in m.fs.ed.unit.ion_trans_number_membrane.items():
        v.fix(t_n[mem][ion])
        if t_n[mem][ion] != 0:
            iscale.set_scaling_factor(v, 1 / t_n[mem][ion])
        else:
            iscale.set_scaling_factor(v, 1)

        m.fs.ed.unit.solute_diffusivity_membrane[mem, ion].fix(t_n["D_m_si"][ion])
        if t_n["D_m_si"][ion] != 0:
            iscale.set_scaling_factor(
                m.fs.ed.unit.solute_diffusivity_membrane[mem, ion],
                1 / t_n["D_m_si"][ion],
            )
        else:
            iscale.set_scaling_factor(
                m.fs.ed.unit.solute_diffusivity_membrane[mem, ion], 1
            )
        # iscale.set_scaling_factor(v, 1 / t_n[mem][ion])
        print(f"Membrane: {mem}, Ion: {ion}, Value: {value(v)}")

    # m.fs.ed.unit.ion_trans_number_membrane_x["aem", :, "Cl_-"].fix()
    # m.fs.ed.unit.ion_trans_number_membrane_x["cem", :, "Na_+"].fix()
    print(f"dof = {degrees_of_freedom(m)}")
    # iscale.calculate_scaling_factors(m)
    # m.fs.feed.initialize()
    m.fs.ed.initialize()
    m.fs.product.initialize()
    m.fs.brine.initialize()
    results = wt_solver.solve(m, tee=True)
    assert_optimal_termination(results)
    for volts in [7, 8]:
        m.fs.ed.unit.voltage_applied.fix(volts)
        results = wt_solver.solve(m, tee=True)
        try:
            assert_optimal_termination(results)
        except:
            check_scaling(m.fs.unit.ed)
            assert False
    #     # m.fs.feed.feed.properties[0].conc_mass_phase_comp.display()
    #     # m.fs.feed.feed.properties[0].flow_vol_phase.display()
    #     m.fs.ed.unit.diluate.properties[0, m.fs.ed.unit.diluate.length_domain.last()].conc_mass_phase_comp.display()
    #     # m.fs.ed.unit.diluate.properties[0, :].conc_mass_phase_comp.display()
    #     # m.fs.ed.unit.report()
    #     # print_results(m.fs.feed.feed.properties[0], descend_into=False)
    #     # print_results(m.fs.ed.splitter.mixed_state[0], descend_into=False)
    # print_results(m.fs.ed.unit, descend_into=False, m_comps=[Var, Expression], w=(90, 20, 20, 10))
    # check_scaling(m.fs.ed.unit, descend_into=False, w=(90, 20, 20, 10))

    ##### PLOT CONCENTRATIONS ALONG LENGTH
    import matplotlib.pyplot as plt
    from collections import defaultdict
    import itertools

    colors = itertools.cycle(["b", "g", "r", "c", "m", "y", "k"])

    color_dict = dict()
    for comp in m.fs.ed.unit.ion_set:
        color_dict[comp] = next(colors)

    xs = sorted(list(m.fs.ed.unit.diluate.length_domain))
    has_line = False

    fig, (ax_cem, ax_aem) = plt.subplots(1, 2, figsize=(18, 9))
    # for mem in m.fs.ed.unit.membrane_set:
    #     if mem == "aem":
    #         ls = ":"
    #     else:
    #         ls = "-"
    for side in m.fs.ed.unit.electrode_side_set:
        if side == "cathode_left":
            ls = ":"
        else:
            ls = "-"
        for mem in m.fs.ed.unit.membrane_set:
            # for comp in m.fs.ed.unit.ion_set:
            # ys[comp] = []
            ys = defaultdict(list)
            for (
                mem_i,
                side_i,
                _,
                x,
                j_i,
            ), v in m.fs.ed.unit.conc_mem_surf_mass_x.items():
                c0 = m.fs.ed.splitter.splitter.mixed_state[0].conc_mass_phase_comp[
                    "Liq", j_i
                ]()
                if mem_i == mem and side_i == side:
                    # ys[j_i].append(value(v) / c0)
                    ys[j_i].append(value(v))
                # print((mem, side, t, x, j), value(v))
                # # d[mem][side][t][x][j] = value(v)
                # # d[mem][(side, t, x, j)] = value(v)
                # d[mem][side][j].append(value(v))

            # fig, ax = plt.subplots()
            for comp in m.fs.ed.unit.ion_set:
                # if "+" not in comp:
                #     continue
                # if side == "cathode_left":
                if mem == "cem":
                    if side == "cathode_left":
                        channel = "Concentrate"
                        ls = ":"
                    else:
                        channel = "Diluate"
                        ls = "-"
                        # continue
                    # print(comp, mem, side)
                    # ax_cem.plot(xs, ys[comp], label=f"{mem.upper()} - {comp}")
                    ax_cem.plot(
                        # ys[comp],
                        # [_y * -1 for _y in ys[comp]],
                        xs,
                        ys[comp],
                        label=f"{channel} - {comp}",
                        ls=ls,
                        color=color_dict[comp],
                    )
                    # if not has_line:
                    #     ax_cem.vlines(x=-1, ymin=min(xs), ymax=max(xs), colors="k", linestyles="--")
                    #     has_line = True
                else:
                    if side == "cathode_left":
                        channel = "Diluate"
                        ls = "-"
                    else:
                        channel = "Concentrate"
                        ls = ":"
                    ax_aem.plot(
                        # ys[comp],
                        xs,
                        ys[comp],
                        label=f"{channel} - {comp}",
                        ls=ls,
                        color=color_dict[comp],
                    )

                    # ax_cem.vlines(x=1, ymin=min(xs), ymax=max(xs), colors="k", linestyles="--")
    # ax_cem.set_ylabel("Concentration (Ci/C0)")
    # ax_cem.set_xlabel("Length")
    # ax_aem.set_xlabel("Length")
    # ax_aem.set_ylabel("Concentration (Ci/C0)")
    ax_cem.set_ylabel("Concentration (Ci/C0)")
    ax_cem.set_xlabel("Length")
    # ax_aem.set_ylabel("Concentration (Ci/C0)")
    ax_aem.set_xlabel("Length")
    # ax_aem.vlines(x=1, ymin=min(xs), ymax=max(xs), colors="k", linestyles="--")
    # ax_cem.vlines(x=1, ymin=min(xs), ymax=max(xs), colors="k", linestyles="--")
    # ax_cem.legend()
    # ax_aem.legend()
    ax_cem.set_title("CEM")
    ax_aem.set_title("AEM")
    # xticks = ax_cem.get_xticks()
    # xticks = [_x*-1 for _x in xticks]
    # # ax_cem.set_xticks(xticks)
    # ax_cem.set_xticklabels([str(_x) for _x in xticks])
    axs = [ax_cem, ax_aem]
    for ax in axs:
        ax.grid(visible=True)
        ax.legend(ncols=2)
        for spine in ax.spines.values():
            spine.set_visible(False)
        # if ax is ax_aem:
        #     ax.set_axis_off() 
    fig.tight_layout()
    # ax.set_title(f"{mem} - {side} - {comp}")
    p = "/Users/ksitterl/Documents/Python/reaktoro_enabled_watertap/reaktoro_enabled_watertap/src/reaktoro_enabled_watertap/unit_models/kurby/test_figs"
    fig.savefig(f"{p}/test.png")
    m.fs.ed.disposal_salinity.display()
    m.fs.ed.product_salinity.display()


#     model = m.fs.ed.unit
#     # After solving:
#     for x in model.diluate.length_domain:
#         for j in model.config.property_package.ion_set:
#             net = value(model.mass_transfer_net[x, j])
#             diff = value(model.mass_transfer_diffusion_term[x, j])
#             migr = value(model.mass_transfer_migration_term[x, j])
#             if (
#                 net > 0
#             ):  # Positve means mass transfer is pushing solute back INTO the diluate
#                 print(
#                     f"⚠️ Back-diffusion leak! Species {j} is entering diluate at x = {x:.2f} (Net: {net:.2e} mol/s)"
#                 )
#             else:
#                 print(
#                     f"Diffusion: {diff:.2e} mol/s, Migration: {migr:.2e} mol/s"
#                 )
#                 print(
#                     f"Species {j} is leaving diluate at x = {x:.2f} (Net: {net:.2e} mol/s)"
#                 )

#     # m.fs.ed.splitter.splitter.mixed_state[0].display()
#     # plt.show()

#     # for j in m.fs.ed.unit.config.property_package.ion_set:
#     #     d[j] = [pyunits.convert(
#     #         m.fs.ed.unit.diluate.conc_mem_surf_mass_x["aem", "diluate", 0, xi, j],
#     #         to_units=pyunits.gram / pyunits.liter,
#     #     ) for xi in x]
# #     m.fs.ed.unit.diluate.pH.display()
# #     m.fs.ed.unit.diluate.properties[0,0].trans_num_phase_comp.display()
# #     m.fs.ed.unit.diluate.mass_transfer_term.display()
# #     # m.fs.ed.unit.diluate.length_domain.spacing(0)
# #     grid = sorted(list(m.fs.ed.unit.diluate.length_domain))

# # # For any point x, find its index in the grid
# #     # idx = grid.index(2)
# #     # print(idx)
# #     print(grid)
# #     # print_results(m.fs.ed.unit.diluate, descend_into=False)
# #     # for k, v in m.fs.ed.unit.config.items():
# #     #     print(f"{k}: {v}")
# #     #     if k == "property_package_args":
# #     #         for arg_k, arg_v in m.fs.properties.config.items():
# #     #             print(f"  {arg_k}: {arg_v}")
# #     # m.fs.ed.length_domain.display()
# #     # m.fs.ed.product_salinity.display()
# #     # m.fs.ed.splitter.mixed_state[0].display()
# #     # print(*dir(m.fs.ed.unit.diluate), sep="\n")
# #     # print(m.fs.ed.unit.diluate.index_set().first())
# #     # print(m.fs.ed.unit.diluate.index_set().last())
# #     # for k in m.fs.ed.unit.diluate.index_set():
# #     #     print(k)
# #     # water = "ed_test"
# #     # mcas_props, feed_specs = get_source_water_data(f"{water}.yaml")
# #     # pprint.pprint(mcas_props)
# #     # pprint.pprint(feed_specs)
# #     # m, results = build_and_solve_wt_ed()
# #     # m.fs.unit.diluate.properties[0, 0].display()
