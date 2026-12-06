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

from pyomo.environ import (
    ConcreteModel,
    TransformationFactory,
    assert_optimal_termination,
    value,
)
from idaes.core import FlowsheetBlock
from idaes.core.util.exceptions import ConfigurationError
from idaes.core.util.model_statistics import degrees_of_freedom
import idaes.core.util.scaling as iscale

from watertap.core.solvers import get_solver
from watertap.property_models.multicomp_aq_sol_prop_pack import (
    ActivityCoefficientModel,
    DensityCalculation,
    MCASParameterBlock,
)
from watertap.unit_models.electrodialysis_1D import LimitingCurrentDensityMethod
from reaktoro_pse.core.util_classes.cyipopt_solver import (
    get_cyipopt_watertap_solver,
)

from reaktoro_enabled_watertap.unit_models.multi_comp_ed_unit import (
    CONC_SIDE,
    DIL_SIDE,
    MEM_SIGN,
    ConcentrateDLThicknessMethod,
    InterfaceChargeBalance,
    InterfaceConcentrationModel,
    IonSpecificSurfaces,
    MembraneChargeModel,
    MembraneDiffusionBasis,
    MembraneTransportNumbers,
    MultiCompEDUnit,
)
from reaktoro_enabled_watertap.unit_models.multi_comp_feed_unit import MultiCompFeed
from reaktoro_enabled_watertap.unit_models.multi_comp_product_unit import (
    MultiCompProduct,
)
from reaktoro_enabled_watertap.water_sources.source_water_importer import (
    get_source_water_data,
)

wt_solver = get_solver()


def build_case_ed(water="ed_test", reconcile_using_reaktoro=False, pE=None):
    mcas_props, feed_specs = get_source_water_data(f"{water}.yaml")
    m = ConcreteModel()
    m.fs = FlowsheetBlock()

    mcas_props["activity_coefficient_model"] = ActivityCoefficientModel.ideal
    mcas_props["density_calculation"] = DensityCalculation.constant
    # pprint.pprint(mcas_props)
    # pprint.pprint(feed_specs)

    m.fs.properties = MCASParameterBlock(**mcas_props)
    if pE is not None:
        feed_specs["pE"] = pE
    m.fs.feed = MultiCompFeed(
        default_property_package=m.fs.properties,
        reconcile_using_reaktoro=reconcile_using_reaktoro,
        **feed_specs,
    )
    m.fs.feed.fix_and_scale()
    m.fs.feed.report()
    return m


def build_and_solve(**unit_kwargs):
    # expected values in these tests were validated with WaterTAP's InitialValue
    # limiting current (500 A/m2 at the inlet); the unit default is Empirical
    unit_kwargs.setdefault(
        "ed_options_dict",
        {"limiting_current_density_method": LimitingCurrentDensityMethod.InitialValue},
    )
    track_pE = unit_kwargs.get("track_pE", False)
    m = build_case_ed(reconcile_using_reaktoro=True, pE=4 if track_pE else None)
    m.fs.ed = MultiCompEDUnit(default_property_package=m.fs.properties, **unit_kwargs)
    m.fs.product = MultiCompProduct(
        default_property_package=m.fs.properties, track_pE=track_pE
    )
    m.fs.brine = MultiCompProduct(
        default_property_package=m.fs.properties, track_pE=track_pE
    )
    m.fs.feed.outlet.connect_to(m.fs.ed.inlet)
    m.fs.ed.outlet_diluate.connect_to(m.fs.product.inlet)
    m.fs.ed.outlet_concentrate.connect_to(m.fs.brine.inlet)
    TransformationFactory("network.expand_arcs").apply_to(m)
    for ion, sf in [("H2O", 1e1), ("Na_+", 5e1), ("Cl_-", 5e1)]:
        m.fs.properties.set_default_scaling(
            "flow_mol_phase_comp", sf, index=("Liq", ion)
        )
    m.fs.ed.fix_and_scale()
    m.fs.ed.unit.voltage_applied.fix(6)
    iscale.calculate_scaling_factors(m)
    m.fs.feed.initialize()

    # membrane transport numbers are fixed in set_fixed_operation and recomputed from
    # the inlet composition during initialization
    assert degrees_of_freedom(m) == 0
    m.fs.ed.initialize()
    m.fs.product.initialize()
    m.fs.brine.initialize()
    assert degrees_of_freedom(m) == 0
    results = get_cyipopt_watertap_solver().solve(m)
    assert_optimal_termination(results)
    return m


@pytest.mark.core
@pytest.mark.unit
@pytest.mark.parametrize(
    "charge_model, surfaces, t_numbers, basis",
    [
        (
            MembraneChargeModel.donnan,
            IonSpecificSurfaces.all,
            MembraneTransportNumbers.donnan,
            MembraneDiffusionBasis.membrane_coion,
        ),
        (
            MembraneChargeModel.none,
            IonSpecificSurfaces.concentrate,
            MembraneTransportNumbers.fixed,
            MembraneDiffusionBasis.solution,
        ),
    ],
)
def test_ed_config_defaults(charge_model, surfaces, t_numbers, basis):
    m = build_case_ed()
    m.fs.ed = MultiCompEDUnit(
        default_property_package=m.fs.properties,
        add_reaktoro_chemistry=False,
        membrane_charge_model=charge_model,
    )
    cfg = m.fs.ed.config
    assert cfg.membrane_charge_model is charge_model
    assert cfg.concentrate_dl_thickness is ConcentrateDLThicknessMethod.hydrodynamic
    assert cfg.interface_concentration_model is InterfaceConcentrationModel.ion_specific
    assert cfg.interface_charge_balance is InterfaceChargeBalance.strict
    assert cfg.ion_specific_surfaces == surfaces
    assert cfg.membrane_transport_numbers == t_numbers
    assert cfg.membrane_diffusion_basis == basis
    assert (m.fs.ed.find_component("fixed_charge_concentration") is not None) == (
        charge_model == MembraneChargeModel.donnan
    )
    m.fs.ed.set_fixed_operation()
    for (mem, j), v in m.fs.ed.unit.ion_trans_number_membrane.items():
        assert v.fixed
        assert m.fs.ed.unit.solute_diffusivity_membrane[mem, j].fixed
        if not m.fs.ed._is_counter_ion(mem, j):
            assert value(v) == 0

    # default Empirical limiting current uses adjustable (fixed) coefficients
    unit = m.fs.ed.unit
    assert (
        unit.config.limiting_current_density_method
        == LimitingCurrentDensityMethod.Empirical
    )
    assert not any(c.active for c in unit.eq_current_dens_lim_x.values())
    assert all(c.active for c in unit.eq_current_dens_lim_x_adjustable.values())
    assert unit.limiting_current_coeff.fixed
    assert value(unit.limiting_current_coeff) == 25
    assert unit.limiting_current_velocity_exponent.fixed
    assert value(unit.limiting_current_velocity_exponent) == 0.5


@pytest.mark.core
@pytest.mark.unit
def test_ed_config_enum_names():
    # member names given as strings are converted to the Enum members
    m = build_case_ed()
    m.fs.ed = MultiCompEDUnit(
        default_property_package=m.fs.properties,
        add_reaktoro_chemistry=False,
        membrane_charge_model="none",
        ion_specific_surfaces="all",
        concentrate_dl_thickness="watertap",
        interface_concentration_model="uniform",
        interface_charge_balance="match_bulk",
    )
    cfg = m.fs.ed.config
    assert cfg.membrane_charge_model is MembraneChargeModel.none
    assert cfg.ion_specific_surfaces is IonSpecificSurfaces.all
    assert cfg.concentrate_dl_thickness is ConcentrateDLThicknessMethod.watertap
    assert cfg.interface_concentration_model is InterfaceConcentrationModel.uniform
    assert cfg.interface_charge_balance is InterfaceChargeBalance.match_bulk
    assert cfg.membrane_transport_numbers is MembraneTransportNumbers.fixed
    assert cfg.membrane_diffusion_basis is MembraneDiffusionBasis.solution
    # StrEnum members compare equal to plain strings
    assert cfg.membrane_charge_model == "none"
    assert cfg.ion_specific_surfaces == "all"

    for bad in ("teorell", "gouy_chapman"):  # gouy_chapman was removed
        with pytest.raises(ValueError):
            m.fs.ed_bad = MultiCompEDUnit(
                default_property_package=m.fs.properties,
                add_reaktoro_chemistry=False,
                membrane_charge_model=bad,
            )


@pytest.mark.core
@pytest.mark.unit
@pytest.mark.parametrize(
    "options",
    [
        {
            "membrane_charge_model": MembraneChargeModel.none,
            "membrane_transport_numbers": MembraneTransportNumbers.donnan,
        },
        {
            "membrane_charge_model": MembraneChargeModel.none,
            "membrane_diffusion_basis": MembraneDiffusionBasis.membrane,
        },
        {"electroneutral_membrane_diffusion": False},
    ],
)
def test_ed_config_errors(options):
    m = build_case_ed()
    with pytest.raises(ConfigurationError):
        m.fs.ed = MultiCompEDUnit(
            default_property_package=m.fs.properties,
            add_reaktoro_chemistry=False,
            **options,
        )


@pytest.mark.core
@pytest.mark.component
def test_ed_interface_scaling():
    m = build_and_solve(membrane_charge_model=MembraneChargeModel.none)
    ed = m.fs.ed
    unit = ed.unit
    t, xL = 0, ed.length_domain.last()
    z = {j: value(unit.config.property_package.charge_comp[j]) for j in unit.ion_set}

    # bulk channels stay electroneutral with zero-current membrane diffusion
    bulk = unit.concentrate.properties[t, xL]
    net = sum(z[j] * value(bulk.conc_mol_phase_comp["Liq", j]) for j in unit.ion_set)
    total = sum(
        abs(z[j]) * value(bulk.conc_mol_phase_comp["Liq", j]) for j in unit.ion_set
    )
    assert abs(net / total) < 1e-3

    for mem in unit.membrane_set:
        side = CONC_SIDE[mem]
        # interface is electroneutral
        assert sum(
            z[j] * value(unit.conc_mem_surf_mol_x[mem, side, t, xL, j])
            for j in unit.ion_set
        ) == pytest.approx(0, abs=1e-8)

    # concentrate-side film thickness follows the channel hydrodynamics (k_m ~ v**0.5),
    # not the concentrate/diluate concentration ratio
    q_ratio = value(
        unit.diluate.properties[t, xL].flow_vol_phase["Liq"]
        / unit.concentrate.properties[t, xL].flow_vol_phase["Liq"]
    )
    for mem in unit.membrane_set:
        d_conc = value(unit.dl_thickness_x[mem, CONC_SIDE[mem], t, xL])
        d_dil = value(unit.dl_thickness_x[mem, DIL_SIDE[mem], t, xL])
        assert d_conc == pytest.approx(d_dil * q_ratio**0.5, rel=1e-6)
        assert d_conc < 0.5 * value(unit.channel_height)

    # Divalent counter-ions polarize more than the WaterTAP uniform factor
    uniform = value(1 + unit.current_density_x[t, xL] / unit.current_dens_lim_x[t, xL])
    ca_ratio = value(
        unit.conc_mem_surf_mol_x["cem", "cathode_left", t, xL, "Ca_2+"]
        / bulk.conc_mol_phase_comp["Liq", "Ca_2+"]
    )
    assert ca_ratio > uniform

    assert value(ed.splitter.splitter.pH) == pytest.approx(7.2, abs=1e-6)
    # no speciation in the stack: both outlets carry the feed pH downstream
    for cv, prod in [("diluate", m.fs.product), ("concentrate", m.fs.brine)]:
        assert value(unit.find_component(cv).pH) == pytest.approx(7.2, abs=1e-6)
        assert value(prod.product.pH) == pytest.approx(7.2, abs=1e-6)
    assert value(ed.scaling_tendency["cem", "Calcite"]) == pytest.approx(
        0.4542, rel=1e-2
    )
    assert value(ed.scaling_tendency["cem", "Gypsum"]) == pytest.approx(
        0.3231, rel=1e-2
    )
    assert value(ed.scaling_tendency["aem", "Calcite"]) == pytest.approx(
        0.3817, rel=1e-2
    )
    assert value(ed.scaling_tendency["aem", "Gypsum"]) == pytest.approx(
        0.3015, rel=1e-2
    )


@pytest.mark.core
@pytest.mark.component
def test_ed_track_pE():
    m = build_and_solve(track_pE=True)
    ed = m.fs.ed
    sp = ed.splitter.splitter
    assert value(m.fs.feed.feed.pE) == pytest.approx(4, abs=1e-8)
    assert value(sp.pE) == pytest.approx(4, abs=1e-8)
    # no redox chemistry in the stack: both outlets carry the feed pE (and pH)
    for cv, prod in [("diluate", m.fs.product), ("concentrate", m.fs.brine)]:
        assert value(ed.unit.find_component(cv).pE) == pytest.approx(4, abs=1e-8)
        assert value(prod.product.pE) == pytest.approx(4, abs=1e-8)
        assert value(prod.product.pH) == pytest.approx(7.2, abs=1e-6)
    # the scaling blocks take pE as an input; calcite and gypsum are not redox
    # sensitive at pE 4, so the results match test_ed_donnan_scaling
    assert value(ed.scaling_tendency["cem", "Calcite"]) == pytest.approx(
        0.3678, rel=1e-2
    )
    assert value(ed.scaling_tendency["cem", "Gypsum"]) == pytest.approx(
        0.2872, rel=1e-2
    )
    state = ed.get_model_state_dict()["ED operation"]
    assert value(state["Concentrate (brine) pE"]) == pytest.approx(4, abs=1e-8)


@pytest.mark.core
@pytest.mark.component
def test_ed_donnan_scaling():
    m = build_and_solve()  # default: Donnan membrane charge
    ed = m.fs.ed
    unit = ed.unit
    t, x0, xL = 0, ed.length_domain.first(), ed.length_domain.last()
    ions = list(unit.ion_set)
    z = {j: value(unit.config.property_package.charge_comp[j]) for j in ions}

    for mem in unit.membrane_set:
        X = value(ed.fixed_charge_concentration[mem])
        assert X == pytest.approx(4800)
        for side in (CONC_SIDE[mem], DIL_SIDE[mem]):
            for x in (x0, xL):
                # membrane phase carries the fixed charge
                assert sum(
                    z[j] * value(ed.conc_membrane_mol[mem, side, t, x, j]) for j in ions
                ) == pytest.approx(MEM_SIGN[mem] * X, rel=1e-6)
                # sign of the Donnan potential follows the fixed charge
                y = value(ed.donnan_potential_dimensionless[mem, side, t, x])
                assert y < 0 if mem == "cem" else y > 0
            # neutral-salt activity product is invariant across the Donnan interface
            iap_sol = value(
                unit.conc_mem_surf_mol_x[mem, side, t, xL, "Ca_2+"]
            ) * value(unit.conc_mem_surf_mol_x[mem, side, t, xL, "SO4_2-"])
            iap_mem = value(ed.conc_membrane_mol[mem, side, t, xL, "Ca_2+"]) * value(
                ed.conc_membrane_mol[mem, side, t, xL, "SO4_2-"]
            )
            assert iap_mem == pytest.approx(iap_sol, rel=1e-6)
        # Donnan transport numbers sum to one at every node
        for x in ed.length_domain:
            assert sum(
                value(ed.membrane_trans_number_x[mem, t, x, j]) for j in ions
            ) == pytest.approx(1, rel=1e-8)

    # Diluate-side film (default ion_specific_surfaces="all"): the divalent counter-ion
    # the membrane prefers is depleted at the diluate face and its supply through the
    # diffusion layer caps its transport number
    for mem, j in [("cem", "Ca_2+"), ("aem", "SO4_2-")]:
        c_bulk = value(unit.diluate.properties[t, xL].conc_mol_phase_comp["Liq", j])
        c_face = value(unit.conc_mem_surf_mol_x[mem, DIL_SIDE[mem], t, xL, j])
        assert 0 < c_face < 0.3 * c_bulk
    assert value(ed.membrane_trans_number_x["cem", t, x0, "Ca_2+"]) == pytest.approx(
        0.1028, rel=1e-2
    )
    assert value(ed.membrane_trans_number_x["aem", t, x0, "SO4_2-"]) == pytest.approx(
        0.2923, rel=1e-2
    )

    # area and productivity metrics
    W, L, N = (
        value(v) for v in (unit.cell_width, unit.cell_length, unit.cell_pair_num)
    )
    assert value(ed.cell_pair_area) == pytest.approx(W * L * N)
    assert value(ed.membrane_area) == pytest.approx(2 * W * L * N)
    q_prod = value(unit.diluate.properties[t, xL].flow_vol_phase["Liq"])  # m3/s
    assert value(ed.productivity) == pytest.approx(
        q_prod * 1e3 * 3600 / (2 * W * L * N), rel=1e-8
    )
    # salt flux is at most the current-equivalent flux (current efficiency <= 1)
    xs = list(ed.length_domain)
    i_avg = sum(  # trapezoidal average of the local current density, A/m2
        0.5
        * (value(unit.current_density_x[t, a]) + value(unit.current_density_x[t, b]))
        * (b - a)
        for a, b in zip(xs[:-1], xs[1:])
    ) / (xs[-1] - xs[0])
    max_flux = i_avg / 96485.33212 * 3600  # eq/(m2 h)
    assert 0.5 * max_flux < value(ed.salt_removal_flux) < max_flux
    assert value(ed.product_salinity) == pytest.approx(5.9557, rel=1e-3)

    # post-solve scaling profile: the outlet node reproduces the in-model value, the
    # model state is restored, and polarization raises the surface above the bulk
    outlet = {k: value(v) for k, v in ed.scaling_tendency.items()}
    prof = ed.calculate_scaling_profile()
    assert prof["position"] == list(ed.length_domain)
    for (mem, s), vals in prof["interface"].items():
        assert vals[-1] == pytest.approx(outlet[mem, s], rel=1e-6)
        assert prof["outlet"][mem, s] == pytest.approx(outlet[mem, s], rel=1e-9)
        assert prof["maximum"][mem, s][0] == pytest.approx(max(vals))
        assert min(vals) <= prof["inlet_outlet_average"][mem, s] <= max(vals)
        assert vals[0] > prof["bulk"][s][0]
    assert value(ed.scaling_tendency["cem", "Calcite"]) == pytest.approx(
        0.3678, rel=1e-2
    )
    assert value(ed.scaling_tendency["cem", "Gypsum"]) == pytest.approx(
        0.2872, rel=1e-2
    )
    assert value(ed.scaling_tendency["aem", "Calcite"]) == pytest.approx(
        0.3348, rel=1e-2
    )
    assert value(ed.scaling_tendency["aem", "Gypsum"]) == pytest.approx(
        0.2843, rel=1e-2
    )

    # Higher voltage: Ca2+ keeps being removed, and its transport number falls as it is
    # depleted (with fixed transport numbers this case runs out of Ca2+ and is
    # infeasible)
    ca_dil_6V = value(
        unit.diluate.properties[t, xL].conc_mol_phase_comp["Liq", "Ca_2+"]
    )
    t_ca_6V = value(ed.membrane_trans_number_x["cem", t, xL, "Ca_2+"])
    ed.unit.voltage_applied.fix(10)
    results = get_cyipopt_watertap_solver().solve(m)
    assert_optimal_termination(results)
    ca_dil_10V = value(
        unit.diluate.properties[t, xL].conc_mol_phase_comp["Liq", "Ca_2+"]
    )
    assert ca_dil_10V < 0.8 * ca_dil_6V
    t_ca_10V = value(ed.membrane_trans_number_x["cem", t, xL, "Ca_2+"])
    assert t_ca_10V < t_ca_6V
    assert t_ca_10V == pytest.approx(0.0453, rel=1e-2)
    assert value(ed.product_salinity) == pytest.approx(3.5565, rel=1e-3)
