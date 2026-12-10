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
    units as pyunits,
    value,
)
from idaes.core import FlowsheetBlock
from idaes.core.util.exceptions import ConfigurationError, InitializationError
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
    ION_PROPERTIES,
    MEM_SIGN,
    DLThicknessMethod,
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


def build_case_ed(
    water="ed_test", reconcile_using_reaktoro=False, pE=None, **feed_options
):
    mcas_props, feed_specs = get_source_water_data(f"{water}.yaml")
    feed_specs.update(feed_options)
    # bulk diffusivity and mobility, which the stack needs, from ION_PROPERTIES for
    # ions the water file does not give them for (e.g. EMWD)
    for j in mcas_props["solute_list"]:
        if j in ION_PROPERTIES:
            props = ION_PROPERTIES[j]
            mcas_props["diffusivity_data"].setdefault(
                ("Liq", j), props["diffusion_coefficient"] * 1e-9
            )
            mcas_props["elec_mobility_data"].setdefault(
                ("Liq", j), props["electrical_mobility"] * 1e-8
            )
    m = ConcreteModel()
    m.fs = FlowsheetBlock()

    mcas_props["activity_coefficient_model"] = ActivityCoefficientModel.ideal
    mcas_props["density_calculation"] = DensityCalculation.constant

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


def build_and_solve(voltage=6, water="ed_test", feed_options=None, **unit_kwargs):
    # expected values in these tests were validated with WaterTAP's InitialValue
    # limiting current (500 A/m2 at the inlet); the unit default is Empirical
    unit_kwargs.setdefault(
        "ed_options_dict",
        {"limiting_current_density_method": LimitingCurrentDensityMethod.InitialValue},
    )
    track_pE = unit_kwargs.get("track_pE", False)
    m = build_case_ed(
        water,
        reconcile_using_reaktoro=True,
        pE=4 if track_pE else None,
        **(feed_options or {}),
    )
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
    m.fs.ed.unit.voltage_applied.fix(voltage)
    iscale.calculate_scaling_factors(m)
    m.fs.feed.initialize()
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
    assert cfg.dl_thickness_method is DLThicknessMethod.sherwood
    assert cfg.interface_concentration_model is InterfaceConcentrationModel.ion_specific
    assert cfg.interface_charge_balance is InterfaceChargeBalance.strict
    assert cfg.ion_specific_surfaces == surfaces
    assert cfg.membrane_transport_numbers == t_numbers
    assert cfg.membrane_diffusion_basis == basis
    assert cfg.ref_cation == "Na_+"
    assert cfg.ref_anion == "Cl_-"
    assert (m.fs.ed.find_component("fixed_charge_concentration") is not None) == (
        charge_model == MembraneChargeModel.donnan
    )
    m.fs.ed.set_fixed_operation()
    for (mem, j), v in m.fs.ed.unit.ion_trans_number_membrane.items():
        assert v.fixed
        assert m.fs.ed.unit.solute_diffusivity_membrane[mem, j].fixed
        if not m.fs.ed._is_counter_ion(mem, j):
            assert value(v) == 0
    # fixed values must sit inside the variable bounds (neutral solutes are fixed at 0)
    for dvar in m.fs.ed.unit.solute_diffusivity_membrane.values():
        assert dvar.fixed
        assert dvar.lb is None or value(dvar) >= dvar.lb

    # Sherwood film thickness (default): fixed, adjustable correlation coefficients;
    # i_lim follows from the film, so the Empirical coefficients are not built.
    # WaterTAP's equations stay active until initialization swaps them out.
    ed, unit = m.fs.ed, m.fs.ed.unit
    assert ed.sherwood_coeff.fixed
    assert value(ed.sherwood_coeff) == 0.29
    assert ed.sherwood_re_exponent.fixed
    assert value(ed.sherwood_re_exponent) == 0.5
    assert unit.find_component("limiting_current_coeff") is None
    assert not any(c.active for c in ed.eq_dl_thickness_sherwood.values())
    assert not any(c.active for c in ed.eq_current_dens_lim_x_sherwood.values())
    assert all(c.active for c in unit.eq_current_dens_lim_x.values())


@pytest.mark.core
@pytest.mark.unit
def test_ed_config_enum_names():

    m = build_case_ed()
    m.fs.ed = MultiCompEDUnit(
        default_property_package=m.fs.properties,
        add_reaktoro_chemistry=False,
        membrane_charge_model="none",
        ion_specific_surfaces="all",
        dl_thickness_method="watertap",
        interface_concentration_model="uniform",
        interface_charge_balance="match_bulk",
    )
    cfg = m.fs.ed.config
    assert cfg.membrane_charge_model is MembraneChargeModel.none
    assert cfg.ion_specific_surfaces is IonSpecificSurfaces.all
    assert cfg.dl_thickness_method is DLThicknessMethod.watertap
    assert cfg.interface_concentration_model is InterfaceConcentrationModel.uniform
    assert cfg.interface_charge_balance is InterfaceChargeBalance.match_bulk
    assert cfg.membrane_transport_numbers is MembraneTransportNumbers.fixed
    assert cfg.membrane_diffusion_basis is MembraneDiffusionBasis.solution
    assert cfg.membrane_charge_model == "none"
    assert cfg.ion_specific_surfaces == "all"

    # WaterTAP film thickness: the default Empirical limiting current uses
    # adjustable (fixed) coefficients
    unit = m.fs.ed.unit
    assert m.fs.ed.find_component("eq_dl_thickness_sherwood") is None
    assert (
        unit.config.limiting_current_density_method
        == LimitingCurrentDensityMethod.Empirical
    )
    assert not any(c.active for c in unit.eq_current_dens_lim_x.values())
    assert all(c.active for c in unit.eq_current_dens_lim_x_adjustable.values())
    m.fs.ed.set_fixed_operation()
    assert unit.limiting_current_coeff.fixed
    assert value(unit.limiting_current_coeff) == 25
    assert unit.limiting_current_velocity_exponent.fixed
    assert value(unit.limiting_current_velocity_exponent) == 0.5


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
        {"ref_cation": "Cl_-"},
        {"ref_anion": "Na_+"},
        {"ref_cation": "Xx_+"},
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
@pytest.mark.unit
def test_ed_mobility_check():
    # ed_test.yaml mobilities follow |z| F D / RT within the spread of the data
    m = build_case_ed()
    m.fs.ed = MultiCompEDUnit(
        default_property_package=m.fs.properties, add_reaktoro_chemistry=False
    )
    dev = m.fs.ed.check_mobility_data()
    assert set(dev) == set(m.fs.properties.ion_set)
    assert max(abs(d) for d in dev.values()) < 0.1
    # divalent mobilities given as F D / RT (half the Einstein value) are flagged
    for j in ("Ca_2+", "Mg_2+", "SO4_2-"):
        m.fs.properties.config.elec_mobility_data["Liq", j] /= 2
    dev = m.fs.ed.check_mobility_data()
    for j in ("Ca_2+", "Mg_2+", "SO4_2-"):
        assert dev[j] == pytest.approx(-0.5, abs=0.05)


@pytest.mark.core
@pytest.mark.unit
def test_ed_charge_balance_check():
    m = build_case_ed()
    m.fs.ed = MultiCompEDUnit(
        default_property_package=m.fs.properties, add_reaktoro_chemistry=False
    )
    ed = m.fs.ed
    props = ed.unit.diluate.properties[0, ed.length_domain.first()]
    conc = {"Na_+": 10, "Cl_-": 10, "Ca_2+": 1, "SO4_2-": 1}
    for j in ed.unit.ion_set:
        props.conc_mol_phase_comp["Liq", j].set_value(conc.get(j, 0))
    assert ed.check_bulk_charge_balance() == pytest.approx(0, abs=1e-12)
    # 1 meq/L excess anion in 25 meq/L: 4% > 1% tolerance
    props.conc_mol_phase_comp["Liq", "Cl_-"].set_value(11)
    with pytest.raises(InitializationError, match="charge imbalance"):
        ed.check_bulk_charge_balance()


@pytest.mark.core
@pytest.mark.unit
def test_ed_scaling_nodes_config():
    # scaling at the inlet and outlet: one Reaktoro block per membrane and node;
    # the outlet names refer to the node-indexed components
    m = build_case_ed()
    m.fs.ed = MultiCompEDUnit(
        default_property_package=m.fs.properties, scaling_nodes="inlet_outlet"
    )
    ed = m.fs.ed
    x0, xL = ed.length_domain.first(), ed.length_domain.last()
    assert list(ed.scaling_node_set) == [x0, xL]
    assert len(ed.scaling_blocks_x) == 4
    assert ed.scaling_blocks["cem"] is ed.scaling_blocks_x["cem", xL]
    assert (
        ed.scaling_tendency["cem", "Calcite"]
        is ed.scaling_tendency_x["cem", xL, "Calcite"]
    )
    assert (
        ed.interface_flow_mol_phase_comp["cem", "Liq", "Ca_2+"]
        is ed.interface_flow_mol_phase_comp_x["cem", xL, "Liq", "Ca_2+"]
    )

    # default: outlet only
    m = build_case_ed()
    m.fs.ed = MultiCompEDUnit(default_property_package=m.fs.properties)
    assert list(m.fs.ed.scaling_node_set) == [m.fs.ed.length_domain.last()]

    # positions move to the nearest node; the outlet is always included
    m = build_case_ed()
    m.fs.ed = MultiCompEDUnit(
        default_property_package=m.fs.properties, scaling_nodes=[0.0, 0.52]
    )
    xs = list(m.fs.ed.length_domain)
    x_mid = min(xs, key=lambda x: abs(x - (xs[0] + 0.52 * (xs[-1] - xs[0]))))
    assert list(m.fs.ed.scaling_node_set) == [xs[0], x_mid, xs[-1]]
    assert x_mid == pytest.approx(0.5)
    for bad in ([1.5], "middle"):
        m = build_case_ed()
        with pytest.raises(ConfigurationError):
            m.fs.ed = MultiCompEDUnit(
                default_property_package=m.fs.properties, scaling_nodes=bad
            )


@pytest.mark.core
@pytest.mark.component
def test_ed_interface_scaling():
    # fixed transport numbers cannot follow Ca2+ depletion: with the literature
    # membrane diffusivities (low divalent back-diffusion) the diluate runs out of
    # Ca2+ above ~5.5 V, so this case runs at 5 V
    m = build_and_solve(voltage=5, membrane_charge_model=MembraneChargeModel.none)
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

    # Sherwood film thickness: one value per channel on both of its faces, d_h / Sh,
    # and the two films of a channel fit inside it
    h = value(unit.channel_height)
    for x in ed.length_domain:
        for ch, side in [("diluate", DIL_SIDE), ("concentrate", CONC_SIDE)]:
            d = {
                mem: value(unit.dl_thickness_x[mem, side[mem], t, x])
                for mem in unit.membrane_set
            }
            assert d["cem"] == pytest.approx(d["aem"], rel=1e-8)
            assert d["cem"] == pytest.approx(
                value(ed.hydraulic_diameter / ed.channel_sherwood[ch, t, x]),
                rel=1e-6,
            )
            assert 2 * d["cem"] < h
    assert ed.check_dl_thickness() < 1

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
        0.4086, rel=1e-2
    )
    assert value(ed.scaling_tendency["cem", "Gypsum"]) == pytest.approx(
        0.2944, rel=1e-2
    )
    assert value(ed.scaling_tendency["aem", "Calcite"]) == pytest.approx(
        0.3887, rel=1e-2
    )
    assert value(ed.scaling_tendency["aem", "Gypsum"]) == pytest.approx(
        0.2818, rel=1e-2
    )


def build_no_splitter(m_ref, voltage, conc_scale=1.0, conc_pH=None):
    """
    add_splitter=False unit fed with the channel inlet states of the solved
    splitter model ``m_ref``; the concentrate inlet solutes can be scaled by
    ``conc_scale`` and given its own pH
    """
    m = build_case_ed()  # property package only; the feed is not connected
    m.fs.ed = MultiCompEDUnit(
        default_property_package=m.fs.properties,
        add_splitter=False,
        ed_options_dict={
            "limiting_current_density_method": LimitingCurrentDensityMethod.InitialValue
        },
    )
    assert m.fs.ed.find_component("splitter") is None
    assert m.fs.ed.find_component("inlet") is None
    for ion, sf in [("H2O", 1e1), ("Na_+", 5e1), ("Cl_-", 5e1)]:
        m.fs.properties.set_default_scaling(
            "flow_mol_phase_comp", sf, index=("Liq", ion)
        )
    m.fs.ed.fix_and_scale()
    m.fs.ed.unit.voltage_applied.fix(voltage)
    pH = value(m_ref.fs.ed.splitter.splitter.pH)
    for cv in ["diluate", "concentrate"]:
        src = getattr(m_ref.fs.ed.unit, f"inlet_{cv}")
        dst = getattr(m.fs.ed.unit, f"inlet_{cv}")
        for name, var in dst.vars.items():
            for idx, vd in var.items():
                val = value(src.vars[name][idx])
                if cv == "concentrate" and name == "flow_mol_phase_comp":
                    val *= conc_scale if idx[-1] != "H2O" else 1.0
                vd.fix(val)
        m.fs.ed.inlet_pH[cv].fix(conc_pH if (cv == "concentrate" and conc_pH) else pH)
    iscale.calculate_scaling_factors(m)
    assert degrees_of_freedom(m.fs.ed) == 0
    m.fs.ed.initialize()
    assert_optimal_termination(get_cyipopt_watertap_solver().solve(m.fs.ed))
    return m


@pytest.mark.core
@pytest.mark.component
def test_ed_no_splitter():
    # independent inlets fed the splitter's outlet states reproduce the splitter case
    m_ref = build_and_solve(voltage=5)
    m = build_no_splitter(m_ref, voltage=5)
    a, b = m_ref.fs.ed, m.fs.ed
    t, xL = 0, a.length_domain.last()
    assert value(b.product_salinity) == pytest.approx(
        value(a.product_salinity), rel=1e-4
    )
    assert value(b.disposal_salinity) == pytest.approx(
        value(a.disposal_salinity), rel=1e-4
    )
    assert value(b.unit.current_density_x[t, xL]) == pytest.approx(
        value(a.unit.current_density_x[t, xL]), rel=1e-4
    )
    for k, var in a.scaling_tendency.items():
        assert value(b.scaling_tendency[k]) == pytest.approx(value(var), rel=1e-4)
    for cv in ["diluate", "concentrate"]:
        assert value(b.unit.find_component(cv).pH) == pytest.approx(7.2, abs=1e-6)

    # a more concentrated concentrate inlet with its own pH (e.g. recirculated brine)
    m2 = build_no_splitter(m_ref, voltage=5, conc_scale=2.0, conc_pH=7.6)
    c = m2.fs.ed
    assert value(c.unit.concentrate.pH) == pytest.approx(7.6, abs=1e-6)
    assert value(c.unit.diluate.pH) == pytest.approx(7.2, abs=1e-6)
    # the larger concentration ratio across the membranes raises the membrane
    # (Donnan) potential, which opposes the applied voltage: less current
    for mem in ["cem", "aem"]:
        assert value(c.unit.potential_nonohm_membrane_x[mem, t, xL]) > value(
            a.unit.potential_nonohm_membrane_x[mem, t, xL]
        )
    assert value(c.unit.current_density_x[t, xL]) < value(
        a.unit.current_density_x[t, xL]
    )
    assert value(c.disposal_salinity) > value(a.disposal_salinity)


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
        0.3174, rel=1e-2
    )
    assert value(ed.scaling_tendency["cem", "Gypsum"]) == pytest.approx(
        0.2856, rel=1e-2
    )
    state = ed.get_model_state_dict()["ED operation"]
    assert value(state["Concentrate (brine) pE"]) == pytest.approx(4, abs=1e-8)


@pytest.mark.core
@pytest.mark.component
def test_ed_hardness():
    m = build_and_solve(add_hardness=True)
    ed = m.fs.ed
    ions = m.fs.properties.ion_set
    expected = [c for c, j in [("Ca", "Ca_2+"), ("Mg", "Mg_2+")] if j in ions]
    assert ed.hardness_components == expected + ["Total"]
    t, xL = ed._t0, ed._x_out
    feed = ed.unit.diluate.properties[t, ed.length_domain.first()]
    for stream, cv in [("product", ed.unit.diluate), ("disposal", ed.unit.concentrate)]:
        props = cv.properties[t, xL]
        for c in expected:
            j = "Ca_2+" if c == "Ca" else "Mg_2+"
            # mol/m3 * 100.09 g/mol = mg/L as CaCO3
            assert value(ed.hardness[stream, c]) == pytest.approx(
                value(props.conc_mol_phase_comp["Liq", j]) * 100.09, rel=1e-6
            )
        assert value(ed.hardness[stream, "Total"]) == pytest.approx(
            sum(value(ed.hardness[stream, c]) for c in expected), rel=1e-6
        )
    feed_total = sum(
        value(feed.conc_mol_phase_comp["Liq", j]) * 100.09
        for j in ["Ca_2+", "Mg_2+"]
        if j in ions
    )
    assert value(ed.hardness["product", "Total"]) < feed_total
    assert value(ed.hardness["disposal", "Total"]) > feed_total
    state = ed.get_model_state_dict()["ED operation"]
    assert "Product Total hardness (mg/L as CaCO3)" in state
    assert "Disposal Total hardness (mg/L as CaCO3)" in state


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
        assert 0 < c_face < 0.5 * c_bulk
    assert value(ed.membrane_trans_number_x["cem", t, x0, "Ca_2+"]) == pytest.approx(
        0.0992, rel=1e-2
    )
    assert value(ed.membrane_trans_number_x["aem", t, x0, "SO4_2-"]) == pytest.approx(
        0.3950, rel=1e-2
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
    assert value(ed.product_salinity) == pytest.approx(6.971, rel=1e-3)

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
        0.3174, rel=1e-2
    )
    assert value(ed.scaling_tendency["cem", "Gypsum"]) == pytest.approx(
        0.2856, rel=1e-2
    )
    assert value(ed.scaling_tendency["aem", "Calcite"]) == pytest.approx(
        0.3094, rel=1e-2
    )
    assert value(ed.scaling_tendency["aem", "Gypsum"]) == pytest.approx(
        0.2769, rel=1e-2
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
    assert t_ca_10V == pytest.approx(0.04982, rel=1e-2)
    assert value(ed.product_salinity) == pytest.approx(4.570, rel=1e-3)


# Ion-selective membranes (membrane_selectivity / fit_membrane_selectivity)
LI_MG_FEED = {"Li_+": 10.0, "Mg_2+": 10.0, "Cl_-": 30.0}  # mol/m3
LI_MG_FLOW = 0.08726346  # L/s
# P_Li/Mg = 4.6 implied by Yang et al., Membranes 11 (2021) 351, section 3.4
# (Neosepta CIMS: P_K/Mg 5.36, quoted from the authors' earlier work, and P_K/Li 1.16;
# ED at 5 mA/cm2 in 0.05 M equimolar binary chloride mixtures, read here as 0.05 M of
# each salt), fitted at that reference solution
LI_MG_P = 4.6
LI_MG_REF = {"Li_+": 50.0, "Mg_2+": 50.0, "Cl_-": 150.0}


def build_li_mg_ed(membrane_selectivity=None, voltage=2.0):
    """Li/Mg chloride feed (no Reaktoro) with a Donnan ED unit"""
    ions = list(LI_MG_FEED)
    m = ConcreteModel()
    m.fs = FlowsheetBlock()
    m.fs.properties = MCASParameterBlock(
        solute_list=ions,
        mw_data={
            "H2O": 18e-3,
            **{j: ION_PROPERTIES[j]["molar_mass"] * 1e-3 for j in ions},
        },
        diffusivity_data={
            ("Liq", j): ION_PROPERTIES[j]["diffusion_coefficient"] * 1e-9 for j in ions
        },
        elec_mobility_data={
            ("Liq", j): ION_PROPERTIES[j]["electrical_mobility"] * 1e-8 for j in ions
        },
        charge={j: ION_PROPERTIES[j]["charge"] for j in ions},
        activity_coefficient_model=ActivityCoefficientModel.ideal,
        density_calculation=DensityCalculation.constant,
    )
    m.fs.feed = MultiCompFeed(
        default_property_package=m.fs.properties,
        ion_concentrations={
            j: LI_MG_FEED[j] * ION_PROPERTIES[j]["molar_mass"] * pyunits.mg / pyunits.L
            for j in ions
        },
        pH=7,
        temperature=298.15,
        volumetric_flowrate=LI_MG_FLOW * pyunits.L / pyunits.s,
    )
    m.fs.feed.fix_and_scale()
    m.fs.ed = MultiCompEDUnit(
        default_property_package=m.fs.properties,
        add_reaktoro_chemistry=False,
        membrane_selectivity=membrane_selectivity,
        ed_options_dict={
            "limiting_current_density_method": LimitingCurrentDensityMethod.InitialValue
        },
    )
    m.fs.feed.outlet.connect_to(m.fs.ed.inlet)
    TransformationFactory("network.expand_arcs").apply_to(m)
    q = LI_MG_FLOW * 1e-3  # m3/s
    m.fs.properties.set_default_scaling(
        "flow_mol_phase_comp", 1 / (q * 55.5e3), index=("Liq", "H2O")
    )
    for j in ions:
        m.fs.properties.set_default_scaling(
            "flow_mol_phase_comp", 1 / (q * LI_MG_FEED[j]), index=("Liq", j)
        )
    m.fs.ed.fix_and_scale()
    m.fs.ed.unit.voltage_applied.fix(voltage)
    iscale.calculate_scaling_factors(m)
    m.fs.feed.initialize()
    return m


def solve_li_mg(m):
    assert degrees_of_freedom(m) == 0
    m.fs.ed.initialize()
    results = get_cyipopt_watertap_solver().solve(m)
    assert_optimal_termination(results)
    ed, unit = m.fs.ed, m.fs.ed.unit
    t, x0, xL = 0, ed.length_domain.first(), ed.length_domain.last()

    def c(props, j):
        return value(props.conc_mol_phase_comp["Liq", j])

    d0, dL = unit.diluate.properties[t, x0], unit.diluate.properties[t, xL]
    cL = unit.concentrate.properties[t, xL]
    tn = {j: value(ed.membrane_trans_number_x["cem", t, x0, j]) for j in LI_MG_FEED}
    return {
        # permselectivity from the solved inlet CEM transport numbers (Donnan)
        "P_inlet": (tn["Li_+"] / c(d0, "Li_+")) / (tn["Mg_2+"] / (2 * c(d0, "Mg_2+"))),
        "Li_removal": 1 - c(dL, "Li_+") / c(d0, "Li_+"),
        "Mg_removal": 1 - c(dL, "Mg_2+") / c(d0, "Mg_2+"),
        "conc_Li_Mg": c(cL, "Li_+") / c(cL, "Mg_2+"),
    }


@pytest.mark.core
@pytest.mark.unit
def test_ed_selectivity_config():
    m = build_case_ed()
    m.fs.ed = MultiCompEDUnit(
        default_property_package=m.fs.properties,
        add_reaktoro_chemistry=False,
        membrane_selectivity={"cem": {"Ca_2+": 0.5}, ("aem", "HCO3_-"): 2},
    )
    ed = m.fs.ed
    assert ed.config.membrane_selectivity == {
        ("cem", "Ca_2+"): 0.5,
        ("aem", "HCO3_-"): 2.0,
    }
    K = ed.membrane_selectivity_coefficient
    assert all(v.fixed for v in K.values())
    assert value(K["cem", "Ca_2+"]) == 0.5
    assert value(K["aem", "HCO3_-"]) == 2
    assert value(K["cem", "Na_+"]) == 1
    assert ed.selectivity_coefficient("cem", "Ca_2+") == 0.5

    for bad in ({"xem": {"Na_+": 2}}, {"cem": {"Na_+": 0}}, {"cem": {"Na_+": -1}}):
        with pytest.raises(ValueError):
            m.fs.ed_bad = MultiCompEDUnit(
                default_property_package=m.fs.properties,
                add_reaktoro_chemistry=False,
                membrane_selectivity=bad,
            )
    for charge_model in MembraneChargeModel:
        with pytest.raises(ConfigurationError, match="Li_"):
            m.fs.ed_bad = MultiCompEDUnit(
                default_property_package=m.fs.properties,
                add_reaktoro_chemistry=False,
                membrane_charge_model=charge_model,
                membrane_selectivity={"cem": {"Li_+": 2}},
            )


@pytest.mark.core
@pytest.mark.unit
def test_ed_selectivity_fixed_transport_numbers():
    # with fixed transport numbers K_j multiplies selectivity_ref of ion j
    t = {}
    for k in (1, 3):
        m = build_case_ed()
        m.fs.ed = MultiCompEDUnit(
            default_property_package=m.fs.properties,
            add_reaktoro_chemistry=False,
            membrane_charge_model=MembraneChargeModel.none,
            membrane_selectivity={"cem": {"Ca_2+": k}},
        )
        assert m.fs.ed.find_component("membrane_selectivity_coefficient") is None
        assert m.fs.ed.selectivity_coefficient("cem", "Ca_2+") == k
        conc = {j: 10.0 for j in m.fs.ed.unit.ion_set}  # mg/L
        res = m.fs.ed.calculate_membrane_transport_numbers(conc)
        t[k] = res
    ratio = lambda r: r["cem"]["Ca_2+"] / r["cem"]["Na_+"]
    assert ratio(t[3]) == pytest.approx(3 * ratio(t[1]), rel=1e-3)
    assert t[3]["aem"] == t[1]["aem"]


@pytest.mark.core
@pytest.mark.unit
def test_ed_reference_ions():
    # the selectivities are relative, so the reference counter-ion only changes
    # rounding of the fixed transport numbers, not their values
    t = {}
    for ref_cation, ref_anion in (("Na_+", "Cl_-"), ("Ca_2+", "SO4_2-")):
        m = build_case_ed()
        m.fs.ed = MultiCompEDUnit(
            default_property_package=m.fs.properties,
            add_reaktoro_chemistry=False,
            membrane_charge_model=MembraneChargeModel.none,
            ref_cation=ref_cation,
            ref_anion=ref_anion,
        )
        assert m.fs.ed.config.ref_cation == ref_cation
        assert m.fs.ed.config.ref_anion == ref_anion
        conc = {j: 10.0 for j in m.fs.ed.unit.ion_set}  # mg/L
        t[ref_cation] = m.fs.ed.calculate_membrane_transport_numbers(conc)
    for mem in ("cem", "aem"):
        for j, v in t["Na_+"][mem].items():
            assert t["Ca_2+"][mem][j] == pytest.approx(v, abs=2e-4)


@pytest.mark.core
@pytest.mark.component
def test_ed_li_mg_selectivity():
    # standard CEM (K = 1): Mg2+ is preferred by the Donnan partition
    m = build_li_mg_ed()
    std = solve_li_mg(m)
    assert std["P_inlet"] == pytest.approx(0.3391, rel=1e-2)
    assert std["Mg_removal"] > std["Li_removal"]
    assert std["conc_Li_Mg"] < 1

    # Li-selective CEM: fit K_Mg so that P_Li/Mg = 4.6 at the reference solution
    m = build_li_mg_ed()
    ed = m.fs.ed
    assert ed.membrane_permselectivity(
        "cem", "Li_+", "Mg_2+", LI_MG_REF
    ) == pytest.approx(0.717, rel=1e-2)
    k_mg = ed.fit_membrane_selectivity(
        "cem", "Mg_2+", "Li_+", P=1 / LI_MG_P, conc_mol_m3=LI_MG_REF
    )
    assert k_mg == pytest.approx(0.0336, rel=1e-2)
    assert ed.membrane_selectivity_coefficient["cem", "Mg_2+"].fixed
    assert ed.membrane_permselectivity(
        "cem", "Li_+", "Mg_2+", LI_MG_REF
    ) == pytest.approx(LI_MG_P, rel=1e-6)
    sel = solve_li_mg(m)
    # the Donnan selectivity depends on concentration: at the dilute feed P_Li/Mg is
    # lower than the 4.6 fitted at the reference solution
    assert 1 < sel["P_inlet"] < LI_MG_P
    assert sel["P_inlet"] == pytest.approx(1.634, rel=1e-2)
    assert sel["Li_removal"] > sel["Mg_removal"]
    assert sel["Li_removal"] == pytest.approx(0.2236, rel=1e-2)
    assert sel["Mg_removal"] == pytest.approx(0.1432, rel=1e-2)
    # Li is enriched relative to Mg in the concentrate (feed Li/Mg = 1)
    assert sel["conc_Li_Mg"] > 1 > std["conc_Li_Mg"]

    # the membrane_selectivity option gives the same model
    m = build_li_mg_ed(membrane_selectivity={"cem": {"Mg_2+": k_mg}})
    cfg = solve_li_mg(m)
    for key, v in sel.items():
        assert cfg[key] == pytest.approx(v, rel=1e-5)
