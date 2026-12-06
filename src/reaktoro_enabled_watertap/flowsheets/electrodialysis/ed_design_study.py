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
"""
Electrodialysis design study: feed -> ED stack -> product (diluate) + brine (concentrate).

Example flowsheet for ``MultiCompEDUnit`` (Donnan membrane charge by default) that

* builds and initializes a single ED stack at a low voltage,
* moves the stack design (cell pairs, flow-path length, width, channel height, flow
  split, feed flow) away from the initialized point by continuation,
* raises the applied voltage until the product reaches a salinity target and then
  pins the target exactly (voltage becomes the free variable),
* optionally evaluates mineral scaling tendency at the membrane interfaces with
  Reaktoro,
* optionally adds WaterTAP costing plus channel pressure drop / pumping energy and
  minimizes LCOW subject to a limiting-current margin (and, with Reaktoro, scaling
  limits).

``SCENARIOS`` lists the one-at-a-time design changes studied relative to the base stack
(the WaterTAP ``electrodialysis_1stack`` geometry: 100 cell pairs, 0.79 m x 0.1 m cells,
0.27 mm channels, 50/50 diluate/concentrate split). ``OPTIMIZATIONS`` lists the LCOW
optimizations. ``main()`` runs both and prints a summary.

Why continuation: WaterTAP's ``Electrodialysis1D.initialize`` is only robust near the
geometry and voltage it was initialized at, and some of its default scaling factors are
off by 1e3-1e4 at high current density. Every step here therefore re-solves from the
last converged point, halves the step on failure, and resets scaling factors with
``rescale_unit_variables`` after each success.
"""

import copy
import json
import math
import os

from pyomo.environ import (
    Constraint,
    Expression,
    Objective,
    TransformationFactory,
    Var,
    check_optimal_termination,
    value,
    units as pyunits,
)
from idaes.core import UnitModelCostingBlock
from idaes.core.util.model_statistics import degrees_of_freedom
import idaes.core.util.scaling as iscale
from watertap.core.solvers import get_solver
from watertap.costing import WaterTAPCosting
from watertap.unit_models.electrodialysis_1D import LimitingCurrentDensityMethod
from reaktoro_pse.core.util_classes.cyipopt_solver import get_cyipopt_watertap_solver

from reaktoro_enabled_watertap.unit_models.multi_comp_ed_unit import (
    CONC_SIDE,
    MultiCompEDUnit,
    MembraneChargeModel,
    MembraneTransportNumbers,
    MembraneDiffusionBasis,
    IonSpecificSurfaces,
    ConcentrateDLThicknessMethod,
)
from reaktoro_enabled_watertap.unit_models.multi_comp_feed_unit import MultiCompFeed
from reaktoro_enabled_watertap.unit_models.multi_comp_product_unit import (
    MultiCompProduct,
)
from reaktoro_enabled_watertap.water_sources.source_water_importer import (
    get_source_water_data,
)
from watertap.property_models.multicomp_aq_sol_prop_pack import (
    MCASParameterBlock,
    ActivityCoefficientModel,
    DensityCalculation,
)
from pyomo.environ import ConcreteModel
from idaes.core import FlowsheetBlock
import idaes.logger as idaeslog

_log = idaeslog.getLogger(__name__)

FARADAY = 96485.33212  # C/mol

LIMITING_CURRENT_METHODS = {
    "initial": LimitingCurrentDensityMethod.InitialValue,
    "empirical": LimitingCurrentDensityMethod.Empirical,
    "theoretical": LimitingCurrentDensityMethod.Theoretical,
}

# Unit options used throughout the study (these are also the MultiCompEDUnit defaults;
# listed so the study does not change if the defaults do).
DEFAULT_UNIT_OPTIONS = {
    "membrane_charge_model": MembraneChargeModel.donnan,
    "membrane_transport_numbers": MembraneTransportNumbers.donnan,
    "membrane_diffusion_basis": MembraneDiffusionBasis.membrane_coion,
    "ion_specific_surfaces": IonSpecificSurfaces.all,
    "concentrate_dl_thickness": ConcentrateDLThicknessMethod.hydrodynamic,
}

# One-at-a-time changes from the base stack. "design" keys: N (cell pairs), L (cell
# length, m), w (cell width, m), h (channel height, m), split (fraction of feed to the
# diluate), flow (feed flow multiplier); applied in order by continuation. "fixed":
# {component name on m.fs.ed: value} fixed before initialization.
SCENARIOS = {
    "base": {},
    "base_initial_ilim": {"limiting_current": "initial"},
    "base_theoretical_ilim": {"limiting_current": "theoretical"},
    "L_2x": {"design": {"L": 1.58}},
    "L_3x": {"design": {"L": 2.37}},
    "N_200": {"design": {"N": 200}},
    "N_300": {"design": {"N": 300}},
    "flow_0.5x": {"design": {"flow": 0.5}},
    "L_2x_N_50": {"design": {"L": 1.58, "N": 50}},
    "split_0.7": {"design": {"split": 0.7}},
    "split_0.85": {"design": {"split": 0.85}},
    "fixed_charge_3M": {"fixed": {"fixed_charge_concentration": 3000}},  # mol/m3
}

# LCOW optimizations: flow-path length L (fixed), starting cell-pair count, i/i_lim cap.
# "free_split" lets the optimizer choose recovery, limited by scaling tendency <= 1
# (requires Reaktoro).
OPTIMIZATIONS = {
    "opt_L_0.79": {"L": 0.79, "N0": 100},
    "opt_L_1.58": {"L": 1.58, "N0": 50},
    "opt_L_2.37": {"L": 2.37, "N0": 34},
    "opt_L_1.58_free_split": {"L": 1.58, "N0": 50, "free_split": True},
}


# --------------------------------------------------------------------------- #
# build / initialize
# --------------------------------------------------------------------------- #
def build_model(
    water="ed_test",
    limiting_current="empirical",
    finite_elements=20,
    add_reaktoro_chemistry=False,
    voltage=1.0,
    unit_options=None,
    ed_options=None,
    fixed=None,
):
    """Build feed -> ED -> product/brine, fix the base stack design and scale it.

    Args:
        water: source-water yaml in ``water_sources`` (without extension).
        limiting_current: "initial", "empirical" or "theoretical" (see
            ``LIMITING_CURRENT_METHODS``).
        finite_elements: number of finite elements along the flow path.
        add_reaktoro_chemistry: build Reaktoro scaling-tendency blocks.
        voltage: applied stack voltage (V) for initialization. Keep it low (~0.01 V
            per cell pair) and raise it afterwards with ``drive_to_product_salinity``.
        unit_options: extra ``MultiCompEDUnit`` options (merged over
            ``DEFAULT_UNIT_OPTIONS``).
        ed_options: extra WaterTAP ``Electrodialysis1D`` options.
        fixed: {component name on m.fs.ed: value} to fix (every index) after
            ``fix_and_scale``, e.g. {"fixed_charge_concentration": 3000}.
    """
    mcas_props, feed_specs = get_source_water_data(f"{water}.yaml")
    mcas_props["activity_coefficient_model"] = ActivityCoefficientModel.ideal
    mcas_props["density_calculation"] = DensityCalculation.constant

    m = ConcreteModel()
    m.fs = FlowsheetBlock()
    m.fs.properties = MCASParameterBlock(**mcas_props)
    m.fs.feed = MultiCompFeed(
        default_property_package=m.fs.properties,
        reconcile_using_reaktoro=True,
        **feed_specs,
    )

    opts = dict(DEFAULT_UNIT_OPTIONS)
    opts.update(unit_options or {})
    ed_opts = {
        "finite_elements": finite_elements,
        "limiting_current_density_method": LIMITING_CURRENT_METHODS[limiting_current],
    }
    ed_opts.update(ed_options or {})
    m.fs.ed = MultiCompEDUnit(
        default_property_package=m.fs.properties,
        add_reaktoro_chemistry=add_reaktoro_chemistry,
        ed_options_dict=ed_opts,
        **opts,
    )
    m.fs.product = MultiCompProduct(default_property_package=m.fs.properties)
    m.fs.brine = MultiCompProduct(default_property_package=m.fs.properties)
    m.fs.feed.outlet.connect_to(m.fs.ed.inlet)
    m.fs.ed.outlet_diluate.connect_to(m.fs.product.inlet)
    m.fs.ed.outlet_concentrate.connect_to(m.fs.brine.inlet)
    TransformationFactory("network.expand_arcs").apply_to(m)

    for ion, sf in [("H2O", 1e1), ("Na_+", 5e1), ("Cl_-", 5e1)]:
        m.fs.properties.set_default_scaling(
            "flow_mol_phase_comp", sf, index=("Liq", ion)
        )
    m.fs.feed.fix_and_scale()
    m.fs.ed.fix_and_scale()
    unit = m.fs.ed.unit
    unit.voltage_applied.fix(voltage)
    for name, val in (fixed or {}).items():
        m.fs.ed.find_component(name).fix(val)
    if limiting_current == "theoretical":
        # salt diffusivity for the Sherwood-number correlation
        unit.diffus_mass.fix(1.6e-9)
    iscale.calculate_scaling_factors(m)
    return m


def get_study_solver(m):
    """cyipopt (needed by the Reaktoro blocks) when Reaktoro is built, else ipopt"""
    if m.fs.ed.config.add_reaktoro_chemistry:
        return get_cyipopt_watertap_solver()
    return get_solver()


def initialize_model(m, solver=None):
    """Initialize feed, ED and products, then solve the full flowsheet. Returns the solver."""
    solver = solver or get_study_solver(m)
    m.fs.feed.initialize()
    # membrane transport numbers are recomputed from the inlet during ED initialization
    if degrees_of_freedom(m) != 0:
        raise RuntimeError(
            f"Expected 0 degrees of freedom, got {degrees_of_freedom(m)}"
        )
    m.fs.ed.initialize()
    m.fs.product.initialize()
    m.fs.brine.initialize()
    for _ in range(2):
        result = solver.solve(m)
        if not check_optimal_termination(result):
            raise RuntimeError("Initial flowsheet solve failed")
        m.fs.ed.rescale_unit_variables()
    return solver


# --------------------------------------------------------------------------- #
# continuation helpers
# --------------------------------------------------------------------------- #
def _snapshot(m):
    vars_ = list(m.component_data_objects(Var, descend_into=True))
    return vars_, [v.value for v in vars_]


def _restore(snapshot):
    for v, val in zip(*snapshot):
        v.set_value(val, skip_validation=True)


def ramp_parameter(m, solver, set_fn, start, end, n_steps=4, min_fraction=1 / 64):
    """Move a parameter from ``start`` to ``end`` by continuation.

    ``set_fn(value)`` applies the parameter. Steps grow by 1.5x after a successful solve
    and halve after a failure (the last converged point is restored). Returns
    ``(last converged value, reached end)``.
    """
    if end == start:
        return start, True
    sign = 1 if end > start else -1
    current, step = start, (end - start) / n_steps
    min_step = abs(end - start) * min_fraction
    while sign * (end - current) > 1e-12:
        nxt = current + step
        if sign * (end - nxt) < 0:
            nxt = end
        snap = _snapshot(m)
        set_fn(nxt)
        try:
            good = check_optimal_termination(solver.solve(m))
        except Exception as err:  # solver/evaluation errors count as a failed step
            _log.debug(f"continuation step to {nxt} raised {err}")
            good = False
        if good:
            current = nxt
            m.fs.ed.rescale_unit_variables()
            step *= 1.5
        else:
            _restore(snap)
            set_fn(current)
            step /= 2
            if abs(step) < min_step:
                solver.solve(m)
                return current, False
    return current, True


def set_design(m, solver, design):
    """Move the stack from its current design to ``design`` by continuation.

    Keys (applied in the order given): N (cell pairs), L (cell length, m), w (cell
    width, m), h (channel height, m), split (fraction of feed to the diluate), flow
    (feed flow multiplier relative to the current feed flow). Changing N also scales
    the applied voltage to keep the voltage per cell pair constant.
    """
    ed, unit = m.fs.ed, m.fs.ed.unit
    split = ed.splitter.splitter.split_fraction[0, "splitter_outlet_diluate"]
    feed_flow = m.fs.feed.feed.properties[0].flow_vol_phase["Liq"]
    feed_flow0 = value(feed_flow)

    def set_cell_pairs(n):
        v_per_cp = value(unit.voltage_applied[0]) / value(unit.cell_pair_num)
        unit.cell_pair_num.fix(n)
        unit.voltage_applied[0].fix(v_per_cp * n)

    handles = {
        "N": (lambda: value(unit.cell_pair_num), set_cell_pairs),
        "L": (lambda: value(unit.cell_length), unit.cell_length.fix),
        "w": (lambda: value(unit.cell_width), unit.cell_width.fix),
        "h": (lambda: value(unit.channel_height), unit.channel_height.fix),
        "split": (lambda: value(split), split.fix),
        "flow": (lambda: 1.0, lambda f: feed_flow.fix(feed_flow0 * f)),
    }
    for key, target in design.items():
        if key not in handles:
            raise KeyError(f"Unknown design key {key!r}; use one of {list(handles)}")
        get, setter = handles[key]
        reached, ok = ramp_parameter(m, solver, setter, get(), target)
        if not ok:
            raise RuntimeError(
                f"Design continuation for {key} stalled at {reached} (target {target})"
            )


def drive_to_product_salinity(
    m,
    solver,
    target=0.5,
    voltage_step_per_cell_pair=0.02,
    max_voltage_per_cell_pair=1.5,
    max_ilim_ratio=0.95,
):
    """Raise the applied voltage until product salinity <= ``target`` (g/L), then fix the
    product salinity at ``target`` and let the voltage float.

    Stops early if the voltage limit is hit, a step fails, or the current density
    exceeds ``max_ilim_ratio`` times the limiting current anywhere in the stack.

    Returns ``(status, trajectory)`` where status is "reached", "voltage_limit",
    "solver" or "limiting_current", and trajectory lists ``collect_metrics`` at each
    voltage step.
    """
    ed, unit = m.fs.ed, m.fs.ed.unit
    n_cp = value(unit.cell_pair_num)
    trajectory = [collect_metrics(m)]
    status = "voltage_limit"
    while trajectory[-1]["product_salinity_g_L"] > target:
        v0 = value(unit.voltage_applied[0])
        if v0 >= max_voltage_per_cell_pair * n_cp:
            break
        _, ok = ramp_parameter(
            m,
            solver,
            unit.voltage_applied[0].fix,
            v0,
            v0 + voltage_step_per_cell_pair * n_cp,
            n_steps=1,
        )
        if not ok:
            status = "solver"
            break
        trajectory.append(collect_metrics(m))
        if trajectory[-1]["max_i_over_ilim"] > max_ilim_ratio:
            status = "limiting_current"
            break
    if trajectory[-1]["product_salinity_g_L"] <= target:
        snap = _snapshot(m)
        unit.voltage_applied[0].unfix()
        ed.product_salinity.fix(target)
        if check_optimal_termination(solver.solve(m)):
            status = "reached"
        else:
            _restore(snap)
            ed.product_salinity.unfix()
            unit.voltage_applied[0].fix()
    return status, trajectory


# --------------------------------------------------------------------------- #
# results
# --------------------------------------------------------------------------- #
def collect_metrics(m):
    """Stack performance summary (dict of floats)."""
    ed, unit = m.fs.ed, m.fs.ed.unit
    t = 0
    xs = list(ed.length_domain)
    x_out = xs[-1]
    length, width = value(unit.cell_length), value(unit.cell_width)
    n_cp = value(unit.cell_pair_num)
    current = sum(
        0.5
        * (value(unit.current_density_x[t, a]) + value(unit.current_density_x[t, b]))
        * (b - a)
        * length
        * width
        for a, b in zip(xs[:-1], xs[1:])
    )
    ilim_ratio = [
        value(unit.current_density_x[t, x] / unit.current_dens_lim_x[t, x]) for x in xs
    ]

    def charge(j):
        return abs(value(unit.config.property_package.charge_comp[j]))

    def cation_eq(x):
        return sum(
            charge(j)
            * value(unit.diluate.properties[t, x].flow_mol_phase_comp["Liq", j])
            for j in unit.cation_set
        )

    q_feed = value(ed.splitter.splitter.mixed_state[0].flow_vol_phase["Liq"])
    q_prod = value(unit.diluate.properties[t, x_out].flow_vol_phase["Liq"])
    voltage = value(unit.voltage_applied[t])
    power = voltage * current  # W; electrode resistance is fixed at 0
    product = unit.diluate.properties[t, x_out]
    r = {
        "voltage_V": voltage,
        "voltage_per_cell_pair_V": voltage / n_cp,
        "cell_pairs": n_cp,
        "cell_length_m": length,
        "cell_width_m": width,
        "cell_pair_area_m2": n_cp * length * width,  # one membrane type, W*L*N
        "membrane_area_m2": value(ed.membrane_area),  # CEM + AEM, 2*W*L*N
        "productivity_LMH": value(ed.productivity),  # per total membrane area
        "salt_removal_flux_eq_m2_h": value(ed.salt_removal_flux),
        "feed_flow_L_s": q_feed * 1e3,
        "recovery": q_prod / q_feed,
        "diluate_velocity_cm_s": value(unit.velocity_diluate[t, 0]) * 100,
        "current_A": current,
        "current_density_avg_A_m2": current / (length * width),
        "max_i_over_ilim": max(ilim_ratio),
        "current_efficiency": (cation_eq(xs[0]) - cation_eq(x_out))
        * FARADAY
        / (current * n_cp),
        "product_salinity_g_L": value(ed.product_salinity),
        "brine_salinity_g_L": value(ed.disposal_salinity),
        "stack_SEC_kWh_m3": power / q_prod / 3.6e6,
        "product_pH": value(unit.diluate.pH),
        "brine_pH": value(unit.concentrate.pH),
        "product_Ca_mM": value(product.conc_mol_phase_comp["Liq", "Ca_2+"]),
        "product_SO4_mM": value(product.conc_mol_phase_comp["Liq", "SO4_2-"]),
    }
    if ed.find_component("membrane_trans_number_x") is not None:
        r["t_Ca_cem_outlet"] = value(
            ed.membrane_trans_number_x["cem", t, x_out, "Ca_2+"]
        )
        r["t_SO4_aem_outlet"] = value(
            ed.membrane_trans_number_x["aem", t, x_out, "SO4_2-"]
        )
    if ed.find_component("scaling_tendency") is not None:
        for (mem, s), var in ed.scaling_tendency.items():
            r[f"scaling_tendency_{s}_{mem}"] = value(var)
        conc = unit.concentrate.properties[t, x_out]
        for mem in unit.membrane_set:
            for ion in ["Ca_2+", "SO4_2-"]:
                r[f"surface_over_bulk_{ion}_{mem}"] = value(
                    unit.conc_mem_surf_mol_x[mem, CONC_SIDE[mem], t, x_out, ion]
                    / conc.conc_mol_phase_comp["Liq", ion]
                )
    if m.fs.find_component("costing") is not None:
        r.update(
            {
                "LCOW_usd_m3": value(m.fs.costing.LCOW),
                "SEC_kWh_m3": value(m.fs.costing.specific_energy_consumption),
                "capex_usd": value(m.fs.costing.total_capital_cost),
                "opex_usd_yr": value(m.fs.costing.total_operating_cost),
                "pressure_drop_diluate_bar": value(m.fs.pressure_drop_diluate),
                "pressure_drop_concentrate_bar": value(m.fs.pressure_drop_concentrate),
                "pump_SEC_kWh_m3": value(m.fs.pump_power) / (q_prod * 3600),
                "split_fraction": value(
                    ed.splitter.splitter.split_fraction[0, "splitter_outlet_diluate"]
                ),
            }
        )
    return r


SUMMARY_COLUMNS = [
    ("voltage_V", "V", "{:.1f}"),
    ("voltage_per_cell_pair_V", "V/cp", "{:.3f}"),
    ("cell_pairs", "N", "{:.0f}"),
    ("cell_length_m", "L m", "{:.2f}"),
    ("membrane_area_m2", "area m2", "{:.1f}"),
    ("productivity_LMH", "LMH", "{:.1f}"),
    ("diluate_velocity_cm_s", "v cm/s", "{:.2f}"),
    ("current_density_avg_A_m2", "i A/m2", "{:.0f}"),
    ("max_i_over_ilim", "i/ilim", "{:.2f}"),
    ("current_efficiency", "CE", "{:.2f}"),
    ("product_salinity_g_L", "prod g/L", "{:.2f}"),
    ("brine_salinity_g_L", "brine g/L", "{:.1f}"),
    ("recovery", "recov", "{:.2f}"),
    ("stack_SEC_kWh_m3", "SEC", "{:.2f}"),
    ("LCOW_usd_m3", "LCOW", "{:.3f}"),
    ("scaling_tendency_Calcite_cem", "Calc CEM", "{:.2f}"),
    ("scaling_tendency_Gypsum_cem", "Gyp CEM", "{:.2f}"),
]


def format_summary(results):
    """Text table of ``{name: {"status":..., "metrics":{...}}}``"""
    cols = [
        c
        for c in SUMMARY_COLUMNS
        if any(c[0] in r["metrics"] for r in results.values())
    ]
    header = f"{'case':24s} {'status':16s} " + " ".join(f"{c[1]:>9s}" for c in cols)
    lines = [header, "-" * len(header)]
    for name, r in results.items():
        cells = []
        for key, _, fmt in cols:
            val = r["metrics"].get(key)
            cells.append(f"{fmt.format(val):>9s}" if val is not None else f"{'':>9s}")
        lines.append(f"{name:24s} {r['status']:16s} " + " ".join(cells))
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# costing and optimization
# --------------------------------------------------------------------------- #
def add_pressure_drop(m, pump_efficiency=0.75):
    """Channel pressure drop (bar) and pumping power (kW) as expressions on m.fs.

    Darcy-Weisbach with WaterTAP's Kuroda friction factor f = 4*9.6/eps * Re^-0.5 and
    the empty-channel hydraulic diameter 2hw/(h+w), evaluated at the channel inlets.
    WaterTAP's own pressure-drop model is not used: the feed enters at 1 atm, so a
    pressure drop along the channel would drive the outlet pressure negative.
    """
    ed, unit = m.fs.ed, m.fs.ed.unit
    eps = unit.spacer_porosity
    d_h = (
        2
        * unit.channel_height
        * unit.cell_width
        / (unit.channel_height + unit.cell_width)
    )
    rho = 1000 * pyunits.kg / pyunits.m**3
    mu = 1e-3 * pyunits.Pa * pyunits.s

    def dp(q):
        v = q / (unit.cell_pair_num * unit.cell_width * unit.channel_height * eps)
        re = rho * v * d_h / mu
        f = 4 * 9.6 / eps * re**-0.5
        return rho * f * v**2 / (2 * d_h) * unit.cell_length

    x0 = ed.length_domain.first()
    q_dil = unit.diluate.properties[0, x0].flow_vol_phase["Liq"]
    q_conc = unit.concentrate.properties[0, x0].flow_vol_phase["Liq"]
    m.fs.pressure_drop_diluate = Expression(
        expr=pyunits.convert(dp(q_dil), to_units=pyunits.bar)
    )
    m.fs.pressure_drop_concentrate = Expression(
        expr=pyunits.convert(dp(q_conc), to_units=pyunits.bar)
    )
    m.fs.pump_power = Expression(
        expr=pyunits.convert(
            (dp(q_dil) * q_dil + dp(q_conc) * q_conc) / pump_efficiency,
            to_units=pyunits.kW,
        )
    )


def add_costing(m, solver, include_pumping=True):
    """WaterTAP ED costing (membranes, electrodes, stack electricity) plus pumping
    electricity; LCOW and SEC are per m3 of product. Re-solves the model."""
    unit = m.fs.ed.unit
    m.fs.costing = WaterTAPCosting()
    unit.costing = UnitModelCostingBlock(flowsheet_costing_block=m.fs.costing)
    if include_pumping:
        add_pressure_drop(m)
        m.fs.costing.cost_flow(m.fs.pump_power, "electricity")
    m.fs.costing.cost_process()
    q_prod = unit.diluate.properties[0, m.fs.ed.length_domain.last()].flow_vol_phase[
        "Liq"
    ]
    m.fs.costing.add_annual_water_production(q_prod)
    m.fs.costing.add_LCOW(q_prod)
    m.fs.costing.add_specific_energy_consumption(q_prod)
    iscale.calculate_scaling_factors(m.fs.costing)
    m.fs.costing.initialize()
    if not check_optimal_termination(solver.solve(m)):
        raise RuntimeError("Solve after adding costing failed")


def optimize_lcow(
    m,
    solver,
    max_ilim_ratio=0.7,
    cell_pair_bounds=(5, 2000),
    free_split=False,
    split_bounds=(0.3, 0.95),
    round_cell_pairs=True,
    max_extra_cell_pairs=5,
):
    """Minimize LCOW at the current (pinned) product salinity.

    Decision variables: number of cell pairs and applied voltage (and the diluate split
    fraction if ``free_split``). Constraints: i <= max_ilim_ratio * i_lim at every
    node; with Reaktoro, scaling tendency <= the unit's ``selected_scalants`` limits.
    With ``round_cell_pairs`` the optimum is re-solved with N rounded up to an integer,
    adding up to ``max_extra_cell_pairs`` more if that re-solve is infeasible.

    Returns the termination condition strings ``(optimization, rounded)``.
    """
    ed, unit = m.fs.ed, m.fs.ed.unit

    @m.fs.Constraint(ed.length_domain)
    def eq_max_ilim_ratio(b, x):
        return (
            unit.current_density_x[0, x]
            <= max_ilim_ratio * unit.current_dens_lim_x[0, x]
        )

    for con in m.fs.eq_max_ilim_ratio.values():
        iscale.constraint_scaling_transform(con, 1e-2)

    m.fs.objective = Objective(expr=m.fs.costing.LCOW)
    unit.cell_pair_num.unfix()
    unit.cell_pair_num.setlb(cell_pair_bounds[0])
    unit.cell_pair_num.setub(cell_pair_bounds[1])
    unit.voltage_applied[0].setlb(0.1)
    unit.voltage_applied[0].setub(2000)
    if free_split:
        split = ed.splitter.splitter.split_fraction[0, "splitter_outlet_diluate"]
        split.unfix()
        split.setlb(split_bounds[0])
        split.setub(split_bounds[1])
    ed.set_optimization_operation()  # activates scaling-tendency limits with Reaktoro
    result = solver.solve(m)
    status = str(result.solver.termination_condition)
    status_rounded = None
    if round_cell_pairs:
        # round up: at a fixed product salinity, fewer cell pairs means a higher
        # current density, which can violate the i/i_lim cap
        n = math.ceil(value(unit.cell_pair_num) - 1e-6)
        for _ in range(max_extra_cell_pairs + 1):
            unit.cell_pair_num.fix(n)
            result = solver.solve(m)
            status_rounded = str(result.solver.termination_condition)
            if check_optimal_termination(result):
                break
            n += 1
    return status, status_rounded


# --------------------------------------------------------------------------- #
# drivers
# --------------------------------------------------------------------------- #
def run_scenario(
    name, spec=None, target=0.5, add_reaktoro_chemistry=False, **build_kwargs
):
    """Build, move to the scenario design and drive the product to ``target`` g/L.

    ``spec`` keys: "design" (see ``set_design``), "limiting_current", "unit_options",
    "fixed" (see ``build_model``).
    Returns ``(model, {"status": ..., "metrics": ..., "trajectory": ...})``.
    """
    spec = copy.deepcopy(SCENARIOS[name] if spec is None else spec)
    m = build_model(
        limiting_current=spec.get("limiting_current", "empirical"),
        unit_options=spec.get("unit_options"),
        fixed=spec.get("fixed"),
        add_reaktoro_chemistry=add_reaktoro_chemistry,
        **build_kwargs,
    )
    solver = initialize_model(m)
    set_design(m, solver, spec.get("design", {}))
    status, trajectory = drive_to_product_salinity(m, solver, target)
    return m, {
        "status": status,
        "metrics": collect_metrics(m),
        "trajectory": trajectory,
    }


def run_optimization(
    name,
    spec=None,
    target=0.5,
    max_ilim_ratio=0.7,
    limiting_current="empirical",
    **build_kwargs,
):
    """Start from a feasible design at ``target`` and minimize LCOW (see ``optimize_lcow``).

    ``spec`` keys: L (cell length, m), N0 (starting cell pairs), split (starting
    diluate split, default 0.5), free_split (bool; builds Reaktoro to limit scaling).
    """
    spec = dict(OPTIMIZATIONS[name] if spec is None else spec)
    free_split = spec.get("free_split", False)
    m = build_model(
        limiting_current=limiting_current,
        add_reaktoro_chemistry=free_split,
        **build_kwargs,
    )
    solver = initialize_model(m)
    set_design(
        m, solver, {"L": spec["L"], "N": spec["N0"], "split": spec.get("split", 0.5)}
    )
    status, _ = drive_to_product_salinity(m, solver, target)
    if status != "reached":
        raise RuntimeError(
            f"{name}: starting design did not reach {target} g/L ({status})"
        )
    add_costing(m, solver)
    start = collect_metrics(m)
    opt_status, rounded_status = optimize_lcow(
        m, solver, max_ilim_ratio=max_ilim_ratio, free_split=free_split
    )
    return m, {
        "status": f"{opt_status}/{rounded_status}",
        "metrics": collect_metrics(m),
        "start": start,
    }


def main(
    scenarios=None,
    optimizations=None,
    scaling_scenarios=("base", "N_200", "L_2x_N_50", "split_0.7"),
    save_path=None,
    resume=False,
):
    """Run the design study and print a summary.

    Args:
        scenarios: names from ``SCENARIOS`` (default: all).
        optimizations: names from ``OPTIMIZATIONS`` (default: all).
        scaling_scenarios: scenarios re-run with Reaktoro to report scaling tendency.
        save_path: optional JSON file for all results, rewritten after every case.
        resume: with ``save_path``, skip cases already in that file.
    """
    scenarios = list(SCENARIOS) if scenarios is None else scenarios
    optimizations = list(OPTIMIZATIONS) if optimizations is None else optimizations
    results = {"scenarios": {}, "scaling": {}, "optimizations": {}}
    if resume and save_path is not None and os.path.exists(save_path):
        with open(save_path) as f:
            results.update(json.load(f))

    def save():
        if save_path is not None:
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            with open(save_path, "w") as f:
                json.dump(results, f, indent=1)

    def run(group, name, fn, **kwargs):
        if name in results[group]:
            return
        try:
            _, res = fn(name, **kwargs)
        except Exception as err:  # keep going; report the failure in the summary
            _log.error(f"{name} failed: {err}")
            res = {"status": f"error: {err}"[:16], "metrics": {}}
        results[group][name] = res
        save()
        print(f"{group}/{name}: {res['status']}", flush=True)

    for name in scenarios:
        run("scenarios", name, run_scenario)
    for name in scaling_scenarios:
        run("scaling", name, run_scenario, add_reaktoro_chemistry=True)
    for name in optimizations:
        run("optimizations", name, run_optimization)

    for group, res in results.items():
        if res:
            print(f"\n{group}\n" + format_summary(res))
    return results


if __name__ == "__main__":
    main(
        save_path=os.path.join(
            os.path.dirname(__file__), "results", "ed_design_study.json"
        )
    )
