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

import contextlib
import math
from enum import StrEnum

import numpy as np
from scipy.optimize import least_squares

from pyomo.common.config import ConfigValue, In
from pyomo.environ import (
    Constraint,
    Expression,
    Param,
    RangeSet,
    Reference,
    Set,
    Var,
    check_optimal_termination,
    exp,
    log,
    sinh,
    sqrt,
    units as pyunits,
    value,
)
from pyomo.network import Arc
from pyomo.util.calc_var_value import calculate_variable_from_constraint

from idaes.core import declare_process_block_class
from idaes.core.util.constants import Constants
from idaes.core.util.exceptions import ConfigurationError, InitializationError
from idaes.core.util.initialization import propagate_state
from idaes.core.util.misc import add_object_reference
from idaes.core.util.model_statistics import degrees_of_freedom
import idaes.core.util.scaling as iscale
import idaes.logger as idaeslog

from watertap.core.solvers import get_solver
from watertap.unit_models.electrodialysis_1D import (
    Electrodialysis1D,
    ElectricalOperationMode,
    FrictionFactorMethod,
    HydraulicDiameterMethod,
    LimitingCurrentDensityMethod,
    PressureDropMethod,
)
from reaktoro_pse.reaktoro_block import ReaktoroBlock

from reaktoro_enabled_watertap.unit_models.multi_comp_ph_splitter import (
    SplitterPhUnit,
)
from reaktoro_enabled_watertap.utils.reaktoro_utils import ReaktoroOptionsContainer
from reaktoro_enabled_watertap.utils.watertap_flowsheet_block import (
    WaterTapFlowsheetBlockData,
)

_log = idaeslog.getLogger(__name__)

# Which electrode-side surface of each membrane faces which channel (WaterTAP convention)
CONC_SIDE = {"cem": "cathode_left", "aem": "anode_right"}
DIL_SIDE = {"cem": "anode_right", "aem": "cathode_left"}
# m in the film equation; also -sign of the fixed membrane charge
MEM_SIGN = {"cem": 1, "aem": -1}
# neutral solute that holds dissolved CO2 (PHModel.equilibrium)
CO2_SPECIES = "CO2"
# film cells shrink by this factor from the bulk toward the membrane surface
FILM_CELL_GROWTH = 1.5
# the log-mean factor sinh(u)/u (u = Delta ln c / 2) is evaluated as sinh(v)/v with
# v = sqrt(u^2 + eps^2): smooth at u = 0, relative error eps^2/6
_SINHC_EPS = 1e-4
# hardness components and their ions; hardness is reported as CaCO3
HARDNESS_IONS = {"Ca": "Ca_2+", "Mg": "Mg_2+"}
MW_CACO3 = 100.09  # g/mol


class MembraneChargeModel(StrEnum):
    """
    Model for the fixed charge of the ion exchange membranes
    """

    donnan = "donnan"  # fixed-charge concentration in the membrane, Donnan equilibrium
    none = "none"  # no membrane charge model


class MembraneTransportNumbers(StrEnum):
    """
    Source of the membrane transport numbers in the mass-transfer and film equations
    """

    donnan = "donnan"  # local membrane-phase (Donnan) composition
    fixed = "fixed"  # fixed ion_trans_number_membrane


class MembraneDiffusionBasis(StrEnum):
    """
    Concentrations driving back-diffusion through the membrane
    """

    membrane = "membrane"  # membrane-phase gradient of every ion
    membrane_coion = "membrane_coion"  # membrane-phase gradient of co-ions only
    solution = "solution"  # solution concentrations at the membrane faces (WaterTAP)


class IonSpecificSurfaces(StrEnum):
    """
    Membrane surfaces that use the ion-specific interface model
    """

    concentrate = "concentrate"  # the two concentrate-side faces
    all = "all"  # all four faces


class InterfaceConcentrationModel(StrEnum):
    """
    Model for the solution composition at the membrane interfaces
    """

    ion_specific = (
        "ion_specific"  # Nernst-Planck film per ion, solved on film_cells cells
    )
    uniform = "uniform"  # WaterTAP's single polarization factor for all ions


class InterfaceChargeBalance(StrEnum):
    """
    Charge balance imposed at each membrane interface
    """

    strict = "strict"  # sum_j z_j c_int,j = 0
    match_bulk = "match_bulk"  # interface keeps the bulk charge imbalance


class DLThicknessMethod(StrEnum):
    """
    Diffusion-layer (Nernst film) thickness at the membrane surfaces
    """

    sherwood = "sherwood"  # one thickness per channel, d_h / Sh; i_lim from it
    watertap = "watertap"  # WaterTAP's, back-calculated from the limiting current


class PotentialModel(StrEnum):
    """
    Membrane and diffusion-layer potentials in the stack voltage balance
    """

    model = "model"  # this model's Donnan, membrane-diffusion and film potentials
    watertap = "watertap"  # WaterTAP's 1:1 formulas with the nominal transport numbers


class PHModel(StrEnum):
    """
    pH of the outlet streams and of the membrane-surface compositions
    """

    equilibrium = "equilibrium"  # Reaktoro speciation, pH from the charge balance
    fixed = "fixed"  # every composition keeps the feed pH


class MembraneResistanceModel(StrEnum):
    """
    Membrane areal resistance in the stack voltage balance
    """

    composition = (
        "composition"  # reference-form value scaled by the Donnan conductivity
    )
    fixed = "fixed"  # WaterTAP's membrane_areal_resistance


def _optional_enum(enum_cls):
    """
    ConfigValue domain: None (resolved at build) or a member/name of config class
    """
    in_enum = In(enum_cls)

    def domain(value):
        return None if value is None else in_enum(value)

    domain.domain_name = lambda: f"None or {enum_cls.__name__}"
    return domain


def _selectivity_dict(val):
    """
    ConfigValue domain for membrane_selectivity: None, {mem: {ion: K}} or
    {(mem, ion): K}; returns {(mem, ion): K} with mem in ("cem", "aem") and K > 0
    """
    if val is None:
        return None
    if not isinstance(val, dict):
        raise ValueError("membrane_selectivity must be a dict")
    out = {}
    for key, v in val.items():
        if isinstance(v, dict):
            out.update({(key, j): k for j, k in v.items()})
        elif isinstance(key, tuple) and len(key) == 2:
            out[key] = v
        else:
            raise ValueError(
                "membrane_selectivity must be {mem: {ion: K}} or {(mem, ion): K}"
            )
    for (mem, j), k in out.items():
        if mem not in ("cem", "aem"):
            raise ValueError(f"membrane_selectivity: unknown membrane {mem!r}")
        if not float(k) > 0:
            raise ValueError(f"membrane_selectivity[{mem}, {j}] must be > 0")
    return {key: float(k) for key, k in out.items()}


_selectivity_dict.domain_name = lambda: "None or dict {mem: {ion: K}}"

# Default ion and membrane data.
# Sources:
#   CRC  CRC Handbook of Chemistry and Physics, "Ionic Conductivity and Diffusion at
#        Infinite Dilution" (P. Vanysek): equivalent conductivity, aqueous diffusivity
#   S19  Sarapulova et al., Membranes 9 (2019) 84, Table 4 (Neosepta CMX, gel phase)
#   S21  Sarapulova et al., Int. J. Mol. Sci. 22 (2021) 1415, Table 3 (Neosepta AMX)
#   L20  Luo, Roghmans, Wessling, J. Membr. Sci. 597 (2020) 117645, Tables 3-4 (CMX)
#   E25  Elozeiri et al., J. Membr. Sci. 718 (2025) 123636, Table 1
#   M22  Mubita et al., Sep. Purif. Technol. 292 (2022) 120944, Tables 1-2 (AMX)
# Units:
#   molar mass g/mol
#   equivalent conductivity S cm2/eq (per equivalent)
#   diffusion_coefficient 1e-9 m2/s (25 C, infinite dilution)
#   membrane_diffusion_coefficient 1e-10 m2/s (counter-ion in a standard homogeneous
#       CEM/AEM, used for both membranes)
#   drag_factor = D_aq / D_m
#   electrical_mobility 1e-8 m2/(V s) = |z| F D_aq / RT (Einstein relation, as in MCAS)
#   selectivity_ref: permselectivity relative to Na+ (cations) or Cl- (anions), (J_i/c_i)/(J_ref/c_ref),
#       used for the fixed (nominal) membrane transport numbers. "estimate" and
#       "placeholder" mark values without a direct measurement.

ION_PROPERTIES = {
    "Na_+": {
        "charge": 1,
        "molar_mass": 22.99,
        "equivalent_conductivity": 50.08,  # CRC
        "diffusion_coefficient": 1.334,  # CRC
        "membrane_diffusion_coefficient": 0.63,  # S19-T4 (CMX, measured)
        "drag_factor": 21.2,
        "electrical_mobility": 5.192,
        "selectivity_ref": 1.0,  # reference cation
    },
    "K_+": {
        "charge": 1,
        "molar_mass": 39.098,
        "equivalent_conductivity": 73.48,  # CRC
        "diffusion_coefficient": 1.957,  # CRC
        "membrane_diffusion_coefficient": 0.94,  # L20-T4 (CMX kappa_K/kappa_Na x D_Na)
        "drag_factor": 20.8,
        "electrical_mobility": 7.617,
        "selectivity_ref": 1.43,  # L20-T3 (CMX, ED)
    },
    "Li_+": {
        "charge": 1,
        "molar_mass": 6.94,
        "equivalent_conductivity": 38.66,  # CRC
        "diffusion_coefficient": 1.029,  # CRC
        "membrane_diffusion_coefficient": 0.49,  # estimate: D_Na x D_inf ratio
        "drag_factor": 21.0,
        "electrical_mobility": 4.005,
        "selectivity_ref": 0.77,  # estimate: D_mem ratio
    },
    "H_+": {
        "charge": 1,
        "molar_mass": 1.008,
        "equivalent_conductivity": 349.65,  # CRC
        "diffusion_coefficient": 9.311,  # CRC
        "membrane_diffusion_coefficient": 4.4,  # estimate: D_Na x D_inf ratio
        "drag_factor": 21.2,
        "electrical_mobility": 36.24,
        "selectivity_ref": 2.5,  # placeholder
    },
    "Mg_2+": {
        "charge": 2,
        "molar_mass": 24.305,
        "equivalent_conductivity": 53.0,  # CRC
        "diffusion_coefficient": 0.706,  # CRC
        "membrane_diffusion_coefficient": 0.051,  # L20-T4 (CMX kappa_Mg/(2 kappa_Na) x D_Na)
        "drag_factor": 138.4,
        "electrical_mobility": 5.496,
        "selectivity_ref": 1.34,  # L20-T3 (CMX, ED)
    },
    "Ca_2+": {
        "charge": 2,
        "molar_mass": 40.078,
        "equivalent_conductivity": 59.47,  # CRC
        "diffusion_coefficient": 0.792,  # CRC
        "membrane_diffusion_coefficient": 0.078,  # E25-T1 correlation at D_Na
        "drag_factor": 101.5,
        "electrical_mobility": 6.165,
        "selectivity_ref": 2.3,  # placeholder
    },
    "Sr_2+": {
        "charge": 2,
        "molar_mass": 87.62,
        "equivalent_conductivity": 59.4,  # CRC
        "diffusion_coefficient": 0.791,  # CRC
        "membrane_diffusion_coefficient": 0.078,  # estimate: Ca x D_inf ratio
        "drag_factor": 101.4,
        "electrical_mobility": 6.157,
        "selectivity_ref": 2.6,  # placeholder
    },
    "Ba_2+": {
        "charge": 2,
        "molar_mass": 137.33,
        "equivalent_conductivity": 63.6,  # CRC
        "diffusion_coefficient": 0.847,  # CRC
        "membrane_diffusion_coefficient": 0.083,  # estimate: Ca x D_inf ratio
        "drag_factor": 102.0,
        "electrical_mobility": 6.593,
        "selectivity_ref": 3.5,  # placeholder
    },
    "Mn_2+": {
        "charge": 2,
        "molar_mass": 54.938,
        "equivalent_conductivity": 53.5,  # CRC
        "diffusion_coefficient": 0.712,  # CRC
        "membrane_diffusion_coefficient": 0.051,  # estimate: Mg x D_inf ratio
        "drag_factor": 139.6,
        "electrical_mobility": 5.542,
        "selectivity_ref": 2.0,  # placeholder
    },
    "Fe_2+": {
        "charge": 2,
        "molar_mass": 55.845,
        "equivalent_conductivity": 54.0,  # CRC
        "diffusion_coefficient": 0.719,  # CRC
        "membrane_diffusion_coefficient": 0.052,  # estimate: Mg x D_inf ratio
        "drag_factor": 138.3,
        "electrical_mobility": 5.597,
        "selectivity_ref": 2.0,  # placeholder
    },
    "Cl_-": {
        "charge": -1,
        "molar_mass": 35.45,
        "equivalent_conductivity": 76.31,  # CRC
        "diffusion_coefficient": 2.032,  # CRC
        "membrane_diffusion_coefficient": 0.7,  # S21-T3 (AMX, measured)
        "drag_factor": 29.0,
        "electrical_mobility": 7.909,
        "selectivity_ref": 1.0,  # reference anion
    },
    "SO4_2-": {
        "charge": -2,
        "molar_mass": 96.06,
        "equivalent_conductivity": 80.0,  # CRC
        "diffusion_coefficient": 1.065,  # CRC
        "membrane_diffusion_coefficient": 0.21,  # S21-T3 (AMX, D_SO4/D_Cl = 0.3)
        "drag_factor": 50.7,
        "electrical_mobility": 8.29,
        "selectivity_ref": 1.6,  # placeholder
    },
    "NO3_-": {
        "charge": -1,
        "molar_mass": 62.004,
        "equivalent_conductivity": 71.42,  # CRC
        "diffusion_coefficient": 1.902,  # CRC
        "membrane_diffusion_coefficient": 0.8,  # M22-T2 (reduction factors) x D_Cl
        "drag_factor": 23.8,
        "electrical_mobility": 7.403,
        "selectivity_ref": 4.4,  # M22-T1 (exp(mu)) x D ratio
    },
    "HCO3_-": {
        "charge": -1,
        "molar_mass": 61.017,
        "equivalent_conductivity": 44.5,  # CRC
        "diffusion_coefficient": 1.185,  # CRC
        "membrane_diffusion_coefficient": 0.41,  # estimate: Cl x D_inf ratio
        "drag_factor": 28.9,
        "electrical_mobility": 4.612,
        "selectivity_ref": 0.8,  # placeholder
    },
    "CO3_2-": {
        "charge": -2,
        "molar_mass": 60.009,
        "equivalent_conductivity": 69.3,  # CRC
        "diffusion_coefficient": 0.923,  # CRC
        "membrane_diffusion_coefficient": 0.18,  # estimate: SO4 x D_inf ratio
        "drag_factor": 51.3,
        "electrical_mobility": 7.185,
        "selectivity_ref": 1.3,  # placeholder
    },
    "OH_-": {
        "charge": -1,
        "molar_mass": 17.007,
        "equivalent_conductivity": 198.0,  # CRC
        "diffusion_coefficient": 5.273,  # CRC
        "membrane_diffusion_coefficient": 1.82,  # estimate: Cl x D_inf ratio
        "drag_factor": 29.0,
        "electrical_mobility": 20.523,
        "selectivity_ref": 1.5,  # placeholder
    },
}


_FILM_CONC_FLOOR = 1e-12  # mol/m3 added to bulk concentrations inside the film log


def _log_mean(a, b):
    """Logarithmic mean (b - a)/ln(b/a) of two positive Pyomo expressions, written as
    sqrt(a b) sinh(v)/v with v = sqrt((ln(b/a)/2)^2 + eps^2), smooth at a = b"""
    v = sqrt((log(b / a) / 2) ** 2 + _SINHC_EPS**2)
    return sqrt(a * b) * sinh(v) / v


def _solve_np_film(cb, z, D, J, h, n_ramp=8):
    """
    Solve one Nernst-Planck film (see MultiCompEDUnitData.build_ion_specific_interface)
    for ln c (nodes 1..N, rows) and phi (nodes 1..N), given bulk concentrations cb,
    charges z, diffusivities D, fluxes J toward the membrane and cell widths h (bulk to
    surface). The fluxes are ramped from 0 in n_ramp steps. Returns (w, phi, ok); if
    the film has no solution at the full flux, the last solved fraction is returned
    with ok False.
    """
    n, N = len(cb), len(h)
    w0 = np.log(cb)
    jref = max(np.max(np.abs(D * cb / h.sum())), 1e-30)

    def unpack(v):
        return np.vstack([w0, v[: N * n].reshape(N, n)]), np.concatenate(
            [[0.0], v[N * n :]]
        )

    def residual(v, Jf):
        w, phi = unpack(v)
        r = []
        for k in range(N):
            u = 0.5 * (w[k + 1] - w[k])
            vv = np.sqrt(u**2 + _SINHC_EPS**2)
            sinhc = np.sinh(vv) / vv
            cm = np.exp(0.5 * (w[k] + w[k + 1])) * sinhc
            dmu = 2 * u + z * (phi[k + 1] - phi[k])
            r.append((Jf * h[k] + D * cm * dmu) / (jref * h[k]))
        for k in range(1, N + 1):
            r.append([np.dot(z, np.exp(w[k])) / np.dot(np.abs(z), cb)])
        return np.concatenate(r)

    v = np.concatenate([np.tile(w0, N), np.zeros(N)])
    lo = np.concatenate([np.full(N * n, -39.0), np.full(N, -39.0)])
    hi = np.concatenate([np.full(N * n, 11.0), np.full(N, 39.0)])
    v = np.clip(v, lo, hi)
    for frac in np.linspace(1 / n_ramp, 1, n_ramp):
        sol = least_squares(
            residual,
            v,
            args=(frac * J,),
            bounds=(lo, hi),
            xtol=1e-12,
            ftol=1e-12,
            gtol=1e-12,
            max_nfev=500,
        )
        if np.max(np.abs(sol.fun)) > 1e-6:
            w, phi = unpack(v)
            return w[1:], phi[1:], False
        v = sol.x
    w, phi = unpack(v)
    return w[1:], phi[1:], True


@declare_process_block_class("MultiCompEDUnit")
class MultiCompEDUnitData(WaterTapFlowsheetBlockData):

    CONFIG = WaterTapFlowsheetBlockData.CONFIG()

    CONFIG.declare(
        "add_reaktoro_chemistry",
        ConfigValue(
            default=True,
            description="To use Reaktoro-PSE for estimating equilibrium chemistry",
            doc="""
            If True, builds a reaktoro block and uses it to calculate equilibrium chemistry based on feed
            composition
            """,
        ),
    )
    CONFIG.declare(
        "reaktoro_options",
        ConfigValue(
            default=None,
            description="User options for configuring Reaktoro-PSE provided as a dict",
            doc="""
            User can provide additional reaktoro options, or override defaults provided by ReaktoroOptionsContainer class
            """,
        ),
    )
    CONFIG.declare(
        "add_alkalinity",
        ConfigValue(
            default=True,
            description="Defines if to add alkalinity to Reaktoro output",
            doc="""
                Defines if to add alkalinity to Reaktoro output, this will use Reaktoro to calculate alkalinity
            """,
        ),
    )
    CONFIG.declare(
        "add_hardness",
        ConfigValue(
            default=False,
            domain=bool,
            description="Add product and disposal hardness (mg/L as CaCO3)",
            doc="""
            If True, adds ``hardness[stream, component]`` for the product (diluate
            outlet) and disposal (concentrate outlet) streams: Ca and Mg hardness for
            whichever of Ca_2+ and Mg_2+ are in the property package, and their Total,
            all in mg/L as CaCO3. Does not need Reaktoro.
            """,
        ),
    )
    CONFIG.declare(
        "track_pE",
        ConfigValue(
            default=False,
            domain=bool,
            description="if pE should be tracked in the model",
            doc="""
            Providing True will add pE variable to the model and track it
            """,
        ),
    )
    CONFIG.declare(
        "ed_options_dict",
        ConfigValue(
            default=None,
            description="Options for ED, will override the defaults",
            doc="""
            Provide dict with options for WaterTAP ED 1D CONFIG. 
            """,
        ),
    )
    CONFIG.declare(
        "add_splitter",
        ConfigValue(
            default=True,
            description="Whether to include a splitter in the model build",
            doc="""
            If True (default), a pH-tracking splitter divides a single ``inlet`` stream
            between the diluate and concentrate channels, which then have the same
            composition. If False, there is no splitter and no ``inlet`` port: the
            channels are fed independently through ``inlet_diluate`` and
            ``inlet_concentrate``, each with its own pH (``inlet_pH[channel]``, and
            ``inlet_pE`` with track_pE), e.g. for batch recirculation from separate
            diluate and concentrate tanks or a recirculated concentrate loop. The inlet
            states must then be fixed or propagated before initialization.
            """,
        ),
    )
    CONFIG.declare(
        "selected_scalants",
        ConfigValue(
            default={"Calcite": 1, "Gypsum": 1},
            description="Dict of scalants to track and their maximum scaling tendency",
            doc="""
            {'Scalant': maximum scaling tendency}. Scaling tendency (saturation ratio)
            is tracked at the concentrate-side surface of both the CEM and the AEM, at
            the scaling_nodes. The default limit of 1 allows no supersaturation, i.e.
            no antiscalant. To compare with RO, use the limits applied to RO, e.g. with
            antiscalant Calcite 60, Gypsum 2.3, Anhydrite 1, Barite 80, Celestite 8
            (NAWI BGW analysis). The limits apply only when the scaling constraints are
            active (activate_scaling_constraints).
            """,
        ),
    )
    CONFIG.declare(
        "scaling_nodes",
        ConfigValue(
            default="outlet",
            description="Flow-path nodes at which the scaling blocks sit",
            doc="""
            Nodes of the length domain at which a Reaktoro scaling block per membrane
            evaluates the concentrate-side surface (and at which the scaling
            constraints apply): "outlet" (default), "inlet_outlet", "all", or a list of
            normalized positions in [0, 1] (each moved to the nearest node). The outlet
            is always included. In single-pass operation the concentrate is most
            concentrated at the outlet; with concentrate recirculation (feed and bleed)
            the highest surface saturation can sit near the high-current inlet.
            calculate_scaling_profile evaluates every node after a solve.
            """,
        ),
    )
    CONFIG.declare(
        "electroneutral_membrane_diffusion",
        ConfigValue(
            default=True,
            description="Make membrane back-diffusion carry zero net current",
            doc="""
            If True, WaterTAP's ion mass-transfer constraints are replaced by a version in
            which the net current of Fickian membrane back-diffusion is cancelled by
            migration shared according to membrane transport numbers:
            J_j = J_fick,j - (t_m,j / z_j) * sum_k z_k J_fick,k, with
            J_fick,j = D_m,j / L * (c_conc,j - c_dil,j). The diffusion potential that
            drives this migration is implied, not solved for. Keeps the bulk channels
            electroneutral.
            """,
        ),
    )
    CONFIG.declare(
        "interface_concentration_model",
        ConfigValue(
            default=InterfaceConcentrationModel.ion_specific,
            domain=In(InterfaceConcentrationModel),
            description="Model for concentration at the membrane surfaces",
            doc="""
            InterfaceConcentrationModel.uniform: keep WaterTAP's single polarization factor for all ions.
            InterfaceConcentrationModel.ion_specific: steady, electroneutral
            Nernst-Planck film between the bulk and each membrane surface,
            J_j = -D_j (dc_j/dy + z_j c_j dphi/dy), with the flux of each ion toward the
            membrane fixed by the current, J_j = eta * t_m,j * i / (z_j F) (signed). The
            film is solved on film_cells cells; phi at the surface is
            interface_potential_dl (F*dpsi/RT). D_j and the bulk composition belong to
            the channel the surface faces; see build_ion_specific_interface.
            """,
        ),
    )
    CONFIG.declare(
        "dl_thickness_method",
        ConfigValue(
            default=DLThicknessMethod.sherwood,
            domain=In(DLThicknessMethod),
            description="Diffusion-layer thickness at the membrane surfaces",
            doc="""
            DLThicknessMethod.sherwood: one film thickness per channel, used on both
            of its membrane faces, from a spacer-channel mass-transfer correlation:
            delta = d_h / Sh, Sh = A * Re**b * Sc**(1/3), with Re and Sc of the
            channel at each node (A = ``sherwood_coeff``, default 0.29; b =
            ``sherwood_re_exponent``, default 0.5; both fixed variables that can be
            refit). The limiting current density follows from the diluate film
            (build_dl_thickness); WaterTAP's limiting-current equation, and so the
            ``limiting_current_density_method`` option, is not used.
            DLThicknessMethod.watertap: WaterTAP's expressions, which back-calculate
            the thickness from the limiting current and the nominal transport
            numbers. They give different thicknesses on the CEM and AEM faces of a
            channel, drift with the composition along the stack, and on the
            concentrate side scale with c_conc/c_dil, which can exceed the channel
            height (the bulk-resistance term turns negative).
            """,
        ),
    )
    CONFIG.declare(
        "potential_model",
        ConfigValue(
            default=None,
            domain=_optional_enum(PotentialModel),
            description="Potentials in the stack voltage balance",
            doc="""
            PotentialModel.model: the voltage balance uses this model's potentials. Per
            membrane, (RT/F) [y_D,c - y_D,a + Sum_j z_j Dbar_j (cbar_j,c - cbar_j,a) /
            kappa_LM] for the Donnan steps at the anode-side (a) and cathode-side (c)
            faces plus the diffusion potential inside the membrane (kappa = Sum z^2
            Dbar cbar, log mean of the two faces), and the potential drop across the
            Nernst-Planck films on both faces, split into its ohmic part (i Sum h/kappa
            over the film cells) and the rest. Needs MembraneChargeModel.donnan and the
            ion-specific interface on all four faces.
            PotentialModel.watertap: WaterTAP's membrane and diffusion-layer potentials,
            1:1-electrolyte formulas with the nominal transport numbers.
            None (default): model if available, else watertap.
            """,
        ),
    )
    CONFIG.declare(
        "membrane_resistance_model",
        ConfigValue(
            default=None,
            domain=_optional_enum(MembraneResistanceModel),
            description="Membrane areal resistance in the voltage balance",
            doc="""
            MembraneResistanceModel.composition: membrane_areal_resistance is the value
            for the reference counter-ion form (ref_cation for the CEM, ref_anion for
            the AEM, as on a data sheet), scaled by the Nernst-Einstein conductivity of
            the actual membrane phase: R = R_ref * kappa_ref / kappa_LM, kappa = Sum z^2
            Dbar cbar (log mean of the two faces), kappa_ref = |z_ref| Dbar_ref X. Needs
            MembraneChargeModel.donnan.
            MembraneResistanceModel.fixed: WaterTAP's membrane_areal_resistance.
            None (default): composition with MembraneChargeModel.donnan, else fixed.
            """,
        ),
    )
    CONFIG.declare(
        "ph_model",
        ConfigValue(
            default=None,
            domain=_optional_enum(PHModel),
            description="pH of the outlets and of the membrane-surface compositions",
            doc="""
            PHModel.equilibrium: the outlet pH and the pH at the concentrate-side
            membrane surfaces are Reaktoro outputs. Each composition is speciated with
            its elements conserved and the pH set by the charge balance. Dissolved CO2
            must be carried as a neutral solute named CO2 (listed in the water-source
            yaml and solved by MultiCompFeed(reconcile_carbonate_species=True)), which
            does not cross the membranes, while HCO3- does. Inorganic carbon and
            alkalinity are then conserved: the concentrate pH rises and the product pH
            falls. Needs add_reaktoro_chemistry.
            PHModel.fixed: both outlets and the scaling blocks keep the feed pH; the
            scaling blocks re-speciate each composition at that pH.
            None (default): equilibrium with add_reaktoro_chemistry and a CO2 solute in
            the property package, else fixed.
            """,
        ),
    )
    CONFIG.declare(
        "film_cells",
        ConfigValue(
            default=4,
            domain=int,
            description="Number of cells in each Nernst-Planck film (ion-specific model)",
            doc="""
            Cells per diffusion layer, graded toward the membrane surface. The cell flux
            uses the logarithmic mean concentration, which is exact for a binary
            electrolyte and for zero-flux ions (Boltzmann) at any number of cells. For
            mixed-valence counter-ions 4 cells reach about 97% of the exact limiting
            current with surface concentrations within 0.2% at 60% of it and about 5%
            at 90%; 6 cells reach 99% and 3%.
            """,
        ),
    )
    CONFIG.declare(
        "ion_specific_surfaces",
        ConfigValue(
            default=None,
            domain=_optional_enum(IonSpecificSurfaces),
            description="Which membrane surfaces use the ion-specific model",
            doc="""
            IonSpecificSurfaces.concentrate: the two concentrate-side faces (where scaling happens).
            IonSpecificSurfaces.all: all four faces. On the diluate side this caps the transport of a
            depleted ion at what film diffusion can supply (meaningful with Donnan
            transport numbers); initialization then ramps the diluate-side film term in.
            None (default): all with MembraneChargeModel.donnan, else concentrate.
            """,
        ),
    )
    CONFIG.declare(
        "interface_charge_balance",
        ConfigValue(
            default=InterfaceChargeBalance.strict,
            domain=In(InterfaceChargeBalance),
            description="Charge balance imposed at each membrane interface",
            doc="""
            InterfaceChargeBalance.strict: sum_j z_j c_int,j = 0.
            InterfaceChargeBalance.match_bulk: sum_j z_j c_int,j = sum_j z_j c_bulk,j, i.e. the interface keeps
            whatever charge imbalance the bulk composition has. Use this only if the feed
            was not charge balanced (prefer reconciling the feed instead).
            """,
        ),
    )
    CONFIG.declare(
        "membrane_charge_model",
        ConfigValue(
            default=MembraneChargeModel.donnan,
            domain=In(MembraneChargeModel),
            description="Model for the fixed charge of the ion exchange membranes",
            doc="""
            MembraneChargeModel.donnan: fixed charge concentration inside each membrane
            (fixed_charge_concentration variable) with Donnan equilibrium at all four
            membrane faces; gives membrane-phase concentrations, Donnan potentials and
            (by default) composition-dependent transport numbers.
            MembraneChargeModel.none: no membrane charge model.
            """,
        ),
    )
    CONFIG.declare(
        "membrane_transport_numbers",
        ConfigValue(
            default=None,
            domain=_optional_enum(MembraneTransportNumbers),
            description="Membrane transport numbers used in the mass-transfer and film equations",
            doc="""
            MembraneTransportNumbers.donnan: from the local membrane-phase (Donnan)
            composition; requires MembraneChargeModel.donnan.
            MembraneTransportNumbers.fixed: the fixed ion_trans_number_membrane.
            None (default): donnan with MembraneChargeModel.donnan, else fixed.
            """,
        ),
    )
    CONFIG.declare(
        "membrane_diffusion_basis",
        ConfigValue(
            default=None,
            domain=_optional_enum(MembraneDiffusionBasis),
            description="Concentrations driving back-diffusion through the membrane",
            doc="""
            MembraneDiffusionBasis.membrane_coion: only co-ions diffuse down their membrane-phase (Donnan)
            gradient; counter-ions follow through the zero-current correction
            (co-ion-limited salt leakage of a highly charged membrane).
            MembraneDiffusionBasis.membrane: every ion diffuses down its membrane-phase gradient, including
            counter-ion interdiffusion (e.g. Ca2+ <-> Na+).
            MembraneDiffusionBasis.solution: WaterTAP-like, solution concentrations at the membrane faces.
            The membrane options require MembraneChargeModel.donnan.
            None (default): membrane_coion with MembraneChargeModel.donnan, else
            solution.
            """,
        ),
    )
    CONFIG.declare(
        "estimate_membrane_transport_properties",
        ConfigValue(
            default=True,
            domain=bool,
            description="Recompute membrane transport numbers and diffusivities from the inlet at initialization",
            doc="""
            If True, initialization fixes ion_trans_number_membrane and
            solute_diffusivity_membrane for every ion from ION_PROPERTIES and the inlet
            composition (calculate_membrane_transport_numbers), overwriting the values
            fixed by set_fixed_operation. Set False to supply your own values.
            """,
        ),
    )
    CONFIG.declare(
        "membrane_selectivity",
        ConfigValue(
            default=None,
            domain=_selectivity_dict,
            description="Specific counter-ion selectivity coefficients K_j of the membranes",
            doc="""
            {"cem": {ion: K}, "aem": {ion: K}} (or {(mem, ion): K}); ions not given
            have K = 1 (ideal Donnan partition). K_j multiplies the Donnan partition
            of ion j into the membrane, c_m,j = K_j * c_s,j * exp(-z_j phi_D), with the
            Donnan potential phi_D (dimensionless) set by membrane electroneutrality
            with the fixed charge (see build_membrane_phase), so the
            membrane prefers ions with larger K_j; only ratios within a membrane
            matter. With MembraneChargeModel.none it multiplies selectivity_ref in the
            fixed transport numbers. The values fix membrane_selectivity_coefficient
            (Donnan), which can also be changed after build or fitted to a measured
            permselectivity with fit_membrane_selectivity.
            """,
        ),
    )
    CONFIG.declare(
        "ref_cation",
        ConfigValue(
            default="Na_+",
            domain=str,
            description="Reference counter-ion of the CEM for the fixed transport numbers",
            doc="""
            Cation that the CEM selectivities (ION_PROPERTIES selectivity_ref times
            membrane_selectivity) are taken relative to in
            calculate_membrane_transport_numbers. If the feed has none of it, the most
            abundant cation (by charge equivalents) is used instead.
            """,
        ),
    )
    CONFIG.declare(
        "ref_anion",
        ConfigValue(
            default="Cl_-",
            domain=str,
            description="Reference counter-ion of the AEM for the fixed transport numbers",
            doc="""
            Anion that the AEM selectivities are taken relative to in
            calculate_membrane_transport_numbers. If the feed has none of it, the most
            abundant anion (by charge equivalents) is used instead.
            """,
        ),
    )

    def build(self):
        super().build()
        self._resolve_config()

        if self.config.add_splitter:

            self.splitter = SplitterPhUnit(
                default_property_package=self.config.default_property_package,
                outlet_ports=["splitter_outlet_diluate", "splitter_outlet_concentrate"],
                splitter_initialization_guess=0.5,
                track_pE=self.config.track_pE,
            )
            self.splitter.splitter.mixed_state[0].flow_vol_phase
            self.splitter.splitter.mixed_state[0].conc_mass_phase_comp
            self.splitter.splitter.mixed_state[0].flow_mass_phase_comp
            inlet_vars = {"pH": self.splitter.splitter.pH}
            if self.config.track_pE:
                inlet_vars["pE"] = self.splitter.splitter.pE
            self.register_port(
                "inlet", self.splitter.splitter.find_component("inlet"), inlet_vars
            )

        else:
            # two independent inlets (inlet_diluate, inlet_concentrate), each with
            # its own pH (and pE); see the add_splitter option
            self.inlet_pH = Var(
                ["diluate", "concentrate"],
                initialize=7,
                units=pyunits.dimensionless,
                bounds=(0, 14),
                doc="pH of the diluate and concentrate channel inlets",
            )
            if self.config.track_pE:
                self.inlet_pE = Var(
                    ["diluate", "concentrate"],
                    initialize=0,
                    units=pyunits.dimensionless,
                    bounds=(None, None),
                    doc="pE of the diluate and concentrate channel inlets",
                )

        self.unit = Electrodialysis1D(**self.get_ed_config())
        # with the Sherwood film thickness i_lim follows from the film (build_dl_thickness)
        if (
            self.config.dl_thickness_method == DLThicknessMethod.watertap
            and self.unit.config.limiting_current_density_method
            == LimitingCurrentDensityMethod.Empirical
        ):
            self.build_empirical_limiting_current()

        add_object_reference(self, "length_domain", self.unit.diluate.length_domain)

        self.build_performance_metrics()

        for cv in ["diluate", "concentrate"]:
            blk = self.unit.find_component(cv)
            blk.properties[0, 0].conc_mass_phase_comp
            blk.properties[0, 0].conc_mol_phase_comp
            blk.pH = Var(
                initialize=7,
                units=pyunits.dimensionless,
                bounds=(0, 14),
                doc=f"pH of the {cv} outlet stream",
            )
            # outlets keep the feed pH; with PHModel.equilibrium this holds only until
            # the Reaktoro pH blocks take over (activate_ph_model)
            blk.eq_pH = Constraint(expr=blk.pH == self._inlet_pH(cv))

            outlet_vars = {"pH": blk.pH}
            if self.config.track_pE:
                blk.pE = Var(
                    initialize=0,
                    units=pyunits.dimensionless,
                    bounds=(None, None),
                    doc=f"pE of the {cv} outlet stream",
                )
                blk.eq_pE = Constraint(expr=blk.pE == self._inlet_pE(cv))
                outlet_vars["pE"] = blk.pE

            # with the splitter the channel inlets are fed internally
            inlet_vars = None
            if not self.config.add_splitter:
                inlet_vars = {"pH": self.inlet_pH[cv]}
                if self.config.track_pE:
                    inlet_vars["pE"] = self.inlet_pE[cv]
            self.register_port(
                f"inlet_{cv}", self.unit.find_component(f"inlet_{cv}"), inlet_vars
            )
            self.register_port(
                f"outlet_{cv}", self.unit.find_component(f"outlet_{cv}"), outlet_vars
            )

        if self.config.add_splitter:
            self.splitter_to_diluate = Arc(
                source=self.splitter.splitter.splitter_outlet_diluate,
                destination=self.unit.inlet_diluate,
            )
            self.splitter_to_concentrate = Arc(
                source=self.splitter.splitter.splitter_outlet_concentrate,
                destination=self.unit.inlet_concentrate,
            )

        # ---- interface electroneutrality, surface charge, and scaling ----
        unit = self.unit
        if not unit.config.has_Nernst_diffusion_layer:
            raise ConfigurationError(
                "MultiCompEDUnit requires has_Nernst_diffusion_layer=True "
                "in the ED options (it uses dl_thickness_x and conc_mem_surf_mol_x)."
            )
        self._t0 = unit.flowsheet().time.first()
        self._x_out = self.length_domain.last()
        self._F = Constants.faraday_constant
        self._R = Constants.gas_constant

        # the membrane phase must be built before the expressions below, which use
        # _membrane_trans_number / _membrane_diffusion_conc
        if self.config.membrane_charge_model == MembraneChargeModel.donnan:
            self.build_membrane_phase()
        if self.config.dl_thickness_method == DLThicknessMethod.sherwood:
            self.build_dl_thickness()
        if self.config.electroneutral_membrane_diffusion:
            self.build_electroneutral_mass_transfer()
        if (
            self.config.interface_concentration_model
            == InterfaceConcentrationModel.ion_specific
        ):
            self.build_ion_specific_interface()
        if self.config.potential_model == PotentialModel.model:
            self.build_potential_model()
        if self.config.membrane_resistance_model == MembraneResistanceModel.composition:
            self.build_membrane_resistance()
        if self.config.add_reaktoro_chemistry:
            self.build_scaling_constraints()
            self.build_interface_composition()
            self.add_reaktoro_chemistry()
            if self.config.ph_model == PHModel.equilibrium:
                self.build_ph_blocks()
        if self.config.add_hardness:
            self.build_hardness()

        # reporting expressions; they use the membrane phase and back-diffusion above
        self.build_mass_transfer_diagnostics()
        self.check_mobility_data()

    def get_ed_config(self):
        """
        Get ED config and override with user config options if provided
        """
        ed_dict = dict(
            property_package=self.config.default_property_package,
            has_Nernst_diffusion_layer=True,
            finite_elements=20,
            pressure_drop_method=PressureDropMethod.none,
            friction_factor_method=FrictionFactorMethod.fixed,
            hydraulic_diameter_method=HydraulicDiameterMethod.conventional,
            operation_mode=ElectricalOperationMode.Constant_Voltage,
            limiting_current_density_method=LimitingCurrentDensityMethod.Empirical,
            has_nonohmic_potential_membrane=True,
        )
        if self.config.ed_options_dict is not None:
            ed_dict.update(self.config.ed_options_dict)
        return ed_dict

    def set_fixed_operation(self):
        """
        Fix the base stack design (WaterTAP electrodialysis_1stack example), the
        membrane charge, and membrane transport properties for every ion.
        """
        if self.config.add_splitter:
            self.splitter.splitter.split_fraction[0, "splitter_outlet_diluate"].fix(0.5)

        # stack design and operation
        self.unit.voltage_applied.fix(5)
        if self.unit.find_component("limiting_current_coeff") is not None:
            # empirical limiting current, i_lim = a * v**b * sum(z c) (WaterTAP base ED1D values)
            self.unit.limiting_current_coeff.fix(25)
            self.unit.limiting_current_velocity_exponent.fix(0.5)
        self.unit.membrane_areal_resistance_coef["cem"].fix(0)
        self.unit.membrane_areal_resistance_coef["aem"].fix(0)
        self.unit.spacer_porosity.fix(1)
        self.unit.spacer_conductivity_coefficient.fix(1)

        self.unit.water_trans_number_membrane["cem"].fix(5.8)
        self.unit.water_trans_number_membrane["aem"].fix(4.3)
        self.unit.water_permeability_membrane["cem"].fix(2.16e-14)
        self.unit.water_permeability_membrane["aem"].fix(1.75e-14)
        self.unit.electrodes_resistance.fix(0)
        self.unit.cell_pair_num.fix(100)
        self.unit.current_utilization.fix(1)
        self.unit.channel_height.fix(2.7e-4)
        self.unit.membrane_areal_resistance["cem"].fix(1.89e-4)
        self.unit.membrane_areal_resistance["aem"].fix(1.77e-4)
        self.unit.cell_width.fix(0.1)
        self.unit.cell_length.fix(0.79)
        self.unit.membrane_thickness["aem"].fix(1.3e-4)
        self.unit.membrane_thickness["cem"].fix(1.3e-4)

        # membrane charge (magnitudes; the sign is applied in the model equations)
        # 4.8 mol/L ~ Ralex AMH-PES, X = 4.75 M (per volume of membrane water), from
        # Mubita et al., Sep. Purif. Technol. 292 (2022) 120944, Table 1; the same table
        # gives 4.52-8.70 M for other commercial membranes (Neosepta CMX 8.70, AMX 7.56)
        if self.config.membrane_charge_model == MembraneChargeModel.donnan:
            self.fixed_charge_concentration.fix(
                value(
                    pyunits.convert(
                        4.8 * pyunits.mol / pyunits.L,
                        to_units=pyunits.mol / pyunits.m**3,
                    )
                )
            )

        # membrane transport numbers and diffusivities for every ion; recomputed from
        # the actual inlet at initialization if estimate_membrane_transport_properties
        self.calculate_membrane_transport_numbers()
        # neutral solutes (e.g. silica) are not carried by current; their membrane
        # diffusivity is unknown for most membranes, so default to no transport.
        # WaterTAP bounds the variable at (1e-16, 1e-6); lower the bound so 0 is valid.
        for (mem, j), dvar in self.unit.solute_diffusivity_membrane.items():
            if j not in self.unit.ion_set and not dvar.fixed:
                dvar.setlb(0)
                dvar.fix(0)

    def get_inlet_conc_ppm(self):
        """
        Get inlet ion concentrations (mg/L) from the splitter mixed state (or, without a
        splitter, the diluate inlet), or None if not available yet (e.g. before the
        inlet has been propagated).
        """
        if self.config.add_splitter:
            state = self.splitter.splitter.mixed_state[0]
        else:
            state = self.unit.diluate.properties[0, self.length_domain.first()]
        conc = {}
        for j in self.unit.ion_set:
            v = state.conc_mass_phase_comp["Liq", j].value
            if v is None:
                return None
            conc[j] = value(
                pyunits.convert(
                    v * pyunits.kg / pyunits.m**3, to_units=pyunits.mg / pyunits.L
                )
            )
        return conc

    def calculate_membrane_transport_numbers(
        self, concentrations=None, selectivity=True
    ):
        """
        Compute and fix membrane transport numbers and membrane-phase diffusivities.

        Transport numbers follow from selectivity coefficients
        (``ION_PROPERTIES[ion]["selectivity_ref"]``) relative to a reference counter-ion,
        set by the ``ref_cation`` and ``ref_anion`` config options: for the CEM

            t_ref = 1 / (1 + sum_j K_j z_j c_j / (z_ref c_ref)),   t_j = t_ref K_j z_j c_j / (z_ref c_ref)

        and likewise for the AEM with ``ref_anion``; co-ions get 0. Here K_j is
        ``selectivity_ref`` times the membrane's specific selectivity coefficient
        (``membrane_selectivity``, default 1) relative to that of the reference ion.
        Membrane-phase diffusivities are
        ``ION_PROPERTIES[ion]["membrane_diffusion_coefficient"]``.
        Fixes ``unit.ion_trans_number_membrane`` and ``unit.solute_diffusivity_membrane``
        for every ion and sets their scaling factors.

        With MembraneTransportNumbers.donnan the model takes its transport numbers
        from the membrane phase (``membrane_trans_number_x``). These fixed (nominal)
        values then enter only WaterTAP's own equations that this block swaps out
        (mass transfer, polarization, potentials), i.e. they only seed the
        initialization, and the solved model does not depend on ``selectivity_ref``.

        Args:
            concentrations: dict {ion: concentration in mg/L}; default is the inlet
                composition (or 1 mg/L of each ion if the inlet has no values yet).
            selectivity: use selectivity_ref and membrane_selectivity (True, default)
                or equal selectivities, K_j = 1 and t_j proportional to z_j c_j (False).

        Returns:
            dict with 'cem' and 'aem' transport numbers and 'D_m_si' diffusivities (m2/s).
        """
        unit = self.unit
        ions = list(unit.ion_set)
        missing = [j for j in ions if j not in ION_PROPERTIES]
        if missing:
            raise ConfigurationError(
                f"No membrane data in ION_PROPERTIES for {missing}. Add them to "
                "ION_PROPERTIES, or set estimate_membrane_transport_properties=False and "
                "fix ion_trans_number_membrane / solute_diffusivity_membrane yourself."
            )
        if concentrations is None:
            concentrations = self.get_inlet_conc_ppm() or {j: 1.0 for j in ions}
        # mg/L -> mol/m3 (only ratios of these are used below)
        conc = {
            j: value(
                pyunits.convert(
                    concentrations[j]
                    * pyunits.mg
                    / pyunits.L
                    / (ION_PROPERTIES[j]["molar_mass"] * pyunits.g / pyunits.mol),
                    to_units=pyunits.mol / pyunits.m**3,
                )
            )
            for j in ions
        }

        result = {"D_m_si": {}}
        refs = [("cem", self.config.ref_cation, 1), ("aem", self.config.ref_anion, -1)]
        for mem, ref, sign in refs:
            counter = [j for j in ions if ION_PROPERTIES[j]["charge"] * sign > 0]
            if ref not in counter or conc[ref] <= 0:
                # e.g. a Li/Mg brine without Na+: use the most abundant counter-ion
                # (selectivity_ref values are taken relative to it below)
                present = [j for j in counter if conc[j] > 0]
                if not present:
                    raise ConfigurationError(
                        f"No counter-ion of the {mem.upper()} with a positive "
                        "concentration."
                    )
                ref = max(
                    present, key=lambda j: abs(ION_PROPERTIES[j]["charge"]) * conc[j]
                )
            z_ref = abs(ION_PROPERTIES[ref]["charge"])

            def ratio(j):
                return abs(ION_PROPERTIES[j]["charge"]) * conc[j] / (z_ref * conc[ref])

            def sel(j):
                if not selectivity:
                    return 1.0
                return (
                    ION_PROPERTIES[j]["selectivity_ref"]
                    * self.selectivity_coefficient(mem, j)
                    / (
                        ION_PROPERTIES[ref]["selectivity_ref"]
                        * self.selectivity_coefficient(mem, ref)
                    )
                )

            others = [j for j in counter if j != ref]
            t_ref = 1.0 / (1.0 + sum(sel(j) * ratio(j) for j in others))
            t = {j: 0.0 for j in ions}
            t[ref] = round(t_ref, 4)
            for j in others:
                t[j] = round(t_ref * sel(j) * ratio(j), 4)
            result[mem] = t

        for j in ions:
            result["D_m_si"][j] = (
                ION_PROPERTIES[j]["membrane_diffusion_coefficient"] * 1e-10
            )
        for mem in unit.membrane_set:
            for j in ions:
                tvar = unit.ion_trans_number_membrane[mem, j]
                tvar.fix(result[mem][j])
                iscale.set_scaling_factor(
                    tvar, 1 / result[mem][j] if result[mem][j] else 1
                )
                dvar = unit.solute_diffusivity_membrane[mem, j]
                dvar.fix(result["D_m_si"][j])
                iscale.set_scaling_factor(dvar, 1 / result["D_m_si"][j])
        return result

    def selectivity_coefficient(self, mem, j):
        """
        Specific selectivity coefficient K_j of ion j in membrane mem: the value of
        membrane_selectivity_coefficient (Donnan) or of the membrane_selectivity
        option, 1 if not given.
        """
        if self.find_component("membrane_selectivity_coefficient") is not None:
            return value(self.membrane_selectivity_coefficient[mem, j])
        return (self.config.membrane_selectivity or {}).get((mem, j), 1.0)

    def fit_membrane_selectivity(
        self, mem, ion, ref_ion, P, conc_mol_m3, fix=True, update_transport=True
    ):
        """
        Set K of ``ion`` in membrane ``mem`` so the model reproduces a measured
        permselectivity ``P`` = (J_ion/c_ion)/(J_ref/c_ref) against ``ref_ion``.

        The fit is for the Donnan membrane phase in equilibrium with the reference
        solution ``conc_mol_m3`` ({ion: mol/m3}, charge balanced; the test solution
        of the measurement), i.e. without concentration polarization: P should come
        from a measurement at low current density in a well-mixed cell. With the
        Donnan transport numbers tbar_j ~ z_j^2 Dbar_j cbar_j,

            P = z_A Dbar_A K_A exp(-z_A y_D) / (z_B Dbar_B K_B exp(-z_B y_D)),

        where y_D depends on K_A through the membrane electroneutrality; both are
        solved together. K of ``ref_ion`` and of every other ion is kept.

        Args:
            mem: "cem" or "aem".
            ion, ref_ion: counter-ions of ``mem`` (A and B above).
            P: measured permselectivity of ion over ref_ion (molar flux basis).
            conc_mol_m3: reference solution composition, mol/m3.
            fix: fix membrane_selectivity_coefficient[mem, ion] to the result.
            update_transport: recompute the nominal (fixed) transport numbers.

        Returns:
            K of ``ion``.
        """
        if self.config.membrane_charge_model != MembraneChargeModel.donnan:
            raise ConfigurationError(
                "fit_membrane_selectivity requires MembraneChargeModel.donnan; with "
                "fixed transport numbers set the membrane_selectivity option."
            )
        for j in (ion, ref_ion):
            if not self._is_counter_ion(mem, j):
                raise ConfigurationError(f"{j} is not a counter-ion of the {mem}")
        X = value(self.fixed_charge_concentration[mem])
        D = {
            j: value(self.unit.solute_diffusivity_membrane[mem, j]) for j in conc_mol_m3
        }
        z = {j: value(self._z(j)) for j in conc_mol_m3}
        K = {j: self.selectivity_coefficient(mem, j) for j in conc_mol_m3}
        zA, zB = z[ion], z[ref_ion]

        def K_ion(y):
            return (
                P
                * zB
                * D[ref_ion]
                * K[ref_ion]
                / (zA * D[ion])
                * math.exp((zA - zB) * y)
            )

        def residual(y):
            k = dict(K, **{ion: K_ion(y)})
            return (
                sum(
                    z[j] * k[j] * c * math.exp(-z[j] * y)
                    for j, c in conc_mol_m3.items()
                )
                - MEM_SIGN[mem] * X
            )

        # residual is monotonic in y; bracket on the side of the fixed-charge sign
        lo, hi = (-40.0, 0.0) if mem == "cem" else (0.0, 40.0)
        if residual(lo) * residual(hi) > 0:
            raise ValueError("fit_membrane_selectivity: no Donnan solution found")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if residual(lo) * residual(mid) <= 0:
                hi = mid
            else:
                lo = mid
        k = K_ion(0.5 * (lo + hi))
        if fix:
            self.membrane_selectivity_coefficient[mem, ion].fix(k)
            if update_transport:
                self.calculate_membrane_transport_numbers()
        return k

    def membrane_permselectivity(self, mem, ion, ref_ion, conc_mol_m3):
        """
        Permselectivity (J_ion/c_ion)/(J_ref/c_ref) the Donnan membrane phase gives
        in equilibrium with ``conc_mol_m3`` (no polarization); the inverse of
        fit_membrane_selectivity.
        """
        X = value(self.fixed_charge_concentration[mem])
        z = {j: value(self._z(j)) for j in conc_mol_m3}
        K = {j: self.selectivity_coefficient(mem, j) for j in conc_mol_m3}
        D = {
            j: value(self.unit.solute_diffusivity_membrane[mem, j]) for j in conc_mol_m3
        }

        def residual(y):
            return (
                sum(
                    z[j] * K[j] * c * math.exp(-z[j] * y)
                    for j, c in conc_mol_m3.items()
                )
                - MEM_SIGN[mem] * X
            )

        lo, hi = (-40.0, 0.0) if mem == "cem" else (0.0, 40.0)
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if residual(lo) * residual(mid) <= 0:
                hi = mid
            else:
                lo = mid
        y = 0.5 * (lo + hi)
        zA, zB = z[ion], z[ref_ion]
        return (zA * D[ion] * K[ion] * math.exp(-zA * y)) / (
            zB * D[ref_ion] * K[ref_ion] * math.exp(-zB * y)
        )

    def build_membrane_phase(self):
        """
        Donnan membrane phase at the four membrane faces
        """
        unit = self.unit
        ions = unit.config.property_package.ion_set
        time = unit.flowsheet().time
        mems = unit.membrane_set

        self.membrane_face_set = Set(
            dimen=2,
            initialize=[(m, s) for m in mems for s in unit.electrode_side_set],
            ordered=True,
        )
        # default is 4.8 mol/L (Mubita et al. 2022)
        default_fc_conc = value(
            pyunits.convert(
                4.8 * pyunits.mol / pyunits.L,
                to_units=pyunits.mol / pyunits.m**3,
            )
        )
        self.fixed_charge_concentration = Var(
            mems,
            initialize=default_fc_conc,
            bounds=(0, None),
            units=pyunits.mol / pyunits.m**3,
            doc="Magnitude of the fixed charge concentration per volume of membrane water (CEM negative, AEM positive)",
        )

        self.donnan_potential_dimensionless = Var(
            self.membrane_face_set,
            time,
            self.length_domain,
            initialize=lambda b, mem, side, t, x: -2 if mem == "cem" else 2,
            bounds=lambda b, mem, side, t, x: (-30, 0) if mem == "cem" else (0, 30),
            units=pyunits.dimensionless,
            doc="Donnan potential F*(phi_membrane - phi_solution)/RT at a membrane face",
        )
        self.conc_membrane_mol = Var(
            self.membrane_face_set,
            time,
            self.length_domain,
            ions,
            initialize=1,
            bounds=(0, None),
            units=pyunits.mol / pyunits.m**3,
            doc="Membrane-phase ion concentration at a membrane face",
        )

        sel = self.config.membrane_selectivity or {}
        self.membrane_selectivity_coefficient = Var(
            mems,
            ions,
            initialize=lambda b, mem, j: sel.get((mem, j), 1.0),
            bounds=(1e-8, None),
            units=pyunits.dimensionless,
            doc="Specific selectivity coefficient K_j of the Donnan partition (1 = ideal)",
        )
        self.membrane_selectivity_coefficient.fix()

        @self.Expression(self.membrane_face_set, time, self.length_domain, ions)
        def conc_membrane_donnan(b, mem, side, t, x, j):
            return (
                b.membrane_selectivity_coefficient[mem, j]
                * unit.conc_mem_surf_mol_x[mem, side, t, x, j]
                * exp(-self._z(j) * b.donnan_potential_dimensionless[mem, side, t, x])
            )

        @self.Constraint(self.membrane_face_set, time, self.length_domain)
        def eq_donnan_electroneutrality(b, mem, side, t, x):
            return (
                sum(
                    self._z(j) * b.conc_membrane_donnan[mem, side, t, x, j]
                    for j in ions
                )
                == MEM_SIGN[mem] * b.fixed_charge_concentration[mem]
            )

        @self.Constraint(self.membrane_face_set, time, self.length_domain, ions)
        def eq_conc_membrane(b, mem, side, t, x, j):
            return (
                b.conc_membrane_mol[mem, side, t, x, j]
                == b.conc_membrane_donnan[mem, side, t, x, j]
            )

        @self.Expression(self.membrane_face_set, time, self.length_domain)
        def donnan_potential(b, mem, side, t, x):
            T = self._bulk_props(mem, side, t, x).temperature
            return pyunits.convert(
                b.donnan_potential_dimensionless[mem, side, t, x]
                * self._R
                * T
                / self._F,
                to_units=pyunits.mV,
            )

        @self.Expression(self.membrane_face_set, time, self.length_domain)
        def membrane_pH_shift(b, mem, side, t, x):
            """pH inside the membrane minus pH of the adjacent solution = y_D / ln(10)"""
            return b.donnan_potential_dimensionless[mem, side, t, x] / math.log(10)

        @self.Expression(self.membrane_face_set, time, self.length_domain)
        def membrane_face_conductance(b, mem, side, t, x):
            """Sum_j z_j^2 Dbar_j cbar_j at a membrane face (Nernst-Einstein
            conductivity divided by F^2/RT)"""
            return sum(
                self._z(j) ** 2
                * unit.solute_diffusivity_membrane[mem, j]
                * b.conc_membrane_mol[mem, side, t, x, j]
                for j in ions
            )

        @self.Expression(mems, time, self.length_domain)
        def membrane_conductance_logmean(b, mem, t, x):
            """Log mean of membrane_face_conductance over the two faces: the
            conductance of the membrane with linear concentration profiles"""
            return _log_mean(
                b.membrane_face_conductance[mem, "anode_right", t, x],
                b.membrane_face_conductance[mem, "cathode_left", t, x],
            )

        @self.Expression(mems, time, self.length_domain)
        def membrane_diffusion_potential(b, mem, t, x):
            """Diffusion part of the potential drop inside the membrane from its
            anode-side to its cathode-side face (dimensionless, F*dpsi/RT), linear
            concentration profiles"""
            return (
                sum(
                    self._z(j)
                    * unit.solute_diffusivity_membrane[mem, j]
                    * (
                        b.conc_membrane_mol[mem, "cathode_left", t, x, j]
                        - b.conc_membrane_mol[mem, "anode_right", t, x, j]
                    )
                    for j in ions
                )
                / b.membrane_conductance_logmean[mem, t, x]
            )

        if self.config.membrane_transport_numbers == MembraneTransportNumbers.donnan:
            self.membrane_trans_number_x = Var(
                mems,
                time,
                self.length_domain,
                ions,
                initialize=0.5,  # computed from the Donnan composition at initialization
                bounds=(0, 1),
                units=pyunits.dimensionless,
                doc="Membrane transport numbers from the local membrane-phase composition",
            )

            @self.Expression(mems, time, self.length_domain, ions)
            def membrane_conduction_term(b, mem, t, x, j):
                """z^2 * Dbar * cbar on the upwind face (Nernst-Einstein conductivity share)"""
                return (
                    self._z(j) ** 2
                    * unit.solute_diffusivity_membrane[mem, j]
                    * b.conc_membrane_mol[mem, self._upwind_face(mem, j), t, x, j]
                )

            @self.Constraint(mems, time, self.length_domain, ions)
            def eq_membrane_trans_number(b, mem, t, x, j):
                return (
                    b.membrane_trans_number_x[mem, t, x, j]
                    * sum(b.membrane_conduction_term[mem, t, x, k] for k in ions)
                    == b.membrane_conduction_term[mem, t, x, j]
                )

    def initialize_membrane_phase(self):
        unit = self.unit
        ions = unit.config.property_package.ion_set
        for mem, side in self.membrane_face_set:
            X = value(self.fixed_charge_concentration[mem])
            for t in unit.flowsheet().time:
                for x in self.length_domain:
                    # 1:1-electrolyte Donnan solution as the initial guess
                    c = max(
                        0.5
                        * sum(
                            abs(value(self._z(j)))
                            * value(unit.conc_mem_surf_mol_x[mem, side, t, x, j])
                            for j in ions
                        ),
                        1e-6,
                    )
                    c_counter = X / 2 + math.sqrt(X**2 / 4 + c**2)
                    y = self.donnan_potential_dimensionless[mem, side, t, x]
                    y.set_value(-MEM_SIGN[mem] * math.log(c_counter / c))
                    con = self.eq_donnan_electroneutrality[mem, side, t, x]
                    iscale.constraint_scaling_transform(con, 1 / X)
                    calculate_variable_from_constraint(y, con)
                    for j in ions:
                        cvar = self.conc_membrane_mol[mem, side, t, x, j]
                        ccon = self.eq_conc_membrane[mem, side, t, x, j]
                        calculate_variable_from_constraint(cvar, ccon)
                        sf = 1 / max(value(cvar), 1e-3)
                        iscale.set_scaling_factor(cvar, sf)
                        iscale.constraint_scaling_transform(ccon, sf)
                    iscale.set_scaling_factor(y, 1)

        if self.config.membrane_transport_numbers == MembraneTransportNumbers.donnan:
            for (mem, t, x, j), tvar in self.membrane_trans_number_x.items():
                con = self.eq_membrane_trans_number[mem, t, x, j]
                total = value(
                    sum(self.membrane_conduction_term[mem, t, x, k] for k in ions)
                )
                iscale.constraint_scaling_transform(con, 1 / max(total, 1e-20))
                calculate_variable_from_constraint(tvar, con)
                iscale.set_scaling_factor(tvar, 1 / max(value(tvar), 1e-2))

    def check_bulk_charge_balance(self, tol=0.01):
        """
        Raise an InitializationError if the inlet composition is not electroneutral
        within ``tol`` (net charge relative to total equivalents). Returns the
        relative imbalance.
        """
        unit = self.unit
        props = unit.diluate.properties[self._t0, self.length_domain.first()]
        ions = unit.config.property_package.ion_set
        net = sum(
            value(self._z(j)) * value(props.conc_mol_phase_comp["Liq", j]) for j in ions
        )
        total = sum(
            abs(value(self._z(j))) * value(props.conc_mol_phase_comp["Liq", j])
            for j in ions
        )
        imbalance = net / max(total, 1e-12)
        if abs(imbalance) > tol:
            raise InitializationError(
                f"{self.name}: inlet charge imbalance is {imbalance:.1%} of total "
                "equivalents. The stack and interface models need an electroneutral "
                "feed. Charge balance it, e.g. with MultiCompFeed("
                "reconcile_using_reaktoro=True, and reconcile_carbonate_species=True "
                "if the feed carries CO2)."
            )
        return imbalance

    def check_mobility_data(self, tol=0.1, temperature=298.15):
        """
        Warn if the property package's electrical mobilities depart from the Einstein
        relation u_j = |z_j| F D_j / RT by more than ``tol`` (relative).

        MCAS takes the solution conductivity and the bulk transport numbers from these
        mobilities (kappa = F sum |z_j| u_j c_j, t_j ~ |z_j| u_j c_j), so a mobility
        given as F D / RT for a divalent ion halves its transport number. Returns
        {ion: relative deviation} for the ions that have both data.
        """
        params = self.config.default_property_package
        cfg = params.config
        try:
            from watertap.property_models.multicomp_aq_sol_prop_pack import (
                ElectricalMobilityCalculation,
            )

            if cfg.elec_mobility_calculation != ElectricalMobilityCalculation.none:
                return {}
        except (ImportError, AttributeError):
            pass
        mobility = getattr(cfg, "elec_mobility_data", None) or {}
        diffusivity = getattr(cfg, "diffusivity_data", None) or {}
        f_rt = value(self._F / (self._R * temperature * pyunits.K))
        deviation, bad = {}, []
        for j in params.ion_set:
            key = ("Liq", j)
            if key not in mobility or key not in diffusivity:
                continue
            einstein = abs(value(params.charge_comp[j])) * diffusivity[key] * f_rt
            deviation[j] = mobility[key] / einstein - 1
            if abs(deviation[j]) > tol:
                bad.append(
                    f"{j} {mobility[key]:.3g} vs {einstein:.3g} ({deviation[j]:+.0%})"
                )
        if bad:
            _log.warning(
                f"{self.name}: electrical mobility data differ from |z| F D / RT "
                f"(Einstein relation at {temperature} K): {'; '.join(bad)}. MCAS takes "
                "the conductivity and bulk transport numbers from the mobilities."
            )
        return deviation

    def build_empirical_limiting_current(self):
        """
        Replace WaterTAP's Empirical limiting-current equation, whose coefficients are
        immutable Params, with one using fixed (adjustable) variables:

            i_lim(x) = a * (v_dil(x) / (1 m/s))**b * sum_cations z_j c_j(x)

        a = ``limiting_current_coeff`` (WaterTAP: 25), b =
        ``limiting_current_velocity_exponent`` (WaterTAP: 0.5). Both are built on the
        stack block (so WaterTAP's initialization includes them) and fixed in
        set_fixed_operation; refit them to a measured limiting current.
        """
        unit = self.unit
        unit.limiting_current_coeff = Var(
            initialize=25,
            bounds=(0, None),
            units=pyunits.coulomb * pyunits.m / pyunits.mol / pyunits.s,
            doc="Coefficient a of the empirical limiting current density "
            "i_lim = a * (v / 1 m/s)**b * sum(z c)",
        )
        unit.limiting_current_velocity_exponent = Var(
            initialize=0.5,
            bounds=(0, 2),
            units=pyunits.dimensionless,
            doc="Velocity exponent b of the empirical limiting current density",
        )

        @unit.Constraint(unit.flowsheet().time, unit.diluate.length_domain)
        def eq_current_dens_lim_x_adjustable(b, t, x):
            v_ref = 1 * pyunits.m / pyunits.s
            return b.current_dens_lim_x[t, x] == b.limiting_current_coeff * (
                b.velocity_diluate[t, x] / v_ref
            ) ** b.limiting_current_velocity_exponent * sum(
                b.config.property_package.charge_comp[j]
                * b.diluate.properties[t, x].conc_mol_phase_comp["Liq", j]
                for j in b.cation_set
            )

        unit.eq_current_dens_lim_x.deactivate()

    def build_dl_thickness(self):
        """
        Film thickness from a spacer-channel Sherwood correlation, one per channel
        and node, on both membrane faces of the channel:

            delta = d_h / Sh,   Sh = A * Re**b * Sc**(1/3),
            Re = rho v d_h / mu,   Sc = mu / (rho D)

        v is the channel velocity at the node, d_h the stack's hydraulic diameter
        (WaterTAP's ``hydraulic_diameter`` if it is built, else the conventional
        2 h W eps / (h + W)), and D the molar-weighted harmonic mean of the ion
        diffusivities, which is the salt (ambipolar) diffusivity for a single
        electrolyte. A = ``sherwood_coeff`` (0.29) and b = ``sherwood_re_exponent``
        (0.5), the spacer-channel correlation WaterTAP uses for its Theoretical
        limiting current; both are fixed and can be refit.

        The limiting current density is that of an ideal CEM with the diluate film:

            i_lim = F D sum_cations z_j c_j / (delta_dil (1 - sum_cations t_j))

        It replaces WaterTAP's limiting-current equation. With the ion-specific
        interface model it is only used for reporting (i/i_lim), the osmotic term
        of WaterTAP's water transport, and surfaces that keep the uniform
        polarization.
        """
        unit = self.unit
        time = unit.flowsheet().time
        ions = unit.config.property_package.ion_set
        self.channel_set = Set(initialize=["diluate", "concentrate"], ordered=True)
        velocity = {
            "diluate": unit.velocity_diluate,
            "concentrate": unit.velocity_concentrate,
        }

        self.sherwood_coeff = Var(
            initialize=0.29,
            bounds=(0, None),
            units=pyunits.dimensionless,
            doc="Coefficient A of the film correlation Sh = A Re**b Sc**(1/3)",
        )
        self.sherwood_re_exponent = Var(
            initialize=0.5,
            bounds=(0, 2),
            units=pyunits.dimensionless,
            doc="Reynolds exponent b of the film correlation Sh = A Re**b Sc**(1/3)",
        )
        self.sherwood_coeff.fix()
        self.sherwood_re_exponent.fix()

        if unit.find_component("hydraulic_diameter") is not None:
            add_object_reference(self, "hydraulic_diameter", unit.hydraulic_diameter)
        else:
            self.hydraulic_diameter = Expression(
                expr=2
                * unit.channel_height
                * unit.cell_width
                * unit.spacer_porosity
                / (unit.channel_height + unit.cell_width),
                doc="Hydraulic diameter of a channel, 2 h W eps / (h + W)",
            )

        @self.Expression(self.channel_set, time, self.length_domain)
        def channel_diffusivity(b, ch, t, x):
            """Molar-weighted harmonic mean ion diffusivity (salt diffusivity of a
            single electrolyte)"""
            props = getattr(unit, ch).properties[t, x]
            return sum(props.conc_mol_phase_comp["Liq", j] for j in ions) / sum(
                props.conc_mol_phase_comp["Liq", j] / props.diffus_phase_comp["Liq", j]
                for j in ions
            )

        @self.Expression(self.channel_set, time, self.length_domain)
        def channel_reynolds(b, ch, t, x):
            props = getattr(unit, ch).properties[t, x]
            return (
                props.dens_mass_phase["Liq"]
                * velocity[ch][t, x]
                * b.hydraulic_diameter
                / props.visc_d_phase["Liq"]
            )

        @self.Expression(self.channel_set, time, self.length_domain)
        def channel_schmidt(b, ch, t, x):
            props = getattr(unit, ch).properties[t, x]
            return props.visc_d_phase["Liq"] / (
                props.dens_mass_phase["Liq"] * b.channel_diffusivity[ch, t, x]
            )

        @self.Expression(self.channel_set, time, self.length_domain)
        def channel_sherwood(b, ch, t, x):
            return (
                b.sherwood_coeff
                * b.channel_reynolds[ch, t, x] ** b.sherwood_re_exponent
                * b.channel_schmidt[ch, t, x] ** (1 / 3)
            )

        @self.Constraint(
            unit.membrane_set, unit.electrode_side_set, time, self.length_domain
        )
        def eq_dl_thickness_sherwood(b, mem, side, t, x):
            ch = self._channel(mem, side)
            return (
                unit.dl_thickness_x[mem, side, t, x]
                == b.hydraulic_diameter / b.channel_sherwood[ch, t, x]
            )

        @self.Constraint(time, self.length_domain)
        def eq_current_dens_lim_x_sherwood(b, t, x):
            props = unit.diluate.properties[t, x]
            t_cations = sum(
                props.trans_num_phase_comp["Liq", j] for j in unit.cation_set
            )
            return unit.current_dens_lim_x[t, x] == self._F * b.channel_diffusivity[
                "diluate", t, x
            ] * sum(
                self._z(j) * props.conc_mol_phase_comp["Liq", j]
                for j in unit.cation_set
            ) / (
                unit.dl_thickness_x["cem", DIL_SIDE["cem"], t, x] * (1 - t_cations)
            )

        # WaterTAP's equations stay active through its own initialization;
        # activate_dl_thickness() swaps them out
        self.eq_dl_thickness_sherwood.deactivate()
        self.eq_current_dens_lim_x_sherwood.deactivate()

    def activate_dl_thickness(self):
        """
        Swap WaterTAP's film-thickness and limiting-current equations for the
        Sherwood film (build_dl_thickness)
        """
        unit = self.unit
        for (mem, side, t, x), con in self.eq_dl_thickness_sherwood.items():
            unit.eq_dl_thickness[mem, side, t, x].deactivate()
            con.activate()
            var = unit.dl_thickness_x[mem, side, t, x]
            calculate_variable_from_constraint(var, con)
            sf = 1 / max(value(var), 1e-8)
            iscale.set_scaling_factor(var, sf)
            iscale.constraint_scaling_transform(con, sf)
        for con in self._watertap_limiting_current_constraints():
            con.deactivate()
        for (t, x), con in self.eq_current_dens_lim_x_sherwood.items():
            con.activate()
            var = unit.current_dens_lim_x[t, x]
            calculate_variable_from_constraint(var, con)
            sf = 1 / max(value(var), 1e-6)
            iscale.set_scaling_factor(var, sf)
            iscale.constraint_scaling_transform(con, sf)
        self.check_dl_thickness()

    def deactivate_dl_thickness(self):
        """Revert to WaterTAP's film-thickness and limiting-current equations"""
        unit = self.unit
        for (mem, side, t, x), con in self.eq_dl_thickness_sherwood.items():
            unit.eq_dl_thickness[mem, side, t, x].activate()
            con.deactivate()
        for con in self._watertap_limiting_current_constraints():
            con.activate()
        self.eq_current_dens_lim_x_sherwood.deactivate()

    def check_dl_thickness(self):
        """
        Warn where the two films of a channel add up to more than the channel
        height; the correlation is then outside its range (developing boundary
        layers) and WaterTAP's bulk-resistance term (h - 2 delta) turns negative.
        Returns the largest (film sum / channel height).
        """
        unit = self.unit
        h = value(unit.channel_height)
        worst = 0.0
        for t in unit.flowsheet().time:
            for x in self.length_domain:
                for faces in (
                    [(m, CONC_SIDE[m]) for m in unit.membrane_set],
                    [(m, DIL_SIDE[m]) for m in unit.membrane_set],
                ):
                    total = sum(
                        value(unit.dl_thickness_x[m, s, t, x]) for m, s in faces
                    )
                    worst = max(worst, total / h)
        if worst >= 1:
            _log.warning(
                f"The diffusion layers of a channel add up to {worst:.2f} times the "
                "channel height; the film correlation is out of range (channel "
                "velocity too low)."
            )
        return worst

    def build_electroneutral_mass_transfer(self):
        unit = self.unit
        pkg = unit.config.property_package
        ions = pkg.ion_set
        time = unit.flowsheet().time
        # (membrane, surface facing concentrate, surface facing diluate)
        faces = {mem: (CONC_SIDE[mem], DIL_SIDE[mem]) for mem in unit.membrane_set}

        @self.Expression(unit.membrane_set, time, self.length_domain, ions)
        def membrane_diffusion_fick(b, mem, t, x, j):
            """Fickian back-diffusion through one membrane into the diluate, per cell pair (mol/s)"""
            conc_side, dil_side = faces[mem]
            return (
                unit.cell_width
                * unit.solute_diffusivity_membrane[mem, j]
                / unit.membrane_thickness[mem]
                * (
                    self._membrane_diffusion_conc(mem, conc_side, t, x, j)
                    - self._membrane_diffusion_conc(mem, dil_side, t, x, j)
                )
            )

        @self.Expression(unit.membrane_set, time, self.length_domain, ions)
        def membrane_diffusion_electroneutral(b, mem, t, x, j):
            """Back-diffusion with its net current cancelled by membrane-potential-driven migration"""
            net_charge = sum(
                self._z(k) * b.membrane_diffusion_fick[mem, t, x, k] for k in ions
            )
            return (
                b.membrane_diffusion_fick[mem, t, x, j]
                - self._membrane_trans_number(mem, t, x, j) / self._z(j) * net_charge
            )

        @self.Constraint(time, self.length_domain, ions)
        def eq_mass_transfer_term_diluate_electroneutral(b, t, x, j):
            migration = (
                -unit.cell_width
                * (
                    self._membrane_trans_number("cem", t, x, j)
                    - self._membrane_trans_number("aem", t, x, j)
                )
                * unit.current_utilization
                * unit.current_density_x[t, x]
                / (self._z(j) * self._F)
            )
            return unit.diluate.mass_transfer_term[
                t, x, "Liq", j
            ] == unit.cell_pair_num * (
                migration
                + sum(
                    b.membrane_diffusion_electroneutral[mem, t, x, j]
                    for mem in unit.membrane_set
                )
            )

        self.eq_mass_transfer_term_diluate_electroneutral.deactivate()

    def activate_electroneutral_mass_transfer(self):
        """
        Swap WaterTAP's ion mass-transfer constraints for the zero-current version
        """
        unit = self.unit
        for (t, x, j), con in self.eq_mass_transfer_term_diluate_electroneutral.items():
            wt_con = unit.eq_mass_transfer_term_diluate[t, x, "Liq", j]
            sf = iscale.get_constraint_transform_applied_scaling_factor(wt_con)
            if sf is not None:
                iscale.constraint_scaling_transform(con, sf)
            wt_con.deactivate()
            con.activate()

    def deactivate_electroneutral_mass_transfer(self):
        unit = self.unit
        for (t, x, j), con in self.eq_mass_transfer_term_diluate_electroneutral.items():
            unit.eq_mass_transfer_term_diluate[t, x, "Liq", j].activate()
            con.deactivate()

    def build_ion_specific_interface(self):
        """
        Nernst-Planck film between the bulk of each channel and the membrane surface.

        In the diffusion layer (thickness delta = dl_thickness_x) each ion moves by
        diffusion and migration with a flux toward the membrane fixed by the current,

            J_j = -D_j (dc_j/dy + z_j c_j dphi/dy),   J_j = -s m lam eta t_m,j i / (z_j F)

        (s = +1 concentrate side, -1 diluate side; m = MEM_SIGN; lam = film_homotopy on
        the diluate side, 1 otherwise; phi = F*psi/RT), and the solution is
        electroneutral. With mu_j = ln c_j + z_j phi this is J_j = -D_j c_j dmu_j/dy, so
        over a cell of width h

            J_j h = -D_j c_m,j (mu_j,k+1 - mu_j,k),   c_m,j = 1 / mean(1/c_j) over the cell

        which is exact for constant J_j. With c_j linear in y in the cell (binary
        electrolyte) c_m,j is the logarithmic mean of the end values,
        sqrt(c_k c_k+1) sinh(u)/u with u = (ln c_k+1 - ln c_k)/2, used here. Zero-flux
        ions (co-ions) then follow Boltzmann exactly, so a trace co-ion never caps the
        current, and the film runs out only when a counter-ion is exhausted at the
        surface (the true limiting current of the film).

        Unknowns per surface: ln c_j and phi at film nodes 1..N (node 0 is the bulk,
        node N the membrane surface, N = film_cells); cells shrink by FILM_CELL_GROWTH
        toward the surface. interface_potential_dl is phi at the surface.
        """
        unit = self.unit
        ions = unit.config.property_package.ion_set
        time = unit.flowsheet().time
        surfaces = [(mem, CONC_SIDE[mem]) for mem in unit.membrane_set]
        if self.config.ion_specific_surfaces == IonSpecificSurfaces.all:
            surfaces += [(mem, DIL_SIDE[mem]) for mem in unit.membrane_set]
        self.interface_surface_set = Set(dimen=2, initialize=surfaces, ordered=True)

        n_cells = self.config.film_cells
        if n_cells < 1:
            raise ConfigurationError(f"film_cells must be >= 1, got {n_cells}.")
        widths = FILM_CELL_GROWTH ** -np.arange(n_cells, dtype=float)
        widths /= widths.sum()
        self.film_node_set = RangeSet(
            1, n_cells, doc="Film nodes (N = membrane surface)"
        )
        self.film_cell_set = RangeSet(
            0, n_cells - 1, doc="Film cells (k joins nodes k, k+1)"
        )
        self.film_cell_fraction = Param(
            self.film_cell_set,
            initialize={k: float(widths[k]) for k in range(n_cells)},
            units=pyunits.dimensionless,
            doc="Cell width as a fraction of the diffusion-layer thickness",
        )

        self.film_log_conc = Var(
            self.interface_surface_set,
            time,
            self.length_domain,
            self.film_node_set,
            ions,
            initialize=0,
            bounds=(-40, 12),
            units=pyunits.dimensionless,
            doc="ln(c_j / (mol/m3)) at a film node",
        )
        self.film_potential = Var(
            self.interface_surface_set,
            time,
            self.length_domain,
            self.film_node_set,
            initialize=0,
            bounds=(-40, 40),
            units=pyunits.dimensionless,
            doc="Film potential F*(psi - psi_bulk)/RT at a film node",
        )

        self.film_homotopy = Param(
            initialize=1.0,
            mutable=True,
            units=pyunits.dimensionless,
            doc="Homotopy factor on the diluate-side film fluxes (1 = full model)",
        )

        @self.Expression(self.interface_surface_set, time, self.length_domain)
        def interface_potential_dl(b, mem, side, t, x):
            """Dimensionless diffusion-layer potential at the membrane surface (F*dpsi/RT)"""
            return b.film_potential[mem, side, t, x, n_cells]

        @self.Expression(self.interface_surface_set, time, self.length_domain, ions)
        def film_flux(b, mem, side, t, x, j):
            """Flux of ion j through the film toward the membrane (mol/m2/s)"""
            s = 1 if side == CONC_SIDE[mem] else -1
            lam = 1 if side == CONC_SIDE[mem] else b.film_homotopy
            return (
                -s
                * MEM_SIGN[mem]
                * lam
                * unit.current_utilization
                * self._membrane_trans_number(mem, t, x, j)
                * unit.current_density_x[t, x]
                / (self._z(j) * self._F)
            )

        c_unit = pyunits.mol / pyunits.m**3

        def node_log_conc(mem, side, t, x, k, j):
            if k == 0:
                props = self._bulk_props(mem, side, t, x)
                return log(
                    props.conc_mol_phase_comp["Liq", j] / c_unit + _FILM_CONC_FLOOR
                )
            return self.film_log_conc[mem, side, t, x, k, j]

        def node_potential(mem, side, t, x, k):
            return 0 if k == 0 else self.film_potential[mem, side, t, x, k]

        @self.Expression(
            self.interface_surface_set,
            time,
            self.length_domain,
            self.film_cell_set,
            ions,
        )
        def film_conc_mean(b, mem, side, t, x, k, j):
            """Logarithmic mean concentration of ion j over film cell k"""
            w0 = node_log_conc(mem, side, t, x, k, j)
            w1 = node_log_conc(mem, side, t, x, k + 1, j)
            v = sqrt(((w1 - w0) / 2) ** 2 + _SINHC_EPS**2)
            return exp((w0 + w1) / 2) * sinh(v) / v * c_unit

        @self.Constraint(
            self.interface_surface_set,
            time,
            self.length_domain,
            self.film_cell_set,
            ions,
        )
        def eq_film_flux(b, mem, side, t, x, k, j):
            props = self._bulk_props(mem, side, t, x)
            w0 = node_log_conc(mem, side, t, x, k, j)
            w1 = node_log_conc(mem, side, t, x, k + 1, j)
            c_mean = b.film_conc_mean[mem, side, t, x, k, j]
            d_mu = (w1 - w0) + self._z(j) * (
                node_potential(mem, side, t, x, k + 1)
                - node_potential(mem, side, t, x, k)
            )
            h = b.film_cell_fraction[k] * unit.dl_thickness_x[mem, side, t, x]
            return (
                b.film_flux[mem, side, t, x, j] * h
                == -props.diffus_phase_comp["Liq", j] * c_mean * d_mu
            )

        @self.Constraint(
            self.interface_surface_set, time, self.length_domain, self.film_node_set
        )
        def eq_film_electroneutrality(b, mem, side, t, x, k):
            lhs = sum(
                self._z(j) * exp(b.film_log_conc[mem, side, t, x, k, j]) for j in ions
            )
            if (
                self.config.interface_charge_balance
                == InterfaceChargeBalance.match_bulk
            ):
                props = self._bulk_props(mem, side, t, x)
                return lhs * c_unit == sum(
                    self._z(j) * props.conc_mol_phase_comp["Liq", j] for j in ions
                )
            return lhs == 0

        @self.Constraint(self.interface_surface_set, time, self.length_domain, ions)
        def eq_interface_conc_ion_specific(b, mem, side, t, x, j):
            return unit.conc_mem_surf_mol_x[mem, side, t, x, j] == (
                exp(b.film_log_conc[mem, side, t, x, n_cells, j]) * c_unit
            )

        # WaterTAP's uniform polarization constraints stay active until initialization is
        # done; activate_ion_specific_interface() swaps them out.
        self.eq_film_flux.deactivate()
        self.eq_film_electroneutrality.deactivate()
        self.eq_interface_conc_ion_specific.deactivate()

    def _film_constraints(self, mem, side, t, x):
        ions = self.unit.config.property_package.ion_set
        cons = [
            self.eq_film_electroneutrality[mem, side, t, x, k]
            for k in self.film_node_set
        ]
        for j in ions:
            cons.append(self.eq_interface_conc_ion_specific[mem, side, t, x, j])
            cons += [
                self.eq_film_flux[mem, side, t, x, k, j] for k in self.film_cell_set
            ]
        return cons

    def activate_ion_specific_interface(self):
        """Replace WaterTAP's uniform polarization with the Nernst-Planck film"""
        unit = self.unit
        for mem, side in self.interface_surface_set:
            for t in unit.flowsheet().time:
                for x in self.length_domain:
                    for c in self._film_constraints(mem, side, t, x):
                        c.activate()
                    for j in unit.config.property_package.ion_set:
                        unit.eq_conc_polarization_ratio[mem, side, t, x, j].deactivate()

    def deactivate_ion_specific_interface(self):
        """Revert to WaterTAP's uniform polarization"""
        unit = self.unit
        for mem, side in self.interface_surface_set:
            for t in unit.flowsheet().time:
                for x in self.length_domain:
                    for c in self._film_constraints(mem, side, t, x):
                        c.deactivate()
                    for j in unit.config.property_package.ion_set:
                        unit.eq_conc_polarization_ratio[mem, side, t, x, j].activate()

    def initialize_ion_specific_interface(self):
        """
        Solve each film on its own (numpy, current density and bulk held at their
        values), set the film and surface variables from it, and scale the film
        constraints.
        """
        unit = self.unit
        ions = list(unit.config.property_package.ion_set)
        z = np.array([value(self._z(j)) for j in ions], dtype=float)
        widths = np.array(
            [value(self.film_cell_fraction[k]) for k in self.film_cell_set]
        )
        n_cells = len(widths)
        for mem, side in self.interface_surface_set:
            for t in unit.flowsheet().time:
                for x in self.length_domain:
                    props = self._bulk_props(mem, side, t, x)
                    cb = np.array(
                        [
                            value(props.conc_mol_phase_comp["Liq", j])
                            + _FILM_CONC_FLOOR
                            for j in ions
                        ]
                    )
                    D = np.array(
                        [value(props.diffus_phase_comp["Liq", j]) for j in ions]
                    )
                    J = np.array(
                        [value(self.film_flux[mem, side, t, x, j]) for j in ions]
                    )
                    h = widths * value(unit.dl_thickness_x[mem, side, t, x])
                    w, phi, ok = _solve_np_film(cb, z, D, J, h)
                    if not ok:
                        _log.warning(
                            f"Nernst-Planck film at {mem}/{side}, x={x} has no solution "
                            "at the initial current density (a counter-ion is exhausted "
                            "at the surface); using the closest estimate."
                        )
                    for k in self.film_node_set:
                        self.film_potential[mem, side, t, x, k].set_value(phi[k - 1])
                        for n, j in enumerate(ions):
                            self.film_log_conc[mem, side, t, x, k, j].set_value(
                                float(np.clip(w[k - 1, n], -39, 11))
                            )
                    # scaling: film potentials and ln c are O(1); flux constraints in
                    # units of D_j c_b,j, electroneutrality in total equivalents
                    eq_ref = float(np.dot(np.abs(z), cb))
                    c_ref = np.maximum(cb, 1e-6 * cb.sum())
                    for k in self.film_node_set:
                        iscale.set_scaling_factor(
                            self.film_potential[mem, side, t, x, k], 1
                        )
                        iscale.constraint_scaling_transform(
                            self.eq_film_electroneutrality[mem, side, t, x, k],
                            1 / max(eq_ref, 1e-8),
                        )
                    for n, j in enumerate(ions):
                        for k in self.film_node_set:
                            iscale.set_scaling_factor(
                                self.film_log_conc[mem, side, t, x, k, j], 1
                            )
                        for k in self.film_cell_set:
                            iscale.constraint_scaling_transform(
                                self.eq_film_flux[mem, side, t, x, k, j],
                                1 / (D[n] * c_ref[n]),
                            )
                        cvar = unit.conc_mem_surf_mol_x[mem, side, t, x, j]
                        cvar.set_value(
                            value(exp(self.film_log_conc[mem, side, t, x, n_cells, j])),
                            skip_validation=True,
                        )
                        csf = 1 / max(value(cvar), 1e-8)
                        iscale.set_scaling_factor(cvar, csf)
                        iscale.constraint_scaling_transform(
                            self.eq_interface_conc_ion_specific[mem, side, t, x, j],
                            csf,
                        )

    def build_potential_model(self):
        """
        Membrane and diffusion-layer potentials of this model for WaterTAP's voltage
        balance, V = i R_total + N Sum_mem (dl_ohm + dl_nonohm + membrane):

        - potential_nonohm_membrane_x = (RT/F) (y_D,c - y_D,a + membrane_diffusion_potential)
        - potential_ohm_dl_x + potential_nonohm_dl_x = (RT/F) (phi_s,c - phi_s,a)
        - potential_ohm_dl_x = i Sum_faces Sum_cells h_k / kappa_k

        where a and c are the membrane's anode-side ("anode_right") and cathode-side
        ("cathode_left") faces, y_D the Donnan potential, phi_s the film potential at
        the surface (interface_potential_dl) and kappa_k = F^2/RT Sum z^2 D c over film
        cell k. The ohmic drop inside the membrane stays in R_total (see
        membrane_resistance_model). Built deactivated; activate_potential_model() swaps
        them in for WaterTAP's equations.
        """
        unit = self.unit
        ions = unit.config.property_package.ion_set
        time = unit.flowsheet().time
        mems = unit.membrane_set
        faces = ("anode_right", "cathode_left")
        sign = {"anode_right": -1, "cathode_left": 1}

        def rt_f(mem, side, t, x):
            return self._R * self._bulk_props(mem, side, t, x).temperature / self._F

        @self.Constraint(mems, time, self.length_domain)
        def eq_potential_membrane_model(b, mem, t, x):
            T = unit.diluate.properties[t, x].temperature
            return unit.potential_nonohm_membrane_x[mem, t, x] == pyunits.convert(
                self._R
                * T
                / self._F
                * (
                    sum(
                        sign[side] * b.donnan_potential_dimensionless[mem, side, t, x]
                        for side in faces
                    )
                    + b.membrane_diffusion_potential[mem, t, x]
                ),
                to_units=pyunits.V,
            )

        @self.Expression(self.interface_surface_set, time, self.length_domain)
        def film_ohmic_potential(b, mem, side, t, x):
            """Ohmic part of the potential drop across a film, i Sum_k h_k / kappa_k"""
            props = self._bulk_props(mem, side, t, x)
            return sum(
                unit.current_density_x[t, x]
                * b.film_cell_fraction[k]
                * unit.dl_thickness_x[mem, side, t, x]
                / (
                    self._F**2
                    / (self._R * props.temperature)
                    * sum(
                        self._z(j) ** 2
                        * props.diffus_phase_comp["Liq", j]
                        * b.film_conc_mean[mem, side, t, x, k, j]
                        for j in ions
                    )
                )
                for k in b.film_cell_set
            )

        @self.Constraint(mems, time, self.length_domain)
        def eq_potential_film_ohm(b, mem, t, x):
            return unit.potential_ohm_dl_x[mem, t, x] == pyunits.convert(
                sum(b.film_ohmic_potential[mem, side, t, x] for side in faces),
                to_units=pyunits.V,
            )

        @self.Constraint(mems, time, self.length_domain)
        def eq_potential_film_nonohm(b, mem, t, x):
            return unit.potential_ohm_dl_x[mem, t, x] + unit.potential_nonohm_dl_x[
                mem, t, x
            ] == pyunits.convert(
                sum(
                    sign[side]
                    * rt_f(mem, side, t, x)
                    * b.interface_potential_dl[mem, side, t, x]
                    for side in faces
                ),
                to_units=pyunits.V,
            )

        for con in self._potential_model_constraints():
            con.deactivate()

    def _potential_model_constraints(self):
        return [
            self.eq_potential_membrane_model,
            self.eq_potential_film_ohm,
            self.eq_potential_film_nonohm,
        ]

    def _watertap_potential_constraints(self):
        unit = self.unit
        return [
            unit.eq_potential_nonohm_membrane_x,
            unit.eq_potential_ohm_dl_x,
            unit.eq_potential_nonohm_dl,
        ]

    def activate_potential_model(self):
        """Replace WaterTAP's membrane and diffusion-layer potentials with the model's"""
        unit = self.unit
        for con in self._watertap_potential_constraints():
            con.deactivate()
        pairs = [
            (self.eq_potential_membrane_model, unit.potential_nonohm_membrane_x),
            (self.eq_potential_film_ohm, unit.potential_ohm_dl_x),
            (self.eq_potential_film_nonohm, unit.potential_nonohm_dl_x),
        ]
        for con, var in pairs:
            con.activate()
            for idx, c in con.items():
                calculate_variable_from_constraint(var[idx], c)
                iscale.set_scaling_factor(var[idx], 10)
                iscale.constraint_scaling_transform(c, 10)

    def deactivate_potential_model(self):
        """Revert to WaterTAP's membrane and diffusion-layer potentials"""
        for con in self._potential_model_constraints():
            con.deactivate()
        for con in self._watertap_potential_constraints():
            con.activate()

    def build_membrane_resistance(self):
        """
        Membrane areal resistance from the membrane-phase composition: the reference
        value (membrane_areal_resistance, for the ref_cation/ref_anion form) scaled by
        the Nernst-Einstein conductivity,

            R_x = R_ref * kappa_ref / kappa_LM,  kappa_ref = |z_ref| Dbar_ref X

        with kappa_LM = membrane_conductance_logmean. Replaces WaterTAP's
        concentration-based expression (built deactivated; see
        activate_membrane_resistance).
        """
        unit = self.unit
        time = unit.flowsheet().time
        ref = {"cem": self.config.ref_cation, "aem": self.config.ref_anion}

        @self.Expression(unit.membrane_set)
        def membrane_reference_conductance(b, mem):
            """|z_ref| Dbar_ref X: conductance of the membrane in the reference form"""
            props = ION_PROPERTIES[ref[mem]]
            return (
                abs(props["charge"])
                * props["membrane_diffusion_coefficient"]
                * 1e-10
                * pyunits.m**2
                / pyunits.s
                * b.fixed_charge_concentration[mem]
            )

        @self.Constraint(time, unit.membrane_set, self.length_domain)
        def eq_membrane_areal_resistance_composition(b, t, mem, x):
            return (
                unit.membrane_areal_resistance_x[mem, x]
                * b.membrane_conductance_logmean[mem, t, x]
                == unit.membrane_areal_resistance[mem]
                * b.membrane_reference_conductance[mem]
            )

        self.eq_membrane_areal_resistance_composition.deactivate()

    def activate_membrane_resistance(self):
        """Replace WaterTAP's membrane resistance with the composition-based one"""
        unit = self.unit
        unit.eq_get_membrane_areal_resisance_x.deactivate()
        self.eq_membrane_areal_resistance_composition.activate()
        for (t, mem, x), c in self.eq_membrane_areal_resistance_composition.items():
            var = unit.membrane_areal_resistance_x[mem, x]
            calculate_variable_from_constraint(var, c)
            iscale.set_scaling_factor(var, 1 / value(var))
            iscale.constraint_scaling_transform(
                c,
                1
                / value(
                    unit.membrane_areal_resistance[mem]
                    * self.membrane_reference_conductance[mem]
                ),
            )

    def deactivate_membrane_resistance(self):
        """Revert to WaterTAP's membrane resistance"""
        self.eq_membrane_areal_resistance_composition.deactivate()
        self.unit.eq_get_membrane_areal_resisance_x.activate()

    def _resolve_scaling_nodes(self):
        """Length-domain nodes for the scaling blocks (always includes the outlet)"""
        xs = list(self.length_domain)
        spec = self.config.scaling_nodes
        if spec is None or spec == "outlet":
            nodes = [xs[-1]]
        elif spec == "inlet_outlet":
            nodes = [xs[0], xs[-1]]
        elif spec == "all":
            nodes = xs
        elif isinstance(spec, (list, tuple)):
            span = xs[-1] - xs[0]
            nodes = []
            for pos in spec:
                if not 0 <= pos <= 1:
                    raise ConfigurationError(
                        f"scaling_nodes: position {pos} is outside [0, 1]."
                    )
                target = xs[0] + pos * span
                nodes.append(min(xs, key=lambda x: abs(x - target)))
            nodes.append(xs[-1])
        else:
            raise ConfigurationError(
                f"scaling_nodes: expected 'outlet', 'inlet_outlet', 'all' or a list of "
                f"positions in [0, 1], got {spec!r}."
            )
        return sorted(set(nodes))

    def build_scaling_constraints(self):
        """
        Scaling tendency variables and limits for each membrane at each scaling node.
        scaling_tendency[mem, s] refers to the outlet node.
        """
        scalants = list(self.config.selected_scalants.keys())
        mems = self.unit.membrane_set
        self.scaling_node_set = Set(
            initialize=self._resolve_scaling_nodes(),
            ordered=True,
            doc="Flow-path nodes with a Reaktoro scaling block",
        )
        self.scaling_tendency_x = Var(
            mems,
            self.scaling_node_set,
            scalants,
            initialize=1,
            units=pyunits.dimensionless,
            doc="Saturation ratio at the concentrate-side surface at a scaling node",
        )
        self.scaling_tendency = Reference(self.scaling_tendency_x[:, self._x_out, :])
        self.maximum_scaling_tendency = Var(
            mems,
            scalants,
            initialize=lambda b, mem, s: self.config.selected_scalants[s],
            units=pyunits.dimensionless,
        )
        self.maximum_scaling_tendency.fix()

        @self.Constraint(mems, self.scaling_node_set, scalants)
        def eq_max_scaling_tendency(b, mem, x, s):
            return b.scaling_tendency_x[mem, x, s] <= b.maximum_scaling_tendency[mem, s]

        self.deactivate_scaling_constraints()

    def activate_scaling_constraints(self):
        if self.config.add_reaktoro_chemistry:
            self.eq_max_scaling_tendency.activate()
            self.maximum_scaling_tendency.fix()

    def deactivate_scaling_constraints(self):
        if self.config.add_reaktoro_chemistry:
            self.eq_max_scaling_tendency.deactivate()
            self.maximum_scaling_tendency.fix()

    def build_interface_composition(self):
        """
        Pseudo-flows (mol/s) describing the concentrate-side interface composition at
        each scaling node, for Reaktoro.

        Ions use the electroneutral interface concentration times concentrate volumetric
        flow; water and neutral solutes use the bulk concentrate flows, so molalities are
        c_int / c_bulk times the bulk molality. interface_flow_mol_phase_comp[mem, p, j]
        refers to the outlet node.
        """
        unit = self.unit
        pkg = unit.config.property_package
        t0 = self._t0
        for x in self.scaling_node_set:
            props = unit.concentrate.properties[t0, x]
            props.flow_vol_phase
            props.flow_mol_phase_comp

        self.interface_flow_mol_phase_comp_x = Var(
            unit.membrane_set,
            self.scaling_node_set,
            ["Liq"],
            pkg.component_list,
            initialize=1,
            bounds=(0, None),
            units=pyunits.mol / pyunits.s,
            doc="Interface composition (concentrate side) passed to Reaktoro",
        )
        self.interface_flow_mol_phase_comp = Reference(
            self.interface_flow_mol_phase_comp_x[:, self._x_out, :, :]
        )

        @self.Constraint(unit.membrane_set, self.scaling_node_set, pkg.component_list)
        def eq_interface_flow_mol_phase_comp(b, mem, x, j):
            props = unit.concentrate.properties[t0, x]
            if j in pkg.ion_set:
                return b.interface_flow_mol_phase_comp_x[
                    mem, x, "Liq", j
                ] == unit.conc_mem_surf_mol_x[
                    mem, CONC_SIDE[mem], t0, x, j
                ] * pyunits.convert(
                    props.flow_vol_phase["Liq"], to_units=pyunits.m**3 / pyunits.s
                )
            return (
                b.interface_flow_mol_phase_comp_x[mem, x, "Liq", j]
                == props.flow_mol_phase_comp["Liq", j]
            )

    def add_reaktoro_chemistry(self):
        """
        Add one Reaktoro block per membrane and scaling node, at the concentrate-side
        surface. With PHModel.equilibrium the surface composition is speciated with its
        elements conserved and the surface pH (interface_pH_x) is an output; with
        PHModel.fixed it is re-speciated at the feed pH. scaling_blocks[mem] is the
        outlet block.
        """
        unit = self.unit
        pkg = unit.config.property_package
        equilibrium = self.config.ph_model == PHModel.equilibrium
        if equilibrium:
            self.interface_pH_x = Var(
                unit.membrane_set,
                self.scaling_node_set,
                initialize=7,
                bounds=(0, 14),
                units=pyunits.dimensionless,
                doc="pH at the concentrate-side membrane surface at a scaling node",
            )
            self.interface_pH = Reference(self.interface_pH_x[:, self._x_out])
        xs = list(self.length_domain)
        self.scaling_blocks = {}
        self.scaling_blocks_x = {}
        for mem in unit.membrane_set:
            for x in self.scaling_node_set:
                props = unit.concentrate.properties[self._t0, x]
                outputs = {
                    ("scalingTendency", s): self.scaling_tendency_x[mem, x, s]
                    for s in self.config.selected_scalants
                }
                composition = {
                    ("Liq", j): self.interface_flow_mol_phase_comp_x[mem, x, "Liq", j]
                    for j in pkg.component_list
                }
                opts = ReaktoroOptionsContainer()
                opts.system_state_option("temperature", props.temperature)
                opts.system_state_option("pressure", props.pressure)
                # the blocks evaluate concentrate-side surfaces
                if equilibrium:
                    opts["build_speciation_block"] = False
                    opts["exact_speciation"] = True
                    outputs[("pH", None)] = self.interface_pH_x[mem, x]
                else:
                    opts.system_state_option("pH", self._inlet_pH("concentrate"))
                if self.config.track_pE:
                    opts.system_state_option("pE", self._inlet_pE("concentrate"))
                opts.aqueous_phase_option("composition", composition)
                opts["outputs"] = outputs
                opts.update_with_user_options(self.config.reaktoro_options)
                iscale.set_scaling_factor(props.pressure, 1e-5)
                name = (
                    f"scaling_block_{mem}"
                    if x == self._x_out
                    else f"scaling_block_{mem}_x{xs.index(x)}"
                )
                self.add_component(name, ReaktoroBlock(**opts))
                self.scaling_blocks_x[mem, x] = self.find_component(name)
            self.scaling_blocks[mem] = self.scaling_blocks_x[mem, self._x_out]

    def build_ph_blocks(self):
        """
        One Reaktoro block per outlet (PHModel.equilibrium): the outlet composition is
        speciated with its elements conserved and the outlet pH is the output. The
        blocks replace eq_pH once initialized (activate_ph_model).
        """
        unit = self.unit
        self.ph_blocks = {}
        for cv in ("diluate", "concentrate"):
            blk = unit.find_component(cv)
            props = blk.properties[self._t0, self._x_out]
            opts = ReaktoroOptionsContainer()
            opts.system_state_option("temperature", props.temperature)
            opts.system_state_option("pressure", props.pressure)
            if self.config.track_pE:
                opts.system_state_option("pE", blk.pE)
            opts.aqueous_phase_option("composition", props.flow_mol_phase_comp)
            opts["build_speciation_block"] = False
            opts["exact_speciation"] = True
            opts["outputs"] = {("pH", None): blk.pH}
            opts.update_with_user_options(self.config.reaktoro_options)
            self.add_component(f"ph_block_{cv}", ReaktoroBlock(**opts))
            self.ph_blocks[cv] = self.find_component(f"ph_block_{cv}")
        # eq_pH holds the outlet pH until initialize_reaktoro swaps the blocks in
        self.deactivate_ph_model()

    def activate_ph_model(self):
        """Outlet pH from the Reaktoro pH blocks instead of the feed pH"""
        for cv, blk in self.ph_blocks.items():
            # the outlet pH stays free (ReaktoroBlock.activate would restore its fixed
            # state from the last deactivate(fix_outputs=True))
            blk.activate(unfix_outputs=False)
            self.unit.find_component(cv).eq_pH.deactivate()
            self.unit.find_component(cv).pH.unfix()

    def deactivate_ph_model(self):
        """Outlets keep the feed pH"""
        for cv, blk in self.ph_blocks.items():
            # ReaktoroBlock.deactivate fixes the block outputs by default; the outlet
            # pH must stay free for eq_pH
            blk.deactivate(fix_outputs=False)
            self.unit.find_component(cv).eq_pH.activate()
            self.unit.find_component(cv).pH.unfix()

    def calculate_scaling_profile(self, nodes=None, include_bulk=True):
        """
        Scaling tendency along the flow path, computed after a solve.

        The optimization only tracks scaling at the outlet node. This evaluates the
        same Reaktoro scaling blocks (same database, activity model, pH, pE,
        temperature and pressure) one composition at a time, outside the
        optimization, and then restores the outlet state. It does not change the
        solution. Temperature and pressure are taken at the outlet (the stack is
        isothermal; with a pressure drop the effect on saturation is negligible).

        Evaluated compositions, per membrane:

        * ``interface``: concentrate-side interface at every node in ``nodes``
          (default: every node of the length domain).
        * ``inlet_outlet_average``: the mean of the inlet and outlet interface
          compositions, a single-point estimate of the stack.
        * ``bulk`` (include_bulk): bulk concentrate at every node, i.e. without
          concentration polarization (same for both membranes).

        With PHModel.equilibrium each evaluation also gives the pH of the composition:
        ``interface_pH`` {mem: list} and ``bulk_pH`` (list).

        Returns:
            dict with ``position`` (list of x), ``interface`` {(mem, scalant): list},
            ``inlet_outlet_average`` {(mem, scalant): float}, ``bulk``
            {scalant: list}, ``maximum`` {(mem, scalant): (value, x)} and
            ``outlet`` {(mem, scalant): float}.
        """
        if not self.config.add_reaktoro_chemistry:
            raise ConfigurationError(
                "calculate_scaling_profile needs add_reaktoro_chemistry=True."
            )
        mems = list(self.unit.membrane_set)
        nodes = list(self.length_domain) if nodes is None else list(nodes)
        x0, xL = self.length_domain.first(), self._x_out
        scalants = list(self.config.selected_scalants)
        comp_vars = self.interface_flow_mol_phase_comp
        saved = {k: v.value for k, v in comp_vars.items()}

        equilibrium = self.config.ph_model == PHModel.equilibrium

        def evaluate(mem, comp):
            for j, v in comp.items():
                comp_vars[mem, "Liq", j].set_value(max(v, 0), skip_validation=True)
            self.scaling_blocks[mem].initialize()
            out = {s: value(self.scaling_tendency[mem, s]) for s in scalants}
            if equilibrium:
                out["pH"] = value(self.interface_pH[mem])
            return out

        profile = {
            "position": nodes,
            "interface": {},
            "inlet_outlet_average": {},
            "bulk": {},
            "maximum": {},
            "outlet": {},
        }
        if equilibrium:
            saved_pH = {mem: self.interface_pH[mem].value for mem in mems}
            profile["interface_pH"] = {}
        try:
            for mem in mems:
                pts = [evaluate(mem, self._scaling_composition(mem, x)) for x in nodes]
                if equilibrium:
                    profile["interface_pH"][mem] = [p["pH"] for p in pts]
                c_in = self._scaling_composition(mem, x0)
                c_out = self._scaling_composition(mem, xL)
                avg = evaluate(mem, {j: 0.5 * (c_in[j] + c_out[j]) for j in c_in})
                for s in scalants:
                    vals = [p[s] for p in pts]
                    profile["interface"][mem, s] = vals
                    profile["inlet_outlet_average"][mem, s] = avg[s]
                    k = max(range(len(vals)), key=vals.__getitem__)
                    profile["maximum"][mem, s] = (vals[k], nodes[k])
            if include_bulk:
                pts = [
                    evaluate(mems[0], self._scaling_composition(mems[0], x, False))
                    for x in nodes
                ]
                for s in scalants:
                    profile["bulk"][s] = [p[s] for p in pts]
                if equilibrium:
                    profile["bulk_pH"] = [p["pH"] for p in pts]
        finally:
            for k, v in saved.items():
                comp_vars[k].set_value(v, skip_validation=True)
            for blk in self.scaling_blocks.values():
                blk.initialize()
            if equilibrium:
                for mem, v in saved_pH.items():
                    self.interface_pH[mem].set_value(v, skip_validation=True)
        for mem in mems:
            for s in scalants:
                profile["outlet"][mem, s] = value(self.scaling_tendency[mem, s])
        return profile

    def initialize_interface_composition(self):
        unit = self.unit
        for (mem, x, j), con in self.eq_interface_flow_mol_phase_comp.items():
            props = unit.concentrate.properties[self._t0, x]
            var = self.interface_flow_mol_phase_comp_x[mem, x, "Liq", j]
            calculate_variable_from_constraint(var, con)
            sf = iscale.get_scaling_factor(props.flow_mol_phase_comp["Liq", j])
            if sf is None:
                sf = 1 / max(value(var), 1e-12)
            iscale.set_scaling_factor(var, sf)
            iscale.constraint_scaling_transform(con, sf)

    def set_optimization_operation(self):
        # TODO: voltage, split_fraction, cell geometry
        self.activate_scaling_constraints()

    def scale_before_initialization(self, **kwargs):
        iscale.set_scaling_factor(self.unit.cell_width, 10)
        iscale.set_scaling_factor(self.unit.cell_length, 10)
        if self.config.add_splitter:
            self.splitter.scale_before_initialization()
        else:
            iscale.set_scaling_factor(self.inlet_pH, 1)
            if self.config.track_pE:
                iscale.set_scaling_factor(self.inlet_pE, 1)
        for cv in ["diluate", "concentrate"]:
            blk = self.unit.find_component(cv)
            iscale.set_scaling_factor(blk.pH, 1)
            iscale.constraint_scaling_transform(blk.eq_pH, 1)
            if self.config.track_pE:
                iscale.set_scaling_factor(blk.pE, 1)
                iscale.constraint_scaling_transform(blk.eq_pE, 1)
        if self.find_component("film_potential") is not None:
            iscale.set_scaling_factor(self.film_potential, 1)
            iscale.set_scaling_factor(self.film_log_conc, 1)
        if self.config.add_hardness:
            # a nominal 100 mg/L; initialize_hardness rescales from the values
            for idx, var in self.hardness.items():
                iscale.set_scaling_factor(var, 1e-2)
                iscale.constraint_scaling_transform(self.eq_hardness[idx], 1e-2)
        if self.config.add_reaktoro_chemistry:
            if self.config.ph_model == PHModel.equilibrium:
                iscale.set_scaling_factor(self.interface_pH_x, 1)
            for (mem, x, s), var in self.scaling_tendency_x.items():
                sf = 1 / self.config.selected_scalants[s]
                iscale.set_scaling_factor(var, sf)
                iscale.set_scaling_factor(self.maximum_scaling_tendency[mem, s], sf)
                iscale.constraint_scaling_transform(
                    self.eq_max_scaling_tendency[mem, x, s], sf
                )

    def rescale_unit_variables(self, threshold=10.0, floor=1e-12):
        """
        Reset WaterTAP ED variable scaling factors to 1/|value| where they are off by
        more than ``threshold``.

        WaterTAP's default scaling factors for some stack variables (e.g. dl_thickness_x,
        total_areal_resistance_x) can be off by 1e3-1e4, which makes solves at higher
        current density (or after design changes) fragile. Only sign-definite variables
        (lower bound >= 0) are touched. Call this between continuation steps when moving
        the operating point far from the initialized one.

        Returns the number of scaling factors changed.
        """
        n = 0
        for v in self.unit.component_data_objects(Var, descend_into=True):
            if v.fixed or v.value is None or abs(v.value) < floor:
                continue
            if v.lb is None or v.lb < 0:
                continue
            sf = iscale.get_scaling_factor(v)
            if sf is None:
                continue
            scaled = abs(v.value) * sf
            if scaled > threshold or scaled < 1 / threshold:
                iscale.set_scaling_factor(v, 1 / abs(v.value))
                n += 1
        return n

    def initialize_sequence(self, include_reaktoro=True, solver=None):
        """
        Initialize the splitter and WaterTAP's stack, then switch on this block's
        sub-models (film thickness, electroneutral membrane diffusion, ion-specific
        interface), solving the block (inlet state fixed, Reaktoro blocks off) after
        the last two, so each solve starts from a consistent state.
        """
        if solver is None:
            solver = get_solver()
        # splitter -> ED
        if self.config.add_splitter:
            self.splitter.initialize()
        else:
            # solve channel property blocks so the inlet concentrations are available
            self._warm_start_stack()
        for cv in ["diluate", "concentrate"]:
            blk = self.unit.find_component(cv)
            blk.pH.set_value(value(self._inlet_pH(cv)))
            if self.config.track_pE:
                blk.pE.set_value(value(self._inlet_pE(cv)))
        if self.config.estimate_membrane_transport_properties:
            self.calculate_membrane_transport_numbers()
        if self.config.add_splitter:
            propagate_state(self.splitter_to_diluate)
            propagate_state(self.splitter_to_concentrate)
        self._scale_empirical_limiting_current()
        self._warm_start_stack()
        self._initialize_watertap_stack()
        if self.config.dl_thickness_method == DLThicknessMethod.sherwood:
            self.activate_dl_thickness()
        self.rescale_unit_variables()
        self.check_bulk_charge_balance()
        if self.config.membrane_charge_model == MembraneChargeModel.donnan:
            self.initialize_membrane_phase()
        if self.config.add_hardness:
            self.initialize_hardness()
        # no block solve here: WaterTAP's mass transfer uses the fixed nominal membrane
        # transport numbers, with which a preferred trace counter-ion (e.g. Ca2+) can
        # run out along the stack at operating points the full model handles
        if self.config.electroneutral_membrane_diffusion:
            self.activate_electroneutral_mass_transfer()
            self._stage_solve(solver, "electroneutral membrane diffusion")
        if (
            self.config.interface_concentration_model
            == InterfaceConcentrationModel.ion_specific
        ):
            self.initialize_ion_specific_interface()
            self.activate_ion_specific_interface()
            # surface concentrations changed; update the membrane phase
            if self.config.membrane_charge_model == MembraneChargeModel.donnan:
                self.initialize_membrane_phase()
            self._stage_solve(solver, "ion-specific interface")
        swapped = []
        if self.config.membrane_resistance_model == MembraneResistanceModel.composition:
            self.activate_membrane_resistance()
            swapped.append("membrane resistance")
        if self.config.potential_model == PotentialModel.model:
            self.activate_potential_model()
            swapped.append("membrane and film potentials")
        if swapped:
            self._stage_solve(solver, " and ".join(swapped))
        if self.config.add_hardness:
            self.initialize_hardness()
        if include_reaktoro:
            if self._ramp_drive(solver) and self.config.add_hardness:
                self.initialize_hardness()
            self.initialize_reaktoro()

    def initialize_reaktoro(self):
        if self.config.add_reaktoro_chemistry:
            self.initialize_interface_composition()
            for blk in self.scaling_blocks_x.values():
                blk.initialize()
            if self.config.ph_model == PHModel.equilibrium:
                self.activate_ph_model()
                for blk in self.ph_blocks.values():
                    blk.initialize()

    def initialize_unit(self, solver=None, homotopy_min_step=1e-3):
        """
        Initialize the unit.

        With ion-specific polarization on the diluate-side surfaces, the film fluxes
        evaluated with the initial (nominal) transport numbers can exceed what the film
        can supply for ions the membrane prefers (e.g. Ca2+), because the
        self-consistent reduction of their transport number is not known yet. The
        diluate-side film fluxes are therefore switched off (``film_homotopy`` = 0) for
        the initialization sequence and then ramped back to 1 with block-level solves
        (inlet state held fixed). If WaterTAP's stack initialization needed a reduced
        drive (see ``_initialize_watertap_stack``), the drive is then ramped back to
        its set point the same way, before the Reaktoro blocks are initialized.
        """
        if solver is None:
            solver = get_solver()
        film = self._has_diluate_film_surfaces()
        if film:
            self.film_homotopy.set_value(0)
        self.initialize_sequence(include_reaktoro=False, solver=solver)
        if film:
            self._ramp_film_homotopy(solver, homotopy_min_step)
        self._ramp_drive(solver, homotopy_min_step)
        if self.config.add_hardness:
            self.initialize_hardness()
        self.initialize_reaktoro()

    def build_performance_metrics(self):
        """
        Outlet salinities (Vars, so product_salinity can be fixed as a design target),
        membrane areas and area-normalized productivity (Expressions)
        """
        unit = self.unit
        t0 = unit.flowsheet().time.first()
        x0, xL = self.length_domain.first(), self.length_domain.last()
        solutes = unit.ion_set | unit.solute_set

        self.product_salinity = Var(
            initialize=1,
            bounds=(0, 1000),
            units=pyunits.g / pyunits.liter,
            doc="Salinity of the product stream",
        )
        self.disposal_salinity = Var(
            initialize=1,
            bounds=(0, 1e6),
            units=pyunits.g / pyunits.liter,
            doc="Salinity of the disposal stream",
        )
        self.eq_product_salinity = Constraint(
            expr=self.product_salinity
            == sum(
                unit.diluate.properties[t0, xL].conc_mass_phase_comp["Liq", j]
                for j in solutes
            )
        )
        self.eq_disposal_salinity = Constraint(
            expr=self.disposal_salinity
            == sum(
                unit.concentrate.properties[t0, xL].conc_mass_phase_comp["Liq", j]
                for j in solutes
            )
        )

        self.cell_pair_area = Expression(
            expr=unit.cell_width * unit.cell_length * unit.cell_pair_num,
            doc="Active area of one membrane type (CEM or AEM) in the stack, W*L*N",
        )
        self.membrane_area = Expression(
            expr=2 * self.cell_pair_area,
            doc="Total active membrane area (CEM + AEM) in the stack, 2*W*L*N; the "
            "area WaterTAP's ED costing uses",
        )
        self.productivity = Expression(
            expr=pyunits.convert(
                unit.diluate.properties[t0, xL].flow_vol_phase["Liq"]
                / self.membrane_area,
                to_units=pyunits.L / pyunits.m**2 / pyunits.hr,
            ),
            doc="Product (diluate outlet) flow per total membrane area, L/(m2 h) (LMH)",
        )
        charge = unit.config.property_package.charge_comp
        self.salt_removal_flux = Expression(
            expr=pyunits.convert(
                sum(
                    charge[j]
                    * (
                        unit.diluate.properties[t0, x0].flow_mol_phase_comp["Liq", j]
                        - unit.diluate.properties[t0, xL].flow_mol_phase_comp["Liq", j]
                    )
                    for j in unit.cation_set
                )
                / self.cell_pair_area,
                to_units=pyunits.mol / pyunits.m**2 / pyunits.hr,
            ),
            doc="Salt removed from the diluate per cell-pair area (= average flux "
            "through each membrane), equivalents/(m2 h)",
        )

    def build_hardness(self):
        """
        Product and disposal hardness (mg/L as CaCO3).

        Each component is the ion's molar concentration at the outlet times the molar
        mass of CaCO3 (one mole of Ca2+ or Mg2+ is one mole of CaCO3 equivalent);
        Total is the sum of the components present.
        """
        unit = self.unit
        ion_set = unit.config.property_package.ion_set
        components = [k for k, j in HARDNESS_IONS.items() if j in ion_set]
        if not components:
            raise ConfigurationError(
                "add_hardness=True needs Ca_2+ or Mg_2+ in the property package."
            )
        streams = {"product": unit.diluate, "disposal": unit.concentrate}
        self.hardness_components = components + ["Total"]
        self.hardness = Var(
            list(streams),
            self.hardness_components,
            initialize=100,
            bounds=(0, None),
            units=pyunits.mg / pyunits.L,
            doc="Hardness of the product and disposal streams (mg/L as CaCO3)",
        )
        mw = MW_CACO3 * pyunits.g / pyunits.mol

        @self.Constraint(list(streams), self.hardness_components)
        def eq_hardness(b, stream, k):
            if k == "Total":
                return b.hardness[stream, "Total"] == sum(
                    b.hardness[stream, c] for c in components
                )
            props = streams[stream].properties[b._t0, b._x_out]
            return b.hardness[stream, k] == pyunits.convert(
                props.conc_mol_phase_comp["Liq", HARDNESS_IONS[k]] * mw,
                to_units=pyunits.mg / pyunits.L,
            )

    def initialize_hardness(self):
        """Compute hardness from the outlet concentrations and rescale it"""
        for k in ["product", "disposal"]:
            for c in self.hardness_components:
                idx = (k, c)
                calculate_variable_from_constraint(
                    self.hardness[idx], self.eq_hardness[idx]
                )
                sf = 1 / max(value(self.hardness[idx]), 1)
                iscale.set_scaling_factor(self.hardness[idx], sf)
                iscale.constraint_scaling_transform(self.eq_hardness[idx], sf)

    def build_mass_transfer_diagnostics(self):
        """
        Reporting expressions (no constraints use them): interface concentrations in
        g/L, and the diluate ion mass transfer per cell pair split into migration and
        back-diffusion, as the active mass-transfer constraint computes them.

        With electroneutral_membrane_diffusion (default) the back-diffusion is the
        zero-current flux summed over both membranes (membrane_diffusion_electroneutral)
        and migration uses the model's membrane transport numbers (Donnan or fixed);
        otherwise both follow WaterTAP's eq_mass_transfer_term_diluate. In either case
        mass_transfer_net * cell_pair_num equals diluate.mass_transfer_term after
        initialize_unit (which activates the electroneutral constraints).
        Negative = ions leave the diluate.
        """
        unit = self.unit
        pkg = unit.config.property_package
        time = unit.flowsheet().time
        electroneutral = self.config.electroneutral_membrane_diffusion

        @unit.Expression(
            unit.membrane_set,
            unit.electrode_side_set,
            time,
            self.length_domain,
            pkg.ion_set,
        )
        def conc_mem_surf_mass_x(blk, mem, side, t, x, j):
            return pyunits.convert(
                blk.conc_mem_surf_mol_x[mem, side, t, x, j] * pkg.mw_comp[j],
                to_units=pyunits.gram / pyunits.liter,
            )

        def t_mem(mem, t, x, j):
            if electroneutral:
                return self._membrane_trans_number(mem, t, x, j)
            return unit.ion_trans_number_membrane[mem, j]

        @self.Expression(time, self.length_domain, pkg.ion_set)
        def mass_transfer_migration_term(b, t, x, j):
            """Migration of ion j out of the diluate, per cell pair (mol/s)"""
            return (
                -unit.cell_width
                * (t_mem("cem", t, x, j) - t_mem("aem", t, x, j))
                * unit.current_utilization
                * unit.current_density_x[t, x]
                / (self._z(j) * self._F)
            )

        @self.Expression(time, self.length_domain, pkg.ion_set)
        def mass_transfer_diffusion_term(b, t, x, j):
            """Back-diffusion of ion j into the diluate, per cell pair (mol/s)"""
            if electroneutral:
                return sum(
                    b.membrane_diffusion_electroneutral[mem, t, x, j]
                    for mem in unit.membrane_set
                )
            return unit.cell_width * (
                unit.solute_diffusivity_membrane["cem", j]
                / unit.membrane_thickness["cem"]
                * (
                    unit.conc_mem_surf_mol_x["cem", "cathode_left", t, x, j]
                    - unit.conc_mem_surf_mol_x["cem", "anode_right", t, x, j]
                )
                + unit.solute_diffusivity_membrane["aem", j]
                / unit.membrane_thickness["aem"]
                * (
                    unit.conc_mem_surf_mol_x["aem", "anode_right", t, x, j]
                    - unit.conc_mem_surf_mol_x["aem", "cathode_left", t, x, j]
                )
            )

        @self.Expression(time, self.length_domain, pkg.ion_set)
        def mass_transfer_net(b, t, x, j):
            """
            Net ion transfer into the diluate per cell pair (mol/s): negative =
            desalting; positive = back-diffusion outpaces migration
            """
            return (
                b.mass_transfer_migration_term[t, x, j]
                + b.mass_transfer_diffusion_term[t, x, j]
            )

    def get_model_state_dict(self):
        unit = self.unit
        t0, xL = self._t0, self._x_out
        ions = unit.config.property_package.ion_set
        state = {
            "Model": {"DOFs": degrees_of_freedom(self)},
            "ED operation": {
                "Voltage applied": (
                    unit.voltage_applied[t0]
                    if unit.find_component("voltage_applied") is not None
                    else unit.current_applied[t0]
                ),
                "Outlet current density": unit.current_density_x[t0, xL],
                "Outlet limiting current density": unit.current_dens_lim_x[t0, xL],
                "Outlet diluate film thickness (CEM face)": unit.dl_thickness_x[
                    "cem", DIL_SIDE["cem"], t0, xL
                ],
                "Outlet concentrate film thickness (CEM face)": unit.dl_thickness_x[
                    "cem", CONC_SIDE["cem"], t0, xL
                ],
                "Product salinity": self.product_salinity,
                "Disposal salinity": self.disposal_salinity,
                "Total membrane area (CEM + AEM)": self.membrane_area,
                "Productivity (L/m2/h)": self.productivity,
                "Salt removal flux (eq/m2/h)": self.salt_removal_flux,
                "Feed pH": self._inlet_pH("diluate"),
                "Diluate (product) pH": unit.diluate.pH,
                "Concentrate (brine) pH": unit.concentrate.pH,
            },
        }
        if self.config.add_hardness:
            for (stream, c), var in self.hardness.items():
                state["ED operation"][
                    f"{stream.capitalize()} {c} hardness (mg/L as CaCO3)"
                ] = var
        if self.config.track_pE:
            state["ED operation"]["Feed pE"] = self._inlet_pE("diluate")
            state["ED operation"]["Diluate (product) pE"] = unit.diluate.pE
            state["ED operation"]["Concentrate (brine) pE"] = unit.concentrate.pE
        for mem in unit.membrane_set:
            side = CONC_SIDE[mem]
            key = f"{mem.upper()} concentrate-side interface (outlet)"
            state[key] = {}
            for j in ions:
                state[key][f"{j} bulk (mol/m3)"] = unit.concentrate.properties[
                    t0, xL
                ].conc_mol_phase_comp["Liq", j]
                state[key][f"{j} interface (mol/m3)"] = unit.conc_mem_surf_mol_x[
                    mem, side, t0, xL, j
                ]
            if self.find_component("interface_potential_dl") is not None:
                state[key]["Diffusion-layer potential (F*dpsi/RT)"] = (
                    self.interface_potential_dl[mem, side, t0, xL]
                )
            if self.config.add_reaktoro_chemistry:
                if self.config.ph_model == PHModel.equilibrium:
                    state[key]["pH"] = self.interface_pH[mem]
                for s in self.config.selected_scalants:
                    state[key][f"Scaling tendency {s}"] = self.scaling_tendency[mem, s]
                for x in self.scaling_node_set:
                    if x == xL:
                        continue
                    if self.config.ph_model == PHModel.equilibrium:
                        state[key][f"pH at x = {x:.3g}"] = self.interface_pH_x[mem, x]
                    for s in self.config.selected_scalants:
                        state[key][f"Scaling tendency {s} at x = {x:.3g}"] = (
                            self.scaling_tendency_x[mem, x, s]
                        )
        if self.config.membrane_charge_model == MembraneChargeModel.donnan:
            x0 = self.length_domain.first()
            for mem in unit.membrane_set:
                key = f"{mem.upper()} membrane phase (Donnan)"
                state[key] = {"Fixed charge": self.fixed_charge_concentration[mem]}
                for j in ions:
                    if value(self.membrane_selectivity_coefficient[mem, j]) != 1:
                        state[key][f"Selectivity coefficient K {j}"] = (
                            self.membrane_selectivity_coefficient[mem, j]
                        )
                for side, label in [(CONC_SIDE[mem], "conc."), (DIL_SIDE[mem], "dil.")]:
                    state[key][f"Donnan potential, {label} face (outlet)"] = (
                        self.donnan_potential[mem, side, t0, xL]
                    )
                    state[key][f"pH shift, {label} face (outlet)"] = (
                        self.membrane_pH_shift[mem, side, t0, xL]
                    )
                    for j in ions:
                        state[key][f"{j} {label} face (outlet)"] = (
                            self.conc_membrane_mol[mem, side, t0, xL, j]
                        )
                if (
                    self.config.membrane_transport_numbers
                    == MembraneTransportNumbers.donnan
                ):
                    for j in ions:
                        state[key][f"t_{j} inlet"] = self.membrane_trans_number_x[
                            mem, t0, x0, j
                        ]
                        state[key][f"t_{j} outlet"] = self.membrane_trans_number_x[
                            mem, t0, xL, j
                        ]
        return state

    def _resolve_config(self):
        """Fill in the options whose default depends on membrane_charge_model"""
        cfg = self.config
        donnan = cfg.membrane_charge_model == MembraneChargeModel.donnan
        if cfg.ion_specific_surfaces is None:
            cfg.ion_specific_surfaces = (
                IonSpecificSurfaces.all if donnan else IonSpecificSurfaces.concentrate
            )
        if cfg.membrane_transport_numbers is None:
            cfg.membrane_transport_numbers = (
                MembraneTransportNumbers.donnan
                if donnan
                else MembraneTransportNumbers.fixed
            )
        if cfg.membrane_diffusion_basis is None:
            cfg.membrane_diffusion_basis = (
                MembraneDiffusionBasis.membrane_coion
                if donnan
                else MembraneDiffusionBasis.solution
            )
        if not donnan and (
            cfg.membrane_transport_numbers == MembraneTransportNumbers.donnan
            or cfg.membrane_diffusion_basis != MembraneDiffusionBasis.solution
        ):
            raise ConfigurationError(
                "MembraneTransportNumbers.donnan and membrane-phase diffusion "
                "(MembraneDiffusionBasis.membrane/membrane_coion) require "
                "MembraneChargeModel.donnan."
            )
        if (
            donnan
            and not cfg.electroneutral_membrane_diffusion
            and (
                cfg.membrane_transport_numbers == MembraneTransportNumbers.donnan
                or cfg.membrane_diffusion_basis != MembraneDiffusionBasis.solution
            )
        ):
            raise ConfigurationError(
                "Donnan transport numbers / membrane-phase diffusion enter through the "
                "zero-current mass-transfer constraints; set "
                "electroneutral_membrane_diffusion=True."
            )

        all_faces = (
            cfg.interface_concentration_model
            == InterfaceConcentrationModel.ion_specific
            and cfg.ion_specific_surfaces == IonSpecificSurfaces.all
        )
        if cfg.potential_model is None:
            cfg.potential_model = (
                PotentialModel.model
                if donnan and all_faces
                else PotentialModel.watertap
            )
        if cfg.potential_model == PotentialModel.model and not (donnan and all_faces):
            raise ConfigurationError(
                "PotentialModel.model needs MembraneChargeModel.donnan and the "
                "ion-specific interface on all four faces."
            )
        if cfg.membrane_resistance_model is None:
            cfg.membrane_resistance_model = (
                MembraneResistanceModel.composition
                if donnan
                else MembraneResistanceModel.fixed
            )
        if (
            cfg.membrane_resistance_model == MembraneResistanceModel.composition
            and not donnan
        ):
            raise ConfigurationError(
                "MembraneResistanceModel.composition needs MembraneChargeModel.donnan."
            )

        pkg = cfg.default_property_package
        has_co2 = CO2_SPECIES in pkg.solute_set and CO2_SPECIES not in pkg.ion_set
        if cfg.ph_model is None:
            cfg.ph_model = (
                PHModel.equilibrium
                if cfg.add_reaktoro_chemistry and has_co2
                else PHModel.fixed
            )
        if cfg.ph_model == PHModel.equilibrium:
            if not cfg.add_reaktoro_chemistry:
                raise ConfigurationError(
                    "PHModel.equilibrium needs add_reaktoro_chemistry=True."
                )
            if not has_co2:
                raise ConfigurationError(
                    f"PHModel.equilibrium needs a neutral solute '{CO2_SPECIES}' in the "
                    "property package (list it in the water-source yaml and reconcile "
                    "the feed with MultiCompFeed(reconcile_carbonate_species=True)); "
                    "without it all inorganic carbon is HCO3- and the charge balance "
                    "gives the wrong pH."
                )

        for opt, sign in (("ref_cation", 1), ("ref_anion", -1)):
            ion = getattr(cfg, opt)
            if ion not in ION_PROPERTIES:
                raise ConfigurationError(
                    f"{opt}: no data for {ion!r} in ION_PROPERTIES"
                )
            if ION_PROPERTIES[ion]["charge"] * sign <= 0:
                kind = "cation" if sign > 0 else "anion"
                raise ConfigurationError(f"{opt}: {ion!r} is not an {kind}")

        sel = cfg.membrane_selectivity or {}
        unknown = sorted(
            {j for (_, j) in sel} - set(cfg.default_property_package.ion_set)
        )
        if unknown:
            raise ConfigurationError(
                f"membrane_selectivity: {unknown} not in the property package ion set"
            )

    def _inlet_pH(self, cv="diluate"):
        """Feed pH of a channel: the splitter pH, or the channel's own inlet pH"""
        if self.config.add_splitter:
            return self.splitter.splitter.pH
        return self.inlet_pH[cv]

    def _inlet_pE(self, cv="diluate"):
        if self.config.add_splitter:
            return self.splitter.splitter.pE
        return self.inlet_pE[cv]

    def _z(self, j):
        return self.unit.config.property_package.charge_comp[j]

    def _bulk_props(self, mem, side, t, x):
        """
        State block of the channel adjacent to a membrane surface
        """
        return getattr(self.unit, self._channel(mem, side)).properties[t, x]

    def _channel(self, mem, side):
        """Channel ("diluate" or "concentrate") a membrane surface faces"""
        return "concentrate" if side == CONC_SIDE[mem] else "diluate"

    def _watertap_limiting_current_constraints(self):
        """WaterTAP's limiting-current equations (or the adjustable Empirical one)"""
        unit = self.unit
        adjustable = unit.find_component("eq_current_dens_lim_x_adjustable")
        con = adjustable if adjustable is not None else unit.eq_current_dens_lim_x
        return list(con.values())

    def _is_counter_ion(self, mem, j):
        return math.copysign(1, value(self._z(j))) == MEM_SIGN[mem]

    def _membrane_trans_number(self, mem, t, x, j):
        """
        Transport number of ion j in membrane mem used in the mass-transfer and film terms
        """
        if self.config.membrane_transport_numbers == MembraneTransportNumbers.donnan:
            return self.membrane_trans_number_x[mem, t, x, j]
        return self.unit.ion_trans_number_membrane[mem, j]

    def _membrane_diffusion_conc(self, mem, side, t, x, j):
        """
        Concentration at a membrane face that drives Fickian diffusion through the membrane
        """
        basis = self.config.membrane_diffusion_basis
        if basis == MembraneDiffusionBasis.membrane_coion and self._is_counter_ion(
            mem, j
        ):
            return 0
        if basis in (
            MembraneDiffusionBasis.membrane,
            MembraneDiffusionBasis.membrane_coion,
        ):
            return self.conc_membrane_mol[mem, side, t, x, j]
        return self.unit.conc_mem_surf_mol_x[mem, side, t, x, j]

    def _upwind_face(self, mem, j):
        """
        Face an ion migrates in from: diluate face for counter-ions, concentrate face for co-ions
        """
        return DIL_SIDE[mem] if self._is_counter_ion(mem, j) else CONC_SIDE[mem]

    def _scale_empirical_limiting_current(self):
        unit = self.unit
        con = unit.find_component("eq_current_dens_lim_x_adjustable")
        if con is None:
            return
        iscale.set_scaling_factor(unit.limiting_current_coeff, 1 / 25)
        iscale.set_scaling_factor(unit.limiting_current_velocity_exponent, 1)
        for (t, x), c in con.items():
            sf = iscale.get_scaling_factor(unit.current_dens_lim_x[t, x])
            iscale.constraint_scaling_transform(c, sf if sf is not None else 1e-2)

    def _scaling_composition(self, mem, x, interface=True):
        """
        Pseudo-flows (mol/s) at node x in the form the scaling blocks take: the
        concentrate-side interface composition of ``mem`` (interface=True) or the bulk
        concentrate (interface=False)
        """
        unit = self.unit
        pkg = unit.config.property_package
        props = unit.concentrate.properties[self._t0, x]
        q = value(
            pyunits.convert(
                props.flow_vol_phase["Liq"], to_units=pyunits.m**3 / pyunits.s
            )
        )
        comp = {}
        for j in pkg.component_list:
            if interface and j in pkg.ion_set:
                comp[j] = (
                    value(unit.conc_mem_surf_mol_x[mem, CONC_SIDE[mem], self._t0, x, j])
                    * q
                )
            else:
                comp[j] = value(props.flow_mol_phase_comp["Liq", j])
        return comp

    def _warm_start_stack(self):
        """
        Start every node of both channels at its inlet state, with its property
        block solved, before WaterTAP's stack initialization.

        ``Electrodialysis1D.initialize`` sets every membrane-surface concentration from
        ``concentrate.properties[...].conc_mol_phase_comp`` before initializing channels.
        i.e. from the variable's default (500 mol/m3).
        """
        unit = self.unit
        x0 = self.length_domain.first()
        for cv in ("diluate", "concentrate"):
            block = getattr(unit, cv)
            props = block.properties
            for t in unit.flowsheet().time:
                state = props[t, x0].define_state_vars()
                for x in self.length_domain:
                    if x == x0:
                        continue
                    for name, var in props[t, x].define_state_vars().items():
                        for idx, vd in var.items():
                            if not vd.fixed:
                                vd.set_value(value(state[name][idx]))
            # solve the property blocks so derived quantities are consistent
            # with the state at every node
            props.initialize(outlvl=idaeslog.WARNING)
            # control-volume material flow terms (default 1 mol/s otherwise)
            flow_terms = block.find_component("_flow_terms")
            if flow_terms is not None:
                for (t, x, p, j), var in flow_terms.items():
                    var.set_value(
                        value(props[t, x].get_material_flow_terms(p, j)),
                        skip_validation=True,
                    )

    def _has_diluate_film_surfaces(self):
        return (
            self.config.interface_concentration_model
            == InterfaceConcentrationModel.ion_specific
            and any(side == DIL_SIDE[mem] for mem, side in self.interface_surface_set)
        )

    @contextlib.contextmanager
    def _block_solve_context(self):
        """
        Fix the inlet state, switch off the Reaktoro blocks and propagate the outlet
        connections, so this block can be solved on its own with 0 degrees of freedom;
        restore all of it on exit.
        """
        if self.config.add_splitter:
            sp = self.splitter.splitter
            inlet_vars = list(sp.inlet.vars.values()) + [sp.pH]
            if sp.find_component("pE") is not None:
                inlet_vars.append(sp.pE)
        else:
            inlet_vars = (
                list(self.unit.inlet_diluate.vars.values())
                + list(self.unit.inlet_concentrate.vars.values())
                + [self.inlet_pH]
            )
            if self.config.track_pE:
                inlet_vars.append(self.inlet_pE)
        newly_fixed = [vd for v in inlet_vars for vd in v.values() if not vd.fixed]
        for vd in newly_fixed:
            vd.fix()
        rkt_blocks = (
            list(self.scaling_blocks_x.values())
            if self.config.add_reaktoro_chemistry
            else []
        )
        rkt_blocks += list(getattr(self, "ph_blocks", {}).values())
        rkt_blocks = [blk for blk in rkt_blocks if blk.active]
        ph_swapped = [
            self.unit.find_component(cv)
            for cv, blk in getattr(self, "ph_blocks", {}).items()
            if blk.active
        ]
        for blk in rkt_blocks:
            blk.deactivate()
        # with the pH blocks off the outlet pH is held where it is
        for cv_blk in ph_swapped:
            cv_blk.pH.fix()
        # the outlet arcs belong to this block; start them consistent
        self.propagate_outlets()
        try:
            dof = degrees_of_freedom(self)
            if dof != 0:
                raise InitializationError(
                    f"{self.name}: expected 0 degrees of freedom for block solves "
                    f"with the inlet fixed, got {dof}."
                )
            yield
        finally:
            for vd in newly_fixed:
                vd.unfix()
            for cv_blk in ph_swapped:
                cv_blk.pH.unfix()
            for blk in rkt_blocks:
                blk.activate()

    def _stage_solve(self, solver, label):
        """Solve this block on its own after switching on a sub-model"""
        with self._block_solve_context():
            result = solver.solve(self)
        if not check_optimal_termination(result):
            raise InitializationError(
                f"{self.name}: block solve after switching on the {label} failed "
                f"({result.solver.termination_condition})."
            )
        self.rescale_unit_variables()

    def _ramp_film_homotopy(self, solver, min_step, max_iter=100):
        """Ramp the diluate-side film fluxes from film_homotopy = 0 to 1 with block
        solves (inlet fixed), halving the step on failure. Trial solves are capped at
        ``max_iter`` iterations so a failed step is cheap."""
        if solver is None:
            solver = get_solver()
        all_vars = list(self.component_data_objects(Var, descend_into=True))
        old_max_iter = solver.options.get("max_iter")
        solver.options["max_iter"] = max_iter
        try:
            with self._block_solve_context():
                cur, step = None, 0.1
                while cur is None or cur < 1:
                    nxt = 0.0 if cur is None else min(1.0, cur + step)
                    saved = [v.value for v in all_vars]
                    self.film_homotopy.set_value(nxt)
                    result = solver.solve(self)
                    _log.info(
                        f"{self.name}: film_homotopy {nxt:.4g}: "
                        f"{result.solver.termination_condition}"
                    )
                    if check_optimal_termination(result):
                        cur = nxt
                        step *= 1.5
                        self.rescale_unit_variables()
                    elif cur is None:
                        raise InitializationError(
                            f"{self.name}: solve without diluate-side film fluxes "
                            "failed."
                        )
                    else:
                        for v, val in zip(all_vars, saved):
                            v.set_value(val, skip_validation=True)
                        step /= 2
                        if step < min_step:
                            raise InitializationError(
                                f"{self.name}: diluate-side film homotopy stalled at "
                                f"film_homotopy={cur:.4g}."
                            )
        finally:
            self.film_homotopy.set_value(1)
            if old_max_iter is None:
                del solver.options["max_iter"]
            else:
                solver.options["max_iter"] = old_max_iter

    def _drive_vars(self):
        """The electrical set point of the stack: applied voltage or current, per time"""
        unit = self.unit
        if unit.config.operation_mode == ElectricalOperationMode.Constant_Voltage:
            return list(unit.voltage_applied.values())
        return list(unit.current_applied.values())

    def _set_drive(self, fraction):
        for v, sp in zip(self._drive_vars(), self._drive_set_point):
            v.fix(sp * fraction)
        self._drive_fraction = fraction

    def _initialize_watertap_stack(self, max_halvings=5, max_iter=100):
        """
        Run WaterTAP's stack initialization (``Electrodialysis1D.initialize``), at a
        reduced drive if needed.

        That initialization solves the stack with WaterTAP's own mass transfer, which
        carries each counter-ion at its fixed nominal membrane transport number. At a
        high current a counter-ion the membrane prefers (e.g. Ca2+ in a Na-rich water)
        then runs out along the diluate channel and the solve fails, although the full
        model, whose transport numbers follow the membrane phase, has a solution. On
        failure the applied voltage (or current) is halved and the initialization
        repeated from the warm-start state, up to ``max_halvings`` times. The rest of
        the initialization sequence runs at that drive, and ``_ramp_drive`` brings it
        back to the set point. Trial solves are capped at ``max_iter`` iterations so a
        failed attempt is cheap.
        """
        unit = self.unit
        self._drive_set_point = [value(v) for v in self._drive_vars()]
        self._drive_fraction = 1.0
        all_vars = list(unit.component_data_objects(Var, descend_into=True))
        saved = [v.value for v in all_vars]
        frac = 1.0
        while True:
            try:
                unit.initialize(optarg={"max_iter": max_iter})
                return frac
            except InitializationError:
                if frac <= 0.5**max_halvings:
                    self._set_drive(1.0)
                    raise
            for v, val in zip(all_vars, saved):
                v.set_value(val, skip_validation=True)
            frac /= 2
            self._set_drive(frac)
            _log.info(
                f"{self.name}: WaterTAP stack initialization failed; retrying at "
                f"{frac:.4g} x the set-point drive"
            )

    def _ramp_drive(self, solver=None, min_step=1e-3, max_iter=100):
        """
        Bring the drive back to its set point after a reduced-drive initialization
        (see ``_initialize_watertap_stack``), with block solves (inlet fixed) and an
        adaptive step like ``_ramp_film_homotopy``. Returns True if it ramped.
        """
        frac = getattr(self, "_drive_fraction", 1.0)
        if frac >= 1:
            return False
        if solver is None:
            solver = get_solver()
        all_vars = list(self.component_data_objects(Var, descend_into=True))
        old_max_iter = solver.options.get("max_iter")
        solver.options["max_iter"] = max_iter
        try:
            with self._block_solve_context():
                cur, step = frac, frac
                while cur < 1:
                    nxt = min(1.0, cur + step)
                    saved = [v.value for v in all_vars]
                    self._set_drive(nxt)
                    result = solver.solve(self)
                    _log.info(
                        f"{self.name}: drive {nxt:.4g} x set point: "
                        f"{result.solver.termination_condition}"
                    )
                    if check_optimal_termination(result):
                        cur = nxt
                        step *= 1.5
                        self.rescale_unit_variables()
                    else:
                        for v, val in zip(all_vars, saved):
                            v.set_value(val, skip_validation=True)
                        step /= 2
                        if step < min_step:
                            raise InitializationError(
                                f"{self.name}: drive ramp to the set point stalled at "
                                f"{cur:.4g} x the set point."
                            )
        finally:
            self._set_drive(1.0)
            if old_max_iter is None:
                del solver.options["max_iter"]
            else:
                solver.options["max_iter"] = old_max_iter
        return True
