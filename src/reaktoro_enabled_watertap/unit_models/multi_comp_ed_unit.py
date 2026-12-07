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
Multi-component electrodialysis (ED) unit with mineral-scaling prediction at the
membrane/solution interface.

Wraps WaterTAP's ``Electrodialysis1D`` (fed by a pH-tracking splitter that divides the
inlet between diluate and concentrate) and adds a charge-conserving correction to
membrane back-diffusion (0), a hydrodynamic concentrate-side diffusion layer (0b) and
three layers of interfacial physics, in the order they are evaluated:

1. Ion-specific concentration polarization with electroneutrality
   ---------------------------------------------------------------
   WaterTAP applies one polarization factor to every ion,
   ``c_int = c_b (1 +/- i/i_lim)``. That is the binary-electrolyte (NaCl) result: it is
   neutral by construction but it polarizes Ca2+ exactly as much as Na+, which misses
   the point for scaling. Here each ion gets its own linear film (Nernst layer) balance.
   The difference between what the membrane carries and what solution migration supplies
   must be made up by diffusion across a layer of thickness delta:

       c*_j = c_b,j + s * m * (eta * t_m,j - t_b,j) * i * delta / (z_j F D_j)

   with s = +1 on the concentrate side and -1 on the diluate side, and m = +1 for the CEM
   and -1 for the AEM. Because D_j and t_j are ion-specific, sum(z_j c*_j) != 0 in
   general. Electroneutrality is restored with the electric field that develops in the
   diffusion layer: one dimensionless diffusion-layer potential Phi (= F dpsi / RT) per
   surface, so that

       c_int,j = c*_j * exp(-z_j Phi)        and        sum_j z_j c_int,j = 0.

   For a binary electrolyte this reduces, to first order in i/i_lim, to WaterTAP's
   expression with the ambipolar salt diffusivity (the same D_eff that WaterTAP's
   ``dl_thickness_x`` uses), so the two models agree for NaCl.

2. Membrane fixed charge (``membrane_charge_model``, a ``MembraneChargeModel``)
   ----------------------------------------------------------------------------
   Model-choice options are StrEnums (``MembraneChargeModel``, ``MembraneTransportNumbers``,
   ``MembraneDiffusionBasis``, ``IonSpecificSurfaces``, ``ConcentrateDLThicknessMethod``,
   ``InterfaceConcentrationModel``, ``InterfaceChargeBalance``);
   plain strings are accepted and compare equal, e.g. ``"donnan"``.

   ``MembraneChargeModel.donnan`` (default): fixed charge concentration X inside each membrane
   (``fixed_charge_concentration``). At each of the four membrane faces the membrane
   phase is in equilibrium with the adjacent electroneutral solution c_int:

       cbar_j = K_j * c_int,j * exp(-z_j * y_D)               (partitioning)
       sum_j z_j cbar_j = +X (CEM, fixed charge -X),  -X (AEM)  (membrane electroneutrality)

   y_D = F*Delta_phi_D/RT is the Donnan potential (membrane minus solution). Counter-ions
   are enriched and co-ions excluded, multivalent counter-ions most. K_j
   (``membrane_selectivity_coefficient[mem, j]``, default 1 = ideal Donnan) is a
   specific selectivity (affinity) coefficient: the part of the partition that charge
   alone does not explain, i.e. the ratio of solution to membrane activity
   coefficients, or exp(mu_j) in the ion-affinity form of Mubita et al. (2022). Only
   ratios of K_j between ions of the same membrane matter. Set K_j through the
   ``membrane_selectivity`` option, or fit it to a measured permselectivity with
   ``fit_membrane_selectivity`` (see "Ion-selective membranes" below). The membrane
   phase feeds back into ED performance through two options:

   * ``membrane_transport_numbers=MembraneTransportNumbers.donnan``: transport numbers follow the local membrane
     composition on the face an ion migrates in from (diluate face for counter-ions,
     concentrate face for co-ions),

         tbar_j = z_j^2 Dbar_j cbar_j,up / sum_k z_k^2 Dbar_k cbar_k,up

     so a depleted ion's transport number goes to zero. These replace the fixed
     ``ion_trans_number_membrane`` in the mass-transfer and film equations; WaterTAP's own
     diffusion-layer thickness and membrane-potential equations still use the fixed
     (nominal) values.
   * ``membrane_diffusion_basis=MembraneDiffusionBasis.membrane_coion``: back-diffusion is driven by the
     co-ion membrane-phase gradient (classical co-ion-limited salt leakage); counter-ions
     follow through the zero-current correction (0). ``membrane`` also lets counter-ions
     interdiffuse down their membrane-phase gradients; with ideal partitioning this makes
     Ca2+ cycle through the membrane (low current efficiency). ``solution`` is
     WaterTAP-like.

   ``MembraneChargeModel.none``: no membrane charge model; fixed transport numbers, solution-driven
   back-diffusion.

3. Reaktoro scaling tendency
   -------------------------
   Reaktoro is given the *electroneutral* interface composition (c_int) on the
   concentrate-side surface of each membrane at the channel outlet. Across the Donnan
   interface each ion is in electrochemical equilibrium, so for any neutral mineral
   M = sum_j nu_j ion_j (sum_j nu_j z_j = 0) the Boltzmann factors cancel in the ion
   activity product:

       prod_j cbar_j^nu_j = prod_j c_int,j^nu_j * exp(-y_D * sum_j nu_j z_j) = prod_j c_int,j^nu_j

   The saturation index inside the membrane (or within any double layer at its charged
   surface) therefore equals the saturation index at the interface (ideal-solution limit). The same cancellation
   applies to acid/base speciation. This is why the membrane-phase
   concentrations must *not* be passed to Reaktoro: they are not charge balanced, and
   reaktoro-pse would force them neutral by adding or removing the charge-balance
   element (Cl by default), which gives a wrong answer. The membrane charge changes the
   saturation index only through non-ideal effects (activity coefficients at the surface
   ionic strength, ion size, dielectric decrement) and indirectly, through transport
   numbers and back-diffusion, which change the concentrate composition.

0. Charge-conserving membrane back-diffusion (prerequisite)
   --------------------------------------------------------
   WaterTAP's ion mass-transfer term adds plain Fickian back-diffusion through each
   membrane, D_m,j / L * (c_conc,j - c_dil,j), separately for every ion. When D_m,j
   differs between ions this carries a net electric current that is not part of the
   applied current (about 10% of it for the brackish test water), so the bulk channels
   drift away from electroneutrality along the stack. Interface electroneutrality then
   contradicts the bulk. In a real membrane the diffusion (membrane) potential drives a
   migration flux that cancels the net diffusion current, and the membrane transport
   numbers set how that flux is shared among ions:

       N_j,mem = N_j,mem^Fick - (t_mem,j / z_j) * sum_k z_k N_k,mem^Fick

   With ``electroneutral_membrane_diffusion=True`` (default) WaterTAP's ion
   mass-transfer constraints are replaced by this zero-current form. For NaCl with
   equal D_m for Na+ and Cl- the correction is zero, so the results match WaterTAP.

0b. Concentrate-side diffusion-layer thickness
   --------------------------------------------
   WaterTAP's concentrate-side film thickness, F*D*c_conc/(i_lim,dil*(t_m - t)), equals
   delta_dil * c_conc/c_dil. At high desalination ratios it exceeds the channel height
   (the model becomes singular) and over-predicts concentrate-side polarization. With
   ``concentrate_dl_thickness=ConcentrateDLThicknessMethod.hydrodynamic`` (default) it is
   delta_conc = delta_dil * (Q_dil/Q_conc)**0.5, i.e. set by channel hydrodynamics.

Membrane transport properties
-----------------------------
``set_fixed_operation`` fixes ``ion_trans_number_membrane`` and
``solute_diffusivity_membrane`` for every ion from ``ION_PROPERTIES`` (literature data
for standard homogeneous membranes, mainly Neosepta CMX/AMX, with estimates where no
measurement was found; see the comment above ``ION_PROPERTIES``) via
``calculate_membrane_transport_numbers``. With
``estimate_membrane_transport_properties=True`` (default) they are recomputed from the
actual inlet composition at initialization; set it to False to supply your own values.

Ion-selective membranes
-----------------------
A membrane that prefers some counter-ions over others (monovalent-selective CEMs and
AEMs, nitrate-selective AEMs, Li-selective CEMs) is described by the selectivity
coefficients K_j of section 2, e.g. for a Li-selective CEM on a Li/Mg brine::

    MultiCompEDUnit(..., membrane_selectivity={"cem": {"Mg_2+": 0.05}})

or, from a measured permselectivity P_B^A = (J_A/c_A)/(J_B/c_B) at a reference
solution (low current, well-mixed)::

    m.fs.ed.fit_membrane_selectivity("cem", "Li_+", "Mg_2+", P=4.6,
                                     conc_mol_m3={"Li_+": 50, "Mg_2+": 50, "Cl_-": 150})

In the Donnan model P_B^A = (z_A Dbar_A K_A exp(-z_A y_D)) / (z_B Dbar_B K_B exp(-z_B y_D)),
so K_A/K_B follows from P, the membrane diffusivities and the Donnan potential of the
reference solution. Because y_D changes with concentration, the same K gives a different
P at other concentrations (for a CEM, P_Mg/Li rises as the solution gets more dilute), so
fit K at a solution close to the one modeled. With ``MembraneChargeModel.none`` K_j
scales the permselectivity (``selectivity_ref``) used for the fixed transport numbers
instead.

Assumptions and limitations
---------------------------
* The bulk feed should be charge balanced (e.g. ``MultiCompFeed(...,
  reconcile_using_reaktoro=True)``). The interface model is built on an electroneutral
  bulk; ``check_bulk_charge_balance`` warns at initialization when it is not.
* pH: no speciation is done in the stack. Both outlets (``outlet_diluate``,
  ``outlet_concentrate``) carry the feed pH. In reality removing HCO3- (but not
  CO2) lowers the diluate pH slightly and raises the concentrate pH; this is small
  below the limiting current.
* Interface pH: the bulk pH of the feed (splitter) is used as the interface pH. Water
  splitting near or above the limiting current is not modeled, so pH shifts caused by it
  (e.g. Mg(OH)2 on the diluate side of the AEM) are not captured.
* ``ion_specific_surfaces`` defaults to all four faces with the Donnan model and to the
  concentrate-side faces otherwise. On the diluate side with *fixed* transport numbers
  the film model can predict negative surface concentrations near the limiting current,
  because a real membrane's transport numbers depend on concentration; with Donnan
  transport numbers it instead limits the transport of a depleted ion to what film
  diffusion can supply. Initialization uses a homotopy on the diluate-side film term
  (see ``initialize_unit``).
* Membrane-phase back-diffusion is neglected in the diffusion-layer flux balance. It is
  still included in the WaterTAP channel mass balances.
* Scaling is evaluated at the channel outlet (last finite-element node), where the
  concentrate is most concentrated in co-current operation.
"""
import math
from enum import StrEnum

from pyomo.common.config import ConfigValue, In
from pyomo.environ import (
    Constraint,
    Expression,
    Param,
    Set,
    Var,
    check_optimal_termination,
    exp,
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
from reaktoro_enabled_watertap.utils.reaktoro_utils import (
    ReaktoroOptionsContainer,
    ViablePrecipitants,
    ViableReagents,
)
from reaktoro_enabled_watertap.utils.watertap_flowsheet_block import (
    WaterTapFlowsheetBlockData,
)

_log = idaeslog.getLogger(__name__)

# Which electrode-side surface of each membrane faces which channel (WaterTAP convention)
CONC_SIDE = {"cem": "cathode_left", "aem": "anode_right"}
DIL_SIDE = {"cem": "anode_right", "aem": "cathode_left"}
# m in the film equation; also -sign of the fixed membrane charge
MEM_SIGN = {"cem": 1, "aem": -1}


class MembraneChargeModel(StrEnum):
    """Model for the fixed charge of the ion exchange membranes"""

    donnan = "donnan"  # fixed-charge concentration in the membrane, Donnan equilibrium
    none = "none"  # no membrane charge model


class MembraneTransportNumbers(StrEnum):
    """Source of the membrane transport numbers in the mass-transfer and film equations"""

    donnan = "donnan"  # local membrane-phase (Donnan) composition
    fixed = "fixed"  # fixed ion_trans_number_membrane


class MembraneDiffusionBasis(StrEnum):
    """Concentrations driving back-diffusion through the membrane"""

    membrane = "membrane"  # membrane-phase gradient of every ion
    membrane_coion = "membrane_coion"  # membrane-phase gradient of co-ions only
    solution = "solution"  # solution concentrations at the membrane faces (WaterTAP)


class IonSpecificSurfaces(StrEnum):
    """Membrane surfaces that use the ion-specific interface model"""

    concentrate = "concentrate"  # the two concentrate-side faces
    all = "all"  # all four faces


class InterfaceConcentrationModel(StrEnum):
    """Model for the solution composition at the membrane interfaces"""

    ion_specific = "ion_specific"  # per-ion film balance, diffusion-layer potential
    uniform = "uniform"  # WaterTAP's single polarization factor for all ions


class InterfaceChargeBalance(StrEnum):
    """Charge balance imposed at each membrane interface"""

    strict = "strict"  # sum_j z_j c_int,j = 0
    match_bulk = "match_bulk"  # interface keeps the bulk charge imbalance


class ConcentrateDLThicknessMethod(StrEnum):
    """Diffusion-layer thickness on the concentrate-side surfaces"""

    hydrodynamic = "hydrodynamic"  # delta_dil * (v_dil/v_conc)**0.5
    watertap = "watertap"  # WaterTAP's concentration-based expression


def _optional_enum(enum_cls):
    """ConfigValue domain: None (resolved at build) or a member/name of enum_cls"""
    in_enum = In(enum_cls)

    def domain(value):
        return None if value is None else in_enum(value)

    domain.domain_name = lambda: f"None or {enum_cls.__name__}"
    return domain


def _selectivity_dict(value):
    """ConfigValue domain for membrane_selectivity: None, {mem: {ion: K}} or
    {(mem, ion): K}; returns {(mem, ion): K} with mem in ("cem", "aem") and K > 0"""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("membrane_selectivity must be a dict")
    out = {}
    for key, v in value.items():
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

# Ion and membrane data. Sources, table/page locations and derivations for every value
# are in the parameter-source table (kurby/docs/ion_properties_sources.xlsx). Tags:
#   CRC  CRC Handbook of Chemistry and Physics, "Ionic Conductivity and Diffusion at
#        Infinite Dilution" (P. Vanysek): equivalent conductivity, aqueous diffusivity
#   S19  Sarapulova et al., Membranes 9 (2019) 84, Table 4 (Neosepta CMX, gel phase)
#   S21  Sarapulova et al., Int. J. Mol. Sci. 22 (2021) 1415, Table 3 (Neosepta AMX)
#   L20  Luo, Roghmans, Wessling, J. Membr. Sci. 597 (2020) 117645, Tables 3-4 (CMX)
#   E25  Elozeiri et al., J. Membr. Sci. 718 (2025) 123636, Table 1
#   M22  Mubita et al., Sep. Purif. Technol. 292 (2022) 120944, Tables 1-2 (AMX)
# Units: molar mass g/mol; equivalent conductivity S cm2/eq (per equivalent, e.g.
# 1/2 Mg2+); diffusion_coefficient 1e-9 m2/s (25 C, infinite dilution);
# membrane_diffusion_coefficient 1e-10 m2/s (counter-ion in a standard homogeneous
# CEM/AEM, used for both membranes); drag_factor = D_aq / D_m; electrical_mobility
# 1e-8 m2/(V s) = |z| F D_aq / RT (Einstein relation, as in MCAS); selectivity_ref:
# permselectivity relative to Na+ (cations) or Cl- (anions), (J_i/c_i)/(J_ref/c_ref),
# used for the fixed (nominal) membrane transport numbers. "estimate" and
# "placeholder" mark values without a direct measurement (see the source table).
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
            description="Defines if to add Calcium and Magnesium hardness precipitate output",
            doc="""
            This will calculate Calcium (if present), Magnesium (if present) and Total hardness as CaCO3.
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
            If True, pE is carried through the unit like pH: the inlet port takes the
            feed pE (splitter), both outlets keep it (no redox chemistry in the
            stack) and pass it downstream, and the scaling blocks use it as an input.
            Upstream and downstream units must also be built with track_pE=True.
            """,
        ),
    )
    CONFIG.declare(
        "selected_reagents",
        ConfigValue(
            default=["CaO", "Na2CO3"],
            description="List of reagents to add to reactor",
            doc="""
            This selects reagents from ViableReagents class and adds them to reactor. 
            Default available reagents are CaO, and Na2CO3. 
            To add additional reagents, pass initialized ViableReagent
            object with registered new reagents into viable_reagents config option.
            """,
        ),
    )

    CONFIG.declare(
        "viable_reagents",
        ConfigValue(
            default=None,
            description="ViableReagents class that defines all possible reagents",
            doc="""
                Should be a ViableReagents class that contains all of the selected reagents
            """,
        ),
    )
    CONFIG.declare(
        "selected_precipitants",
        ConfigValue(
            default=["Calcite"],
            description="List of precipitants that should form in the reactor",
            doc="""
            This selects precipitants to form in reactor from Viableprecipitants class and adds them to reactor. 
            Default available precipitants are Calcite, Gypsum, and Brucite.
            To add additional precipitants, pass initialized Viableprecipitants
            object with registered new precipitants into selected_precipitants config option.
            """,
        ),
    )
    CONFIG.declare(
        "viable_precipitants",
        ConfigValue(
            default=None,
            description="Viableprecipitants class that defines all possible precipitants that can form",
            doc="""
                Should be a Viableprecipitants class that defines information for all formed precipitants
            """,
        ),
    )
    CONFIG.declare(
        "ed_options_dict",
        ConfigValue(
            default=None,
            description="Options for ED, will override the defaults",
            doc="""
            Provide dict with options to change CONFIG defaults in ED model,
            This will update default dictionary. 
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
            {'Scalant': maximum scaling tendency}. Scaling tendency is tracked at the
            concentrate-side surface of both the CEM and the AEM. The maximum-scaling
            constraints are deactivated until set_optimization_operation is called.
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
            migration shared according to membrane transport numbers (see module
            docstring). Keeps the bulk channels electroneutral.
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
            InterfaceConcentrationModel.ion_specific: per-ion film balance plus a diffusion-layer potential
            that enforces electroneutrality (see module docstring).
            """,
        ),
    )
    CONFIG.declare(
        "concentrate_dl_thickness",
        ConfigValue(
            default=ConcentrateDLThicknessMethod.hydrodynamic,
            domain=In(ConcentrateDLThicknessMethod),
            description="Diffusion-layer thickness on the concentrate-side surfaces",
            doc="""
            ConcentrateDLThicknessMethod.hydrodynamic: delta_conc = delta_dil(same membrane) *
            (v_dil/v_conc)**0.5. The film thickness D/k_m is set by the channel
            hydrodynamics (k_m ~ v**0.5, as in the Empirical limiting-current
            correlation and Sh ~ Re**0.5), not by concentration.
            ConcentrateDLThicknessMethod.watertap: WaterTAP's expression, F*D*c_conc/(i_lim*(t_m - t)), which uses
            the concentrate concentration with the *diluate* limiting current, i.e.
            delta_conc = delta_dil * c_conc/c_dil. At high desalination ratios this
            exceeds the channel height (the bulk-resistance term turns negative and the
            model becomes singular) and over-predicts concentrate-side polarization.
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
            of ion j into the membrane (section 2 of the module docstring), so the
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
        if self.config.viable_reagents is None:
            self.config.viable_reagents = ViableReagents()
        if self.config.viable_precipitants is None:
            self.config.viable_precipitants = ViablePrecipitants()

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
        if (
            self.unit.config.limiting_current_density_method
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
            # no speciation in the stack: both outlets keep the feed pH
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
        if (
            self.config.concentrate_dl_thickness
            == ConcentrateDLThicknessMethod.hydrodynamic
        ):
            self.build_concentrate_dl_thickness()
        if self.config.electroneutral_membrane_diffusion:
            self.build_electroneutral_mass_transfer()
        if (
            self.config.interface_concentration_model
            == InterfaceConcentrationModel.ion_specific
        ):
            self.build_ion_specific_interface()
        if self.config.add_reaktoro_chemistry:
            self.build_scaling_constraints()
            self.build_interface_composition()
            self.add_reaktoro_chemistry()

        # reporting expressions; they use the membrane phase and back-diffusion above
        self.build_mass_transfer_diagnostics()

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
            self.fixed_charge_concentration.fix(4800)  # mol/m3 = 4.8 mol/L

        # membrane transport numbers and diffusivities for every ion; recomputed from
        # the actual inlet at initialization if estimate_membrane_transport_properties
        self.calculate_membrane_transport_numbers()
        # neutral solutes (e.g. silica) are not carried by current; their membrane
        # diffusivity is unknown for most membranes, so default to no transport
        for (mem, j), dvar in self.unit.solute_diffusivity_membrane.items():
            if j not in self.unit.ion_set and not dvar.fixed:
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

    def calculate_membrane_transport_numbers(self, concentrations=None):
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

        Args:
            concentrations: dict {ion: concentration in mg/L}; default is the inlet
                composition (or 1 mg/L of each ion if the inlet has no values yet).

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
        conc = {j: concentrations[j] / ION_PROPERTIES[j]["molar_mass"] for j in ions}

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
        # default 4.8 mol/L: see the reference in set_fixed_operation (Mubita et al. 2022)
        self.fixed_charge_concentration = Var(
            mems,
            initialize=4800,
            bounds=(0, None),
            units=pyunits.mol / pyunits.m**3,
            doc="Magnitude of the fixed charge concentration per volume of membrane "
            "water (CEM negative, AEM positive); fixed in set_fixed_operation "
            "(4800 mol/m3 = 4.8 mol/L)",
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
            doc="Specific selectivity coefficient K_j of the Donnan partition "
            "(1 = ideal; set by the membrane_selectivity option)",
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
        Warn if the inlet composition is not electroneutral (relative to total equivalents)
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
            _log.warning(
                f"Inlet charge imbalance is {imbalance:.1%} of total equivalents. The "
                "interface model assumes an electroneutral bulk; charge balance the feed "
                "(e.g. MultiCompFeed(reconcile_using_reaktoro=True))."
            )
        return imbalance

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

    def build_concentrate_dl_thickness(self):
        unit = self.unit
        time = unit.flowsheet().time

        @self.Constraint(unit.membrane_set, time, self.length_domain)
        def eq_dl_thickness_concentrate(b, mem, t, x):
            """Concentrate-side film thickness from the diluate-side one (same
            membrane) and the channel velocity ratio, k_m ~ v**0.5"""
            q_dil = unit.diluate.properties[t, x].flow_vol_phase["Liq"]
            q_conc = unit.concentrate.properties[t, x].flow_vol_phase["Liq"]
            return (
                unit.dl_thickness_x[mem, CONC_SIDE[mem], t, x]
                == unit.dl_thickness_x[mem, DIL_SIDE[mem], t, x]
                * (q_dil / q_conc) ** 0.5
            )

        self.eq_dl_thickness_concentrate.deactivate()

    def activate_concentrate_dl_thickness(self):
        """Swap WaterTAP's concentrate-side dl_thickness equations for the hydrodynamic one"""
        unit = self.unit
        for (mem, t, x), con in self.eq_dl_thickness_concentrate.items():
            wt = unit.eq_dl_thickness[mem, CONC_SIDE[mem], t, x]
            wt.deactivate()
            con.activate()
            sf = iscale.get_scaling_factor(
                unit.dl_thickness_x[mem, DIL_SIDE[mem], t, x]
            )
            if sf is None:
                sf = 1 / max(value(unit.dl_thickness_x[mem, DIL_SIDE[mem], t, x]), 1e-8)
            iscale.constraint_scaling_transform(con, sf)
            calculate_variable_from_constraint(
                unit.dl_thickness_x[mem, CONC_SIDE[mem], t, x], con
            )

    def deactivate_concentrate_dl_thickness(self):
        unit = self.unit
        for (mem, t, x), con in self.eq_dl_thickness_concentrate.items():
            unit.eq_dl_thickness[mem, CONC_SIDE[mem], t, x].activate()
            con.deactivate()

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
        unit = self.unit
        ions = unit.config.property_package.ion_set
        time = unit.flowsheet().time
        surfaces = [(mem, CONC_SIDE[mem]) for mem in unit.membrane_set]
        if self.config.ion_specific_surfaces == IonSpecificSurfaces.all:
            surfaces += [(mem, DIL_SIDE[mem]) for mem in unit.membrane_set]
        self.interface_surface_set = Set(dimen=2, initialize=surfaces, ordered=True)

        self.interface_potential_dl = Var(
            self.interface_surface_set,
            time,
            self.length_domain,
            initialize=0,
            bounds=(-20, 20),
            units=pyunits.dimensionless,
            doc="Dimensionless diffusion-layer potential (F*dpsi/RT) enforcing interfacial electroneutrality",
        )

        self.film_homotopy = Param(
            initialize=1.0,
            mutable=True,
            units=pyunits.dimensionless,
            doc="Homotopy factor on the diluate-side film depletion term (1 = full model)",
        )

        @self.Expression(self.interface_surface_set, time, self.length_domain, ions)
        def conc_interface_film(b, mem, side, t, x, j):
            """Linear film-model surface concentration before the electroneutrality correction"""
            s = 1 if side == CONC_SIDE[mem] else -1
            lam = 1 if side == CONC_SIDE[mem] else b.film_homotopy
            dil = unit.diluate.properties[t, x]
            return self._bulk_props(mem, side, t, x).conc_mol_phase_comp[
                "Liq", j
            ] + lam * s * MEM_SIGN[mem] * (
                unit.current_utilization * self._membrane_trans_number(mem, t, x, j)
                - dil.trans_num_phase_comp["Liq", j]
            ) * unit.current_density_x[
                t, x
            ] * unit.dl_thickness_x[
                mem, side, t, x
            ] / (
                self._z(j) * self._F * dil.diffus_phase_comp["Liq", j]
            )

        @self.Expression(self.interface_surface_set, time, self.length_domain, ions)
        def conc_interface_ion_specific(b, mem, side, t, x, j):
            return b.conc_interface_film[mem, side, t, x, j] * exp(
                -self._z(j) * b.interface_potential_dl[mem, side, t, x]
            )

        @self.Constraint(self.interface_surface_set, time, self.length_domain)
        def eq_interface_electroneutrality(b, mem, side, t, x):
            lhs = sum(
                self._z(j) * b.conc_interface_ion_specific[mem, side, t, x, j]
                for j in ions
            )
            if (
                self.config.interface_charge_balance
                == InterfaceChargeBalance.match_bulk
            ):
                props = self._bulk_props(mem, side, t, x)
                return lhs == sum(
                    self._z(j) * props.conc_mol_phase_comp["Liq", j] for j in ions
                )
            return lhs == 0

        @self.Constraint(self.interface_surface_set, time, self.length_domain, ions)
        def eq_interface_conc_ion_specific(b, mem, side, t, x, j):
            return (
                unit.conc_mem_surf_mol_x[mem, side, t, x, j]
                == b.conc_interface_ion_specific[mem, side, t, x, j]
            )

        # WaterTAP's uniform polarization constraints stay active until initialization is
        # done; activate_ion_specific_interface() swaps them out.
        self.eq_interface_electroneutrality.deactivate()
        self.eq_interface_conc_ion_specific.deactivate()

    def activate_ion_specific_interface(self):
        """Replace WaterTAP's uniform polarization with the ion-specific model"""
        unit = self.unit
        for mem, side in self.interface_surface_set:
            for t in unit.flowsheet().time:
                for x in self.length_domain:
                    self.eq_interface_electroneutrality[mem, side, t, x].activate()
                    for j in unit.config.property_package.ion_set:
                        unit.eq_conc_polarization_ratio[mem, side, t, x, j].deactivate()
                        self.eq_interface_conc_ion_specific[
                            mem, side, t, x, j
                        ].activate()

    def deactivate_ion_specific_interface(self):
        """Revert to WaterTAP's uniform polarization"""
        unit = self.unit
        for mem, side in self.interface_surface_set:
            for t in unit.flowsheet().time:
                for x in self.length_domain:
                    self.eq_interface_electroneutrality[mem, side, t, x].deactivate()
                    for j in unit.config.property_package.ion_set:
                        unit.eq_conc_polarization_ratio[mem, side, t, x, j].activate()
                        self.eq_interface_conc_ion_specific[
                            mem, side, t, x, j
                        ].deactivate()

    def initialize_ion_specific_interface(self):
        unit = self.unit
        ions = unit.config.property_package.ion_set
        for mem, side in self.interface_surface_set:
            for t in unit.flowsheet().time:
                for x in self.length_domain:
                    for j in ions:
                        if value(self.conc_interface_film[mem, side, t, x, j]) <= 0:
                            _log.warning(
                                f"Film-model surface concentration of {j} at "
                                f"{mem}/{side}, x={x} is non-positive; the ion is "
                                "transported faster than the diffusion layer can supply "
                                "it (check transport numbers / current density)."
                            )
                    props = self._bulk_props(mem, side, t, x)
                    sf = 1 / max(
                        sum(
                            abs(value(self._z(j)))
                            * value(props.conc_mol_phase_comp["Liq", j])
                            for j in ions
                        ),
                        1e-8,
                    )
                    iscale.constraint_scaling_transform(
                        self.eq_interface_electroneutrality[mem, side, t, x], sf
                    )
                    calculate_variable_from_constraint(
                        self.interface_potential_dl[mem, side, t, x],
                        self.eq_interface_electroneutrality[mem, side, t, x],
                    )
                    for j in ions:
                        cvar = unit.conc_mem_surf_mol_x[mem, side, t, x, j]
                        calculate_variable_from_constraint(
                            cvar,
                            self.eq_interface_conc_ion_specific[mem, side, t, x, j],
                        )
                        csf = iscale.get_scaling_factor(cvar)
                        if csf is None:
                            csf = 1 / max(value(cvar), 1e-8)
                            iscale.set_scaling_factor(cvar, csf)
                        iscale.constraint_scaling_transform(
                            self.eq_interface_conc_ion_specific[mem, side, t, x, j],
                            csf,
                        )

    def build_scaling_constraints(self):
        """Builds scaling tendency variables/limits for each membrane"""
        scalants = list(self.config.selected_scalants.keys())
        mems = self.unit.membrane_set
        self.scaling_tendency = Var(
            mems, scalants, initialize=1, units=pyunits.dimensionless
        )
        self.maximum_scaling_tendency = Var(
            mems,
            scalants,
            initialize=lambda b, mem, s: self.config.selected_scalants[s],
            units=pyunits.dimensionless,
        )
        self.maximum_scaling_tendency.fix()

        @self.Constraint(mems, scalants)
        def eq_max_scaling_tendency(b, mem, s):
            return b.scaling_tendency[mem, s] <= b.maximum_scaling_tendency[mem, s]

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
        Pseudo-flows (mol/s) describing interface composition for Reaktoro.

        Ions use the electroneutral interface concentration times concentrate volumetric
        flow; water and neutral solutes use the bulk concentrate flows, so molalities are
        c_int / c_bulk times the bulk molality.
        """
        unit = self.unit
        pkg = unit.config.property_package
        t0, xL = self._t0, self._x_out
        props = unit.concentrate.properties[t0, xL]
        props.flow_vol_phase
        props.flow_mol_phase_comp

        self.interface_flow_mol_phase_comp = Var(
            unit.membrane_set,
            ["Liq"],
            pkg.component_list,
            initialize=1,
            bounds=(0, None),
            units=pyunits.mol / pyunits.s,
            doc="Interface composition (concentrate side, outlet) passed to Reaktoro",
        )

        @self.Constraint(unit.membrane_set, pkg.component_list)
        def eq_interface_flow_mol_phase_comp(b, mem, j):
            if j in pkg.ion_set:
                return b.interface_flow_mol_phase_comp[
                    mem, "Liq", j
                ] == unit.conc_mem_surf_mol_x[
                    mem, CONC_SIDE[mem], t0, xL, j
                ] * pyunits.convert(
                    props.flow_vol_phase["Liq"], to_units=pyunits.m**3 / pyunits.s
                )
            return (
                b.interface_flow_mol_phase_comp[mem, "Liq", j]
                == props.flow_mol_phase_comp["Liq", j]
            )

    def add_reaktoro_chemistry(self):
        """
        Add one Reaktoro block per membrane, at the concentrate-side surface of the outlet node
        """
        unit = self.unit
        pkg = unit.config.property_package
        props = unit.concentrate.properties[self._t0, self._x_out]
        self.scaling_blocks = {}
        for mem in unit.membrane_set:
            outputs = {
                ("scalingTendency", s): self.scaling_tendency[mem, s]
                for s in self.config.selected_scalants
            }
            composition = {
                ("Liq", j): self.interface_flow_mol_phase_comp[mem, "Liq", j]
                for j in pkg.component_list
            }
            opts = ReaktoroOptionsContainer()
            opts.system_state_option("temperature", props.temperature)
            opts.system_state_option("pressure", props.pressure)
            # the blocks evaluate concentrate-side surfaces
            opts.system_state_option("pH", self._inlet_pH("concentrate"))
            if self.config.track_pE:
                opts.system_state_option("pE", self._inlet_pE("concentrate"))
            opts.aqueous_phase_option("composition", composition)
            opts["outputs"] = outputs
            opts.update_with_user_options(self.config.reaktoro_options)
            iscale.set_scaling_factor(props.pressure, 1e-5)
            self.add_component(f"scaling_block_{mem}", ReaktoroBlock(**opts))
            self.scaling_blocks[mem] = self.find_component(f"scaling_block_{mem}")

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

        def evaluate(mem, comp):
            for j, v in comp.items():
                comp_vars[mem, "Liq", j].set_value(max(v, 0), skip_validation=True)
            self.scaling_blocks[mem].initialize()
            return {s: value(self.scaling_tendency[mem, s]) for s in scalants}

        profile = {
            "position": nodes,
            "interface": {},
            "inlet_outlet_average": {},
            "bulk": {},
            "maximum": {},
            "outlet": {},
        }
        try:
            for mem in mems:
                pts = [evaluate(mem, self._scaling_composition(mem, x)) for x in nodes]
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
        finally:
            for k, v in saved.items():
                comp_vars[k].set_value(v, skip_validation=True)
            for blk in self.scaling_blocks.values():
                blk.initialize()
        for mem in mems:
            for s in scalants:
                profile["outlet"][mem, s] = value(self.scaling_tendency[mem, s])
        return profile

    def initialize_interface_composition(self):
        unit = self.unit
        props = unit.concentrate.properties[self._t0, self._x_out]
        for (mem, j), con in self.eq_interface_flow_mol_phase_comp.items():
            var = self.interface_flow_mol_phase_comp[mem, "Liq", j]
            calculate_variable_from_constraint(var, con)
            sf = iscale.get_scaling_factor(props.flow_mol_phase_comp["Liq", j])
            if sf is None:
                sf = 1 / max(value(var), 1e-12)
            iscale.set_scaling_factor(var, sf)
            iscale.constraint_scaling_transform(con, sf)

    def set_optimization_operation(self):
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
        if self.find_component("interface_potential_dl") is not None:
            iscale.set_scaling_factor(self.interface_potential_dl, 1)
        if self.config.add_reaktoro_chemistry:
            for (mem, s), var in self.scaling_tendency.items():
                sf = 1 / self.config.selected_scalants[s]
                iscale.set_scaling_factor(var, sf)
                iscale.set_scaling_factor(self.maximum_scaling_tendency[mem, s], sf)
                iscale.constraint_scaling_transform(
                    self.eq_max_scaling_tendency[mem, s], sf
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

    def initialize_sequence(self, include_reaktoro=True):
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
        self.unit.initialize()
        if (
            self.config.concentrate_dl_thickness
            == ConcentrateDLThicknessMethod.hydrodynamic
        ):
            self.activate_concentrate_dl_thickness()
        self.rescale_unit_variables()
        self.check_bulk_charge_balance()
        if self.config.membrane_charge_model == MembraneChargeModel.donnan:
            self.initialize_membrane_phase()
        if self.config.electroneutral_membrane_diffusion:
            self.activate_electroneutral_mass_transfer()
        if (
            self.config.interface_concentration_model
            == InterfaceConcentrationModel.ion_specific
        ):
            self.initialize_ion_specific_interface()
            self.activate_ion_specific_interface()
            # surface concentrations changed; update the membrane phase
            if self.config.membrane_charge_model == MembraneChargeModel.donnan:
                self.initialize_membrane_phase()
        if include_reaktoro:
            self.initialize_reaktoro()

    def initialize_reaktoro(self):
        if self.config.add_reaktoro_chemistry:
            self.initialize_interface_composition()
            for blk in self.scaling_blocks.values():
                blk.initialize()

    def initialize_unit(self, solver=None, homotopy_min_step=1e-3):
        """
        Initialize the unit.

        With ion-specific polarization on the diluate-side surfaces, the film model
        evaluated with the initial (nominal) transport numbers can predict negative
        surface concentrations for ions the membrane prefers (e.g. Ca2+), because the
        self-consistent reduction of their transport number is not known yet. In that
        case the diluate-side film depletion term is switched off (``film_homotopy`` = 0)
        for the initialization sequence and then ramped back to 1 with block-level
        solves (inlet state held fixed), before the Reaktoro blocks are initialized.
        """
        if not self._has_diluate_film_surfaces():
            self.initialize_sequence()
            return
        self.film_homotopy.set_value(0)
        self.initialize_sequence(include_reaktoro=False)
        self._ramp_film_homotopy(solver, homotopy_min_step)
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
                for s in self.config.selected_scalants:
                    state[key][f"Scaling tendency {s}"] = self.scaling_tendency[mem, s]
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
        if side == CONC_SIDE[mem]:
            return self.unit.concentrate.properties[t, x]
        return self.unit.diluate.properties[t, x]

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

    def _ramp_film_homotopy(self, solver, min_step):
        if solver is None:
            solver = get_solver()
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
            list(self.scaling_blocks.values())
            if self.config.add_reaktoro_chemistry
            else []
        )
        for blk in rkt_blocks:
            blk.deactivate()
        all_vars = list(self.component_data_objects(Var, descend_into=True))
        try:
            dof = degrees_of_freedom(self)
            if dof != 0:
                raise InitializationError(
                    f"{self.name}: expected 0 degrees of freedom for the homotopy "
                    f"solves with the inlet fixed, got {dof}."
                )
            cur, step = None, 0.25
            while cur is None or cur < 1:
                nxt = 0.0 if cur is None else min(1.0, cur + step)
                saved = [v.value for v in all_vars]
                self.film_homotopy.set_value(nxt)
                result = solver.solve(self)
                if check_optimal_termination(result):
                    cur = nxt
                    step *= 1.5
                    self.rescale_unit_variables()
                elif cur is None:
                    raise InitializationError(
                        f"{self.name}: solve without diluate-side film depletion failed."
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
            for vd in newly_fixed:
                vd.unfix()
            for blk in rkt_blocks:
                blk.activate()
