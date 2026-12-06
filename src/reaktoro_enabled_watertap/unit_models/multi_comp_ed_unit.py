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

       cbar_j = c_int,j * exp(-z_j * y_D)                     (partitioning)
       sum_j z_j cbar_j = +X (CEM, fixed charge -X),  -X (AEM)  (membrane electroneutrality)

   y_D = F*Delta_phi_D/RT is the Donnan potential (membrane minus solution). Counter-ions
   are enriched and co-ions excluded, multivalent counter-ions most. Partition is ideal
   (no activity-coefficient ratio, no specific selectivity). The membrane phase feeds
   back into ED performance through two options:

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

   ``MembraneChargeModel.gouy_chapman``: fixed *surface* charge density sigma (``surface_charge_density``)
   on the concentrate-side surfaces, balanced by a diffuse layer of counter-ions. c_int
   is then the composition at the outer edge of the electric double layer (EDL); the
   surface potential y0 = F psi0/RT follows from the Grahame equation

       sigma^2 = 2 eps_r eps_0 R T * sum_j c_int,j (exp(-z_j y0) - 1)

   and the contact concentrations from c_s,j = c_int,j exp(-z_j y0). Outputs: surface
   potential, surface concentrations, surface pH (pH_s = pH + y0/ln10), Debye length.
   Membrane transport numbers are the fixed ``ion_trans_number_membrane``.

   ``MembraneChargeModel.none``: no membrane charge model; fixed transport numbers, solution-driven
   back-diffusion.

3. Reaktoro scaling tendency
   -------------------------
   Reaktoro is given the *electroneutral* EDL-edge composition (c_int) on the
   concentrate-side surface of each membrane at the channel outlet. Within the EDL (and
   across a Donnan interface) each ion is in electrochemical equilibrium, so for any
   neutral mineral M = sum_j nu_j ion_j (sum_j nu_j z_j = 0) the Boltzmann factors cancel
   in the ion activity product:

       prod_j c_s,j^nu_j = prod_j c_int,j^nu_j * exp(-y0 * sum_j nu_j z_j) = prod_j c_int,j^nu_j

   The saturation index at the charged surface (or inside the membrane) therefore equals
   the saturation index at the EDL edge (ideal-solution limit). The same cancellation
   applies to acid/base speciation. This is why the surface or membrane-phase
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
``solute_diffusivity_membrane`` for every ion from ``ION_PROPERTIES`` (placeholder data
for a generic CEM/AEM pair) via ``calculate_membrane_transport_numbers``. With
``estimate_membrane_transport_properties=True`` (default) they are recomputed from the
actual inlet composition at initialization; set it to False to supply your own values.

Assumptions and limitations
---------------------------
* The bulk feed should be charge balanced (e.g. ``MultiCompFeed(...,
  reconcile_using_reaktoro=True)``). The interface model is built on an electroneutral
  bulk; ``check_bulk_charge_balance`` warns at initialization when it is not.
* pH: no speciation is done in the stack. Both outlets (``outlet_diluate``,
  ``outlet_concentrate``) carry the feed pH. In reality removing HCO3- (but not
  CO2) lowers the diluate pH slightly and raises the concentrate pH; this is small
  below the limiting current.
* Interface pH: the bulk pH of the feed (splitter) is used as the EDL-edge pH. Water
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
from reaktoro_enabled_watertap.utils.watertap_flowsheet_block import (
    WaterTapFlowsheetBlockData,
)
from idaes.core.util.constants import Constants
from idaes.models.unit_models import Feed, Product, Separator
from idaes.core.util.initialization import propagate_state
from idaes.core.util.model_statistics import degrees_of_freedom
from pyomo.environ import (
    Var,
    Set,
    Param,
    Constraint,
    value,
    log,
    # abs,
    units as pyunits,
)
from pyomo.common.config import ConfigValue
from idaes.core import (
    declare_process_block_class,
)
from reaktoro_enabled_watertap.utils.reaktoro_utils import (
    ViablePrecipitants,
    ViableReagents,
    ReaktoroOptionsContainer,
)
from idaes.core import UnitModelCostingBlock
from reaktoro_enabled_watertap.utils import scale_utils as scu
from reaktoro_enabled_watertap.unit_models.multi_comp_ph_splitter import (
    SplitterPhUnit,
)
import idaes.core.util.scaling as iscale
from watertap.unit_models.electrodialysis_1D import (
    Electrodialysis1D,
    LimitingCurrentDensityMethod,
    ElectricalOperationMode,
    PressureDropMethod,
    FrictionFactorMethod,
    HydraulicDiameterMethod,
)

from watertap.property_models.multicomp_aq_sol_prop_pack import (
    MCASParameterBlock,
    ActivityCoefficientModel,
    DensityCalculation,
)
from watertap.core import ControlVolume1DBlock, InitializationMixin
from reaktoro_pse.reaktoro_block import ReaktoroBlock
from pyomo.network import Arc
from idaes.core.util.misc import add_object_reference
import math
from enum import StrEnum
from pyomo.environ import Expression, exp, sqrt
from pyomo.common.config import In
from pyomo.util.calc_var_value import calculate_variable_from_constraint
from idaes.core.util.exceptions import ConfigurationError, InitializationError
from pyomo.environ import check_optimal_termination
from watertap.core.solvers import get_solver
import idaes.logger as idaeslog

_log = idaeslog.getLogger(__name__)

# Which electrode-side surface of each membrane faces which channel (WaterTAP convention)
CONC_SIDE = {"cem": "cathode_left", "aem": "anode_right"}
DIL_SIDE = {"cem": "anode_right", "aem": "cathode_left"}
# m in the film equation; also -sign of the fixed membrane charge
MEM_SIGN = {"cem": 1, "aem": -1}


class MembraneChargeModel(StrEnum):
    """Model for the fixed charge of the ion exchange membranes"""

    donnan = "donnan"  # fixed-charge concentration in the membrane, Donnan equilibrium
    gouy_chapman = "gouy_chapman"  # surface charge, Gouy-Chapman/Grahame double layer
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


# Placeholder ion and membrane data for a generic commercial CEM/AEM pair (not a specific
# membrane): charge, molar mass (g/mol), limiting equivalent conductivity (S cm2/eq),
# bulk diffusivity (1e-9 m2/s), membrane-phase diffusivity (1e-10 m2/s), drag factor,
# electrical mobility (1e-8 m2/(V s)) and selectivity relative to Na+ (cations) or Cl-
# (anions). Used by MultiCompEDUnit.calculate_membrane_transport_numbers.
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
            description="if pE should be tracked in the model",
            doc="""
                    Providing True will add pE variable to the model and track it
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
            If True, a splitter will be included in the model build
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
            MembraneChargeModel.gouy_chapman: fixed surface charge density (surface_charge_density
            variable) with a Gouy-Chapman/Grahame double layer on the concentrate-side
            surfaces; gives surface potential, contact concentrations, surface pH shift
            and Debye length. Transport numbers are the fixed ion_trans_number_membrane.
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
            )
            self.splitter.splitter.mixed_state[0].flow_vol_phase
            self.splitter.splitter.mixed_state[0].conc_mass_phase_comp
            self.splitter.splitter.mixed_state[0].flow_mass_phase_comp
            self.register_port(
                "inlet",
                self.splitter.splitter.find_component("inlet"),
                {"pH": self.splitter.splitter.pH},
            )

        else:
            # TODO: add log statement about two inlet ports
            pass

        self.unit = Electrodialysis1D(**self.get_ed_config())
        if (
            self.unit.config.limiting_current_density_method
            == LimitingCurrentDensityMethod.Empirical
        ):
            self._build_empirical_limiting_current()

        add_object_reference(self, "length_domain", self.unit.diluate.length_domain)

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

        @self.Constraint()
        def eq_product_salinity(b):
            return b.product_salinity == sum(
                b.unit.diluate.properties[
                    0, b.length_domain.last()
                ].conc_mass_phase_comp["Liq", j]
                for j in b.unit.ion_set | b.unit.solute_set
            )

        @self.Constraint()
        def eq_disposal_salinity(b):
            return b.disposal_salinity == sum(
                b.unit.concentrate.properties[
                    0, b.length_domain.last()
                ].conc_mass_phase_comp["Liq", j]
                for j in b.unit.ion_set | b.unit.solute_set
            )

        self._build_productivity_metrics()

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
            blk.eq_pH = Constraint(expr=blk.pH == self.splitter.splitter.pH)

            if self.config.track_pE:
                blk.pE = Var(
                    # ["inlet", "outlet"],
                    initialize=0,
                    units=pyunits.dimensionless,
                    bounds=(None, None),
                )

            # the channel inlets are fed internally by the splitter; the outlets carry
            # pH so that downstream units (e.g. MultiCompProduct) receive it
            self.register_port(f"inlet_{cv}", self.unit.find_component(f"inlet_{cv}"))
            self.register_port(
                f"outlet_{cv}",
                self.unit.find_component(f"outlet_{cv}"),
                {"pH": blk.pH},
            )

        self.splitter_to_diluate = Arc(
            source=self.splitter.splitter.splitter_outlet_diluate,
            destination=self.unit.inlet_diluate,
        )
        self.splitter_to_concentrate = Arc(
            source=self.splitter.splitter.splitter_outlet_concentrate,
            destination=self.unit.inlet_concentrate,
        )

        @self.unit.Expression(
            self.unit.membrane_set,
            self.unit.electrode_side_set,
            self.unit.flowsheet().time,
            self.length_domain,
            self.unit.config.property_package.ion_set,
        )
        def conc_mem_surf_mass_x(blk, mem, side, t, x, j):
            return pyunits.convert(
                blk.conc_mem_surf_mol_x[mem, side, t, x, j]
                * blk.config.property_package.mw_comp[j],
                to_units=pyunits.gram / pyunits.liter,
            )

        @self.unit.Expression(
            self.length_domain, self.unit.config.property_package.ion_set
        )
        def mass_transfer_migration_term(b, x, j):
            return (
                -b.cell_width
                * (
                    b.ion_trans_number_membrane["cem", j]
                    - b.ion_trans_number_membrane["aem", j]
                )
                * (
                    b.current_utilization * b.current_density_x[0, x]
                )  # assuming time t = 0 for steady-state
                / (
                    b.config.property_package.charge_comp[j]
                    * Constants.faraday_constant
                )
            )

        @self.unit.Expression(
            self.length_domain, self.unit.config.property_package.ion_set
        )
        def mass_transfer_diffusion_term(b, x, j):
            return b.cell_width * (
                (b.solute_diffusivity_membrane["cem", j] / b.membrane_thickness["cem"])
                * (
                    b.conc_mem_surf_mol_x["cem", "cathode_left", 0, x, j]
                    - b.conc_mem_surf_mol_x["cem", "anode_right", 0, x, j]
                )
                + (
                    b.solute_diffusivity_membrane["aem", j]
                    / b.membrane_thickness["aem"]
                )
                * (
                    b.conc_mem_surf_mol_x["aem", "anode_right", 0, x, j]
                    - b.conc_mem_surf_mol_x["aem", "cathode_left", 0, x, j]
                )
            )

        @self.unit.Expression(
            self.length_domain, self.unit.config.property_package.ion_set
        )
        def mass_transfer_net(b, x, j):
            """
            Evaluates the net mass transfer rate of species j.
            If the value is NEGATIVE, it indicates that back-diffusion
            is overpowering migration, or there is a sign-convention inversion.
            """

            # Return the raw sum (or True/False condition)
            # Negative = Desalinating (Solute leaving diluate)
            # Positive = Re-salinating (Solute entering diluate due to back-diffusion leak)
            return (
                b.mass_transfer_migration_term[x, j]
                + b.mass_transfer_diffusion_term[x, j]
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
            self._build_membrane_phase()
        if (
            self.config.concentrate_dl_thickness
            == ConcentrateDLThicknessMethod.hydrodynamic
        ):
            self._build_concentrate_dl_thickness()
        if self.config.electroneutral_membrane_diffusion:
            self._build_electroneutral_mass_transfer()
        if (
            self.config.interface_concentration_model
            == InterfaceConcentrationModel.ion_specific
        ):
            self._build_ion_specific_interface()
        if self.config.membrane_charge_model == MembraneChargeModel.gouy_chapman:
            self._build_surface_charge_model()
        if self.config.add_reaktoro_chemistry:
            self.build_scaling_constraints()
            self._build_interface_composition()
            self.add_reaktoro_chemistry()

    def get_ed_config(self):
        """Defines ED defaults and overrides them with user config options if provided"""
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
        """Fix the base stack design (WaterTAP electrodialysis_1stack example), the
        membrane charge, and membrane transport properties for every ion."""
        self.splitter.splitter.split_fraction[0, "splitter_outlet_diluate"].fix(0.5)

        # stack design and operation
        self.unit.voltage_applied.fix(5)
        if self.unit.find_component("limiting_current_coeff") is not None:
            # empirical limiting current, i_lim = a * v**b * sum(z c) (WaterTAP values)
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
        if self.config.membrane_charge_model == MembraneChargeModel.donnan:
            self.fixed_charge_concentration.fix(4800)  # mol/m3 = 4.8 mol/L
        elif self.config.membrane_charge_model == MembraneChargeModel.gouy_chapman:
            self.surface_charge_density.fix(4.8)  # C/m2

        # membrane transport numbers and diffusivities for every ion; recomputed from
        # the actual inlet at initialization if estimate_membrane_transport_properties
        self.calculate_membrane_transport_numbers()

    def _inlet_conc_mg_per_L(self):
        """Inlet ion concentrations (mg/L) from the splitter mixed state, or None if not
        available yet (e.g. before the inlet has been propagated)."""
        state = self.splitter.splitter.mixed_state[0]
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
        self, concentrations=None, units="mg/L", ref_cation="Na_+", ref_anion="Cl_-"
    ):
        """Compute and fix membrane transport numbers and membrane-phase diffusivities.

        Transport numbers follow from selectivity coefficients relative to a reference
        counter-ion (``ION_PROPERTIES[ion]["selectivity_ref"]``): for the CEM

            t_ref = 1 / (1 + sum_j K_j z_j c_j / (z_ref c_ref)),   t_j = t_ref K_j z_j c_j / (z_ref c_ref)

        and likewise for the AEM with ``ref_anion``; co-ions get 0. Membrane-phase
        diffusivities are ``ION_PROPERTIES[ion]["membrane_diffusion_coefficient"]``.
        Fixes ``unit.ion_trans_number_membrane`` and ``unit.solute_diffusivity_membrane``
        for every ion and sets their scaling factors.

        Args:
            concentrations: dict {ion: concentration}; default is the inlet composition
                (or 1 mg/L of each ion if the inlet has no values yet).
            units: 'mg/L' or 'mol/m3'.
            ref_cation, ref_anion: reference counter-ions for the selectivity coefficients.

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
            concentrations = self._inlet_conc_mg_per_L() or {j: 1.0 for j in ions}
            units = "mg/L"
        if units.lower() == "mg/l":
            conc = {
                j: concentrations[j] / ION_PROPERTIES[j]["molar_mass"] for j in ions
            }
        elif units.lower() in ("mol/m3", "mol/m^3"):
            conc = {j: concentrations[j] for j in ions}
        else:
            raise ValueError("Unsupported units. Please use 'mg/L' or 'mol/m3'.")

        result = {"D_m_si": {}}
        for mem, ref, sign in [("cem", ref_cation, 1), ("aem", ref_anion, -1)]:
            counter = [j for j in ions if ION_PROPERTIES[j]["charge"] * sign > 0]
            if ref not in counter or conc[ref] <= 0:
                raise ConfigurationError(
                    f"Reference counter-ion {ref} for the {mem.upper()} must be present "
                    "with a positive concentration."
                )
            z_ref = abs(ION_PROPERTIES[ref]["charge"])

            def ratio(j):
                return abs(ION_PROPERTIES[j]["charge"]) * conc[j] / (z_ref * conc[ref])

            others = [j for j in counter if j != ref]
            t_ref = 1.0 / (
                1.0
                + sum(ION_PROPERTIES[j]["selectivity_ref"] * ratio(j) for j in others)
            )
            t = {j: 0.0 for j in ions}
            t[ref] = round(t_ref, 4)
            for j in others:
                t[j] = round(t_ref * ION_PROPERTIES[j]["selectivity_ref"] * ratio(j), 4)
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

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _z(self, j):
        return self.unit.config.property_package.charge_comp[j]

    def _bulk_props(self, mem, side, t, x):
        """State block of the channel adjacent to a membrane surface"""
        if side == CONC_SIDE[mem]:
            return self.unit.concentrate.properties[t, x]
        return self.unit.diluate.properties[t, x]

    def _is_counter_ion(self, mem, j):
        return math.copysign(1, value(self._z(j))) == MEM_SIGN[mem]

    def _membrane_trans_number(self, mem, t, x, j):
        """Transport number of ion j in membrane mem used in the mass-transfer and film terms"""
        if self.config.membrane_transport_numbers == MembraneTransportNumbers.donnan:
            return self.membrane_trans_number_x[mem, t, x, j]
        return self.unit.ion_trans_number_membrane[mem, j]

    def _membrane_diffusion_conc(self, mem, side, t, x, j):
        """Concentration at a membrane face that drives Fickian diffusion through the membrane"""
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

    # ------------------------------------------------------------------ #
    # 2a. Donnan membrane phase (membrane_charge_model=MembraneChargeModel.donnan)
    # ------------------------------------------------------------------ #
    def _upwind_face(self, mem, j):
        """Face an ion migrates in from: diluate face for counter-ions, concentrate face for co-ions"""
        return DIL_SIDE[mem] if self._is_counter_ion(mem, j) else CONC_SIDE[mem]

    def _build_membrane_phase(self):
        """Donnan membrane phase at the four membrane faces"""
        unit = self.unit
        ions = unit.config.property_package.ion_set
        time = unit.flowsheet().time
        mems = unit.membrane_set

        self.membrane_face_set = Set(
            dimen=2,
            initialize=[(m, s) for m in mems for s in unit.electrode_side_set],
            ordered=True,
        )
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

        @self.Expression(self.membrane_face_set, time, self.length_domain, ions)
        def conc_membrane_donnan(b, mem, side, t, x, j):
            return unit.conc_mem_surf_mol_x[mem, side, t, x, j] * exp(
                -self._z(j) * b.donnan_potential_dimensionless[mem, side, t, x]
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

    def _initialize_membrane_phase(self):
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
        """Warn if the inlet composition is not electroneutral (relative to total equivalents)"""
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

    # ------------------------------------------------------------------ #
    # 0. zero-current membrane back-diffusion
    # ------------------------------------------------------------------ #
    def _build_empirical_limiting_current(self):
        """Replace WaterTAP's Empirical limiting-current equation, whose coefficients are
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

    def _build_concentrate_dl_thickness(self):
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

    def _build_electroneutral_mass_transfer(self):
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
        """Swap WaterTAP's ion mass-transfer constraints for the zero-current version"""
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

    # ------------------------------------------------------------------ #
    # 1. ion-specific polarization with electroneutrality
    # ------------------------------------------------------------------ #
    def _build_ion_specific_interface(self):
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
            doc="Homotopy factor on the diluate-side film depletion term (1 = full model); "
            "used during initialization",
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

    def _initialize_ion_specific_interface(self):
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

    # ------------------------------------------------------------------ #
    # 2. Gouy-Chapman / Grahame double layer on the concentrate-side surfaces
    # ------------------------------------------------------------------ #
    def _build_surface_charge_model(self):
        unit = self.unit
        props_pkg = unit.config.property_package
        ions = props_pkg.ion_set
        time = unit.flowsheet().time
        mems = unit.membrane_set

        self.surface_charge_density = Var(
            mems,
            initialize=4.8,
            bounds=(0, None),
            units=pyunits.coulomb / pyunits.m**2,
            doc="Magnitude of the membrane fixed surface charge density (CEM negative, "
            "AEM positive); fixed in set_fixed_operation",
        )

        def _y_bounds(b, mem, t, x):
            return (-50, 0) if mem == "cem" else (0, 50)

        self.surface_potential_dimensionless = Var(
            mems,
            time,
            self.length_domain,
            initialize=lambda b, mem, t, x: -1 if mem == "cem" else 1,
            bounds=_y_bounds,
            units=pyunits.dimensionless,
            doc="Dimensionless surface (diffuse-layer) potential y0 = F*psi0/RT, concentrate side",
        )

        eps = props_pkg.dielectric_constant * Constants.vacuum_electric_permittivity

        @self.Expression(mems, time, self.length_domain, ions)
        def conc_edl_edge(b, mem, t, x, j):
            """Electroneutral concentration at the outer edge of the double layer"""
            return unit.conc_mem_surf_mol_x[mem, CONC_SIDE[mem], t, x, j]

        @self.Constraint(mems, time, self.length_domain)
        def eq_grahame(b, mem, t, x):
            T = unit.concentrate.properties[t, x].temperature
            return b.surface_charge_density[mem] ** 2 == 2 * eps * self._R * T * sum(
                b.conc_edl_edge[mem, t, x, j]
                * (exp(-self._z(j) * b.surface_potential_dimensionless[mem, t, x]) - 1)
                for j in ions
            )

        @self.Expression(mems, time, self.length_domain, ions)
        def conc_mem_surf_edl_mol_x(b, mem, t, x, j):
            """Contact (surface) concentration inside the double layer (not electroneutral)"""
            return b.conc_edl_edge[mem, t, x, j] * exp(
                -self._z(j) * b.surface_potential_dimensionless[mem, t, x]
            )

        @self.Expression(mems, time, self.length_domain)
        def surface_potential(b, mem, t, x):
            T = unit.concentrate.properties[t, x].temperature
            return pyunits.convert(
                b.surface_potential_dimensionless[mem, t, x] * self._R * T / self._F,
                to_units=pyunits.mV,
            )

        @self.Expression(mems, time, self.length_domain)
        def surface_pH_shift(b, mem, t, x):
            """pH_surface - pH_edge = y0 / ln(10)"""
            return b.surface_potential_dimensionless[mem, t, x] / math.log(10)

        @self.Expression(mems, time, self.length_domain)
        def debye_length(b, mem, t, x):
            T = unit.concentrate.properties[t, x].temperature
            return pyunits.convert(
                sqrt(
                    eps
                    * self._R
                    * T
                    / (
                        self._F**2
                        * sum(
                            self._z(j) ** 2 * b.conc_edl_edge[mem, t, x, j]
                            for j in ions
                        )
                    )
                ),
                to_units=pyunits.nm,
            )

        @self.Expression(mems, time, self.length_domain)
        def edl_charge_imbalance_surface(b, mem, t, x):
            """Net charge concentration at the surface, F*sum(z c_s); non-zero by design"""
            return pyunits.convert(
                self._F
                * sum(
                    self._z(j) * b.conc_mem_surf_edl_mol_x[mem, t, x, j] for j in ions
                ),
                to_units=pyunits.coulomb / pyunits.m**3,
            )

    def _initialize_surface_charge_model(self):
        unit = self.unit
        ions = unit.config.property_package.ion_set
        eps = value(
            unit.config.property_package.dielectric_constant
            * Constants.vacuum_electric_permittivity
        )
        for mem in unit.membrane_set:
            sigma = value(self.surface_charge_density[mem])
            y_max = 0
            for t in unit.flowsheet().time:
                for x in self.length_domain:
                    T = value(unit.concentrate.properties[t, x].temperature)
                    ionic_strength = 0.5 * sum(
                        value(self._z(j)) ** 2 * value(self.conc_edl_edge[mem, t, x, j])
                        for j in ions
                    )
                    # symmetric 1:1 Grahame solution as the initial guess
                    rt = value(self._R) * T
                    guess = 2 * math.asinh(
                        abs(sigma) / math.sqrt(8 * eps * rt * max(ionic_strength, 1e-6))
                    )
                    y = self.surface_potential_dimensionless[mem, t, x]
                    y.set_value(-MEM_SIGN[mem] * min(guess, 45))
                    calculate_variable_from_constraint(y, self.eq_grahame[mem, t, x])
                    if abs(value(y)) > abs(y_max):
                        y_max, psi_mv = value(y), value(y) * rt / value(self._F) * 1e3
            if abs(y_max) > 4:
                _log.warning(
                    f"{mem.upper()} surface potential reaches {psi_mv:.0f} mV (|y0|={abs(y_max):.1f}) "
                    f"for sigma={sigma} C/m^2; Boltzmann surface concentrations are then far outside "
                    "the validity of Poisson-Boltzmann theory. Check the surface charge density "
                    "(typical IEM surface charge is ~0.01-0.1 C/m^2)."
                )

    # ------------------------------------------------------------------ #
    # 3. Reaktoro scaling at concentrate-side surfaces (outlet node)
    # ------------------------------------------------------------------ #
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

    def _build_interface_composition(self):
        """Pseudo-flows (mol/s) describing interface composition for Reaktoro.

        Ions use the electroneutral EDL-edge concentration times concentrate volumetric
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
        """One Reaktoro block per membrane, at the concentrate-side surface of the outlet node"""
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
            opts.system_state_option("pH", self.splitter.splitter.pH)
            opts.aqueous_phase_option("composition", composition)
            opts["outputs"] = outputs
            opts.update_with_user_options(self.config.reaktoro_options)
            iscale.set_scaling_factor(props.pressure, 1e-5)
            self.add_component(f"scaling_block_{mem}", ReaktoroBlock(**opts))
            self.scaling_blocks[mem] = self.find_component(f"scaling_block_{mem}")

    def _initialize_interface_composition(self):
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

    # ------------------------------------------------------------------ #
    # standard REW unit hooks
    # ------------------------------------------------------------------ #
    def set_optimization_operation(self):
        self.activate_scaling_constraints()

    def scale_before_initialization(self, **kwargs):
        iscale.set_scaling_factor(self.unit.cell_width, 10)
        iscale.set_scaling_factor(self.unit.cell_length, 10)
        self.splitter.scale_before_initialization()
        for cv in ["diluate", "concentrate"]:
            blk = self.unit.find_component(cv)
            iscale.set_scaling_factor(blk.pH, 1)
            iscale.constraint_scaling_transform(blk.eq_pH, 1)
        if self.find_component("interface_potential_dl") is not None:
            iscale.set_scaling_factor(self.interface_potential_dl, 1)
        if self.config.membrane_charge_model == MembraneChargeModel.gouy_chapman:
            iscale.set_scaling_factor(self.surface_potential_dimensionless, 1)
            for (mem, t, x), con in self.eq_grahame.items():
                iscale.constraint_scaling_transform(
                    con, 1 / value(self.surface_charge_density[mem]) ** 2
                )
        if self.config.add_reaktoro_chemistry:
            for (mem, s), var in self.scaling_tendency.items():
                sf = 1 / self.config.selected_scalants[s]
                iscale.set_scaling_factor(var, sf)
                iscale.set_scaling_factor(self.maximum_scaling_tendency[mem, s], sf)
                iscale.constraint_scaling_transform(
                    self.eq_max_scaling_tendency[mem, s], sf
                )

    def rescale_unit_variables(self, threshold=10.0, floor=1e-12):
        """Reset WaterTAP ED variable scaling factors to 1/|value| where they are off by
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

    def _initialize_sequence(self, include_reaktoro=True):
        # splitter -> WaterTAP ED (with WaterTAP's uniform polarization)
        self.splitter.initialize()
        for cv in ["diluate", "concentrate"]:
            self.unit.find_component(cv).pH.set_value(value(self.splitter.splitter.pH))
        if self.config.estimate_membrane_transport_properties:
            self.calculate_membrane_transport_numbers()
        propagate_state(self.splitter_to_diluate)
        propagate_state(self.splitter_to_concentrate)
        self._scale_empirical_limiting_current()
        self.unit.initialize()
        if (
            self.config.concentrate_dl_thickness
            == ConcentrateDLThicknessMethod.hydrodynamic
        ):
            self.activate_concentrate_dl_thickness()
        self.rescale_unit_variables()
        self.check_bulk_charge_balance()
        if self.config.membrane_charge_model == MembraneChargeModel.donnan:
            self._initialize_membrane_phase()
        if self.config.electroneutral_membrane_diffusion:
            self.activate_electroneutral_mass_transfer()
        if (
            self.config.interface_concentration_model
            == InterfaceConcentrationModel.ion_specific
        ):
            self._initialize_ion_specific_interface()
            self.activate_ion_specific_interface()
            # surface concentrations changed; update the membrane phase
            if self.config.membrane_charge_model == MembraneChargeModel.donnan:
                self._initialize_membrane_phase()
        if self.config.membrane_charge_model == MembraneChargeModel.gouy_chapman:
            self._initialize_surface_charge_model()
        if include_reaktoro:
            self._initialize_reaktoro()

    def _initialize_reaktoro(self):
        if self.config.add_reaktoro_chemistry:
            self._initialize_interface_composition()
            for blk in self.scaling_blocks.values():
                blk.initialize()

    def _has_diluate_film_surfaces(self):
        return (
            self.config.interface_concentration_model
            == InterfaceConcentrationModel.ion_specific
            and any(side == DIL_SIDE[mem] for mem, side in self.interface_surface_set)
        )

    def initialize_unit(self, solver=None, homotopy_min_step=1e-3):
        """Initialize the unit.

        With ion-specific polarization on the diluate-side surfaces, the film model
        evaluated with the initial (nominal) transport numbers can predict negative
        surface concentrations for ions the membrane prefers (e.g. Ca2+), because the
        self-consistent reduction of their transport number is not known yet. In that
        case the diluate-side film depletion term is switched off (``film_homotopy`` = 0)
        for the initialization sequence and then ramped back to 1 with block-level
        solves (inlet state held fixed), before the Reaktoro blocks are initialized.
        """
        if not self._has_diluate_film_surfaces():
            self._initialize_sequence()
            return
        self.film_homotopy.set_value(0)
        self._initialize_sequence(include_reaktoro=False)
        self._ramp_film_homotopy(solver, homotopy_min_step)
        self._initialize_reaktoro()

    def _ramp_film_homotopy(self, solver, min_step):
        if solver is None:
            solver = get_solver()
        sp = self.splitter.splitter
        inlet_vars = list(sp.inlet.vars.values()) + [sp.pH]
        if sp.find_component("pE") is not None:
            inlet_vars.append(sp.pE)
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

    def _build_productivity_metrics(self):
        """Membrane areas and area-normalized productivity (Expressions)"""
        unit = self.unit
        t0 = unit.flowsheet().time.first()
        x0, xL = self.length_domain.first(), self.length_domain.last()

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
                "Feed pH": self.splitter.splitter.pH,
                "Diluate (product) pH": unit.diluate.pH,
                "Concentrate (brine) pH": unit.concentrate.pH,
            },
        }
        for mem in unit.membrane_set:
            side = CONC_SIDE[mem]
            key = f"{mem.upper()} concentrate-side interface (outlet)"
            state[key] = {}
            for j in ions:
                state[key][f"{j} bulk (mol/m3)"] = unit.concentrate.properties[
                    t0, xL
                ].conc_mol_phase_comp["Liq", j]
                state[key][f"{j} EDL edge (mol/m3)"] = unit.conc_mem_surf_mol_x[
                    mem, side, t0, xL, j
                ]
            if self.find_component("interface_potential_dl") is not None:
                state[key]["Diffusion-layer potential (F*dpsi/RT)"] = (
                    self.interface_potential_dl[mem, side, t0, xL]
                )
            if self.config.membrane_charge_model == MembraneChargeModel.gouy_chapman:
                state[key]["Surface charge density"] = self.surface_charge_density[mem]
                state[key]["Surface potential"] = self.surface_potential[mem, t0, xL]
                state[key]["Surface pH shift"] = self.surface_pH_shift[mem, t0, xL]
                state[key]["Debye length"] = self.debye_length[mem, t0, xL]
            if self.config.add_reaktoro_chemistry:
                for s in self.config.selected_scalants:
                    state[key][f"Scaling tendency {s}"] = self.scaling_tendency[mem, s]
        if self.config.membrane_charge_model == MembraneChargeModel.donnan:
            x0 = self.length_domain.first()
            for mem in unit.membrane_set:
                key = f"{mem.upper()} membrane phase (Donnan)"
                state[key] = {"Fixed charge": self.fixed_charge_concentration[mem]}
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
