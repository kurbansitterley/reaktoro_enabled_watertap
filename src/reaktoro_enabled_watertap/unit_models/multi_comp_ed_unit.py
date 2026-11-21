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

from reaktoro_enabled_watertap.utils.watertap_flowsheet_block import (
    WaterTapFlowsheetBlockData,
)
from idaes.core.util.model_statistics import degrees_of_freedom
from pyomo.environ import (
    Var,
    value,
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
    # CONFIG.declare(
    #     "add_non_eq_reaktoro_chemistry",
    #     ConfigValue(
    #         default=False,
    #         description="To use Reaktoro-PSE for estimating amount of solids formed",
    #         doc="""
    #         If True, builds a reaktoro block and uses it to calculate how much solids form based on feed
    #         composition adn amount of added reagent.
    #         """,
    #     ),
    # )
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

    def build(self):
        super().build()
        if self.config.viable_reagents is None:
            self.config.viable_reagents = ViableReagents()
        if self.config.viable_precipitants is None:
            self.config.viable_precipitants = ViablePrecipitants()

        self.unit = Electrodialysis1D(
            property_package=self.config.default_property_package,
            finite_elements=10,
            salt_calculation=True,
            pressure_drop_method=PressureDropMethod.none,
            friction_factor_method=FrictionFactorMethod.fixed,
            hydraulic_diameter_method=HydraulicDiameterMethod.conventional,
            operation_mode=ElectricalOperationMode.Constant_Voltage,
            limiting_current_density_method=LimitingCurrentDensityMethod.InitialValue,
            has_Nernst_diffusion_layer=True
        )

        for cv in ["diluate", "concentrate"]:
            blk = self.unit.find_component(cv)
            blk.properties[0, 0].conc_mass_phase_comp
            blk.properties[0, 0].conc_mol_phase_comp
            vs = {}
            blk.pH = Var(
                [f"inlet_{cv}", f"outlet_{cv}"],
                initialize=7,
                units=pyunits.dimensionless,
                bounds=(0, 14),
            )
            blk.pOH = Var(
                [f"inlet_{cv}", f"outlet_{cv}"],
                initialize=7,
                units=pyunits.dimensionless,
                bounds=(0, 14),
            )

            @blk.Constraint([f"inlet_{cv}", f"outlet_{cv}"])
            def eq_pOH(b, p):
                return b.pH[p] + b.pOH[p] == 14

            # if self.config.track_pE:
            #     assert False
            #     blk.pE = Var(
            #         ["inlet", "outlet"],
            #         initialize=0,
            #         units=pyunits.dimensionless,
            #         bounds=(None, None),
            #     )
            for p in [f"inlet_{cv}", f"outlet_{cv}"]:
                vs = {"pH": blk.pH[p]}
                print(f"Registering port {p}_{cv} on unit.{p}_{cv} for unit.pH[{p}]")
                # x = {blk.pH[p].name: blk.pH[p]}
                # print(x)
                # if self.config.track_pE:
                #     print(
                #         f"Registering port {p}_{cv} on unit.{p}_{cv} for unit.pE[{p}]"
                #     )
                #     vs["pE"] = blk.pE[p]
                self.register_port(
                    f"{p}_{cv}", self.unit.find_component(f"{p}_{cv}"), vs
                )

        if self.config.add_reaktoro_chemistry:
            self.add_reaktoro_chemistry()
            # pass

