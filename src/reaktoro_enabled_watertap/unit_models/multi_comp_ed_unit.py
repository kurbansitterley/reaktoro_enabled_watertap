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
from idaes.models.unit_models import Feed, Product, Separator
from idaes.core.util.initialization import propagate_state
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
from idaes.core.util.misc import add_object_reference

@declare_process_block_class("MultiCompEDUnit")
class MultiCompEDUnitData(WaterTapFlowsheetBlockData):

    CONFIG = WaterTapFlowsheetBlockData.CONFIG()
    # CONFIG.declare(
    #     "ed_property_package",
    #     ConfigValue(
    #         default=None,
    #         description="Property package to use in ED model",
    #         doc="""
    #         This defines which property package should be used in ED model
    #         """,
    #     ),
    # )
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

        self.splitter = Separator(
            property_package=self.config.default_property_package,
        outlet_list=["splitter_outlet_diluate", "splitter_outlet_concentrate"],
        )
        self.splitter.mixed_state[0].flow_vol_phase
        self.splitter.mixed_state[0].conc_mass_phase_comp
        self.register_port("inlet", self.splitter.find_component("inlet"))
        # self.register_port("splitter_outlet_diluate", self.splitter.find_component("splitter_outlet_diluate"))
        # self.register_port("splitter_outlet_concentrate", self.splitter.find_component("splitter_outlet_concentrate"))
        self.unit = Electrodialysis1D(
            property_package=self.config.default_property_package,
            # property_package_args=self.config.ed_property_package_args,
            finite_elements=20,
            pressure_drop_method=PressureDropMethod.none,
            friction_factor_method=FrictionFactorMethod.fixed,
            hydraulic_diameter_method=HydraulicDiameterMethod.conventional,
            operation_mode=ElectricalOperationMode.Constant_Voltage,
            limiting_current_density_method=LimitingCurrentDensityMethod.InitialValue,
            has_Nernst_diffusion_layer=False
        )

        add_object_reference(self, "length_domain", self.unit.diluate.length_domain)

        self.membrane_area = Var(
            initialize=1,
            bounds=(0, 1e3),
            units=pyunits.meter**2,
            doc="Total membrane area for CEM (or AEM) in one stack",
        )

        self.product_salinity = Var(
            initialize=1, bounds=(0, 1000), units=pyunits.g / pyunits.liter
        )
        self.disposal_salinity = Var(
            initialize=1, bounds=(0, 1e6), units=pyunits.g / pyunits.liter
        )

        @self.Constraint()
        def eq_product_salinity(b):
            return b.product_salinity == sum(
                b.unit.diluate.properties[0, b.length_domain.last()].conc_mass_phase_comp["Liq", j]
                for j in b.unit.ion_set | b.unit.solute_set
            )
        # self.eq_product_salinity = Constraint(
        #     expr=self.product_salinity
        #     == sum(
        #         self.product.properties[0].conc_mass_phase_comp["Liq", j]
        #         for j in self.properties.ion_set | self.properties.solute_set
        #     )
        # )
        # self.eq_disposal_salinity = Constraint(
        #     expr=self.disposal_salinity
        #     == sum(
        #         self.disposal.properties[0].conc_mass_phase_comp["Liq", j]
        #         for j in self.properties.ion_set | self.properties.solute_set
        #     )
        # )

        # self.eq_mem_area = Constraint(
        #     expr=self.mem_area
        #     == self.EDstack.cell_width
        #     * self.EDstack.cell_length
        #     * self.EDstack.cell_pair_num
        # )
        for cv in ["diluate", "concentrate"]:
            blk = self.unit.find_component(cv)
            blk.properties[0, 0].conc_mass_phase_comp
            blk.properties[0, 0].conc_mol_phase_comp
            # vs = {}
            # blk.pH = Var(
            #     [f"inlet_{cv}", f"outlet_{cv}"],
            #     initialize=7,
            #     units=pyunits.dimensionless,
            #     bounds=(0, 14),
            # )
            # blk.pOH = Var(
            #     [f"inlet_{cv}", f"outlet_{cv}"],
            #     initialize=7,
            #     units=pyunits.dimensionless,
            #     bounds=(0, 14),
            # )

            # @blk.Constraint([f"inlet_{cv}", f"outlet_{cv}"])
            # def eq_pOH(b, p):
            #     return b.pH[p] + b.pOH[p] == 14

            # if self.config.track_pE:
            #     assert False
            #     blk.pE = Var(
            #         ["inlet", "outlet"],
            #         initialize=0,
            #         units=pyunits.dimensionless,
            #         bounds=(None, None),
            #     )
            for p in [f"inlet", f"outlet"]:
                # vs = {"pH": blk.pH[f""]}
                print(f"Registering port {p}_{cv} on unit.{p}_{cv}")
                # x = {blk.pH[p].name: blk.pH[p]}
                # print(x)
                # if self.config.track_pE:
                #     print(
                #         f"Registering port {p}_{cv} on unit.{p}_{cv} for unit.pE[{p}]"
                #     )
                #     vs["pE"] = blk.pE[p]
                self.register_port(
                    f"{p}_{cv}", self.unit.find_component(f"{p}_{cv}"),
                )

        # self.splitter_outlet_diluate.connect_to(self.unit.inlet_diluate)
        # self.splitter_outlet_concentrate.connect_to(self.unit.inlet_concentrate)
        self.splitter_to_diluate = Arc(
            source=self.splitter.splitter_outlet_diluate,
            destination=self.unit.inlet_diluate
        )
        self.splitter_to_concentrate = Arc(
            source=self.splitter.splitter_outlet_concentrate,
            destination=self.unit.inlet_concentrate
        )
        # if self.config.add_reaktoro_chemistry:
        #     self.add_reaktoro_chemistry()
            # pass

    def set_fixed_operation(self):

        self.splitter.split_fraction[0, "splitter_outlet_diluate"].fix(0.5)
        # Fix ED unit vars

        self.unit.voltage_applied.fix(5)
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
        self.unit.solute_diffusivity_membrane["cem", "Na_+"].fix(1.8e-10)
        self.unit.solute_diffusivity_membrane["aem", "Na_+"].fix(1.25e-10)
        self.unit.solute_diffusivity_membrane["cem", "Cl_-"].fix(1.8e-10)
        self.unit.solute_diffusivity_membrane["aem", "Cl_-"].fix(1.25e-10)
        self.unit.ion_trans_number_membrane["cem", "Na_+"].fix(1)
        self.unit.ion_trans_number_membrane["aem", "Na_+"].fix(0)
        self.unit.ion_trans_number_membrane["cem", "Cl_-"].fix(0)
        self.unit.ion_trans_number_membrane["aem", "Cl_-"].fix(1)

    def scale_before_initialization(self):
        # pass
        iscale.set_scaling_factor(self.unit.cell_width, 10)
        iscale.set_scaling_factor(self.unit.cell_length, 10)

    def initialize_unit(self):
        self.splitter.initialize()
        propagate_state(self.splitter_to_diluate)
        propagate_state(self.splitter_to_concentrate)
        self.unit.initialize()