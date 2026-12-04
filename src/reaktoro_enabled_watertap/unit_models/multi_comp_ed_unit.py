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

    def build(self):
        super().build()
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
            self.register_port("inlet", self.splitter.splitter.find_component("inlet"))
            # self.register_port("splitter_outlet_diluate", self.splitter.find_component("splitter_outlet_diluate"))
            # self.register_port("splitter_outlet_concentrate", self.splitter.find_component("splitter_outlet_concentrate"))

        else:
            # TODO: add log statement about two inlet ports
            pass

        self.unit = Electrodialysis1D(**self.get_ed_config())

        add_object_reference(self, "length_domain", self.unit.diluate.length_domain)

        self.membrane_area = Var(
            initialize=1,
            bounds=(0, 1e3),
            units=pyunits.meter**2,
            doc="Total membrane area for CEM (or AEM) in one stack",
        )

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

        # @self.Constraint()
        # def eq_membrane_area(b):
        #     return (
        #         b.membrane_area
        #         == b.unit.cell_width
        #         * b.unit.cell_length
        #         * b.unit.cell_pair_num
        #     )

        for cv in ["diluate", "concentrate"]:
            blk = self.unit.find_component(cv)
            blk.properties[0, 0].conc_mass_phase_comp
            blk.properties[0, 0].conc_mol_phase_comp
            vs = {}
            blk.pH = Var(
                # [f"inlet_{cv}", f"outlet_{cv}"],
                initialize=7,
                units=pyunits.dimensionless,
                bounds=(0, 14),
            )
            # self.unit.pOH = Var(
            #     [f"inlet_{cv}", f"outlet_{cv}"],
            #     initialize=7,
            #     units=pyunits.dimensionless,
            #     bounds=(0, 14),
            # )

            # @self.unit.Constraint([f"inlet_{cv}", f"outlet_{cv}"])
            # def eq_pOH(b, p):
            #     return b.pH[p] + b.pOH[p] == 14

            if self.config.track_pE:
                blk.pE = Var(
                    # ["inlet", "outlet"],
                    initialize=0,
                    units=pyunits.dimensionless,
                    bounds=(None, None),
                )

            for p in [f"inlet", f"outlet"]:
                # vs = {"pH": self.unit.pH[f""]}
                print(f"Registering port [{blk}] {p}_{cv} on unit.{p}_{cv}")
                # x = {self.unit.pH[p].name: self.unit.pH[p]}
                # print(x)
                # if self.config.track_pE:
                #     print(
                #         f"Registering port {p}_{cv} on unit.{p}_{cv} for unit.pE[{p}]"
                #     )
                #     vs["pE"] = self.unit.pE[p]
                self.register_port(
                    f"{p}_{cv}",
                    self.unit.find_component(f"{p}_{cv}"),
                )

        # self.splitter_outlet_diluate.connect_to(self.unit.inlet_diluate)
        # self.splitter_outlet_concentrate.connect_to(self.unit.inlet_concentrate)
        self.splitter_to_diluate = Arc(
            source=self.splitter.splitter.splitter_outlet_diluate,
            destination=self.unit.inlet_diluate,
        )
        self.splitter_to_concentrate = Arc(
            source=self.splitter.splitter.splitter_outlet_concentrate,
            destination=self.unit.inlet_concentrate,
        )

        # if self.config.add_reaktoro_chemistry:
        #     self.add_reaktoro_chemistry()
        # pass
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
            return b.mass_transfer_migration_term[x, j] + b.mass_transfer_diffusion_term[x, j]

    def get_ed_config(self):
        """Defines ED defaults and overrides them with user config options if provided"""
        default_ed_dict = dict(
            property_package=self.config.default_property_package,
            has_Nernst_diffusion_layer=True,
            finite_elements=20,
            pressure_drop_method=PressureDropMethod.none,
            friction_factor_method=FrictionFactorMethod.fixed,
            hydraulic_diameter_method=HydraulicDiameterMethod.conventional,
            operation_mode=ElectricalOperationMode.Constant_Voltage,
            limiting_current_density_method=LimitingCurrentDensityMethod.InitialValue,
            has_nonohmic_potential_membrane=True,
        )
        if self.config.ed_options_dict is not None:
            default_ed_dict.update(self.config.ed_options_dict)
        return default_ed_dict

    def add_reaktoro_chemistry(self):
        """
        Add Reaktoro chemistry block
        """

        outputs = {("pH", None): self.unit.concentrate.pH}
        if self.config.track_pE:
            outputs[("pE", None)] = self.unit.concentrate.pE
        for scalant in self.unit.scaling_tendency:
            outputs[("scalingTendency", scalant)] = self.unit.scaling_tendency[scalant]
        # if self.config.add_alkalinity:
        #     self.unit.interface_alkalinity = Var(
        #         initialize=1,
        #         units=pyunits.mg / pyunits.L,
        #         doc="Alkalinity (mg/L as CaCO3)",
        #     )

        #     outputs[("alkalinityAsCaCO3", None)] = self.unit.interface_alkalinity
        # ro_cp_interface = self.ro_unit.feed_side.properties_interface[0, 1]

        self.reaktoro_options = ReaktoroOptionsContainer()
        self.reaktoro_options.system_state_option(
            "temperature",
            self.unit.diluate.properties[0, self.length_domain.first()].temperature,
        )
        # if self.config.track_pE:
        #     self.reaktoro_options.system_state_option("pE", self.ro_feed.pE)
        self.reaktoro_options.system_state_option(
            "pressure",
            self.unit.diluate.properties[0, self.length_domain.first()].pressure,
        )
        self.reaktoro_options.system_state_option("pH", self.unit.diluate.pH)
        self.reaktoro_options.aqueous_phase_option(
            "composition",
            self.unit.diluate.properties[
                0, self.length_domain.first()
            ].flow_mol_phase_comp,
        )

        # self.reaktoro_options["chemistry_modifier"] = {
        #     "H2O_evaporation": self.ro_unit.water_removed_at_interface
        # }
        # self.reaktoro_options.system_state_modifier_option(
        #     "pressure",
        #     self.unit.diluate.properties[0, self.length_domain.first()].pressure,
        # )
        iscale.set_scaling_factor(
            self.unit.diluate.properties[0, self.length_domain.first()].pressure, 1e-5
        )  # ensure its scaled!
        self.reaktoro_options["outputs"] = outputs
        self.reaktoro_options.update_with_user_options(self.config.reaktoro_options)
        self.scaling_block = ReaktoroBlock(**self.reaktoro_options)
        # if (
        #     self.config.use_bulkcomp_for_effluent_pH == False
        #     and self.config.use_interfacecomp_for_effluent_pH
        # ):
        #     self.eq_bulk_interface_ph = Constraint(
        #         expr=self.ro_retentate.pH == self.ro_interface_pH
        #     )
        #     if self.config.track_pE:
        #         self.eq_bulk_interface_pE = Constraint(
        #             expr=self.ro_retentate.pE == self.ro_interface_pE
        #         )
        # elif self.config.use_bulkcomp_for_effluent_pH:
        #     outputs = {("pH", None): self.ro_retentate.pH}
        #     if self.config.track_pE:
        #         outputs[("pE", None)] = self.ro_retentate.pE
        #     if self.config.add_alkalinity:
        #         self.ro_unit.alkalinity = Var(
        #             initialize=1,
        #             units=pyunits.mg / pyunits.L,
        #             doc="Alkalinity (mg/L as CaCO3)",
        #         )
        #         outputs[("alkalinityAsCaCO3", None)] = self.ro_unit.alkalinity
        #     self.reaktoro_options["chemistry_modifier"] = {
        #         "H2O_evaporation": self.ro_unit.water_removed_in_feed
        #     }
        #     self.reaktoro_options.system_state_modifier_option(
        #         "pressure", self.ro_unit.feed_side.properties[0, 1].pressure
        #     )
        #     iscale.set_scaling_factor(
        #         self.ro_unit.feed_side.properties[0, 1].pressure, 1e-5
        #     )  # ensure its scaled!
        #     self.reaktoro_options["outputs"] = outputs
        #     self.bulk_ph_block = ReaktoroBlock(**self.reaktoro_options)

    def build_scaling_constraints(self):
        """Builds scaling constraints"""
        self.unit.scaling_tendency = Var(
            list(self.config.selected_scalants.keys()),
            initialize=1,
            units=pyunits.dimensionless,
        )

        self.unit.maximum_scaling_tendency = Var(
            list(self.config.selected_scalants.keys()),
            initialize=lambda b, idx: self.config.selected_scalants[idx],
            units=pyunits.dimensionless,
        )
        self.unit.maximum_scaling_tendency.fix()

        @self.unit.Constraint(list(self.config.selected_scalants.keys()))
        def eq_max_scaling_tendency(blk, scalant):
            return (
                blk.scaling_tendency[scalant] <= blk.maximum_scaling_tendency[scalant]
            )

        self.deactivate_scaling_constraints()

    def activate_scaling_constraints(self):
        """Activates scaling constraints"""
        if self.config.add_reaktoro_chemistry:
            for scalant in self.config.selected_scalants.keys():
                self.unit.eq_max_scaling_tendency[scalant].activate()
                self.unit.scaling_tendency[scalant].unfix()
                self.unit.maximum_scaling_tendency[scalant].fix()

    def deactivate_scaling_constraints(self):
        """Deactivates scaling constraints"""
        if self.config.add_reaktoro_chemistry:
            for scalant in self.config.selected_scalants.keys():
                self.unit.eq_max_scaling_tendency[scalant].deactivate()
                self.unit.maximum_scaling_tendency[scalant].fix()

    def set_fixed_operation(self):

        self.splitter.splitter.split_fraction[0, "splitter_outlet_diluate"].fix(0.5)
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
