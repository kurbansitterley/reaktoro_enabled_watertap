# Reaktoro Enabled Watertap Models

## 1 Introduction 
This is a repository for disseminating Reaktoro-enabled flowsheet units to use in various analyses, as well as supporting a simpler method for building WaterTap flowsheets using pre-configured unit models. 

For reaktoro-pse usage refer to [reaktoro-pse github](https://github.com/watertap-org/reaktoro-pse).

For reaktoro usage refer to [reaktoro](https://reaktoro.org/index.html)

### For code base used in Reaktoro paper please refer to [reaktoro_paper_codebase branch](https://github.com/watertap-org/reaktoro_enabled_watertap/tree/reaktoro_paper_codebase). 
    The current codebase is transiting to more detailed model formulations and use of Trust Region Method which is more stable then original GrayBox method. 
        1. The Trust region method still relies on original Jacobian and Hessian methods to build linear/qudratic surrogates and should produce same results. 
        2. The original formulation used single component transport models for RO, with new models being added using multi-component RO model which changes transport estimates and costs as a result of how RO is configured and how Reaktoro is coupled making original analysis results different. 

## 2 Example flowsheets
### a. Reverse osmosis with acid addition and softening as pre-treatment 

This is a standard flowsheet used for demonstrating advanced water chemistry modeling with WaterTAP where reaktoro is used to model:

    a. Precipitation of solids in softening via addition of Lime and soda ash
    b. pH change via addition of acid
    c. Scaling potential in the Reverse Osmosis process.

## 3 Reaktoro enabled unit models with simplified functionality. 
All unit models are designed to work with MCAS property package, and are available in unit_models folder. 

These units use the "WaterTAPFlowsheetBlock" for simple connection and management, they use standard configuration options as most IDAES and WaterTAP models, but include additional standard functions and routines. 

### 3.1 Connecting two unit models together. 
The unit models have standard ports that now feature a connect_to functionality. This will create an arc to another unit for you. 
To connect two units simply do as follows:

    m.fs.unit_a.outlet_port.connect_to(m.fs.unit_b.inlet_port)

Refer to flowsheet configuration details and tests for example usage. 


## 5 Add ma27 support for Cyipopt
We strongly recommend adding ma27 linear solver to cyipopt. To do so please follow instruction on [cyipopt website](https://cyipopt.readthedocs.io/stable/install.html#conda-forge-binaries-with-hsl)

## 6 Installation

#### 6.1 Contributing to the repository:

Setup requires conda or miniforge to install cyipopt and reaktoro. 

a. Install conda or miniforge. 

b. Clone/download this repository and open the command prompt inside the repository folder:

c. Run 

     conda env create -f conda_setup.yaml

d. Install IDAES solvers if you have not done so before:

    idaes get-extensions

e. Run core tests to verify all units and core tests pass

    pytest -m core

d. (Optional) Run flowsheet tests, these could take upto 10 to 60 min to complete

    pytest -m flowsheets

d. (Optional) Run analysis tests, this will run analysis code in all of the analysis folders and can take significant time and compute, depending on system (3-10 hours)

    pytest -m analysis
#### 6.2 Using models and tools in analysis

Install in your working environment inside conda

    conda install cyipopt reaktoro
    pip install git+https://github.com/watertap-org/reaktoro_enabled_watertap.git

Import any of the flowsheet untis or flowsheet into your analysis code using

    import reaktoro_enabled_watertap as rew
    m.fs.reaktor_unit_model=rew.unit_models.reaktor_enabled_model(**kwargs)
