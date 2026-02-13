# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Generate piControl simulations using CMIP6 EBM parameters

# %%
import os

import matplotlib.pyplot as pl
import numpy as np
import pandas as pd
import xarray as xr
from tqdm.auto import tqdm

from fair.energy_balance_model import EnergyBalanceModel, multi_ebm, step_temperature

# %%
params = pd.read_csv('../data/fair-calibrate/1.5.0/4xCO2_cummins_ebm3_cmip6_one_run_per_model.csv')

# %%
seeds = np.array([
    3003105693,  976400781, 3387213022, 1360466709,  876933081,
    3424658562, 2760304912, 2904491694, 4245388045, 1679802728,
    3605303107, 1429424935, 2437408157, 2569716529,  915442271,
    802017220,  984129069, 2889465207, 2634853375, 4045012505,
    3032918239, 1066207225, 3929519759, 4075413514, 3145778133,
    2865763039,  561033803,  411878497, 1143809829, 1897686916,
    310984978, 3807402262, 2035922534, 2995539972,  913046979,
    1402190274,  498139154, 3152197459, 3325497002,  945472434,
    3070822592,  350446007, 1681873725,  686746377, 3195502166,
    1460719171, 2033282005
])

# %%
n_years = 2500001
n_config = len(params)
models = list(params["model"])

# %%
ebms = multi_ebm(
    configs = np.arange(n_config),
    ocean_heat_capacity = params.loc[:,'C1':'C3'].values,
    ocean_heat_transfer = params.loc[:,'kappa1':'kappa3'].values,
    deep_ocean_efficacy = params['epsilon'].values,
    stochastic_run = np.ones(n_config, dtype=bool),
    sigma_eta = params['sigma_eta'].values,
    sigma_xi = params['sigma_xi'].values,
    gamma_autocorrelation = params['gamma'].values,
    seed = seeds,
    use_seed = np.ones(n_config, dtype=bool),
    forcing_4co2 = params['F_4xCO2'].values,
    timestep = 1,
    timebounds = np.arange(n_years),
)

# %%
ebms

# %%
cummins_state_array = np.zeros((n_years, n_config, 4))

# %%
eb_matrix_d_array = ebms.eb_matrix_d.data
forcing_vector_d_array = ebms.forcing_vector_d.data
stochastic_d_array = ebms.stochastic_d.data

# %%
for year in tqdm(range(n_years - 1)):
    cummins_state_array[year+1:year+2, ...] = step_temperature(
        cummins_state_array[year:year+1, ...],
        eb_matrix_d_array[None, ...], 
        forcing_vector_d_array[None, ...], 
        stochastic_d_array[year:year+1, ...],
        np.zeros((n_config, 4))
    )

# %%
for config in range(n_config):
    pl.plot(cummins_state_array[:, config, 1])

# %%
#temp_out = cummins_state_array[..., 1]

# %%
cummins_state_array.shape

# %%
os.makedirs("../output", exist_ok=True)

# %%
ds_out = xr.Dataset(
    data_vars = dict(
        temperature = (["time", "cmip6_model_emulation"], cummins_state_array[..., 1]),
    ),
    coords = dict(
        time = ("time", np.arange(n_years)),
        cmip6_model_emulation = models
    )
)

# %%
ds_out.to_netcdf("../output/cmip6_emulation.nc")

# %%
