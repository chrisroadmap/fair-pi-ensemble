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
# # Generate piControl simulations using constrained ensemble EBM parameters

# %%
import os

import matplotlib.pyplot as pl
import numpy as np
import pandas as pd
import xarray as xr
from tqdm.auto import tqdm

from fair.energy_balance_model import multi_ebm, step_temperature

# %%
params = pd.read_csv('../data/fair-calibrate/1.5.0/calibrated_constrained_parameters_ebm_only.csv', index_col=0)

# %%
n_years = 130001
n_config = len(params)
configs = params.index

# %%
ebms = multi_ebm(
    configs = np.arange(n_config),
    ocean_heat_capacity = params.loc[:,'ocean_heat_capacity[0]':'ocean_heat_capacity[2]'].values,
    ocean_heat_transfer = params.loc[:,'ocean_heat_transfer[0]':'ocean_heat_transfer[2]'].values,
    deep_ocean_efficacy = params['deep_ocean_efficacy'].values,
    stochastic_run = params["stochastic_run"].values,
    sigma_eta = params['sigma_eta'].values,
    sigma_xi = params['sigma_xi'].values,
    gamma_autocorrelation = params['gamma_autocorrelation'].values,
    seed = params["seed"].values,
    use_seed = params["use_seed"].values,
    forcing_4co2 = params['forcing_4co2'].values,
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
        temperature = (["time", "config"], cummins_state_array[..., 1]),
    ),
    coords = dict(
        time = ("time", np.arange(n_years)),
        cmip6_model_emulation = configs
    )
)

# %%
ds_out.to_netcdf("../output/constrained_emulation.nc")

# %%
