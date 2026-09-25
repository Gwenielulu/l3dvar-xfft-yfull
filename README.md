# L3DVar-xFFT/yFull

This repository contains the covariance-construction and assimilation code for
L3DVar-xFFT/yFull. The method represents latent background errors using zonal
scale-dependent variance and full meridional covariance within each zonal
wavenumber.

## Contents

- `src/Latent_Var_XfftYFull.py` implements the spectral-space background term
  and the latent-space variational assimilation.
- `scripts/build_xfft_yfull_prior.py` constructs the covariance blocks from latent NMC error samples.

## Dependencies

The implementation extends the latent-space data assimilation framework of
Fan et al. The baseline code and pretrained autoencoder and FengWu weights are
available from:

- GitHub: <https://github.com/hangfan99/LDA_1.41>
- Zenodo: <https://doi.org/10.5281/zenodo.17210930>

The assimilation class uses the autoencoder, forecast-model interface, and
preprocessing statistics from that framework.

## Constructing the prior

The covariance builder expects a NumPy array of latent NMC error samples with
shape `(N, C, H, W)`, where `N` is the number of samples, `C` is the number of
latent channels, and `H` and `W` are the meridional and zonal latent-grid
dimensions.

For the full xFFT/yFull configuration used with a latent grid of
`(C, H, W) = (34, 32, 64)`, run:

```bash
python scripts/build_xfft_yfull_prior.py \
  --input /path/to/latent_nmc_errors.npy \
  --output /path/to/xfft_yfull_prior.pt \
  --shrinkage 0.0 \
  --num-coupled-kx 33 \
  --eps 1e-5 \
  --dtype complex64
```

The script applies an orthonormal Fourier transform along the zonal dimension
and estimates a meridional covariance matrix for each latent channel and zonal
wavenumber. Setting `--num-coupled-kx` to `W//2 + 1` retains the full
meridional covariance at every zonal wavenumber. Setting `--shrinkage 0.0`
retains the estimated off-diagonal covariance without shrinkage.


## Assimilation interface

```python
from Latent_Var_XfftYFull import Latent_Var_XfftYFull

system = Latent_Var_XfftYFull(
    forecast_model,
    autoencoder,
    spectral_prior_path,
    device,
)

analysis = system.latent_Var_adam(
    background,
    observations,
    observation_mask,
    max_step=50,
    lr=0.1,
    obs_noise=0.1,
    window_interval=1,
    alpha=1.0,
)
```

