from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


PRIOR_TYPE = "xfft_ycov"
FFT_NORM = "ortho"


def parse_args():
    parser = argparse.ArgumentParser(description="Build B_xfft_yfull")
    parser.add_argument("--input", type=Path, required=True, help="latent NMC samples",)
    parser.add_argument("--output", type=Path, required=True, help=".pt file",)
    parser.add_argument("--shrinkage", type=float, required=True, help="Weight toward the y-diagonal for coupled modes",)
    parser.add_argument("--num-coupled-kx", type=int, required=True, help="Number of nonnegative |kx| that retain y off-diagonal")
    parser.add_argument("--eps", type=float, default=1.0e-5, help="Positive diagonal jitter",)
    parser.add_argument("--dtype", choices=("complex64", "complex128"), default="complex64", help="Complex dtype",)
    return parser.parse_args()


def signed_wavenumbers(width: int):
    return np.rint(np.fft.fftfreq(width) * width).astype(np.int64)


def regularize_block(
    covariance: np.ndarray,
    *,
    retain_offdiagonal: bool,
    shrinkage: float,
    eps: float,
):
    covariance = 0.5 * (covariance + covariance.conj().T)
    diagonal = np.zeros_like(covariance)
    diagonal_indices = np.diag_indices_from(diagonal)
    diagonal[diagonal_indices] = np.real(np.diag(covariance))

    if retain_offdiagonal:
        block = (1.0 - shrinkage) * covariance + shrinkage * diagonal
    else:
        block = diagonal

    block[diagonal_indices] += eps
    block = 0.5 * (block + block.conj().T)
    
    return block


def build_prior_arrays(
    back_err: np.ndarray,
    *,
    shrinkage: float,
    num_coupled_kx: int,
    eps: float,
    output_dtype: np.dtype,
    report_progress: bool = True,
):
    num_samples, channels, height, width = back_err.shape
    num_nonnegative_kx = width // 2 + 1

    sigma = np.empty((channels, width, height, height), dtype=output_dtype)
    chol = np.empty_like(sigma)
    sample_mean = np.empty((channels, height, width), dtype=np.float32)

    raw_square_sum = 0.0
    raw_value_count = 0
    mean_square_sum = 0.0

    for channel_index in range(channels):
        channel_samples = np.asarray(
            back_err[:, channel_index],
            dtype=np.float64,
        )

        channel_mean = channel_samples.mean(axis=0, dtype=np.float64)
        sample_mean[channel_index] = channel_mean.astype(np.float32)
        channel_fft = np.fft.fft(
            channel_samples,
            axis=-1,
            norm=FFT_NORM,
        )

        raw_square_sum += float(np.sum(channel_samples**2, dtype=np.float64))
        raw_value_count += channel_samples.size
        mean_square_sum += float(np.sum(channel_mean**2, dtype=np.float64))

        for positive_kx in range(num_nonnegative_kx):
            vectors = channel_fft[:, :, positive_kx]
            covariance = (vectors.T @ vectors.conj()) / (num_samples - 1)

            is_self_conjugate = positive_kx == 0 or (
                width % 2 == 0 and positive_kx == width // 2
            )
            if is_self_conjugate:
                covariance = np.real(covariance).astype(np.complex128)

            block = regularize_block(
                covariance,
                retain_offdiagonal=positive_kx < num_coupled_kx,
                shrinkage=shrinkage,
                eps=eps,
            )

            block_chol = np.linalg.cholesky(block)

            sigma[channel_index, positive_kx] = block.astype(
                output_dtype,
                copy=False,
            )
            chol[channel_index, positive_kx] = block_chol.astype(
                output_dtype,
                copy=False,
            )

            negative_kx_index = (-positive_kx) % width
            if negative_kx_index != positive_kx:
                sigma[channel_index, negative_kx_index] = np.conj(
                    sigma[channel_index, positive_kx]
                )
                chol[channel_index, negative_kx_index] = np.conj(
                    chol[channel_index, positive_kx]
                )

        if report_progress:
            print(f"built channel {channel_index + 1}/{channels}")

    raw_rms = np.sqrt(raw_square_sum / raw_value_count)
    sample_mean_rms = np.sqrt(mean_square_sum / (channels * height * width))
    diagnostics = {
        "raw_sample_rms": float(raw_rms),
        "sample_mean_rms": float(sample_mean_rms),
        "sample_mean_to_raw_rms": float(sample_mean_rms / raw_rms)
        if raw_rms > 0.0
        else 0.0,
    }
    
    return sigma, chol, sample_mean, diagnostics


def validate_prior_arrays(
    sigma: np.ndarray,
    chol: np.ndarray,
    *,
    num_coupled_kx: int,
):
    channels, width, height, second_height = sigma.shape

    maximum_hermitian_error = 0.0
    maximum_conjugate_pair_error = 0.0
    maximum_cholesky_error = 0.0
    maximum_uncoupled_offdiagonal = 0.0

    offdiagonal_mask = ~np.eye(height, dtype=bool)
    absolute_kx = np.abs(signed_wavenumbers(width))

    for channel_index in range(channels):
        for kx_index in range(width):
            block = sigma[channel_index, kx_index]
            factor = chol[channel_index, kx_index]

            hermitian_error = np.max(np.abs(block - block.conj().T))
            reconstructed = factor @ factor.conj().T
            cholesky_error = np.max(np.abs(block - reconstructed))

            maximum_hermitian_error = max(
                maximum_hermitian_error,
                float(hermitian_error),
            )
            maximum_cholesky_error = max(
                maximum_cholesky_error,
                float(cholesky_error),
            )

            paired_index = (-kx_index) % width
            pair_error = np.max(
                np.abs(block - np.conj(sigma[channel_index, paired_index]))
            )
            maximum_conjugate_pair_error = max(
                maximum_conjugate_pair_error,
                float(pair_error),
            )

            if absolute_kx[kx_index] >= num_coupled_kx:
                offdiagonal_max = np.max(np.abs(block[offdiagonal_mask]))
                maximum_uncoupled_offdiagonal = max(
                    maximum_uncoupled_offdiagonal,
                    float(offdiagonal_max),
                )

    return {
        "maximum_hermitian_error": maximum_hermitian_error,
        "maximum_conjugate_pair_error": maximum_conjugate_pair_error,
        "maximum_cholesky_reconstruction_error": maximum_cholesky_error,
        "maximum_uncoupled_offdiagonal": maximum_uncoupled_offdiagonal,
    }


def save_prior(
    output_path: Path,
    *,
    input_path: Path,
    source_shape: tuple[int, int, int, int],
    source_dtype: str,
    sigma: np.ndarray,
    chol: np.ndarray,
    sample_mean: np.ndarray,
    shrinkage: float,
    num_coupled_kx: int,
    eps: float,
    diagnostics: dict[str, float],
    validation: dict[str, float],
) -> None:
    import torch

    _, _, _, width = source_shape
    signed_kx = signed_wavenumbers(width)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.save(
        {
            "prior_type": PRIOR_TYPE,
            "sigma": torch.from_numpy(sigma),
            "chol": torch.from_numpy(chol),
            "sample_mean": torch.from_numpy(sample_mean),
            "sample_centered": False,
            "covariance_estimator": "zero_mean_second_moment",
            "complex_covariance_convention": "E[z z^H]",
            "fft_norm": FFT_NORM,
            "fft_axis": "x",
            "fft_layout": "full_signed",
            "signed_kx": torch.from_numpy(signed_kx),
            "coupling_rule": "abs(kx) < num_coupled_kx",
            "coupled_abs_kx": torch.arange(
                num_coupled_kx,
                dtype=torch.int64,
            ),
            "shrinkage": float(shrinkage),
            "num_coupled_kx": int(num_coupled_kx),
            "eps": float(eps),
            "num_samples": int(source_shape[0]),
            "shape": tuple(int(value) for value in source_shape),
            "source_dtype": source_dtype,
            "input_path": str(input_path),
            "diagnostics": diagnostics,
            "validation": validation,
        },
        output_path,
    )


def main() -> None:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()

    back_err = np.load(input_path, mmap_mode="r")

    source_shape = tuple(int(value) for value in back_err.shape)
    source_dtype = str(back_err.dtype)
    output_dtype = np.dtype(args.dtype)

    sigma, chol, sample_mean, diagnostics = build_prior_arrays(
        back_err,
        shrinkage=args.shrinkage,
        num_coupled_kx=args.num_coupled_kx,
        eps=args.eps,
        output_dtype=output_dtype,
    )
    validation = validate_prior_arrays(
        sigma,
        chol,
        num_coupled_kx=args.num_coupled_kx,
    )

    save_prior(
        output_path,
        input_path=input_path,
        source_shape=source_shape,
        source_dtype=source_dtype,
        sigma=sigma,
        chol=chol,
        sample_mean=sample_mean,
        shrinkage=args.shrinkage,
        num_coupled_kx=args.num_coupled_kx,
        eps=args.eps,
        diagnostics=diagnostics,
        validation=validation,
    )


if __name__ == "__main__":
    main()
