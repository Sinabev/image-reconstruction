# Image Reconstruction from Blurred and Undersampled Measurements

**Digital signal processing · Numerical linear algebra · Inverse problems · MATLAB & Python**

An image can be severely degraded even when its blur kernel is known. This experiment constructs the forward convolution operator explicitly and investigates why direct inversion is accurate without noise but unstable once the measurements are perturbed. In the included run, Tikhonov regularization reduces relative reconstruction error from 15.796 to 0.2404. A separate undersampling experiment shows the information lost when only part of the blurred image is observed.

![Reconstruction experiments](examples/reconstruction.png)

*From left to right: original image, Gaussian-blurred measurements, noiseless recovery, noisy measurements, unstable inverse, regularized estimate, subsampled measurements and minimum-norm estimate. All panels use a common grayscale range.*

## Motivation

Image restoration is not simply a matter of applying a sharpening filter. A camera or imaging system transforms the original scene through its point-spread function, adds measurement noise and may retain only a subset of the available samples. Even when the forward model is known exactly, reversing the transformation can be numerically unstable. This project investigates that instability explicitly by constructing the measurement matrix rather than treating convolution as a black box.

The original experiment uses a 28 × 28 digit image and a 5 × 5 Gaussian kernel. The supplied self-contained example uses a synthetic digit; an optional MNIST `.mat` file can be used to reproduce the dataset-based workflow. No external dataset is necessary for the default run.

## Engineering workflow

1. Normalize the Gaussian kernel to preserve constant-image intensity away from boundaries.
2. Calculate a full two-dimensional convolution, producing a 32 × 32 measurement image.
3. Build the convolution matrix column by column by filtering unit impulses at each input pixel position.
4. Check that the matrix product equals direct convolution using a consistent column-major vectorization.
5. Recover the noiseless image, then repeat after adding Gaussian measurement noise.
6. Evaluate Tikhonov regularization over a range of regularization strengths.
7. Select alternate rows and columns of the *measurement* image and solve the resulting underdetermined system.

## Mathematical model

The full-resolution model is `y = A x + n`. The input vector has 784 elements and the measurement vector has 1,024 elements, so `A` has dimensions 1024 × 784. Each column describes the measured response to a single input pixel. A key consistency test verifies `A @ x == vectorize(convolution(x, kernel))`.

With singular-value decomposition `A = U Σ Vᵀ`, the unregularized solution divides each transformed measurement coefficient by the corresponding singular value. Small singular values amplify noise. The Tikhonov estimate instead minimizes the sum of the squared data residual and `λ ||x||²`; its singular-value weights are `σ / (σ² + λ)`. These weights attenuate unstable modes without requiring an explicit matrix inverse.

Downsampling is a separate forward model. Selecting every second row and column of the 32 × 32 measurement produces 256 observations. The matrix `B` consists of exactly the corresponding rows of `A`, not a selection of rows from the 28 × 28 unknown. The system has fewer equations than unknowns, so a minimum-norm solution is not necessarily the original image, even with zero measurement noise.

## Results and interpretation

The following results are from the included Python experiment with a fixed seed and input intensities between zero and one. Error is `||x_estimate − x||₂ / ||x||₂`.

| Experiment | Relative error |
|---|---:|
| Full-resolution noiseless pseudoinverse | 8.21 × 10⁻¹⁴ |
| Noisy pseudoinverse (noise std. 0.02) | 15.796 |
| Tikhonov reconstruction (λ = 0.01) | 0.2404 |
| Noiseless subsampled minimum-norm estimate | 0.2956 |

The convolution matrix has a condition number of approximately 1,775. This explains why direct inversion can produce an error far larger than the input image itself. The regularized result is not pixel-perfect, but greatly suppresses noise amplification. The λ value is selected from a finite sweep using the known original image in this controlled experiment; real data would require an independent parameter-selection method.

![Singular values and regularization sweep](examples/conditioning.png)

The [severe-noise experiment](examples/severe_noise.png) uses noise standard deviation 1. Its direct-inverse error is about 789.8, while the best tested regularized error is about 0.812. This difficult case deliberately illustrates information loss, not an expectation of exact restoration.

## Repository structure

| File | Purpose |
|---|---|
| `image_reconstruction.m` | MATLAB implementation of the convolution, inverse, SVD, regularization and sampling experiments |
| `run_experiment.py` | Standalone numerical experiment using NumPy/SciPy, with consistency assertions and plot generation |
| `requirements.txt` | Python dependencies |
| `examples/reconstruction.png` | Reproduced eight-panel experiment |
| `examples/conditioning.png` | Singular-value spectrum and error versus λ |
| `examples/metrics.csv` | Full numerical results |
| `examples/severe_noise*` | High-noise sensitivity experiment and its measurements |

## Run the experiment

Use Python 3.10+ and install the requirements:

```bash
python -m pip install -r requirements.txt
python run_experiment.py --output results
python run_experiment.py --noise 1 --output results/severe
```

To use the optional MNIST matrix in the expected format (784 rows and at least 25,495 columns in `X`), pass `--mnist mnist.mat`. For MATLAB, open the repository directory and run `image_reconstruction`; the example uses `imshow` for figures.

The Python implementation was executed and checked for forward-model equality, clean inverse accuracy, correct subsampling, measurement consistency and improvement under regularization. MATLAB source was reviewed but not executed in MATLAB. The experiments assume a known spatially invariant blur; blind deconvolution, real camera calibration and perceptual restoration are outside the scope.

The Actions workflow checks the Python convolution and inverse models; MATLAB execution is not included. The hosted run is not yet verified.
