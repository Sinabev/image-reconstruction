import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.linalg import svd, lstsq
from scipy.signal import convolve2d


def load_image(path=None):
    if path:
        data = loadmat(path)
        x = np.asarray(data['X'][:, 25494], dtype=float).reshape(28, 28)
        if x.max() > 1:
            x /= x.max()
        return x
    x = np.zeros((28, 28))
    x[4:8, 7:21] = 1
    x[7:24, 17:21] = 1
    return x


def convolution_matrix(shape, kernel):
    out_shape = tuple(np.array(shape) + np.array(kernel.shape) - 1)
    A = np.empty((np.prod(out_shape), np.prod(shape)))
    for i in range(A.shape[1]):
        e = np.zeros(shape)
        e[i % shape[0], i // shape[0]] = 1
        A[:, i] = convolve2d(e, kernel, mode='full').ravel(order='F')
    return A, out_shape


def experiment(x, sigma=0.02, seed=1):
    r = np.arange(-2, 3)
    kernel = np.exp(-(r[:, None]**2 + r[None, :]**2)/2)
    kernel /= kernel.sum()
    A, shape = convolution_matrix(x.shape, kernel)
    v = x.ravel(order='F')
    y = convolve2d(x, kernel, mode='full')
    b = y.ravel(order='F')
    assert np.allclose(A @ v, b)
    U, s, Vh = svd(A, full_matrices=False)
    noisy = b + sigma * np.random.default_rng(seed).standard_normal(b.shape)
    clean = Vh.T @ ((U.T @ b) / s)
    direct = Vh.T @ ((U.T @ noisy) / s)
    lambdas = np.array([.0001, .001, .01, .1, 1])
    estimates = [Vh.T @ (s/(s*s + lam)*(U.T @ noisy)) for lam in lambdas]
    relative = lambda a: np.linalg.norm(a-v)/np.linalg.norm(v)
    errors = [relative(a) for a in estimates]
    best = int(np.argmin(errors))
    rows = np.arange(b.size).reshape(shape, order='F')[::2, ::2].ravel(order='F')
    B = A[rows, :]
    z = y[::2, ::2]
    assert np.allclose(B @ v, z.ravel(order='F'))
    down = lstsq(B, z.ravel(order='F'))[0]
    assert np.linalg.norm(B @ down - z.ravel(order='F')) < 1e-8
    assert relative(clean) < 1e-8
    if sigma > 0:
        assert min(errors) < relative(direct)
    images = [x, y, clean.reshape(x.shape, order='F'), noisy.reshape(shape, order='F'),
              direct.reshape(x.shape, order='F'), estimates[best].reshape(x.shape, order='F'),
              z, down.reshape(x.shape, order='F')]
    metrics = {'condition_number': s[0]/s[-1], 'clean_error': relative(clean),
               'noisy_inverse_error': relative(direct), 'best_lambda': lambdas[best],
               'regularized_error': errors[best], 'downsample_error': relative(down)}
    return images, metrics, s, lambdas, errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mnist', type=Path)
    parser.add_argument('--noise', type=float, default=.02)
    parser.add_argument('--output', type=Path, default=Path('examples'))
    args = parser.parse_args()
    if not np.isfinite(args.noise) or args.noise < 0:
        parser.error('Noise must be finite and non-negative')
    images, metrics, s, lambdas, errors = experiment(load_image(args.mnist), args.noise)
    args.output.mkdir(parents=True, exist_ok=True)
    titles = ['Input', 'Full Gaussian blur', 'Clean pseudoinverse', 'Noisy measurement',
              'Noisy pseudoinverse', f"Tikhonov (lambda={metrics['best_lambda']:g})",
              'Downsampled blur', 'Minimum-norm estimate']
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), layout='constrained')
    for ax, img, title in zip(axes.flat, images, titles):
        ax.imshow(img, cmap='gray', vmin=0, vmax=1)
        ax.set_title(title, fontsize=10)
        ax.axis('off')
    fig.savefig(args.output/'reconstruction.png', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    axes[0].semilogy(s); axes[0].set(xlabel='Singular-value index', ylabel='Singular value', title='Ill-conditioning')
    axes[1].loglog(lambdas, errors, 'o-'); axes[1].set(xlabel='Regularization parameter', ylabel='Relative error', title='Bias–noise trade-off')
    for ax in axes: ax.grid(True, alpha=.3)
    fig.savefig(args.output/'conditioning.png', dpi=150)
    with (args.output/'metrics.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['metric','value']); w.writerows(metrics.items())
    for k, v in metrics.items(): print(f'{k}: {v:.8g}')


if __name__ == '__main__':
    main()
