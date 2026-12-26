<p align="center">
<h1 align="center"><strong>WaveletGaussian: Wavelet-domain Diffusion for Sparse-view 3D Gaussian Object Reconstruction</strong></h1>
  <p align="center">
    <a href='https://hungnguyen311299.github.io/' target='_blank'>Hung Nguyen</a>
    ·
    <a href='https://blarklee.github.io/' target='_blank'>Runfa Li</a>
    ·
    <a href='https://www.linkedin.com/in/le-dinh-an/' target='_blank'>An Le</a>
    ·
    <a href='https://jacobsschool.ucsd.edu/people/profile/truong-q-nguyen' target='_blank'>Truong Nguyen</a>
    <br>
    Video Processing Lab, University of California San Diego
    <br>
    ICASSP 2026
  </p>
</p>
<p align="center">
  <a href='https://arxiv.org/abs/2509.19073'>
    <img src='https://img.shields.io/badge/arXiv-2509.19073-A42C25?style=flat&logo=arXiv&logoColor=A42C25'></a>
  <a href='https://arxiv.org/pdf/2509.19073'>
    <img src='https://img.shields.io/badge/Paper-PDF-yellow?style=flat&logo=arXiv&logoColor=yellow'></a>
  <a href='https://hungnguyen311299.github.io/projects/waveletgaussian/'>
    <img src='https://img.shields.io/badge/Project-Page-green?style=flat&logo=Google%20chrome&logoColor=green'></a>
</p>

This repo runs both WaveletGaussian and the [GaussianObject](https://github.com/GaussianObject/GaussianObject) baseline.

## Environment

```sh
git clone --recursive https://github.com/hungnguyen311299/WaveletGaussian.git
cd WaveletGaussian
conda create -n waveletgaussian python=3.11 -y
conda activate waveletgaussian
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt --no-build-isolation   # compiles the CUDA submodules (needs nvcc matching PyTorch's CUDA)
cd models && python download_hf_models.py && cd ..     # Stable Diffusion 1.5 + ControlNets
```

## Data

These commands download the 4-view Mip-NeRF 360 and OmniObject3D splits released by GaussianObject:

```sh
gdown --folder https://drive.google.com/drive/folders/1DUOxFybdsSYJHI5p79O_QH87TIODiJ8h -O data
unzip data/mip360.zip -d data && unzip data/omni3d.zip -d data
```

## Run

```sh
bash run.sh gaussianobject    # GaussianObject
bash run.sh waveletgaussian   # WaveletGaussian
```

Each command trains every scene (3 from Mip-NeRF 360, 17 from OmniObject3D) and prints the mean test metrics for each dataset.
To run a single dataset, add `mip360` or `omni3d`, for example `bash run.sh waveletgaussian mip360`. Outputs go to
`output/<dataset>/<scene>/`. Finished stages are skipped when you run the script again.

## Results

The table uses 4 input views on one RTX 4070 Ti SUPER. Time is per scene, measured from the visual hull to the final model.

| Method | Mip-NeRF 360 PSNR / SSIM / LPIPS | Time (min) | OmniObject3D PSNR / SSIM / LPIPS | Time (min) |
|---|---|---|---|---|
| GaussianObject | 24.81 / 0.934 / 0.050 | 33.8 | 30.75 / 0.975 / 0.021 | 33.4 |
| WaveletGaussian | 25.15 / 0.934 / 0.054 | 23.2 | 31.12 / 0.975 / 0.023 | 18.6 |

## Citation

```bibtex
@inproceedings{nguyen2026waveletgaussian,
  title     = {WaveletGaussian: Wavelet-domain Diffusion for Sparse-view 3D Gaussian Object Reconstruction},
  author    = {Nguyen, Hung and Li, Runfa and Le, An and Nguyen, Truong},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages     = {9892--9896},
  year      = {2026},
  doi       = {10.1109/ICASSP55912.2026.11460897}
}
```

Built on [GaussianObject](https://github.com/GaussianObject/GaussianObject),
[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting),
[ControlNet](https://github.com/lllyasviel/ControlNet), and [threestudio](https://github.com/threestudio-project/threestudio);
their licenses apply to the corresponding code.
