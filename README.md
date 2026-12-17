# EENG515 Final Project — Compressed Sensing MRI

MATLAB code for the two experiments reported in the paper.

## Repo layout

```
undersampling/          Experiment: sampling mask comparison
  run_undersampling_experiment.m   main computation (wavelet ISTA vs 4 masks, 2 datasets)
  plot_paper_figures.m             generate paper figures from saved results
  figures/                         precomputed results and figures

transform_comparison/   Experiment: sparsifying transform comparison
  run_transform_comparison.m       main computation (zero-fill, wavelet, DCT, TV vs 4 masks)
  plot_vd_gaussian.m               VD Gaussian-specific figures from saved results
  results/                         precomputed results and figures

src/                    Shared functions (add this to the MATLAB path)
  load_mri_data.m       load a fastMRI .h5 slice
  prep_slice.m          crop, normalize, and center-shift a k-space slice
  fft2c.m / ifft2c.m    centered normalized 2-D DFT / IDFT
  zero_filled_baseline.m undersample and return zero-filled reconstruction
  make_mask.m           uniform-random k-space mask
  make_mask_regular.m   regular (periodic) k-space mask
  make_mask_vd_gaussian.m variable-density Gaussian mask
  make_mask_vd_poly.m   variable-density polynomial mask
  generate_mask.m       dispatcher for the four mask types
  reconstruct_wavelet_ista.m  2-level Haar wavelet ISTA
  reconstruct_dct_ista.m      DCT ISTA
  reconstruct_tv.m            TV Chambolle-Pock (PDHG)

archive/                Everything else (earlier drafts, scratch scripts, quick-test outputs)
  experiments/          old standalone experiment scripts
  james/                per-author scratch and intermediate files
  sophia/               per-author draft solver
  olivia/               per-author draft solver
  src/                  empty placeholder removed from src/
  figures/              root-level figures from earlier runs
```

## Data

Download the fastMRI single-coil knee and multi-coil brain datasets from
https://fastmri.med.nyu.edu/ and place the `.tar` files in `data/raw/knee/` and
`data/raw/brain/` respectively (the `data/` tree is gitignored). `load_mri_data`
extracts the archive automatically on first use.

## Running the experiments

Both scripts are self-contained: they set up the path, run the computation, save
results, and generate all figures.

**Sampling mask comparison**

```matlab
cd undersampling
run_undersampling_experiment   % writes figures/results.mat and figures/*.png
plot_paper_figures             % reads figures/results.mat, writes paper PDFs
```

**Sparsifying transform comparison**

```matlab
cd transform_comparison
run_transform_comparison       % writes results/results.mat and results/*.png
plot_vd_gaussian               % reads results/results.mat, writes VD Gaussian figures
```
