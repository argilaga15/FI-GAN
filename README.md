# FI-GAN based on Matlab-GAN [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) 
[![View Matlab-GAN on File Exchange](https://www.mathworks.com/matlabcentral/images/matlab-file-exchange.svg)](https://www.mathworks.com/matlabcentral/fileexchange/74865-matlab-gan)
Collection of MATLAB implementations of Generative Adversarial Networks (GANs) suggested in research papers. This repository is greatly inspired by eriklindernoren's repositories [Keras-GAN](https://github.com/eriklindernoren/Keras-GAN) and [PyTorch-GAN](https://github.com/eriklindernoren/PyTorch-GAN), and contains codes to investigate different architectures of GAN models. 

## Configuration
To run the FI-GAN code, users should have the following MATLAB packages,
'Deep Learning Toolbox'
'Statistics and Machine Learning Toolbox'
'Parallel Computing Toolbox'
'MATLAB Parallel Server'
'Polyspace Bug Finder'

## System Requirements
- NVIDIA GPU with CUDA capability and at least 2 GB dedicated memory. For less than 2 GB of available memory, network complexity, latent dimension and batch size can be reduced until the model fits the memory, but no results guaranteed.

## Datasets
- [X-Ray CT sand](https://doi.org/10.6084/m9.figshare.6938261.v1)
