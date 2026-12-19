# Signal processing from scratch

[![checks](https://github.com/VedaMahi321/signal-processing-from-scratch/actions/workflows/checks.yml/badge.svg)](https://github.com/VedaMahi321/signal-processing-from-scratch/actions/workflows/checks.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25416851.svg)](https://doi.org/10.5281/zenodo.25416851)

Fourteen short, self-checking scripts that go from sampling to radar detection and estimation bounds.
Each topic has a Python file and a MATLAB file doing the same thing. Every script writes a figure and
**checks its own numbers** against the textbook formula, then prints PASS or FAIL.

```
pip install -r requirements.txt
python run_all.py          # runs all 14, prints PASS/FAIL per topic
```

MATLAB: open any `.m` file and run it (base MATLAB, no toolboxes needed).


<p align="center">
<img src="09_fmcw_radar_range_doppler/figures/range_doppler.png" width="45%">
<img src="10_cfar/figures/cfar.png" width="45%"><br>
<img src="11_doa_beamforming/figures/doa.png" width="45%">
<img src="14_estimation_crlb/figures/freq_crlb.png" width="45%">
</p>

| # | Topic | What is checked |
|---|-------|-----------------|
| 01 | [Sampling and aliasing](01_sampling_aliasing) | folded frequency `|f0 - fs·round(f0/fs)|`, sinc reconstruction |
| 02 | [DFT from scratch](02_dft_from_scratch) | naive O(N²) DFT and recursive radix-2 FFT match `numpy.fft`; timing |
| 03 | [Windowing and leakage](03_windowing_leakage) | ENBW, scalloping loss, highest sidelobe vs Harris (1978) |
| 04 | [FIR design](04_fir_design) | window method vs Parks-McClellan, equiripple condition |
| 05 | [IIR design](05_iir_design) | Butterworth by hand via bilinear transform with pre-warping, Chebyshev I |
| 06 | [Convolution and correlation](06_convolution_correlation) | linear vs circular, zero-padding rule, overlap-add |
| 07 | [STFT and spectrogram](07_stft_spectrogram) | chirp ridge follows the instantaneous frequency |
| 08 | [Matched filter](08_matched_filter_pulse_compression) | LFM pulse compression, SNR gain = time-bandwidth product |
| 09 | [FMCW radar](09_fmcw_radar_range_doppler) | beat signal, range and Doppler FFTs, range-Doppler map, cell sizes |
| 10 | [CA-CFAR](10_cfar) | measured false-alarm rate vs design Pfa, Swerling-1 Pd |
| 11 | [Direction of arrival](11_doa_beamforming) | Bartlett vs MUSIC on a uniform linear array |
| 12 | [OFDM](12_ofdm_basics) | cyclic prefix, one-tap equalisation, QPSK BER vs theory |
| 13 | [Kalman filter](13_kalman_filter) | constant-velocity model, NEES consistency test |
| 14 | [Estimation and the CRLB](14_estimation_crlb) | tone frequency estimator variance vs Cramér-Rao bound |
| 15 | [Adaptive filters: LMS and RLS](15_adaptive_lms_rls) | weights converge; LMS misadjustment vs mu tr(R)/2; RLS converges faster |
| 16 | [Multirate and polyphase decimation](16_multirate_polyphase) | polyphase equals direct filtering; anti-alias filter removes the folded tone |
| 17 | [Carrier frequency offset estimation](17_cfo_estimation) | repeated-block estimator variance vs theory; ambiguity range |

Topics 08 to 11 are the core of an FMCW radar chain (compression, range-Doppler, detection, angle).
Topic 12 is the OFDM side used in integrated sensing and communication work. Topics 13 and 14 cover
tracking and the limits on how well a parameter can be estimated.

## References

- A. V. Oppenheim, R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed., Pearson, 2010.
- F. J. Harris, "On the use of windows for harmonic analysis with the DFT," *Proc. IEEE*, 66(1), 1978.
- M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014.
- H. Rohling, "Radar CFAR thresholding in clutter and multiple target situations," *IEEE Trans. AES*, 1983.
- R. O. Schmidt, "Multiple emitter location and signal parameter estimation," *IEEE Trans. AP*, 1986.
- Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to Tracking and Navigation*, Wiley, 2001.
- S. M. Kay, *Fundamentals of Statistical Signal Processing: Estimation Theory*, Prentice Hall, 1993.
- D. Rife, R. Boorstyn, "Single-tone parameter estimation from discrete-time observations," *IEEE Trans. IT*, 1974.

MIT licence.
- S. Haykin, *Adaptive Filter Theory*, 5th ed., Pearson, 2014.
- P. P. Vaidyanathan, *Multirate Systems and Filter Banks*, Prentice Hall, 1993.
- P. H. Moose, "A technique for orthogonal frequency division multiplexing frequency offset correction," *IEEE Trans. Commun.*, 42(10), 1994.
