% DFT from scratch (mirror of dft_from_scratch.py):
% naive O(N^2) matrix DFT, recursive radix-2 FFT, built-in fft.
% X[k] = sum_n x[n] exp(-j 2 pi k n / N)
% Radix-2: X[k] = E[k] + W^k O[k], X[k+N/2] = E[k] - W^k O[k], W = exp(-j 2 pi/N).
clear; close all;
figdir = fullfile(fileparts(mfilename('fullpath')), 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

rng(1);
N = 1024;
x = randn(N,1) + 1j*randn(N,1);
X_ref = fft(x);
err_naive = max(abs(dft_naive(x) - X_ref));
err_fft = max(abs(fft_radix2(x) - X_ref));

sizes = [16 32 64 128 256 512];
t_naive = zeros(size(sizes)); t_rad = t_naive; t_builtin = t_naive;
for i = 1:numel(sizes)
    v = randn(sizes(i), 1);
    tic; dft_naive(v); t_naive(i) = toc;
    tic; fft_radix2(v); t_rad(i) = toc;
    tic; fft(v); t_builtin(i) = toc;
end
figure('Visible', 'off');
loglog(sizes, t_naive, 'o-', sizes, t_rad, 's-', sizes, t_builtin, '^-'); grid on;
legend('DFT matrix O(N^2)', 'recursive radix-2', 'built-in fft');
xlabel('N'); ylabel('time (s)'); title('Run time (one run each)');
saveas(gcf, fullfile(figdir, 'dft_timing_matlab.png'));

tol = 1e-9 * N;
fprintf('max error naive DFT vs fft: %.2e  %s\n', err_naive, passfail(err_naive < tol));
fprintf('max error radix-2 vs fft:   %.2e  %s\n', err_fft, passfail(err_fft < tol));

function X = dft_naive(x)
N = numel(x); n = (0:N-1)';
W = exp(-2j*pi*(n*n')/N);           % DFT matrix
X = W * x(:);
end

function X = fft_radix2(x)
x = x(:); N = numel(x);
if N == 1, X = x; return; end
E = fft_radix2(x(1:2:end));         % even samples (MATLAB is 1-based)
O = fft_radix2(x(2:2:end));         % odd samples
tw = exp(-2j*pi*(0:N/2-1)'/N) .* O;
X = [E + tw; E - tw];
end

function s = passfail(ok)
if ok, s = 'PASS'; else, s = 'FAIL'; end
end
