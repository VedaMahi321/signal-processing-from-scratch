% Tone frequency estimation vs CRLB (mirror of freq_crlb.py).
% CRLB: var(f) >= 6 / ((2 pi)^2 SNR N (N^2 - 1)), f in cycles/sample.
% Estimator: zero-padded FFT peak + parabola through the peak and neighbours.
clear; close all;
figdir = fullfile(fileparts(mfilename('fullpath')), 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

N = 64; trials = 4000; rng(9);
snr_db = -10:4:38; pads = [1 4 16];
mse = zeros(numel(pads), numel(snr_db));
n = 0:N-1;
for i = 1:numel(snr_db)
    snr = 10^(snr_db(i)/10);
    f = -0.4 + 0.8*rand(trials, 1);
    phi = 2*pi*rand(trials, 1);
    w = (randn(trials, N) + 1j*randn(trials, N))/sqrt(2);
    x = sqrt(snr)*exp(1j*(2*pi*f*n + phi)) + w;
    for p = 1:numel(pads)
        fh = estimate(x, pads(p));
        err = mod(fh - f + 0.5, 1) - 0.5;
        mse(p, i) = mean(err.^2);
    end
end
bound = 6 ./ ((2*pi)^2 * 10.^(snr_db/10) * N * (N^2 - 1));

figure('Visible', 'off');
semilogy(snr_db, bound, 'k-', snr_db, mse(1,:), 'o-', snr_db, mse(2,:), '^-', snr_db, mse(3,:), 's-'); grid on;
xlabel('SNR (dB)'); ylabel('MSE (cycles/sample)^2'); legend('CRLB', 'x1', 'x4', 'x16');
saveas(gcf, fullfile(figdir, 'freq_crlb_matlab.png'));

ratio16 = mse(3,:) ./ bound;
band = snr_db >= 2 & snr_db <= 38;
fprintf('x16: max MSE/CRLB for SNR 2..38 dB = %.2f  %s\n', max(ratio16(band)), passfail(all(ratio16(band) < 10^0.1)));
fprintf('below threshold (-10 dB) MSE/CRLB = %.0f  %s\n', ratio16(1), passfail(ratio16(1) > 10));

function fh = estimate(x, P)
Nfft = P*size(x, 2);
X = abs(fft(x, Nfft, 2));
[~, k] = max(X, [], 2);                       % 1-based bin index
km = mod(k-2, Nfft) + 1; kp = mod(k, Nfft) + 1;
r = (1:size(x,1))';
ym = X(sub2ind(size(X), r, km)); y0 = X(sub2ind(size(X), r, k)); yp = X(sub2ind(size(X), r, kp));
delta = 0.5*(ym - yp) ./ (ym - 2*y0 + yp);
fh = mod((k - 1 + delta)/Nfft + 0.5, 1) - 0.5;
end

function s = passfail(ok)
if ok, s = 'PASS'; else, s = 'FAIL'; end
end
