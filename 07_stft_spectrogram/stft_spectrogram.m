% STFT of a linear chirp (mirror of stft_spectrogram.py).
% X[m,k] = sum_n x[n+mR] w[n] exp(-j 2 pi k n / L); ridge should follow f0 + k t.
clear; close all;
figdir = fullfile(fileparts(mfilename('fullpath')), 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

fs = 1000; T = 2; t = (0:T*fs-1)/fs;
f0 = 50; f1 = 400; kr = (f1 - f0)/T;
x = cos(2*pi*(f0*t + 0.5*kr*t.^2));

L = 256; hop = 64;
w = hann(L, 'periodic');
starts = 0:hop:numel(x)-L;
X = zeros(L/2+1, numel(starts));
for m = 1:numel(starts)
    seg = x(starts(m)+(1:L))' .* w;
    F = fft(seg);
    X(:, m) = F(1:L/2+1) / sum(w);
end
% built-in reference (Signal Processing Toolbox); scaled the same way
S = spectrogram(x, w, L-hop, L, fs) / sum(w);
err_tb = max(abs(X(:) - S(:)));

freqs = (0:L/2) * fs / L;
t_centre = (starts + L/2) / fs;
[~, idx] = max(abs(X), [], 1);
ridge_err = max(abs(freqs(idx) - (f0 + kr*t_centre)));

figure('Visible', 'off');
imagesc(t_centre, freqs, 20*log10(abs(X) + 1e-9), [-60 -6]); axis xy; hold on;
plot(t_centre, f0 + kr*t_centre, 'w--');
xlabel('time (s)'); ylabel('Hz'); title('Spectrogram, 256-sample Hann window'); colorbar;
saveas(gcf, fullfile(figdir, 'spectrogram_matlab.png'));

fprintf('own STFT vs spectrogram, max error: %.2e  %s\n', err_tb, passfail(err_tb < 1e-12));
fprintf('ridge vs f0 + k t, max error %.2f Hz (bin %.2f Hz)  %s\n', ridge_err, fs/L, passfail(ridge_err <= fs/L));

function s = passfail(ok)
if ok, s = 'PASS'; else, s = 'FAIL'; end
end
