% Matched filter and LFM pulse compression (mirror of matched_filter.py).
% At fs = B the pulse has N = TB samples; matched-filter SNR gain = N = TB.
% Compressed -3 dB width ~ 0.886/B.
clear; close all;
figdir = fullfile(fileparts(mfilename('fullpath')), 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

T = 20e-6; B = 5e6; TB = T*B;
rng(3);

s = lfm(T, B, B); N = numel(s);
h = conj(flipud(s));
peak = max(abs(conv(s, h)))^2;
sigma2 = 1; trials = 20000;
w = (randn(trials, N) + 1j*randn(trials, N)) * sqrt(sigma2/2);
noise_out = mean(abs(w * conj(s)).^2);       % output sample at the peak lag
gain_db = 10*log10((peak/noise_out) / (1/sigma2));
theory_db = 10*log10(TB);

fs_os = 16*B;
s_os = lfm(T, B, fs_os);
y = abs(conv(s_os, conj(flipud(s_os)))); y = y / max(y);
tau = ((0:numel(y)-1)' - (numel(s_os)-1)) / fs_os;
above = tau(y >= 1/sqrt(2));
width3 = max(above) - min(above);

figure('Visible', 'off');
plot(tau*1e6, 20*log10(y + 1e-9)); xlim([-2 2]); ylim([-50 2]); grid on;
xlabel('delay (us)'); ylabel('dB'); title(sprintf('Matched-filter output, -3 dB width %.0f ns', width3*1e9));
saveas(gcf, fullfile(figdir, 'pulse_compression_matlab.png'));

fprintf('measured SNR gain %.2f dB vs 10log10(TB) = %.2f dB  %s\n', gain_db, theory_db, passfail(abs(gain_db - theory_db) < 0.1));
fprintf('-3 dB width %.1f ns vs 0.886/B = %.1f ns  %s\n', width3*1e9, 0.886/B*1e9, ...
        passfail(abs(width3 - 0.886/B)/(0.886/B) < 0.05));

function s = lfm(T, B, fs)
t = (0:round(T*fs)-1)'/fs - T/2;
s = exp(1j*pi*(B/T)*t.^2);
end

function s = passfail(ok)
if ok, s = 'PASS'; else, s = 'FAIL'; end
end
