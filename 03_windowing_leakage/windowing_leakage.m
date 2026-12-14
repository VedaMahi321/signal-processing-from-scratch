% Windows, leakage, scalloping loss, ENBW (mirror of windowing_leakage.py).
% ENBW = N sum(w^2) / (sum w)^2 bins
% SL   = -20 log10(|W(0.5 bin)| / |W(0)|)
% Reference values: F. J. Harris, Proc. IEEE, 1978 (periodic windows).
clear; close all;
figdir = fullfile(fileparts(mfilename('fullpath')), 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

N = 1024; n = (0:N-1)';
names = {'rect', 'hann', 'hamming', 'blackman'};
W = [ones(N,1), ...
     0.5 - 0.5*cos(2*pi*n/N), ...
     0.54 - 0.46*cos(2*pi*n/N), ...
     0.42 - 0.5*cos(2*pi*n/N) + 0.08*cos(4*pi*n/N)];
harris = [1.00 3.92 -13.3; 1.50 1.42 -31.5; 1.36 1.78 -42.7; 1.73 1.10 -58.1];

f_fine = linspace(0, 8, 1601)';
E = exp(-2j*pi*f_fine*n'/N);          % DTFT evaluated at fractional bins
figure('Visible', 'off'); hold on;
allok = true;
fprintf('%-9s %6s %6s %6s %6s %7s %7s\n', 'window', 'ENBW', 'Harris', 'SL dB', 'Harris', 'HSL dB', 'Harris');
for i = 1:4
    w = W(:, i);
    enbw = N * sum(w.^2) / sum(w)^2;
    W0 = abs(sum(w));
    sl = -20*log10(abs(exp(-2j*pi*0.5*n'/N) * w) / W0);
    mag = 20*log10(abs(E*w)/W0 + 1e-300);
    pk = findpeaks(mag);                 % Signal Processing Toolbox
    hsl = max(pk);
    plot(f_fine, mag);
    good = abs(enbw - harris(i,1)) < 0.01 && abs(sl - harris(i,2)) < 0.05 && abs(hsl - harris(i,3)) < 0.3;
    allok = allok && good;
    fprintf('%-9s %6.3f %6.2f %6.2f %6.2f %7.1f %7.1f  %s\n', names{i}, enbw, harris(i,1), sl, harris(i,2), hsl, harris(i,3), passfail(good));
end
ylim([-100 3]); xlabel('frequency offset (bins)'); ylabel('dB'); legend(names); grid on;
title('Window spectra (N = 1024)');
saveas(gcf, fullfile(figdir, 'windows_matlab.png'));
fprintf('all window figures match Harris (1978) within table rounding: %s\n', passfail(allok));

function s = passfail(ok)
if ok, s = 'PASS'; else, s = 'FAIL'; end
end
