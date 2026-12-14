% FIR low-pass: window method and Parks-McClellan (mirror of fir_design.py).
% h[n] = 2 fc sinc(2 fc (n - M/2)) w[n], scaled to unit DC gain.
% firpm minimises the weighted peak error; at the optimum Wp*dp = Ws*ds.
% Note: MATLAB normalises frequency to Nyquist (1 = fs/2); Python uses fs = 1.
clear; close all;
figdir = fullfile(fileparts(mfilename('fullpath')), 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

numtaps = 51; M = numtaps - 1;
fc = 0.225;                                  % cycles/sample
n = (0:M)';
h_win = 2*fc*sinc(2*fc*(n - M/2)) .* (0.54 - 0.46*cos(2*pi*n/M));
h_win = h_win / sum(h_win);
h_tb = fir1(M, 2*fc, hamming(numtaps));      % fir1 also scales to unit DC gain
err_win = max(abs(h_win - h_tb(:)));

fp = 0.20; fsb = 0.25; Wp = 1; Ws = 10;
h_pm = firpm(M, [0 2*fp 2*fsb 1], [1 1 0 0], [Wp Ws]);
[H_pm, f] = freqz(h_pm, 1, 8192, 1);         % f in cycles/sample
H_w = freqz(h_win, 1, 8192, 1);
pb = f <= fp; sb = f >= fsb;
dp = max(abs(abs(H_pm(pb)) - 1)); ds = max(abs(H_pm(sb)));
ratio = (Wp*dp) / (Ws*ds);
sym = max(abs(h_pm - fliplr(h_pm)));

figure('Visible', 'off');
plot(f, 20*log10(abs(H_w)), f, 20*log10(abs(H_pm))); ylim([-100 5]); grid on;
xlabel('frequency (cycles/sample)'); ylabel('dB'); legend('window (Hamming)', 'Parks-McClellan');
title(sprintf('%d-tap low-pass', numtaps));
saveas(gcf, fullfile(figdir, 'fir_response_matlab.png'));

fprintf('own window design vs fir1, max tap error: %.2e  %s\n', err_win, passfail(err_win < 1e-12));
fprintf('equiripple check Wp*dp/(Ws*ds) = %.4f (expect 1)  %s\n', ratio, passfail(abs(ratio-1) < 0.05));
fprintf('tap symmetry max |h[n]-h[M-n]| = %.1e  %s\n', sym, passfail(sym < 1e-12));

function s = passfail(ok)
if ok, s = 'PASS'; else, s = 'FAIL'; end
end
