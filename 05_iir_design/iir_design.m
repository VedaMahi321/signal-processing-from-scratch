% IIR design: Butterworth by hand via the bilinear transform, Chebyshev I
% (mirror of iir_design.py).
% Analog poles s_k = Wc exp(j pi (2k+N-1)/(2N)), pre-warped Wc = 2 fs tan(wc/2),
% bilinear z = (1 + s/(2fs)) / (1 - s/(2fs)), zeros at z = -1.
clear; close all;
figdir = fullfile(fileparts(mfilename('fullpath')), 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

fs = 1000; fc = 100; order = 5;
Wc = 2*fs*tan(pi*fc/fs);                     % pre-warp (wc = 2 pi fc / fs)
k = 1:order;
s_poles = Wc * exp(1j*pi*(2*k + order - 1)/(2*order));
z_poles = (1 + s_poles/(2*fs)) ./ (1 - s_poles/(2*fs));
b = real(poly(-ones(1, order)));
a = real(poly(z_poles));
b = b * sum(a) / sum(b);                     % unit DC gain

[b_ref, a_ref] = butter(order, fc/(fs/2));
[H, f] = freqz(b, a, 4096, fs);
H_ref = freqz(b_ref, a_ref, 4096, fs);
resp_err = max(abs(H - H_ref));
gain_fc = 20*log10(abs(freqz(b, a, [fc fc], fs)));
gain_fc = gain_fc(1);

rp = 1;
[b_c, a_c] = cheby1(order, rp, fc/(fs/2));
H_c = freqz(b_c, a_c, 4096, fs);
cheb_ripple = -20*log10(min(abs(H_c(f <= fc))));
max_pole = max([abs(z_poles(:)); abs(roots(a_c))]);

figure('Visible', 'off');
subplot(1,2,1);
plot(f, 20*log10(abs(H)), f, 20*log10(abs(H_ref)), '--', f, 20*log10(abs(H_c)));
ylim([-80 3]); grid on; xlabel('Hz'); ylabel('dB');
legend('Butterworth (own)', 'butter', 'Chebyshev I');
subplot(1,2,2);
zplane(b, a); title('Butterworth poles and zeros');
saveas(gcf, fullfile(figdir, 'iir_response_matlab.png'));

fprintf('own Butterworth vs butter, max |H| difference: %.2e  %s\n', resp_err, passfail(resp_err < 1e-10));
fprintf('gain at fc = %.6f dB (expect -3.0103)  %s\n', gain_fc, passfail(abs(gain_fc + 3.0103) < 1e-4));
fprintf('Chebyshev pass-band ripple = %.4f dB (expect %g)  %s\n', cheb_ripple, rp, passfail(abs(cheb_ripple - rp) < 1e-3));
fprintf('largest pole radius = %.4f  %s\n', max_pole, passfail(max_pole < 1));

function s = passfail(ok)
if ok, s = 'PASS'; else, s = 'FAIL'; end
end
