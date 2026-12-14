% Sampling and aliasing (mirror of sampling_aliasing.py).
% A tone at f0 sampled at fs appears at |f0 - fs*round(f0/fs)| in [0, fs/2].
% A tone below fs/2 is rebuilt from its samples by sinc interpolation.
clear; close all;
figdir = fullfile(fileparts(mfilename('fullpath')), 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

fs = 10; N = 1000; n = 0:N-1;
tones = [3 7 13 18.5];
measured = zeros(size(tones)); predicted = zeros(size(tones));
w = hann(N, 'periodic')';
for i = 1:numel(tones)
    x = cos(2*pi*tones(i)*n/fs);
    X = abs(fft(x .* w));
    [~, k] = max(X(1:N/2+1));
    measured(i) = (k-1) * fs / N;
    predicted(i) = abs(tones(i) - fs*round(tones(i)/fs));
end
alias_err = max(abs(measured - predicted));

% sinc reconstruction, checked away from the record ends (truncated sum)
f0 = 2.3;
x = sin(2*pi*f0*n/fs);
t = linspace(40, 60, 2001)';
x_rec = sinc(fs*t - n) * x';        % sinc(u) = sin(pi u)/(pi u)
x_true = sin(2*pi*f0*t);
rec_err = max(abs(x_rec - x_true));

tt = linspace(0, 1, 2000); ns = 0:10;
figure('Visible', 'off');
subplot(2,1,1);
plot(tt, cos(2*pi*7*tt), tt, cos(2*pi*3*tt), '--', ns/fs, cos(2*pi*7*ns/fs), 'ko');
legend('7 Hz tone', '3 Hz alias', 'samples, fs = 10 Hz'); xlabel('time (s)');
title('Two tones, same samples');
subplot(2,1,2);
plot(t, x_true, t, x_rec, '--'); xlim([45 47]); xlabel('time (s)');
legend('true', 'sinc reconstruction'); title('Reconstruction of a 2.3 Hz tone');
saveas(gcf, fullfile(figdir, 'aliasing_matlab.png'));

for i = 1:numel(tones)
    fprintf('tone %5.1f Hz -> measured %5.2f Hz, predicted alias %5.2f Hz\n', tones(i), measured(i), predicted(i));
end
fprintf('max alias-frequency error: %.3g Hz  %s\n', alias_err, passfail(alias_err < 0.011));
fprintf('max sinc reconstruction error: %.3g  %s\n', rec_err, passfail(rec_err < 0.005));

function s = passfail(ok)
if ok, s = 'PASS'; else, s = 'FAIL'; end
end
