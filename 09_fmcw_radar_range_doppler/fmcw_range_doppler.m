% FMCW range-Doppler map (mirror of fmcw_range_doppler.py).
% f_b = 2 S R / c, f_d = 2 v / lambda; dR = c/(2B), dv = lambda/(2 N Tc).
clear; close all;
figdir = fullfile(fileparts(mfilename('fullpath')), 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

c = 3e8; fc = 77e9; lam = c/fc;
B = 300e6; Ns = 256; fs = 10e6; T_ramp = Ns/fs; S = B/T_ramp;
Tc = 40e-6; N = 128;
targets = [12.3 4.1 1.0; 30.7 -7.35 0.5; 19.0 0.0 0.7];   % R (m), v (m/s), amplitude

rng(4);
n = (0:Ns-1)'; m = 0:N-1;
beat = zeros(Ns, N);
for i = 1:size(targets, 1)
    R = targets(i,1); v = targets(i,2); a = targets(i,3);
    fb = 2*S*R/c; fd = 2*v/lam;
    beat = beat + a*exp(1j*(2*pi*(fb*n/fs + fd*m*Tc) + 4*pi*R/lam));
end
beat = beat + 0.1*(randn(Ns, N) + 1j*randn(Ns, N));

win = hanning(Ns) * hanning(N)';             % separable 2-D window
rd = fftshift(fft(fft(beat .* win, [], 1), [], 2), 2);
P = 20*log10(abs(rd) + 1e-12);

range_axis = (0:Ns-1)' * fs/Ns * c/(2*S);
vel_axis = ((0:N-1) - N/2) / (N*Tc) * lam/2;
dR = c/(2*B); dv = lam/(2*N*Tc);
ok1 = abs(range_axis(2) - dR) < 1e-9 && abs((vel_axis(2) - vel_axis(1)) - dv) < 1e-12;

Pw = P; worst = 0;
found = zeros(size(targets,1), 2);
for i = 1:size(targets, 1)
    [~, idx] = max(Pw(:)); [r, d] = ind2sub(size(Pw), idx);
    found(i,:) = [range_axis(r) vel_axis(d)];
    Pw(max(r-3,1):min(r+3,Ns), max(d-3,1):min(d+3,N)) = -Inf;
end
for i = 1:size(targets, 1)
    cost = abs(found(:,1) - targets(i,1))/dR + abs(found(:,2) - targets(i,2))/dv;
    [~, j] = min(cost);
    worst = max([worst, abs(found(j,1)-targets(i,1))/dR, abs(found(j,2)-targets(i,2))/dv]);
    fprintf('target R=%5.2f v=%6.2f -> found R=%5.2f v=%6.2f\n', targets(i,1), targets(i,2), found(j,1), found(j,2));
end

figure('Visible', 'off');
imagesc(vel_axis, range_axis, P - max(P(:)), [-60 0]); axis xy; ylim([0 45]); colorbar;
xlabel('radial velocity (m/s)'); ylabel('range (m)');
title(sprintf('Range-Doppler map: dR = %.2f m, dv = %.3f m/s', dR, dv));
saveas(gcf, fullfile(figdir, 'range_doppler_matlab.png'));

fprintf('cell sizes match c/2B and lambda/(2 N Tc): %s\n', passfail(ok1));
fprintf('worst error %.2f cells (limit 0.5)  %s\n', worst, passfail(worst <= 0.5));

function s = passfail(ok)
if ok, s = 'PASS'; else, s = 'FAIL'; end
end
