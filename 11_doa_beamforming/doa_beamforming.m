% DOA with a ULA: Bartlett vs MUSIC (mirror of doa_beamforming.py).
% P_B = a^H R a / M,  P_MU = 1 / (a^H En En^H a)
clear; close all;
figdir = fullfile(fileparts(mfilename('fullpath')), 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

M = 8; d = 0.5; K = 200; snr_db = 10; rng(6);
grid_deg = linspace(-90, 90, 3601);
steer = @(th) exp(2j*pi*d*(0:M-1)'*sind(th));
Ag = steer(grid_deg);
cases = {[-20 25], [0 7]};
names = {'wide pair', 'close pair'};
resB = false(1,2); resM = false(1,2); errM = zeros(1,2);

figure('Visible', 'off');
for c = 1:2
    ang = cases{c}; D = numel(ang);
    A = steer(ang);
    s = (randn(D, K) + 1j*randn(D, K))/sqrt(2);
    nz = 10^(-snr_db/20) * (randn(M, K) + 1j*randn(M, K))/sqrt(2);
    X = A*s + nz;
    R = X*X'/K;
    pb = real(sum(conj(Ag) .* (R*Ag), 1)) / M;
    [V, Dg] = eig(R); [~, order] = sort(real(diag(Dg)));   % ascending eigenvalues
    En = V(:, order(1:M-D));
    pm = 1 ./ sum(abs(En'*Ag).^2, 1);
    [resB(c), ~] = resolved(pb, grid_deg, ang);
    [resM(c), estM] = resolved(pm, grid_deg, ang);
    if resM(c), errM(c) = max(abs(estM - sort(ang))); end
    subplot(1,2,c);
    plot(grid_deg, 10*log10(pb/max(pb)), grid_deg, 10*log10(pm/max(pm)));
    xlim([-60 60]); ylim([-40 2]); grid on; xlabel('angle (deg)'); legend('Bartlett', 'MUSIC');
    title(sprintf('%s: [%g %g] deg', names{c}, ang(1), ang(2)));
end
saveas(gcf, fullfile(figdir, 'doa_matlab.png'));

fprintf('wide pair: Bartlett %d, MUSIC %d  %s\n', resB(1), resM(1), passfail(resB(1) && resM(1)));
fprintf('close pair: Bartlett %d (expect 0), MUSIC %d, MUSIC max error %.2f deg  %s\n', ...
        resB(2), resM(2), errM(2), passfail(~resB(2) && resM(2) && errM(2) < 1));

function [ok, est] = resolved(p, g, ang)
[pk, loc] = findpeaks(p);
[~, o] = sort(pk, 'descend');
est = sort(g(loc(o(1:min(numel(ang), numel(o))))));
ok = numel(est) == numel(ang) && all(abs(est - sort(ang)) < abs(diff(ang))/2);
end

function s = passfail(ok)
if ok, s = 'PASS'; else, s = 'FAIL'; end
end
