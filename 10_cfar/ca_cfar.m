% CA-CFAR on exponential (square-law) noise (mirror of ca_cfar.py).
% alpha = Nt (Pfa^(-1/Nt) - 1);  Swerling 1: Pd = (1 + alpha/(Nt(1+s)))^(-Nt)
clear; close all;
figdir = fullfile(fileparts(mfilename('fullpath')), 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

Nt = 16; rng(5);
alpha = @(pfa) Nt*(pfa^(-1/Nt) - 1);
allok = true;
for pfa = [1e-2 1e-3 1e-4]
    a = alpha(pfa); hits = 0; total = 0;
    for mu = [0.1 1 37]                      % different noise floors
        for rep = 1:10
            n = 200000;
            train = -mu*log(rand(n, Nt));    % exponential, mean mu
            cut = -mu*log(rand(n, 1));
            hits = hits + sum(cut > a*mean(train, 2));
            total = total + n;
        end
    end
    meas = hits/total; sd = sqrt(pfa*(1-pfa)/total);
    good = abs(meas - pfa) < 4*sd; allok = allok && good;
    fprintf('nominal Pfa %.0e: measured %.3e over %d cells  %s\n', pfa, meas, total, passfail(good));
end

snr_db = 0:2:24; pfa = 1e-4; a = alpha(pfa);
pd = zeros(size(snr_db));
for i = 1:numel(snr_db)
    s = 10^(snr_db(i)/10); n = 50000;
    train = -log(rand(n, Nt));
    cut = -(1+s)*log(rand(n, 1));            % Swerling 1 target + noise
    pd(i) = mean(cut > a*mean(train, 2));
end
pd_th = (1 + a./(Nt*(1 + 10.^(snr_db/10)))).^(-Nt);
pd_err = max(abs(pd - pd_th));
allok = allok && pd_err < 0.01;

figure('Visible', 'off');
plot(snr_db, pd_th, '-', snr_db, pd, 'o'); grid on;
xlabel('SNR (dB)'); ylabel('Pd'); legend('theory (Swerling 1)', 'Monte Carlo');
title(sprintf('CA-CFAR, Nt = %d, Pfa = 1e-4', Nt));
saveas(gcf, fullfile(figdir, 'cfar_matlab.png'));
fprintf('Pd vs theory max abs error %.4f  %s\n', pd_err, passfail(pd_err < 0.01));
fprintf('overall: %s\n', passfail(allok));

function s = passfail(ok)
if ok, s = 'PASS'; else, s = 'FAIL'; end
end
