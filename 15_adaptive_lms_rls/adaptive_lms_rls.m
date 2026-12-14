% LMS and RLS identifying an unknown FIR system (mirror of adaptive_lms_rls.py).
% LMS: w <- w + mu e u;  misadjustment ~ mu tr(R)/2
% RLS: k = P u/(lam + u'P u); w <- w + k e; P <- (P - k u'P)/lam
clear; close all;
figdir = fullfile(fileparts(mfilename('fullpath')), 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end
rng(15);
M = 8; N = 4000; runs = 50; sv = 0.05; mu = 0.01; lam = 0.999;
wo = randn(M,1)/sqrt(M);
mse = zeros(N,2); wend = zeros(M,2);
for r = 1:runs
    x = randn(N+M,1);
    for alg = 1:2
        w = zeros(M,1); P = 100*eye(M);
        for n = 1:N
            u = x(n+M-1:-1:n);
            d = wo'*u + sv*randn;
            e = d - w'*u;
            if alg == 1
                w = w + mu*e*u;
            else
                Pu = P*u; k = Pu/(lam + u'*Pu);
                w = w + k*e; P = (P - k*Pu')/lam;
            end
            mse(n,alg) = mse(n,alg) + e^2;
        end
        wend(:,alg) = wend(:,alg) + w;
    end
end
mse = mse/runs; wend = wend/runs; Jmin = sv^2;
mis = mean(mse(end-999:end,1))/Jmin - 1; mis_th = mu*M/2;
sm = movmean(mse, 20);
nl = find(sm(:,1) < 2*Jmin, 1); nr = find(sm(:,2) < 2*Jmin, 1);
figure('Visible','off');
semilogy(mse(:,1)); hold on; semilogy(mse(:,2)); yline(Jmin,'k--');
legend('LMS','RLS','J_{min}'); xlabel('sample n'); ylabel('MSE'); grid on;
title('System identification, M = 8 taps');
exportgraphics(gcf, fullfile(figdir,'learning_curves_matlab.png'));
ok = [max(abs(wend(:,1)-wo)) < 0.02, max(abs(wend(:,2)-wo)) < 0.01, ...
      abs(mis-mis_th) < 0.5*mis_th, nr < nl];
names = {'LMS weights converge','RLS weights converge', ...
         sprintf('LMS misadjustment %.3f vs theory %.3f',mis,mis_th), ...
         sprintf('RLS faster (%d vs %d samples)',nr,nl)};
for i = 1:4, fprintf('%s %s\n', passfail(ok(i)), names{i}); end
if ~all(ok), error('checks failed'); end
function s = passfail(ok)
if ok, s = 'PASS'; else, s = 'FAIL'; end
end
