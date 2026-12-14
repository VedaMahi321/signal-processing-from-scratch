% Kalman filter, constant-velocity model, NEES check (mirror of kalman_cv.py).
% Base MATLAB: chi-square band from chi2inv needs the Statistics Toolbox, so
% the band is computed with the Wilson-Hilferty approximation instead.
clear; close all;
figdir = fullfile(fileparts(mfilename('fullpath')), 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

T = 0.1; q = 0.5; sz = 1.0;
F = [1 T; 0 1]; Q = q*[T^3/3 T^2/2; T^2/2 T];
H = [1 0]; R = sz^2;
steps = 200; Mc = 500; rng(8);
Lq = chol(Q, 'lower');
nees = zeros(Mc, steps); ep = nees; em = nees;
for r = 1:Mc
    x = [0; 5];
    P = diag([sz^2 100]);
    xh = x + chol(P, 'lower')*randn(2,1);
    for k = 1:steps
        x = F*x + Lq*randn(2,1);
        z = H*x + sz*randn;
        xh = F*xh; P = F*P*F' + Q;           % predict
        S = H*P*H' + R; K = P*H'/S;
        xh = xh + K*(z - H*xh);              % update
        P = (eye(2) - K*H)*P;
        e = x - xh;
        nees(r,k) = e'/P*e; ep(r,k) = e(1); em(r,k) = z - x(1);
    end
    if r == 1, Pss = F*P*F' + Q; end
end
% steady-state prediction covariance by iterating the Riccati recursion
Pr = eye(2);
for i = 1:5000
    Pr = F*(Pr - Pr*H'/(H*Pr*H' + R)*H*Pr)*F' + Q;
end
ric_err = max(abs(Pss(:) - Pr(:)) ./ abs(Pr(:)));

anees = mean(nees, 1);
dof = 2*Mc;
wh = @(z) dof*(1 - 2/(9*dof) + z*sqrt(2/(9*dof)))^3 / Mc;   % Wilson-Hilferty
lo = wh(-1.959964); hi = wh(1.959964);
inside = mean(anees >= lo & anees <= hi);
rmse_f = sqrt(mean(ep(:, 51:end).^2, 'all'));
Ppost = Pr - Pr*H'/(H*Pr*H' + R)*H*Pr;
rmse_pred = sqrt(Ppost(1,1));

figure('Visible', 'off');
plot(anees); hold on; yline(lo, '--'); yline(hi, '--');
xlabel('step'); title(sprintf('Average NEES over %d runs', Mc));
saveas(gcf, fullfile(figdir, 'kalman_nees_matlab.png'));

fprintf('steps inside 95%% band [%.3f, %.3f]: %.1f%%  %s\n', lo, hi, 100*inside, passfail(inside >= 0.9));
fprintf('position RMSE %.3f m vs sqrt(P) %.3f m  %s\n', rmse_f, rmse_pred, passfail(abs(rmse_f - rmse_pred)/rmse_pred < 0.03));
fprintf('steady-state P- vs Riccati fixed point, rel. error %.1e  %s\n', ric_err, passfail(ric_err < 1e-6));

function s = passfail(ok)
if ok, s = 'PASS'; else, s = 'FAIL'; end
end
