% CFO from a repeated training block (mirror of cfo_estimation.py).
% z = sum r[n+L] conj(r[n]),  f^ = angle(z)/(2 pi L),  var ~ 1/((2 pi L)^2 L SNR)
clear; close all;
figdir = fullfile(fileparts(mfilename('fullpath')), 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end
rng(17); L = 64; T = 4000;
s = exp(1j*2*pi*rand(1,L)); f = 0.2/(2*L); n = 0:2*L-1;
snr_db = 0:3:30; vm = zeros(size(snr_db)); vt = vm; b = vm;
tx = repmat(s,1,2).*exp(1j*2*pi*f*n);
for i = 1:numel(snr_db)
    snr = 10^(snr_db(i)/10); sg = sqrt(1/snr);
    r = tx + sg/sqrt(2)*(randn(T,2*L) + 1j*randn(T,2*L));
    z = sum(r(:,L+1:end).*conj(r(:,1:L)), 2);
    fh = angle(z)/(2*pi*L);
    vm(i) = var(fh); b(i) = mean(fh) - f; vt(i) = 1/((2*pi*L)^2*L*snr);
end
ratio = vm./vt; hi = snr_db >= 12;
figure('Visible','off');
semilogy(snr_db, vm, 'o-'); hold on; semilogy(snr_db, vt, 'k--'); grid on;
legend('measured','theory'); xlabel('SNR (dB)'); ylabel('var(f^)');
exportgraphics(gcf, fullfile(figdir,'cfo_variance_matlab.png'));
ok = [all(ratio(hi) > 0.8 & ratio(hi) < 1.25), abs(b(end)) < 0.01*f];
names = {sprintf('variance matches theory (ratio %.2f..%.2f)',min(ratio(hi)),max(ratio(hi))), ...
         'unbiased at 30 dB'};
for i = 1:2, fprintf('%s %s\n', passfail(ok(i)), names{i}); end
if ~all(ok), error('checks failed'); end
function s = passfail(ok)
if ok, s = 'PASS'; else, s = 'FAIL'; end
end
