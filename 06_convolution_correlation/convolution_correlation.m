% Linear vs circular convolution, correlation, overlap-add
% (mirror of convolution_correlation.py).
% Circular conv of length N equals linear conv when N >= Lx + Lh - 1.
clear; close all;
figdir = fullfile(fileparts(mfilename('fullpath')), 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

rng(2);
x = randn(1, 40); h = randn(1, 12);

y_dir = zeros(1, numel(x) + numel(h) - 1);
for k = 1:numel(x)                           % each sample adds a scaled copy of h
    y_dir(k:k+numel(h)-1) = y_dir(k:k+numel(h)-1) + x(k)*h;
end
e_lin = max(abs(y_dir - conv(x, h)));

Ns = 40;
yc_fft = ifft(fft(x, Ns) .* fft(h, Ns));
yc_tb = cconv(x, h, Ns);                     % Signal Processing Toolbox
e_circ = max(abs(yc_fft - yc_tb));
Nok = numel(x) + numel(h) - 1;
e_pad = max(abs(ifft(fft(x, Nok) .* fft(h, Nok)) - conv(x, h)));

y = randn(1, 25) + 1j*randn(1, 25);
r_conv = conv(x, conj(fliplr(y)));
r_ref = xcorr(x, y);                         % lags -(Ly-1)..(Lx-1) after trimming
r_ref = r_ref(end-numel(r_conv)+1:end);
e_corr = max(abs(r_conv - r_ref));

xl = randn(1, 10000); hl = randn(1, 101); L = 512;
Nfft = 2^nextpow2(L + numel(hl) - 1);
Hf = fft(hl, Nfft);
yo = zeros(1, numel(xl) + numel(hl) - 1);
for s = 1:L:numel(xl)
    blk = xl(s:min(s+L-1, numel(xl)));
    yb = ifft(fft(blk, Nfft) .* Hf);
    yb = yb(1:numel(blk)+numel(hl)-1);
    yo(s:s+numel(yb)-1) = yo(s:s+numel(yb)-1) + yb;
end
e_ola = max(abs(yo - conv(xl, hl)));

figure('Visible', 'off');
plot(conv(x, h), 'o-'); hold on; plot(real(yc_fft), 's--');
legend('linear (length 51)', 'circular N = 40 (wrapped)'); title('Linear vs circular convolution');
saveas(gcf, fullfile(figdir, 'convolution_matlab.png'));

errs = [e_lin e_circ e_pad e_corr e_ola];
names = {'direct vs conv', 'circular FFT vs cconv', 'padded circular vs linear', ...
         'correlation via reversed conjugate vs xcorr', 'overlap-add vs conv'};
for i = 1:numel(errs)
    fprintf('%s: max error %.2e  %s\n', names{i}, errs(i), passfail(errs(i) < 1e-9));
end

function s = passfail(ok)
if ok, s = 'PASS'; else, s = 'FAIL'; end
end
