% Decimation by D: direct vs polyphase (mirror of multirate_polyphase.py).
% h_p[k] = h[kD+p], x_p[m] = x[mD-p], y = sum_p h_p * x_p
clear; close all;
figdir = fullfile(fileparts(mfilename('fullpath')), 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end
fs = 48000; D = 4;
h = fir1(96, 0.8/D, kaiser(97, 8))';
n = (0:8191)';
x = cos(2*pi*2000*n/fs) + cos(2*pi*9000*n/fs);
yc = conv(x, h); yd = yc(1:D:numel(x));
L = ceil(numel(h)/D)*D; hp = [h; zeros(L-numel(h),1)];
Nout = ceil(numel(x)/D); yp = zeros(Nout,1);
for p = 0:D-1
    xs = [zeros(p,1); x]; xs = xs(1:numel(x)); xp = xs(1:D:end);
    c = conv(xp, hp(p+1:D:end)); yp = yp + c(1:Nout);
end
yn = x(1:D:end);
fs2 = fs/D; w = hann(numel(yd), 'periodic');
lev = @(y,f) 20*log10(max(abs(fftsel(y.*w, fs2, f))));
supp = lev(yd,2000) - lev(yd,3000); suppn = lev(yn,2000) - lev(yn,3000);
figure('Visible','off');
Y1 = abs(fft(yn.*w)); Y2 = abs(fft(yd.*w)); k = 1:floor(numel(yd)/2);
fr = (k-1)*fs2/numel(yd)/1e3;
plot(fr, 20*log10(Y1(k)/max(Y1)+1e-12)); hold on;
plot(fr, 20*log10(Y2(k)/max(Y2)+1e-12)); ylim([-140 5]); grid on;
legend('downsample only','filter + downsample'); xlabel('kHz at new rate'); ylabel('dB');
exportgraphics(gcf, fullfile(figdir,'decimation_matlab.png'));
ok = [max(abs(yd-yp)) < 1e-12, supp > 70, abs(suppn) < 3];
names = {'polyphase equals direct', sprintf('folded tone suppressed %.1f dB',supp), ...
         sprintf('unfiltered: folded tone present (%.1f dB)',suppn)};
for i = 1:3, fprintf('%s %s\n', passfail(ok(i)), names{i}); end
if ~all(ok), error('checks failed'); end
function v = fftsel(y, fs, f)
Y = fft(y); fr = (0:numel(y)-1)*fs/numel(y); [~,k] = min(abs(fr-f));
v = Y(max(1,k-2):k+2);
end
function s = passfail(ok)
if ok, s = 'PASS'; else, s = 'FAIL'; end
end
