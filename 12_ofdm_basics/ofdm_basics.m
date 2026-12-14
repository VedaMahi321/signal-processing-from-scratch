% QPSK OFDM with cyclic prefix, AWGN and a static 6-tap channel
% (mirror of ofdm_basics.py). Unitary DFTs, Es = 1, Eb = 1/2.
% BER_AWGN = Q(sqrt(2 Eb/N0)); multipath with ZF: mean_k Q(sqrt(2|H_k|^2 Eb/N0)).
clear; close all;
figdir = fullfile(fileparts(mfilename('fullpath')), 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

N = 64; Ncp = 16; n_sym = 30000; rng(7);
h = [0.8 0 0.5-0.2j 0 0 0.25j]; h = h / norm(h);
H = fft(h, N).';                              % column, one value per subcarrier
Qf = @(x) 0.5*erfc(x/sqrt(2));

ebn0 = 0:2:8;
ber = zeros(2, numel(ebn0));
for ch = 0:1
    for i = 1:numel(ebn0)
        bits = randi([0 1], N, n_sym, 2);
        X = ((1 - 2*bits(:,:,1)) + 1j*(1 - 2*bits(:,:,2))) / sqrt(2);
        x = ifft(X) * sqrt(N);                % unitary IDFT, one symbol per column
        tx = [x(end-Ncp+1:end, :); x];
        if ch
            rxs = filter(h, 1, tx(:));        % serial stream through the channel
            rx = reshape(rxs, size(tx));
        else
            rx = tx;
        end
        N0 = 1 / (2*10^(ebn0(i)/10));
        rx = rx + sqrt(N0/2)*(randn(size(rx)) + 1j*randn(size(rx)));
        Y = fft(rx(Ncp+1:end, :)) / sqrt(N);
        if ch, Y = Y ./ H; end                % one-tap zero forcing
        bh = cat(3, real(Y) < 0, imag(Y) < 0);
        ber(ch+1, i) = mean(bh(:) ~= bits(:));
    end
end
th_awgn = Qf(sqrt(2*10.^(ebn0/10)));
th_mp = arrayfun(@(e) mean(Qf(sqrt(2*abs(H).^2*10^(e/10)))), ebn0);

figure('Visible', 'off');
semilogy(ebn0, th_awgn, '-', ebn0, ber(1,:), 'o', ebn0, th_mp, '--', ebn0, ber(2,:), 's'); grid on;
xlabel('Eb/N0 (dB)'); ylabel('BER'); legend('theory AWGN', 'sim AWGN', 'theory multipath ZF', 'sim multipath ZF');
saveas(gcf, fullfile(figdir, 'ofdm_ber_matlab.png'));

nbits = n_sym*N*2;
for i = 1:numel(ebn0)
    good = abs(ber(1,i) - th_awgn(i)) < 4*sqrt(th_awgn(i)/nbits) && abs(ber(2,i) - th_mp(i)) < 4*sqrt(th_mp(i)/nbits);
    fprintf('Eb/N0 %d dB: AWGN %.3e (theory %.3e) | multipath %.3e (theory %.3e)  %s\n', ...
            ebn0(i), ber(1,i), th_awgn(i), ber(2,i), th_mp(i), passfail(good));
end

function s = passfail(ok)
if ok, s = 'PASS'; else, s = 'FAIL'; end
end
