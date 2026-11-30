%% MO PHONG DINH VI 2D LORA TRONG MOI TRUONG HON HOP LOS/NLOS
% Kien truc 4 buoc: (1) Thu thap RSSI/SNR & Hieu chuan cheo -> (2) ESP + Adaptive KF + p_LOS
%                   -> (3) Mo hinh khoang cach thich nghi -> (4) Linearized WLS + WLS-GN
% Tuong thich: Base MATLAB (khong yeu cau Toolbox bo sung), R2018a tro len
%
% GHI CHU PHIEN BAN SUA LOI:
%  - Bo sung phan than ham runLocalizationPipeline (buoc 2-4) va cac ham phu tro
%    adaptiveKalman1D, getPercentile, linearTrilateration, gaussNewtonWLS, errStats
%    (ban goc bi cat cut giua ham -> loi cu phap / "Undefined function").
%  - Thay @(e) deal(...) bang ham errStats (an toan hon, de doc hon).
%  - Thay yline() bang plot() thuan de khong phu thuoc R2018b.
%  - Dung bsxfun thay cho phep broadcasting ngam de tuong thich nguoc.
%  - Tuyen tinh hoa bang phuong phap tru tram tham chieu (LS thong thuong / WLS co hiep phuong sai day du).
%  - Them bang in tham so thiet lap mo phong va bang so sanh khoang cach tung tram.

clear; clc; close all;
rng(42); % Co dinh seed de dam bao tinh lap lai khoa hoc (reproducibility)

%% 1. THIET LAP THAM SO HE THONG VA KENH TRUYEN VAT LY
areaSize = 100; % Khong gian 100m x 100m
anchors = [  0,   0; ... % A1
           100,   0; ... % A2
           100, 100; ... % A3
             0, 100];    % A4
M = size(anchors, 1);

% Tham so mo hinh suy hao Log-distance (tham so thuc cua moi truong)
d0         = 1.0;     % Khoang cach tham chieu (m)
P_d0       = -38.0;   % Cong suat thu tai d0 (dBm)
n_true_LOS = 2.35;    % He so suy hao moi truong nen (LOS)
delta_n    = 0.45;    % Do tang he so suy hao khi bi che khuat NLOS
b_NLOS     = 10.5;    % Suy hao xuyen tuong/vat can NLOS (dB)

% Tham so nhieu lop vat ly LoRa
noiseFloor = -117.0;  % Nen nhieu nhiet thu (dBm, tuong ung BW=125kHz, NF~6dB)
sigma_LOS  = 1.6;     % Do lech chuan bong ram (shadowing) kenh LOS (dB)
sigma_NLOS = 4.5;     % Do lech chuan bong ram kenh NLOS (dB)

K_packets  = 40;      % So goi tin thu thap tai moi vi tri de loc va danh gia kenh
N_MC       = 300;     % So lan chay Monte Carlo danh gia thong ke

%% 1b. IN BANG THAM SO THIET LAP VA KIEM TRA NGAN SACH DUONG TRUYEN
n_NLOS       = n_true_LOS + delta_n;
d_max        = norm([areaSize, areaSize]);                 % duong cheo khu vuc
noise_theory = -174 + 10*log10(125e3) + 6;                 % kTB + NF (dBm)
P_LOS_max    = P_d0 - 10*n_true_LOS*log10(d_max/d0);
P_NLOS_max   = P_d0 - 10*n_NLOS*log10(d_max/d0) - b_NLOS;

fprintf('=================== THAM SO THIET LAP MO PHONG ===================\n');
fprintf('Khu vuc            : %d m x %d m, %d tram neo tai 4 goc\n', areaSize, areaSize, M);
fprintf('Mo hinh kenh       : Log-distance, d0 = %.1f m, P(d0) = %.1f dBm\n', d0, P_d0);
fprintf('He so suy hao      : n_LOS = %.2f | n_NLOS = n_LOS + dn = %.2f\n', n_true_LOS, n_NLOS);
fprintf('Suy hao NLOS them  : b_NLOS = %.1f dB\n', b_NLOS);
fprintf('Bong ram (lognorm) : sigma_LOS = %.1f dB | sigma_NLOS = %.1f dB\n', sigma_LOS, sigma_NLOS);
fprintf('Nen nhieu          : %.1f dBm (ly thuyet kTB+NF = %.1f dBm)\n', noiseFloor, noise_theory);
fprintf('Do phan giai do    : RSSI 1 dB, SNR 0.25 dB\n');
fprintf('So goi tin / vi tri: K = %d | Monte Carlo: N_MC = %d | seed = 42\n', K_packets, N_MC);
fprintf('Vi tri muc tieu MC : phan bo deu trong [10, 90] x [10, 90] m\n');
fprintf('Kich ban NLOS (MC) : 80%% -> 1 tram NLOS ; 20%% -> 2 tram NLOS (ngau nhien)\n');
fprintf('Bo uoc luong      : KF random-walk Q = 0.001 dB^2, alpha = 0.95; R_mid = sigma_LOS*sigma_NLOS\n');
fprintf('                     bat dinh mo hinh NLOS = 10%% b_NLOS; GN toi da 30 vong, tol = 1e-4 m\n');
fprintf('Ngan sach duong truyen tai d_max = %.1f m:\n', d_max);
fprintf('   LOS : Pr = %.1f dBm, SNR = %.1f dB\n', P_LOS_max,  P_LOS_max  - noiseFloor);
fprintf('   NLOS: Pr = %.1f dBm, SNR = %.1f dB\n', P_NLOS_max, P_NLOS_max - noiseFloor);
fprintf('==================================================================\n\n');

%% 2. HIEU CHUAN DONG HE SO SUY HAO NEN TU DO KIEM CHEO GIUA CAC TRAM NEO
% Gia su cac tram neo do kiem cheo lan nhau (M*(M-1) lien ket)
d_inter = [];
P_inter = [];
for i = 1:M
    for j = 1:M
        if i ~= j
            dij = norm(anchors(i,:) - anchors(j,:));
            % Gia lap do kiem cheo trung binh 10 goi (moi truong LOS co nhieu)
            P_meas = mean(P_d0 - 10*n_true_LOS*log10(dij/d0) + sigma_LOS*randn(10,1));
            d_inter(end+1,1) = dij; %#ok<SAGROW>
            P_inter(end+1,1) = P_meas; %#ok<SAGROW>
        end
    end
end
% Uoc luong n_cal bang hoi quy tuyen tinh: (P_d0 - P) = 10 * n * log10(d/d0)
X_reg = 10 * log10(d_inter / d0);
Y_reg = P_d0 - P_inter;
n_cal = (X_reg' * Y_reg) / (X_reg' * X_reg);

fprintf('He so suy hao LOS thuc: %.3f | He so hieu chuan cheo n_cal: %.3f\n', ...
    n_true_LOS, n_cal);

%% 3. KICH BAN CHI TIET 1 VI TRI (MINH HOA BO LOC KALMAN VA HINH HOC 2D)
target_demo = [36, 68];
nlos_flags_demo = [0, 0, 1, 0]; % Tram A3 bi che khuat NLOS

[res_demo, debug_demo] = runLocalizationPipeline(target_demo, anchors, nlos_flags_demo, ...
    d0, P_d0, n_true_LOS, n_cal, delta_n, b_NLOS, noiseFloor, sigma_LOS, sigma_NLOS, K_packets);

fprintf('\n--- KET QUA KICH BAN DON (Target thuc: [%.2f, %.2f] m) ---\n', target_demo(1), target_demo(2));
fprintf('1. Standard LS (Khong thich nghi) : [%.2f, %.2f] m | Sai so: %.2f m\n', ...
    res_demo.pos_LS(1), res_demo.pos_LS(2), res_demo.err_LS);
fprintf('2. Adaptive Linearized WLS        : [%.2f, %.2f] m | Sai so: %.2f m\n', ...
    res_demo.pos_WLS(1), res_demo.pos_WLS(2), res_demo.err_WLS);
fprintf('3. Adaptive WLS + Gauss-Newton    : [%.2f, %.2f] m | Sai so: %.2f m\n', ...
    res_demo.pos_WLSGN(1), res_demo.pos_WLSGN(2), res_demo.err_WLSGN);

fprintf('\nChi tiet khoang cach tung tram (kich ban don):\n');
fprintf('%-6s %-6s %-8s %-12s %-12s %-12s\n', 'Tram', 'NLOS?', 'p_LOS', 'd_that (m)', 'd_naive (m)', 'd_adapt (m)');
for i = 1:M
    fprintf('A%-5d %-6d %-8.2f %-12.2f %-12.2f %-12.2f\n', i, nlos_flags_demo(i), ...
        debug_demo.p_LOS(i), debug_demo.d_true(i), debug_demo.d_naive(i), debug_demo.d_adapt(i));
end

%% 4. DANH GIA MONTE CARLO TREN N_MC VI TRI NGAU NHIEN (HON HOP LOS/NLOS)
err_LS_all    = zeros(N_MC, 1);
err_WLS_all   = zeros(N_MC, 1);
err_WLSGN_all = zeros(N_MC, 1);

for mc = 1:N_MC
    % Sinh vi tri muc tieu ngau nhien trong vung [10, 90] x [10, 90]
    p_true = 10 + (areaSize - 20) * rand(1, 2);

    % Ngau nhien 1 tram neo bi NLOS (hoac 20% xac suat co 2 tram bi NLOS)
    nlos_flags = zeros(1, M);
    if rand < 0.8
        nlos_flags(randi(M)) = 1;
    else
        idx_pair = randperm(M, 2);
        nlos_flags(idx_pair) = 1;
    end

    [res_mc, ~] = runLocalizationPipeline(p_true, anchors, nlos_flags, ...
        d0, P_d0, n_true_LOS, n_cal, delta_n, b_NLOS, noiseFloor, sigma_LOS, sigma_NLOS, K_packets);

    err_LS_all(mc)    = res_mc.err_LS;
    err_WLS_all(mc)   = res_mc.err_WLS;
    err_WLSGN_all(mc) = res_mc.err_WLSGN;
end

% Tinh cac chi so thong ke (RMSE, Mean, P90) khong dung Statistics Toolbox
[rmse_LS,  mean_LS,  p90_LS ] = errStats(err_LS_all);
[rmse_WLS, mean_WLS, p90_WLS] = errStats(err_WLS_all);
[rmse_GN,  mean_GN,  p90_GN ] = errStats(err_WLSGN_all);

fprintf('\n================ TONG HOP MONTE CARLO (%d LAN CHAY) ================\n', N_MC);
fprintf('%-32s | %-8s | %-8s | %-8s\n', 'Phuong phap', 'RMSE (m)', 'Mean (m)', 'P90 (m)');
fprintf('--------------------------------------------------------------------\n');
fprintf('%-32s | %8.2f | %8.2f | %8.2f\n', 'Standard LS (Baseline)', rmse_LS, mean_LS, p90_LS);
fprintf('%-32s | %8.2f | %8.2f | %8.2f\n', 'Adaptive Linearized WLS', rmse_WLS, mean_WLS, p90_WLS);
fprintf('%-32s | %8.2f | %8.2f | %8.2f\n', 'Proposed Adaptive + WLS-GN', rmse_GN, mean_GN, p90_GN);
fprintf('====================================================================\n');

%% 5. TRUC QUAN HOA KET QUA KHOA HOC
% Hinh 1: Ban do dinh vi 2D & Dien bien bo loc Kalman 1D tren nhanh NLOS (A3)
figure('Color', 'w', 'Position', [80, 100, 1120, 460]);

subplot(1, 2, 1); hold on; grid on; box on; axis equal;
xlim([-10, 110]); ylim([-10, 110]);
plot(anchors(~nlos_flags_demo, 1), anchors(~nlos_flags_demo, 2), 'bs', ...
    'MarkerSize', 10, 'MarkerFaceColor', [0.2 0.5 0.9], 'DisplayName', 'Tram neo (LOS)');
plot(anchors(logical(nlos_flags_demo), 1), anchors(logical(nlos_flags_demo), 2), 'rs', ...
    'MarkerSize', 10, 'MarkerFaceColor', [0.9 0.2 0.2], 'DisplayName', 'Tram neo (NLOS)');
plot(target_demo(1), target_demo(2), 'kp', 'MarkerSize', 14, ...
    'MarkerFaceColor', 'y', 'DisplayName', 'Vi tri thuc');
plot(res_demo.pos_LS(1), res_demo.pos_LS(2), 'mx', 'MarkerSize', 11, ...
    'LineWidth', 2, 'DisplayName', 'Standard LS');
plot(res_demo.pos_WLSGN(1), res_demo.pos_WLSGN(2), 'gd', 'MarkerSize', 10, ...
    'MarkerFaceColor', [0.1 0.7 0.2], 'DisplayName', 'De xuat (Adaptive WLS-GN)');
for i = 1:M
    text(anchors(i,1)+2, anchors(i,2)+3, sprintf('A%d (p_{LOS}=%.2f)', i, debug_demo.p_LOS(i)), ...
        'FontSize', 9, 'FontWeight', 'bold');
end
xlabel('Toa do X (m)'); ylabel('Toa do Y (m)');
title('Ket qua dinh vi 2D trong moi truong hon hop LOS/NLOS');
legend('Location', 'southoutside', 'NumColumns', 2);

subplot(1, 2, 2); hold on; grid on; box on;
t_idx = 1:K_packets;
plot(t_idx, debug_demo.ESP_raw(3, :), 'r--o', 'MarkerSize', 4, 'DisplayName', 'ESP tho (A3 - NLOS)');
plot(t_idx, debug_demo.ESP_kf(3, :), 'b-', 'LineWidth', 2, 'DisplayName', 'ESP sau Adaptive 1D-KF');
plot([1, K_packets], debug_demo.P_true_rx(3) * [1, 1], 'k:', 'LineWidth', 1.5, ...
    'DisplayName', 'Cong suat trung binh ly thuyet');
xlabel('Chi so goi tin k'); ylabel('Cong suat hieu dung ESP (dBm)');
title('Hieu qua lam muot cua bo loc Kalman 1D tu hieu chinh (Nhanh NLOS)');
legend('Location', 'best');

% Hinh 2: Ham phan phoi tich luy sai so (Empirical CDF) tu Monte Carlo
figure('Color', 'w', 'Position', [180, 140, 680, 440]); hold on; grid on; box on;
cdf_y = (1:N_MC) / N_MC;
plot(sort(err_LS_all), cdf_y, 'r--', 'LineWidth', 1.8, 'DisplayName', sprintf('Standard LS (RMSE=%.2fm)', rmse_LS));
plot(sort(err_WLS_all), cdf_y, 'b-.', 'LineWidth', 1.8, 'DisplayName', sprintf('Adaptive Linear WLS (RMSE=%.2fm)', rmse_WLS));
plot(sort(err_WLSGN_all), cdf_y, 'g-', 'LineWidth', 2.2, 'DisplayName', sprintf('Proposed Adaptive WLS-GN (RMSE=%.2fm)', rmse_GN));
xlabel('Sai so dinh vi 2D (m)'); ylabel('Xac suat tich luy (CDF)');
title(sprintf('So sanh CDF sai so dinh vi qua %d kich ban Monte Carlo', N_MC));
xlim([0, max(3 * max(p90_WLS, p90_GN), 25)]); ylim([0, 1]); % cat truc de thay ro cac phuong phap de xuat
legend('Location', 'southeast');

%% ======================== CAC HAM CHUC NANG ============================

function [res, dbg] = runLocalizationPipeline(p_true, anchors, nlos_flags, ...
    d0, P_d0, n_true_LOS, n_cal, delta_n, b_NLOS, noiseFloor, sigma_LOS, sigma_NLOS, K)

    M = size(anchors, 1);
    ESP_raw   = zeros(M, K);
    ESP_kf    = zeros(M, K);
    SNR_meas  = zeros(M, K);
    P_true_rx = zeros(M, 1);

    P_smooth  = zeros(M, 1);
    P_post    = zeros(M, 1);
    var_est   = zeros(M, 1);
    p_LOS     = zeros(M, 1);
    d_true    = zeros(M, 1);
    d_adapt   = zeros(M, 1);
    d_naive   = zeros(M, 1);
    var_d     = zeros(M, 1);

    g_dB        = log(10) / 10;           % he so doi dB -> neper cho phep lay dao ham
    sigma_b_mod = 0.10 * b_NLOS;          % bat dinh mo hinh suy hao NLOS: 10% cua b_NLOS (dB)
    R_mid       = sigma_LOS * sigma_NLOS; % nguong phuong sai (trung binh hinh hoc, mien log)

    % --- BUOC 1 & 2: SINH DU LIEU VAT LY (RSSI, SNR), ESP, ADAPTIVE 1D-KF VA p_LOS ---
    for i = 1:M
        d_true(i) = norm(p_true - anchors(i, :));
        if nlos_flags(i) == 1
            n_eff = n_true_LOS + delta_n;
            bias  = b_NLOS;
            sig   = sigma_NLOS;
        else
            n_eff = n_true_LOS;
            bias  = 0.0;
            sig   = sigma_LOS;
        end

        % Cong suat tin hieu thuc tai dau thu (truoc khi cong nhieu)
        P_mean = P_d0 - 10 * n_eff * log10(max(d_true(i), d0) / d0) - bias;
        P_true_rx(i) = P_mean;

        % Sinh chuoi K goi tin: cong suat thuc + nhieu bong ram
        S_k = P_mean + sig * randn(1, K);
        % Tinh SNR va RSSI do dac (bao gom luong tu hoa 1 dB dac trung cua LoRa)
        snr_true_k = S_k - noiseFloor;
        SNR_meas(i, :) = round(snr_true_k * 4) / 4; % Do phan giai SNR ~ 0.25 dB

        % RSSI tong cong suat (S + N) theo dac tinh Semtech
        RSSI_k = round(S_k + 10*log10(1 + 10.^(-snr_true_k/10)));

        % Khoi phuc cong suat hieu dung ESP
        ESP_raw(i, :) = RSSI_k + SNR_meas(i, :) - 10*log10(1 + 10.^(SNR_meas(i, :)/10));

        % Bo loc Kalman 1D tu hieu chinh phuong sai nhieu do R
        [kf_out, R_hat, P_end] = adaptiveKalman1D(ESP_raw(i, :));
        ESP_kf(i, :) = kf_out;
        P_smooth(i)  = kf_out(end);
        P_post(i)    = P_end;
        var_est(i)   = R_hat;

        % Uoc luong xac suat p_LOS dua tren phuong sai uoc luong & chat luong SNR
        % (Kenh NLOS co do lech chuan bong ram lon hon -> R_hat lon hon).
        % Quy tac logistic trong mien log-phuong sai, tam tai R_mid:
        p_var = 1 / (1 + exp(3 * (log(R_hat) - log(R_mid))));
        % Khi SNR thap, phuong sai do duoc kem tin cay -> keo p_LOS ve tien nghiem 0.5
        snr_mean = mean(SNR_meas(i, :));
        w_snr    = 1 / (1 + exp(-(snr_mean - 3) / 1.5));
        p_LOS(i) = w_snr * p_var + (1 - w_snr) * 0.5;
        p_LOS(i) = min(max(p_LOS(i), 0.02), 0.98);  % tranh suy bien (p = 0 hoac 1)
    end

    % --- BUOC 3: MO HINH KHOANG CACH THICH NGHI ---
    for i = 1:M
        % (a) Mo hinh "ngay tho": coi moi lien ket la LOS voi n_cal (co so so sanh)
        d_naive(i) = d0 * 10^((P_d0 - P_smooth(i)) / (10 * n_cal));

        % (b) Mo hinh thich nghi: noi suy tham so kenh theo p_LOS
        n_ad    = n_cal + (1 - p_LOS(i)) * delta_n;
        bias_ad = (1 - p_LOS(i)) * b_NLOS;
        d_adapt(i) = d0 * 10^((P_d0 - bias_ad - P_smooth(i)) / (10 * n_ad));

        % (c) Phuong sai khoang cach theo phuong phap delta:
        %     var(d) = (dd/dP)^2 * var(P),  dd/dP = d * ln10 / (10 * n)
        %     var(P) = phuong sai hau nghiem cua KF + bat dinh mo hinh NLOS
        var_P   = P_post(i) + (1 - p_LOS(i)) * sigma_b_mod^2;
        var_d(i) = (d_adapt(i) * g_dB / n_ad)^2 * var_P;
        var_d(i) = max(var_d(i), 1e-2);
    end

    % --- BUOC 4: DINH VI (LS, LINEARIZED WLS, WLS-GAUSS-NEWTON) ---
    % (1) Standard LS: khoang cach ngay tho, khong trong so, tram tham chieu = tram manh nhat
    [~, ref_LS] = min(d_naive);
    pos_LS = linearTrilateration(anchors, d_naive, [], ref_LS);

    % (2) Adaptive Linearized WLS: khoang cach thich nghi, trong so nghich dao phuong sai
    %     Phuong sai cua d^2 xap xi (2d)^2 * var(d); tram tham chieu = tram tin cay nhat
    u_lin       = 4 * d_adapt.^2 .* var_d;
    [~, ref_W]  = min(u_lin);
    pos_WLS     = linearTrilateration(anchors, d_adapt, u_lin, ref_W);

    % (3) WLS-GN: tinh chinh phi tuyen bat dau tu nghiem tuyen tinh (2)
    w_gn      = 1 ./ var_d;
    pos_WLSGN = gaussNewtonWLS(pos_WLS, anchors, d_adapt, w_gn, 30, 1e-4);

    res.pos_LS    = pos_LS;
    res.pos_WLS   = pos_WLS;
    res.pos_WLSGN = pos_WLSGN;
    res.err_LS    = norm(pos_LS    - p_true);
    res.err_WLS   = norm(pos_WLS   - p_true);
    res.err_WLSGN = norm(pos_WLSGN - p_true);

    dbg.ESP_raw   = ESP_raw;
    dbg.ESP_kf    = ESP_kf;
    dbg.SNR_meas  = SNR_meas;
    dbg.P_true_rx = P_true_rx;
    dbg.p_LOS     = p_LOS;
    dbg.d_true    = d_true;
    dbg.d_naive   = d_naive;
    dbg.d_adapt   = d_adapt;
    dbg.var_d     = var_d;
    dbg.var_est   = var_est;
end

function [x_out, R_hat, P_end] = adaptiveKalman1D(z)
% Bo loc Kalman 1D (mo hinh random-walk) voi phuong sai nhieu do R tu hieu chinh
% theo thong ke day moi (innovation-based, dang Sage-Husa co he so quen alpha).
%   x_k = x_{k-1} + w_k,  w ~ N(0, Q)        (cong suat trung binh gan nhu khong doi)
%   z_k = x_k + v_k,      v ~ N(0, R_k)      (bong ram + luong tu hoa)
    z = z(:).';
    K = numel(z);
    x_out = zeros(1, K);

    Q     = 0.001;  % phuong sai nhieu qua trinh (dB^2): muc tieu dung yen trong K goi
    alpha = 0.95;   % he so quen cho cap nhat R
    R_min = 0.25;   % can duoi cua R (dB^2), tranh suy bien so hoc

    % Khoi tao R bang uoc luong sai phan bac nhat: var(diff(z))/2 ~ sigma^2
    if K > 2
        R = max(var(diff(z)) / 2, R_min);
    else
        R = 4.0;
    end
    x = z(1);
    P = R;
    x_out(1) = x;

    for k = 2:K
        % Du bao
        x_pred = x;
        P_pred = P + Q;
        % Doi moi (innovation)
        nu = z(k) - x_pred;
        % Thich nghi R: E[nu^2] = P_pred + R  ->  R ~ nu^2 - P_pred
        R = alpha * R + (1 - alpha) * max(nu^2 - P_pred, R_min);
        % Cap nhat
        S = P_pred + R;
        G = P_pred / S;
        x = x_pred + G * nu;
        P = (1 - G) * P_pred;
        x_out(k) = x;
    end
    R_hat = R;
    P_end = P;
end

function p = linearTrilateration(anchors, d, u, ref)
% Tam vi 2D tuyen tinh hoa bang phuong phap tru tram tham chieu (reference anchor).
%   d_i^2 = ||p||^2 - 2 a_i'p + ||a_i||^2  ;  tru phuong trinh cua tram ref:
%   2 (a_i - a_ref)' p = ||a_i||^2 - ||a_ref||^2 - d_i^2 + d_ref^2,   i ~= ref
% Dang A p = b, A in R^{(M-1) x 2}.
%   u = []  : binh phuong toi thieu thong thuong (LS):  p = A \ b
%   u != [] : u_i = var(d_i^2) ~ 4 d_i^2 var(d_i); do cac phuong trinh sau khi tru cung
%             chua nhieu cua tram ref nen hiep phuong sai la
%             C = diag(u_i) + u_ref * 1*1'  ->  p = (A' C^-1 A)^-1 A' C^-1 b  (WLS/GLS)
    M   = size(anchors, 1);
    d   = d(:);
    idx = setdiff(1:M, ref);
    A   = 2 * bsxfun(@minus, anchors(idx, :), anchors(ref, :));
    b   = sum(anchors(idx, :).^2, 2) - sum(anchors(ref, :).^2) - d(idx).^2 + d(ref)^2;
    if isempty(u)
        x = A \ b;
    else
        u = u(:);
        C = diag(u(idx)) + u(ref) * ones(M - 1);
        x = (A' * (C \ A)) \ (A' * (C \ b));
    end
    p = x(:).';
end

function p = gaussNewtonWLS(p0, anchors, d, w, maxIter, tol)
% Cuc tieu hoa J(p) = sum_i w_i * (d_i - ||p - a_i||)^2 bang Gauss-Newton co lui buoc.
    p    = p0(:).';
    cost = wlsCost(p, anchors, d, w);

    for it = 1:maxIter %#ok<NASGU>
        diffv = bsxfun(@minus, p, anchors);              % M x 2
        r_i   = max(sqrt(sum(diffv.^2, 2)), 1e-6);       % khoang cach mo hinh
        H     = bsxfun(@rdivide, diffv, r_i);            % Jacobian cua ||p - a_i||
        res_v = d(:) - r_i;                              % phan du
        Hw    = bsxfun(@times, H, w(:));
        step  = ((H' * Hw) + 1e-9 * eye(2)) \ (Hw' * res_v);

        % Lui buoc (backtracking) de dam bao ham muc tieu khong tang
        alpha    = 1;
        accepted = false;
        while alpha >= 1e-3
            p_new = p + alpha * step.';
            c_new = wlsCost(p_new, anchors, d, w);
            if c_new <= cost
                accepted = true;
                break;
            end
            alpha = alpha / 2;
        end
        if ~accepted
            break;
        end
        p    = p_new;
        cost = c_new;
        if norm(alpha * step) < tol
            break;
        end
    end
end

function c = wlsCost(p, anchors, d, w)
    r = d(:) - sqrt(sum(bsxfun(@minus, p, anchors).^2, 2));
    c = sum(w(:) .* r.^2);
end

function [rmse, m, p90] = errStats(e)
    rmse = sqrt(mean(e.^2));
    m    = mean(e);
    p90  = getPercentile(e, 90);
end

function p = getPercentile(x, pct)
% Phan vi bang noi suy tuyen tinh (khong can Statistics Toolbox)
    x = sort(x(:));
    n = numel(x);
    if n == 0
        p = NaN;
        return;
    end
    pos = 1 + (n - 1) * pct / 100;
    lo  = floor(pos);
    hi  = ceil(pos);
    p   = x(lo) + (pos - lo) * (x(hi) - x(lo));
end