%% MO PHONG DINH VI 2D LORA TRONG MOI TRUONG HON HOP LOS/NLOS
% Kien truc 4 buoc:
%   Buoc 1: Mo hinh kenh vat ly LoRa (RSSI, SNR, nen nhieu, NLOS dong)
%   Buoc 2: Khoi phuc ESP, Bo loc Kalman 1D tu hieu chinh (AKF), uoc luong p_LOS
%   Buoc 3: Hieu chuan cheo tram neo & Mo hinh khoang cach thich nghi
%   Buoc 4: Linearized WLS (khoi tao) & Gauss-Newton co trong so (WLS-GN)

clear; clc; close all;
rng(42); % Co dinh hat giong ngau nhien de dam bao tinh tai lap khoa hoc

%% 1. CAU HINH THAM SO HE THONG VA MOI TRUONG
area_size = 200; % Kich thuoc vung khao sat (m x m)
anchors = [  0,   0;
           200,   0;
           200, 200;
             0, 200]; % Toa do 4 tram neo A1, A2, A3, A4 (m)
N_a = size(anchors, 1);

% Tham so kenh truyen vat ly LoRa (Ground Truth)
d0            = 1.0;    % Khoang cach tham chieu (m)
P0            = -42.0;  % Cong suat thu tai d0 (dBm)
N_floor       = -117.0; % Nen nhieu nhiet (dBm, BW = 125 kHz, NF = 6 dB)
n_los_true    = 2.50;   % He so suy hao moi truong LOS thuc
n_nlos_true   = 3.20;   % He so suy hao moi truong NLOS thuc
b_nlos_true   = 12.0;   % Suy hao cong them do vat can NLOS (dB)
sigma_los     = 2.0;    % Do lech chuan bong che LOS (dB)
sigma_nlos    = 5.5;    % Do lech chuan bong che NLOS (dB)

% Tham so tien nghiem cho mo hinh uoc luong (gia su co sai lech nho so voi thuc te)
n_fixed_base  = 2.60;   % He so suy hao co dinh cho phuong phap Baseline
n_nlos_prior  = 3.15;   % Tham so NLOS tien nghiem trong mo hinh thich nghi
b_nlos_prior  = 11.5;   % Do lech vat can tien nghiem (dB)

% Tao quy dao di chuyen cua nut muc tieu trong bao loi
K = 150; % So buoc thoi gian thu mau
t = linspace(0, 2*pi, K)';
target_true = [100 + 55*cos(t), 100 + 45*sin(2*t)/1.2];

% Kich ban che khuat NLOS thay doi theo thoi gian (moi thoi diem co 1 nhanh NLOS)
nlos_mask = false(K, N_a);
nlos_mask(1:50, 3)    = true; % Giai doan 1: Tram A3 bi che khuat NLOS
nlos_mask(51:100, 2)  = true; % Giai doan 2: Tram A2 bi che khuat NLOS
nlos_mask(101:150, 4) = true; % Giai doan 3: Tram A4 bi che khuat NLOS

%% 2. HIEU CHUAN DONG HE SO SUY HAO NEN QUA DO KIEM CHEO GIUA CAC TRAM NEO
M_cal = 20; % So goi tin hieu chuan giua moi cap tram neo
num_sum = 0;
den_sum = 0;
for i = 1:N_a-1
    for j = i+1:N_a
        d_ij = norm(anchors(i,:) - anchors(j,:));
        % Mo phong do kiem cheo (cac tram neo dat cao, kenh LOS)
        P_ij_meas = P0 - 10*n_los_true*log10(d_ij/d0) + sigma_los*randn(M_cal, 1);
        P_ij_avg  = mean(P_ij_meas);
        log_term  = 10*log10(d_ij/d0);
        num_sum   = num_sum + (P0 - P_ij_avg) * log_term;
        den_sum   = den_sum + log_term^2;
    end
end
n_env_hat = num_sum / den_sum; % Uoc luong binh phuong toi thieu cho n_env

%% 3. KHOI TAO BIEN LUU TRU VA BO LOC KALMAN 1D TU HIEU CHINH (AKF)
win_len   = 8;  % Kich thuoc cua so truot tinh phuong sai
Q_kf      = 1.2; % Phuong sai nhieu qua trinh (phan anh su bien thien do dich chuyen)
R_min     = 1.5;
R_max     = 45.0;
alpha_R   = 0.75; % He so quen trong cap nhat nhieu do R_k

x_kf      = zeros(1, N_a);
P_kf      = 10 * ones(1, N_a);
R_kf      = 4.0 * ones(1, N_a);
esp_hist  = nan(win_len, N_a);
inn_hist  = nan(win_len, N_a);

% Mang luu ket qua
pos_base  = zeros(K, 2);
pos_prop  = zeros(K, 2);
p_los_log = zeros(K, N_a);

%% 4. VONG LAP MO PHONG THEO LUONG XU LY 4 BUOC
for k = 1:K
    d_true = sqrt(sum((anchors - target_true(k,:)).^2, 2))'; % 1 x N_a
    
    % --- BUOC 1: THU THAP DU LIEU LOP VAT LY (RSSI, SNR) ---
    P_rx_true = zeros(1, N_a);
    SNR_meas  = zeros(1, N_a);
    RSSI_meas = zeros(1, N_a);
    
    for i = 1:N_a
        if nlos_mask(k, i)
            P_rx_true(i) = P0 - 10*n_nlos_true*log10(d_true(i)/d0) ...
                           - b_nlos_true + sigma_nlos*randn();
        else
            P_rx_true(i) = P0 - 10*n_los_true*log10(d_true(i)/d0) ...
                           + sigma_los*randn();
        end
        % Tinh SNR va cong suat tong RSSI (bao gom nen nhieu nhiet)
        SNR_meas(i)  = (P_rx_true(i) - N_floor) + 0.5*randn();
        RSSI_meas(i) = 10*log10(10^(P_rx_true(i)/10) + 10^(N_floor/10)) + 0.5*randn();
    end
    
    % --- BUOC 2: TIEN XU LY & DANH GIA TRANG THAI KENH TRUYEN ---
    % 2.1. Khoi phuc cong suat tin hieu thu hieu dung (ESP)
    ESP_raw = RSSI_meas + SNR_meas - 10*log10(1 + 10.^(SNR_meas/10));
    
    % 2.2. Bo loc Kalman 1D tu hieu chinh & Uoc luong p_LOS
    ESP_filt = zeros(1, N_a);
    p_los    = zeros(1, N_a);
    
    for i = 1:N_a
        if k == 1
            x_kf(i) = ESP_raw(i);
            ESP_filt(i) = x_kf(i);
            esp_hist(:, i) = ESP_raw(i);
            inn_hist(:, i) = 0;
        else
            % Du bao (Predict)
            x_pred = x_kf(i);
            P_pred = P_kf(i) + Q_kf;
            
            % Sai lech du bao (Innovation)
            innov = ESP_raw(i) - x_pred;
            
            % Cap nhat cua so truot
            esp_hist(:, i) = [esp_hist(2:end, i); ESP_raw(i)];
            inn_hist(:, i) = [inn_hist(2:end, i); innov];
            
            % Cap nhat thich nghi phuong sai nhieu do R_k
            C_innov = var(inn_hist(:, i), 'omitnan');
            R_est   = max(C_innov - P_pred, R_min);
            R_kf(i) = min(max(alpha_R*R_kf(i) + (1 - alpha_R)*R_est, R_min), R_max);
            
            % Cap nhat trang thai (Update)
            K_gain   = P_pred / (P_pred + R_kf(i));
            x_kf(i)  = x_pred + K_gain * innov;
            P_kf(i)  = (1 - K_gain) * P_pred;
            ESP_filt(i) = x_kf(i);
        end
        
        % Uoc luong xac suat tam nhin thang p_LOS ket hop SNR va phuong sai truot
        var_esp = var(esp_hist(:, i), 'omitnan');
        p_snr   = 1 / (1 + exp(-0.45 * (SNR_meas(i) - 4.0))); % Ham sigmoid theo SNR
        p_var   = exp(-var_esp / 18.0);                       % Giam theo do bien dong
        p_los(i) = 0.65 * p_snr + 0.35 * p_var;
        p_los(i) = min(max(p_los(i), 0.01), 0.99);
    end
    p_los_log(k, :) = p_los;
    
    % --- BUOC 3: UOC LUONG KHOANG CACH THICH NGHI ---
    % Phuong phap de xuat: dieu chinh n_i va b_i theo p_LOS
    n_adapt = p_los * n_env_hat + (1 - p_los) * n_nlos_prior;
    b_adapt = (1 - p_los) * b_nlos_prior;
    d_prop  = d0 * 10.^((P0 - ESP_filt - b_adapt) ./ (10 * n_adapt));
    d_prop  = min(max(d_prop, 1.0), 400.0); % Gioi han vat ly hop ly
    
    % Phuong phap co so (Baseline): dung RSSI tho va n co dinh
    d_base  = d0 * 10.^((P0 - RSSI_meas) / (10 * n_fixed_base));
    d_base  = min(max(d_base, 1.0), 400.0);
    
    % --- BUOC 4: GIAO HOI TOA DO CO TRONG SO (WLS + WLS-GN) ---
    % Tinh trong so tin cay cho tung tram neo
    w_raw  = (p_los.^2) ./ (R_kf + (0.08 * d_prop).^2);
    w_prop = w_raw / sum(w_raw);
    
    % Giai bai toan dinh vi cho phuong phap de xuat
    p0_prop       = linearized_wls(anchors, d_prop, w_prop);
    pos_prop(k,:) = gauss_newton_wls(anchors, d_prop, w_prop, p0_prop);
    
    % Giai bai toan dinh vi cho phuong phap Baseline (trong so deu)
    w_equal       = ones(1, N_a) / N_a;
    p0_base       = linearized_wls(anchors, d_base, w_equal);
    pos_base(k,:) = gauss_newton_wls(anchors, d_base, w_equal, p0_base);
end

%% 5. DANH GIA DINH LUONG VA TRUC QUAN HOA KET QUA
err_base = sqrt(sum((pos_base - target_true).^2, 2));
err_prop = sqrt(sum((pos_prop - target_true).^2, 2));

rmse_base = sqrt(mean(err_base.^2));
rmse_prop = sqrt(mean(err_prop.^2));
mae_base  = mean(err_base);
mae_prop  = mean(err_prop);
p90_base  = prctile_basic(err_base, 90);
p90_prop  = prctile_basic(err_prop, 90);
improv    = (rmse_base - rmse_prop) / rmse_base * 100;

fprintf('==============================================================\n');
fprintf('KET QUA MO PHONG DINH VI 2D LORA (LOS/NLOS)\n');
fprintf('He so suy hao nen uoc luong (n_env_hat): %.3f (Thuc te: %.3f)\n', n_env_hat, n_los_true);
fprintf('--------------------------------------------------------------\n');
fprintf('%-24s | %10s | %10s | %10s\n', 'Phuong phap', 'RMSE (m)', 'MAE (m)', 'P90 (m)');
fprintf('--------------------------------------------------------------\n');
fprintf('%-24s | %10.2f | %10.2f | %10.2f\n', 'Baseline (RSSI + LS)', rmse_base, mae_base, p90_base);
fprintf('%-24s | %10.2f | %10.2f | %10.2f\n', 'De xuat (Adapt+WLS-GN)', rmse_prop, mae_prop, p90_prop);
fprintf('--------------------------------------------------------------\n');
fprintf('Muc do cai thien RMSE: %.2f%%\n', improv);
fprintf('==============================================================\n');

% Ve do thi bao cao khoa hoc
figure('Color', 'w', 'Position', [100, 100, 1350, 420]);

% Hinh 1: Quy dao 2D
subplot(1, 3, 1); hold on; grid on; box on;
plot(anchors(:,1), anchors(:,2), 'ks', 'MarkerSize', 9, 'MarkerFaceColor', 'k');
plot(target_true(:,1), target_true(:,2), 'k-', 'LineWidth', 1.8);
plot(pos_base(:,1), pos_base(:,2), 'r.--', 'LineWidth', 0.8, 'MarkerSize', 6);
plot(pos_prop(:,1), pos_prop(:,2), 'b-', 'LineWidth', 1.4);
xlabel('Toa do X (m)'); ylabel('Toa do Y (m)');
title('So sanh quy dao dinh vi 2D');
legend('Tram neo', 'Quy dao thuc', 'Baseline', 'De xuat (WLS-GN)', 'Location', 'best');
axis([-15 215 -15 215]); axis square;

% Hinh 2: Sai so dinh vi theo thoi gian
subplot(1, 3, 2); hold on; grid on; box on;
plot(1:K, err_base, 'r--', 'LineWidth', 1.0);
plot(1:K, err_prop, 'b-', 'LineWidth', 1.4);
xline(50, ':k'); xline(100, ':k');
xlabel('Buoc thoi gian k'); ylabel('Sai so dinh vi (m)');
title('Bien thien sai so theo thoi gian');
legend('Baseline', 'De xuat (WLS-GN)', 'Location', 'best');

% Hinh 3: Ham phan bo tich luy sai so (Empirical CDF)
subplot(1, 3, 3); hold on; grid on; box on;
[sb, fb] = empirical_cdf(err_base);
[sp, fp] = empirical_cdf(err_prop);
plot(sb, fb, 'r--', 'LineWidth', 1.5);
plot(sp, fp, 'b-', 'LineWidth', 1.8);
xlabel('Sai so dinh vi (m)'); ylabel('Xac suat tich luy (CDF)');
title('Phan bo tich luy sai so dinh vi');
legend(sprintf('Baseline (RMSE=%.1fm)', rmse_base), ...
       sprintf('De xuat (RMSE=%.1fm)', rmse_prop), 'Location', 'southeast');
xlim([0, max(p90_base*1.3, 60)]); ylim([0, 1]);

%% ================= CAC HAM PHU TRO (LOCAL FUNCTIONS) =================

function pos0 = linearized_wls(anchors, d_est, w)
    % Chon tram tham chieu co trong so lon nhat de han che lan truyen nhieu NLOS
    [~, ref] = max(w);
    N = size(anchors, 1);
    idx = setdiff(1:N, ref);
    
    H = zeros(N-1, 2);
    b = zeros(N-1, 1);
    W_lin = diag(w(idx));
    
    xr = anchors(ref, 1); yr = anchors(ref, 2); dr = d_est(ref);
    for m = 1:length(idx)
        i = idx(m);
        xi = anchors(i, 1); yi = anchors(i, 2); di = d_est(i);
        H(m, :) = [xi - xr, yi - yr];
        b(m)    = 0.5 * ((xi^2 - xr^2) + (yi^2 - yr^2) - (di^2 - dr^2));
    end
    
    % Giai he phuong trinh chuan co dieu chuan hoa nho tranh suy bien
    A = H' * W_lin * H + 1e-6 * eye(2);
    pos0 = (A \ (H' * W_lin * b))';
end

function pos = gauss_newton_wls(anchors, d_est, w, pos_init)
    pos = pos_init(:); % Vector cot 2x1
    W = diag(w);
    max_iter = 25;
    tol = 1e-4;
    lambda = 1e-3; % He so giam chan (damping) dam bao hoi tu on dinh
    
    for iter = 1:max_iter
        diff_vec = pos' - anchors; % N x 2
        r = sqrt(sum(diff_vec.^2, 2));
        r = max(r, 1e-6);
        
        J = diff_vec ./ r;         % Ma tran Jacobian N x 2
        e = d_est(:) - r;          % Vector sai so du N x 1
        
        H_gn = J' * W * J + lambda * eye(2);
        delta = H_gn \ (J' * W * e);
        
        pos = pos + delta;
        if norm(delta) < tol
            break;
        end
    end
    pos = pos';
end

function [x_sorted, f_vals] = empirical_cdf(data)
    x_sorted = sort(data(:));
    n = length(x_sorted);
    f_vals = (1:n)' / n;
end

function val = prctile_basic(data, p)
    s = sort(data(:));
    idx = max(1, min(length(s), ceil(p / 100 * length(s))));
    val = s(idx);
end