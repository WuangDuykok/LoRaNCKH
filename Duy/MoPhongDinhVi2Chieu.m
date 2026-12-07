%% ========================================================================
%  MO PHONG VA TRUC QUAN HOA KHOA HOC HE THONG DINH VI HAI CHIEU LORA
%  De tai: Dinh vi hai chieu cho thiet bi LoRa bang mo hinh khoang cach
%          thich nghi va thuat toan Trilateration co trong so (LOS/NLOS)
%  Dau ra: Bang thong ke GDOP, RMSE/Mean/P75 (toan bo & xac lap) va 4 Hinh
%          doc lap phuc vu phan tich va chen truc tiep vao bao cao khoa hoc.
%% ========================================================================
clear; clc; close all;
rng(42); % Giu nguyen hat giong ngau nhien de tai lap chinh xac ket qua

%% 1. THIET LAP KHONG GIAN 2D, TOA DO TRAM NEO VA THAM SO VAT LY
Anchors = [ 0.0,  0.0;   % A1: Tram neo goc / Gateway (LOS)
           20.0,  0.0;   % A2: Tram neo 2 (LOS)
           20.0, 20.0;   % A3: Tram neo 3 (Bi tuong chan - NLOS)
            0.0, 20.0];  % A4: Tram neo 4 (LOS)
N_anchors = size(Anchors, 1);

Target_True = [7.5, 12.0]; % Toa do kiem chuan (Ground Truth)

% Tham so mo hinh truyen song LoRa (SF7, BW 125 kHz, 433.92 MHz, 14 dBm)
P0_ref            = -41.0; % Cong suat thu tham chieu tai d0 = 1 m (dBm)
PLE_fixed_assumed =  2.00; % He so suy hao gia dinh co dinh (M1, M2)
PLE_true_env      =  2.35; % He so suy hao nen thuc te cua moi truong
Delta_PLE_NLOS    =  0.75; % Do tang he so suy hao khi bi chan NLOS
Bias_NLOS_dB      = -4.50; % Suy hao xuyen tuong trung binh NLOS (dB)
Is_LOS_Channel    = [1; 1; 0; 1]; % 1 = LOS (A1, A2, A4); 0 = NLOS (A3)

Num_Trials  = 200; % Tong so goi tin mo phong Monte Carlo
Window_Size = 7;   % Kich thuoc cua so truot cho bo loc Kalman 1D
Warmup_N    = 10;  % So goi tin pha khoi dong de thong ke rieng pha xac lap

% Tinh khoang cach hinh hoc thuc va he so suy giam do chinh xac hinh hoc (GDOP)
True_Dist         = zeros(N_anchors, 1);
Inter_Anchor_Dist = zeros(N_anchors, 1);
for i = 1:N_anchors
    True_Dist(i)         = norm(Target_True - Anchors(i, :));
    Inter_Anchor_Dist(i) = norm(Anchors(i, :) - Anchors(1, :));
end

H_all  = (repmat(Target_True, N_anchors, 1) - Anchors) ./ repmat(True_Dist, 1, 2);
GDOP_4 = sqrt(trace(inv(H_all' * H_all)));
H_los  = H_all(Is_LOS_Channel == 1, :);
GDOP_3 = sqrt(trace(inv(H_los' * H_los)));

%% 2. KHOI TAO BIEN LUU TRU KET QUA VA DU LIEU CHAN DOAN 4 TANG
Pos_Est_M1 = zeros(Num_Trials, 2);
Pos_Est_M2 = zeros(Num_Trials, 2);
Pos_Est_M3 = zeros(Num_Trials, 2);
Pos_Est_M4 = zeros(Num_Trials, 2);

% Mang ghi nhan dien bien noi tai cua 4 tang thuat toan
Prx_Raw_Log  = zeros(Num_Trials, N_anchors);
Prx_KF_Log   = zeros(Num_Trials, N_anchors);
P_LOS_Log    = zeros(Num_Trials, N_anchors);
Alpha_Log    = zeros(Num_Trials, 1);
D_Adapt_Log  = zeros(Num_Trials, N_anchors);
W_Norm_Log   = zeros(Num_Trials, N_anchors);

% Khoi tao trang thai Bo loc Kalman 1D tu hieu chinh
KF_x          = zeros(N_anchors, 1);
KF_P          = ones(N_anchors, 1) * 4.0;
KF_Q          = 0.08;
Prx_History   = nan(N_anchors, Window_Size);
alpha_env_est = PLE_fixed_assumed;

%% 3. VONG LAP MO PHONG MONTE CARLO (GIU NGUYEN THU TU SINH SO NGAU NHIEN)
for t = 1:Num_Trials
    % --- Tang 3a: Hieu chuan dong he so suy hao nen lien tram (A1 -> A2, A4) ---
    ple_calib_list = [];
    for j = [2, 4]
        d_1j    = Inter_Anchor_Dist(j);
        prx_cal = P0_ref - 10 * PLE_true_env * log10(d_1j) + 0.8 * randn();
        alpha_j = (P0_ref - prx_cal) / (10 * log10(d_1j));
        ple_calib_list = [ple_calib_list; alpha_j]; %#ok<AGROW>
    end
    alpha_env_est = 0.8 * alpha_env_est + 0.2 * median(ple_calib_list);
    Alpha_Log(t)  = alpha_env_est;

    d_fixed_raw = zeros(N_anchors, 1);
    d_fixed_kf  = zeros(N_anchors, 1);
    d_adaptive  = zeros(N_anchors, 1);
    p_los_vec   = zeros(N_anchors, 1);
    var_vec     = zeros(N_anchors, 1);

    for i = 1:N_anchors
        d_true = True_Dist(i);
        if Is_LOS_Channel(i) == 1
            true_prx = P0_ref - 10 * PLE_true_env * log10(d_true) + 1.2 * randn();
            snr_val  = 8.5 + 0.8 * randn();
            rssi_val = round(true_prx);
        else
            true_prx = P0_ref - 10 * (PLE_true_env + Delta_PLE_NLOS) * log10(d_true) ...
                       + Bias_NLOS_dB + 3.5 * randn();
            snr_val  = -4.5 + 1.5 * randn();
            rssi_val = round(true_prx - snr_val);
        end

        % --- Tang 1: Khoi phuc Prx hieu dung & Loc Kalman 1D tu hieu chinh ---
        if snr_val >= 0
            eff_prx = double(rssi_val);
        else
            eff_prx = double(rssi_val) + snr_val;
        end

        Prx_History(i, 1:end-1) = Prx_History(i, 2:end);
        Prx_History(i, end)     = eff_prx;
        valid_hist = Prx_History(i, ~isnan(Prx_History(i, :)));

        if length(valid_hist) == 1
            KF_x(i)    = eff_prx;
            sample_var = 1.0;
        else
            sample_var = var(valid_hist);
            R_dyn      = min(max(sample_var + 1.0, 1.0), 25.0);
            P_pred     = KF_P(i) + KF_Q;
            K_gain     = P_pred / (P_pred + R_dyn);
            KF_x(i)    = KF_x(i) + K_gain * (eff_prx - KF_x(i));
            KF_P(i)    = (1.0 - K_gain) * P_pred;
        end
        filtered_prx = KF_x(i);
        var_vec(i)   = sample_var;

        % --- Tang 2: Uoc luong xac suat tam nhin thang p_LOS ---
        snr_score  = min(max((snr_val + 5.0) / 14.0, 0.0), 1.0);
        stab_score = exp(-0.18 * max(0.0, sample_var - 1.0));
        exp_snr    = min(max(filtered_prx - (-98.0), -15.0), 12.0);
        cons_score = exp(-0.20 * max(0.0, exp_snr - snr_val));
        p_los      = min(max(0.40 * snr_score + 0.35 * stab_score + 0.25 * cons_score, 0.05), 1.0);
        p_los_vec(i) = p_los;

        % --- Tang 3b: Tinh khoang cach cho cac mo hinh doi chung ---
        d_fixed_raw(i) = 10 ^ ((P0_ref - double(rssi_val)) / (10 * PLE_fixed_assumed));
        d_fixed_kf(i)  = 10 ^ ((P0_ref - filtered_prx) / (10 * PLE_fixed_assumed));
        alpha_i        = p_los * alpha_env_est + (1 - p_los) * (alpha_env_est + Delta_PLE_NLOS);
        bias_i         = (1 - p_los) * Bias_NLOS_dB;
        d_adaptive(i)  = 10 ^ ((P0_ref - filtered_prx + bias_i) / (10 * alpha_i));

        % Ghi nhan log chan doan
        Prx_Raw_Log(t, i) = eff_prx;
        Prx_KF_Log(t, i)  = filtered_prx;
        P_LOS_Log(t, i)   = p_los;
        D_Adapt_Log(t, i) = d_adaptive(i);
    end

    % --- Tang 4: Giao hoi da diem co trong so (WLS-GN) va doi chung OLS ---
    w_equal    = ones(N_anchors, 1);
    w_adaptive = (p_los_vec .^ 2) ./ ((max(d_adaptive, 1.0) .^ 2) .* (1.0 + 0.5 * var_vec));
    w_fixed_kf = (p_los_vec .^ 2) ./ ((max(d_fixed_kf, 1.0) .^ 2) .* (1.0 + 0.5 * var_vec));
    W_Norm_Log(t, :) = (w_adaptive / sum(w_adaptive) * 100.0)';

    Pos_Est_M1(t, :) = solve_wls_trilateration(Anchors, d_fixed_raw, w_equal,    false);
    Pos_Est_M2(t, :) = solve_wls_trilateration(Anchors, d_fixed_kf,  w_fixed_kf, true);
    Pos_Est_M3(t, :) = solve_wls_trilateration(Anchors, d_adaptive,  w_equal,    false);
    Pos_Est_M4(t, :) = solve_wls_trilateration(Anchors, d_adaptive,  w_adaptive, true);
end

%% 4. THONG KE KHOA HOC VA XUAT BANG SO LIEU RA COMMAND WINDOW
Err_M1 = sqrt(sum((Pos_Est_M1 - repmat(Target_True, Num_Trials, 1)).^2, 2));
Err_M2 = sqrt(sum((Pos_Est_M2 - repmat(Target_True, Num_Trials, 1)).^2, 2));
Err_M3 = sqrt(sum((Pos_Est_M3 - repmat(Target_True, Num_Trials, 1)).^2, 2));
Err_M4 = sqrt(sum((Pos_Est_M4 - repmat(Target_True, Num_Trials, 1)).^2, 2));

ss = (Warmup_N + 1):Num_Trials; % Chi so pha xac lap (bo 10 goi khoi dong)

fprintf('=================================================================================\n');
fprintf('  THONG SO HINH HOC VA KET QUA MO PHONG MONTE CARLO (K = %d GOI TIN, rng(42))\n', Num_Trials);
fprintf('=================================================================================\n');
fprintf('  Khoang cach thuc den A1..A4 (m): [%.3f, %.3f, %.3f, %.3f]\n', True_Dist);
fprintf('  GDOP (4 tram neo): %.4f | GDOP (3 tram LOS A1, A2, A4): %.4f\n', GDOP_4, GDOP_3);
fprintf('  Pha xac lap (t=%d..%d): alpha_env TB = %.3f | p_LOS TB = [%.3f, %.3f, %.3f, %.3f]\n', ...
        Warmup_N+1, Num_Trials, mean(Alpha_Log(ss)), mean(P_LOS_Log(ss, :), 1));
fprintf('  Trong so chuan hoa TB A1..A4 (%%): [%.2f%%, %.2f%%, %.2f%%, %.2f%%]\n', ...
        mean(W_Norm_Log(ss, :), 1));
fprintf('---------------------------------------------------------------------------------\n');
fprintf('%-34s | %-9s | %-9s | %-9s | %-11s\n', ...
        'Mo hinh doi chung (200 goi)', 'RMSE (m)', 'Mean (m)', 'P75 (m)', 'RMSE_ss (m)');
fprintf('---------------------------------------------------------------------------------\n');
fprintf('%-34s | %-9.2f | %-9.2f | %-9.2f | %-11.2f\n', ...
        'M1: Co dien (Fixed PLE + OLS)',   sqrt(mean(Err_M1.^2)), mean(Err_M1), calc_p75(Err_M1), sqrt(mean(Err_M1(ss).^2)));
fprintf('%-34s | %-9.2f | %-9.2f | %-9.2f | %-11.2f\n', ...
        'M2: Chi Trong so (Fixed + WLS)',  sqrt(mean(Err_M2.^2)), mean(Err_M2), calc_p75(Err_M2), sqrt(mean(Err_M2(ss).^2)));
fprintf('%-34s | %-9.2f | %-9.2f | %-9.2f | %-11.2f\n', ...
        'M3: Chi Thich nghi (Adapt + OLS)',sqrt(mean(Err_M3.^2)), mean(Err_M3), calc_p75(Err_M3), sqrt(mean(Err_M3(ss).^2)));
fprintf('%-34s | %-9.2f | %-9.2f | %-9.2f | %-11.2f\n', ...
        'M4: DE XUAT (Adaptive + WLS-GN)', sqrt(mean(Err_M4.^2)), mean(Err_M4), calc_p75(Err_M4), sqrt(mean(Err_M4(ss).^2)));
fprintf('=================================================================================\n');
fprintf('  Giam RMSE (M4 so voi M1): %.2f%% | (M4 so voi M2): %.2f%% | (M4 so voi M3): %.2f%%\n\n', ...
        (1 - sqrt(mean(Err_M4.^2))/sqrt(mean(Err_M1.^2)))*100, ...
        (1 - sqrt(mean(Err_M4.^2))/sqrt(mean(Err_M2.^2)))*100, ...
        (1 - sqrt(mean(Err_M4.^2))/sqrt(mean(Err_M3.^2)))*100);

%% 5. HINH 1: BAN DO DINH VI 2D (TOAN CANH & PHONG DAI VUNG HOI TU)
figure('Name', 'Hinh 1: Ban do dinh vi 2D', 'Color', 'w', 'Position', [60, 120, 1180, 500]);

% --- Khung 1a: Toan canh vung khao sat ---
subplot(1, 2, 1); hold on; grid on; box on; axis equal;
rectangle('Position', [0, 0, 20, 20], 'EdgeColor', [0.35 0.35 0.35], 'LineStyle', '-.', 'LineWidth', 1.1);
for i = 1:N_anchors
    if Is_LOS_Channel(i) == 1
        plot([Anchors(i,1), Target_True(1)], [Anchors(i,2), Target_True(2)], '--', ...
             'Color', [0.55 0.78 0.55], 'LineWidth', 1.1, 'HandleVisibility', 'off');
    else
        plot([Anchors(i,1), Target_True(1)], [Anchors(i,2), Target_True(2)], ':', ...
             'Color', [0.85 0.20 0.20], 'LineWidth', 1.7, 'HandleVisibility', 'off');
    end
end
patch([13 18 18 13], [14.5 14.5 15.3 15.3], [0.4 0.4 0.4], 'EdgeColor', 'k', 'DisplayName', 'Vat can NLOS (chan A3)');
scatter(Pos_Est_M1(:,1), Pos_Est_M1(:,2), 20, [0.88 0.32 0.28], 'filled', 'MarkerFaceAlpha', 0.40, 'DisplayName', 'M1: Co dien (Fixed + OLS)');
scatter(Pos_Est_M3(:,1), Pos_Est_M3(:,2), 22, [0.58 0.30 0.78], 'filled', 'MarkerFaceAlpha', 0.45, 'DisplayName', 'M3: Adaptive + OLS');
scatter(Pos_Est_M4(:,1), Pos_Est_M4(:,2), 26, [0.10 0.45 0.90], 'filled', 'MarkerFaceAlpha', 0.80, 'DisplayName', 'M4: De xuat (Adaptive + WLS-GN)');
plot(Target_True(1), Target_True(2), 'p', 'MarkerSize', 15, 'MarkerEdgeColor', 'k', 'MarkerFaceColor', [1 0.85 0], 'LineWidth', 1.4, 'DisplayName', 'Vi tri thuc (Ground Truth)');
plot(Anchors(:,1), Anchors(:,2), '^', 'MarkerSize', 10, 'MarkerEdgeColor', 'k', 'MarkerFaceColor', [0.1 0.68 0.32], 'LineWidth', 1.3, 'DisplayName', 'Tram neo (A1-A4)');

for i = 1:N_anchors
    tag = ' (LOS)'; if Is_LOS_Channel(i) == 0, tag = ' (NLOS)'; end
    text(Anchors(i,1)+0.6, Anchors(i,2)+0.8, sprintf('A%d%s', i, tag), 'FontWeight', 'bold', 'FontSize', 8.5);
end
xlim([-24, 24]); ylim([-14, 24]);
xlabel('Toa do X (m)', 'FontWeight', 'bold');
ylabel('Toa do Y (m)', 'FontWeight', 'bold');
title('(a) Toan canh mat phang khao sat 20 m x 20 m', 'FontWeight', 'bold');
legend('Location', 'southwest', 'FontSize', 8);

% --- Khung 1b: Phong dai vung hoi tu kem cung tron giao hoi trung binh ---
subplot(1, 2, 2); hold on; grid on; box on; axis equal;
ang = linspace(0, 2*pi, 300);
mean_d_ss = mean(D_Adapt_Log(ss, :), 1);
for i = 1:N_anchors
    cx = Anchors(i,1) + mean_d_ss(i) * cos(ang);
    cy = Anchors(i,2) + mean_d_ss(i) * sin(ang);
    if Is_LOS_Channel(i) == 1
        plot(cx, cy, '--', 'Color', [0.55 0.72 0.88], 'LineWidth', 1.0, 'HandleVisibility', 'off');
    else
        plot(cx, cy, ':', 'Color', [0.88 0.45 0.45], 'LineWidth', 1.2, 'HandleVisibility', 'off');
    end
end
scatter(Pos_Est_M3(ss,1), Pos_Est_M3(ss,2), 26, [0.58 0.30 0.78], 'filled', 'MarkerFaceAlpha', 0.40, 'DisplayName', 'M3 (pha xac lap)');
scatter(Pos_Est_M4(ss,1), Pos_Est_M4(ss,2), 30, [0.10 0.45 0.90], 'filled', 'MarkerFaceAlpha', 0.75, 'DisplayName', 'M4 (pha xac lap)');
centroid_M4 = mean(Pos_Est_M4(ss, :), 1);
plot(centroid_M4(1), centroid_M4(2), 'd', 'MarkerSize', 10, 'MarkerEdgeColor', 'k', 'MarkerFaceColor', [0.05 0.85 0.95], 'LineWidth', 1.4, 'DisplayName', 'Tam hoi tu M4');
plot(Target_True(1), Target_True(2), 'p', 'MarkerSize', 16, 'MarkerEdgeColor', 'k', 'MarkerFaceColor', [1 0.85 0], 'LineWidth', 1.4, 'DisplayName', 'Vi tri thuc (7.5; 12.0)');
plot([Target_True(1), centroid_M4(1)], [Target_True(2), centroid_M4(2)], '-k', 'LineWidth', 1.3, 'HandleVisibility', 'off');
text(centroid_M4(1)-1.8, centroid_M4(2)-0.6, sprintf('Lech he thong: %.2f m', norm(centroid_M4 - Target_True)), 'FontSize', 8.5, 'FontWeight', 'bold');
xlim([3.0, 11.0]); ylim([7.5, 15.5]);
xlabel('Toa do X (m)', 'FontWeight', 'bold');
ylabel('Toa do Y (m)', 'FontWeight', 'bold');
title('(b) Phong dai vung hoi tu & cung giao hoi TB', 'FontWeight', 'bold');
legend('Location', 'northwest', 'FontSize', 8.5);

%% 6. HINH 2: DO THI PHAN PHOI TICH LUY SAI SO (CDF - TOAN DAI & PHONG DAI)
figure('Name', 'Hinh 2: Do thi CDF sai so dinh vi', 'Color', 'w', 'Position', [90, 90, 1180, 480]);

subplot(1, 2, 1); hold on; grid on; box on;
plot_empirical_cdf(Err_M1, '--', [0.85 0.20 0.15], 2.0, 'M1: Fixed PLE + OLS (Co dien)');
plot_empirical_cdf(Err_M2, '-.', [0.92 0.52 0.12], 2.0, 'M2: Fixed PLE + WLS-GN');
plot_empirical_cdf(Err_M3, ':',  [0.55 0.25 0.75], 2.2, 'M3: Adaptive PLE + OLS');
plot_empirical_cdf(Err_M4, '-',  [0.10 0.45 0.90], 2.6, 'M4: Adaptive PLE + WLS-GN (De xuat)');
yline(0.75, 'k:', 'P75 (75%)', 'LabelHorizontalAlignment', 'right', 'HandleVisibility', 'off');
xlim([0, max(Err_M1)*1.02]); ylim([0, 1.02]);
xlabel('Sai so dinh vi Euclid (m)', 'FontWeight', 'bold');
ylabel('Xac suat tich luy (CDF)', 'FontWeight', 'bold');
title('(a) Phan phoi tich luy sai so toan dai (M1 - M4)', 'FontWeight', 'bold');
legend('Location', 'southeast', 'FontSize', 8.5);

subplot(1, 2, 2); hold on; grid on; box on;
plot_empirical_cdf(Err_M2, '-.', [0.92 0.52 0.12], 2.1, 'M2: Fixed PLE + WLS-GN');
plot_empirical_cdf(Err_M3, ':',  [0.55 0.25 0.75], 2.4, 'M3: Adaptive PLE + OLS');
plot_empirical_cdf(Err_M4, '-',  [0.10 0.45 0.90], 2.8, 'M4: Adaptive PLE + WLS-GN (De xuat)');
yline(0.75, 'k:', 'P75 (75%)', 'LabelHorizontalAlignment', 'right', 'HandleVisibility', 'off');
xlim([0, 25]); ylim([0, 1.02]);
xlabel('Sai so dinh vi Euclid (m)', 'FontWeight', 'bold');
ylabel('Xac suat tich luy (CDF)', 'FontWeight', 'bold');
title('(b) Phong dai vung sai so 0 - 25 m (M2, M3, M4)', 'FontWeight', 'bold');
legend('Location', 'southeast', 'FontSize', 8.5);

%% 7. HINH 3: PHAN TICH DONG LUC HOC NOI TAI 4 TANG THUAT TOAN
figure('Name', 'Hinh 3: Dien bien noi tai 4 tang', 'Color', 'w', 'Position', [120, 60, 1180, 680]);
t_axis = 1:Num_Trials;

% (a) Tang 1: Hieu qua loc Kalman 1D tren Prx tai A4 (LOS) va A3 (NLOS)
subplot(2, 2, 1); hold on; grid on; box on;
plot(t_axis, Prx_Raw_Log(:, 4), '-', 'Color', [0.65 0.80 0.98], 'LineWidth', 0.9, 'DisplayName', 'A4 (LOS) - Prx tho');
plot(t_axis, Prx_KF_Log(:, 4),  '-', 'Color', [0.05 0.35 0.85], 'LineWidth', 2.0, 'DisplayName', 'A4 (LOS) - Sau loc Kalman 1D');
plot(t_axis, Prx_Raw_Log(:, 3), '-', 'Color', [0.98 0.70 0.68], 'LineWidth', 0.9, 'DisplayName', 'A3 (NLOS) - Prx tho');
plot(t_axis, Prx_KF_Log(:, 3),  '-', 'Color', [0.82 0.15 0.15], 'LineWidth', 2.0, 'DisplayName', 'A3 (NLOS) - Sau loc Kalman 1D');
xlabel('Chi so goi tin (t)', 'FontWeight', 'bold');
ylabel('Cong suat thu hieu dung (dBm)', 'FontWeight', 'bold');
title('(a) Tang 1: Khu nhieu pha dinh bang Kalman 1D tu hieu chinh', 'FontWeight', 'bold');
legend('Location', 'best', 'FontSize', 8);

% (b) Tang 2: Dien bien xac suat tam nhin thang p_LOS
subplot(2, 2, 2); hold on; grid on; box on;
plot(t_axis, P_LOS_Log(:, 1), '-',  'Color', [0.15 0.65 0.35], 'LineWidth', 1.3, 'DisplayName', 'A1 (LOS)');
plot(t_axis, P_LOS_Log(:, 2), '--', 'Color', [0.10 0.45 0.85], 'LineWidth', 1.3, 'DisplayName', 'A2 (LOS)');
plot(t_axis, P_LOS_Log(:, 4), ':',  'Color', [0.55 0.30 0.78], 'LineWidth', 1.5, 'DisplayName', 'A4 (LOS)');
plot(t_axis, P_LOS_Log(:, 3), '-',  'Color', [0.85 0.15 0.15], 'LineWidth', 2.0, 'DisplayName', 'A3 (NLOS)');
ylim([0, 1.08]);
xlabel('Chi so goi tin (t)', 'FontWeight', 'bold');
ylabel('Xac suat tam nhin thang p_{LOS}', 'FontWeight', 'bold');
title('(b) Tang 2: Phan tach trang thai kenh truyen LOS/NLOS', 'FontWeight', 'bold');
legend('Location', 'east', 'FontSize', 8.5);

% (c) Tang 3: Hoi tu he so suy hao moi truong thich nghi alpha_env(t)
subplot(2, 2, 3); hold on; grid on; box on;
plot(t_axis, Alpha_Log, '-', 'Color', [0.10 0.45 0.90], 'LineWidth', 2.0, 'DisplayName', 'alpha_{env}(t) uoc luong');
yline(PLE_true_env, '--', 'Color', [0.10 0.65 0.30], 'LineWidth', 1.6, 'DisplayName', sprintf('alpha thuc = %.2f', PLE_true_env));
yline(PLE_fixed_assumed, ':', 'Color', [0.85 0.20 0.15], 'LineWidth', 1.6, 'DisplayName', sprintf('alpha co dinh = %.2f', PLE_fixed_assumed));
ylim([1.95, 2.50]);
xlabel('Chi so goi tin (t)', 'FontWeight', 'bold');
ylabel('He so suy hao nen (PLE)', 'FontWeight', 'bold');
title('(c) Tang 3: Hoi tu he so suy hao moi truong lien tram', 'FontWeight', 'bold');
legend('Location', 'southeast', 'FontSize', 8.5);

% (d) Tang 4: Phan bo trong so tin cay chuan hoa (%) tai pha xac lap
subplot(2, 2, 4); hold on; grid on; box on;
mean_w_ss = mean(W_Norm_Log(ss, :), 1);
b_handle  = bar(1:N_anchors, mean_w_ss, 0.55, 'FaceColor', 'flat');
b_handle.CData = [0.10 0.45 0.90; 0.20 0.58 0.85; 0.85 0.20 0.15; 0.08 0.35 0.78];
for i = 1:N_anchors
    text(i, mean_w_ss(i) + 1.8, sprintf('%.2f%%', mean_w_ss(i)), ...
         'HorizontalAlignment', 'center', 'FontWeight', 'bold', 'FontSize', 9);
end
set(gca, 'XTick', 1:4, 'XTickLabel', {'A1 (LOS)', 'A2 (LOS)', 'A3 (NLOS)', 'A4 (LOS)'});
ylim([0, max(mean_w_ss) + 10]);
ylabel('Ty trong trong so chuan hoa (%)', 'FontWeight', 'bold');
title('(d) Tang 4: Phan bo trong so WLS trung binh (pha xac lap)', 'FontWeight', 'bold');

%% 8. HINH 4: DIEN BIEN SAI SO THEO THOI GIAN (PHA KHOI DONG & PHA XAC LAP)
figure('Name', 'Hinh 4: Sai so theo chi so goi tin', 'Color', 'w', 'Position', [150, 140, 920, 400]);
hold on; grid on; box on;
max_y_plot = max([Err_M3; Err_M4]) * 1.08;
patch([1, Warmup_N, Warmup_N, 1], [0, 0, max_y_plot, max_y_plot], [0.95 0.90 0.75], ...
      'EdgeColor', 'none', 'FaceAlpha', 0.45, 'DisplayName', sprintf('Pha khoi dong (t = 1..%d)', Warmup_N));
plot(t_axis, Err_M3, ':', 'Color', [0.55 0.25 0.75], 'LineWidth', 1.6, 'DisplayName', 'M3: Adaptive + OLS');
plot(t_axis, Err_M4, '-', 'Color', [0.10 0.45 0.90], 'LineWidth', 1.8, 'DisplayName', 'M4: Adaptive + WLS-GN (De xuat)');
xlabel('Chi so goi tin (t)', 'FontWeight', 'bold');
ylabel('Sai so dinh vi Euclid (m)', 'FontWeight', 'bold');
title('Dien bien sai so dinh vi qua 200 goi tin: Pha khoi dong va pha xac lap', 'FontWeight', 'bold');
ylim([0, max_y_plot]); xlim([1, Num_Trials]);
legend('Location', 'northeast', 'FontSize', 9);

%% ========================================================================
%  HAM CON TOAN HOC: LINEARIZED WLS, GAUSS-NEWTON REFINEMENT VA CDF/P75
%% ========================================================================
function theta_est = solve_wls_trilateration(Anchors, distances, weights, use_gauss_newton)
    N = size(Anchors, 1);
    [~, ref_idx] = max(weights);
    other_idx    = setdiff(1:N, ref_idx);

    x_r = Anchors(ref_idx, 1); y_r = Anchors(ref_idx, 2);
    d_r = distances(ref_idx);  w_r = weights(ref_idx);

    A      = zeros(N - 1, 2);
    b      = zeros(N - 1, 1);
    w_diag = zeros(N - 1, 1);

    for k = 1:(N - 1)
        i = other_idx(k);
        x_i = Anchors(i, 1); y_i = Anchors(i, 2);
        d_i = distances(i);  w_i = weights(i);
        A(k, :)   = [2 * (x_r - x_i), 2 * (y_r - y_i)];
        b(k)      = d_i^2 - d_r^2 - x_i^2 + x_r^2 - y_i^2 + y_r^2;
        w_diag(k) = (w_i * w_r) / (w_i + w_r);
    end

    W     = diag(w_diag);
    theta = (A' * W * A + 1e-6 * eye(2)) \ (A' * W * b);

    if use_gauss_newton
        W_full = diag(weights);
        for iter = 1:12
            J = zeros(N, 2);
            f = zeros(N, 1);
            for i = 1:N
                dx  = theta(1) - Anchors(i, 1);
                dy  = theta(2) - Anchors(i, 2);
                r_i = max(sqrt(dx^2 + dy^2), 1e-4);
                J(i, :) = [dx / r_i, dy / r_i];
                f(i)    = r_i - distances(i);
            end
            step  = (J' * W_full * J + 1e-4 * eye(2)) \ (J' * W_full * f);
            theta = theta - step;
            if norm(step) < 1e-4
                break;
            end
        end
    end
    theta_est = theta';
end

function plot_empirical_cdf(err_data, line_style, color_rgb, line_width, label_str)
    sorted_err = sort(err_data(:));
    n          = length(sorted_err);
    cdf_y      = (1:n)' / n;
    plot([0; sorted_err], [0; cdf_y], line_style, 'Color', color_rgb, ...
         'LineWidth', line_width, 'DisplayName', label_str);
end

function val = calc_p75(x)
    if exist('prctile', 'file') == 2
        val = prctile(x, 75);
    else
        xs  = sort(x(:));
        n   = length(xs);
        pos = 0.75 * n + 0.5;
        lo  = max(1, floor(pos));
        hi  = min(n, ceil(pos));
        val = xs(lo) + (pos - lo) * (xs(hi) - xs(lo));
    end
end