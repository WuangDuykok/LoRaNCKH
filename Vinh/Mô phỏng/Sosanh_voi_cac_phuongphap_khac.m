% YÊU CẦU 3 (ĐẦY ĐỦ): SO SÁNH PHƯƠNG PHÁP ĐỀ XUẤT VỚI 6 PHƯƠNG PHÁP ĐÃ CÔNG BỐ
% 1. LLS 10 Anchors (Guvenc et al., 2008 - PT 17-19)
% 2. Min-Max / Bounding Box (Langendoen & Reijers, 2003)
% 3. WCL - Weighted Centroid Localization (Blumenthal et al., 2007)
% 4. RWGH - Residual Weighting Algorithm (P.-C. Chen, 1999)
% 5. SWS-WLS 10 Anchors (Guvenc et al., 2008 - PT 15 & 22; Xiao et al., 2015)
% 6. Distance-WLS 10 Anchors (Tarrio et al., 2011)
% 7. Phương pháp đề xuất (79/21 + Top 3 [C_dist=24, k_res=0.2, k_geom=18] + WLS)
clear; clc; close all;
rng(42); % Cố định seed để đồng bộ hoàn toàn với Yêu cầu 1 & 2

% ================= 1. CẤU HÌNH THÔNG SỐ =================
N_trials = 10000;

% Tham số tối ưu của phương pháp đề xuất
w_sws  = 0.79;
C_dist = 24;
k_res  = 0.2;
k_geom = 18;

% Thông số truyền sóng LOS (hiệu chỉnh từ 12.000 mẫu đo thực tế)
A0_LOS = -67.77;
n_LOS  = 2.06;
sigma_LOS_shadow = 3.67;
sigma_LOS_burst  = 1.09;

% Thông số truyền sóng NLOS
A0_NLOS    = -40.45;
n_NLOS     = 3.63;
sigma_NLOS = 7.44;

% Ngưỡng phân loại HTR đã hiệu chỉnh
snr_threshold  = 2.0;
std_threshold  = 3.0;
skew_threshold = 2.3;
num_packets    = 10;

% Lưới 10 Anchors đối xứng (3 - 4 - 3)
Anchors = [
    10, 10;   60, 10;   110, 10;
    10, 60;   45, 60;   75, 60;   110, 60;
    10, 110;  60, 110;  110, 110
];
num_total_anchors = size(Anchors, 1);

% Vật cản gây NLOS
obs1_x = [30, 55, 55, 30]; obs1_y = [25, 25, 50, 50];
obs2_x = [65, 90, 90, 65]; obs2_y = [70, 70, 95, 95];

Combinations = nchoosek(1:num_total_anchors, 3);
num_combos = size(Combinations, 1);

% Tính sẵn chỉ số mật độ hình học M_eq cho 120 tổ hợp
M_eq_all = zeros(num_combos, 1);
for c = 1:num_combos
    A_sub = Anchors(Combinations(c, :), :);
    a = norm(A_sub(1,:) - A_sub(2,:));
    b = norm(A_sub(2,:) - A_sub(3,:));
    c_edge = norm(A_sub(3,:) - A_sub(1,:));
    s_half = (a + b + c_edge) / 2;
    area_tri = sqrt(max(0, s_half * (s_half - a) * (s_half - b) * (s_half - c_edge)));
    if (a^2 + b^2 + c_edge^2) > 0
        M_eq_all(c) = (4 * sqrt(3) * area_tri) / (a^2 + b^2 + c_edge^2);
    end
end

method_names = {
    '1. LLS 10 Anchors (Kinh điển)', ...
    '2. Min-Max (Langendoen, 2003)', ...
    '3. WCL (Blumenthal et al., 2007)', ...
    '4. RWGH (P.-C. Chen, 1999)', ...
    '5. SWS-WLS (Guvenc et al., 2008)', ...
    '6. Distance-WLS (Tarrio et al., 2011)', ...
    '7. Đề xuất (79/21 + Top 3 + WLS)'
};
num_methods = length(method_names);
errors_all  = zeros(N_trials, num_methods);

opts = optimset('Display', 'off', 'TolX', 1e-2, 'TolFun', 1e-2, 'MaxIter', 150);

fprintf('Đang chạy mô phỏng Benchmark Yêu cầu 3 (%d lần lặp x %d phương pháp)...\n', N_trials, num_methods);
tic;

% ================= 2. VÒNG LẶP MONTE CARLO =================
for m = 1:N_trials
    Node_True = [20 + 80*rand(), 20 + 80*rand()];
    
    d_est = zeros(num_total_anchors, 1);
    beta_SWS = zeros(num_total_anchors, 1);
    
    % --- GIAI ĐOẠN 1, 2, 3: Sinh dữ liệu, phân loại HTR, tính d_est & beta_SWS ---
    for i = 1:num_total_anchors
        d_true = norm(Anchors(i,:) - Node_True);
        ray_x = linspace(Node_True(1), Anchors(i,1), 20);
        ray_y = linspace(Node_True(2), Anchors(i,2), 20);
        is_NLOS = any(inpolygon(ray_x, ray_y, obs1_x, obs1_y)) || any(inpolygon(ray_x, ray_y, obs2_x, obs2_y));
        
        if is_NLOS
            rssi_burst = A0_NLOS - 10 * n_NLOS * log10(d_true) + sigma_NLOS * randn(num_packets,1) - abs(3.5 * randn(num_packets,1));
            snr_burst  = -2.0 + 3 * randn(num_packets,1);
        else
            shadowing_los = sigma_LOS_shadow * randn();
            rssi_burst = A0_LOS - 10 * n_LOS * log10(d_true) + shadowing_los + sigma_LOS_burst * randn(num_packets,1);
            snr_burst  = 9.35 - 0.135 * d_true + 1.03 * randn(num_packets,1);
        end
        
        valid_pkts = (rssi_burst > -112) & (snr_burst > -5.5);
        PRR_i = max(sum(valid_pkts) / num_packets, 0.2);
        valid_rssi = rssi_burst(valid_pkts); if isempty(valid_rssi), valid_rssi = rssi_burst; end
        valid_snr  = snr_burst(valid_pkts);  if isempty(valid_snr), valid_snr = snr_burst; end
        
        mean_RSSI_i = mean(valid_rssi);
        mean_SNR_i  = mean(valid_snr);
        std_RSSI_i  = std(valid_rssi) + 1e-3;
        centered    = valid_rssi - mean_RSSI_i;
        skew_i      = mean(centered.^3) / (std_RSSI_i^3);
        kurt_i      = mean(centered.^4) / (std_RSSI_i^4);
        
        if mean_SNR_i < snr_threshold || std_RSSI_i > std_threshold || abs(skew_i) > skew_threshold || PRR_i < 0.8
            n_app = n_NLOS; A0_app = A0_NLOS;
        else
            n_app = n_LOS;  A0_app = A0_LOS;
        end
        d_est(i) = 10^((A0_app - mean_RSSI_i) / (10 * n_app));
        
        J_i = exp(0.35*mean_SNR_i - 0.45*std_RSSI_i - 0.6*abs(skew_i) + 0.1*kurt_i - 0.015*d_est(i)) * (PRR_i^2);
        beta_SWS(i) = log10(1 + J_i);
    end
    
    % ================= PHƯƠNG PHÁP 1: LLS 10 ANCHORS =================
    A_lls = 2 * (Anchors(1:end-1, :) - Anchors(end, :));
    p_lls = d_est(end)^2 - d_est(1:end-1).^2 ...
            - Anchors(end,1)^2 + Anchors(1:end-1,1).^2 ...
            - Anchors(end,2)^2 + Anchors(1:end-1,2).^2;
    pos_lls = ((A_lls' * A_lls + 1e-3 * eye(2)) \ (A_lls' * p_lls))';
    errors_all(m, 1) = norm(pos_lls - Node_True);
    
    % ================= PHƯƠNG PHÁP 2: MIN-MAX (LANGENDOEN, 2003) =================
    x_min = max(Anchors(:,1) - d_est);
    x_max = min(Anchors(:,1) + d_est);
    y_min = max(Anchors(:,2) - d_est);
    y_max = min(Anchors(:,2) + d_est);
    pos_minmax = [(x_min + x_max)/2, (y_min + y_max)/2];
    errors_all(m, 2) = norm(pos_minmax - Node_True);
    
    % ================= PHƯƠNG PHÁP 3: WCL (BLUMENTHAL ET AL., 2007) =================
    w_wcl = 1 ./ (d_est.^2 + 1e-6); % Bậc g = 2
    pos_wcl = sum(Anchors .* w_wcl, 1) / sum(w_wcl);
    errors_all(m, 3) = norm(pos_wcl - Node_True);
    
    % --- GIAI ĐOẠN 4: Giải 120 tổ hợp chập 3 & tính phần dư ---
    combo_residuals = zeros(num_combos, 1);
    combo_positions = zeros(num_combos, 2);
    sum_d_sq        = zeros(num_combos, 1);
    for c = 1:num_combos
        idx = Combinations(c, :);
        A_sub = Anchors(idx, :); d_sub = d_est(idx);
        sum_d_sq(c) = sum(d_sub.^2);
        
        A_mat = 2 * [A_sub(1,1)-A_sub(3,1), A_sub(1,2)-A_sub(3,2); ...
                     A_sub(2,1)-A_sub(3,1), A_sub(2,2)-A_sub(3,2)];
        p_vec = [d_sub(3)^2 - d_sub(1)^2 - A_sub(3,1)^2 + A_sub(1,1)^2 - A_sub(3,2)^2 + A_sub(1,2)^2;
                 d_sub(3)^2 - d_sub(2)^2 - A_sub(3,1)^2 + A_sub(2,1)^2 - A_sub(3,2)^2 + A_sub(2,2)^2];
        if abs(det(A_mat)) < 1e-2
            combo_residuals(c) = 1e5;
            combo_positions(c, :) = [60, 60];
        else
            pos_ls = (A_mat' * A_mat + 1e-3 * eye(2)) \ (A_mat' * p_vec);
            combo_positions(c, :) = pos_ls';
            combo_residuals(c) = sum((sqrt((A_sub(:,1) - pos_ls(1)).^2 + (A_sub(:,2) - pos_ls(2)).^2) - d_sub).^2) / 3;
        end
    end
    
    % ================= PHƯƠNG PHÁP 4: RWGH (P.-C. CHEN, 1999) =================
    valid_c = combo_residuals < 1e4;
    if any(valid_c)
        w_chen = 1 ./ (combo_residuals(valid_c) + 1e-6);
        pos_rwgh = sum(combo_positions(valid_c, :) .* w_chen, 1) / sum(w_chen);
    else
        pos_rwgh = [60, 60];
    end
    errors_all(m, 4) = norm(pos_rwgh - Node_True);
    
    % ================= PHƯƠNG PHÁP 5: SWS-WLS (GUVENC ET AL., 2008) =================
    w_sws_only = beta_SWS + 1e-6;
    init_sws   = sum(Anchors .* w_sws_only, 1) / sum(w_sws_only);
    cost_sws   = @(pos) sum(w_sws_only .* (sqrt((Anchors(:,1) - pos(1)).^2 + (Anchors(:,2) - pos(2)).^2) - d_est).^2);
    pos_sws    = fminsearch(cost_sws, init_sws, opts);
    errors_all(m, 5) = norm(pos_sws - Node_True);
    
    % ================= PHƯƠNG PHÁP 6: DISTANCE-WLS (TARRIO ET AL., 2011) =================
    w_dist    = 1 ./ (d_est.^2 + 1e-6);
    init_dist = sum(Anchors .* w_dist, 1) / sum(w_dist);
    cost_dist = @(pos) sum(w_dist .* (sqrt((Anchors(:,1) - pos(1)).^2 + (Anchors(:,2) - pos(2)).^2) - d_est).^2);
    pos_dist  = fminsearch(cost_dist, init_dist, opts);
    errors_all(m, 6) = norm(pos_dist - Node_True);
    
    % ================= PHƯƠNG PHÁP 7: ĐỀ XUẤT (79/21 + TOP 3 + WLS) =================
    rwgh_score = zeros(num_total_anchors, 1);
    for i = 1:num_total_anchors
        best_res_i = mink(combo_residuals(any(Combinations == i, 2)), 5);
        rwgh_score(i) = 1 / (sqrt(mean(best_res_i)) + 1.0);
    end
    norm_SWS  = (beta_SWS - min(beta_SWS)) / (max(beta_SWS) - min(beta_SWS) + 1e-6);
    norm_RWGH = (rwgh_score - min(rwgh_score)) / (max(rwgh_score) - min(rwgh_score) + 1e-6);
    Gateway_Score = 100 * (w_sws * norm_SWS + (1 - w_sws) * norm_RWGH);
    
    mean_gw_score = mean(Gateway_Score(Combinations), 2);
    Score_combo   = mean_gw_score - (sum_d_sq / C_dist) - k_res * sqrt(combo_residuals) + k_geom * M_eq_all;
    [~, best_c]   = max(Score_combo);
    
    top3_idx = Combinations(best_c, :)';
    sel_A    = Anchors(top3_idx, :);
    sel_d    = d_est(top3_idx);
    sel_w    = beta_SWS(top3_idx) + 1e-6;
    
    cost_prop = @(pos) sum(sel_w .* (sqrt((sel_A(:,1) - pos(1)).^2 + (sel_A(:,2) - pos(2)).^2) - sel_d).^2);
    pos_prop  = fminsearch(cost_prop, mean(sel_A, 1), opts);
    errors_all(m, 7) = norm(pos_prop - Node_True);
    
    if mod(m, 2000) == 0
        fprintf('  Đã hoàn thành %d / %d lần chạy (%.1f giây)\n', m, N_trials, toc);
    end
end

% ================= 3. THỐNG KÊ VÀ IN BẢNG BENCHMARK =================
mean_err = mean(errors_all, 1);
rmse_err = sqrt(mean(errors_all.^2, 1));
med_err  = median(errors_all, 1);
p90_err  = prctile(errors_all, 90, 1);

fprintf('\n=================================================================================================\n');
fprintf(' BẢNG SO SÁNH BENCHMARK YÊU CẦU 3 (7 PHƯƠNG PHÁP - 10.000 LẦN CHẠY CÙNG DỮ LIỆU)\n');
fprintf('=================================================================================================\n');
fprintf(' %-40s | Sai số TB |  RMSE   | Trung vị | P90 (m)\n', 'Phương pháp định vị');
fprintf('-------------------------------------------------------------------------------------------------\n');
for j = 1:num_methods
    fprintf(' %-40s | %7.3f m | %6.3fm | %6.3f m | %6.3f m\n', ...
        method_names{j}, mean_err(j), rmse_err(j), med_err(j), p90_err(j));
end
fprintf('=================================================================================================\n');

fprintf('\nSO SÁNH PHƯƠNG PHÁP ĐỀ XUẤT VỚI 6 PHƯƠNG PHÁP ĐÃ CÔNG BỐ:\n');
for j = 1:6
    diff_m = mean_err(j) - mean_err(7);
    diff_pct = (diff_m / mean_err(j)) * 100;
    if diff_m >= 0
        fprintf(' - So với %-38s: Giảm %6.3f m (%5.2f%%)\n', method_names{j}, diff_m, diff_pct);
    else
        fprintf(' - So với %-38s: Cao hơn %6.3f m (%5.2f%%)\n', method_names{j}, abs(diff_m), abs(diff_pct));
    end
end

% ================= 4. VẼ BIỂU ĐỒ SO SÁNH =================
figure('Name', 'Yêu cầu 3: Benchmark 7 phương pháp định vị', 'NumberTitle', 'off', 'Position', [80, 80, 1280, 500]);

subplot(1, 2, 1);
bar([mean_err', rmse_err']); grid on;
set(gca, 'XTickLabel', {'LLS', 'Min-Max', 'WCL', 'RWGH', 'SWS-WLS', 'Dist-WLS', 'Đề xuất'});
xtickangle(15);
ylabel('Sai số định vị (m)');
title('So sánh Sai số Trung bình & RMSE (10.000 lần)');
legend('Sai số Trung bình', 'RMSE', 'Location', 'northeast');

subplot(1, 2, 2); hold on; grid on;
colors = lines(num_methods);
for j = 1:num_methods
    [f_cdf, x_cdf] = ecdf(errors_all(:, j));
    if j == 7
        plot(x_cdf, f_cdf, 'Color', 'r', 'LineWidth', 2.5);
    else
        plot(x_cdf, f_cdf, 'Color', colors(j, :), 'LineWidth', 1.4, 'LineStyle', '--');
    end
end
xlim([0 35]); ylim([0 1]);
xlabel('Sai số định vị (m)'); ylabel('Xác suất tích lũy (CDF)');
title('Đường cong CDF so sánh hiệu năng (10.000 lần)');
legend(method_names, 'Location', 'southeast');

save('Exp3_Full_Benchmark_7Methods.mat', 'method_names', 'errors_all', 'mean_err', 'rmse_err', 'med_err', 'p90_err');