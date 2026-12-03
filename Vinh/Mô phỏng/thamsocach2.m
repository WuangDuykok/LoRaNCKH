% YÊU CẦU 1 (CÁCH 2): TỐI ƯU TỶ LỆ TRỌNG SỐ - CHỌN TOP 3 VÀ DÙNG TRỌNG SỐ BETA_SWS
% - Bước chọn trạm: Lấy trực tiếp 3 Anchors có Gateway_Score cao nhất
% - Bước định vị WLS: Dùng trọng số beta_SWS gốc (Guvenc et al., 2008)
% - Dữ liệu: Cùng rng(42) và tham số LOS đã hiệu chỉnh để so sánh trực tiếp
clear; clc; close all;
rng(42); % Cố định hạt giống để sinh đúng 10.000 kịch bản giống file WLS 10 Anchors

% ================= 1. CẤU HÌNH THÔNG SỐ =================
N_trials = 10000;
w_list = 0.00 : 0.01 : 1.00; % 101 mức tỷ lệ (0%/100%, 1%/99%, ..., 100%/0%)
num_w = length(w_list);

% Thông số truyền sóng LOS (tinh chỉnh từ file đo thực tế)
A0_LOS = -67.77;
n_LOS  = 2.06;
sigma_LOS_shadow = 3.67;
sigma_LOS_burst  = 1.09;

% Thông số truyền sóng NLOS
A0_NLOS    = -40.45;
n_NLOS     = 3.63;
sigma_NLOS = 7.44;

% Ngưỡng phân loại HTR đã tinh chỉnh
snr_threshold  = 2.0;
std_threshold  = 3.0;
skew_threshold = 2.3;
num_packets    = 10;

% Cấu trúc lưới 10 Anchors đối xứng (3 - 4 - 3)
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

opts = optimset('Display', 'off', 'TolX', 1e-2, 'TolFun', 1e-2, 'MaxIter', 150);
errors_all = zeros(N_trials, num_w);

fprintf('Đang chạy mô phỏng Yêu cầu 1 - Cách 2 (%d lần lặp x %d mức tỷ lệ)...\n', N_trials, num_w);
tic;

% ================= 2. VÒNG LẶP MONTE CARLO =================
for m = 1:N_trials
    Node_True = [20 + 80*rand(), 20 + 80*rand()];
    
    d_est = zeros(num_total_anchors, 1);
    beta_SWS = zeros(num_total_anchors, 1);
    
    % Tạo dữ liệu tín hiệu dùng chung cho cả 101 mức ở lần chạy m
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
    
    % Tính điểm đồng thuận hình học RWGH dùng chung
    combo_residuals = zeros(num_combos, 1);
    for c = 1:num_combos
        idx = Combinations(c, :);
        A_sub = Anchors(idx, :); d_sub = d_est(idx);
        A_mat = 2 * [A_sub(1,1)-A_sub(3,1), A_sub(1,2)-A_sub(3,2); A_sub(2,1)-A_sub(3,1), A_sub(2,2)-A_sub(3,2)];
        p_vec = [d_sub(3)^2 - d_sub(1)^2 - A_sub(3,1)^2 + A_sub(1,1)^2 - A_sub(3,2)^2 + A_sub(1,2)^2;
                 d_sub(3)^2 - d_sub(2)^2 - A_sub(3,1)^2 + A_sub(2,1)^2 - A_sub(3,2)^2 + A_sub(2,2)^2];
        if abs(det(A_mat)) < 1e-2
            combo_residuals(c) = 1e5;
        else
            pos_ls = (A_mat' * A_mat + 1e-3 * eye(2)) \ (A_mat' * p_vec);
            combo_residuals(c) = sum((sqrt((A_sub(:,1) - pos_ls(1)).^2 + (A_sub(:,2) - pos_ls(2)).^2) - d_sub).^2) / 3;
        end
    end
    
    rwgh_score = zeros(num_total_anchors, 1);
    for i = 1:num_total_anchors
        best_res_i = mink(combo_residuals(any(Combinations == i, 2)), 5);
        rwgh_score(i) = 1 / (sqrt(mean(best_res_i)) + 1.0);
    end
    
    norm_SWS  = (beta_SWS - min(beta_SWS)) / (max(beta_SWS) - min(beta_SWS) + 1e-6);
    norm_RWGH = (rwgh_score - min(rwgh_score)) / (max(rwgh_score) - min(rwgh_score) + 1e-6);
    
    % Quét 101 mức tỷ lệ: Chọn Top 3 theo Gateway_Score, giải WLS bằng trọng số beta_SWS
    for k = 1:num_w
        w = w_list(k);
        Gateway_Score = 100 * (w * norm_SWS + (1 - w) * norm_RWGH);
        
        [~, sort_idx] = sort(Gateway_Score, 'descend');
        top3_idx = sort_idx(1:3);
        
        sel_Anchors = Anchors(top3_idx, :);
        sel_d_est   = d_est(top3_idx);
        sel_weights = beta_SWS(top3_idx) + 1e-6; % CÁCH 2: Dùng trực tiếp beta_SWS
        
        init_pos = sum(sel_Anchors .* sel_weights, 1) / sum(sel_weights);
        cost_func = @(pos) sum(sel_weights .* (sqrt((sel_Anchors(:,1) - pos(1)).^2 + (sel_Anchors(:,2) - pos(2)).^2) - sel_d_est).^2);
        Node_Est = fminsearch(cost_func, init_pos, opts);
        errors_all(m, k) = norm(Node_Est - Node_True);
    end
    
    if mod(m, 1000) == 0
        fprintf('  Đã hoàn thành %d / %d lần chạy (%.1f giây)\n', m, N_trials, toc);
    end
end

% ================= 3. THỐNG KÊ VÀ VẼ ĐỒ THỊ =================
mean_err = mean(errors_all, 1);
rmse_err = sqrt(mean(errors_all.^2, 1));
med_err  = median(errors_all, 1);

[min_mean, opt_idx] = min(mean_err);

fprintf('\n===========================================================================\n');
fprintf(' KẾT QUẢ YÊU CẦU 1 - CÁCH 2 (TOP 3 + TRỌNG SỐ BETA_SWS, 10.000 LẦN CHẠY)\n');
fprintf('===========================================================================\n');
fprintf('-> Tỷ lệ tối ưu nhất   : %.0f%% SWS / %.0f%% RWGH\n', w_list(opt_idx)*100, (1-w_list(opt_idx))*100);
fprintf('-> Sai số trung bình   : %.3f m | RMSE: %.3f m | Trung vị: %.3f m\n', min_mean, rmse_err(opt_idx), med_err(opt_idx));
fprintf('-> So với 100%% SWS     : %.3f m (Cải thiện: %.3f m)\n', mean_err(end), mean_err(end) - min_mean);
fprintf('-> So với 100%% RWGH    : %.3f m (Cải thiện: %.3f m)\n', mean_err(1), mean_err(1) - min_mean);
fprintf('===========================================================================\n');

[sorted_err, s_idx] = sort(mean_err);
fprintf('\nTOP 10 TỶ LỆ CÓ SAI SỐ TRUNG BÌNH THẤP NHẤT:\n');
fprintf(' Hạng | Tỷ lệ (SWS / RWGH) | Sai số TB (m) | RMSE (m) | Trung vị (m)\n');
fprintf('---------------------------------------------------------------------------\n');
for r = 1:10
    k = s_idx(r);
    fprintf('  %2d  |    %3.0f%% / %3.0f%%     |    %7.3f    | %7.3f  |   %7.3f\n', ...
        r, w_list(k)*100, (1-w_list(k))*100, mean_err(k), rmse_err(k), med_err(k));
end

figure('Name', 'Yêu cầu 1 - Cách 2: Top 3 + beta_SWS', 'NumberTitle', 'off');
plot(w_list*100, mean_err, '-b', 'LineWidth', 1.8); hold on; grid on;
plot(w_list(opt_idx)*100, min_mean, 'rp', 'MarkerSize', 14, 'MarkerFaceColor', 'r');
xlabel('Tỷ lệ trọng số SWS (%)'); ylabel('Sai số định vị trung bình (m)');
title('Sai số định vị theo tỷ lệ SWS/RWGH (Top 3 + beta\_SWS, 10.000 lần)');
legend('Sai số trung bình', sprintf('Tối ưu (%.0f%% SWS / %.0f%% RWGH: %.3fm)', w_list(opt_idx)*100, (1-w_list(opt_idx))*100, min_mean));
save('Exp1_Top3_Method2_Calibrated.mat', 'w_list', 'errors_all', 'mean_err', 'rmse_err', 'med_err');