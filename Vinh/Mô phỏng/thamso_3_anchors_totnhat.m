% YÊU CẦU 2: QUÉT ĐỒNG THỜI 33.201 TỔ HỢP THAM SỐ (C_dist, k_res, k_geom) - 10.000 LẦN
% - Tỷ lệ cố định từ Yêu cầu 1: 79% SWS / 21% RWGH
% - Trọng số WLS (Cách 2): Dùng trực tiếp beta_SWS
% - Tham số LOS và ngưỡng HTR: Đã hiệu chỉnh từ 12.000 mẫu đo thực tế
clear; clc; close all;
rng(42); % Cố định hạt giống ngẫu nhiên để đồng bộ dữ liệu với Yêu cầu 1

% ================= 1. CẤU HÌNH THÔNG SỐ =================
N_trials = 10000;
w_sws    = 0.79; % Tỷ lệ tối ưu chốt từ Yêu cầu 1 (79% SWS / 21% RWGH)

% Lưới tham số cần quét đồng thời
C_dist_list = [10 : 1 : 100, Inf]; % 21 mức (Inf = Không phạt cự ly)
k_res_list  = 0.0 : 0.1 : 5.0;         % 51 mức (bước 0.1)
k_geom_list = 0 : 1 : 30;              % 31 mức (bước 1)

% Tạo lưới 3 chiều gồm toàn bộ 33.201 tổ hợp tham số
[G_C, G_res, G_geom] = ndgrid(C_dist_list, k_res_list, k_geom_list);
inv_C_vec  = (1 ./ G_C(:))';    % 1 x 33201 (với Inf thì 1/Inf = 0)
k_res_vec  = G_res(:)';         % 1 x 33201
k_geom_vec = G_geom(:)';        % 1 x 33201
num_param_sets = length(inv_C_vec);

% Thông số truyền sóng LOS (đã hiệu chỉnh từ file Excel)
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

opts = optimset('Display', 'off', 'TolX', 1e-2, 'TolFun', 1e-2, 'MaxIter', 150);

% Biến tích lũy tổng sai số và tổng bình phương sai số (tiết kiệm RAM)
sum_err    = zeros(1, num_param_sets);
sum_sq_err = zeros(1, num_param_sets);

fprintf('Đang chạy Yêu cầu 2: %d lần lặp x %d tổ hợp tham số (3D Grid Search)...\n', N_trials, num_param_sets);
tic;

% ================= 2. VÒNG LẶP MONTE CARLO =================
for m = 1:N_trials
    Node_True = [20 + 80*rand(), 20 + 80*rand()];
    
    d_est = zeros(num_total_anchors, 1);
    beta_SWS = zeros(num_total_anchors, 1);
    
    % Tạo dữ liệu tín hiệu dùng chung cho tất cả 33.201 tổ hợp tham số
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
    
    % Tính phần dư RWGH và tổng bình phương khoảng cách cho 120 tổ hợp
    combo_residuals = zeros(num_combos, 1);
    sum_d_sq = zeros(num_combos, 1);
    for c = 1:num_combos
        idx = Combinations(c, :);
        A_sub = Anchors(idx, :); d_sub = d_est(idx);
        sum_d_sq(c) = sum(d_sub.^2);
        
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
    Gateway_Score = 100 * (w_sws * norm_SWS + (1 - w_sws) * norm_RWGH);
    
    % Vector hóa tính điểm cho toàn bộ 120 bộ ba x 33.201 bộ tham số
    mean_gw_score = mean(Gateway_Score(Combinations), 2);
    sqrt_res      = sqrt(combo_residuals);
    
    Score_Matrix = mean_gw_score - (sum_d_sq * inv_C_vec) - (sqrt_res * k_res_vec) + (M_eq_all * k_geom_vec);
    [~, best_combo_per_param] = max(Score_Matrix, [], 1);
    
    % Chỉ giải WLS cho các bộ ba chiến thắng duy nhất (Unique Winner Caching)
    unique_winners = unique(best_combo_per_param);
    err_cache = zeros(num_combos, 1);
    for u = unique_winners
        top3_idx = Combinations(u, :)';
        sel_A = Anchors(top3_idx, :);
        sel_d = d_est(top3_idx);
        sel_w = beta_SWS(top3_idx) + 1e-6; % Cách 2: Dùng trực tiếp beta_SWS
        
        init_pos = mean(sel_A, 1);
        cost_func = @(pos) sum(sel_w .* (sqrt((sel_A(:,1) - pos(1)).^2 + (sel_A(:,2) - pos(2)).^2) - sel_d).^2);
        Node_Est = fminsearch(cost_func, init_pos, opts);
        err_cache(u) = norm(Node_Est - Node_True);
    end
    
    % Ánh xạ sai số ngược về cho toàn bộ 33.201 bộ tham số và tích lũy
    trial_errors = err_cache(best_combo_per_param)';
    sum_err    = sum_err + trial_errors;
    sum_sq_err = sum_sq_err + trial_errors.^2;
    
    if mod(m, 1000) == 0
        fprintf('  Đã hoàn thành %d / %d lần chạy (%.1f giây)\n', m, N_trials, toc);
    end
end

% ================= 3. PHÂN TÍCH VÀ SO SÁNH KẾT QUẢ =================
mean_err_all = sum_err / N_trials;
rmse_err_all = sqrt(sum_sq_err / N_trials);

% Chuyển về mảng 3 chiều (21 x 51 x 31) để dễ tra cứu và vẽ đồ thị
Mean_3D = reshape(mean_err_all, size(G_C));
RMSE_3D = reshape(rmse_err_all, size(G_C));

% 3.1. Tìm bộ tham số tối ưu CÓ PHẠT CỰ LY (C_dist < Inf)
Mean_With = Mean_3D(1:end-1, :, :);
[min_with, idx_with] = min(Mean_With(:));
[iC_w, iR_w, iG_w] = ind2sub(size(Mean_With), idx_with);
rmse_with = RMSE_3D(iC_w, iR_w, iG_w);

% 3.2. Tìm bộ tham số tối ưu KHÔNG CÓ PHẠT CỰ LY (C_dist = Inf)
Mean_No = Mean_3D(end, :, :);
[min_no, idx_no] = min(Mean_No(:));
[~, iR_n, iG_n] = ind2sub(size(Mean_No), idx_no);
rmse_no = RMSE_3D(end, iR_n, iG_n);

fprintf('\n================================================================================\n');
fprintf(' KẾT QUẢ TỐI ƯU 3D GRID SEARCH (33.201 TỔ HỢP THAM SỐ - 10.000 LẦN CHẠY)\n');
fprintf('================================================================================\n');
fprintf('1. TỐI ƯU CÓ PHẠT CỰ LY:\n');
fprintf('   - Tham số tối ưu : C_dist = %.0f | k_res = %.1f | k_geom = %.0f\n', ...
    C_dist_list(iC_w), k_res_list(iR_w), k_geom_list(iG_w));
fprintf('   - Sai số TB      : %.3f m | RMSE: %.3f m\n\n', min_with, rmse_with);

fprintf('2. TỐI ƯU KHÔNG CÓ PHẠT CỰ LY (C_dist = Inf):\n');
fprintf('   - Tham số tối ưu : C_dist = Inf | k_res = %.1f | k_geom = %.0f\n', ...
    k_res_list(iR_n), k_geom_list(iG_n));
fprintf('   - Sai số TB      : %.3f m | RMSE: %.3f m\n\n', min_no, rmse_no);

fprintf('3. KẾT LUẬN VỀ PHẠT CỰ LY:\n');
if min_with < min_no
    fprintf('   => CÓ PHẠT CỰ LY tốt hơn, giảm được %.3f m sai số trung bình.\n', min_no - min_with);
else
    fprintf('   => KHÔNG PHẠT CỰ LY tốt hơn (hoặc tương đương), chênh lệch %.3f m.\n', min_with - min_no);
end
fprintf('================================================================================\n');

% In Top 10 bộ tham số tốt nhất toàn cục
[sorted_err, s_idx] = sort(mean_err_all);
fprintf('\nTOP 10 BỘ THAM SỐ TỐT NHẤT TOÀN CỤC:\n');
fprintf(' Hạng | C_dist | k_res | k_geom | Sai số TB (m) | RMSE (m)\n');
fprintf('------------------------------------------------------------\n');
for r = 1:10
    k = s_idx(r);
    c_val = G_C(k);
    if isinf(c_val), c_str = '  Inf '; else, c_str = sprintf('%6.0f', c_val); end
    fprintf('  %2d  | %s |  %4.1f |   %2.0f   |    %7.3f    | %7.3f\n', ...
        r, c_str, G_res(k), G_geom(k), mean_err_all(k), rmse_err_all(k));
end

% ================= 4. VẼ ĐỒ THỊ ĐỘ NHẠY TỪNG THAM SỐ =================
% Lấy lát cắt đi qua điểm tối ưu toàn cục
[~, best_global_idx] = min(mean_err_all);
[iC_opt, iR_opt, iG_opt] = ind2sub(size(Mean_3D), best_global_idx);

figure('Name', 'Yêu cầu 2: Độ nhạy của 3 tham số tại điểm tối ưu', 'NumberTitle', 'off', 'Position', [100, 100, 1200, 380]);

subplot(1,3,1);
plot(C_dist_list(1:end-1), squeeze(Mean_3D(1:end-1, iR_opt, iG_opt)), '-bo', 'LineWidth', 1.5); hold on; grid on;
yline(Mean_3D(end, iR_opt, iG_opt), '--r', 'LineWidth', 1.5);
xlabel('C_{dist}'); ylabel('Sai số TB (m)');
title(sprintf('Ảnh hưởng C_{dist} (k_{res}=%.1f, k_{geom}=%.0f)', k_res_list(iR_opt), k_geom_list(iG_opt)));
legend('Có phạt cự ly', 'Không phạt (Inf)', 'Location', 'best');

subplot(1,3,2);
plot(k_res_list, squeeze(Mean_3D(iC_opt, :, iG_opt)), '-go', 'LineWidth', 1.5); grid on;
xlabel('k_{res}'); ylabel('Sai số TB (m)');
title(sprintf('Ảnh hưởng k_{res} (C_{dist}=%.0f, k_{geom}=%.0f)', C_dist_list(iC_opt), k_geom_list(iG_opt)));

subplot(1,3,3);
plot(k_geom_list, squeeze(Mean_3D(iC_opt, iR_opt, :)), '-mo', 'LineWidth', 1.5); grid on;
xlabel('k_{geom}'); ylabel('Sai số TB (m)');
title(sprintf('Ảnh hưởng k_{geom} (C_{dist}=%.0f, k_{res}=%.1f)', C_dist_list(iC_opt), k_res_list(iR_opt)));

save('Exp2_Full_GridSearch_3D.mat', 'C_dist_list', 'k_res_list', 'k_geom_list', 'Mean_3D', 'RMSE_3D');