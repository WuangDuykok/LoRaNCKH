% MÔ PHỎNG ĐỊNH VỊ 10 ANCHORS (STATIC) 
% Thuật toán: SWS, RWGH, Quadratic Distance Penalty, Geometric Density (M_eq) & WLS
clear; clc; close all;

% ================= 1. CẤU HÌNH THÔNG SỐ VÀ MÔI TRƯỜNG =================
% Thông số truyền sóng (HTR)
A0_LOS = -68.47;      n_LOS = 2.06;      sigma_LOS = 3.67; 
A0_NLOS = -40.45;     n_NLOS = 3.63;     sigma_NLOS = 7.44; 
snr_threshold = 4.0; std_threshold = 5.0; skew_threshold = 0.45; 
num_packets = 10;      

% Cấu trúc Anchors lưới đối xứng (Grid Topology: 3 - 4 - 3)
Anchors = [
    10, 10;   60, 10;   110, 10;           % Hàng 1
    10, 60;   45, 60;   75, 60;   110, 60; % Hàng 2 (Trám vùng lõm)
    10, 110;  60, 110;  110, 110           % Hàng 3
];
num_total_anchors = size(Anchors, 1);

% Vật cản (Gây NLOS)
obs1_x = [30, 55, 55, 30]; obs1_y = [25, 25, 50, 50]; 
obs2_x = [65, 90, 90, 65]; obs2_y = [70, 70, 95, 95]; 

% Tọa độ thiết bị ngẫu nhiên (Tránh đặt quá sát mép ngoài lưới)
Node_True = [20 + 80*rand(), 20 + 80*rand()];

% Khởi tạo 120 tổ hợp
Combinations = nchoosek(1:num_total_anchors, 3);
num_combos = size(Combinations, 1);

% Khởi tạo mảng dữ liệu
mean_RSSI = zeros(num_total_anchors, 1); mean_SNR  = zeros(num_total_anchors, 1); 
std_RSSI  = zeros(num_total_anchors, 1); skew_RSSI = zeros(num_total_anchors, 1); 
kurt_RSSI = zeros(num_total_anchors, 1); PRR       = zeros(num_total_anchors, 1); 
d_est     = zeros(num_total_anchors, 1); beta_SWS  = zeros(num_total_anchors, 1);  
is_NLOS_actual = false(num_total_anchors, 1);

% ================= 2. TRÍCH XUẤT ĐẶC TRƯNG TÍN HIỆU & SWS =================
for i = 1:num_total_anchors
    d_true = norm(Anchors(i,:) - Node_True);
    ray_x = linspace(Node_True(1), Anchors(i,1), 20);
    ray_y = linspace(Node_True(2), Anchors(i,2), 20);
    
    % Kiểm tra tia sóng có xuyên qua vật cản không
    is_NLOS_actual(i) = any(inpolygon(ray_x, ray_y, obs1_x, obs1_y)) || any(inpolygon(ray_x, ray_y, obs2_x, obs2_y));
    
    rssi_burst = zeros(num_packets, 1); snr_burst = zeros(num_packets, 1);
    for p = 1:num_packets
        if is_NLOS_actual(i)
            rssi_burst(p) = A0_NLOS - 10 * n_NLOS * log10(d_true) + sigma_NLOS * randn() - abs(3.5 * randn());
            snr_burst(p) = -2.0 + 3 * randn();
        else
            rssi_burst(p) = A0_LOS - 10 * n_LOS * log10(d_true) + sigma_LOS * randn();
            snr_burst(p) = 8.0 - 0.05 * d_true + 2 * randn();
        end
    end
    
    valid_pkts = (rssi_burst > -112) & (snr_burst > -5.5);
    PRR(i) = max(sum(valid_pkts) / num_packets, 0.2);
    valid_rssi = rssi_burst(valid_pkts); if isempty(valid_rssi), valid_rssi = rssi_burst; end
    valid_snr = snr_burst(valid_pkts);   if isempty(valid_snr), valid_snr = snr_burst; end
    
    mean_RSSI(i) = mean(valid_rssi); mean_SNR(i) = mean(valid_snr);
    std_RSSI(i) = std(valid_rssi) + 1e-3;
    centered_rssi = valid_rssi - mean_RSSI(i);
    skew_RSSI(i) = mean(centered_rssi.^3) / (std_RSSI(i)^3);
    kurt_RSSI(i) = mean(centered_rssi.^4) / (std_RSSI(i)^4);
    
    % HTR Classifier
    if mean_SNR(i) < snr_threshold || std_RSSI(i) > std_threshold || abs(skew_RSSI(i)) > skew_threshold || PRR(i) < 0.8
        n_applied = n_NLOS; A0_applied = A0_NLOS;
    else
        n_applied = n_LOS; A0_applied = A0_LOS;
    end
    d_est(i) = 10^((A0_applied - mean_RSSI(i)) / (10 * n_applied));
    
    % Tính SWS
    J_i = exp(0.35*mean_SNR(i) - 0.45*std_RSSI(i) - 0.6*abs(skew_RSSI(i)) + 0.1*kurt_RSSI(i) - 0.015*d_est(i)) * (PRR(i)^2);
    beta_SWS(i) = log10(1 + J_i);
end

% ================= 3. ĐÁNH GIÁ ĐỒNG THUẬN HÌNH HỌC (RWGH) =================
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

% ================= 4. HÀM MỤC TIÊU LỰA CHỌN TỔ HỢP TỐI ƯU =================
norm_SWS  = (beta_SWS - min(beta_SWS)) / (max(beta_SWS) - min(beta_SWS) + 1e-6);
norm_RWGH = (rwgh_score - min(rwgh_score)) / (max(rwgh_score) - min(rwgh_score) + 1e-6);
Gateway_Score = 100 * (0.65 * norm_SWS + 0.35 * norm_RWGH);

combo_final_score = zeros(num_combos, 1);
for c = 1:num_combos
    idx = Combinations(c, :); A_sub = Anchors(idx, :); d_sub = d_est(idx);
    
    a = norm(A_sub(1,:) - A_sub(2,:));
    b = norm(A_sub(2,:) - A_sub(3,:));
    c_edge = norm(A_sub(3,:) - A_sub(1,:));
    
    s_half = (a + b + c_edge) / 2;
    area_tri = sqrt(s_half * (s_half - a) * (s_half - b) * (s_half - c_edge));
    
    if (a^2 + b^2 + c_edge^2) > 0
        M_eq = (4 * sqrt(3) * area_tri) / (a^2 + b^2 + c_edge^2);
    else
        M_eq = 0;
    end
    
    % Hình phạt cự ly bậc 2 (Quadratic Penalty): Loại bỏ triệt để các trạm ở xa
    dist_penalty = sum(d_sub.^2) / 500; 
    
    % Hàm chấm điểm tối ưu (Tín hiệu -> Khoảng cách gần -> Phần dư -> Hình học)
    combo_final_score(c) = mean(Gateway_Score(idx)) - dist_penalty - 0.5 * sqrt(combo_residuals(c)) + 2 * M_eq;
end

[~, best_combo_idx] = max(combo_final_score);
top3_idx = Combinations(best_combo_idx, :)';
sel_Anchors = Anchors(top3_idx, :); sel_d_est = d_est(top3_idx);

% ================= 5. TỐI ƯU HÓA TỌA ĐỘ VỚI WLS =================
sel_weights = (Gateway_Score(top3_idx) / 10).^2 + 1;
cost_func = @(pos) sum(sel_weights .* (sqrt((sel_Anchors(:,1) - pos(1)).^2 + (sel_Anchors(:,2) - pos(2)).^2) - sel_d_est).^2);
[Node_Est, ~] = fminsearch(cost_func, mean(sel_Anchors));
loc_error = norm(Node_Est - Node_True);

% ================= 6. XUẤT FILE BÁO CÁO & DỮ LIỆU TỰ ĐỘNG =================
fid = fopen('Simulation_Report.txt', 'w');
fprintf(fid, '======================================================================\n');
fprintf(fid, ' BÁO CÁO PHÂN TÍCH CHI TIẾT HỆ THỐNG ĐỊNH VỊ 10 ANCHORS\n');
fprintf(fid, '======================================================================\n\n');
fprintf(fid, '1. THÔNG TIN CHUNG\n');
fprintf(fid, '- Tọa độ thực tế: (%.2f, %.2f)\n', Node_True(1), Node_True(2));
fprintf(fid, '- Tọa độ ước lượng: (%.2f, %.2f)\n', Node_Est(1), Node_Est(2));
fprintf(fid, '- Sai số định vị: %.2f mét\n\n', loc_error);
fprintf(fid, '2. KẾT QUẢ ĐÁNH GIÁ CHẤT LƯỢNG 10 GATEWAYS\n');
fprintf(fid, 'Anchor | Trạng Thái | ASNR(dB) | SF/Std(dB) | PRR(%%) | SWS_Norm | RWGH_Norm | Điểm Tổng (65/35)\n');
fprintf(fid, '---------------------------------------------------------------------------------------------\n');
for i = 1:num_total_anchors
    env = 'LOS '; if is_NLOS_actual(i), env = 'NLOS'; end
    fprintf(fid, '  A%-2d  |   %s   |  %6.2f  |   %6.2f   |  %3.0f%% |  %.3f   |   %.3f   |   %6.2f\n', ...
        i, env, mean_SNR(i), std_RSSI(i), PRR(i)*100, norm_SWS(i), norm_RWGH(i), Gateway_Score(i));
end
fprintf(fid, '\n3. PHÂN TÍCH BỘ 3 ANCHORS TỐI ƯU (TOP 3)\n');
fprintf(fid, '- Các trạm được chọn: A%d, A%d, A%d\n', top3_idx(1), top3_idx(2), top3_idx(3));
fprintf(fid, '- Sai số phần dư của bộ 3 (Giao cắt hình học): %.2f mét\n', sqrt(combo_residuals(best_combo_idx)));
a_top = norm(sel_Anchors(1,:) - sel_Anchors(2,:));
b_top = norm(sel_Anchors(2,:) - sel_Anchors(3,:));
c_top = norm(sel_Anchors(3,:) - sel_Anchors(1,:));
s_top = (a_top + b_top + c_top)/2;
area_top = sqrt(s_top*(s_top-a_top)*(s_top-b_top)*(s_top-c_top));
M_eq_top = (4 * sqrt(3) * area_top) / (a_top^2 + b_top^2 + c_top^2);
fprintf(fid, '- Chỉ số Mật độ Hình học (M_eq) đạt được: %.3f (Càng gần 1 càng đều)\n', M_eq_top);
fclose(fid);
disp('=> Đã tự động tạo và lưu file báo cáo: Simulation_Report.txt');

save('Simulation_Data.mat');
disp('=> Đã lưu toàn bộ Workspace vào file: Simulation_Data.mat');

% ================= 7. VẼ ĐỒ THỊ TRỰC QUAN =================
figure('Name', 'Hệ thống định vị tối ưu', 'NumberTitle', 'off', 'Position', [100, 100, 800, 600]);
hold on; grid on; axis equal;
fill(obs1_x, obs1_y, [0.8 0.8 0.8], 'EdgeColor', 'k', 'LineWidth', 1.5);
fill(obs2_x, obs2_y, [0.8 0.8 0.8], 'EdgeColor', 'k', 'LineWidth', 1.5, 'HandleVisibility', 'off');
plot(Anchors(:,1), Anchors(:,2), 'b^', 'MarkerSize', 10, 'MarkerFaceColor', 'b');
for i = 1:num_total_anchors
    text(Anchors(i,1), Anchors(i,2)-4, sprintf('A%d', i), 'HorizontalAlignment', 'center', 'FontSize', 8, 'FontWeight', 'bold', 'Color', 'b');
end
for j = 1:3
    plot([Node_Est(1), sel_Anchors(j,1)], [Node_Est(2), sel_Anchors(j,2)], 'g-', 'LineWidth', 1.5);
end
plot(Node_True(1), Node_True(2), 'ro', 'MarkerSize', 9, 'MarkerFaceColor', 'r');
plot(Node_Est(1), Node_Est(2), 'ks', 'MarkerSize', 9, 'MarkerFaceColor', 'k');
legend('Vật cản', 'Anchors', 'Liên kết Top 3', 'Điểm thực tế', 'Điểm ước lượng', 'Location', 'best');
title(sprintf('Định vị tĩnh 10 Anchors (Quadratic Penalty + M_{eq}) - Sai số: %.2fm', loc_error));
xlabel('Trục X (m)'); ylabel('Trục Y (m)');
xlim([0 120]); ylim([0 120]); hold off;