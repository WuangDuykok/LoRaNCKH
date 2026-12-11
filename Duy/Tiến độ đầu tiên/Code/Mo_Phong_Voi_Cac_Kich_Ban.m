function results = mo_phong_dinh_vi_lora_433(scenarioId, nRuns, drawPlots, outputDir, seedBase)
% MÔ PHỎNG ĐỊNH VỊ 2D LoRa 433 MHz VỚI BỐN NEO Ở BỐN GÓC.
%   R = mo_phong_dinh_vi_lora_433(1, 30, true) % Hiện đồ thị và xuất PNG
%   R = mo_phong_dinh_vi_lora_433(0, 30, false, 'ket_qua_lora') % Xuất cả 6
%   R = mo_phong_dinh_vi_lora_433(0, 30, false) % Chỉ tính và in chỉ số
% Tham số thứ năm là seed cơ sở để đổi dãy vị trí và dữ liệu giả lập.
% Một vị trí ngẫu nhiên cho mỗi lượt. Nút đứng yên trong lượt đo.
% Tần số 433 MHz là bối cảnh thiết kế. Các hệ số kênh đều là giả định.
% Không cần Communications Toolbox hay Statistics and Machine Learning Toolbox.

if nargin < 1 || isempty(scenarioId), scenarioId = 1; end
if nargin < 2 || isempty(nRuns), nRuns = 30; end
if nargin < 3 || isempty(drawPlots), drawPlots = true; end
validateattributes(scenarioId, {'numeric'}, {'scalar', 'integer', '>=', 0, '<=', 6});
validateattributes(nRuns, {'numeric'}, {'scalar', 'integer', 'positive', 'finite'});
validateattributes(drawPlots, {'logical', 'numeric'}, {'scalar', 'binary'});
if nargin < 5 || isempty(seedBase), seedBase = 433000; end
validateattributes(seedBase, {'numeric'}, {'scalar', 'integer', 'nonnegative', '<=', 2^32 - 1 - nRuns});
if nargin < 4
    outputDir = '';
    if drawPlots, outputDir = 'ket_qua_lora'; end
end
if isstring(outputDir) && isscalar(outputDir), outputDir = char(outputDir); end
assert(ischar(outputDir) && (isempty(outputDir) || isrow(outputDir)), ...
    'outputDir phải là tên thư mục hoặc chuỗi rỗng.');
exportImages = ~isempty(outputDir);
if exportImages && exist(outputDir, 'dir') ~= 7
    [created, message] = mkdir(outputDir);
    assert(created, 'Không tạo được thư mục ảnh: %s', message);
end
renderFigures = drawPlots || exportImages;

ids = scenarioId;
if scenarioId == 0, ids = 1:6; end
originalRng = rng;
restoreRng = onCleanup(@() rng(originalRng)); %#ok<NASGU>
methods = {'RSSI/SNR + OLS', 'Kalman + OLS', 'Kalman + GN đều', 'Thích nghi + OLS', ...
    'Thích nghi + WLS', 'Thích nghi + GN đều', 'Thích nghi + WLS-GN'};

fprintf('MÔ PHỎNG | LoRa 433 MHz | %.0f lượt trên mỗi kịch bản | Seed %.0f\n', nRuns, seedBase);
for index = 1:numel(ids)
    id = ids(index);
    cfg = scenarioConfig(id);
    errors = nan(cfg.steps, numel(methods), nRuns);
    targetPositions = nan(nRuns, 2);
    receivedCount = zeros(cfg.steps, nRuns);
    blockedFraction = zeros(nRuns, 1);

    for run = 1:nRuns
        rng(seedBase + run, 'twister');
        logData = generateMeasurements(cfg);
        [positions, alphaEstimated, losScore] = locateTarget(logData.rssi, ...
            logData.snr, logData.calRssi, logData.calSnr, cfg);

        % Chỉ khối đánh giá đọc tọa độ và trạng thái che khuất thật.
        delta = bsxfun(@minus, positions, logData.target);
        errors(:, :, run) = reshape(sqrt(sum(delta.^2, 2)), cfg.steps, []);
        targetPositions(run, :) = logData.target;
        receivedCount(:, run) = sum(isfinite(logData.rssi), 2);
        blockedFraction(run) = mean(logData.blocked(:));
        if run == 1
            example = struct('target', logData.target, 'positions', positions, ...
                'alphaTrue', logData.alphaTrue, 'alphaEstimated', alphaEstimated, ...
                'losScore', losScore, 'blocked', logData.blocked, ...
                'received', isfinite(logData.rssi), 'rssi', logData.rssi, ...
                'snr', logData.snr, 'people', logData.people);
            example.step = selectSnapshot(example, id == 6);
        end
    end

    metrics = summarizeErrors(errors, methods, cfg.errorGoal);
    item = struct('id', id, 'name', cfg.name, 'config', cfg, 'seed_base', seedBase, 'metrics', metrics, ...
        'error_m', errors, 'target_xy_m', targetPositions, 'received_anchor_count', receivedCount, ...
        'blocked_link_fraction', mean(blockedFraction), 'example', example);
    results(index) = item; %#ok<AGROW>
    printSummary(item);
    if renderFigures
        fig = drawScenario(item, drawPlots);
        finishFigure(fig, drawPlots, outputDir, sprintf('kich_ban_%02d.png', id));
        diagFig = drawDiagnostics(item, drawPlots);
        finishFigure(diagFig, drawPlots, outputDir, sprintf('chan_doan_%02d.png', id));
    end
end
if renderFigures && numel(results) > 1
    overview = drawOverview(results, drawPlots);
    finishFigure(overview, drawPlots, outputDir, 'mat_bang_6_kich_ban.png');
    summary = drawComparison(results, drawPlots);
    finishFigure(summary, drawPlots, outputDir, 'so_sanh_6_kich_ban.png');
end
if exportImages
    fprintf('\nĐã xuất ảnh PNG vào thư mục %s\n', outputDir);
end
end

function cfg = scenarioConfig(id)
% Các tham số để khảo sát độ nhạy. Khoảng cách tính bằng mét, công suất dBm.
cfg.id = id;
cfg.area = 20;
cfg.steps = 160;
cfg.anchors = [0, 0; 20, 0; 20, 20; 0, 20];
cfg.margin = 1;            % Khoảng lùi nhỏ nhất của nút với biên khu vực (m)
cfg.edgeDepth = Inf;       % Giới hạn khoảng cách tới biên ở kịch bản gần mép (m)
cfg.wallLinkRange = [1, 3]; % Số liên kết qua vật cản cố định để chọn vị trí nút
cfg.errorGoal = 5;         % Ngưỡng phân tích minh họa (m)
cfg.walls = [7, 6, 1.4, 8; 12, 11, 4.5, 1.5]; % [x, y, rộng, cao] trên mặt bằng
cfg.nPeople = 5;
cfg.bodyRadius = 0.45;      % Bán kính chắn đường truyền mô phỏng
cfg.d0 = 1;
cfg.p0 = -52;
cfg.alphaFixed = 2.10;
cfg.alphaDrift = 0.30;
cfg.wallLoss = 9;
cfg.personLoss = 5.5;
cfg.trueWallDeltaAlpha = 0.35;
cfg.nominalNoise = -104;
cfg.snrThreshold = -7.5;   % Tâm đường cong thu gói giả lập, đơn vị dB
cfg.packetDrop = 0.02;
cfg.calEvery = 10;         % Khoảng cách giữa hai lượt CAL, theo số gói mục tiêu
cfg.beta = 0.8;
cfg.Q = 0.08;
cfg.window = 7;
cfg.deltaAlphaNlos = 0.50; % Tham số ước lượng, không lấy từ trạng thái kênh thật
cfg.bNlos = -7;
cfg.cv = 0.5;
cfg.losWeights = [0.40, 0.35, 0.25]; % SNR, độ ổn định, độ nhất quán

switch id
    case 1
        cfg.name = 'Ngoài trời có vật cản và người qua lại';
        cfg.shortName = 'Vật cản và người qua lại';
    case 2
        cfg.name = 'Khu vực thông thoáng, LOS';
        cfg.shortName = 'Thông thoáng';
        cfg.walls = zeros(0, 4);
        cfg.wallLinkRange = [0, 0];
        cfg.nPeople = 0;
        cfg.alphaDrift = 0;
    case 3
        cfg.name = 'Che khuất ngắn hạn do người qua lại';
        cfg.shortName = 'Người qua lại';
        cfg.walls = zeros(0, 4);
        cfg.wallLinkRange = [0, 0];
        cfg.nPeople = 10;
        cfg.alphaDrift = 0;
    case 4
        cfg.name = 'Nhiều liên kết bị che khuất mạnh';
        cfg.shortName = 'Che khuất mạnh';
        cfg.walls = [6, 6, 1.4, 8; 11, 7, 4.5, 1.3; 10, 12, 1.3, 3];
        cfg.wallLinkRange = [2, 3];
        cfg.nPeople = 8;
        cfg.wallLoss = 14;
        cfg.packetDrop = 0.05;
    case 5
        cfg.name = 'Nút mục tiêu gần mép vùng khảo sát, LOS';
        cfg.shortName = 'Nút gần mép';
        cfg.walls = zeros(0, 4);
        cfg.wallLinkRange = [0, 0];
        cfg.nPeople = 0;
        cfg.alphaDrift = 0;
        cfg.edgeDepth = 3;
    case 6
        cfg.name = 'Vật cản, người qua lại và mất gói cao';
        cfg.shortName = 'Mất gói cao';
        cfg.packetDrop = 0.30;
end

% Neo 1 phát CAL tới các neo còn lại. Chọn trước các liên kết tránh vật cản cố định.
nAnchors = size(cfg.anchors, 1);
cfg.calReceivers = [];
for i = 2:nAnchors
    linkLength = norm(cfg.anchors(i, :) - cfg.anchors(1, :));
    if linkLength > 2 * cfg.d0 && countWalls(cfg.anchors(1, :), cfg.anchors(i, :), cfg.walls) == 0
        cfg.calReceivers(end + 1) = i; %#ok<AGROW>
    end
end
end

function target = sampleTarget(cfg)
for attempt = 1:2000
    target = cfg.margin + (cfg.area - 2 * cfg.margin) * rand(1, 2);
    if min([target, cfg.area - target]) > cfg.edgeDepth, continue; end

    lower = cfg.walls(:, 1:2);
    upper = lower + cfg.walls(:, 3:4);
    insideWall = any(all(bsxfun(@ge, target, lower) & bsxfun(@le, target, upper), 2));
    if insideWall, continue; end

    wallLinks = 0;
    for i = 1:size(cfg.anchors, 1)
        wallLinks = wallLinks + (countWalls(target, cfg.anchors(i, :), cfg.walls) > 0);
    end
    if wallLinks >= cfg.wallLinkRange(1) && wallLinks <= cfg.wallLinkRange(2), return; end
end
error('Không tìm được vị trí nút thỏa hình học. Kiểm tra walls và wallLinkRange.');
end

function logData = generateMeasurements(cfg)
n = size(cfg.anchors, 1);
steps = cfg.steps;
target = sampleTarget(cfg);
time = (0:steps-1)' / (steps-1);
alphaTrue = cfg.alphaFixed + 0.10 * randn + ...
    cfg.alphaDrift * sin(2 * pi * time + 2 * pi * rand);

start = cfg.area * rand(cfg.nPeople, 2);
directions = 2 * pi * rand(cfg.nPeople, 1);
speed = 0.55 + 0.60 * rand(cfg.nPeople, 1);  % m trên mỗi bước lấy mẫu
velocity = bsxfun(@times, [cos(directions), sin(directions)], speed);
receiverOffset = 0.9 * randn(1, n);
noiseOffset = 2 * randn(1, n);
shadow = zeros(1, n);

rssi = nan(steps, n);
snr = nan(steps, n);
calRssi = nan(steps, n);
calSnr = nan(steps, n);
blocked = false(steps, n);
people = zeros(cfg.nPeople, 2, steps);
for k = 1:steps
    % Phản xạ tại biên giúp đường đi của người liên tục trong vùng khảo sát.
    walk = mod(start + (k-1) * velocity, 2 * cfg.area);
    people(:, :, k) = cfg.area - abs(cfg.area - walk);
    walkers = people(:, :, k);
    shadow = 0.72 * shadow + 1.2 * randn(1, n);
    floorNow = cfg.nominalNoise + noiseOffset + 1.2 * randn(1, n);

    % Sinh gói mục tiêu và gói CAL ở hai thời điểm phát riêng trong mỗi bước.
    for i = 1:n
        a = cfg.anchors(i, :);
        [rssi(k, i), snr(k, i), blocked(k, i)] = radioPacket(target, a, ...
            walkers, alphaTrue(k), receiverOffset(i) + shadow(i), floorNow(i), cfg);
    end
    if mod(k-1, cfg.calEvery) == 0
        for i = cfg.calReceivers
            [calRssi(k, i), calSnr(k, i)] = radioPacket(cfg.anchors(1, :), ...
                cfg.anchors(i, :), walkers, alphaTrue(k), receiverOffset(i) + 0.8 * randn, ...
                floorNow(i), cfg);
        end
    end
end
logData = struct('target', target, 'alphaTrue', alphaTrue, 'rssi', rssi, 'snr', snr, ...
    'calRssi', calRssi, 'calSnr', calSnr, 'blocked', blocked, 'people', people);
end

function [rssi, snr, blocked] = radioPacket(tx, rx, walkers, alpha, offset, noiseFloor, cfg)
walls = countWalls(tx, rx, cfg.walls);
body = personOnLink(tx, rx, walkers, cfg.bodyRadius);
blocked = walls > 0 || body;
logDistance = log10(max(norm(tx - rx), cfg.d0) / cfg.d0);
power = cfg.p0 - 10 * (alpha + cfg.trueWallDeltaAlpha * (walls > 0)) * logDistance ...
    - cfg.wallLoss * walls - cfg.personLoss * body + offset;
snr = power - noiseFloor + 0.9 * randn;

% Đường cong thu gói giả lập. RSSI dưới nền nhiễu được mô phỏng theo quy ước bù SNR.
probReceive = (1 - cfg.packetDrop) / (1 + exp(-(snr - cfg.snrThreshold) / 1.7));
rssi = power - min(snr, 0) + (1.1 + 0.8 * blocked) * randn;
if rand >= probReceive
    rssi = NaN;
    snr = NaN;
end
end

function walls = countWalls(a, b, rectangles)
walls = 0;
direction = b - a;
for row = 1:size(rectangles, 1)
    lower = rectangles(row, 1:2);
    upper = lower + rectangles(row, 3:4);
    tEnter = 0;
    tExit = 1;
    for dim = 1:2
        if abs(direction(dim)) < 1e-12
            if a(dim) < lower(dim) || a(dim) > upper(dim)
                tExit = -1;
            end
        else
            t = ([lower(dim), upper(dim)] - a(dim)) / direction(dim);
            tEnter = max(tEnter, min(t));
            tExit = min(tExit, max(t));
        end
    end
    walls = walls + (tEnter <= tExit);
end
end

function blocked = personOnLink(a, b, walkers, radius)
if isempty(walkers)
    blocked = false;
    return;
end
v = b - a;
fromA = bsxfun(@minus, walkers, a);
t = min(1, max(0, (fromA * v.') / max(dot(v, v), eps)));
offset = fromA - t * v;
blocked = any(sum(offset.^2, 2) <= radius^2);
end

function [positions, alphaHistory, pHistory] = locateTarget(rssiData, snrData, calRssi, calSnr, cfg)
% Chỉ đọc RSSI, SNR và tọa độ đã biết của trạm neo. Xử lý nhân quả từng gói.
% Thay các đặc trưng hoặc hệ số tại đây nếu đã có công thức p_LOS khác.
n = size(cfg.anchors, 1);
steps = size(rssiData, 1);
positions = nan(steps, 2, 7);
alphaHistory = nan(steps, 1);
pHistory = nan(steps, n);
alphaEnv = cfg.alphaFixed;
filtered = nan(1, n);
P = 4 * ones(1, n);
lastSeen = zeros(1, n);
window = nan(cfg.window, n);
nextSlot = ones(1, n);
referenceDistance = sqrt(sum(bsxfun(@minus, cfg.anchors, cfg.anchors(1, :)).^2, 2)).';

for k = 1:steps
    cal = cfg.calReceivers(isfinite(calRssi(k, cfg.calReceivers)));
    if ~isempty(cal)
        calPower = calRssi(k, cal) + min(0, calSnr(k, cal));
        direct = (cfg.p0 - calPower) ./ (10 * log10(referenceDistance(cal) / cfg.d0));
        direct = direct(direct >= 0.8 & direct <= 4.5);
        if ~isempty(direct)
            alphaEnv = cfg.beta * alphaEnv + (1 - cfg.beta) * median(direct);
        end
    end
    alphaHistory(k) = alphaEnv;

    active = find(isfinite(rssiData(k, :)));
    snr = snrData(k, active);
    power = rssiData(k, active) + min(0, snr);
    powerVariance = zeros(1, numel(active));
    for j = 1:numel(active)
        i = active(j);
        window(nextSlot(i), i) = power(j);
        nextSlot(i) = mod(nextSlot(i), cfg.window) + 1;
        samples = window(isfinite(window(:, i)), i);
        powerVariance(j) = var(samples);

        if lastSeen(i) == 0
            filtered(i) = power(j);
        else
            predictedP = P(i) + cfg.Q * (k - lastSeen(i));
            R = min(36, max(1, powerVariance(j) + 1));
            gain = predictedP / (predictedP + R);
            filtered(i) = filtered(i) + gain * (power(j) - filtered(i));
            P(i) = (1 - gain) * predictedP;
        end
        lastSeen(i) = k;
    end

    snrScore = min(1, max(0, (snr + 5) / 25));
    stabilityScore = exp(-powerVariance / 16);
    snrShortfall = max(0, filtered(active) - cfg.nominalNoise - snr);
    consistencyScore = exp(-snrShortfall / 7);
    p = cfg.losWeights * [snrScore; stabilityScore; consistencyScore];
    p = min(1, max(0.05, p));
    pHistory(k, active) = p;
    if numel(active) < 3, continue; end

    a = cfg.anchors(active, :);
    dRaw = cfg.d0 * 10.^((cfg.p0 - power) / (10 * cfg.alphaFixed));
    dFiltered = cfg.d0 * 10.^((cfg.p0 - filtered(active)) / (10 * cfg.alphaFixed));
    branchAlpha = alphaEnv + (1 - p) * cfg.deltaAlphaNlos;
    branchBias = (1 - p) * cfg.bNlos;
    dAdapt = cfg.d0 * 10.^((cfg.p0 - filtered(active) + branchBias) ./ (10 * branchAlpha));
    weight = p.^2 ./ (max(dAdapt, 1).^2 .* (1 + cfg.cv * powerVariance));

    uniform = ones(size(weight));
    positions(k, :, 1) = linearPosition(a, dRaw, uniform, 1);
    filteredOls = linearPosition(a, dFiltered, uniform, 1);
    positions(k, :, 2) = filteredOls;
    positions(k, :, 3) = refinePosition(a, dFiltered, uniform, filteredOls);
    positions(k, :, 4) = linearPosition(a, dAdapt, uniform, 1);
    [~, reference] = max(weight);
    initial = linearPosition(a, dAdapt, weight, reference);
    positions(k, :, 5) = initial;
    % Bắt đầu từ cùng nghiệm WLS, chỉ thay trọng số của hàm mục tiêu phi tuyến.
    positions(k, :, 6) = refinePosition(a, dAdapt, uniform, initial);
    positions(k, :, 7) = refinePosition(a, dAdapt, weight, initial);
end
end

function position = linearPosition(anchors, distance, weight, reference)
keep = (1:size(anchors, 1)) ~= reference;
A = 2 * bsxfun(@minus, anchors(keep, :), anchors(reference, :));
squareNorm = sum(anchors.^2, 2);
b = squareNorm(keep) - squareNorm(reference) - distance(keep).'.^2 + distance(reference)^2;

% Trọng số cho các phương trình đã trừ chung trạm tham chiếu.
rowWeight = weight(keep) * weight(reference) ./ (weight(keep) + weight(reference));
scale = sqrt(rowWeight(:));
scaledA = bsxfun(@times, A, scale);
position = [NaN, NaN];
if rank(scaledA) == 2
    position = (scaledA \ (scale .* b)).';
end
end

function position = refinePosition(anchors, distance, weight, position)
if any(~isfinite(position)), return; end
damping = 1e-4;
weight = weight(:) / mean(weight);
distance = distance(:);
for k = 1:12
    offset = bsxfun(@minus, position, anchors);
    range = sqrt(sum(offset.^2, 2));
    J = bsxfun(@rdivide, offset, max(range, 1e-9));
    residual = range - distance;
    H = J.' * bsxfun(@times, J, weight);
    gradient = J.' * (weight .* residual);
    step = -(H + damping * eye(2)) \ gradient;
    candidate = position + step.';
    candidateRange = sqrt(sum(bsxfun(@minus, candidate, anchors).^2, 2));
    if sum(weight .* (candidateRange - distance).^2) <= sum(weight .* residual.^2)
        position = candidate;
        if norm(step) < 1e-4, break; end
        damping = max(1e-8, damping / 2);
    else
        damping = 10 * damping;
    end
end
end

function step = selectSnapshot(example, showLoss)
% Chọn gói gần giữa lượt theo trạng thái kênh và số neo nhận được.
% Không dùng độ lớn sai số để chọn gói minh họa.
steps = size(example.blocked, 1);
indices = (1:steps).';
received = sum(example.received, 2);
usable = received >= 3;
mixed = any(example.blocked, 2) & any(~example.blocked, 2);
candidates = indices(usable & mixed);
if showLoss && any(usable & mixed & received == 3)
    candidates = indices(usable & mixed & received == 3);
end
if isempty(candidates), candidates = indices(usable); end
if isempty(candidates), candidates = indices; end
[~, i] = min(abs(candidates - ceil(steps / 2)));
step = candidates(i);
end

function metrics = summarizeErrors(errors, methods, errorGoal)
shared = reshape(all(isfinite(errors), 2), [], 1);
for m = 1:numel(methods)
    allErrors = reshape(errors(:, m, :), [], 1);
    valid = isfinite(allErrors);
    e = sort(allErrors(valid));
    metrics(m).method = methods{m}; %#ok<AGROW>
    metrics(m).coverage_pct = 100 * mean(valid);
    % Một gói mất hoặc sai số lớn hơn ngưỡng đều không đạt yêu cầu.
    metrics(m).within_goal_pct = 100 * mean(valid & allErrors <= errorGoal);
    metrics(m).mae_m = mean(e);
    metrics(m).rmse_m = sqrt(mean(e.^2));
    metrics(m).shared_rmse_m = sqrt(mean(allErrors(shared).^2));
    if isempty(e)
        metrics(m).p90_m = NaN;
    else
        metrics(m).p90_m = e(ceil(0.90 * numel(e)));
    end
end
end

function printSummary(result)
fprintf('\nKịch bản %d | %s\n', result.id, result.name);
goal = result.config.errorGoal;
fprintf('Liên kết bị che khuất: %.1f%% | Gói có >=3 neo: %.1f%%\n', ...
    100 * result.blocked_link_fraction, 100 * mean(result.received_anchor_count(:) >= 3));
fprintf('%-4s %9s %9s %9s %10s %13s %13s  %s\n', 'Ma', 'MAE (m)', 'RMSE (m)', ...
    'P90 (m)', 'Co (%)', sprintf('<=%g m (%%)', goal), 'RMSE chung', 'Phương pháp');
for j = 1:numel(result.metrics)
    m = result.metrics(j);
    fprintf('M%-3d %9.2f %9.2f %9.2f %10.1f %13.1f %13.2f  %s\n', j, ...
        m.mae_m, m.rmse_m, m.p90_m, m.coverage_pct, m.within_goal_pct, m.shared_rmse_m, m.method);
end
ex = result.example;
estimate = ex.positions(ex.step, :, end);
fprintf('Ảnh minh họa | Lượt 1, gói %d | Nút thật (%.2f, %.2f) m | M7 (%.2f, %.2f) m\n', ...
    ex.step, ex.target(1), ex.target(2), estimate(1), estimate(2));
channelNames = {'LOS', 'NLOS'};
for i = 1:size(result.config.anchors, 1)
    state = channelNames{1 + ex.blocked(ex.step, i)};
    if ex.received(ex.step, i)
        fprintf('  A%d %s | RSSI %.1f dBm | SNR %.1f dB | Điểm LOS %.2f\n', i, state, ...
            ex.rssi(ex.step, i), ex.snr(ex.step, i), ex.losScore(ex.step, i));
    else
        fprintf('  A%d %s | mất gói\n', i, state);
    end
end
end

function fig = newFigure(name, drawPlots, dimensions)
visibility = 'off';
if drawPlots, visibility = 'on'; end
fig = figure('Name', name, 'Color', 'w', 'Visible', visibility, ...
    'Position', [60, 60, dimensions], 'PaperPositionMode', 'auto', ...
    'DefaultAxesFontSize', 10, 'DefaultTextFontSize', 10);
end

function finishFigure(fig, drawPlots, outputDir, filename)
if ~isempty(outputDir)
    device = '-dpng';
    if exist('OCTAVE_VERSION', 'builtin') && strcmp(graphics_toolkit(fig), 'gnuplot')
        device = '-dpngcairo';
    end
    print(fig, fullfile(outputDir, filename), device, '-r125');
end
if ~drawPlots, close(fig); end
end

function fig = drawScenario(result, drawPlots)
fig = newFigure(sprintf('Kịch bản %d | %s', result.id, result.name), drawPlots, [1250, 890]);

subplot(2, 2, 1);
drawMap(result, false);

subplot(2, 2, 2);
drawEstimateCloud(result);

subplot(2, 2, 3);
hold on;
methodIds = [3, 5, 6, 7];
methodColors = [0.42, 0.45, 0.49; 0.83, 0.43, 0.10; 0.56, 0.32, 0.62; 0.02, 0.40, 0.68];
curves = cell(1, numel(methodIds));
for i = 1:numel(methodIds)
    e = reshape(result.error_m(:, methodIds(i), :), [], 1);
    e = sort(e(isfinite(e)));
    curves{i} = plot(max(e, 1e-3), (1:numel(e)) / max(1, numel(e)), ...
        'Color', methodColors(i, :), 'LineWidth', 1.5);
end
set(gca, 'XScale', 'log');
legend([curves{:}], {'M3 cố định, GN đều', 'M5 thích nghi, WLS', ...
    'M6 thích nghi, GN đều', 'M7 thích nghi, WLS-GN'}, 'Location', 'southeast', 'FontSize', 8);
xlabel('Sai số vị trí (m, trục log)'); ylabel('Tỷ lệ tích lũy');
title('(c) Phân bố sai số trên các gói có nghiệm'); ylim([0, 1]); grid on;

subplot(2, 2, 4);
m6 = result.error_m(:, 6, 1);
m7 = result.error_m(:, 7, 1);
plot(m6, '-', 'Color', methodColors(3, :), 'LineWidth', 1); hold on;
plot(m7, '-', 'Color', methodColors(4, :), 'LineWidth', 1.4);
plot([1, result.config.steps], result.config.errorGoal * [1, 1], '--', 'Color', [0.30, 0.30, 0.30]);
legend({'M6', 'M7', sprintf('Ngưỡng %g m', result.config.errorGoal)}, ...
    'Location', 'northeast', 'FontSize', 8);
xlabel('Số thứ tự gói phát'); ylabel('Sai số vị trí (m)');
title('(d) Sai số theo gói | lượt 1');
xlim([1, result.config.steps]); grid on;
end

function drawMap(result, compact)
cfg = result.config;
ex = result.example;
step = ex.step;
target = ex.target;
estimate = ex.positions(step, :, end);
wallColor = [0.75, 0.77, 0.81];
losColor = [0.02, 0.52, 0.50];
nlosColor = [0.80, 0.30, 0.12];
estimateColor = [0.07, 0.31, 0.65];

hold on;
axis equal;
xlim([-1.4, cfg.area + 1.4]); ylim([-1.4, cfg.area + 1.4]);
set(gca, 'XTick', 0:5:cfg.area, 'YTick', 0:5:cfg.area, 'Box', 'on', 'Layer', 'top');
rectangle('Position', [0, 0, cfg.area, cfg.area], 'EdgeColor', [0.63, 0.67, 0.72]);
for i = 1:size(cfg.walls, 1)
    rectangle('Position', cfg.walls(i, :), 'FaceColor', wallColor, 'EdgeColor', [0.36, 0.39, 0.45]);
    center = cfg.walls(i, 1:2) + cfg.walls(i, 3:4) / 2;
    text(center(1), center(2), sprintf('V%d', i), 'HorizontalAlignment', 'center', 'FontSize', 8);
end
walkers = ex.people(:, :, step);
for i = 1:size(walkers, 1)
    diameter = 2 * cfg.bodyRadius;
    rectangle('Position', [walkers(i, :) - cfg.bodyRadius, diameter, diameter], ...
        'Curvature', [1, 1], 'FaceColor', [0.89, 0.75, 0.42], 'EdgeColor', [0.52, 0.40, 0.18]);
end

for i = 1:size(cfg.anchors, 1)
    a = cfg.anchors(i, :);
    state = 'LOS';
    lineStyle = '-';
    color = losColor;
    if ex.blocked(step, i)
        state = 'NLOS';
        lineStyle = '--';
        color = nlosColor;
    end
    plot([target(1), a(1)], [target(2), a(2)], lineStyle, 'Color', color, 'LineWidth', 1.5);
    if ~ex.received(step, i), state = [state, ' / mất']; end %#ok<AGROW>
    horizontal = 'left';
    if a(1) > cfg.area/2, horizontal = 'right'; end
    inward = sign(cfg.area/2 - a) .* [0.35, 0.95];
    text(a(1) + inward(1), a(2) + inward(2), sprintf('A%d %s', i, state), ...
        'HorizontalAlignment', horizontal, 'FontSize', 8, 'Color', color, 'BackgroundColor', 'w');
end
plot(cfg.anchors(:, 1), cfg.anchors(:, 2), 'ks', 'MarkerFaceColor', 'k', 'MarkerSize', 5);
plot(target(1), target(2), 'kd', 'MarkerFaceColor', 'k', 'MarkerSize', 7);

note = 'M7 thiếu nghiệm';
if all(isfinite(estimate))
    note = sprintf('Sai số M7 %.2f m', norm(estimate - target));
    if all(estimate >= 0 & estimate <= cfg.area)
        plot([target(1), estimate(1)], [target(2), estimate(2)], '-', ...
            'Color', estimateColor, 'LineWidth', 1.0);
        plot(estimate(1), estimate(2), 'o', 'Color', estimateColor, 'MarkerFaceColor', 'w', ...
            'MarkerSize', 8, 'LineWidth', 1.5);
    else
        note = sprintf('%s, ngoài vùng', note);
    end
end
if compact
    title(sprintf('KB%d | %s', result.id, cfg.shortName), 'FontSize', 10);
else
    title(sprintf('(a) Liên kết | KB%d, gói %d | %s', result.id, step, note), 'FontSize', 10);
    text(target(1) + 0.50, target(2) + 0.55, 'Nút thật', 'FontSize', 8, ...
        'BackgroundColor', 'w');
    if all(isfinite(estimate)) && all(estimate >= 0 & estimate <= cfg.area)
        text(estimate(1) + 0.50, estimate(2) - 0.55, 'M7', 'FontSize', 8, ...
            'Color', estimateColor, 'BackgroundColor', 'w');
    end
end
xlabel('x (m)'); ylabel('y (m)');
end

function drawEstimateCloud(result)
cfg = result.config;
ex = result.example;
hold on;
axis equal;
xlim([-1, cfg.area + 1]); ylim([-1, cfg.area + 1]);
set(gca, 'XTick', 0:5:cfg.area, 'YTick', 0:5:cfg.area, 'Box', 'on');
rectangle('Position', [0, 0, cfg.area, cfg.area], 'EdgeColor', [0.65, 0.67, 0.71]);
ids = [6, 7];
colors = [0.69, 0.44, 0.68; 0.07, 0.40, 0.68];
outside = zeros(1, 2);
points = cell(1, 2);
shown = false(1, 2);
for i = 1:2
    xy = ex.positions(:, :, ids(i));
    valid = all(isfinite(xy), 2);
    inside = valid & all(xy >= 0 & xy <= cfg.area, 2);
    outside(i) = nnz(valid & ~inside);
    shown(i) = any(inside);
    if shown(i)
        points{i} = plot(xy(inside, 1), xy(inside, 2), '.', 'Color', colors(i, :), 'MarkerSize', 8);
    end
end
truthMark = plot(ex.target(1), ex.target(2), 'kd', 'MarkerFaceColor', 'k', 'MarkerSize', 7);
labels = {'M6 GN đều', 'M7 WLS-GN'};
legend([truthMark, points{shown}], [{'Nút thật'}, labels(shown)], ...
    'Location', 'southeast', 'FontSize', 8);
title(sprintf('(b) Ước lượng lượt 1 | ngoài vùng: M6 %d, M7 %d', outside(1), outside(2)), ...
    'FontSize', 10);
xlabel('x (m)'); ylabel('y (m)'); grid on;
end

function fig = drawDiagnostics(result, drawPlots)
ex = result.example;
fig = newFigure(sprintf('Chẩn đoán | Kịch bản %d', result.id), drawPlots, [1050, 430]);
subplot(1, 2, 1);
set(gca, 'Position', [0.10, 0.18, 0.37, 0.68]);
plot(ex.alphaTrue, 'k-', 'LineWidth', 1.5); hold on;
stairs(ex.alphaEstimated, 'Color', [0.10, 0.40, 0.70], 'LineWidth', 1.5);
legend({'Giá trị giả lập', 'Ước lượng từ CAL'}, 'Location', 'northeast', 'FontSize', 8);
xlabel('Số thứ tự gói phát'); ylabel('Hệ số suy hao');
title('Hệ số suy hao nền | lượt 1'); xlim([1, result.config.steps]); grid on;

subplot(1, 2, 2);
set(gca, 'Position', [0.58, 0.18, 0.37, 0.68]);
% Neo minh họa được chọn theo số lần che khuất, không dựa vào sai số định vị.
[~, anchor] = max(sum(ex.blocked, 1));
stairs(double(~ex.blocked(:, anchor)), 'Color', [0.80, 0.33, 0.17], 'LineWidth', 1); hold on;
plot(ex.losScore(:, anchor), 'Color', [0.10, 0.40, 0.70], 'LineWidth', 1.3);
legend({'Nhãn LOS giả lập', 'Điểm LOS ước lượng'}, 'Location', 'southwest', 'FontSize', 8);
xlabel('Số thứ tự gói phát'); ylabel('Trạng thái hoặc điểm LOS');
ylim([-0.05, 1.05]); xlim([1, result.config.steps]);
title(sprintf('Điểm LOS tại A%d | lượt 1', anchor)); grid on;
end

function fig = drawOverview(results, drawPlots)
fig = newFigure('Mặt bằng sáu kịch bản LoRa 433 MHz', drawPlots, [1280, 840]);
for i = 1:numel(results)
    subplot(2, 3, i);
    drawMap(results(i), true);
end
end

function fig = drawComparison(results, drawPlots)
fig = newFigure('So sánh các kịch bản LoRa 433 MHz', drawPlots, [1150, 540]);
ids = [results.id];
labels = arrayfun(@(id) sprintf('KB%d', id), ids, 'UniformOutput', false);
rmse = nan(numel(ids), 3);
rates = nan(numel(ids), 2);
for i = 1:numel(ids)
    metrics = results(i).metrics;
    rmse(i, :) = [metrics([3, 6, 7]).shared_rmse_m];
    rates(i, :) = [metrics(7).coverage_pct, metrics(7).within_goal_pct];
end
subplot(1, 2, 1);
bars = bar(rmse, 'grouped');
set(bars(1), 'FaceColor', [0.47, 0.51, 0.56]);
set(bars(2), 'FaceColor', [0.58, 0.35, 0.62]);
set(bars(3), 'FaceColor', [0.04, 0.43, 0.65]);
set(gca, 'XTick', 1:numel(ids), 'XTickLabel', labels);
ylabel('RMSE vị trí (m)'); xlabel('Kịch bản');
title('(a) RMSE trên các gói cùng có nghiệm');
legend({'M3 cố định, GN đều', 'M6 thích nghi, GN đều', 'M7 thích nghi, WLS-GN'}, ...
    'Location', 'northeast', 'FontSize', 8); grid on;

subplot(1, 2, 2);
bars = bar(rates, 'grouped');
set(bars(1), 'FaceColor', [0.04, 0.43, 0.65]);
set(bars(2), 'FaceColor', [0.23, 0.58, 0.42]);
set(gca, 'XTick', 1:numel(ids), 'XTickLabel', labels);
ylim([0, 105]); ylabel('Tỷ lệ trên tổng số gói phát (%)'); xlabel('Kịch bản');
title('(b) Tỷ lệ định vị bằng M7');
legend({'Có tọa độ', sprintf('Sai số không quá %g m', results(1).config.errorGoal)}, ...
    'Location', 'southoutside', 'Orientation', 'horizontal', 'FontSize', 8); grid on;
end
