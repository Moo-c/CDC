%% ===== Config =====
datasetName = 'data_used_txt/un_gesture';   % 不带后缀
k_num = 30;
ratio  = 0.7;

%% ===== IO =====
dataFile  = [datasetName '_data.txt'];
labelFile = [datasetName '_label.txt'];
assert(isfile(dataFile),  'Data file not found: %s', dataFile);
assert(isfile(labelFile), 'Label file not found: %s', labelFile);

X_full = readmatrix(dataFile);     % n_full × d
y_full = readmatrix(labelFile);    % n_full × 1/row
y_full = y_full(:);

% ---- 数值清洗：行对齐----
X_full = double(X_full);
m = all(isfinite(X_full), 2) & isfinite(y_full);
if ~all(m)
    warning('清洗掉 %d 行含 NaN/Inf 的样本', nnz(~m));
end
X_algo = X_full(m, :);        % 供 CDC 使用的"算法输入"
y      = y_full(m);           % 与 X_algo 对齐后的标签
n      = size(X_algo, 1);

assert(numel(y)==n, '清洗后长度仍不一致');

% ---- k 的边界防护（基于"算法输入"的 n）----
if k_num >= n
    warning('k_num=%d >= n=%d，自动改为 n-1。', k_num, n);
    k_num = max(1, n-1);
elseif k_num < 1
    k_num = 1;
end

%% =====（可选）仅用于画图的 2D 可视化，不参与 CDC =====
X_vis = X_algo;
if size(X_algo,2) > 2
    % 先做 0-1 归一化（与你的注释一致）
    for i=1:size(X_algo,2)
        rng = max(X_algo(:,i)) - min(X_algo(:,i));
        if rng > 0
            X_vis(:,i) = (X_algo(:,i)-min(X_algo(:,i))) / rng;
        end
    end
    % UMAP → 2D；失败回退 PCA(2)
    try
        addpath UMAP/umap
        [X_vis, ~, ~, ~] = run_umap(X_vis, 'n_components', 2, 'min_dist', 0.1, 'n_neighbors', 20);
    catch
        warning('UMAP not available，使用 PCA(2) 作为可视化。');
        X_vis = pca(X_vis, 'NumComponents', 2);
    end
end

%% ===== 跑 CDC =====
tic;
cluster = CDC(X_algo, k_num, ratio);
elapsed_sec = toc;

% 确保 cluster 形状正确
if isa(cluster,'gpuArray'), cluster = gather(cluster); end
cluster = cluster(:);
assert(numel(cluster)==numel(y), ...
    'CDC 输出与标签长度不一致：cluster=%d, label=%d', numel(cluster), numel(y));

%% ===== 评估 =====
[Accuracy, NMI, ARI, Fscore, JI, RI, AMI] = ClustEval(y, cluster);
fprintf('time = %.6fs | Acc = %.4f | NMI = %.4f | AMI = %.4f | ARI = %.4f | F1 = %.4f | JI = %.4f | RI = %.4f\n', ...
    elapsed_sec, Accuracy, NMI, AMI, ARI, Fscore, JI, RI);

%% ===== 画图（仅可视化）=====
if size(X_vis,2) == 2
    try
        plotcluster(X_vis, cluster);
    catch
        warning('plotcluster 绘图失败（仅可视化，不影响评估）。');
    end
end
