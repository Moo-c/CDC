%% ===== Config =====
datasetName = 'data_used_txt/dry_bean_100k';   % 不带后缀

% 要测试的参数集合
k_list     = [5, 10, 20, 30, 40];           % k_num 候选值
ratio_list = [0.3, 0.5, 0.7, 0.9];          % ratio 候选值

%% ===== IO =====
dataFile  = [datasetName '_data.txt'];
labelFile = [datasetName '_label.txt'];
assert(isfile(dataFile),  'Data file not found: %s', dataFile);
assert(isfile(labelFile), 'Label file not found: %s', labelFile);

X_full = readmatrix(dataFile);     % n_full × d
y_full = readmatrix(labelFile);    % n_full × 1
y_full = y_full(:);

% ---- 数值清洗：行对齐 ----
X_full = double(X_full);
m = all(isfinite(X_full), 2) & isfinite(y_full);
if ~all(m)
    warning('清洗掉 %d 行含 NaN/Inf 的样本', nnz(~m));
end
X_algo = X_full(m, :);
y      = y_full(m);
n      = size(X_algo, 1);

assert(numel(y)==n, '清洗后长度仍不一致');

%% ===== 参数循环 =====
summary_csv = 'cdc_param_tuning.csv';
fid = fopen(summary_csv, 'w');
fprintf(fid, 'k_num,ratio,time,ACC,NMI,AMI,ARI,F1,JI,RI\n');

for k_num = k_list
    % 防护：k_num 不能 >= n
    if k_num >= n
        warning('跳过 k_num=%d (>= n=%d)', k_num, n);
        continue;
    end

    for ratio = ratio_list
        fprintf('==== Running k=%d, ratio=%.2f ====\n', k_num, ratio);

        %% ===== 跑 CDC =====
        t0 = tic;
        cluster = CDC(X_algo, k_num, ratio);
        elapsed_sec = toc(t0);

        if isa(cluster,'gpuArray'), cluster = gather(cluster); end
        cluster = cluster(:);

        if numel(cluster) ~= numel(y)
            warning('CDC 输出与标签长度不一致，跳过该实验');
            continue;
        end

        %% ===== 评估 =====
        [Accuracy, NMI, ARI, Fscore, JI, RI, AMI] = ClustEval(y, cluster);
        fprintf('time=%.6fs | Acc=%.4f | NMI=%.4f | AMI=%.4f | ARI=%.4f | F1=%.4f | JI=%.4f | RI=%.4f\n', ...
            elapsed_sec, Accuracy, NMI, AMI, ARI, Fscore, JI, RI);

        % 保存结果到 CSV
        fprintf(fid, '%d,%.2f,%.6f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n', ...
            k_num, ratio, elapsed_sec, Accuracy, NMI, AMI, ARI, Fscore, JI, RI);
    end
end

fclose(fid);
fprintf('已生成参数调优结果：%s\n', summary_csv);
