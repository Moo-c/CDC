%% ===== NEW: choose your dataset name (matches your two-file naming) =====
% Your files must be: <datasetName>_data.txt  and  <datasetName>_label.txt
datasetName = 'data_used_txt/Control';   % e.g., 'mydatasets/un_gesture'
k_num = 30;
ratio = 0.7;

%% Input the data and labels
dataFile  = [datasetName '_data.txt'];
labelFile = [datasetName '_label.txt'];

if ~isfile(dataFile),  error('Data file not found: %s', dataFile);  end
if ~isfile(labelFile), error('Label file not found: %s', labelFile); end

% 推荐 readmatrix（textread 已弃用）
X = readmatrix(dataFile);      % n×d
label = readmatrix(labelFile); % n×1/1×n
label = label(:);

% 基本校验与清洗
[n, m] = size(X);
if numel(label) ~= n
    error('Label length (%d) != #samples in X (%d).', numel(label), n);
end
ok = all(isfinite(X),2) & isfinite(label);
if ~all(ok)
    warning('Found NaN/Inf rows: %d removed.', sum(~ok));
    X = X(ok,:); label = label(ok); n = size(X,1);
end
[~,~,label] = unique(label);  % 映射到 1..K 更稳

%% (可选) 归一化/UMAP（保持注释风格）
% for i=1:size(X,2)
%     r = max(X(:,i)) - min(X(:,i));
%     if r > 0, X(:,i) = (X(:,i) - min(X(:,i))) / r; end
% end
% addpath UMAP/umap
% [X, ~, ~, ~] = run_umap(X,'n_components',2,'min_dist',0.1,'n_neighbors',20);

%% Run CDC with timing
t0 = tic;
cluster = CDC(X, k_num, ratio);
elapsed_sec = toc(t0);

%% Evaluate (uses your ClusterEvaluation utilities)
addpath ClusterEvaluation
[Accuracy, NMI, ARI, Fscore, JI, RI, AMI] = ClustEval(label, cluster);

% 可视化（如不需要可注释）
plotcluster(X, cluster);

%% Print nicely
fprintf('time=%.6fs | ACC=%.4f | AMI=%.4f | NMI=%.4f | ARI=%.4f | F1=%.4f | JI=%.4f | RI=%.4f\n', ...
        elapsed_sec, Accuracy, AMI, NMI, ARI, Fscore, JI, RI);

%% Save one-line CSV (append)
out_csv = 'metrics_summary_cdc.csv';
hdr = 'dataset,time,ACC,AMI,NMI,ARI,F1,JI,RI';
if ~isfile(out_csv)
    fid = fopen(out_csv,'w'); fprintf(fid, '%s\n', hdr); fclose(fid);
end
fid = fopen(out_csv,'a');
fprintf(fid, '%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n', ...
        datasetName, elapsed_sec, Accuracy, AMI, NMI, ARI, Fscore, JI, RI);
fclose(fid);
