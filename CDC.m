function [ clus ] = CDC(data,k_num,ratio)
% k_num: k for KNN
% ratio: threshold of DCM (range in [0,1])

%% Remove the repeated elements
[N,d] = size(data);
[X, idx, idy] = unique(data,'rows','stable');
[n,~] = size(X);
if n < 2
    clus = ones(N,1); % 只有一个点/全重复
    return;
end

%% Effective K (guard)
K  = max(1, min(k_num, n-1));

%% Search the KNNs
get_knn = knnsearch(X,X,'k',K+1);
get_knn(:,1) = [];
Keff = size(get_knn,2);      % 实际可用邻居数（可能 < K）

%% Calculate the DCMs
DCM = zeros(n,1);
if d==2
    if Keff==0
        % 没有近邻，直接全设为内部点一个簇
        clus = ones(N,1);
        return;
    end
    angle = zeros(n,Keff);
    for i=1:n
        for j=1:Keff
            nb = get_knn(i,j);
            delta_x = X(nb,1)-X(i,1);
            delta_y = X(nb,2)-X(i,2);
            if delta_x==0
                if delta_y==0
                    angle(i,j)=0;
                elseif delta_y>0
                    angle(i,j)=pi/2;
                else
                    angle(i,j)=3*pi/2;
                end
            elseif delta_x>0
                a = atan(delta_y/delta_x);
                if a>=0, angle(i,j)=a; else, angle(i,j)=2*pi+a; end
            else
                angle(i,j)=pi+atan(delta_y/delta_x);
            end
        end
    end
    for i=1:n
        ao = sort(angle(i,:));
        % 相邻角差
        for j=1:Keff-1
            point_angle = ao(j+1)-ao(j);
            DCM(i) = DCM(i) + (point_angle-2*pi/Keff).^2;
        end
        point_angle = ao(1)-ao(Keff)+2*pi;
        DCM(i) = DCM(i) + (point_angle-2*pi/Keff).^2;
        DCM(i) = DCM(i)/Keff;
    end
    DCM = DCM/((max(Keff-1,1))*4*pi^2/(Keff^2));
else
    % 高维
    for i=1:n
        try
            if Keff==0
                DCM(i)=0; continue;
            end
            dif_x = X(get_knn(i,1:Keff),:) - X(i,:);
            % 对角缩放，避免 inv(singular)
            s = sqrt(sum(dif_x.^2,2)) + eps;
            map_x = (dif_x ./ s); % 等价于 diag(1./s)*dif_x
            if size(map_x,1) <= size(map_x,2)
                % 顶点数不够做凸包（需要点数 > 维数）
                DCM(i)=0; continue;
            end
            convex = convhulln(map_x);
            simplex_num = size(convex,1);
            simplex_vol = zeros(simplex_num,1);
            for j=1:simplex_num
                simplex_coord = map_x(convex(j,:),:);
                % 数值稳健：防负值取 max(0,·)
                simplex_vol(j) = sqrt(max(0,det(simplex_coord*simplex_coord'))) / gamma(size(map_x,2)-1+eps);
            end
            DCM(i) = var(simplex_vol);
        catch
            DCM(i) = 0;
        end
    end
end

%% Divide all points into internal and boundary points
ind = zeros(n,1);
sort_DCM = sort(DCM);
edge_thre = sort_DCM( max(1, min(n, ceil(n*ratio))) );
for i=1:n
    if DCM(i) < edge_thre
        ind(i) = 1; % internal
    end
end

%% Calculate the reachable distance
int_id = find(ind==1);
edg_id = find(ind==0);

if isempty(int_id)
    % 没有内部点：全部归为一类
    cluster = ones(n,1);
elseif isempty(edg_id)
    % 没有边界点：内部点连通即可
    cluster = zeros(n,1);
    mark = 1;
    near_dis = zeros(n,1); % 内部点的"半径"为0
    int_D = pdist2(X(int_id,:),X(int_id,:));
    [int_dis,sort_id] = sort(near_dis(int_id),'descend'); %#ok<ASGLU>
    int_id = int_id(sort_id);
    for i=1:length(int_id)
        ti = int_id(i);
        if cluster(ti)==0
            cluster(ti)=mark;
            for j=1:length(int_id)
                tj=int_id(j);
                if int_D(i,j)<=0 % 同点或零距离
                    if cluster(tj)==0, cluster(tj)=cluster(ti);
                    else
                        temp=cluster(tj); cluster(cluster==temp)=cluster(ti);
                    end
                end
            end
            mark=mark+1;
        end
    end
else
    ind_edg_D = pdist2(X(int_id,:),X(edg_id,:));
    near_dis = zeros(n,1);
    % 内部点到最近边界的距离
    for i=1:numel(int_id)
        near_dis(int_id(i)) = min(ind_edg_D(i,:));
    end
    % 边界点的"最近内部点索引"
    for j=1:numel(edg_id)
        col = ind_edg_D(:,j);
        [~, imin] = min(col);
        near_dis(edg_id(j)) = int_id(imin);
    end

    %% Internal connection
    cluster = zeros(n,1);
    mark = 1;
    [int_dis,sort_id] = sort(near_dis(int_id),'descend');
    int_id = int_id(sort_id);
    int_D = pdist2(X(int_id,:),X(int_id,:));
    for i=1:length(int_id)
        ti = int_id(i);
        if cluster(ti)==0
            cluster(ti) = mark;
            for j=1:length(int_id)
                tj = int_id(j);
                if int_D(i,j) <= int_dis(i) + int_dis(j)
                    if cluster(tj)==0
                        cluster(tj)=cluster(ti);
                    else
                        temp_cluster = cluster(tj);
                        cluster(cluster==temp_cluster)=cluster(ti);
                    end
                end
            end
            mark = mark + 1;
        end
    end

    %% Assign labels to boundary points
    cluster(edg_id) = cluster( near_dis(edg_id) );
end

%% Adjust the cluster id to continuous positive integer
mark_temp = 1; storage = zeros(n,1);
for i=1:n
    if ~ismember(cluster(i),storage)
        storage(i) = cluster(i);
        cluster(i) = mark_temp;
        mark_temp = mark_temp+1;
    else
        cluster(i) = cluster(find(storage==cluster(i),1));
    end
end

clus = zeros(length(data(:,1)),1);
clus(idx) = cluster;
rep_id = setdiff(1:N,idx);
clus(rep_id) = cluster(idy(rep_id));
end
