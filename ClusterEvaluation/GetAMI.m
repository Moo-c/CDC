function AMI = GetAMI(ref, res, numPerm)
% Adjusted Mutual Information (AMI)
% AMI = ( MI - E[MI] ) / ( max(H(U), H(V)) - E[MI] )
% 这里用随机置换 res 估计 E[MI]（默认100次），更稳健但会稍慢。
if nargin<3, numPerm = 100; end

[MI, HU, HV] = mi_and_entropies(ref, res);
emi = 0;
for t = 1:numPerm
    emi = emi + mi_only(ref, res(randperm(numel(res))));
end
emi = emi / numPerm;

den = max(HU, HV) - emi;
if den <= 0
    AMI = 0;              % 极端退化情形做个稳健处理
else
    AMI = (MI - emi) / den;
end
end

function [MI, HU, HV] = mi_and_entropies(ref, res)
% 计算互信息 MI 以及两个分区的熵 H(U), H(V)
[~,~,u] = unique(ref(:));
[~,~,v] = unique(res(:));
n = numel(u);
ku = max(u); kv = max(v);

Nij = accumarray([u,v], 1, [ku, kv]);  % 联合分布计数
ai = sum(Nij,2);                       % 行和（U边际）
bj = sum(Nij,1);                       % 列和（V边际）

% MI
MI = 0;
for i = 1:ku
    for j = 1:kv
        nij = Nij(i,j);
        if nij>0
            MI = MI + (nij/n) * log( (nij*n) / (ai(i)*bj(j)) ); % 自然对数
        end
    end
end

% 熵（自然对数底）
pi = ai / n; pj = bj / n;
HU = -sum( pi .* log(pi + (pi==0)) );
HV = -sum( pj .* log(pj + (pj==0)) );
end

function MI = mi_only(ref, res)
% 仅计算 MI（用于置换期望）
[MI, ~, ~] = mi_and_entropies(ref, res);
end
