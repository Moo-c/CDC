function [ Accuracy, NMI, ARI, Fscore, JI, RI, AMI ] = ClustEval(ref, res)
%CLUSTEVAL Robust clustering metrics: Accuracy, NMI, ARI, F1, JI, RI, AMI
%   [Acc, NMI, ARI, F1, JI, RI, AMI] = ClustEval(trueLabel, predLabel)
%
% - Accuracy: Hungarian matching best accuracy; fallback Purity if no munkres.m
% - NMI     : Symmetric normalized mutual information
% - AMI     : sklearn adjusted_mutual_info_score if available; fallback NMI
% - ARI     : Adjusted Rand Index
% - F1      : Pairwise F1 (same paradigm as RI/ARI)
% - JI/RI   : Jaccard Index / Rand Index
%
% Inputs can be row/column vectors; labels can be any integers/categoricals.

% ----------- sanitize inputs -----------
ref = double(ref(:));
res = double(res(:));

% GPU -> CPU
if isa(ref,'gpuArray'), ref = gather(ref); end
if isa(res,'gpuArray'), res = gather(res); end

% finite & length check
m = isfinite(ref) & isfinite(res);
ref = ref(m); res = res(m);
n = numel(ref);
if n == 0 || numel(res) ~= n
    error('ClustEval: invalid inputs (length mismatch or empty).');
end

% map to 1..K / 1..C
[~,~,u] = unique(ref);
[~,~,v] = unique(res);

% contingency table C (rows=true, cols=pred)
C = accumarray([u,v], 1);           % |U| x |V|
rowSum = sum(C,2);
colSum = sum(C,1);

% ----------- pairwise counts from contingency -----------
comb2 = @(x) x.*(x-1)/2;
SS = sum(comb2(C(:)));              % same-true & same-pred
Ptrue = sum(comb2(rowSum));         % same-true total
Ppred = sum(comb2(colSum));         % same-pred total
T = comb2(n);                       % total pairs
DS = Ppred - SS;
SD = Ptrue - SS;
DD = T - SS - DS - SD;

% ----------- RI / ARI / F1 / JI -----------
RI  = (SS + DD) / max(T, eps);
ARI = (SS - (Ptrue*Ppred)/max(T,eps)) / ...
      max(0.5*(Ptrue+Ppred) - (Ptrue*Ppred)/max(T,eps), eps);
prec = SS / max(SS + DS, eps);
rec  = SS / max(SS + SD, eps);
Fscore = 2*prec*rec / max(prec+rec, eps);
JI = SS / max(SS + SD + DS, eps);

% ----------- Accuracy (Hungarian best-match; fallback Purity) -----------
Accuracy = best_accuracy_from_contingency(C, n);

% ----------- NMI / AMI -----------
NMI = nmi_symmetric(C);
AMI = try_python_ami(u, v, NMI);

end

% ================= helpers =================

function acc = best_accuracy_from_contingency(C, n)
% Try Hungarian (munkres). If not available, fallback to Purity.
acc = NaN;
try
    M = C.';                           % pred x true
    [r,c] = size(M);
    if r~=c
        sz = max(r,c);
        Mp = zeros(sz,sz); Mp(1:r,1:c) = M;
    else
        sz = r; Mp = M;
    end
    if exist('munkres','file') == 2
        [assign, ~] = munkres(-Mp);     % maximize trace
        tr = 0;
        for i=1:sz
            j = assign(i);
            if j>0, tr = tr + Mp(i,j); end
        end
        acc = tr / n;
    else
        % Purity: column-wise max / n
        acc = sum(max(C,[],1)) / n;
    end
catch
    acc = sum(max(C,[],1)) / n;        % robust fallback
end
end

function nmi = nmi_symmetric(C)
n  = sum(C(:));
if n==0, nmi = 0; return; end
Pij = C / n;
pi  = sum(Pij, 2);
pj  = sum(Pij, 1);
Den = pi * pj;
MI  = sum(sum( Pij .* log( (Pij + eps) ./ (Den + eps) ) ));
Hu  = -sum( pi .* log(pi + eps) );
Hv  = -sum( pj .* log(pj + eps) );
nmi = MI / sqrt( max(Hu*Hv, eps) );
end

function ami = try_python_ami(u, v, fallback_nmi)
% Prefer sklearn AMI; fallback to provided NMI if Python unavailable.
try
    ami = double(py.sklearn.metrics.adjusted_mutual_info_score(int64(u), int64(v)));
catch
    ami = fallback_nmi;
end
end
