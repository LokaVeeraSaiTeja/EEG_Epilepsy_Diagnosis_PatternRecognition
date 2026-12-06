% Main.m

clc; clear; close all;
rng(42);
tic;

%% Settings
fs      = 173.61;   % sampling rate in Hz
winLen  = 1024;     % window length in samples 
winStep = 512;      % 50% overlap, gives 7 windows per recording
nFolds  = 5;        % k-fold cross validation
nSelect = 30;       % how many features mRMR keeps
runCNN  = false;    % old CNN call inside the main loop 

%% Load the data
fprintf('Loading data...\n');
csvFile = 'EEG_Signal.csv';
if ~isfile(csvFile)
    f = dir('*.csv');
    if isempty(f)
        error('Put EEG_Signal.csv in the same folder as Main.m');
    end
    csvFile = f(1).name;
end
warning('off', 'MATLAB:table:ModifiedAndSavedVarnames');
T = readtable(csvFile);

sig = double(T.Signal);
lab = string(T.Labels);
id  = string(T.idPerson);   % recording id, e.g. Z092

% put each recording in one row
[ids, firstRow, recIdx] = unique(id, 'stable');
nRec   = numel(ids);
recLen = numel(sig) / nRec;
assert(all(accumarray(recIdx, 1) == recLen), 'Recordings do not have equal length');
[~, order] = sort(recIdx);              % stable sort keeps the time order
S = reshape(sig(order), recLen, nRec)';  % nRec x recLen
yRec = categorical(lab(firstRow));
fprintf('%d recordings, %d samples each\n', nRec, recLen);

%% Cut each recording into windows
[X, y, rec] = makeWindows(S, yRec, winLen, winStep);
classes = categories(y);
nClass  = numel(classes);
fprintf('%d windows of %d samples (%d per recording)\n', size(X,1), winLen, size(X,1)/nRec);
disp(table(categorical(classes), countcats(y), 'VariableNames', {'Class', 'Windows'}))

% plot one window of each class
newFig('EEG examples');
t = (0:winLen-1) / fs;
for c = 1:nClass
    subplot(nClass, 1, c);
    i = find(y == classes{c}, 1);
    plot(t, X(i,:));
    ylabel(['Class ' classes{c}]);
    if c == 1
        title('One EEG window from each class');
    end
end
xlabel('Time (s)');

%% Feature extraction
fprintf('Extracting features...\n');
[F, featNames] = getFeatures(X, fs);
fprintf('Feature matrix: %d windows x %d features\n', size(F,1), size(F,2));

%% Cross validation
% Folds are made from whole recordings. All 7 windows of a recording go to
% the same fold, so the test set never has windows from a training recording.
setNames = {'Raw+PCA', 'Features', 'Features+mRMR'};
clfNames = {'kNN', 'NaiveBayes', 'LDA', 'SVM', 'RandomForest'};
nS = numel(setNames);
nM = numel(clfNames);

acc    = zeros(nS, nM, nFolds);
f1     = zeros(nS, nM, nFolds);
prec   = zeros(nS, nM, nClass, nFolds);
recall = zeros(nS, nM, nClass, nFolds);
CM     = zeros(nClass, nClass, nS, nM);
pred   = cell(nS, nM);              % saved predictions, used for voting later
pickCount = zeros(1, size(F,2));    % how often mRMR picked each feature
cnnAcc = nan(1, nFolds);
cnnF1  = nan(1, nFolds);
cnnCM  = zeros(nClass);

haveCNN = runCNN && ~isempty(which('trainNetwork'));
if runCNN && ~haveCNN
    fprintf('Deep Learning Toolbox not found, skipping CNN\n');
end

fold  = makeFolds(yRec, nFolds, 101);   % fold of each recording
foldW = fold(rec);                      % fold of each window

% pseudo-subject (block-wise) folds: contiguous blocks of file numbers within each class.
% The CSV has recording ids, not patient ids, so neighbouring files are assumed to come
% from the same person (see limitations in the report).
foldL = zeros(nRec,1);
for c = 1:nClass
    idx = find(yRec == classes{c});
    [~, o] = sort(ids(idx));            % sort by file id (Z001, Z002, ...)
    idx = idx(o);
    foldL(idx) = ceil((1:numel(idx))' / (numel(idx)/nFolds));
end
foldLW = foldL(rec);

for k = 1:nFolds
    tr = foldW ~= k;
    te = foldW == k;
    fprintf('Fold %d: %d train / %d test windows\n', k, nnz(tr), nnz(te));

    % raw signal + PCA (scaling and PCA learnt from training data only)
    [Xtr, Xte] = scaleData(X(tr,:), X(te,:));
    [Xtr, Xte] = applyPCA(Xtr, Xte, 95);

    % hand-crafted features
    [Ftr, Fte] = scaleData(F(tr,:), F(te,:));

    % mRMR feature selection on training data only
    keep = pickFeatures(Ftr, y(tr), nSelect);
    pickCount(keep) = pickCount(keep) + 1;

    trainSets = {Xtr, Ftr, Ftr(:,keep)};
    testSets  = {Xte, Fte, Fte(:,keep)};

    for s = 1:nS
        for m = 1:nM
            mdl = trainModel(clfNames{m}, trainSets{s}, y(tr));
            yp  = predict(mdl, testSets{s});
            r   = getScores(y(te), yp, classes);
            acc(s,m,k) = r.acc;
            f1(s,m,k)  = r.f1;
            prec(s,m,:,k)   = r.prec;
            recall(s,m,:,k) = r.rec;
            CM(:,:,s,m) = CM(:,:,s,m) + r.cm;
            if isempty(pred{s,m})
                pred{s,m} = y;   % same size and type, gets overwritten fold by fold
            end
            pred{s,m}(te) = yp;
        end
    end

    if haveCNN
        try
            yp = trainCNN(X(tr,:), y(tr), X(te,:));
            r  = getScores(y(te), yp, classes);
            cnnAcc(k) = r.acc;
            cnnF1(k)  = r.f1;
            cnnCM = cnnCM + r.cm;
        catch e
            fprintf('CNN skipped: %s\n', e.message);
            haveCNN = false;
        end
    end
end

%% Results table
fprintf('\nResults (mean ± std over %d folds, in %%)\n', nFolds);
rows = {};
for s = 1:nS
    for m = 1:nM
        rows(end+1,:) = {setNames{s}, clfNames{m}, pm(acc(s,m,:)), pm(f1(s,m,:))}; %#ok<SAGROW>
    end
end
if any(~isnan(cnnF1))
    rows(end+1,:) = {'Raw (deep learning)', '1-D CNN', pm(cnnAcc), pm(cnnF1)};
end
resultTable = cell2table(rows, 'VariableNames', {'Features', 'Classifier', 'Accuracy', 'MacroF1'});
disp(resultTable)
writetable(resultTable, 'results_summary.csv');

meanF1 = mean(f1, 3);
[~, best] = max(meanF1(:));
[bs, bm] = ind2sub(size(meanF1), best);
fprintf('Best model: %s + %s (macro-F1 %s %%)\n', setNames{bs}, clfNames{bm}, pm(f1(bs,bm,:)));

fprintf('\nMacro-F1 gain of features over the raw signal:\n');
for m = 1:nM
    fprintf('  %-13s %+6.2f points\n', clfNames{m}, 100*(meanF1(2,m) - meanF1(1,m)));
end

fprintf('\nPer-class results, best model (%s + %s):\n', setNames{bs}, clfNames{bm});
disp(classTable(squeeze(prec(bs,bm,:,:)), squeeze(recall(bs,bm,:,:)), classes))
fprintf('Per-class results, raw baseline (Raw+PCA + %s):\n', clfNames{bm});
disp(classTable(squeeze(prec(1,bm,:,:)), squeeze(recall(1,bm,:,:)), classes))

if any(~isnan(cnnF1))
    fprintf('Confusion matrix of the CNN (rows = true, columns = predicted):\n');
    disp(array2table(cnnCM, 'VariableNames', classes, 'RowNames', classes))
end

%% Plots
newFig('Macro-F1 comparison');
bar(100 * meanF1');
set(gca, 'XTickLabel', clfNames);
ylabel('Macro-F1 (%)');
ylim([0 100]);
legend(setNames, 'Location', 'northeastoutside');
title('Macro-F1 of each classifier');
grid on;

newFig('Confusion matrices');
tiledlayout(1, 2);
nexttile;
confusionchart(CM(:,:,1,bm), classes, 'Title', ['Raw+PCA + ' clfNames{bm}], ...
    'RowSummary', 'row-normalized');
nexttile;
confusionchart(CM(:,:,bs,bm), classes, 'Title', [setNames{bs} ' + ' clfNames{bm}], ...
    'RowSummary', 'row-normalized');

newFig('Selected features');
[cnt, idx] = sort(pickCount, 'descend');
n = min(20, numel(cnt));
barh(cnt(1:n));
set(gca, 'YTick', 1:n, 'YTickLabel', featNames(idx(1:n)), 'YDir', 'reverse', ...
    'TickLabelInterpreter', 'none');
xlabel(sprintf('Number of folds where it was picked (out of %d)', nFolds));
title('Top 20 features picked by mRMR');

%% Decision per recording (majority vote over its 7 windows)
fprintf('\nRecording-level result (majority vote, %s + %s):\n', setNames{bs}, clfNames{bm});
yp = pred{bs,bm};
yVote = yRec;
for r = 1:nRec
    yVote(r) = mode(yp(rec == r));
end
vAcc = zeros(1, nFolds);
vF1  = zeros(1, nFolds);
for k = 1:nFolds
    r = getScores(yRec(fold == k), yVote(fold == k), classes);
    vAcc(k) = r.acc;
    vF1(k)  = r.f1;
end
fprintf('Accuracy %s %%, macro-F1 %s %% over %d recordings\n', pm(vAcc), pm(vF1), nRec);
rv = getScores(yRec, yVote, classes);
disp(array2table(rv.cm, 'VariableNames', classes, 'RowNames', classes))

%% Leakage check
% Same best model, but windows are split randomly. Windows from one
% recording then end up in both train and test, which gives a fake boost.
fprintf('\nLeakage check (%s + %s):\n', setNames{bs}, clfNames{bm});
cv = cvpartition(y, 'KFold', nFolds);
leakAcc = zeros(1, nFolds);
leakF1  = zeros(1, nFolds);
for k = 1:nFolds
    r = runModel(setNames{bs}, clfNames{bm}, X, F, y, training(cv,k), test(cv,k), nSelect, classes);
    leakAcc(k) = r.acc;
    leakF1(k)  = r.f1;
end
fprintf('  split by recording (correct): acc %s %%, macro-F1 %s %%\n', pm(acc(bs,bm,:)), pm(f1(bs,bm,:)));
fprintf('  split by window (leaky)     : acc %s %%, macro-F1 %s %%\n', pm(leakAcc), pm(leakF1));

%% 3-class task: Healthy (A,B), Interictal (C,D), Ictal (E)
if all(ismember({'A','B','C','D','E'}, classes))
    fprintf('\n3-class task (%s + %s):\n', setNames{bs}, clfNames{bm});
    y3 = mergecats(y, {'A','B'}, 'Healthy');
    y3 = mergecats(y3, {'C','D'}, 'Interictal');
    y3 = renamecats(y3, 'E', 'Ictal');
    classes3 = categories(y3);
    a3 = zeros(1, nFolds);
    f3 = zeros(1, nFolds);
    p3 = zeros(numel(classes3), nFolds);
    r3 = p3;
    cm3 = zeros(numel(classes3));
    for k = 1:nFolds
        r = runModel(setNames{bs}, clfNames{bm}, X, F, y3, foldW ~= k, foldW == k, nSelect, classes3);
        a3(k) = r.acc;
        f3(k) = r.f1;
        p3(:,k) = r.prec;
        r3(:,k) = r.rec;
        cm3 = cm3 + r.cm;
    end
    fprintf('Accuracy %s %%, macro-F1 %s %%\n', pm(a3), pm(f3));
    disp(classTable(p3, r3, classes3))
    newFig('3-class confusion');
    confusionchart(cm3, classes3, 'Title', '3-class result', 'RowSummary', 'row-normalized');
end

%% Effect of window length (Features + Random Forest)
fprintf('\nWindow length study (Features + RandomForest, 50%% overlap):\n');
lens = [178 512 1024];
wlF1 = zeros(numel(lens), nFolds);
for i = 1:numel(lens)
    [Xw, yw, rw] = makeWindows(S, yRec, lens(i), lens(i)/2);
    Fw = getFeatures(Xw, fs);
    fw = fold(rw);
    for k = 1:nFolds
        r = runModel('Features', 'RandomForest', Xw, Fw, yw, fw ~= k, fw == k, nSelect, classes);
        wlF1(i,k) = r.f1;
    end
    fprintf('  %4d samples (%.1f s), %5d windows: macro-F1 %s %%\n', ...
        lens(i), lens(i)/fs, size(Xw,1), pm(wlF1(i,:)));
end
newFig('Window length');
errorbar(lens/fs, 100*mean(wlF1,2)', 100*std(wlF1,0,2)', '-o');
xlabel('Window length (s)');
ylabel('Macro-F1 (%)');
title('Longer windows give better results');
grid on;

%% block-wise evaluation (hold out a pseudo-subject block) and performance loss
fprintf('\nBlock-wise CV (pseudo-subject) evaluation, all classical models:\n');
accL = zeros(nS, nM, nFolds);
f1L  = zeros(nS, nM, nFolds);
for s = 1:nS
    for m = 1:nM
        for k = 1:nFolds
            r = runModel(setNames{s}, clfNames{m}, X, F, y, foldLW ~= k, foldLW == k, nSelect, classes);
            accL(s,m,k) = r.acc;
            f1L(s,m,k)  = r.f1;
        end
        fprintf('  %-14s %-12s Block-CV macro-F1 %s %%\n', setNames{s}, clfNames{m}, pm(f1L(s,m,:)));
    end
end

rows = {};
for s = 1:nS
    for m = 1:nM
        rows(end+1,:) = {setNames{s}, clfNames{m}, 100*mean(f1(s,m,:)), 100*mean(f1L(s,m,:)), ...
                         100*(mean(f1(s,m,:)) - mean(f1L(s,m,:)))}; %#ok<SAGROW>
    end
end
lossTable = cell2table(rows, 'VariableNames', {'Features','Classifier','F1_RandomCV','F1_BlockCV','Loss'});
disp(lossTable)
writetable(lossTable, 'loso_loss.csv');

newFig('Loss under Block-CV');
bar([100*mean(f1(bs,:,:),3); 100*mean(f1L(bs,:,:),3)]');
set(gca, 'XTickLabel', clfNames);
ylabel('Macro-F1 (%)');
ylim([0 100]);
legend({'Random recording CV','Block-wise CV (pseudo-subject)'}, 'Location', 'southoutside', 'Orientation', 'horizontal');
title(['Performance drop under Block-CV (' setNames{bs} ')']);
grid on;

% per-class results under Block-CV for the best model (which classes lose most)
fprintf('Per-class results under Block-CV, best model (%s + %s):\n', setNames{bs}, clfNames{bm});
pL = zeros(nClass, nFolds);
rL = pL;
for k = 1:nFolds
    r = runModel(setNames{bs}, clfNames{bm}, X, F, y, foldLW ~= k, foldLW == k, nSelect, classes);
    pL(:,k) = r.prec;
    rL(:,k) = r.rec;
end
disp(classTable(pL, rL, classes))

%% Time-series deep learning (1-D CNN and CNN-BiLSTM) under random CV and Block-CV
% Set maxEpochs lower (e.g. 10) if the run is too slow.
maxEpochs = 20;
dlNames = {'1-D CNN','CNN-BiLSTM'};
dlF1  = nan(2, 2, nFolds);   % model x (random, Block-CV) x fold
dlAcc = nan(2, 2, nFolds);
if ~isempty(which('trainNetwork'))
    fprintf('\nTime-series deep learning:\n');
    % quick check (a few seconds) that the CNN-BiLSTM can be built and trained
    rngState = rng;
    try
        trainLSTM(X(1:64,:), y(1:64), X(1:8,:), 1);
        fprintf('  CNN-BiLSTM pre-check: OK\n');
    catch e
        fprintf('  CNN-BiLSTM pre-check FAILED: %s\n', e.message);
        for c = 1:numel(e.cause)
            fprintf('   reason: %s\n', e.cause{c}.message);
        end
    end
    rng(rngState);
    splits = {foldW, foldLW};
    for sp = 1:2
        fw = splits{sp};
        for k = 1:nFolds
            tr = fw ~= k;
            te = fw == k;
            try
                yp = trainCNN(X(tr,:), y(tr), X(te,:), maxEpochs);
                r  = getScores(y(te), yp, classes);
                dlF1(1,sp,k) = r.f1;
                dlAcc(1,sp,k) = r.acc;
            catch e
                fprintf('1-D CNN skipped: %s\n', e.message);
            end
            rngState = rng;      % the CNN-BiLSTM must not change the CNN's random stream
            try
                yp = trainLSTM(X(tr,:), y(tr), X(te,:), maxEpochs);
                r  = getScores(y(te), yp, classes);
                dlF1(2,sp,k) = r.f1;
                dlAcc(2,sp,k) = r.acc;
            catch e
                fprintf('CNN-BiLSTM skipped: %s\n', e.message);
                for c = 1:numel(e.cause)
                    fprintf('   reason: %s\n', e.cause{c}.message);
                end
            end
            rng(rngState);
            fprintf('  split %d, fold %d done\n', sp, k);
        end
    end
    for d = 1:2
        fprintf('  %-11s random CV %s %% | Block-CV %s %% (macro-F1)\n', dlNames{d}, ...
            pm(dlF1(d,1,:)), pm(dlF1(d,2,:)));
    end
else
    fprintf('Deep Learning Toolbox not found, skipping DL\n');
end

%% Final comparison: classical vs deep learning, random CV vs Block-CV
rows = {};
meanF1L = mean(f1L, 3);
[~, bestL] = max(meanF1L(:));
[bsL, bmL] = ind2sub(size(meanF1L), bestL);
rows(end+1,:) = {sprintf('%s + %s', setNames{bs}, clfNames{bm}), pm(f1(bs,bm,:)), pm(f1L(bs,bm,:)), ...
                 100*(mean(f1(bs,bm,:)) - mean(f1L(bs,bm,:)))};
if any(~isnan(dlF1(:)))
    for d = 1:2
        rows(end+1,:) = {dlNames{d}, pm(dlF1(d,1,:)), pm(dlF1(d,2,:)), ...
                         100*(mean(dlF1(d,1,:), 'omitnan') - mean(dlF1(d,2,:), 'omitnan'))}; %#ok<SAGROW>
    end
end
finalTable = cell2table(rows, 'VariableNames', {'Model','MacroF1_RandomCV','MacroF1_BlockCV','Loss_points'});
fprintf('\nFinal comparison (macro-F1, mean ± std over folds):\n');
disp(finalTable)
writetable(finalTable, 'final_comparison.csv');
fprintf('Best model under Block-CV (classical): %s + %s (macro-F1 %s %%)\n', ...
    setNames{bsL}, clfNames{bmL}, pm(f1L(bsL,bmL,:)));

if any(~isnan(dlF1(:)))
    newFig('Classical vs deep learning');
    vals = [100*mean(f1(bs,bm,:),3), 100*mean(f1L(bs,bm,:),3); ...
        100*mean(dlF1(1,:,:),3,'omitnan'); ...
        100*mean(dlF1(2,:,:),3,'omitnan')];
    bar(vals);
    set(gca, 'XTickLabel', {sprintf('%s+%s', setNames{bs}, clfNames{bm}), dlNames{1}, dlNames{2}}, ...
        'TickLabelInterpreter', 'none');
    ylabel('Macro-F1 (%)');
    ylim([0 100]);
    legend({'Random recording CV','Block-wise CV (pseudo-subject)'}, 'Location', 'southoutside', 'Orientation', 'horizontal');
    title('Classical vs time-series deep learning');
    grid on;
end

%% Save
save('results.mat', 'resultTable', 'acc', 'f1', 'prec', 'recall', 'CM', 'featNames', ...
     'pickCount', 'cnnAcc', 'cnnF1', 'vAcc', 'vF1', 'leakAcc', 'leakF1', 'wlF1', 'lens', ...
     'foldL', 'f1L', 'accL', 'lossTable', 'dlF1', 'dlAcc', 'finalTable');
fprintf('\nSaved results.mat, results_summary.csv, loso_loss.csv and final_comparison.csv\n');

%% Save every figure as a PNG for the report (folder: figures)
if ~exist('figures', 'dir'), mkdir('figures'); end
figs = findall(groot, 'Type', 'figure');
for i = 1:numel(figs)
    nm = regexprep(figs(i).Name, '[^A-Za-z0-9]+', '_');
    if isempty(nm), nm = sprintf('figure_%d', figs(i).Number); end
    try
        exportgraphics(figs(i), fullfile('figures', [nm '.png']), 'Resolution', 300);
    catch
    end
end
fprintf('Figures saved in the folder "figures"\n');
fprintf('Total time: %.1f min\n', toc/60);


%% ----- Functions -----

function [X, y, rec] = makeWindows(S, yRec, len, step)
% cut every recording into windows (step = how far the window moves)
starts = 1:step:(size(S,2) - len + 1);
nW   = numel(starts);
nRec = size(S,1);
X = zeros(nRec*nW, len);
row = 0;
for r = 1:nRec
    for w = 1:nW
        row = row + 1;
        X(row,:) = S(r, starts(w):starts(w)+len-1);
    end
end
rec = repelem((1:nRec)', nW);   % which recording each window came from
y = yRec(rec);
end

function [F, names] = getFeatures(W, fs)
% 75 features per window (time, fractal, spectral, wavelet, entropy, autocorrelation)
W = double(W);
[N, n] = size(W);
Wc = W - mean(W, 2);
d1 = diff(W, 1, 2);
d2 = diff(d1, 1, 2);

% time domain (14)
mob  = sqrt(var(d1,0,2) ./ var(W,0,2));          % Hjorth mobility
comp = sqrt(var(d2,0,2) ./ var(d1,0,2)) ./ mob;  % Hjorth complexity
zcr  = sum(diff(sign(Wc),1,2) ~= 0, 2) / (n-1);
lineLen = sum(abs(d1), 2) / (n-1);
teager  = mean(W(:,2:end-1).^2 - W(:,1:end-2).*W(:,3:end), 2);
F = [mean(W,2), std(W,0,2), skewness(W,0,2), kurtosis(W,0,2), min(W,[],2), max(W,[],2), ...
     max(W,[],2) - min(W,[],2), sqrt(mean(W.^2,2)), mean(abs(Wc),2), lineLen, zcr, mob, comp, teager];
names = {'Mean','Std','Skewness','Kurtosis','Min','Max','PeakToPeak','RMS','MeanAbsDev', ...
         'LineLength','ZeroCrossRate','HjorthMobility','HjorthComplexity','TeagerEnergy'};

% fractal dimensions (2)
Lk   = sum(sqrt(1 + d1.^2), 2);
dmax = max(sqrt((0:n-1).^2 + (W - W(:,1)).^2), [], 2);
katz = log10(n-1) ./ (log10(n-1) + log10(dmax ./ Lk));
nd   = sum(diff(sign(d1),1,2) ~= 0, 2);
petrosian = log10(n) ./ (log10(n) + log10(n ./ (n + 0.4*nd)));
F = [F, katz, petrosian];
names = [names, {'KatzFD','PetrosianFD'}];

% spectrum (10)
nfft = max(256, 2^nextpow2(n));
hannWin = 0.5 - 0.5*cos(2*pi*(0:n-1)/(n-1));
P = abs(fft(Wc .* hannWin, nfft, 2)).^2;
P = P(:, 1:nfft/2+1);
f = (0:nfft/2) * fs / nfft;
Ptot = sum(P, 2) + eps;
bandEdges = [0.5 4; 4 8; 8 13; 13 30; 30 fs/2+1];   % delta theta alpha beta gamma
BP = zeros(N, 5);
for b = 1:5
    BP(:,b) = sum(P(:, f >= bandEdges(b,1) & f < bandEdges(b,2)), 2) ./ Ptot;
end
pn = P ./ Ptot;
specEnt = -sum(pn .* log2(pn + eps), 2) / log2(size(P,2));
cs = cumsum(P, 2) ./ Ptot;
[~, i90] = max(cs >= 0.9, [], 2);
[~, iPk] = max(P, [], 2);
edge90   = reshape(f(i90), [], 1);
peakFreq = reshape(f(iPk), [], 1);
centroid = (P * f') ./ Ptot;
F = [F, BP, log(Ptot), specEnt, edge90, peakFreq, centroid];
names = [names, {'RelPow_Delta','RelPow_Theta','RelPow_Alpha','RelPow_Beta','RelPow_Gamma', ...
                 'LogTotalPower','SpectralEntropy','SpectralEdge90','PeakFreq','SpectralCentroid'}];

% wavelet, db4 with 5 levels (6 bands x 6 = 36)
A = W;
bands = cell(1, 6);
for lev = 1:5
    [A, bands{lev}] = dwtStep(A);
end
bands{6} = A;
bandNames = {'D1','D2','D3','D4','D5','A5'};
E = zeros(N, 6);
for b = 1:6
    E(:,b) = sum(bands{b}.^2, 2);
end
for b = 1:6
    c = bands{b};
    F = [F, mean(abs(c),2), std(c,0,2), log(E(:,b) + eps), E(:,b) ./ sum(E,2), ...
         skewness(c,0,2), kurtosis(c,0,2)]; %#ok<AGROW>
    names = [names, strcat(bandNames{b}, {'_MeanAbs','_Std','_LogEnergy','_RelEnergy','_Skew','_Kurt'})]; %#ok<AGROW>
end

% band power ratios (3)
F = [F, log((BP(:,1) + eps) ./ (BP(:,3) + eps)), log((BP(:,2) + eps) ./ (BP(:,3) + eps)), ...
     log((BP(:,1) + BP(:,2) + eps) ./ (BP(:,3) + BP(:,4) + eps))];
names = [names, {'LogRatio_DeltaAlpha','LogRatio_ThetaAlpha','LogRatio_SlowFast'}];

% amplitude spread (3)
q = prctile(W, [5 25 50 75 95], 2);
F = [F, q(:,5) - q(:,1), q(:,4) - q(:,2), q(:,3) - mean(W,2)];
names = [names, {'Range5to95','IQR','MedianMinusMean'}];

% permutation entropy (2)
F = [F, permEntropy(W, 3), permEntropy(W, 4)];
names = [names, {'PermEntropy3','PermEntropy4'}];

% autocorrelation (5)
F = [F, acfFeatures(Wc)];
names = [names, {'ACF_lag1','ACF_lag5','ACF_lag10','ACF_lag20','ACF_firstZero'}];
end

function [a, d] = dwtStep(x)
% one level of the db4 wavelet transform
lo = [-0.010597401785069  0.032883011666885  0.030841381835561 -0.187034811719093 ...
      -0.027983769416860  0.630880767929859  0.714846570552916  0.230377813308897];
hi = [-0.230377813308897  0.714846570552916 -0.630880767929859 -0.027983769416860 ...
       0.187034811719093  0.030841381835561 -0.032883011666885 -0.010597401785069];
p  = numel(lo) - 1;
xe = [fliplr(x(:,1:p)), x, fliplr(x(:,end-p+1:end))];   % mirror the edges
a  = conv2(xe, lo, 'valid');
d  = conv2(xe, hi, 'valid');
a  = a(:, 2:2:end);
d  = d(:, 2:2:end);
end

function pe = permEntropy(W, order)
% normalised permutation entropy, delay 1
[N, n] = size(W);
m   = n - order + 1;
idx = (1:m)' + (0:order-1);
seg = reshape(W(:, idx), N, m, order);
[~, rk] = sort(seg, 3);
code = sum((rk - 1) .* reshape(order.^(0:order-1), 1, 1, []), 3);
u = unique(code(:));
p = zeros(N, numel(u));
for k = 1:numel(u)
    p(:,k) = sum(code == u(k), 2);
end
p  = p / m;
pe = -sum(p .* log2(p + eps), 2) / log2(factorial(order));
end

function a = acfFeatures(Wc)
% autocorrelation at a few lags + lag where it first drops below zero
n = size(Wc, 2);
nfft = 2^nextpow2(2*n);
Z  = fft(Wc, nfft, 2);
ac = real(ifft(abs(Z).^2, [], 2));
ac = ac(:, 1:n) ./ (ac(:,1) + eps);
[~, firstZero] = max(ac <= 0, [], 2);
a = [ac(:,2), ac(:,6), ac(:,11), ac(:,21), firstZero - 1];
end

function fold = makeFolds(yRec, K, seed)
% give each recording a fold number, same number of recordings per class in each fold
rng(seed);
fold = zeros(numel(yRec), 1);
cls = categories(yRec);
for c = 1:numel(cls)
    idx = find(yRec == cls{c});
    idx = idx(randperm(numel(idx)));
    fold(idx) = mod(0:numel(idx)-1, K)' + 1;
end
end

function [Xtr, Xte] = scaleData(Xtr, Xte)
% z-score using training mean and std only
mu = mean(Xtr, 1);
sd = std(Xtr, 0, 1);
sd(sd == 0) = 1;
Xtr = (Xtr - mu) ./ sd;
Xte = (Xte - mu) ./ sd;
end

function [Ztr, Zte] = applyPCA(Xtr, Xte, keepVar)
% PCA learnt on training data, keep keepVar % of the variance
[coeff, ~, ~, ~, explained, mu] = pca(Xtr);
k = find(cumsum(explained) >= keepVar, 1);
Ztr = (Xtr - mu) * coeff(:, 1:k);
Zte = (Xte - mu) * coeff(:, 1:k);
end

function keep = pickFeatures(X, y, k)
% mRMR feature ranking, keep the top k
if ~isempty(which('fscmrmr'))
    rankIdx = fscmrmr(X, y);
else
    % older MATLAB: rank by ANOVA F-score instead
    [~, ~, g] = unique(y);
    mu0 = mean(X, 1);
    between = zeros(1, size(X,2));
    within  = between;
    for c = 1:max(g)
        Xc = X(g == c, :);
        between = between + size(Xc,1) * (mean(Xc,1) - mu0).^2;
        within  = within + sum((Xc - mean(Xc,1)).^2, 1);
    end
    [~, rankIdx] = sort(between ./ (within + eps), 'descend');
end
keep = rankIdx(1:min(k, numel(rankIdx)));
end

function mdl = trainModel(name, X, y)
switch name
    case 'kNN'
        mdl = fitcknn(X, y, 'NumNeighbors', 5);
    case 'NaiveBayes'
        try
            mdl = fitcnb(X, y);
        catch
            mdl = fitcnb(X, y, 'DistributionNames', 'kernel');
        end
    case 'LDA'
        mdl = fitcdiscr(X, y, 'DiscrimType', 'pseudoLinear');
    case 'SVM'
        t = templateSVM('KernelFunction', 'rbf', 'KernelScale', 'auto', 'BoxConstraint', 10);
        mdl = fitcecoc(X, y, 'Learners', t, 'Coding', 'onevsone');
    case 'RandomForest'
        t = templateTree('NumVariablesToSample', round(sqrt(size(X,2))), 'MaxNumSplits', size(X,1) - 1);
        mdl = fitcensemble(X, y, 'Method', 'Bag', 'NumLearningCycles', 100, 'Learners', t);
end
end

function r = runModel(setName, clfName, X, F, y, tr, te, nSelect, classes)
% train one feature set + classifier on tr and test on te
switch setName
    case 'Raw+PCA'
        [A, B] = scaleData(X(tr,:), X(te,:));
        [A, B] = applyPCA(A, B, 95);
    case 'Features'
        [A, B] = scaleData(F(tr,:), F(te,:));
    case 'Features+mRMR'
        [A, B] = scaleData(F(tr,:), F(te,:));
        keep = pickFeatures(A, y(tr), nSelect);
        A = A(:,keep);
        B = B(:,keep);
end
mdl = trainModel(clfName, A, y(tr));
r = getScores(y(te), predict(mdl, B), classes);
end

function yp = trainCNN(Xtr, ytr, Xte, maxEpochs)
if nargin < 4, maxEpochs = 20; end
% small 1-D CNN on the raw windows (only for comparison)
mu = mean(Xtr(:));
sd = std(Xtr(:));
L  = size(Xtr, 2);
Xtr4 = reshape(((Xtr - mu) / sd)', [L 1 1 size(Xtr,1)]);
Xte4 = reshape(((Xte - mu) / sd)', [L 1 1 size(Xte,1)]);
layers = [
    imageInputLayer([L 1 1], 'Normalization', 'none')
    convolution2dLayer([7 1], 16, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer([4 1], 'Stride', [4 1])
    convolution2dLayer([5 1], 32, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer([4 1], 'Stride', [4 1])
    convolution2dLayer([3 1], 64, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    globalAveragePooling2dLayer
    dropoutLayer(0.3)
    fullyConnectedLayer(numel(categories(ytr)))
    softmaxLayer
    classificationLayer];
opts = trainingOptions('adam', 'MaxEpochs', maxEpochs, 'MiniBatchSize', 64, 'InitialLearnRate', 1e-3, ...
    'Shuffle', 'every-epoch', 'Verbose', false, 'Plots', 'none');
net = trainNetwork(Xtr4, ytr, layers, opts);
yp  = classify(net, Xte4);
end

function yp = trainLSTM(Xtr, ytr, Xte, maxEpochs)
% CNN + BiLSTM on the raw time series (sequence model)
if nargin < 4, maxEpochs = 20; end
mu = mean(Xtr(:));
sd = std(Xtr(:));
Ctr = cell(size(Xtr,1), 1);
for i = 1:size(Xtr,1)
    Ctr{i} = (Xtr(i,:) - mu) / sd;      % 1 x L : one channel, L time steps
end
Cte = cell(size(Xte,1), 1);
for i = 1:size(Xte,1)
    Cte{i} = (Xte(i,:) - mu) / sd;
end
layers = [
    sequenceInputLayer(1, 'Normalization', 'none', 'MinLength', size(Xtr,2))
    convolution1dLayer(7, 16, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    maxPooling1dLayer(4, 'Stride', 4)
    convolution1dLayer(5, 32, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    maxPooling1dLayer(4, 'Stride', 4)
    bilstmLayer(64, 'OutputMode', 'last')
    dropoutLayer(0.3)
    fullyConnectedLayer(numel(categories(ytr)))
    softmaxLayer
    classificationLayer];
opts = trainingOptions('adam', 'MaxEpochs', maxEpochs, 'MiniBatchSize', 64, 'InitialLearnRate', 1e-3, ...
    'Shuffle', 'every-epoch', 'Verbose', false, 'Plots', 'none');
net = trainNetwork(Ctr, ytr, layers, opts);
yp  = classify(net, Cte, 'MiniBatchSize', 64);
end

function r = getScores(yTrue, yPred, classes)
% accuracy, macro-F1, per-class precision/recall and confusion matrix
[~, ti] = ismember(cellstr(yTrue), classes);
[~, pj] = ismember(cellstr(yPred), classes);
n = numel(classes);
cm = accumarray([ti(:) pj(:)], 1, [n n]);   % rows = true, columns = predicted
tp = diag(cm);
r.prec = tp ./ max(sum(cm,1)', 1);
r.rec  = tp ./ max(sum(cm,2), 1);
f1c    = 2 * r.prec .* r.rec ./ max(r.prec + r.rec, eps);
r.acc  = sum(tp) / sum(cm(:));
r.f1   = mean(f1c);
r.cm   = cm;
end

function T = classTable(P, R, classes)
% per-class precision, recall and F1 as mean ± std over folds
F1 = 2 * P .* R ./ max(P + R, eps);
txt = @(M) compose('%.3f ± %.3f', mean(M,2), std(M,0,2));
T = table(categorical(classes(:)), txt(P), txt(R), txt(F1), ...
    'VariableNames', {'Class', 'Precision', 'Recall', 'F1'});
end

function s = pm(v)
% "mean ± std" in percent
v = v(:);
v = v(~isnan(v));
s = sprintf('%.2f ± %.2f', 100*mean(v), 100*std(v));
end

function fig = newFig(name)
% white figure with dark text (also when MATLAB uses the dark theme)
fig = figure('Name', name, 'Color', 'w');
try
    theme(fig, 'light');
catch
end
end
