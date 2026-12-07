clear all;
%clc;



% folder assignments here
dpath = './Data/';
rpath = './Results/';
ipath = './Intermediates/';


addpath('./idrisk_calib')
addpath('./fourier_inversion')
addpath('./toolbox')


set(0,'DefaultAxesColorOrder',[0.0,0.0,0.5; 0.6,0.6,0.6],'DefaultAxesLineStyleOrder','-|:|--|-.');


%% Read in data

data = readtable([dpath, 'Guvenen_Ozkan_Song_data.xlsx'], 'Sheet', 'GOS_data_small2');
varNames = data.Properties.VariableNames;
for k = 1:numel(varNames)
    assignin('caller', varNames{k}, data.(varNames{k}));
end


thirdmom_1yr = skew_1yr.*(sd_1yr.^(3/2));
thirdmom_5yr = skew_5yr.*(sd_5yr.^(3/2));
           
std_thirdmom_5yr = (thirdmom_5yr - nanmean(thirdmom_5yr)) / nanstd(thirdmom_5yr);
std_thirdmom_1yr = (thirdmom_1yr - mean(thirdmom_1yr)) / std(thirdmom_1yr);


sk90_5yr = (s_9050_5yr-s_5010_5yr)./(s_9050_5yr+s_5010_5yr);
sk90_1yr = (s_9050_1yr-s_5010_1yr)./(s_9050_1yr+s_5010_1yr);
s_9010_1yr = s_9050_1yr + s_5010_1yr;


std_sk90_5yr = (sk90_5yr - nanmean(sk90_5yr)) / nanstd(sk90_5yr);
std_sk90_1yr = (sk90_1yr - nanmean(sk90_1yr)) / nanstd(sk90_1yr);
std_s_9010_1yr = (s_9010_1yr - nanmean(s_9010_1yr)) / nanstd(s_9010_1yr);


recession_dates = [(1926+10/12) (1927+11/12); ...
                   (1929+8/12)  (1933+3/12); ... 
                   (1937+5/12)  (1938+6/12); ... 
                   (1945+2/12)  (1945+10/12); ... 
                   (1948+11/12) (1949+10/12); ... 
                   (1953+7/12)  (1954+5/12); ... 
                   (1957+8/12)  (1958+4/12); ... 
                   (1960+4/12)  (1961+2/12); ... 
                   (1969+12/12) (1970+11/12); ... 
                   (1973+11/12) (1975+3/12); ... 
                   (1980+1/12)  (1980+7/12); ... 
                   (1981+7/12)  (1982+11/12);...
                   (1990+7/12)  (1991+3/12);...
                   (2001+3/12)  (2001+11/12);...
                   (2007+12/12) (2009+6/12)];


%% Build up lag transformation matrix (tabulated in table A.4)

lag_trans_matrix = [];
midas_maxlag = 8;
for j = 1:4
    new_vec = [ones(j,1);zeros(midas_maxlag-j,1)];
    if j < 4
        lag_trans_matrix = [lag_trans_matrix,new_vec];
    end
    if j > 1 
        new_vec(1:j-1) = 0;
        lag_trans_matrix = [lag_trans_matrix,new_vec];
    end
end    


Alphas = [0.1,1:2:5];
Betas = [9:-2:1];


nlags = 8;
abcissae1 = [1:8]' / (1+8);   
abcissae2 = [1:4]' / (1+4);                
     
Alphas = [0.1,1:2:5];
Betas = [9:-2:1];


for j = 1:length(Alphas)
    for k = 1:length(Betas)
        tmp1 = betapdf(abcissae1,Alphas(j),Betas(k));
        tmp2 = betapdf(abcissae2,Alphas(j),Betas(k));
        tmp1 = tmp1/sum(tmp1);
        tmp2 = tmp2/sum(tmp2);
        lag_trans_matrix = [lag_trans_matrix,[tmp2; zeros(4,1)],tmp1];
    end    
end       


% reshape lag transformation matrix for csv
lag_trans_matrix_out = {};
for j = 1:size(lag_trans_matrix, 2)
    tmp = lag_trans_matrix(:,j);
    if j <= 6
        tmp1 = round(100.*tmp(1:4)');
        tmp2 = [num2cell(tmp1), cell(1,9)];
        lag_trans_matrix_out = [lag_trans_matrix_out; tmp2];
    elseif mod(j,2) == 1
        tmp1 = round(100.*tmp(1:4)');
    else
        tmp2 = round(100.*tmp');
        tmp2 = [num2cell(tmp1), cell(1,1), num2cell(tmp2)];
        lag_trans_matrix_out = [lag_trans_matrix_out; tmp2];
    end
end


for i = 1:size(lag_trans_matrix_out,1)
    for j = 1:size(lag_trans_matrix_out,2)
        if max(ismissing(lag_trans_matrix_out{i,j}))
            lag_trans_matrix_out{i,j} = '';
        elseif isnumeric(lag_trans_matrix_out{i,j})
            lag_trans_matrix_out{i,j} = num2str(lag_trans_matrix_out{i,j});
        end
    end
end


texify([rpath,'tableA4.tex'],lag_trans_matrix_out)




%% Estimate skewness index for idiosyncratic shock process
% Create vector IN_SAMPLE, to keep track of observations in relevant date
% range. Annual wage data are available starting in 1978.




%importfile([dpath,'wu_xia_factors.csv']);
data = readtable([dpath, 'Wu and Xia factors.xlsx'], 'Sheet', 'wu_xia_factors.csv');
varNames = data.Properties.VariableNames;
for k = 1:numel(varNames)
    assignin('caller', varNames{k}, data.(varNames{k}));
end




% create a time index (for graphs)
time_idx= yy + qq/4 - 1/8;




in_sample = [1:length(time_idx)]';
in_sample = in_sample(time_idx > 1978 & time_idx < 2012); 




time_trend = (in_sample - in_sample(1))/(in_sample(end) - in_sample(1)); 


nvar = 109;
ntrans = size(lag_trans_matrix,2);


% choosing number of terms in moving average for temporary 
ma_length = 2;
in_sample0 = [in_sample(1)-(ma_length-1):in_sample(1)-1]';


ntrim = 50;




full_sample = [8:length(time_idx)]';




% reading in MA data (generates a monthly series of overlapping quarterly
% indices)
%importfile([dpath,'wu_xia_factors_ma.csv']);


data = readtable([dpath, 'Wu and Xia factors.xlsx'], 'Sheet', 'wu_xia_factors_ma.csv');
varNames = data.Properties.VariableNames;
for k = 1:numel(varNames)
    assignin('caller', varNames{k}, data.(varNames{k}));
end


time_idx_ma = yy_ma + mm_ma/12 - 1/24;


in_sample = [1:length(time_idx)]';
in_sample = in_sample(time_idx > 1978 & time_idx < 2012); 


full_sample_ma = [22:length(time_idx_ma)]';
lag_trans_matrix_ma = kron(lag_trans_matrix,[1;0;0]);
lag_trans_matrix_ma(end-1:end,:) = [];




% transform MIDAS variables as needed
midas_transformed_vars = zeros(length(in_sample),ntrans,nvar);
midas_transformed_vars_full = zeros(length(full_sample),ntrans,nvar);
midas_transformed_vars0 = zeros(length(in_sample0),ntrans,nvar);


midas_transformed_vars_fullma = zeros(length(full_sample_ma),ntrans,nvar);


for j = 1:nvar
    xx_tmp = [];
    xxf_tmp = [];
    xx0_tmp = [];
    for kk = 1:8
        eval(['xx_tmp = [xx_tmp,v',num2str(j),'(in_sample-kk+1)];']);
        eval(['xxf_tmp = [xxf_tmp,v',num2str(j),'(full_sample-kk+1)];']);
        eval(['xx0_tmp = [xx0_tmp,v',num2str(j),'(in_sample0-kk+1)];']);
    end    
    
    midas_transformed_vars(:,:,j) = xx_tmp*lag_trans_matrix;
    midas_transformed_vars_full(:,:,j) = xxf_tmp*lag_trans_matrix;
    midas_transformed_vars0(:,:,j) = xx0_tmp*lag_trans_matrix;
    
    xx_tmp_ma = [];
    for kk = 1:22
        eval(['xx_tmp_ma = [xx_tmp_ma,v_ma',num2str(j),'(full_sample_ma-kk+1)];']);
    end  
    midas_transformed_vars_fullma(:,:,j) = xx_tmp_ma*lag_trans_matrix_ma;
end    




% setting up targets here
targets_1yr = [s_5010_1yr,s_9050_1yr,sd_1yr.^2,skew_1yr.*(sd_1yr.^(3/2))];
targets_5yr = [s_5010_5yr(1:end-4),s_9050_5yr(1:end-4),sd_5yr(1:end-4).^2,...
skew_5yr(1:end-4).*(sd_5yr(1:end-4).^(3/2))];




vcategories = xlsread([dpath,'Wu and Xia factors.xlsx'],'wu_xia_categories','A2:A110');


ncat = max(vcategories);


rho_grid = [0:0.005:0.85]';
combo_ssr = rho_grid*0;
combo_ssr2 = rho_grid*0;




combo_r2 = repmat(rho_grid*0,1,2);


sub_combo_r2 = zeros(ncat,2,length(rho_grid));


combo_method = '3prf';


% third central moment at 1 and 5 year horizons, respectively
Y_ols = [targets_1yr(:,4);targets_5yr(:,4)];




% demeaning y by time (absorbs a horizon-specific intercept)
Y_ols_dm = Y_ols;
Y_ols_dm(1:33) = Y_ols(1:33) - mean(Y_ols(1:33));
Y_ols_dm(34:end) = Y_ols(34:end) - mean(Y_ols(34:end));


% preallocating memory to store subindices
all_subindices = cell(length(rho_grid),1);


% looping over potential values of the rho parameter here
% will select the best value of rho from the grid below
parfor kk = 1:length(rho_grid)


    rho_curr = rho_grid(kk); %0.5;


    all_params = zeros(nvar,ntrans);
    all_ssr = zeros(nvar,ntrans);
    best_params = zeros(nvar,1);
    best_ssr = zeros(nvar,1);
    best_midas_ind = zeros(nvar,1);
    best_ZZ = zeros(length(Y_ols),nvar);
    best_linidx = zeros(size(midas_transformed_vars,1)+ma_length-1,nvar);
    best_linidx_full = zeros(size(midas_transformed_vars_full,1),nvar);


    % loop over variables here, to find the best transformation
    for kkk = 1:nvar


        all_ZZ = zeros(length(Y_ols),ntrans);
        all_linidx = zeros(size(midas_transformed_vars,1)+ma_length-1,nvar);
        all_linidx_full = zeros(size(midas_transformed_vars_full,1),nvar);
        for h = 1:ntrans
            % creating submatrix x_sp to indicate which variables are allowed
            % to matter for skewness of permanent shocks;


            x_sp = [midas_transformed_vars0(:,h,kkk);midas_transformed_vars(:,h,kkk)]';


            % populating MIDAS matrices here
            XX_1 = zeros(size(targets_1yr,1),7+ma_length,size(x_sp,1));
            XX_5 = zeros(size(targets_1yr,1),23+ma_length,size(x_sp,1));
            % outer loop is over predictors. Inner loop is over time
            for j = 1:size(x_sp,1)
                xtmp = x_sp(j,:);
                for t = 1:size(targets_1yr,1)
                    offset = ma_length - 1;
                    XX_1(t,:,j) = xtmp((4*t+4+offset):-1:(4*t-3));
                    if t < size(targets_1yr,1)-3
                        XX_5(t,:,j) = xtmp((4*t+20+offset):-1:(4*t-3));   
                    end    
                end
            end    


            [~,~,Z_1,Z_5] = skewreg_midas_obj([zeros(1,3),rho_curr],ma_length,Y_ols',XX_1,XX_5);


            ZZ = [ones(33,1),zeros(33,1),Z_1; zeros(29,1),ones(29,1),Z_5(1:end-4,:);];
            all_ZZ(:,h) = ZZ(:,end);


            params_tmp = ZZ \ Y_ols;
            all_params(kkk,h) = params_tmp(end);
            all_ssr(kkk,h) = sum((Y_ols - ZZ*params_tmp).^2);
            
            all_linidx(:,h) = x_sp'*params_tmp(end);
            all_linidx_full(:,h) = midas_transformed_vars_full(:,h,kkk)*params_tmp(end);
            all_linidx_full(:,h) = all_linidx_full(:,h) - mean(all_linidx(:,h));
            all_linidx(:,h) = all_linidx(:,h) - mean(all_linidx(:,h));


        end


        % save coeffs from best-fitting model
        compmat_tmp = sortrows([all_ssr(kkk,:)',all_params(kkk,:)',[1:ntrans]'],1);
        best_params(kkk) = compmat_tmp(1,2);
        best_ssr(kkk) = compmat_tmp(1,1);   
        best_midas_ind(kkk) = compmat_tmp(1,3);
        best_ZZ(:,kkk) = best_params(kkk)*all_ZZ(:,compmat_tmp(1,3));
        best_linidx(:,kkk) = all_linidx(:,compmat_tmp(1,3));
        best_linidx_full(:,kkk) = all_linidx_full(:,compmat_tmp(1,3));


    end    


    % rank individual forecasting variables here.
    [~,ranks] = sort(best_ssr);
    
    % calculating forecast combos here;
    combo_weights = 1./best_ssr;
    % assign zero weight to the NTRIM worst-performing models;
    combo_weights(ranks(end-ntrim+1:end)) = 0;
    combo_weights = combo_weights./sum(combo_weights);
    combo_linidx = best_linidx*combo_weights;
   
    % calibrating combination index here
    x_sp = combo_linidx';
    XX_1 = zeros(size(targets_1yr,1),7+ma_length,size(x_sp,1));
    XX_5 = zeros(size(targets_1yr,1),23+ma_length,size(x_sp,1));
    
    % outer loop is over predictors. Inner loop is over time
    for j = 1:size(x_sp,1)
        xtmp = x_sp(j,:);
        for t = 1:size(targets_1yr,1)
            offset = ma_length - 1;
            XX_1(t,:,j) = xtmp((4*t+4+offset):-1:(4*t-3));
            if t < size(targets_1yr,1)-3
                XX_5(t,:,j) = xtmp((4*t+20+offset):-1:(4*t-3));   
            end    
        end
    end    
    
    [~,~,Z_1,Z_5] = skewreg_midas_obj([zeros(1,3),rho_curr],ma_length,Y_ols',XX_1,XX_5);


    ZZ = [ones(33,1),zeros(33,1),Z_1; zeros(29,1),ones(29,1),Z_5(1:end-4,:);];


    params_tmp = ZZ \ Y_ols;
    resids1 = (Y_ols - ZZ*params_tmp);


    combo_ssr(kk) = sum(resids1.^2);




    best_ZZ_dm = best_ZZ;
    best_ZZ_dm(1:33,:) = best_ZZ_dm(1:33,:) - repmat(mean(best_ZZ_dm(1:33,:)),33,1);
    best_ZZ_dm(34:end,:) = best_ZZ_dm(34:end,:) - repmat(mean(best_ZZ_dm(34:end,:)),29,1);




    % use 3PRF to get forecasts instead here
    [forecasts pointests avarests] = estimate3PRF(Y_ols_dm,best_ZZ_dm,1);


    resids2 = Y_ols_dm - forecasts;
    combo_ssr2(kk) = sum((Y_ols_dm - forecasts).^2);
  
    combo_r2(kk,:) = [1-sum(resids1(1:33).^2)/sum(Y_ols_dm(1:33).^2),...
                      1-sum(resids1(34:end).^2)/sum(Y_ols_dm(34:end).^2)];
                       
    subindices = zeros(size(best_linidx,1),ncat);
    r2_tmp = zeros(ncat,2);
    
    for kkk = 1:ncat
        
        combo_weights = 1./best_ssr(vcategories == kkk);
        combo_linidx = best_linidx(:,vcategories == kkk)*combo_weights;


        % calibrating combination index here
        x_sp = combo_linidx';
        XX_1 = zeros(size(targets_1yr,1),7+ma_length,size(x_sp,1));
        XX_5 = zeros(size(targets_1yr,1),23+ma_length,size(x_sp,1));


        % outer loop is over predictors. Inner loop is over time
        for j = 1:size(x_sp,1)
            xtmp = x_sp(j,:);
            for t = 1:size(targets_1yr,1)
                offset = ma_length - 1;
                XX_1(t,:,j) = xtmp((4*t+4+offset):-1:(4*t-3));
                if t < size(targets_1yr,1)-3
                    XX_5(t,:,j) = xtmp((4*t+20+offset):-1:(4*t-3));   
                end    
            end
        end    


        [~,~,Z_1,Z_5] = skewreg_midas_obj([zeros(1,3),rho_curr],ma_length,Y_ols',XX_1,XX_5);


        ZZ = [ones(33,1),zeros(33,1),Z_1; zeros(29,1),ones(29,1),Z_5(1:end-4,:);];


        params_tmp = ZZ \ Y_ols;
        resids1 = (Y_ols - ZZ*params_tmp);
        
        subindices(:,kkk) = combo_linidx*params_tmp(end)
        
        r2_tmp(kkk,:) = [1-sum(resids1(1:33).^2)/sum(Y_ols_dm(1:33).^2),...
                                1-sum(resids1(34:end).^2)/sum(Y_ols_dm(34:end).^2)];

    end    
    sub_combo_r2(:,:,kk) = r2_tmp;
    all_subindices{kk} = subindices;
     
end


%% select the best-fitting rho
rho_curr = rho_grid(combo_ssr2 == min(combo_ssr2)); %0.5;


%% now, rerun everything for the best fitting rho. 
all_params = zeros(nvar,ntrans);
all_ssr = zeros(nvar,ntrans);
best_params = zeros(nvar,1);
best_ssr = zeros(nvar,1);
best_midas_ind = zeros(nvar,1);
best_ZZ = zeros(length(Y_ols),nvar);
best_linidx = zeros(size(midas_transformed_vars,1)+ma_length-1,nvar);
best_linidx_full = zeros(size(midas_transformed_vars_full,1),nvar);
best_linidx_fullma = zeros(size(midas_transformed_vars_fullma,1),nvar);


for kkk = 1:nvar


    all_ZZ = zeros(length(Y_ols),ntrans);
    all_linidx = zeros(size(midas_transformed_vars,1)+ma_length-1,nvar);
    all_linidx_full = zeros(size(midas_transformed_vars_full,1),nvar);
    all_linidx_fullma = zeros(size(midas_transformed_vars_fullma,1),nvar);
    for h = 1:ntrans
        % creating submatrix x_sp to indicate which variables are allowed
        % to matter for skewness of permanent shocks;
        x_sp = [midas_transformed_vars0(:,h,kkk);midas_transformed_vars(:,h,kkk)]';

        % populating MIDAS matrices here
        XX_1 = zeros(size(targets_1yr,1),7+ma_length,size(x_sp,1));
        XX_5 = zeros(size(targets_1yr,1),23+ma_length,size(x_sp,1));
        % outer loop is over predictors. Inner loop is over time
        for j = 1:size(x_sp,1)
            xtmp = x_sp(j,:);
            for t = 1:size(targets_1yr,1)
                offset = ma_length - 1;
                XX_1(t,:,j) = xtmp((4*t+4+offset):-1:(4*t-3));
                if t < size(targets_1yr,1)-3
                    XX_5(t,:,j) = xtmp((4*t+20+offset):-1:(4*t-3));   
                end    
            end
        end    
        [~,~,Z_1,Z_5] = skewreg_midas_obj([zeros(1,3),rho_curr],ma_length,Y_ols',XX_1,XX_5);
        ZZ = [ones(33,1),zeros(33,1),Z_1; zeros(29,1),ones(29,1),Z_5(1:end-4,:);];
        all_ZZ(:,h) = ZZ(:,end);


        params_tmp = ZZ \ Y_ols;
        all_params(kkk,h) = params_tmp(end);
        all_ssr(kkk,h) = sum((Y_ols - ZZ*params_tmp).^2);


        all_linidx(:,h) = x_sp'*params_tmp(end);
        all_linidx_full(:,h) = midas_transformed_vars_full(:,h,kkk)*params_tmp(end);
        all_linidx_full(:,h) = all_linidx_full(:,h) - mean(all_linidx(:,h));
        all_linidx_fullma(:,h) = midas_transformed_vars_fullma(:,h,kkk)*params_tmp(end);
        all_linidx_fullma(:,h) = all_linidx_fullma(:,h) - mean(all_linidx(:,h));
        all_linidx(:,h) = all_linidx(:,h) - mean(all_linidx(:,h));


    end


    % save coeffs from best-fitting model
    compmat_tmp = sortrows([all_ssr(kkk,:)',all_params(kkk,:)',[1:ntrans]'],1);
    best_params(kkk) = compmat_tmp(1,2);
    best_ssr(kkk) = compmat_tmp(1,1);   
    best_midas_ind(kkk) = compmat_tmp(1,3);
    best_ZZ(:,kkk) = best_params(kkk)*all_ZZ(:,compmat_tmp(1,3));
    best_linidx(:,kkk) = all_linidx(:,compmat_tmp(1,3));
    best_linidx_full(:,kkk) = all_linidx_full(:,compmat_tmp(1,3));
    best_linidx_fullma(:,kkk) = all_linidx_fullma(:,compmat_tmp(1,3));


end    

[~,ranks] = sort(best_ssr);


% calculating forecast combos here;
combo_weights = 1./best_ssr;
% assign zero weight to the NTRIM worst-performing models;
combo_weights(ranks(end-ntrim+1:end)) = 0;
combo_weights = combo_weights./sum(combo_weights);
combo_linidx = best_linidx*combo_weights;


% calibrating combination index here
x_sp = combo_linidx';
XX_1 = zeros(size(targets_1yr,1),7+ma_length,size(x_sp,1));
XX_5 = zeros(size(targets_1yr,1),23+ma_length,size(x_sp,1));


% outer loop is over predictors. Inner loop is over time
for j = 1:size(x_sp,1)
    xtmp = x_sp(j,:);
    for t = 1:size(targets_1yr,1)
        offset = ma_length - 1;
        XX_1(t,:,j) = xtmp((4*t+4+offset):-1:(4*t-3));
        if t < size(targets_1yr,1)-3
            XX_5(t,:,j) = xtmp((4*t+20+offset):-1:(4*t-3));   
        end    
    end
end    


[~,~,Z_1,Z_5,graph_ma_1yr,graph_ma_5yr] = skewreg_midas_obj([zeros(1,3),rho_curr],ma_length,Y_ols',XX_1,XX_5);


ZZ = [ones(33,1),zeros(33,1),Z_1; zeros(29,1),ones(29,1),Z_5(1:end-4,:);];

params_tmp = ZZ \ Y_ols;


% use inverse MSE weights to build a simple combination forecast
combo_linidx = best_linidx*combo_weights*params_tmp(end);
combo_linidx_full = best_linidx_full*combo_weights*params_tmp(end);
combo_linidx_fullma = best_linidx_fullma*combo_weights*params_tmp(end);




% demean the third central moments
Y_ols_dm = Y_ols;
Y_ols_dm(1:33) = Y_ols(1:33) - mean(Y_ols(1:33));
Y_ols_dm(34:end) = Y_ols(34:end) - mean(Y_ols(34:end));


best_ZZ_dm = best_ZZ;
best_ZZ_dm(1:33,:) = best_ZZ_dm(1:33,:) - repmat(mean(best_ZZ_dm(1:33,:)),33,1);
best_ZZ_dm(34:end,:) = best_ZZ_dm(34:end,:) - repmat(mean(best_ZZ_dm(34:end,:)),29,1);




% now, run 3PRF to get the skewness index
[forecasts pointests avarests] = estimate3PRF(Y_ols_dm,best_ZZ_dm,1);
 
% Take the 3PRF weights and apply to the univariate forecast from each
% one of the predictor variables
combo_linidx2 = best_linidx*pointests.alpha;




% calibrating 3PRF index (combination index #2) here via subsequent regression. Pick up
% a scaling coefficient by running a regression on the single linear index
x_sp = combo_linidx2';
XX_1 = zeros(size(targets_1yr,1),7+ma_length,size(x_sp,1));
XX_5 = zeros(size(targets_1yr,1),23+ma_length,size(x_sp,1));


% take relevant linear combinations of predictions for relevant horizons
% outer loop is over predictors. Inner loop is over time
for j = 1:size(x_sp,1)
    xtmp = x_sp(j,:);
    for t = 1:size(targets_1yr,1)
        offset = ma_length - 1;
        XX_1(t,:,j) = xtmp((4*t+4+offset):-1:(4*t-3));
        if t < size(targets_1yr,1)-3
            XX_5(t,:,j) = xtmp((4*t+20+offset):-1:(4*t-3));   
        end    
    end
end    
[~,~,Z_1,Z_5,graph_ma_1yr,graph_ma_5yr] = skewreg_midas_obj([zeros(1,3),rho_curr],ma_length,Y_ols',XX_1,XX_5);

ZZ = [ones(33,1),zeros(33,1),Z_1; zeros(29,1),ones(29,1),Z_5(1:end-4,:);];
scaling_params_linidx2 = ZZ \ Y_ols;

resids2 = Y_ols - ZZ*scaling_params_linidx2;

combo_r2_2 = [1-sum(resids2(1:33).^2)/sum(Y_ols_dm(1:33).^2),...
              1-sum(resids2(34:end).^2)/sum(Y_ols_dm(34:end).^2)];


% these are rescaled versions of the indices.
combo_linidx2 = best_linidx*pointests.alpha*scaling_params_linidx2(end);
combo_linidx2_full = best_linidx_full*pointests.alpha*scaling_params_linidx2(end);
combo_linidx2_fullma = best_linidx_fullma*pointests.alpha*scaling_params_linidx2(end);




% making a table that reports overall performance of the index and breaks
% down performance of various subindices (Table A.5)
performance_table = cell(ncat+3,5);


performance_table{1,1} = 'All variables (3PRF)';
performance_table{1,2} = num2str(nvar);
performance_table{1,3} = num2str(100*combo_r2_2(1), '% 10.1f');
performance_table{1,4} = num2str(100*combo_r2_2(2), '% 10.1f');
performance_table{1,5} = num2str(100, '% 10.1f');

performance_table{3,1} = 'All variables (Combination)';
performance_table{3,2} = num2str(nvar);
performance_table{3,3} = num2str(100*combo_r2(rho_grid == rho_curr,1), '% 10.1f');
performance_table{3,4} = num2str(100*combo_r2(rho_grid == rho_curr,2), '% 10.1f');
performance_table{3,5} = num2str(100*corr(combo_linidx,combo_linidx2), '% 10.1f');


% now loop over rows to tabulate subcomponents

catlabels = {'Real output and income', 'Employment and hours', 'Consumption',...
    'Housing starts and sales', 'Real inventories, orders, and unfilled orders',...
    'Stock returns and predictability state variables', 'Exchange rates',...
    'Interest rates', 'Money and credit quantity aggregates',...
    'Price indices', 'Average hourly earnings', 'Consumer expectations' };


r2_subindices = sub_combo_r2(:,:,rho_grid == rho_curr);
subindices = all_subindices{rho_grid == rho_curr};


subindices_corrs = zeros(ncat,1);
for j = 1:ncat
    subindices_corrs(j,1) = corr(subindices(:,j),combo_linidx2);
end


[~,taborder] = sort(-subindices_corrs(:,1));


for j = 1:ncat
    
    % collect R2 and correlation values
    performance_table{3+j,1} = catlabels{j};
    performance_table{3+j,2} = num2str(sum(vcategories == j));
    performance_table{3+j,3} = num2str(100*r2_subindices(j,1), '% 10.1f');
    performance_table{3+j,4} = num2str(100*r2_subindices(j,2), '% 10.1f');
    performance_table{3+j,5} = num2str(100*subindices_corrs(j), '% 10.1f');
    
end    

% reorder rows descending
performance_table_sorted = performance_table;
for j = 1:ncat
    performance_table_sorted{3+j,1} = performance_table{3+taborder(j),1};
    performance_table_sorted{3+j,2} = performance_table{3+taborder(j),2};
    performance_table_sorted{3+j,3} = performance_table{3+taborder(j),3};
    performance_table_sorted{3+j,4} = performance_table{3+taborder(j),4};
    performance_table_sorted{3+j,5} = performance_table{3+taborder(j),5};
end   


texify([rpath,'tableA5'],performance_table_sorted);


weights_3prf = pointests.alpha*scaling_params_linidx2(end);

% write linear index to disk for use in subsequent steps
csvwrite_with_headers([ipath,'skew_indices_hd2.csv'],[yy(full_sample),qq(full_sample),combo_linidx_full,combo_linidx2_full],...
                     {'yy','qq','combo_ind_1','combo_ind_2'});


save([ipath,'HD_post_v2.mat']);                  
       
 

%% Figure 1 panel A
nline = 40;

figure1panelA = figure('Color',[1 1 1],'Units','inches','Position',[1 1 9.25 6.75],'visible','on');

subplot1 = subplot(3,1,1:2,'Parent',figure1panelA,'YGrid','on',...
    'FontName','Palatino');
box(subplot1,'on');
hold(subplot1,'on');

plot1 = plot(time_idx(full_sample),[combo_linidx2_full,combo_linidx_full],...
            'Color',[0,0,0.5],'LineWidth',2);
set(plot1(1),'DisplayName','3PRF','Color',[0,0,0.5],'LineWidth',2);
set(plot1(2),'DisplayName','Combination','LineWidth',1,'Marker','s','MarkerSize',6,'LineStyle',':');

plot1 = plot(time_idx(full_sample),best_linidx_full(:,ranks(nline:-1:1)), 'HandleVisibility','off');

for j = 1:nline
    alph = (j-1)/nline /1.15;
    set(plot1(nline-j+1),'Color',[0.3,0.3,0.3]*(1-alph)+[1,1,1]*alph,'LineStyle','-');
end

plot1 = plot(time_idx(full_sample),[combo_linidx2_full,combo_linidx_full],...
            'Color',[0,0,0.5],'LineWidth',2, 'HandleVisibility','off');
set(plot1(1),'DisplayName','3PRF','Color',[0,0,0.5],'LineWidth',2);
set(plot1(2),'DisplayName','Combination','LineWidth',1,'Marker','s','MarkerSize',6,'LineStyle',':');
   
corr(combo_linidx_full(2:end),combo_linidx_full(1:end-1))^(1/3);

xlabel('Year','FontName','Palatino','FontSize',10);
ylabel('Fitted 3^{rd} central moment, demeaned','FontName','Palatino','FontSize',10);

axis([1962,2013,-0.06,0.04]);

shade(recession_dates(:,1), recession_dates(:,2), [0.75,0.85,1]);

legend([plot1(1),plot1(2)], 'Location','SouthWest');

printpdf(gcf,[rpath,'figure1panelA']);


%% Figure 1 panel B
figure1panelB = figure('Color',[1 1 1],'Units','inches','Position',[1 1 9.25 6.75],'visible','on');

subplot1 = subplot(3,2,5,'Parent',figure1panelB,'YGrid','on',...
    'FontName','Palatino');
box(subplot1,'on');
hold(subplot1,'on');

plot1_4 = plot(repmat(year_gos+1,1,2),...
    [Y_ols(1:33),ZZ(1:33,:)*scaling_params_linidx2],'LineWidth',3); %changed from ZZ_trunc

set(plot1_4(1),'DisplayName','Actual');
set(plot1_4(2),'DisplayName','Fitted','LineStyle','none',...
                'Marker','o','LineWidth',1.25,'MarkerSize',7);

axis([1979,2011,-0.45,0]);

shade(recession_dates(:,1), recession_dates(:,2), [0.75,0.85,1] );

legend([plot1_4(1), plot1_4(2)], 'Location','SouthWest')

xlabel('Year','FontName','Palatino','FontSize',10);
ylabel('3^{rd} central moment','FontName','Palatino','FontSize',10);

printpdf(gcf,[rpath,'figure1panelB']);


%% Figure 1 panel B
figure1panelC = figure('Color',[1 1 1],'Units','inches','Position',[1 1 9.25 6.75],'visible','on');

subplot1 = subplot(3,2,6,'Parent',figure1panelC,'YGrid','on',...
    'FontName','Palatino');
box(subplot1,'on');
hold(subplot1,'on');

plot1_4 = plot(repmat(year_gos(1:29)+5,1,2),...
    [Y_ols(34:end),ZZ(34:end,:)*scaling_params_linidx2],'LineWidth',3); %changed from ZZ_trunc

set(plot1_4(1),'DisplayName','Actual');
set(plot1_4(2),'DisplayName','Fitted','LineStyle','none',...
                'Marker','o','LineWidth',1.25,'MarkerSize',7);

axis([1979,2011,-0.4,0.05]);

shade(recession_dates(:,1), recession_dates(:,2), [0.75,0.85,1] );

xlabel('Year','FontName','Palatino','FontSize',10);
ylabel('3^{rd} central moment','FontName','Palatino','FontSize',10);

printpdf(gcf,[rpath,'figure1panelC']);
