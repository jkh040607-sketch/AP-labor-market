
%clear all;
%clc;


%cd('..');
dpath = './Data/';
rpath = './Results/';
ipath = './Intermediates/';

addpath(genpath('./toolbox/MFE_Toolbox'))


set(0,'DefaultAxesColorOrder',[0.0,0.0,0.5; 0.6,0.6,0.6],'DefaultAxesLineStyleOrder','-|:|--|-.');

%% Step 1: read in data
data = readtable([dpath, 'Wu and Xia factors.xlsx'], 'Sheet', 'Quarterly_Estimation_Data_v1.cs');
varNames = data.Properties.VariableNames;
for k = 1:numel(varNames)
    assignin('caller', varNames{k}, data.(varNames{k}));
end
importfile([ipath,'estimated_linindices_all.csv']);


% create a time index (for graphs)
time_idx= year + quarter/4 - 1/8;
time_idx2 = yy + qq/4 - 1/8;

importfile([ipath,'emp_vol_graph_data_fullsample.csv'])

time_idx3 = yy + qq/4 - 1/8;


log_initial_claims_ratio = log(initial_claims_ratio);


%% Step 2: run local projection regressions
nlag = 4;


start_idx = max(min(time_idx3(~isnan(initial_claims_ratio))),min(time_idx2(~isnan(combo_ind_1))));
end_idx =  min(max(time_idx3(~isnan(resid_emp_vol_no_wgt))),max(time_idx(~isnan(log_real_mkt))));


in_sample = time_idx >= start_idx & time_idx <= end_idx;
in_sample2 = time_idx2 >= start_idx & time_idx2 <= end_idx;
in_sample3 = time_idx3 >= start_idx & time_idx3 <= end_idx;


target_vars = [real_cons_gth(in_sample),...
               combo_ind_2(in_sample2),...
           initial_claims_ratio(in_sample3)./std(initial_claims_ratio(in_sample3))];%,...
           %resid_emp_vol_no_wgt(in_sample3).^2./std(resid_emp_vol_no_wgt(in_sample3).^2)];

target_labels = {'Real consumption growth',...
                'Skewness index','Initial claims'}; %,'Cross-sectional uncertainty'
                %         
       
predictors1 = [dy(in_sample),initial_claims_ratio(in_sample3),tsp(in_sample),tbl(in_sample)];
predictors2 = predictors1;           
           
log_exret = log_real_mkt(in_sample)-log_real_rf(in_sample);

horizons = [1:9+4];

h = 1;
all_betas = zeros(size(target_vars,2),length(horizons));
all_tstats = zeros(size(target_vars,2),length(horizons));

all_betas2 = zeros(size(target_vars,2),length(horizons));
all_tstats2 = zeros(size(target_vars,2),length(horizons));


all_dy_betas = all_betas;
all_dy_tstats = all_tstats;

dy_subset = dy(in_sample);


for h=1:size(target_vars,2)

    if h > 1
        yy = target_vars(nlag+1:end,h)./std(target_vars(nlag:end,h));
    else
        yy = target_vars(nlag+1:end,h)*100;
    end
    
    xx1 = [ones(length(yy),1),target_vars(nlag:end-1,h),predictors1(nlag:end-1,:)];
    xx2 = ones(length(yy),1);
    for j = 1:nlag
        xx2 = [xx2,target_vars(nlag-j+1:end-j,h)];
    end    
    xx2 = [xx2,predictors2(nlag:end-1,:)];

    rtn_innovations = log_exret(nlag+1:end);
    
    rtn_innovations = rtn_innovations / std(rtn_innovations);
    
    

    for j = 1:length(horizons)
        yy_cum = zeros(length(yy)-horizons(j)+1,1);
        for k = 1:horizons(j)       
           yy_cum = yy_cum + yy(k-1+[1:size(yy_cum,1)]);        
        end    

        
        xx_subset = [xx2(1:end-horizons(j)+1,:),rtn_innovations(1:end-horizons(j)+1)];
        
        if rank(xx_subset) < size(xx_subset,2)
            xx_subset = xx_subset(:,[1,3:end]);
        end    

        [betahat, tstats, ~, vcvnw] = olsnw(yy_cum,xx_subset,0,horizons(j)-1);
        [betahat2, tstats2, ~, ~] = olsnw(yy(k-1+[1:size(yy_cum,1)]),xx_subset,0,horizons(j)-1);
        [betahat_dy, tstats_dy, ~, ~] = olsnw(yy(k-1+[1:size(yy_cum,1)]),dy_subset(1:size(yy_cum,1)),1,horizons(j)-1);

        all_betas(h,j) = betahat(end);
        all_betas2(h,j) = betahat2(end);
        all_tstats(h,j) = tstats(end);
        all_tstats2(h,j) = tstats2(end);
        
        all_dy_betas(h,j) = betahat_dy(end);
        all_dy_tstats(h,j) = tstats_dy(end);

    end

end


%% Step 3: make plot from paper

figure6 = figure('Color',[1 1 1],'Units','inches','Position',[1 1 9.25 3.25]);


endind = 12;

for j= 1:3
    k = 2; % focus on return shocks only 

    subplot1 = subplot(1,3,j,'Parent',figure6,'YGrid','on',...
        'FontName','Palatino');
    box(subplot1,'on');
    hold(subplot1,'on');

    gdata1 = all_betas2(j,1:endind)';

    gdata2 = repmat(all_betas2(j,1:endind)'./all_tstats2(j,1:endind)',1,2)*abs(norminv(0.025,0,1));

    plot2 = boundedline(horizons(1:endind)'-1, gdata1, gdata2,'alpha','transparency',0.2);
    set(plot2(1),'LineWidth',2,'DisplayName','Real Rtn');       
    title(target_labels{j})
 
    xlabel('quarters')
    axis tight

    if j <= 1
        ylabel('percentage points')
    else
        ylabel('standard deviations')
    end    

    plot(horizons(1:endind)'-1,horizons(1:endind)'*0,'Color',[0,0,0],'LineStyle','-','LineWidth',1.5)
    box(subplot1,'on');
    
    xlim_old = xlim + [-1e-6,0];
    ylim_old = ylim+ [+1e-6,-1e-6];
    
    ax_color_tmp = [0.1,0.1,0.1];
    plot(horizons'-1,ylim_old(1)*ones(length(horizons),1),'Color',ax_color_tmp,'LineStyle','-','LineWidth',1)
    plot(horizons'-1,ylim_old(2)*ones(length(horizons),1),'Color',ax_color_tmp,'LineStyle','-','LineWidth',1)

    xlim([min(horizons(1:endind)-1),max(horizons(1:endind)-1)]);
end    

printpdf(gcf, [rpath,'figure6'])


