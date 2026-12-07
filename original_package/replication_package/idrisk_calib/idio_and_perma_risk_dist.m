
%clear all;
%clc;


%cd('..');
dpath = './Data/';
rpath = './Results/';
ipath = './Intermediates/';

load([ipath,'HD_post_v2.mat']);  

addpath('./idrisk_calib')
addpath('./fourier_inversion')
addpath('./toolbox')

set(0,'DefaultAxesColorOrder',[0.0,0.0,0.5; 0.6,0.6,0.6],'DefaultAxesLineStyleOrder','-|:|--|-.');
                
     


%% Next, we plot the implied cross-sectional quantiles and transition probabilities for the full sample period

linidx_qtrly = combo_linidx2 / std(combo_linidx2);
linidx_qtrly_fullsample = combo_linidx2_full / std(combo_linidx2);
        
time_idx_unobs = time_idx(full_sample); 


% identifying expansion years and recession years as classified by GOS
recession_ind = (year_gos == 1979)|(year_gos == 1989)|...
                (year_gos == 1999)|(year_gos == 2006);
expansion_ind = (year_gos == 1983)|(year_gos == 1984)|(year_gos == 1993)|...
                (year_gos == 1994)|(year_gos == 2002);
            
            
recession_ind_1yr = (year_gos == 1980)|(year_gos == 1981)|(year_gos == 1982)|...
                    (year_gos == 1990)|(year_gos == 1991)|(year_gos == 2000)|...
                (year_gos == 2001)|(year_gos == 2007)|(year_gos == 2008)|(year_gos == 2009);     
expansion_ind_1yr = ~recession_ind_1yr;            

recession_ind = recession_ind(1:end-4);
expansion_ind = expansion_ind(1:end-4);
bus_cycle_ind_5yr = [recession_ind,expansion_ind];
bus_cycle_ind_1yr = [recession_ind_1yr,expansion_ind_1yr];




%% Use Fourier inversion to compute moments using the income process

% vector of calibrated parameters (with some transformations) is input here.
params1=[-2.0166, -2.0020, -0.0099, -4.3820, -0.5108, 0.4055 , 0,    9.2103 ,   9.2103  , -1.0498, -0.7985];
ma_length = 2;

tic
[target_moments, fitted_quantiles_5yr,fitted_intensities,fitted_quantiles_1yr,fitted_quantiles_3yr,p] = ...
                     getmoments_3state_poissgammix2(params1,linidx_qtrly,...
                                         bus_cycle_ind_1yr,bus_cycle_ind_5yr,...
                                         ma_length,'parse_params_v3','get_target_moments_v1',1);
toc    




%% compare fitted time series with data and tabulate parameters (Table 1, A.7)

calibration_targets = xlsread([dpath,'Guvenen_Ozkan_Song_data.xlsx'],'calibration_targets','C2:C20');
calibration_targets(6) = calibration_targets(6) - calibration_targets(5);

% Pulling in time-series moments from GOS Appendix Table
data = readtable([dpath, 'Guvenen_Ozkan_Song_data.xlsx'], 'Sheet', 'GOS_data_small');
varNames = data.Properties.VariableNames;
for k = 1:numel(varNames)
    assignin('caller', varNames{k}, data.(varNames{k}));
end


calibration_targets_time = zeros(length(year_gos),3,3);
          
% First set of moments (differences between mean and median)          
tmp1 = [xs_mean_1yr-p50_1yr,xs_mean_3yr-p50_3yr,xs_mean_5yr-p50_5yr];
calibration_targets_time(:,:,1) = (tmp1 - repmat(nanmean(tmp1),length(year_gos),1))./...
                                   repmat(nanstd(tmp1),length(year_gos),1);
          
% Second set of moments (right tail spacings)          
tmp1 = [p90_1yr-p50_1yr,p90_3yr-p50_3yr,p90_5yr-p50_5yr];
calibration_targets_time(:,:,2) = (tmp1 - repmat(nanmean(tmp1),length(year_gos),1))./...
                                   repmat(nanstd(tmp1),length(year_gos),1);
  
% Third set of moments (left tail spacings)          
tmp1 = [p50_1yr-p10_1yr,p50_3yr-p10_3yr,p50_5yr-p10_5yr];
calibration_targets_time(:,:,3) = (tmp1 - repmat(nanmean(tmp1),length(year_gos),1))./...
                                   repmat(nanstd(tmp1),length(year_gos),1);




% calculating r2's for time series variables

obj2 = zeros(3*3,1);

% next, we add the moment conditions associated with the difference
% between the mean and the median;
tmp = ( - fitted_quantiles_1yr(:,3));
tmp = (tmp - mean(tmp))/std(tmp) - calibration_targets_time(:,1,1);
obj2(1) = std(tmp);

tmp = ( - fitted_quantiles_3yr(:,3));
tmp = (tmp - mean(tmp))/std(tmp) - calibration_targets_time(1:end-2,2,1);
obj2(2) = std(tmp);

tmp = ( - fitted_quantiles_5yr(:,3));
tmp = (tmp - mean(tmp))/std(tmp) - calibration_targets_time(1:end-4,3,1);
obj2(3) = std(tmp);

% next, we add the moment conditions associated with changes in the width of the right tail;
tmp = (fitted_quantiles_1yr(:,5)-fitted_quantiles_1yr(:,3));
tmp = (tmp - mean(tmp))/std(tmp) - calibration_targets_time(:,1,2);
obj2(4) = std(tmp);

tmp = (fitted_quantiles_3yr(:,5)-fitted_quantiles_3yr(:,3));
tmp = (tmp - mean(tmp))/std(tmp) - calibration_targets_time(1:end-2,2,2);
obj2(5) = std(tmp);

tmp = (fitted_quantiles_5yr(:,5)-fitted_quantiles_5yr(:,3));
tmp = (tmp - mean(tmp))/std(tmp) - calibration_targets_time(1:end-4,3,2);
obj2(6) = std(tmp);                

% next, we add the moment conditions associated with changes in the width of the left tail;
tmp = (fitted_quantiles_1yr(:,3)-fitted_quantiles_1yr(:,1));
tmp = (tmp - mean(tmp))/std(tmp) - calibration_targets_time(:,1,3);
obj2(7) = std(tmp);

tmp = (fitted_quantiles_3yr(:,3)-fitted_quantiles_3yr(:,1));
tmp = (tmp - mean(tmp))/std(tmp) - calibration_targets_time(1:end-2,2,3);
obj2(8) = std(tmp);

tmp = (fitted_quantiles_5yr(:,3)-fitted_quantiles_5yr(:,1));
tmp = (tmp - mean(tmp))/std(tmp) - calibration_targets_time(1:end-4,3,3);
obj2(9) = std(tmp);                


% kelley's skewness here
tmp1 = [p50_1yr-p10_1yr,p50_3yr-p10_3yr,p50_5yr-p10_5yr];
tmp2 = [p90_1yr-p50_1yr,p90_3yr-p50_3yr,p90_5yr-p50_5yr];
kskew_targets = (tmp2 - tmp1)./(tmp1 + tmp2);

kskew_targets = (kskew_targets - repmat(nanmean(kskew_targets),length(year_gos),1))./...
                                   repmat(nanstd(kskew_targets),length(year_gos),1);
                               
tmp1 = (fitted_quantiles_1yr(:,3)-fitted_quantiles_1yr(:,1));
tmp2 = (fitted_quantiles_1yr(:,5)-fitted_quantiles_1yr(:,3));
tmp = (tmp2 - tmp1)./(tmp1 + tmp2);
tmp = (tmp - mean(tmp))/std(tmp) - kskew_targets(:,1);
obj2(10) = std(tmp);

tmp1 = (fitted_quantiles_3yr(:,3)-fitted_quantiles_3yr(:,1));
tmp2 = (fitted_quantiles_3yr(:,5)-fitted_quantiles_3yr(:,3));
tmp = (tmp2 - tmp1)./(tmp1 + tmp2);
tmp = (tmp - mean(tmp))/std(tmp) - kskew_targets(1:end-2,2);
obj2(11) = std(tmp);

tmp1 = (fitted_quantiles_5yr(:,3)-fitted_quantiles_5yr(:,1));
tmp2 = (fitted_quantiles_5yr(:,5)-fitted_quantiles_5yr(:,3));
tmp = (tmp2 - tmp1)./(tmp1 + tmp2);
tmp = (tmp - mean(tmp))/std(tmp) - kskew_targets(1:end-4,3);
obj2(12) = std(tmp);  


r2s = 1-(obj2).^2

param_est_table = cell(1);
param_est_table{1,1} = '$\lambda_{0g}$';
param_est_table{1,2} = [num2str(100*p.lambda_0g, '% 10.2f'),'\%'];
param_est_table{1,3} = 'Average quarterly intensity of large positive shocks';

param_est_table{2,1} = '$\lambda_{0b}$';
param_est_table{2,2} = [num2str(100*p.lambda_0b, '% 10.2f'),'\%'];
param_est_table{2,3} = 'Average quarterly intensity of large negative shocks';

param_est_table{3,1} = '$\lambda_{1}$';
param_est_table{3,2} = [num2str(100*p.lambda_1b, '% 10.2f'),'\%'];
param_est_table{3,3} = 'Sensitivity of quarterly intensity of large shocks to a one standard';
param_est_table{4,3} = 'deviation shock to business cycle factor';

param_est_table{5,1} = '$\mu_s$';
param_est_table{5,2} = [num2str(100*p.mu_g, '% 10.1f'),'\%'];
param_est_table{5,3} = 'Absolute value of average change in log wages given a large shock';

param_est_table{6,1} = '$\sigma_s$';
param_est_table{6,2} = [num2str(100*p.sigma_g, '% 10.1f'),'\%'];
param_est_table{6,3} = 'Standard deviation of a large shock to wages';

param_est_table{7,1} = '$\sigma_n$';
param_est_table{7,2} = [num2str(100*abs(p.sigma_n), '% 10.2f'),'\%'];
param_est_table{7,3} = 'Standard deviation of quarterly state-independent permanent shock';

param_est_table{8,1} = '$\sigma_\epsilon$';
param_est_table{8,2} = [num2str(100*abs(p.sigma_e), '% 10.1f'),'\%'];
param_est_table{8,3} = 'Standard deviation of annual state-independent temporary shock';


param_est_table{9,1} = '$\rho$';
param_est_table{9,2} = [num2str(100*abs(p.phi_ma), '% 10.0f'),'\%'];
param_est_table{9,3} = 'State-dependent mean of transitory shock (MA parameter)';


texify([rpath,'tableA7.tex'],param_est_table)

% tabulate results
goodness_of_fit_table = cell(12,8);

% adding R2s here
goodness_of_fit_table{1,6} = 'Mean - 50 Percentile';
goodness_of_fit_table{4,6} = '50-10 Percentile Spread';
goodness_of_fit_table{7,6} = '90-50 Percentile Spread';
goodness_of_fit_table{10,6} = 'Kelley skewness';
for j = 1:12
   goodness_of_fit_table{j,8} = num2str(r2s(j),'% 10.3f');
   if mod(j,3) == 1
       goodness_of_fit_table{j,7} = '1 yr';
   elseif   mod(j,3) == 2
       goodness_of_fit_table{j,7} = '3 yr';
   elseif   mod(j,3) == 0
       goodness_of_fit_table{j,7} = '5 yr';
   end    
       
end    


calib_targets_fittedvsact = [target_moments,calibration_targets];

cross_section_stats = [calib_targets_fittedvsact(9:10,:);...
                       calib_targets_fittedvsact(10,:)-calib_targets_fittedvsact(9,:);...
                       calib_targets_fittedvsact(11:12,:);...
                       calib_targets_fittedvsact(12,:)-calib_targets_fittedvsact(11,:);...
                       calib_targets_fittedvsact([13:16,19],:); ...
                       calib_targets_fittedvsact(1,:); ...
                       calib_targets_fittedvsact(5,:)/100; calib_targets_fittedvsact(5,:)/100 + calib_targets_fittedvsact(6,:)/100; calib_targets_fittedvsact(6,:)/100;...
                       calib_targets_fittedvsact(7,:)+3];


cross_section_labels = {'50-10 Percentile Spread',' ',' ', '90-50 Percentile Spread', ' ',' ','50-25 Percentile Spread',...
                        '75-50 Percentile Spread','95-50 Percentile Spread','99-50 Percentile Spread','90-10 Percentile Spread',...
                        'Standard Deviation','Skewness (Moment)',' ', ' ','Kurtosis'} ;                  
periods = {'5 yr E', '5 yr R','5 yr R-E','5 yr E', '5 yr R','5 yr R-E',...
           '5 yr R-E','5 yr R-E','5 yr R-E','5 yr R-E','1 yr E',...
           '5 yr E','5 yr E', '5 yr R','5 yr R-E','5 yr'} ;
for j = 1:16
    goodness_of_fit_table{j,1} = cross_section_labels{j};
    goodness_of_fit_table{j,2} = periods{j};
    goodness_of_fit_table{j,3} = num2str(cross_section_stats(j,2),'% 10.2f');
    goodness_of_fit_table{j,4} = num2str(cross_section_stats(j,1),'% 10.2f');
end    

%goodness_of_fit_table{16,3} = '$\approx$ 10';

texify([rpath,'table1.tex'],goodness_of_fit_table)


%% Make Figure 3 (Poisson intensities and quantile level curves)

% next, calculating quarterly intensities for the full sample period
% we impose the restriction that the probability of switching is
% approximately constant
intensities_g_fullsample = max(p.lambda_0g + linidx_qtrly_fullsample*p.lambda_1g,0);
intensities_b_fullsample = max(p.lambda_0b - (intensities_g_fullsample-p.lambda_0g),0);
intensities_g_fullsample = p.lambda_0g - (intensities_b_fullsample-p.lambda_0b);
fitted_intensities_fullsample = [intensities_b_fullsample,intensities_g_fullsample];  
                     
% get MA coeffs
[ma_p_coeffs_1yr,ma_p_coeffs_3yr,ma_p_coeffs_5yr] = get_ma_coeffs_trans(p.phi_ma,ma_length);                  
                      
intensities_prep_vec = zeros(7+ma_length,length(intensities_g_fullsample)-7-ma_length,2);
for j = 1:length(linidx_qtrly_fullsample)
   if j > 7+max(ma_length-1,0)
        intensities_prep_vec(:,j-7-max(ma_length-1,0),1) = intensities_g_fullsample(j:-1:j-6-ma_length);
        intensities_prep_vec(:,j-7-max(ma_length-1,0),2) = intensities_b_fullsample(j:-1:j-6-ma_length);
   end
end    

qind = [0.025,0.05,0.1,0.25,0.5,0.75,0.9,0.95,0.975]';
omega_end = 20;
max_x = 9;
N = 2^10;
[graph_qtiles_1yr] = getQ_poissgamgam2_mix(intensities_prep_vec,[],[],p,qind,omega_end,max_x,N,...
                     ma_length,ma_p_coeffs_1yr,ma_p_coeffs_3yr,ma_p_coeffs_5yr) ;





figure3 = figure('Color',[1 1 1],'Units','inches','Position',[1 1 9.25 7.75]);


subplot1 = subplot(2,1,1,'Parent',figure3,'YGrid','on',...
    'FontName','Palatino');
box(subplot1,'on');
hold(subplot1,'on');

plot1_1 = plot(repmat(time_idx_unobs,1,3),[fitted_intensities_fullsample,...
              p.lambda_0b-linidx_qtrly_fullsample*p.lambda_1b],'LineWidth',2);
set(plot1_1(1),'DisplayName','Bad');
set(plot1_1(2),'DisplayName','Good','LineStyle','-.');
set(plot1_1(3),'DisplayName','Bad (not truncated)','LineStyle',':');


xlabel(' ','FontName','Palatino','FontSize',10);
ylabel('Quarterly intensity','FontName','Palatino','FontSize',10);


title(['Panel A: Quarterly poisson intensities for large shocks'],...
    'FontSize',10,...
    'FontName','Palatino');

axis([1962,2012,0,0.0275]);

shade(recession_dates(:,1), recession_dates(:,2), [0.75,0.85,1] );

legend([plot1_1(1),plot1_1(2),plot1_1(3)],'Location','NorthWest','Orientation','Horizontal');


subplot1 = subplot(2,1,2,'Parent',figure3,'YGrid','on',...
    'FontName','Palatino');
box(subplot1,'on');
hold(subplot1,'on');

plot1_1 = plot(repmat(time_idx_unobs(6:end-3),1,4),graph_qtiles_1yr(:,[4,3,2,1])-repmat(graph_qtiles_1yr(:,[5]),1,4),...
    'LineWidth',2);
set(plot1_1(1),'DisplayName','Q25/75');
set(plot1_1(2),'DisplayName','Q10/90');
set(plot1_1(3),'DisplayName','Q5/95');
set(plot1_1(4),'DisplayName','Q2.5/97.5');


plot1_2 = plot(repmat(time_idx_unobs(6:end-3),1,4),graph_qtiles_1yr(:,[6:9])-repmat(graph_qtiles_1yr(:,[5]),1,4),...
    'LineWidth',2);

% match line patterns
for k = 1:4
    set(plot1_2(k), ...
        'LineStyle', get(plot1_1(k), 'LineStyle'), ...
        'Color', get(plot1_1(k), 'Color'), ...
        'LineWidth', get(plot1_1(k), 'LineWidth'));
end


plot1_3 = plot(time_idx_unobs(6:end-3),0*graph_qtiles_1yr(:,1),'Color',[0,0,0]);


ylabel('Annual wage growth rates (relative to median)','FontName','Palatino','FontSize',10);

title(['Panel B: Implied cross-sectional distributions of annual wage growth (F12M / L12M)'],...
    'FontSize',10,...
    'FontName','Palatino');
axis([1962,2012,-0.95,0.65]);

shade(recession_dates(:,1), recession_dates(:,2), [0.75,0.85,1] );
legend([plot1_1(1),plot1_1(2),plot1_1(3),plot1_1(4)],'Location','SouthWest','Orientation','Horizontal');


printpdf(gcf, [rpath,'figure3']);



%% Plotting density of the fitted distribution (Figure 4)

% re-reading data (some columns were added)

data = readtable([dpath, 'Wu and Xia factors.xlsx'], 'Sheet', 'wu_xia_factors.csv');
varNames = data.Properties.VariableNames;
for k = 1:numel(varNames)
    assignin('caller', varNames{k}, data.(varNames{k}));
end

comp_gth_subset = real_comp_gth([in_sample0; in_sample]);

% get location adjustments to match Q50E and Q50R
   real_comp_gth_wma5 = zeros(size(fitted_quantiles_5yr,1),1);
for j = 1:size(fitted_quantiles_5yr,1)
    qtridx = 4*(j+4)+4+max(ma_length-1,0);
    real_comp_gth_wma5(j) = comp_gth_subset(qtridx:-1:qtridx-22-ma_length)'*ma_p_coeffs_5yr;
end 

med_level_targets = xlsread([dpath,'Guvenen_Ozkan_Song_data.xlsx'],'Summary table','f3:f4')/100;
med_reg_yy = med_level_targets - [mean(fitted_quantiles_5yr(bus_cycle_ind_5yr(:,2),3));...
                                  mean(fitted_quantiles_5yr(bus_cycle_ind_5yr(:,1),3))];
                              
med_reg_xx = [sum(ma_p_coeffs_5yr)*ones(2,1),...
              [mean(real_comp_gth_wma5(bus_cycle_ind_5yr(:,2)));...
               mean(real_comp_gth_wma5(bus_cycle_ind_5yr(:,1)))]];                              
med_beta_coeffs = med_reg_xx \ med_reg_yy;

fitted_medians_5yr = fitted_quantiles_5yr(:,3)+med_beta_coeffs(1) + med_beta_coeffs(2)*real_comp_gth_wma5;


% next, we'll plot the densities for 1 year income growth rates, in order
% to compare the shapes for expansions vs recessions
nber_rec_flag_subset = nber_rec_flag([in_sample0; in_sample]);
agg_wage_changes = med_beta_coeffs(1) + med_beta_coeffs(2)*comp_gth_subset; %real_comp_gth(in_sample);
fitted_intensities_rec = fitted_intensities(nber_rec_flag_subset == 1,:);
agg_wage_changes_rec = agg_wage_changes(nber_rec_flag_subset == 1);
fitted_intensities_exp = fitted_intensities(nber_rec_flag_subset == 0,:);
agg_wage_changes_exp = agg_wage_changes(nber_rec_flag_subset == 0);

support_density_graph2 = [-1:0.01:1]';
Nsim = 10000;

sim_densities_rec = zeros(length(support_density_graph2),Nsim);
sim_densities_exp = zeros(length(support_density_graph2),Nsim);
sim_densities_all = zeros(length(support_density_graph2),Nsim);


sim_cdfs_rec = zeros(length(support_density_graph2),Nsim);
sim_cdfs_exp = zeros(length(support_density_graph2),Nsim);
sim_cdfs_all = zeros(length(support_density_graph2),Nsim);


sim_agg_means = zeros(Nsim,3);

agg_means = zeros(1,3);

% focus on permanent shocks here
p_tilde = p;
p_tilde.sigma_e = 0;

p_tilde.phi_ma = 0;

ma_p_coeffs_1yr_notrans = [1/4,1/2,3/4,1,3/4,1/2,1/4,zeros(1,ma_length)]'; 


tic


parfor j = 1:Nsim

    for k =1:3
        switch k
            case 3
                indtmp = randsample([1:size(agg_wage_changes_rec,1)]',7+ma_length,true);  
                tmp_mean = ma_p_coeffs_1yr_notrans'*agg_wage_changes_rec(indtmp);

                tmp_intensity = zeros(7+ma_length,1,2);
                tmp_intensity(:,1,1) = fitted_intensities_rec(indtmp,2);
                tmp_intensity(:,1,2) = fitted_intensities_rec(indtmp,1);
            case 2
                indtmp = randsample([1:size(agg_wage_changes_exp,1)]',7+ma_length,true);  
                tmp_mean = ma_p_coeffs_1yr_notrans'*agg_wage_changes_exp(indtmp);

                tmp_intensity = zeros(7+ma_length,1,2);
                tmp_intensity(:,1,1) = fitted_intensities_exp(indtmp,2);
                tmp_intensity(:,1,2) = fitted_intensities_exp(indtmp,1);
            case 1
                indtmp = randsample([1:size(agg_wage_changes,1)]',7+ma_length,true);  
                tmp_mean = ma_p_coeffs_1yr_notrans'*agg_wage_changes(indtmp);

                tmp_intensity = zeros(7+ma_length,1,2);
                tmp_intensity(:,1,1) = fitted_intensities(indtmp,2);
                tmp_intensity(:,1,2) = fitted_intensities(indtmp,1);
        end

        [~,~,~,sig_tmp,~,~,CDFs,PDFs] = getQ_poissgamgam2_mix(tmp_intensity,[],[],p_tilde,qind,10*omega_end,max_x*1.5,N*2^4,...
                                      ma_length,ma_p_coeffs_1yr_notrans,ma_p_coeffs_3yr,ma_p_coeffs_5yr);  

        xtmp = sig_tmp{1}*linspace(-max_x*1.5,max_x*1.5,N*2^4)' + tmp_mean;
        pdf_tmp = PDFs{1}*1/sig_tmp{1};
        cdf_tmp = CDFs{1};
        pdf_tmp2 = support_density_graph2*0;
        cdf_tmp2 = support_density_graph2*0;
       
        
        for jj = 1:length(pdf_tmp2)
           indtmp2 = sum(xtmp < support_density_graph2(jj));
           pdf_tmp2(jj) =  pdf_tmp(indtmp2) + (pdf_tmp(indtmp2+1)-pdf_tmp(indtmp2))*...
                          (support_density_graph2(jj)-xtmp(indtmp2))/(xtmp(2)-xtmp(1));
           cdf_tmp2(jj) =  cdf_tmp(indtmp2) + (cdf_tmp(indtmp2+1)-cdf_tmp(indtmp2))*...
                          (support_density_graph2(jj)-xtmp(indtmp2))/(xtmp(2)-xtmp(1));
        end    

        switch k
            case 3
                sim_densities_rec(:,j) = pdf_tmp2;
                sim_cdfs_rec(:,j) = cdf_tmp2;
            case 2
                sim_densities_exp(:,j) = pdf_tmp2;
                sim_cdfs_exp(:,j) = cdf_tmp2;
            case 1
                sim_densities_all(:,j) = pdf_tmp2;
                sim_cdfs_all(:,j) = cdf_tmp2;
        end        
        agg_means(j,k) = tmp_mean;
    end
    
end    
toc

sim_densities_exp = mean(sim_densities_exp,2);
sim_densities_rec = mean(sim_densities_rec,2);
sim_densities_all = mean(sim_densities_all,2);

agg_means = mean(agg_means);


gloc_g = p.mu_g -sqrt(p.nu_g)*p.sigma_g;
gloc_b = p.mu_b -sqrt(p.nu_b)*p.sigma_b;
gsca_g = p.sigma_g/sqrt(p.nu_g);
gsca_b = p.sigma_b/sqrt(p.nu_b);

gam_support = gloc_g + p.sigma_g*linspace(0,6,1000)';
gam_support2 = gloc_b + p.sigma_b*linspace(0,6,1000)';
gam_pdf = gampdf(gam_support-gloc_g,p.nu_g,gsca_g);


% Plotting figure 4 here

figure4 = figure('Color',[1 1 1],'Units','inches','Position',[1 1 9.25 4.75]);
          
          
       
subplot1 = subplot(1,1,1,'Parent',figure4,'YGrid','on',...
    'FontName','Palatino');
box(subplot1,'on');
hold(subplot1,'on');

plot1_1 = plot(repmat(support_density_graph2,1,2),log([sim_densities_exp,sim_densities_rec]));
 set(plot1_1(1),'DisplayName','Expansions','Color',[0,0,0.5],'LineStyle','-','LineWidth',3);
 set(plot1_1(2),'DisplayName','Recessions','Color',[0.5,0,0],'LineStyle','-.','LineWidth',3);

 xlabel('Annual log income growth','FontName','Palatino','FontSize',10);
ylabel('Log density','FontName','Palatino','FontSize',10);

plot1_2 = plot([agg_means(2:3)-1e-8;agg_means(2:3)+1e-8],1e6*[-1,-1; 1,1],'LineWidth',1.5);
set(plot1_2(1),'Color',[0,0,0.5],'LineStyle','--');
set(plot1_2(2),'Color',[0.5,0,0],'LineStyle','--');

axis tight
axis([-1,1,-6,3]);


text(agg_means(2)+0.02,-5.3,'\leftarrow Change in mean','FontSize',10,'FontName','Palatino','Color',[0.5,0,0])

leg1 =  legend([plot1_1(1),plot1_1(2)],'Location','SouthWest');

printpdf(gcf, [rpath,'figure4']);


%% converting summary statistics of income growth rates(tables 3, A1, A2, and A8)

calib_comparison = readcell([dpath,'state_vector_comparison_table.xlsx'],'Sheet', 'Sheet1','Range','A1:D14');
for i = 1:size(calib_comparison,1)
    for j = 1:size(calib_comparison,2)
        if max(ismissing(calib_comparison{i,j}))
            calib_comparison{i,j} = '';
        elseif isnumeric(calib_comparison{i,j})
            calib_comparison{i,j} = num2str(calib_comparison{i,j});
        end
    end
end

texify([rpath,'table3.tex'],calib_comparison)


summ_stats_short = readcell([dpath,'Guvenen_Ozkan_Song_data.xlsx'],'Sheet', 'Summary table (2)','Range','B2:I17');
for i = 1:size(summ_stats_short,1)
    for j = 1:size(summ_stats_short,2)
        if max(ismissing(summ_stats_short{i,j}))
            summ_stats_short{i,j} = '';
        elseif isnumeric(summ_stats_short{i,j})
            summ_stats_short{i,j} = num2str(round(summ_stats_short{i,j},2));
        end
    end
end

texify([rpath,'tableA1.tex'],summ_stats_short)



summ_stats_wide = readcell([dpath,'Guvenen_Ozkan_Song_data.xlsx'],'Sheet', 'Summary table','Range','B2:I25');
for i = 1:size(summ_stats_wide,1)
    for j = 1:size(summ_stats_wide,2)
        if max(ismissing(summ_stats_wide{i,j}))
            summ_stats_wide{i,j} = '';
        elseif isnumeric(summ_stats_wide{i,j})
            summ_stats_wide{i,j} = num2str(round(summ_stats_wide{i,j},2));
        end
    end
end

texify([rpath,'tableA2.tex'],summ_stats_wide)



nondiv_income = readcell([dpath,'PikettySaezCalcs.xlsx'],'Sheet', 'LS calcs','Range','P109:V122');
for i = 1:size(nondiv_income,1)
    for j = 1:size(nondiv_income,2)
        if max(ismissing(nondiv_income{i,j}))
            nondiv_income{i,j} = '';
        elseif isnumeric(nondiv_income{i,j})
            nondiv_income{i,j} = num2str(round(nondiv_income{i,j},1));
        end
    end
end

texify([rpath,'tableA8.tex'],nondiv_income)








