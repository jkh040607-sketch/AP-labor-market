function sim_results_table = run_simulation(grid_options)

global OUTPUT_DIR;

SIMULATION_TEX_FILE_NAME = append('./Results/simulation_table', ...
    num2str(grid_options.simulation_case), ...
    num2str(grid_options.representative_agent),'.tex');

%% Simulate the data

long_or_wide = 1; % 1 for wide (many simulations few periods), 2 for long (1 simulation, many periods)
replace_sigma = 0; % if 1 then replace sigma below 1e-5 with 1e-5 before shoving into chebyshev polynomial (otherwise set to zero)

% Set parameters of simulation
if long_or_wide == 1
    sims = 50000;
    periods = 344;
    verbose_n = 1000;
elseif long_or_wide == 2
    sims = 1;
    periods = 1000000;
    verbose_n = 100000;
end
quarter_per_year = 4;
burnin = 30;

% Initialize vectors and matrices needed for the simulation
c_final = zeros(sims,periods);
c_final_yearly  = zeros(sims,periods/quarter_per_year);
d_final = zeros(sims,periods);
d_final_yearly = zeros(sims,periods/quarter_per_year);
x_final = zeros(sims,periods);
sigma2_final = zeros(sims,periods);
pd_r_final = zeros(sims,periods);
pd_r_final_yearly = zeros(sims,periods/quarter_per_year);
pd_rf_final = zeros(sims,periods);
pd_r_final_wc = zeros(sims,periods);
pd_r_final_yearly_wc = zeros(sims,periods/quarter_per_year);
pd_rf_final_wc = zeros(sims,periods);

c_final_level_log = zeros(sims,periods);
c_final_level = zeros(sims,periods);
c_final_yearly_diff = zeros(sims,periods/quarter_per_year-1);

d_final_level_log = zeros(sims,periods);
d_final_level = zeros(sims,periods);
d_final_yearly_diff = zeros(sims,periods/quarter_per_year-1);

corr_cd_final  = zeros(sims,1);
pd_autocorr = zeros(sims,2);
pd_autocorr_wc = zeros(sims,2);
cons_autocorr = zeros(sims,2);
div_autocorr = zeros(sims,2);

VCV = grid_options.VCV;
VCV_homoskedastic = zeros(4);
if grid_options.simulation_case == 3 || grid_options.simulation_case == 4
    VCV(1,2) = 0;
    VCV(2,1) = 0;
    VCV(1,1) = 0;
    VCV(2,2) = grid_options.pi_x^2 * grid_options.varphi_x^2 + grid_options.varphi_sigma * grid_options.pi_sigma^2;
    VCV_homoskedastic(1,1) = grid_options.varphi_c^2;
    VCV_homoskedastic(1,2) = grid_options.pi_c * grid_options.varphi_c^2;
    VCV_homoskedastic(2,1) = grid_options.pi_c * grid_options.varphi_c^2;
    VCV_homoskedastic(2,2) = grid_options.pi_c^2 * grid_options.varphi_c^2 + grid_options.varphi_d^2;
end


% Set counter
counter = 0;

tic
% Loop over the different number of simulations desired
for i = 1:sims
    
    final_temp = zeros(4,periods);
     
    % For each simulation, draw initial x and sigma^2 from stationary
    % distribution
    
    final_temp(3,1) = 0;
    final_temp(4,1) = 1;
    
    % For each simulation, loop over the number of periods
    for j = 2:periods 
        % Draw the multivariate normal shocks for consumption growth,
        % dividend growth, x and sigma^2
        shocks = mvnrnd([0,0,0,0],max(final_temp(4,j-1),1e-5).*VCV + VCV_homoskedastic);
        final_temp(:,j) = [grid_options.mu_c; ...
                           grid_options.mu_d; ...
                           0; ...
                           1 - grid_options.rho_sigma] ...
                          + ([grid_options.phi_c, 0; ...
                              grid_options.phi_d , 0; ...
                              grid_options.rho_x , 0; ...
                              0 , grid_options.rho_sigma] ...
                            * [final_temp(3,j-1); final_temp(4,j-1)]) ...
                          + shocks';

    end
   
   % Find the pd ratio corresponding to the drawn x and sigma^2 values
   % using the pd ratio function calculated using collocation/chebyshev
   % method
   
   final_sigma = final_temp(4,:);
   
   if replace_sigma == 1
     final_sigma(final_sigma<1.0e-5) = 1.0e-5;
   end

    pd_r_final(i,:) = cheb_poly_2D( ...
        final_temp(3,:)', ...
        grid_options.x_min, ...
        grid_options.x_max, ...
        final_sigma', ...
        grid_options.sigma2_min, ...
        grid_options.sigma2_max, ...
        grid_options.approx_pol_degree, ...
        grid_options.approx_pol_degree) * grid_options.coeffs_pd_vc_r';
    pd_rf_final(i,:) = cheb_poly_2D( ...
        final_temp(3,:)', ...
        grid_options.x_min, ...
        grid_options.x_max, ...
        final_sigma', ...
        grid_options.sigma2_min, ...
        grid_options.sigma2_max, ...
        grid_options.approx_pol_degree, ...
        grid_options.approx_pol_degree) * grid_options.coeffs_pd_vc_rf';

    pd_r_final_wc(i,:) = cheb_poly_2D( ...
        final_temp(3,:)', ...
        grid_options.x_min, ...
        grid_options.x_max, ...
        final_sigma', ...
        grid_options.sigma2_min, ...
        grid_options.sigma2_max, ...
        grid_options.approx_pol_degree, ...
        grid_options.approx_pol_degree) * grid_options.coeffs_pd_wc_r';
    pd_rf_final_wc(i,:) = cheb_poly_2D( ...
        final_temp(3,:)', ...
        grid_options.x_min, ...
        grid_options.x_max, ...
        final_sigma', ...
        grid_options.sigma2_min, ...
        grid_options.sigma2_max, ...
        grid_options.approx_pol_degree, ...
        grid_options.approx_pol_degree) * grid_options.coeffs_pd_wc_rf';
   
    % Fill in the corresponding values just calculated into the master
    % matrices holding the info for all periods for all simulations
    c_final(i,:) = final_temp(1,:);
    d_final(i,:) = final_temp(2,:);
    x_final(i,:) = final_temp(3,:);
    sigma2_final(i,:) = final_temp(4,:);
   
    % Make consumption and dividend levels and then aggregate to the yearly
    % level
    c_final_level_log(i,:) = cumsum(c_final(i,:),2);
    c_final_level(i,:) = exp(c_final_level_log(i,:));
    
    c_final_reshape = reshape( ...
        c_final_level(i,:), ...
        quarter_per_year, ...
        periods / quarter_per_year);
    c_final_yearly(i,:) = log(sum(reshape( ...
        c_final_level(i,:), ...
        quarter_per_year, ...
        periods / quarter_per_year)));
    c_final_yearly_diff(i,:) = diff(c_final_yearly(i,:));
    
    d_final_level_log(i,:) = cumsum(d_final(i,:),2);
    d_final_level(i,:) = exp(d_final_level_log(i,:));
    
    d_final_reshape = reshape( ...
        d_final_level(i,:), ...
        quarter_per_year, ...
        periods / quarter_per_year);
    d_final_yearly(i,:) = log(sum(reshape( ...
        d_final_level(i,:), ...
        quarter_per_year, ...
        periods / quarter_per_year)));
    d_final_yearly_diff(i,:) = diff(d_final_yearly(i,:));
    
    % Aggregate the pd ratio to the yearly level
    pd_r_final_temp = pd_r_final(i,:);
    pd_r_final_yearly_temp = ...
        pd_r_final_temp(4:quarter_per_year:length(pd_r_final_temp));
    
    d_final_temp = d_final_level_log(i,:);
    d_final_yearly_temp = d_final_temp(4:quarter_per_year:length(d_final_temp));
    
    pd_r_final_yearly(i,:) = ...
        log(exp(pd_r_final_yearly_temp+d_final_yearly_temp) ...
        ./ exp(d_final_yearly(i,:)));
    
    pd_r_final_wc_temp = pd_r_final_wc(i,:);
    pd_r_final_yearly_wc_temp = ...
        pd_r_final_wc_temp(4:quarter_per_year:length(pd_r_final_wc_temp));
    
    pd_r_final_yearly_wc(i,:) = ...
        log(exp(pd_r_final_yearly_wc_temp+d_final_yearly_temp) ...
        ./ exp(d_final_yearly(i,:)));
    
    % Calculate some desired correlations and autocorrelations 
    corr_cd_final(i,1) = corr(c_final_yearly_diff(i,burnin:end)',d_final_yearly_diff(i,burnin:end)');
    pd_autocorr(i,:) = autocorr(pd_r_final_yearly(i,burnin:end),1);
    pd_autocorr_wc(i,:) = autocorr(pd_r_final_yearly_wc(i,burnin:end),1);
    cons_autocorr(i,:) = autocorr(c_final_yearly_diff(i,burnin:end),1);
    div_autocorr(i,:) = autocorr(d_final_yearly_diff(i,burnin:end),1);
    
    % Update counter and display where we are at
    counter = counter + 1;
    if mod(counter, verbose_n) == 0
        display(['Simulation iteration: ',num2str(counter)]);
    end
end
toc

% Cut the pd ratio vectors and create cut lagged variables so that there
% are no NANs when taking differences

pd_r_cut = pd_r_final(:,1:end-1);
pd_rf_cut = pd_rf_final(:,1:end-1);
pd_r_lead = pd_r_final(:,2:end);

pd_r_cut_wc = pd_r_final_wc(:,1:end-1);
pd_rf_cut_wc = pd_rf_final_wc(:,1:end-1);
pd_r_lead_wc = pd_r_final_wc(:,2:end);

% Cut the dividend growth vector
d_final_cut = d_final(:,2:end);

% Use the dividend growth and pd ratio data to back out the logged returns 
% between periods
r_final = log(exp(pd_r_lead)+1) - pd_r_cut + d_final_cut;
rf_final = - pd_rf_cut;

r_final_wc = log(exp(pd_r_lead_wc)+1) - pd_r_cut_wc + d_final_cut;
rf_final_wc = -pd_rf_cut_wc;

r_final = [zeros(sims,1) r_final];
rf_final = [zeros(sims,1)  rf_final];

r_final_wc = [zeros(sims,1) r_final_wc];
rf_final_wc = [zeros(sims,1) rf_final_wc];

r_final_yearly = zeros(sims,periods/quarter_per_year);
rf_final_yearly = zeros(sims,periods/quarter_per_year);

r_final_yearly_wc = zeros(sims,periods/quarter_per_year);
rf_final_yearly_wc = zeros(sims,periods/quarter_per_year);

% Aggregate the returns to get yearly returns 
for l=1:sims
r_final_reshape = reshape(r_final(l,:),quarter_per_year,periods/quarter_per_year);
r_final_yearly(l,:) = sum(r_final_reshape);
   
rf_final_reshape = reshape(rf_final(l,:),quarter_per_year,periods/quarter_per_year);
rf_final_yearly(l,:) = sum(rf_final_reshape);

r_final_wc_reshape = reshape(r_final_wc(l,:),quarter_per_year,periods/quarter_per_year);
r_final_yearly_wc(l,:) = sum(r_final_wc_reshape);
   
rf_final_wc_reshape = reshape(rf_final_wc(l,:),quarter_per_year,periods/quarter_per_year);
rf_final_yearly_wc(l,:) = sum(rf_final_wc_reshape);

end
% Exponentiate the logged returns data to get returns
R_final = 100*(exp(r_final_yearly)-1);
Rf_final = 100*(exp(rf_final_yearly)-1);

R_final_wc = 100*(exp(r_final_yearly_wc)-1);
Rf_final_wc = 100*(exp(rf_final_yearly_wc)-1);

%% Calculate summary statistics from simulated data

% Get equity premium
equity_premium = R_final - Rf_final;
equity_premium_wc = R_final_wc - Rf_final_wc;

% Average over periods in each simulation to get average equity premium,
% market return, and risk-free return.  Then, get standard deviations for
% those variables. Lastly, calculate the different quantiles over the
% simulations for each of the variables
equity_premium_avg = mean(equity_premium(:,burnin:end),2);
equity_premium_avg_med = quantile(equity_premium_avg,0.5);
equity_premium_avg_quant = quantile(equity_premium_avg,[0.025 0.05 0.25 0.75 0.95 0.975]);
market_return_std = std(R_final(:,burnin:end),0,2);
market_return_std_med = quantile(market_return_std,0.5);
market_return_std_quant = quantile(market_return_std,[0.025 0.05 0.25 0.75 0.95 0.975]);
risk_free_avg = mean(Rf_final(:,burnin:end),2);
risk_free_avg_med = quantile(risk_free_avg,0.5);
risk_free_avg_quant = quantile(risk_free_avg,[0.025 0.05 0.25 0.75 0.95 0.975]);
risk_free_std = std(Rf_final(:,burnin:end),0,2);
risk_free_std_med = quantile(risk_free_std,0.5);
risk_free_std_quant = quantile(risk_free_std,[0.025 0.05 0.25 0.75 0.95 0.975]);

equity_premium_wc_avg = mean(equity_premium_wc(:,burnin:end),2);
equity_premium_wc_avg_med = quantile(equity_premium_wc_avg,0.5);
equity_premium_wc_avg_quant = quantile(equity_premium_wc_avg,[0.025 0.05 0.25 0.75 0.95 0.975]);
market_return_wc_std = std(R_final_wc(:,burnin:end),0,2);
market_return_wc_std_med = quantile(market_return_wc_std,0.5);
market_return_wc_std_quant = quantile(market_return_wc_std,[0.025 0.05 0.25 0.75 0.95 0.975]);
risk_free_wc_avg = mean(Rf_final_wc(:,burnin:end),2);
risk_free_wc_avg_med = quantile(risk_free_wc_avg,0.5);
risk_free_wc_avg_quant = quantile(risk_free_wc_avg,[0.025 0.05 0.25 0.75 0.95 0.975]);
risk_free_wc_std = std(Rf_final_wc(:,burnin:end),0,2);
risk_free_wc_std_med = quantile(risk_free_wc_std,0.5);
risk_free_wc_std_quant = quantile(risk_free_wc_std,[0.025 0.05 0.25 0.75 0.95 0.975]);

% Do the same as above for the pd ratio including getting information on
% autocorrelation
pd_avg = mean(pd_r_final_yearly(:,burnin:end),2);
pd_avg_med = quantile(pd_avg,0.5);
pd_avg_quant = quantile(pd_avg,[0.025 0.05 0.25 0.75 0.95 0.975]);
pd_std = std(pd_r_final_yearly(:,burnin:end),0,2);
pd_std_med = quantile(pd_std,0.5);
pd_std_quant = quantile(pd_std,[0.025 0.05 0.25 0.75 0.95 0.975]);
pd_acf = pd_autocorr(:,2);
pd_acf_med = quantile(pd_acf,0.5);
pd_acf_quant = quantile(pd_acf,[0.025 0.05 0.25 0.75 0.95 0.975]);

pd_wc_avg = mean(pd_r_final_yearly_wc(:,burnin:end),2);
pd_wc_avg_med = quantile(pd_wc_avg,0.5);
pd_wc_avg_quant = quantile(pd_wc_avg,[0.025 0.05 0.25 0.75 0.95 0.975]);
pd_wc_std = std(pd_r_final_yearly_wc(:,burnin:end),0,2);
pd_wc_std_med = quantile(pd_wc_std,0.5);
pd_wc_std_quant = quantile(pd_wc_std,[0.025 0.05 0.25 0.75 0.95 0.975]);
pd_wc_acf = pd_autocorr_wc(:,2);
pd_wc_acf_med = quantile(pd_wc_acf,0.5);
pd_wc_acf_quant = quantile(pd_wc_acf,[0.025 0.05 0.25 0.75 0.95 0.975]);

% Do the same as above for consumption and dividend growth including  also
% getting autocorrelations and summary stats on the correlation between
% dividend and consumption growth.
cons_avg = 100*mean(c_final_yearly_diff(:,burnin:end),2);
cons_avg_med = quantile(cons_avg,0.5);
cons_avg_quant = quantile(cons_avg,[0.025 0.05 0.25 0.75 0.95 0.975]);
cons_std = 100*std(c_final_yearly_diff(:,burnin:end),0,2);
cons_std_med = quantile(cons_std,0.5);
cons_std_quant = quantile(cons_std,[0.025 0.05 0.25 0.75 0.95 0.975]);
cons_acf = cons_autocorr(:,2);
cons_acf_med = quantile(cons_acf,0.5);
cons_acf_quant = quantile(cons_acf,[0.025 0.05 0.25 0.75 0.95 0.975]);
div_avg = 100*mean(d_final_yearly_diff(:,burnin:end),2);
div_avg_med = quantile(div_avg,0.5);
div_avg_quant = quantile(div_avg,[0.025 0.05 0.25 0.75 0.95 0.975]);
div_std = 100*std(d_final_yearly_diff(:,burnin:end),0,2);
div_std_med = quantile(div_std,0.5);
div_std_quant = quantile(div_std,[0.025 0.05 0.25 0.75 0.95 0.975]);
div_acf = div_autocorr(:,2);
div_acf_med = quantile(div_acf,0.5);
div_acf_quant = quantile(div_acf,[0.025 0.05 0.25 0.75 0.95 0.975]);
corr_cons_div = corr_cd_final;
corr_cons_div_med = quantile(corr_cons_div,0.5);
corr_cons_div_quant = quantile(corr_cons_div,[0.025 0.05 0.25 0.75 0.95 0.975]);

%%  Make data table for LaTeX

% Initialize cell table and create row names
sim_results_table = cell(15,9);
first_column = {'Moment';'$E[R_m-R_f]$'; '$\sigma(R_m)$'; ... 
    '$E[R_f]$'; '$\sigma(R_f)$'; ... 
    '$E[pd]$'; '$\sigma(pd)$'; '$AC1(pd)$';  ... 
    '$E[\Delta c]$'; '$\sigma(\Delta c)$'; '$AC1(\Delta c)$'; ... 
    '$E[\Delta d]$'; '$\sigma(\Delta d)$'; '$AC1(\Delta d)$'; ...
    '$Corr(\Delta c, \Delta d)$'};

second_column = {'Data';7.09;20.28;0.57;2.86;3.36;0.45;0.87;1.93;2.16;...
    0.45;1.15;11.05;0.21;0.55};

third_column = {'Median';equity_premium_avg_med; market_return_std_med; ... 
    risk_free_avg_med;  risk_free_std_med; pd_avg_med; pd_std_med; ...
    pd_acf_med; cons_avg_med; cons_std_med; cons_acf_med; div_avg_med; ...
    div_std_med; div_acf_med; corr_cons_div_med};

% Organize data matrix for the table
headers = ["2.5%","5%","25%","75%","95%","97.5%"];
data_matrix = [headers; equity_premium_avg_quant; market_return_std_quant; ... 
    risk_free_avg_quant; risk_free_std_quant; pd_avg_quant; pd_std_quant; ...
    pd_acf_quant; cons_avg_quant; cons_std_quant; cons_acf_quant; div_avg_quant; ...
    div_std_quant; div_acf_quant; corr_cons_div_quant];

% Loop through the different elements of the results table filling it in
for k=1:15
    sim_results_table{k,1} = first_column{k};
    if k == 1
        sim_results_table{k,2} = second_column{k};
        sim_results_table{k,3} = third_column{k};
    else
        sim_results_table{k,2} = num2str(second_column{k},'%10.2f');
        sim_results_table{k,3} = num2str(third_column{k},'%10.2f');
    end
    for l=1:6
        if k == 1
            sim_results_table{k,l+3} = char(data_matrix(k,l));
        else
            sim_results_table{k,l+3} = num2str(data_matrix(k,l),'%10.2f');
        end
    end
end

