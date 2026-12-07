% This script is the main entrypoint for interacting with the model solution. 
% It specifies the necessary parameters and options, runs the model solution, 
% and performs additional calibrations.

addpath(genpath(pwd));
addpath('./toolbox')

%close all;

global OUTPUT_DIR;

global EPSILON;

global CALC_KAPPA_CE;
global CALC_NU_CE;

global CALC_RISK_FREE_RATE;
global CALC_MARKET_RETURN;

global FROM_QUARTERLY_TO_ANNUAL_PERCENT;

% Initialize globals
OUTPUT_DIR = strcat(mfilename('fullpath'), '/../../../', 'diagnostic_output/');

EPSILON = 0.01;

CALC_KAPPA_CE = 0;
CALC_NU_CE = 1;

CALC_RISK_FREE_RATE = 0;
CALC_MARKET_RETURN = 1;

FROM_QUARTERLY_TO_ANNUAL_PERCENT = 400;

%representative_agent = 0; % whether to do representative agent model (vs incomplete markets)
%simulation_case = 1; % 1 for baseline, 2 for no covariance, 3 for less CF vol, 4 for IID cons

% result storage
d = struct;
dn1 = dictionary(0,"incomplete_market",1,"representative_agent");
dn2 = dictionary(1,"baseline",2,"no_covariance",3,"less_cf_vol",4,"iid_cons");




% loop over different configurations of model parameters here; save outputs
% for table 4
table4 = struct();

for representative_agent = 0:1

    d.(dn1(representative_agent)) = struct;

    for simulation_case = 1:4

        % Initialize grid inputs
        init_grid_options = struct();
        
        if representative_agent ==0
            init_grid_options.delta = 0.9745;
        elseif representative_agent == 1 && simulation_case <= 2
            init_grid_options.delta = 0.996;
        elseif representative_agent == 1 && simulation_case > 2
            init_grid_options.delta = 0.992;
        end
        
        init_grid_options.gamma = 11;
        init_grid_options.psi = 2;
        
        init_grid_options.mu_c = 0.02 / 4;
        init_grid_options.mu_d = 0.0075 / 4;
        
        if simulation_case == 4
            init_grid_options.phi_c = 0;
            init_grid_options.phi_d = 0.025;
        else
            init_grid_options.phi_c = 0.000366;
            init_grid_options.phi_d = 0.025;
        end
        
        init_grid_options.rho_x = 0.8847;
        init_grid_options.rho_sigma = 0.9446;
        
        init_grid_options.mu_b_bar = -0.18;
        init_grid_options.mu_b_slope_x = 0;
        init_grid_options.mu_b_slope_cgth = 0;
        
        init_grid_options.sigma_b_bar = 0.115;
        init_grid_options.sigma_b_slope_x = 0;
        init_grid_options.sigma_b_slope_cgth = 0;
        
        if representative_agent == 0
            init_grid_options.lambda_0 = 0.0065;
            init_grid_options.lambda_1 = -0.0026;
            init_grid_options.lambda_slope_cgth = 0;
        elseif representative_agent == 1
            init_grid_options.lambda_0 = 0;
            init_grid_options.lambda_1 = 0;
            init_grid_options.lambda_slope_cgth= 0;
        end
        
        init_grid_options.varphi_c = 0.0125;
        init_grid_options.varphi_d = 0.045;
        init_grid_options.varphi_x = sqrt(1 - init_grid_options.rho_x^2);
        init_grid_options.varphi_sigma = 0.1674;
        
        if simulation_case == 2
            init_grid_options.pi_c = 2.5;
            init_grid_options.pi_x = 0;
            init_grid_options.pi_sigma = 0;
        else
            init_grid_options.pi_c = 2.5;
            init_grid_options.pi_x = 0.04;
            init_grid_options.pi_sigma = -0.0896;
        end
        
        init_grid_options.chi = -0.66;
        
        
        init_grid_options.x_grid_min = -4;
        init_grid_options.x_grid_max = 4;
        init_grid_options.sigma_grid_min = 0;
        init_grid_options.sigma_grid_max = 3;
        init_grid_options.approx_pol_degree = 4;
        init_grid_options.num_grid_points = 31;
        
        
        init_grid_options.diag_mode = false;
        
        % option to maintain nonnegative poisson intensity
        init_grid_options.nonnegative_lambda = false;
        
        init_grid_options.simulation_case = simulation_case;
        init_grid_options.representative_agent = representative_agent;
        
        % option to use bspline rather than chebyshev polynomial basis 
        init_grid_options.bspline = false;
        
        [grid_options] = setup_grid(init_grid_options);

        % extract table 2
        if isfield(grid_options, 'table2')
            table2 = grid_options.table2;
        end
        
        % Solve the model
        grid_options.diag_plots = true;
        grid_options.diag_mode = true;
        [log_vc, log_pd_r_vc, log_pd_rf_vc, level_r_vc, level_rf_vc, ...
         figureA2_tmp, figureA3_tmp, grid_options_with_coeffs] = solve_for_valuation_ratios(grid_options);
        
        if grid_options_with_coeffs.diag_mode
            grid_options_with_coeffs.representative_agent = representative_agent;
            sim_results_table = run_simulation(grid_options_with_coeffs);
            d.(dn1(representative_agent)).(dn2(simulation_case)) = sim_results_table;

            if ~isfield(table4, dn1(representative_agent))
                table4.(dn1(representative_agent)) = [];
            end

            % create table A11
            if simulation_case == 1 && representative_agent == 0
                texify('./Results/tableA11.tex',sim_results_table);
                tableA11 = sim_results_table;
                figureA2 = figureA2_tmp;
                figureA3 = figureA3_tmp;
            end

            temp = sim_results_table(:,3);
            temp(1) = {char(dn2(simulation_case))};
            table4.(dn1(representative_agent)) = [table4.(dn1(representative_agent)), temp];
            table4.estimate = sim_results_table(:,1:2);
        end

    end

end

% compile all tables into one larger table 
if grid_options_with_coeffs.diag_mode
    if isfield(table4, 'incomplete_market')
        table4.combined = table4.incomplete_market(1,:);
    else
        table4.combined = table4.representative_agent(1,:);
    end

    estimate = {'Moment', 'Estimate'};
    markets = {'Markets'};
    
    for row = 2:8

        if isfield(table4, 'incomplete_market')
            table4.combined = [table4.combined; table4.incomplete_market(row,:)];
            markets = [markets; 'Inc'];
        end

        if isfield(table4, 'representative_agent')
            table4.combined = [table4.combined; table4.representative_agent(row,:)];
            markets = [markets; 'RA'];
        end
        
        estimate = [estimate; table4.estimate(row,:)];
        if isfield(table4, 'incomplete_market') && isfield(table4, 'representative_agent')
            blank = {'',''};
            estimate = [estimate; blank];
        end
    end

    if isfield(table4, 'incomplete_market')
        table4.combined = [table4.combined; table4.incomplete_market(9:end,:)];
        estimate = [estimate; table4.estimate(9:end,1:2)];
    else
        table4.combined = [table4.combined; table4.representative_agent(9:end,:)];
        estimate = [estimate; table4.estimate(9:end,1:2)];
    end
    markets = [markets; repmat({'Both'}, 7, 1)];

    table4.final = [estimate, markets, table4.combined];

    texify('./Results/table4.tex',table4.final);


end



