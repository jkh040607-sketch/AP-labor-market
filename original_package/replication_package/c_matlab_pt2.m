%
% Climbing and Falling Off the Ladder: 
% Asset Pricing Implications of Labor 
% Market Event Risk
%
% Lawrence D. W. Schmidt
% MIT
%
% Replication Package
% 2024
%


% Preliminaries
clc; 
close('all');
addpath('./misc')
addpath('./idrisk_calib')
addpath('./projection_solution')
addpath('./toolbox')
rng(2025)
clear;

%% Generate Figure 2, Figure 5, and Figure A.1 Panel A and B
income_returns_emp_graphs

%% Generate Figures 3 and 4, and Tables 1, 3, A1, A2, A7, and A8
idio_and_perma_risk_dist

table1 = goodness_of_fit_table;
table3 = calib_comparison;
tableA1 = summ_stats_short;
tableA2 = summ_stats_wide;
tableA7 = param_est_table;
tableA8 = nondiv_income;

%% Generate Figure 6
impulse_resp_to_re_inno

%% Generate Figure A.2 and A.3, and Tables 2, 4, and A11
% Note: In run_simulation.m, the number of simulations can be reduced from
% 50000 to speed up run time
run_solution

table4 = table4.final;