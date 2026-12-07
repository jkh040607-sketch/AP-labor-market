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
addpath('./idrisk_calib')
rng(2025)
clear;

% Generate Figure 1 Panel A, B, and C, and Tables A.4 and A.5
skewness_fit_and_moments

tableA4 = lag_trans_matrix_out;
tableA5 = performance_table_sorted;
