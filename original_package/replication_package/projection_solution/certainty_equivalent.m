function [certainty_equivalent_grid]=certainty_equivalent( ...
    gamma, ...
    mu_b_grid, ...
    sigma_b_grid, ...
    lambda_t_grid, ...
    ce_type)
%
% Calculates the grid of certainty equivalents as derived in Kyle Kost's 
% "Larry Schmidt Job Market Paper - Solving for WC and P/D"
%
% INPUTS:
%  - GAMMA                      : Risk aversion parameter
%  - MU_B_GRID                  : Mean of disaster shocks
%  - SIGMA_B_GRID               : Volatility of disaster shocks
%  - LAMBDA_T_GRID              : Probability disaster occurs
%  - CE_TYPE                    : If 0, calculates the kappa certainty 
%                               : equivalent. If positive, calculates the nu
%                               : certainty equivalent

global EPSILON;
global CALC_KAPPA_CE;

if ce_type == CALC_KAPPA_CE
    gamma_coeff = 1 - gamma;
else
    gamma_coeff = -1 * gamma;
end

if abs(gamma_coeff) > EPSILON
    certainty_equivalent_grid = ...
        lambda_t_grid .* ...
        (((1 / gamma_coeff) * (exp((gamma_coeff * mu_b_grid) ...
                                    + (1/2 * (sigma_b_grid.^2).*(gamma_coeff.^2))) ...
                                    - 1)) ...
         - (exp(mu_b_grid + (1/2 * (sigma_b_grid.^2))) - 1));
else
    % TODO add case when gamma_coeff ~ 0
end
