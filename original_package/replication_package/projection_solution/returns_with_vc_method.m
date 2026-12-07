function [F,J]=returns_with_vc_method( ...
    coeffsVC, ...
    coeffsPD_VC, ...
    aggcgth_grid, ...
    aggdgth_grid, ...
    ce_kappa_grid, ...
    ce_nu_grid, ...
    cheb_terms_curr, ...
    quad_cheb_terms, ...
    quad_weights, ...
    delta, ...
    gamma, ...
    rho, ...
    market)
% [F,J]=return_function_jmp(coeffsVC,aggcgth_grid,ceidrisk_grid,...
%       cheb_terms_curr,quad_cheb_terms,quad_weights,Beta,gamma,Rho)
%
% Calculates approximation errors for a numerical solution for the
% returns in a model with Epstein-Zin preferences and
% incomplete market shocks of the form considered in Schmidt (2016):
%
%     \Delta c_{it+1} = \Delta c_{t+1} + \eta_{i,t+1},
%
% where \eta_{i,t+1} is an idiosyncratic shock which is iid across agents
% conditional on the aggregate state and uninsurable. The returns satisfy
%
% E_t[exp((1-gamma)rho*vc_{t+1}-gamma*log R_{w,t+1}-gamma*nu_{t+1}+log R_tilde_{t+1})]
%    = E_t[exp((1-gamma)*vc_{t+1}+(1-gamma)*log R_{w,t+1}+(1-gamma)*kappa_{t+1})]
%
% where \kappa_{t+1} and nu_{t+1} are certainty equivalents over the idiosyncratic
% shocks. R_{w,t+1} is also a complicated function of vc and other objects
% See "value function iterations - jmp" document for more information.
%
% This function calculates the difference between the LHS and RHS,
% where the expectation is approximated using a quadrature rule. The
% returns are approximated by a linear combination of basis
% functions (our naming convention suggests that they are Chebyshev
% polynomials). We evaluate the approximation errors at N collocation
% points. Routine also calculates a Jacobian matrix for these errors to
% speed up the optimization.
%
% INPUTS: 
%  - COEFFSVC      :  1 x NPARAMS vector of coefficients for value-consumption
%                     ratio
%  - COEFFSPD_VC   :  1 x NPARAMS vector of coefficients for price-dividend
%                     ratio for VC method
%  - AGGCGTH_GRID  :  NQUAD x N vector with aggregate consumption growth \Delta c_{t+1}.
%                     Rows are associated with different quadrature nodes,
%                     columns are associated with different collocation pts
%  - CE_KAPPA_GRID :  NQUAD x N vector with certainty equivalents over 
%                     higher moments of idiosyncratic shocks: 
%   \kappa_{t+1} = 1/(1-gamma)log E[exp((1-gamma)\eta_{i,t+1}) | F_{t+1}].
%                     Rows are associated with different quadrature nodes,
%                     columns are associated with different collocation pts
%  - CE_NU_GRID :  NQUAD x N vector with certainty equivalents over 
%                     higher moments of idiosyncratic shocks: 
%   \nu_{t+1} = -1/gammalog E[exp(-gamma\eta_{i,t+1}) | F_{t+1}].
%                     Rows are associated with different quadrature nodes,
%                     columns are associated with different collocation pts
%  - QUAD_CHEB_TERMS: NQUAD x NPARAMS x N vector with basis functions (e.g. cheb
%                     polynomials) associated with quadrature nodes of FUTURE state. 
%                     DIM 1: Quadrature nodes, DIM2: Basis functions, DIM3:
%                     collocation points
%  - DELTA          : Rate of time preference parameter
%  - GAMMA          : Risk aversion parameter
%  - RHO            : 1/Elasticity of intertemporal substitution
%  - MARKET         : Adapts the code to solve for either the market return
%                     (market=1) or the risk-free rate (market=0)
%
% OUTPUTS:
%  - F              : N x 1 vector equal to LHS - RHS of the recursion above
%  - J              : N x NPARAMS matrix with Jacobian of LHS - RHS with
%                     respect to the COEFFSVC vector

% Get dimension sizes and preallocate memory
N = size(aggcgth_grid,2);
Nparams = length(coeffsPD_VC);
F = zeros(N,1); % Euler equation errors
J = zeros(N,length(coeffsPD_VC)); % Jacobian of Euler equation errors to params

for j=1:N
    % Calculate (scalar) log VC ratio and log PD ratio
    vc = cheb_terms_curr(j,:)*coeffsVC'; 
    pd_vc = cheb_terms_curr(j,:)*coeffsPD_VC';
    
    % (N_cheb x 1) vector of future VC ratios at quad nodes and 
    % calculate the future log PD ratios for the log R_tilde return
    vc_prime = quad_cheb_terms(:,:,j)*coeffsVC';
    pd_prime_vc = quad_cheb_terms(:,:,j)*coeffsPD_VC';
    
    vt = log(value_per_unit_initial_wealth(vc, rho, delta)); 
    vt_prime = log(value_per_unit_initial_wealth(vc_prime, rho, delta));
    
    rw = log(avg_return_wealth( ...
        exp(aggcgth_grid(:,j)), ...
        exp(vt), ...
        exp(vt_prime), ...
        rho, ...
        delta));
    rk = log(market*exp(pd_prime_vc)+1) - pd_vc + (market * aggdgth_grid(:,j));

    % Eq. 0.9 from Kyle Kost's "Larry Schmidt Job Market Paper - Solving for WC
    % and P/D"
    lhs = exp((1-gamma)*vt_prime - gamma*rw - gamma*ce_nu_grid(:,j) + rk);
     
    % Eq. 0.10 from Kyle Kost's "Larry Schmidt Job Market Paper - Solving for WC
    % and P/D"
    rhs = exp((1-gamma)*vt_prime + (1 - gamma)*rw ...
              + (1 - gamma)*(ce_kappa_grid(:,j)));
                  
    dlhs_dparams = (market*sum(repmat(quad_weights.*lhs,1,Nparams)...
                               .* quad_cheb_terms(:,:,j) ...
                               ./(repmat(exp(pd_prime_vc)+1,1,Nparams)) ...
                               .*(repmat(exp(pd_prime_vc),1,Nparams))) ...
                    ./(quad_weights'*lhs)) ...
                   - (quad_weights'*lhs) ...
                                        .*cheb_terms_curr(j,:) ...
                                        ./(quad_weights'*lhs);

    drhs_dparams = 0;

    F(j) = log(quad_weights'*lhs) - log(quad_weights'*rhs);
    J(j,:) = dlhs_dparams - drhs_dparams;

end
