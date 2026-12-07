function [F,J]=value_function_EZ_obj_jmp(coeffsVC,aggcgth_grid,ceidrisk_grid,...
               cheb_terms_curr,quad_cheb_terms,quad_weights,delta,gamma,Rho)
% [F,J]=value_function_EZ_obj(coeffsVC,aggcgth_grid,ceidrisk_grid,...
%       cheb_terms_curr,quad_cheb_terms,quad_weights,Beta,Alpha,Rho)
%
% Calculates approximation errors for a numerical solution for the
% value-consumption ratio in a model with Epstein-Zin preferences and
% incomplete market shocks of the form considered in Schmidt (2016):
%
%     \Delta c_{it+1} = \Delta c_{t+1} + \eta_{i,t+1},
%
% where \eta_{i,t+1} is an idiosyncratic shock which is iid across agents
% conditional on the aggregate state and uninsurable. In this case, the
% value function satisfies (for alpha neq 1 and Rho neq 1)
%
% vc_t = 1/(1-Rho)log[(1-Beta) + ...
%        Beta[E_t exp((1-Alpha)(\Delta c_{t+1} + \kappa_{t+1} + vc_{t+1}))]^{(1-Rho)/(1-Alpha)}]
%
% where \kappa_{t+1} is a certainty equivalent over the idiosyncratic
% shocks. This function calculates the difference between the LHS and RHS,
% where the expectation is approximated using a quadrature rule. The
% value-consumption ratio is approximated by a linear combination of basis
% functions (our naming convention suggests that they are Chebyshev
% polynomials). We evaluate the approximation errors at N collocation
% points. Routine also calculates a Jacobian matrix for these errors to
% speed up the optimization.
%
% INPUTS: 
%  - COEFFSVC      :  1 x NPARAMS vector of coefficients for value-consumption
%                     ratio
%  - AGGCGTH_GRID  :  NQUAD x N vector with aggregate consumption growth \Delta c_{t+1}.
%                     Rows are associated with different quadrature nodes,
%                     columns are associated with different collocation pts
%  - CEIDRISK_GRID :  NQUAD x N vector with certainty equivalents over 
%                     higher moments of idiosyncratic shocks: 
%   \kappa_{t+1} = 1/(1-Alpha)log E[exp((1-Alpha)\eta_{i,t+1}) | F_{t+1}].
%                     Rows are associated with different quadrature nodes,
%                     columns are associated with different collocation pts
%  - CHEB_TERMS_CURR: N x NPARAMS vector with basis functions (e.g. cheb
%                     polynomials) associated with the CURRENT state. Rows
%                     index different collcation pts, cols index basis fcns
%  - QUAD_CHEB_TERMS: NQUAD x NPARAMS x N vector with basis functions (e.g. cheb
%                     polynomials) associated with quadrature nodes of FUTURE state. 
%                     DIM 1: Quadrature nodes, DIM2: Basis functions, DIM3:
%                     collocation points
%  - DELTA          : Rate of time preference parameter
%  - GAMMA          : Risk aversion parameter
%  - RHO            : 1/Elasticity of intertemporal substitution
%
% OUTPUTS:
%  - F              : N x 1 vector equal to LHS - RHS of the recursion above
%  - J              : N x NPARAMS matrix with Jacobian of LHS - RHS with
%                     respect to the COEFFSVC vector

% get dimension sizes and preallocate memory
N = size(aggcgth_grid,2);
Nparams = length(coeffsVC);
F = zeros(N,1); % Euler equation errors
calc_jacobian = 0;
if nargout > 1
    J = zeros(N,length(coeffsVC)); % Jacobian of Euler equation errors to params
    calc_jacobian = 1;
end

for j=1:N
    % First, calculate (scalar) log VC ratio
    VC = cheb_terms_curr(j,:)*coeffsVC'; 
    % calculate part of gradient (if required)
    if calc_jacobian
        dVC_dparams = cheb_terms_curr(j,:);
    end
    
    % (N_cheb x 1) vector of future VC ratios at quad nodes
    VCprime = quad_cheb_terms(:,:,j)*coeffsVC'; 
    
    % first, calculate log certainty equivalent (depends on gamma)
    if abs(gamma-1) > 0.01 % start with non-log case
        log_CE = 1/(1-gamma)*log(quad_weights'*exp( (1-gamma)*(aggcgth_grid(:,j)+ceidrisk_grid(:,j)+VCprime) ) );
        if calc_jacobian
            dlog_CE_dparams = sum(repmat(quad_weights.*exp((1-gamma)*(aggcgth_grid(:,j)+ceidrisk_grid(:,j)+VCprime)),1,Nparams)...
                               .* quad_cheb_terms(:,:,j))/exp((1-gamma)*log_CE);
        end               
    else % use limit (log certainty equivalent) when gamma = 1
        log_CE =  quad_weights'*(aggcgth_grid(:,j)+ceidrisk_grid(:,j)+VCprime);
        if calc_jacobian %note that if alpha = 1, log CE is linear in parameters
            dlog_CE_dparams = sum(repmat(quad_weights,1,Nparams).*quad_cheb_terms(:,:,j));
        end
    end    
    
    % Second, depending on value of the EIS, plug CE into aggregator and
    % calculate objective function
    if abs(Rho-1) > 0.01 % EIS neq 1 case first
        F(j) = VC - 1/(1-Rho)*log(1-delta + delta*exp((1-Rho)*log_CE));
        if calc_jacobian
            dlogRHS_dlog_CE = delta*exp((1-Rho)*log_CE)/(1-delta + delta*exp((1-Rho)*log_CE));                         
        end
    else % EIS = 1 case here: recursions are much simpler
        F(j) = VC - delta * log_CE;
        if calc_jacobian
            dlogRHS_dlog_CE = delta;
        end    
    end 
    
    % calculate Jacobian here (if one is requested)
    if calc_jacobian
        J(j,:) = dVC_dparams - dlogRHS_dlog_CE*dlog_CE_dparams;
    end
end