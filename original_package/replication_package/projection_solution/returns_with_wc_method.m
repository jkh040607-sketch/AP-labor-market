function [F,J]=returns_with_wc_method(coeffsWC,coeffsPD_WC,aggcgth_grid,aggdgth_grid,ceidrisk_grid_nu,...
               cheb_terms_curr,quad_cheb_terms,quad_weights,delta,gamma,Rho,market)
% [F,J]=price_dividend_function_jmp(coeffsWC,coeffsPD,aggcgth_grid,aggdgth_grid,ceidrisk_grid_nu,...
%               cheb_terms_curr,quad_cheb_terms,quad_weights,delta,gamma,Rho)
%
% Calculates approximation errors for a numerical solution for the
% price_dividend ratio in a model with Epstein-Zin preferences and
% incomplete market shocks of the form considered in Schmidt (2016):
%
%     \Delta c_{it+1} = \Delta c_{t+1} + \eta_{i,t+1},
%
% where \eta_{i,t+1} is an idiosyncratic shock which is iid across agents
% conditional on the aggregate state and uninsurable. In this case, the
% wealth consumption ratio satisfies (for alpha neq 1 and Rho neq 1)
%
% log WC_t = -1/(1-theta)*log E_t[delta^theta*exp(-gamma*(Delta c_{t+1}+(1-theta)/gamma*log(WC_{t+1}+1)+nu_{t+1})+Delta d_{t+1}+ log(P_{t+1}/D_{t+1}+1)-log(P_t/D_t))]
%
% where \nu_{t+1} is a certainty equivalent over the idiosyncratic
% shocks. This function calculates the difference between the LHS and RHS,
% where the expectation is approximated using a quadrature rule. The
% price-dividend ratio is approximated by a linear combination of basis
% functions (our naming convention suggests that they are Chebyshev
% polynomials). We evaluate the approximation errors at N collocation
% points. Routine also calculates a Jacobian matrix for these errors to
% speed up the optimization.
%
% INPUTS: 
%  - COEFFSWC      :  1 x NPARAMS vector of coefficients for price-dividend
%                     ratio
%  - COEFFSPD_WC   :  1 x NPARAMS vector of coefficients for price-dividend
%                     ratio for WC method
%  - AGGCGTH_GRID  :  NQUAD x N vector with aggregate consumption growth \Delta c_{t+1}.
%                     Rows are associated with different quadrature nodes,
%                     columns are associated with different collocation pts
%  - AGGDGTH_GRID  :  NQUAD x N vector with aggregate dividend growth \Delta d_{t+1}.
%                     Rows are associated with different quadrature nodes,
%                     columns are associated with different collocation pts
%  - CEIDRISK_GRID_NU :  NQUAD x N vector with nu certainty equivalent over 
%                     higher moments of idiosyncratic shocks: 
%   \nu_{t+1} = -1/gamma*log E[exp(-gamma*\eta_{i,t+1}) | F_{t+1}].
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
%  - MARKET         : Adapts the code to solve for either the market return
%                     (market=1) or the risk-free rate (market=0)
%
% OUTPUTS:
%  - F              : N x 1 vector equal to LHS - RHS of the recursion above
%  - J              : N x NPARAMS matrix with Jacobian of LHS - RHS with
%                     respect to the COEFFSWC vector

% get dimension sizes and preallocate memory
N = size(aggcgth_grid,2);
Nparams = length(coeffsPD_WC);
F = zeros(N,1); % Euler equation errors
theta = (1-gamma)/(1-Rho);
calc_jacobian = 0;
if nargout > 1
    J = zeros(N,length(coeffsPD_WC)); % Jacobian of Euler equation errors to params
    calc_jacobian = 1;
end

for j=1:N
    % First, calculate (scalar) log  WC ratio and (scalar) log PD ratio
    WC = cheb_terms_curr(j,:)*coeffsWC'; 
    PD_WC = cheb_terms_curr(j,:)*coeffsPD_WC';
    
    % (N_cheb x 1) vector of future log WC ratios at quad nodes
    % (N_cheb x 1) vector of future log PD ratios at quad nodes
    WCprime = quad_cheb_terms(:,:,j)*coeffsWC'; 
    PDprime_WC = quad_cheb_terms(:,:,j)*coeffsPD_WC';
    
    % first, calculate log certainty equivalent (depends on theta)
    if abs(gamma-1) > 0.01 % start with non-log case
        %log_CE = log(quad_weights'*exp( theta*log(delta) -gamma*(aggcgth_grid(:,j)+ceidrisk_grid_nu(:,j))-(1-theta)*log(exp(WCprime)+1) + aggdgth_grid(:,j) - PD_WC+log(exp(PDprime_WC)+1)) );
        log_CE = log(quad_weights'*exp( theta*log(delta) -gamma*(aggcgth_grid(:,j)+ceidrisk_grid_nu(:,j))-(gamma-Rho)/(1-Rho)*(log(exp(WCprime)+1) - WC)+ aggdgth_grid(:,j) - PD_WC+log(market*exp(PDprime_WC)+1)));
        if calc_jacobian
            %dlog_CE_dparams = sum((repmat(quad_weights.*exp(theta*log(delta)-gamma*(aggcgth_grid(:,j)+ceidrisk_grid_nu(:,j))-(1-theta)*log(exp(WCprime)+1)+aggdgth_grid(:,j) - PD_WC+log(exp(PDprime_WC)+1)),1,Nparams)...
             %                  .*quad_cheb_terms(:,:,j))./(repmat(exp(PDprime_WC)+1,1,Nparams)).*(repmat(exp(PDprime_WC),1,Nparams)))./exp(log_CE) - (quad_weights'*exp(theta*log(delta)-gamma*(aggcgth_grid(:,j)+ceidrisk_grid_nu(:,j)+(1-theta)/gamma*log(exp(WCprime)+1)+aggdgth_grid(:,j) - PD_WC+log(exp(PDprime_WC)+1)))).*cheb_terms_curr(j,:);
            dlog_CE_dparams = market*sum((repmat(quad_weights.*exp(theta*log(delta)-gamma*(aggcgth_grid(:,j)+ceidrisk_grid_nu(:,j))-(1-theta)*(log(exp(WCprime)+1)-WC)+aggdgth_grid(:,j) - PD_WC+log(market*exp(PDprime_WC)+1)),1,Nparams)...
                               .*quad_cheb_terms(:,:,j))./(repmat(exp(PDprime_WC)+1,1,Nparams)).*(repmat(exp(PDprime_WC),1,Nparams)))./exp(log_CE) - (quad_weights'*exp(theta*log(delta)-gamma*(aggcgth_grid(:,j)+ceidrisk_grid_nu(:,j))-(1-theta)*(log(exp(WCprime)+1)-WC)+aggdgth_grid(:,j) - PD_WC+log(market*exp(PDprime_WC)+1))).*cheb_terms_curr(j,:)./exp(log_CE);
        end               
    else % use limit (log certainty equivalent) when gamma = 1
        log_CE =  log(quad_weights'*exp(-aggcgth_grid(:,j)-ceidrisk_grid_nu(:,j)-log(exp(WCprime)+1)+WC+aggdgth_grid(:,j)-PD_WC+log(market*exp(PDprime_WC)+1)));
        if calc_jacobian 
            dlog_CE_dparams = market*sum((repmat(quad_weights.*exp(-(aggcgth_grid(:,j)+ceidrisk_grid_nu(:,j)+log(exp(WCprime)+1))+aggdgth_grid(:,j)-PD_WC+log(exp(PDprime_WC)+1)),1,Nparams)...
                               .*quad_cheb_terms(:,:,j))./(repmat(exp(PDprime_WC)+1,1,Nparams)).*(repmat(exp(PDprime_WC),1,Nparams)))./exp(log_CE)-(quad_weights'*exp(-(aggcgth_grid(:,j)+ceidrisk_grid_nu(:,j)+log(exp(WCprime)+1)-WC)+aggdgth_grid(:,j)-PD_WC+log(market*exp(PDprime_WC)+1))).*cheb_terms_curr(j,:)./exp(log_CE);
        end
    end    
    
    % Second, we will calculate the final function only for the rho not
    % equal to 1 case because the limits for the other case are tricky
    if abs(Rho-1) > 0.01 % EIS neq 1 case first
        F(j) = log_CE;
        if calc_jacobian
            dlogRHS_dlog_CE = 1;                         
        end
    else % EIS = 1 will be skipped
        Disp('Do not compute WC ratio for EIS=1 because limits are tricky')  
    end 
    
    % calculate Jacobian here (if one is requested)
    if calc_jacobian
        J(j,:) = dlogRHS_dlog_CE*dlog_CE_dparams;
    end
end