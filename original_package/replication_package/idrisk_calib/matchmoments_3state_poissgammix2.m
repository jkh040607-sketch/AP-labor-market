function [obj,target_moments, fitted_quantiles_5yr,fitted_intensities,fitted_quantiles_1yr,fitted_quantiles_3yr,resids,p] = ...
                     matchmoments_3state_poissgammix2(params,linidx_qtrly,calibration_targets,...
                                         weight_matrix,bus_cycle_ind_1yr,bus_cycle_ind_5yr,...
                                         ma_length,parse_params_fcn_name,target_mom_fcn_name,trim_both)
%INPUTS
%  - PARAMS = (mu_b, mu_g, sigma_s, sigma_n, pbar_b, pbar_g, beta)
%  - LINIDX_QTRLY = T x 1 vector with quarterly data for the linear index
%                   which is assumed to be a sufficient statistic for the
%                   probability of getting a big shock
%  - ALPHA = vector with probability indices associated with desired
%            quantiles
%  - SIM_NORMALS = Nsim x T vector with simulated normals 
%  - SIM_UNIFS   = Nsim x T vector with simulated uniforms                                   

if nargin < 7
    ma_length = 0;
end
if nargin < 8
    target_mom_fcn_name = 'get_target_moments_v1';
end
    
if ma_length == 0
    nyr = size(linidx_qtrly,1)/4;
else    
    nyr = (size(linidx_qtrly,1)-(ma_length-1))/4;
end    

qind = [0.1,0.25,0.5,0.75,0.9,0.95,0.99]';
omega_end = 20;
max_x = 9;
N = 2^10;


%% Parse parameteres and calculate MA coefficients here

p = feval(parse_params_fcn_name,params);
[ma_p_coeffs_1yr,ma_p_coeffs_3yr,ma_p_coeffs_5yr] = get_ma_coeffs_trans(p.phi_ma,ma_length);


%% next, calculating quarterly intensities
% for now, we impose the restriction that the probability of switching is
% approximately constant (i.e. sum of the intensities is constant)


if trim_both == 1    
    linidx_qtrly(p.lambda_0g + linidx_qtrly*p.lambda_1g < 0) = -p.lambda_0g / p.lambda_1g;
    linidx_qtrly(p.lambda_0b - linidx_qtrly*p.lambda_1b < 0) =  p.lambda_0b / p.lambda_1b;    
end    

intensities_g = max(p.lambda_0g + linidx_qtrly*p.lambda_1g,0);
intensities_b = max(p.lambda_0b - linidx_qtrly*p.lambda_1b,0);


if nargout > 3
   fitted_intensities = [intensities_b,intensities_g]; 
end    


% reshaping data to match form of input to getQ_poissgamgam2_mix function
intensities_5yr = zeros(23+ma_length,nyr-5,2);
if nargout > 3
    intensities_3yr = zeros(15+ma_length,nyr-3,2);
else
   intensities_3yr = [];
end    
    intensities_1yr = zeros(7+ma_length,nyr-1,2);

for yr = 2:nyr
    qtridx = 4*(yr-1) + 4 + max(ma_length-1,0);
    intensities_1yr(:,yr-1,1) = intensities_g(qtridx:-1:qtridx-6-ma_length);
    intensities_1yr(:,yr-1,2) = intensities_b(qtridx:-1:qtridx-6-ma_length);
    
    if nargout > 4

        if yr > 3
            intensities_3yr(:,yr-3,1) = intensities_g(qtridx:-1:qtridx-14-ma_length);
            intensities_3yr(:,yr-3,2) = intensities_b(qtridx:-1:qtridx-14-ma_length);
        end
    end    
    if yr > 5
        intensities_5yr(:,yr-5,1) = intensities_g(qtridx:-1:qtridx-22-ma_length);
        intensities_5yr(:,yr-5,2) = intensities_b(qtridx:-1:qtridx-22-ma_length);
    end
    
end   



%% calculate relevant quantiles and moments
[fitted_quantiles_1yr,fitted_quantiles_3yr,fitted_quantiles_5yr,...
          fitted_stdevs,fitted_3cmoms,fitted_4cums] = ...
          getQ_poissgamgam2_mix(intensities_1yr,intensities_3yr,intensities_5yr,...
                             p,qind,omega_end,max_x,N,ma_length,ma_p_coeffs_1yr,...
                             ma_p_coeffs_3yr,ma_p_coeffs_5yr) ;


%% calculate residual vector and evaluate objective
target_moments = feval(target_mom_fcn_name,fitted_quantiles_1yr,fitted_quantiles_3yr,...
                       fitted_quantiles_5yr,fitted_stdevs,fitted_3cmoms,fitted_4cums,...
                       bus_cycle_ind_1yr,bus_cycle_ind_5yr);


resids = target_moments - calibration_targets;

% calcualing weighted sum of absolute residuals
obj = resids'*weight_matrix*resids;       
obj = min(obj,1e6);
