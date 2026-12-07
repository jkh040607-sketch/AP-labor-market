function [fitted_quantiles_1yr,fitted_quantiles_3yr,fitted_quantiles_5yr,...
          fitted_stdevs,fitted_3cmoms,fitted_4cums,all_CDFs,all_PDFs] = ...
          getQ_poissgamgam2_mix(intensities_1yr,intensities_3yr,intensities_5yr,...
                             p,qind,omega_end,max_x,N,ma_length,ma_p_coeffs_1yr,...
                             ma_p_coeffs_3yr,ma_p_coeffs_5yr)                       
% [fitted_quantiles_1yr,fitted_quantiles_3yr,fitted_quantiles_5yr,...
%           fitted_stdevs,fitted_3cmoms,fitted_4cums,all_CDFs,all_PDFs] = ...
%           getQ_poissgamgam2_mix(intensities_1yr,intensities_3yr,intensities_5yr,...
%                                 p,qind,omega_end,max_x,N,ma_length,ma_p_coeffs_1yr,...
%                                 ma_p_coeffs_3yr,ma_p_coeffs_5yr) 
%
% Estimates quantiles of the idiosyncratic shock process with two state-dependent jump
% components (with gamma-distributed jump sizes), where the state
% variables are observed quarterly and income growth rates are observed
% annually, at 1, 3, and 5 year frequencies. All shocks are permitted to be
% normal or gamma-distributed. State-independent gamma shocks are made to be
% symmetric, which is accomplished by subtracting two gammas with the same
% shape and scale parameters
%
% Quantiles are estimated using Fourier inversion of the characteristic
% function of time-aggregated income growth rates, which is in closed form.
% Inversion is performed using the Fractional Fast Fourier Transform
% Distribution is normalized to have mean zero (in logs)
%
% INPUTS
%   + INTENSITIES_1YR   - 7+MA_LENGTH  x T_1 x 2 vector of 1-year jump intensities
%   + INTENSITIES_3YR   - 15+MA_LENGTH x T_3 x 2 vector of 3-year jump intensities
%   + INTENSITIES_5YR   - 23+MA_LENGTH x T_5 x 2 vector of 5-year jump intensities
%   + P                 - Structure with probability parameters
%       o P.mu_g        - Mean of (log) jump size for good shock
%       o P.mu_b        - Mean of (log) jump size for bad shock
%       o P.sigma_g     - Standard deviation of (log) jump size for good shock
%       o P.sigma_b     - Standard deviation of (log) jump size for bad shock
%       o P.sigma_n     - Standard deviation of (log) state-independent
%                         "neutral" permanent shock (quarterly)
%       o P.sigma_e     - Standard deviation of (log) state-independent
%                         "neutral" transitory shock (ANNUAL)
%       o P.nu_g        - Shape parameter for gamma distribution: good shock
%                         (Leave blank or pass NU_G > 1000 for normal)
%       o P.nu_b        - Shape parameter for gamma distribution: bad shock
%                         (Leave blank or pass NU_B > 1000 for normal)
%       o P.nu_n        - Shape parameter for gamma distribution of permanent
%                         "diffusion" shocks. Leave blank for a normal 
%       o P.nu_e        - Shape parameter for gamma distribution of transitory
%                         "diffusion" shocks. Leave blank for a normal 
%   + QIND              - P x 1 vector of probability indices associated with
%                         quantiles of interest
%   + OMEGA_END         - Upper bound on integration in frequency domain
%                         (argument to the characteristic function)
%   + MAX_X             - Number of standard deviations to include in
%                         the support of the pdf, which is [-MAXX,MAXX]
%   + N                 - Number of absissae to use in FrFT (number of
%                          discretization points)
%   + MA_LENGTH         - Number of additional lags due to transitory risk
%   + MA_P_COEFFS_1YR   - Vector of 1 year moving average coefficients
%   + MA_P_COEFFS_3YR   - Vector of 3 year moving average coefficients
%   + MA_P_COEFFS_5YR   - Vector of 5 year moving average coefficients
%
% OUTPUTS
%   + FITTED_QUANTILES_1YR - T_1 x P vector of quantiles at 1-year horizon
%   + FITTED_QUANTILES_3YR - T_3 x P vector of quantiles at 3-year horizon
%   + FITTED_QUANTILES_5YR - T_5 x P vector of quantiles at 5-year horizon
%   + FITTED_STDEVS        - 1 x 3 cell array with fitted standard
%                            deviations
%   + FITTED_3CMOMS        - 1 x 3 cell array with fitted standard
%                            deviations
%
% Note: To calculate moments without solving for quantiles, pass an empty
% matrix for QIND (much faster)
%
% This version: September 2014 by Lawrence Schmidt, UCSD
% Fourier inversion code modified from Chapter 14 of Mastro (2013),
% entitled "Application of Characteristic Functions"


% step 0: parse parameters and supply some defaults
mu_g = p.mu_g;
mu_b = p.mu_b;
sigma_g = p.sigma_g;
sigma_b = p.sigma_b;      
sigma_n = p.sigma_n;

% if nu_n is missing or > 1000, permanent shock is normal
% otherwise, nu_n is the difference between two gamma random variables with
% the same shape (nu_n) and scale parameters. Scale is chosen so that
% standard deviation equals sigma_b
if isfield(p,'nu_n')
    if isinf(p.nu_n) || abs(p.nu_n) > 1000
        gam_perm = 0;
        k4_n = 0;        
    else    
        gam_perm = 1;
        nu_n = p.nu_n;
        gsca_n = sigma_n/sqrt(2*nu_n);
        k4_n = 3/nu_n*sigma_n^4; % 4th cumulant
    end
else
    gam_perm = 0;
    k4_n = 0;
end
sigma_e = p.sigma_e;

% same treatment of transitory shock (sigma_e)
if isfield(p,'nu_e')
    if isinf(p.nu_e) || abs(p.nu_e) > 1000
        gam_trans = 0;
        k4_e = 0;
    else    
        gam_trans = 1;
        nu_e = p.nu_e*2; % multiple of 2 comes from time aggregation of 2 transitory shocks
        gsca_e = sigma_e/sqrt(2*p.nu_e);
        k4_e = 3/nu_e*(sqrt(2)*sigma_e)^4; % 4th cumulant
    end
else
    gam_trans = 0;
    k4_e = 0;
end




% mapping jump parameters to 3 parameter location-scale-shape gamma distribution
% same logic allows for normally-distributed jumps as well
% calculating third and fourth central moments (which differ for normal)
if isfield(p,'nu_g')                   
    if isinf(p.nu_g) || abs(p.nu_g) > 1000
        gam_g = 0;
        gloc_g = mu_g ;
        gsca_g = sigma_g;    
        
        mom3_g = 3*mu_g*sigma_g^2 + mu_g^3;
        cmom4_g = 3*sigma_g^4;
  
    else
        gam_g = 1;
        nu_g = p.nu_g; 
        gloc_g = mu_g -sqrt(nu_g)*sigma_g;
        gsca_g = sigma_g/sqrt(nu_g);
        mom3_g = 2/sqrt(nu_g)*sigma_g^3 +3*mu_g*sigma_g^2 + mu_g^3;
        cmom4_g = sigma_g^4*(6/nu_g + 3);
    end
else
    gam_g = 0;
    gloc_g = mu_g ;
    gsca_g = sigma_g;    

    mom3_g = 3*mu_g*sigma_g^2 + mu_g^3;
    cmom4_g = 3*sigma_g^4;
end


if isfield(p,'nu_b')                   
    if isinf(p.nu_b) || abs(p.nu_b) > 1000
        gam_b = 0;
        gloc_b = mu_b ;
        gsca_b = sigma_b;    
        
        mom3_b = 3*mu_b*sigma_b^2 + mu_b^3;
        cmom4_b = 3*sigma_b^4;
  
    else
        gam_b = 1;
        nu_b = p.nu_b; 
        gloc_b = mu_b -sqrt(nu_b)*sigma_b;
        gsca_b = sigma_b/sqrt(nu_b);
        mom3_b = 2/sqrt(nu_b)*sigma_b^3 +3*mu_b*sigma_b^2 + mu_b^3;
        cmom4_b = sigma_b^4*(6/nu_b + 3);
    end
else
    gam_b = 0;
    gloc_b = mu_b ;
    gsca_b = sigma_b;    

    mom3_b = 3*mu_b*sigma_b^2 + mu_b^3;
    cmom4_b = 3*sigma_b^4;
end


% calculating noncentral moments of jump size distributions (these are
% required to calculate the cumulants of the compound Poisson shocks)
mean_g = mu_g;
mom2_g = mu_g^2 + sigma_g^2;
mom4_g = cmom4_g +4*mean_g*mom3_g-6*mom2_g*mean_g^2+3*mean_g^4;

mean_b = mu_b;
mom2_b = mu_b^2 + sigma_b^2;
mom4_b = cmom4_b +4*mean_b*mom3_b-6*mom2_b*mean_b^2+3*mean_b^4;


% supplying some defaults here
if nargin < 5
    qind = [0.1,0.25,0.5,0.75,0.9,0.95,0.99]';
end
if nargin < 6
    omega_end = 100;
end
% to ensure that we evaluate the pdf over a reasonable range, we always
% standardize the growth rates to have mean zero and variance one
%  --->  units of max_x are in standard deviations
% Note: code runs faster as max_x increases, but grid becomes more coarse
if nargin < 7
    max_x = 9;
end
if nargin < 8
    N = 2^10;
end

% Last four outputs are included to allow for transitory components in
% idiosyncratic risk
if nargin < 9
    ma_length = 0;
end    
if nargin < 10
    ma_p_coeffs_1yr = [1/4,1/2,3/4,1,3/4,1/2,1/4,zeros(1,ma_length)]'; 
end
if nargin < 11
    ma_p_coeffs_3yr = [1/4,1/2,3/4,ones(1,9),3/4,1/2,1/4,zeros(1,ma_length)]'; 
end
if nargin < 12
    ma_p_coeffs_5yr = [1/4,1/2,3/4,ones(1,17),3/4,1/2,1/4,zeros(1,ma_length)]'; 
end


T_1 = size(intensities_1yr,2);
T_3 = size(intensities_3yr,2);
T_5 = size(intensities_5yr,2);

if T_1 > 0 && (size(intensities_1yr,1) ~= 7+ma_length  || size(intensities_1yr,3) ~= 2)
    error('INTENSITIES_1YR must be a 7+MA_LENGTH x T_1 x 2 matrix.')
end    
if T_3 > 0 && (size(intensities_3yr,1) ~= 15+ma_length || size(intensities_3yr,3) ~= 2)
    error('INTENSITIES_3YR must be a 15+MA_LENGTH x T_3 x 2 matrix.')
end 
if T_5 > 0 && (size(intensities_5yr,1) ~= 23+ma_length || size(intensities_5yr,3) ~= 2)
    error('INTENSITIES_5YR must be a 23+MA_LENGTH x T_3 x 2 matrix.')
end 

% step 1: calculate means and volatilities
% Note: only state-dependent shocks have nonzero means (in logs)


if T_1 > 0
    fitted_means_1yr = (ma_p_coeffs_1yr'*(intensities_1yr(:,:,1)*mean_g +intensities_1yr(:,:,2)*mean_b))';
    
    fitted_stdevs_1yr = sqrt(((ma_p_coeffs_1yr.^2)'*(intensities_1yr(:,:,1)*mom2_g ...
                                              + intensities_1yr(:,:,2)*mom2_b ...
                                              + sigma_n^2))' + 2*sigma_e^2);
                                          
    fitted_3cmoms_1yr = ((ma_p_coeffs_1yr.^3)'*(intensities_1yr(:,:,1)*mom3_g ...
                                              + intensities_1yr(:,:,2)*mom3_b))';
                                          
    fitted_4cums_1yr = ((ma_p_coeffs_1yr.^4)'*(intensities_1yr(:,:,1)*mom4_g ...
                                              + intensities_1yr(:,:,2)*mom4_b))'...
                                              + sum(ma_p_coeffs_1yr.^4)*k4_n + k4_e;
                                          
    loc_shift_1yr = -fitted_means_1yr./fitted_stdevs_1yr;
else
    fitted_stdevs_1yr = [];
    fitted_3cmoms_1yr = [];
    fitted_4cums_1yr = [];
end    

if T_3 > 0
    fitted_means_3yr = (ma_p_coeffs_3yr'*(intensities_3yr(:,:,1)*mean_g +intensities_3yr(:,:,2)*mean_b))';
    
    fitted_stdevs_3yr = sqrt(((ma_p_coeffs_3yr.^2)'*(intensities_3yr(:,:,1)*mom2_g ...
                                              + intensities_3yr(:,:,2)*mom2_b ...
                                              + sigma_n^2))' + 2*sigma_e^2);
                                          
    fitted_3cmoms_3yr = ((ma_p_coeffs_3yr.^3)'*(intensities_3yr(:,:,1)*mom3_g ...
                                              + intensities_3yr(:,:,2)*mom3_b))';
   
    fitted_4cums_3yr = ((ma_p_coeffs_3yr.^4)'*(intensities_3yr(:,:,1)*mom4_g ...
                                              + intensities_3yr(:,:,2)*mom4_b))'...
                                              + sum(ma_p_coeffs_3yr.^4)*k4_n + k4_e;
                                          
    loc_shift_3yr = -fitted_means_3yr./fitted_stdevs_3yr;
else
    fitted_stdevs_3yr = [];
    fitted_3cmoms_3yr = [];
    fitted_4cums_3yr = [];
end 

if T_5 > 0
    fitted_means_5yr = (ma_p_coeffs_5yr'*(intensities_5yr(:,:,1)*mu_g +intensities_5yr(:,:,2)*mu_b))';
    
    fitted_stdevs_5yr = sqrt(((ma_p_coeffs_5yr.^2)'*(intensities_5yr(:,:,1)*mom2_g ...
                                              + intensities_5yr(:,:,2)*mom2_b ...
                                              + sigma_n^2))' + 2*sigma_e^2);
                                          
    fitted_3cmoms_5yr = ((ma_p_coeffs_5yr.^3)'*(intensities_5yr(:,:,1)*mom3_g ...
                                              + intensities_5yr(:,:,2)*mom3_b))';
                                          
    fitted_4cums_5yr = ((ma_p_coeffs_5yr.^4)'*(intensities_5yr(:,:,1)*mom4_g ...
                                              + intensities_5yr(:,:,2)*mom4_b))'...
                                              + sum(ma_p_coeffs_5yr.^4)*k4_n + k4_e;
                                          
    loc_shift_5yr = -fitted_means_5yr./fitted_stdevs_5yr;
else
    fitted_stdevs_5yr = [];
    fitted_3cmoms_5yr = [];
    fitted_4cums_5yr = [];
end 

if nargout > 3
   fitted_stdevs = {fitted_stdevs_1yr,fitted_stdevs_3yr,fitted_stdevs_5yr}; 
end   
if nargout > 4
   fitted_3cmoms = {fitted_3cmoms_1yr,fitted_3cmoms_3yr,fitted_3cmoms_5yr}; 
end     
if nargout > 5
   fitted_4cums = {fitted_4cums_1yr,fitted_4cums_3yr,fitted_4cums_5yr}; 
end     


% This if statement avoids Fourier inversion if no quantiles/pdfs/cdfs are requested
if isempty(qind) && nargout < 7 
    fitted_quantiles_1yr = [];
    fitted_quantiles_3yr = [];
    fitted_quantiles_5yr = [];       
else
    % preliminaries for discretization here

    %characteristic function discretization
    %Note: Increase Max Omega when kurtosis is high
    %set frequency grid size for char func
    omega=linspace(0,omega_end,N)';
    DeltaOmega=omega(2)-omega(1) ;

    % Fractional Fourier Transform parameter is pinned down by max_x and omega_end
    alpha = omega_end/(pi*(N-1)^2)*max_x;
    dx=2*pi*alpha/DeltaOmega;
    xpoint=(dx*(N-1)/2);
    x=(-xpoint:dx:xpoint);

    % outer loop is over horizons (1, 3, and 5 years)
    for h = 1:3
        switch h
            case 1
                T = T_1;
                if T > 0
                    intensities_g = intensities_1yr(:,:,1);
                    intensities_b = intensities_1yr(:,:,2);
                    loc_shift = loc_shift_1yr;
                    sigma_t = fitted_stdevs_1yr;
                    ma_coeffs = ma_p_coeffs_1yr;
                end
            case 2          
                T = T_3;
                if T > 0
                    intensities_g = intensities_3yr(:,:,1);
                    intensities_b = intensities_3yr(:,:,2);
                    loc_shift = loc_shift_3yr;
                    sigma_t = fitted_stdevs_3yr;
                    ma_coeffs = ma_p_coeffs_3yr;   
                end
            case 3              
                T = T_5;
                if T > 0
                    intensities_g = intensities_5yr(:,:,1);
                    intensities_b = intensities_5yr(:,:,2);
                    loc_shift = loc_shift_5yr;
                    sigma_t = fitted_stdevs_5yr;
                    ma_coeffs = ma_p_coeffs_5yr;   
                end
        end    

        % step 2: evaluate characteristic function on a grid from [0,omega_end]
        if T > 0 && nargout > h-1
            omega_tilde = kron(omega,1./sigma_t');
            % only need to calculate omega_tilde2 if there are normal shocks
            if gam_perm == 0 || gam_trans == 0 || gam_g == 0 || gam_b == 0
                omega_tilde2 = omega_tilde.^2;
            end

            % state-independent terms first
            log_cfs = zeros(N,T);
            for t = 1:T
                if gam_perm
                    if gam_trans                   
                    log_cfs(:,t) = 1i*omega*loc_shift(t)- nu_e*(log(1-1i*gsca_e*omega_tilde(:,t)) + ...
                                                                log(1+1i*gsca_e*omega_tilde(:,t)));
                    else    
                    log_cfs(:,t) = 1i*omega*loc_shift(t)- (sigma_e^2).*omega_tilde2(:,t);
                    end
                else
                    if gam_trans
                    log_cfs(:,t) = 1i*omega*loc_shift(t)- (1/2*sum(ma_coeffs.^2)*sigma_n^2).*omega_tilde2(:,t) ...
                                 - nu_e*(log(1-1i*gsca_e*omega_tilde(:,t)) + log(1+1i*gsca_e*omega_tilde(:,t)));
                    else
                    log_cfs(:,t) = 1i*omega*loc_shift(t)- (sigma_e^2+1/2*sum(ma_coeffs.^2)*sigma_n^2).*omega_tilde2(:,t);
                    end    
                end    
            end    

            % finally, adding jump components
            for j = 1:length(ma_coeffs)
                phi_j = ma_coeffs(j);

                for t = 1:T
      
                    % characteristic function evaluations depend on whether
                    % state-independent + state dependent shocks are gamma
                    if gam_g == 1 && gam_b == 1
                        
                         if gam_perm   
                         log_cfs(:,t) = log_cfs(:,t) + intensities_g(j,t)*...
                                (exp(1i*gloc_g*phi_j*omega_tilde(:,t)-nu_g*  log(1-1i*phi_j*gsca_g*omega_tilde(:,t))) -1) ...
                                + intensities_b(j,t)*...
                                (exp(1i*gloc_b*phi_j*omega_tilde(:,t)-nu_b*  log(1-1i*phi_j*gsca_b*omega_tilde(:,t))) -1) ...     
                                -nu_n*(log(1-1i*phi_j*gsca_n*omega_tilde(:,t))+log(1+1i*phi_j*gsca_n*omega_tilde(:,t)));
                         else
                         log_cfs(:,t) = log_cfs(:,t) + intensities_g(j,t)*...
                                (exp(1i*gloc_g*phi_j*omega_tilde(:,t)-nu_g*  log(1-1i*phi_j*gsca_g*omega_tilde(:,t))) -1) ...
                                + intensities_b(j,t)*...
                                (exp(1i*gloc_b*phi_j*omega_tilde(:,t)-nu_b*  log(1-1i*phi_j*gsca_b*omega_tilde(:,t))) -1);
                         end   
                          
                    elseif gam_g == 1 && gam_b == 0
                        
                         if gam_perm   
                         log_cfs(:,t) = log_cfs(:,t) + intensities_g(j,t)*...
                                (exp(1i*gloc_g*phi_j*omega_tilde(:,t)-nu_g*  log(1-1i*phi_j*gsca_g*omega_tilde(:,t))) -1) ...
                                + intensities_b(j,t)*...
                                (exp(1i*mu_b*phi_j*omega_tilde(:,t)-1/2*phi_j^2*sigma_b^2.*omega_tilde2(:,t)) -1) ...     
                                -nu_n*(log(1-1i*phi_j*gsca_n*omega_tilde(:,t))+log(1+1i*phi_j*gsca_n*omega_tilde(:,t)));
                         else
                         log_cfs(:,t) = log_cfs(:,t) + intensities_g(j,t)*...
                                (exp(1i*gloc_g*phi_j*omega_tilde(:,t)-nu_g*  log(1-1i*phi_j*gsca_g*omega_tilde(:,t))) -1) ...
                                + intensities_b(j,t)*...
                                (exp(1i*mu_b*phi_j*omega_tilde(:,t)-1/2*phi_j^2*sigma_b^2.*omega_tilde2(:,t)) -1);
                         end     
                          
                    elseif gam_g == 0 && gam_b == 1
                        
                         if gam_perm   
                         log_cfs(:,t) = log_cfs(:,t) + intensities_g(j,t)*...
                                (exp(1i*mu_g*phi_j*omega_tilde(:,t)-1/2*phi_j^2*sigma_g^2.*omega_tilde2(:,t)) -1) ...     
                                + intensities_b(j,t)*...
                                (exp(1i*gloc_b*phi_j*omega_tilde(:,t)-nu_b*  log(1-1i*phi_j*gsca_b*omega_tilde(:,t))) -1) ...     
                                -nu_n*(log(1-1i*phi_j*gsca_n*omega_tilde(:,t))+log(1+1i*phi_j*gsca_n*omega_tilde(:,t)));
                         else
                         log_cfs(:,t) = log_cfs(:,t) + intensities_g(j,t)*...
                                (exp(1i*mu_g*phi_j*omega_tilde(:,t)-1/2*phi_j^2*sigma_g^2.*omega_tilde2(:,t)) -1) ...
                                + intensities_b(j,t)*...
                                (exp(1i*gloc_b*phi_j*omega_tilde(:,t)-nu_b*  log(1-1i*phi_j*gsca_b*omega_tilde(:,t))) -1);
                          end  

                    elseif gam_g == 0 && gam_b == 0
                        
                         if gam_perm   
                         log_cfs(:,t) = log_cfs(:,t) + intensities_g(j,t)*...
                                (exp(1i*mu_g*phi_j*omega_tilde(:,t)-1/2*phi_j^2*sigma_g^2.*omega_tilde2(:,t)) -1) ...     
                                + intensities_b(j,t)*...
                                (exp(1i*mu_b*phi_j*omega_tilde(:,t)-1/2*phi_j^2*sigma_b^2.*omega_tilde2(:,t)) -1) ...     
                                -nu_n*(log(1-1i*phi_j*gsca_n*omega_tilde(:,t))+log(1+1i*phi_j*gsca_n*omega_tilde(:,t)));
                         else
                         log_cfs(:,t) = log_cfs(:,t) + intensities_g(j,t)*...
                                (exp(1i*mu_g*phi_j*omega_tilde(:,t)-1/2*phi_j^2*sigma_g^2.*omega_tilde2(:,t)) -1) ...
                                + intensities_b(j,t)*...
                                (exp(1i*mu_b*phi_j*omega_tilde(:,t)-1/2*phi_j^2*sigma_b^2.*omega_tilde2(:,t)) -1);
                         end  
                          
                    end    
                          
                end    
            end    

            % prepare integrand for FRFT
            FFT_inputs = exp(-1i*x(1)*repmat(omega,1,T)+log_cfs)*DeltaOmega;
            % divide first and last points by 2 (trapezoid rule)
            FFT_inputs(1,:) = FFT_inputs(1,:)/2;
            FFT_inputs(end,:) = FFT_inputs(end,:)/2;
            est_quantiles = zeros(T,length(qind));

        % steps 3-5: loop calculates FRFT PDF and CDF, then stores quantiles
            if nargout > 6
                PDFs = zeros(N,T);
                CDFs = zeros(N,T);
            end
            
            for t = 1:T
                % step 3: run FRFT to get PDF
                tmp = FFT_inputs(:,t);
                PDF=(1/pi)*real(frfft(tmp, alpha));
                PDF = max(PDF,0);


                % step 4: integrate PDF to get CDF (using Simpson's rule)
                % even points (x_2,x_4,...,x_T) first
                CDFa = zeros(N/2,1); 
                CDFa(1) = dx/3*(4*PDF(1)+PDF(2));
                CDFa(2:end) = dx/3*(PDF(2:2:end-2)+4*PDF(3:2:end-1)+PDF(4:2:end));
                CDFa = cumsum(CDFa);

                % odd points (x_1,x_3,...,x_{T-1}) second
                CDFb = zeros(N/2,1);
                CDFb(end) = dx/3*(4*PDF(end)+PDF(end-1));
                CDFb(1:end-1) = dx/3*(PDF(1:2:end-3)+4*PDF(2:2:end-2)+PDF(3:2:end-1));
                CDFb = cumsum(CDFb);

                % combine even and odd points together here
                CDF = zeros(N,1);
                CDF(2:2:end) = CDFa;
                CDF(3:2:end-1) = CDFb(1:end-1);
                % re-distributing residual probability mass equally across both
                % tails
                CDF = CDF +(1-min(CDF(end),1))/2;


                % step 5: solve for quantiles
                qtmp = zeros(1,length(qind));

                for j = 1:length(qind)

                   indtmp = sum(CDF < qind(j));
                   if indtmp == 0
                       indtmp = 1;
                   end
                   if indtmp == length(CDF)
                       indtmp = indtmp-1;
                   end

                    %quadratic interpolation of quantile function
                    a = x(indtmp); %x_k = q(u_k)
                    b = 1/PDF(indtmp);%1/f(x_k) = q'(u_k)
                    c = x(indtmp+1);%x_{k+2} = q(u_{k+2})
                    udiff = (CDF(indtmp+1)-CDF(indtmp));
                    c0 = a;
                    c1 = b;
                    c2 = (c-c0-c1*udiff)/udiff^2;       

                    % evaluate polynomial, then multiply back through by std dev
                    ustar = qind(j)-CDF(indtmp);
                    qtmp(j) = sigma_t(t)*(c0 + c1*ustar + c2*ustar^2);  

                end    
                est_quantiles(t,:) = qtmp;   
                PDFs(:,t) = PDF; % note that PDF is standardized
                CDFs(:,t) = CDF;

            end   
        else
            est_quantiles = [];
            CDFs = [];
            PDFs = [];
    %       FFT_inputs = [];
        end

        if nargout > 6
            all_CDFs{1,h} = CDFs;
            all_PDFs{1,h} = PDFs;
    %       all_FFT_inputs{1,h} = FFT_inputs;
        end

        % saving outputs
        switch h
            case 1
                fitted_quantiles_1yr = est_quantiles;
            case 2          
                fitted_quantiles_3yr = est_quantiles;
            case 3       
                fitted_quantiles_5yr = est_quantiles;     
        end    



    end    

end