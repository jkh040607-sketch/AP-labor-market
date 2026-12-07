function target_moments = get_target_moments_v1(fitted_quantiles_1yr,fitted_quantiles_3yr,...
                           fitted_quantiles_5yr,fitted_stdevs,fitted_3cmoms,fitted_4cums,...
                           bus_cycle_ind_1yr,bus_cycle_ind_5yr)
                                          

fitted_stdev_5yr = fitted_stdevs{3};
fitted_stdev_1yr = fitted_stdevs{1};
fitted_skew_5yr = fitted_3cmoms{3}./(fitted_stdevs{3}.^3);
fitted_kurt_5yr = fitted_4cums{3}./(fitted_stdevs{3}.^4);
fitted_kurt_1yr = fitted_4cums{1}./(fitted_stdevs{1}.^4);

fitted_recession_quantiles = mean(fitted_quantiles_5yr(bus_cycle_ind_5yr(:,1),:));
fitted_expansion_quantiles = mean(fitted_quantiles_5yr(bus_cycle_ind_5yr(:,2),:));

target_moments = zeros(19,1);

% standard deviations (x 100)
% 5 yr - E
target_moments(1) = mean(fitted_stdev_5yr(bus_cycle_ind_5yr(:,2),:))*100;
% 5 yr - R
target_moments(2) = mean(fitted_stdev_5yr(bus_cycle_ind_5yr(:,1),:))*100;
% 1 yr - E
target_moments(3) = mean(fitted_stdev_1yr(bus_cycle_ind_1yr(:,2),:))*100;
% 1 yr - R
target_moments(4) = mean(fitted_stdev_1yr(bus_cycle_ind_1yr(:,1),:))*100;

% 5 year skewness in expansions and recessions (x 100)
target_moments(5) = mean(fitted_skew_5yr(bus_cycle_ind_5yr(:,2),:))*100;
target_moments(6) = mean(fitted_skew_5yr(bus_cycle_ind_5yr(:,1),:))*100 - target_moments(5);

% excess kurtosis - 5 and 1 year
target_moments(7) = mean(fitted_kurt_5yr);
target_moments(8) = mean(fitted_kurt_1yr);

% 50-10 spread in expansions and recessions (x 100)
target_moments(9) = (fitted_expansion_quantiles(3)-fitted_expansion_quantiles(1))*100;
target_moments(10)= (fitted_recession_quantiles(3)-fitted_recession_quantiles(1))*100;

% 90-50 spread in expansions and recessions (x 100)
target_moments(11) = (fitted_expansion_quantiles(5)-fitted_expansion_quantiles(3))*100;
target_moments(12) = (fitted_recession_quantiles(5)-fitted_recession_quantiles(3))*100;

% calculating distance between model-implied average quantiles vs.
% differences in expansions vs. recessions

target_moments(13)= ((fitted_recession_quantiles(3)-fitted_recession_quantiles(2))...
                  -  (fitted_expansion_quantiles(3)-fitted_expansion_quantiles(2)) )*100;%D5025

target_moments(14)= ((fitted_recession_quantiles(4)-fitted_recession_quantiles(3))...
                  -  (fitted_expansion_quantiles(4)-fitted_expansion_quantiles(3)) )*100;%D7550

target_moments(15)= ((fitted_recession_quantiles(6)-fitted_recession_quantiles(3))...
                  -  (fitted_expansion_quantiles(6)-fitted_expansion_quantiles(3)) )*100;%D9550   

target_moments(16)= ((fitted_recession_quantiles(7)-fitted_recession_quantiles(3))...
                  -  (fitted_expansion_quantiles(7)-fitted_expansion_quantiles(3)) )*100;%D9950 

% these conditions are technically redundant, but we also penalize deviations from differences
% in 50-10 and 90-50 spreads in recessions versus expansions. This has the
% effect of penalizing "correlated errors" in levels 

target_moments(17)= ((fitted_recession_quantiles(3)-fitted_recession_quantiles(1))...
                  -  (fitted_expansion_quantiles(3)-fitted_expansion_quantiles(1)) )*100;%D5010 
              
target_moments(18)= ((fitted_recession_quantiles(5)-fitted_recession_quantiles(3))...
                  -  (fitted_expansion_quantiles(5)-fitted_expansion_quantiles(3)) )*100;%D9050
              

%Adding S9010E - 1yr
fitted_expansion_quantiles_1yr = mean(fitted_quantiles_1yr(bus_cycle_ind_1yr(:,2),:));
              
target_moments(19)= (fitted_expansion_quantiles_1yr(5)-fitted_expansion_quantiles_1yr(1))*100;
         