
*cd "./Data"
set more off

global intpath "../Intermediates"

global outpath "../Results"

** read in Goyal and Welch predictors

import excel using GW_predictors.xlsx, sheet("GW_predictors") firstrow clear

gen gw_dp = dp
gen gw_dy = dy
gen gw_ep = ep
gen gw_svar = svar
gen gw_bm = bm
gen gw_tms = tms
gen gw_dfy = dfy
gen gw_tbl = tbl
gen gw_lty = lty
gen gw_ltr = ltr
gen gw_ntis = ntis
gen gw_infl = infl
gen gw_dfr = dfr

gen yy = floor(yyyymm/100)
gen mm = yyyymm-yy*100
gen moidx = yy*12 + mm

tsset moidx

tssmooth ma tbl_ma12 = tbl, window(12 0 0)
gen gw_tbl_dt = tbl - tbl_ma12

tssmooth ma lty_ma12 = lty, window(12 0 0)
gen gw_lty_dt = lty - lty_ma12

tssmooth ma infl_ma12 = infl, window(12 0 0)
gen gw_infl_dt = infl - infl_ma12

gen gw_tms_dt = gw_lty_dt - gw_tbl_dt


keep gw_* moidx
sort moidx

save "$intpath/gw_predictors.dta", replace

** =====================================
** Adding in DMF
** =====================================

import delimited BLS_DMF_factor.csv, clear
gen date = mdy(month,1,year)

format date %tdCCYY.NN
sort date

save "$intpath/DMF_data.dta", replace

** =====================================


** pull in additional monthly variables
import excel using factors_claims_monthly.xlsx, sheet(factors) firstrow clear

gen date = mdy(month,1,year)

format date %tdCCYY.NN
sort date

merge 1:1 date using "$intpath/DMF_data.dta"
drop _merge



gen moidx = year*12 + month
sort moidx
tsset moidx

drop if moidx == .
merge 1:1 moidx using "$intpath/gw_predictors.dta"
drop _merge


gen in_sample = 0
replace in_sample = 1 if year >= 1967 & year <= 2012


** calculate an equal-weighted equity premium forecast

gen log_mktmrf = ln(1+mktmrf/100)
gen log_hml = ln(1+hml/100)
gen log_smb = ln(1+smb/100)
*gen log_umd = ln(1+umd/100)
gen log_dmf = ln(1+dmf_pca_ew)

gen log_real_mktmrf = log_mktmrf - ln(pce_deflator) + ln(l.pce_deflator)


save "$intpath/all_factors_prep.dta", replace


* choose horizon for forecast combinations (doesn't matter too much)
tssmooth ma fc_dep = log_mktmrf, window(0 0 12)

global preds gw_dy gw_ep gw_bm gw_svar gw_tbl gw_tms gw_dfy gw_lty gw_ntis gw_infl gw_dfr gw_ltr


gen yhat_ew_v2 = 0
foreach gwvar of varlist $preds {
	quietly reg fc_dep `gwvar' if year >= 1928
	quietly predict predval 
	quietly replace yhat_ew_v2 = yhat_ew_v2 + 1/13*predval
	drop predval
}


gen yhat_ew_v3 = 0
foreach gwvar of varlist $preds {
	quietly reg fc_dep `gwvar' if in_sample == 1
	quietly predict predval 
	quietly replace yhat_ew_v3 = yhat_ew_v3 + 1/13*predval
	drop predval
}



label var yhat_ew_v2 "EW EP Forecast (Full)"
label var yhat_ew_v3 "EW EP Forecast (Post 1967)"

gen log_initial_claims_ratio = ln(initial_claims_ratio)

twoway (line initial_claims_ratio date if initial_claims_ratio ~= ., yaxis(2)) (line yhat_ew_v2 date if initial_claims_ratio ~= .) 

corr yhat_ew_v2 yhat_ew_v3 initial_claims_ratio $preds 


preserve
	keep month year yhat_ew_v2 yhat_ew_v3 gw_dy initial_claims_ratio	
		
	gen yr = year
	drop year
	
	outsheet using "$intpath/forecast_combo_graph_data.csv", replace
	
restore


save "$intpath/pre_predictability_prep.dta", replace







capt prog drop appendmodels_r2

program appendmodels_r2, eclass
     // using first equation of model
    version 8
     syntax namelist
     tempname b V r2_mat tmp tmp2
     foreach name of local namelist {
         qui est restore `name'
         mat `tmp' = e(b)
         mat `tmp2' = e(r2_mat)

         local eq1: coleq `tmp'
         gettoken eq1 : eq1
         mat `tmp' = `tmp'[1,"`eq1':"]
         mat `tmp2' = `tmp2'[1,"`eq1':"]
         local cons = colnumb(`tmp',"_cons")
         if `cons'<. & `cons'>1 {
             mat `tmp' = `tmp'[1,1..`cons'-1]
             mat `tmp2' = `tmp2'[1,1..`cons'-1]
         }
         mat `b' = nullmat(`b') , `tmp'
         mat `r2_mat' = nullmat(`r2_mat') , `tmp2'         
         mat `tmp' = e(V)
         mat `tmp' = `tmp'["`eq1':","`eq1':"]
         if `cons'<. & `cons'>1 {
             mat `tmp' = `tmp'[1..`cons'-1,1..`cons'-1]
         }
         capt confirm matrix `V'
         if _rc {
             mat `V' = `tmp'
         }
         else {
             mat `V' = ///
             ( `V' , J(rowsof(`V'),colsof(`tmp'),0) ) \ ///
             ( J(rowsof(`tmp'),colsof(`V'),0) , `tmp' )
         }
     }
     local names: colfullnames `b'
     mat coln `V' = `names'
     mat rown `V' = `names'
     eret post `b' `V' 
     mat `r2_mat' = `r2_mat'*100

     ereturn matrix r2x100_mat = `r2_mat'
     eret local cmd "whatever"
 end


 
 capture program drop estadd_r2_mat
program estadd_r2_mat, eclass
	predict yhat if e(sample)
	gen tmpy = `e(depvar)'
	gen res2 = (tmpy - yhat)^2
	egen sd_y = sd(tmpy) if e(sample)
	replace res2 = res2 / (sd_y^2)
	quietly su res2 if e(sample)
	tempname tmpmat
	matrix `tmpmat' = e(b)*0
	
	foreach k of numlist 1/`e(rank)' {
		matrix `tmpmat'[1,`k'] = 1-r(mean)
	}
	
    ereturn matrix r2_mat = `tmpmat'
    drop tmpy yhat res2 sd_y
end



use "$intpath/pre_predictability_prep.dta", clear


gen yhat_combo_post28 = yhat_ew_v2
gen yhat_combo_post67 = yhat_ew_v3

local j=0
local k
foreach pred of varlist initial_claims_ratio yhat_combo_post28 yhat_combo_post67 $preds {
	local j = `j' + 1
	local k = "`k'" + " str`j'"
	global npred = `j' - 1

	quietly egen pred`j' = sd(`pred') if in_sample == 1
	quietly egen mean`j' = mean(`pred') if in_sample == 1
	quietly replace pred`j' = (`pred' - mean`j') / pred`j'
	quietly drop mean`j'
	label var pred`j' `pred'
	}
di "`npred'"

** nominal returns first

gen ret = 1200*log_mktmrf
gen depvar = ret

eststo clear

local all_cols
foreach portret of varlist log_mktmrf log_dmf log_smb	{
	
	
	drop ret
	quietly gen ret = 1200*(`portret' )
	
	
	eststo sp_`depvar': quietly newey ret if in_sample == 1, lag(1)
	
	local all_cols = "`all_cols'" + " sp_`depvar'"
		
	foreach h of numlist 3 12 24	{
	
		local nlag = `h' - 1
		
		drop depvar
		quietly tssmooth ma depvar = ret, window(0 0 `h')
		
		local mod_list
		local ct = $npred+1
		foreach k of numlist 1/`ct' {
			eststo m`k': quietly newey depvar pred`k' if in_sample == 1, lag(`nlag')
			local mod_list = "`mod_list'" + " m`k'"
		}
		estadd r2_mat: `mod_list'
		eststo `portret'_`h': appendmodels_r2 `mod_list'
		
		local all_cols = "`all_cols'" + " `portret'_`h'"
	}
	
}

esttab `all_cols', cells(r2x100_mat(star fmt(2)) t(par fmt(2)) ) label ///
	stats(N, label(N) fmt(0)) drop(_cons) ///
	star(* 0.10 ** 0.05 *** 0.01) compress  ///
	title(Post 1967 Sample Estimates)

esttab `all_cols' using "$outpath/table5.tex", replace cells(r2x100_mat(star fmt(2)) t(par fmt(2)) ) label ///
	stats(N, label(N) fmt(0)) drop(_cons) ///
	star(* 0.10 ** 0.05 *** 0.01) compress  ///
	title(Post 1967 Sample Estimates)


drop ret depvar
eststo clear


** next, I orthogonalize the predictors with respect to initial claims

local j=1
gen opred1 = 0
label var opred1 yhat_combo_orth

foreach pred of varlist yhat_combo_post28 yhat_combo_post67 $preds {
	local j = `j' + 1

	quietly reg pred`j' initial_claims_ratio if in_sample == 1
	predict opred`j', r
	
	quietly reg fc_dep opred`j'
	predict predret
	replace opred1 = opred1 + 1/$npred*predret
	drop predret
	
	
	label var opred`j' `pred'
}

egen sd_tmp = sd(opred1)
egen mean_tmp = mean(opred1)
replace opred1 = (opred1 - mean_tmp) / sd_tmp
drop sd_tmp
drop mean_tmp	
	

gen ret = 1200*log_mktmrf
gen depvar = ret

eststo clear

local all_cols
foreach portret of varlist log_mktmrf log_dmf log_smb	{
	
	
	drop ret
	quietly gen ret = 1200*(`portret' )
	
	
	eststo sp_`depvar': quietly newey ret if in_sample == 1, lag(1)
	
	local all_cols = "`all_cols'" + " sp_`depvar'"
		
	foreach h of numlist 3 12 24	{
	
		local nlag = `h' - 1
		
		drop depvar
		quietly tssmooth ma depvar = ret, window(0 0 `h')
		
		local mod_list
		local ct = $npred+1
		foreach k of numlist 1/`ct' {
			eststo m`k': quietly newey depvar opred`k' if in_sample == 1, lag(`nlag')
			local mod_list = "`mod_list'" + " m`k'"
		}
		estadd r2_mat: `mod_list'
		eststo `portret'_`h': appendmodels_r2 `mod_list'
		
		local all_cols = "`all_cols'" + " `portret'_`h'"
	}
	
}

esttab `all_cols', cells(r2x100_mat(star fmt(2)) t(par fmt(2)) ) label ///
	stats(N, label(N) fmt(0)) drop(_cons) ///
	star(* 0.10 ** 0.05 *** 0.01) compress  ///
	title(Post 1967 Sample Estimates using Orthogonalized Predictors)


drop ret depvar
eststo clear





twoway (line opred3 date if initial_claims_ratio ~= ., yaxis(2)) (line opred1 date if initial_claims_ratio ~= .) 


gen fut_emp_cuts = -fut_emp_gth

corr fut_emp_cuts pred1 opred* gw_infl


twoway (line fut_emp_cuts date if initial_claims_ratio ~= ., yaxis(2)) (line opred3 date if initial_claims_ratio ~= .) 
twoway (line fut_emp_cuts date if initial_claims_ratio ~= ., yaxis(2)) (line opred1 date if initial_claims_ratio ~= .) 


* saving fitted value from combination forecasts
reg fc_dep pred1 opred1, r
predict yhat_bivariate

twoway (line fut_emp_cuts date if initial_claims_ratio ~= ., yaxis(2)) (line pred1 opred1 date if initial_claims_ratio ~= .) 
twoway (line fut_emp_cuts date if initial_claims_ratio ~= ., yaxis(2)) (line yhat_bivariate date if initial_claims_ratio ~= .) 

save "$intpath/pre_predictability_prep3.dta", replace




use "$intpath/pre_predictability_prep3.dta", clear

** tabulating correlation matrix

eststo clear
eststo: estpost correlate pred1 fut_emp_cuts pred2-pred3 opred1 pred4-pred15, listwise quietly 
eststo: estpost correlate pred2 fut_emp_cuts pred3 opred1 pred4-pred15, listwise quietly
eststo: estpost correlate pred3 fut_emp_cuts opred1 pred4-pred15, listwise quietly


esttab, unstack noobs cells(b(star fmt(2))  ) label star(* 0.05) compress
                                                                 

esttab using "$outpath/tableA9.tex", replace unstack noobs cells(b(star fmt(2))  ) label star(* 0.05) compress
  

  
  * also relating to variance risk premium
use "$intpath/pre_predictability_prep3.dta", clear

keep if moidx ~= .
sort moidx
tsset moidx

preserve
	keep year month fut_emp_cuts initial_claims_ratio opred1
	outsheet using "$intpath/combo_graph_data.csv", comma replace
restore
