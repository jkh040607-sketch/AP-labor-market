
*cd "./Data"
set more off

global intpath "../Intermediates"

global outpath "../Results"


insheet using "$intpath/skew_indices_hd2.csv", comma clear
sort yy qq
save "$intpath/estimated_linindices3.dta", replace


** pull in equal-weighted risk premium forecasts
use "$intpath/pre_predictability_prep.dta", clear

keep if month == 3 | month == 6 | month == 9 | month == 12
keep yhat_ew_v2 yhat_ew_v3 year quarter


gen qtridx = year*4 + quarter

keep yhat_ew_v2 yhat_ew_v3 qtridx

drop if yhat_ew_v2 == . | qtridx == .
sort qtridx 

save "$intpath/qtrly_combo_rp_forecasts.dta", replace



** ===========================================================================================
** create monthly employment volatility data from GeoFRED data


import excel using Hamilton_Owyang_extended.xlsx, sheet(raw_data) firstrow clear

gen moidx = yy*12 + mm
sort moidx 


reshape long state_emp_, i(moidx yy mm) j(state) string
rename state_emp_ state_emp

encode state, generate(fips)

sort fips moidx
xtset fips moidx

gen state_emp_gth = 400*( (state_emp + l1.state_emp + l2.state_emp) / (l3.state_emp + l4.state_emp + l5.state_emp) - 1)

drop if ~(mm == 3 | mm == 6 | mm == 9 | mm == 12)

gen qq = mm / 3
gen timeidx = yy + qq/4 - 1/8
gen qtridx = yy*4 + qq

keep qtridx timeidx state state_emp_gth

rename state_emp_gth state_emp_gth_alt

drop if state == "Alaska" | state == "DistrictofColumbia"

sort state qtridx timeidx

save "$intpath/addl_qtrly_state_emp_data.dta", replace



* reading in Hamilton and Owyang data
set more off
import excel using Hamilton_Owyang_extended.xlsx, sheet(hamilton_owyang) firstrow clear

gen timeidx = yy + qq/4 - 1/8
gen qtridx = yy*4 + qq
sort qtridx timeidx

drop if qtridx == .

reshape long state_emp_gth_, i(qtridx timeidx yy qq initial_claims_ratio) j(state) string
rename state_emp_gth_ state_emp_gth


* merging in quarterly aggregates of monthly payroll employment growth rates
sort state qtridx timeidx
merge 1:1 state qtridx timeidx using "$intpath/addl_qtrly_state_emp_data.dta"
encode state, generate(fips)

* checking correlation between series
reg state_emp_gth state_emp_gth_alt 

* can either use 'calibrated' residuals or the raw series. Doesn't matter much, so we use raw series
predict state_emp_gth_alt2
replace state_emp_gth_alt2 = state_emp_gth_alt

* appending new data here
replace state_emp_gth = state_emp_gth_alt2 if state_emp_gth == .

sort fips qtridx
xtset fips qtridx

egen total_emp_gth = mean(state_emp_gth), by(qtridx)


by fips: reg state_emp_gth total_emp_gth 
predict resid_emp_gth, r

egen resid_vol = sd(resid_emp_gth), by(fips)
gen std_emp_gth = resid_emp_gth / resid_vol


* alternative specification (adding a lag of state emp growth)
by fips: reg state_emp_gth total_emp_gth l.state_emp_gth
predict resid_emp_gth_v2, r

egen resid_vol_v2 = sd(resid_emp_gth_v2), by(fips)
gen std_emp_gth_v2 = resid_emp_gth_v2 / resid_vol_v2

gen resid_emp_var_no_wgt = 1/50 * std_emp_gth^2

gen resid_emp_var_v2_no_wgt = 1/50 * std_emp_gth_v2^2



collapse (sum) resid_emp_var_no_wgt resid_emp_var_v2_no_wgt, by(qtridx timeidx yy qq initial_claims_ratio)

sort qtridx
tsset qtridx

replace resid_emp_var_no_wgt = . if resid_emp_var_no_wgt == 0

replace resid_emp_var_v2_no_wgt = . if resid_emp_var_v2_no_wgt == 0

gen resid_emp_vol_no_wgt = sqrt(resid_emp_var_no_wgt)
gen resid_emp_vol_v2_no_wgt = sqrt(resid_emp_var_v2_no_wgt)


tssmooth ma resid_emp_var_no_wgt_sm = resid_emp_var_no_wgt, window(2 1 2)
tssmooth ma resid_emp_var_v2_no_wgt_sm = resid_emp_var_v2_no_wgt, window(2 1 2)

gen resid_emp_vol_sm = sqrt(resid_emp_var_no_wgt_sm)
gen resid_emp_vol_v2_sm = sqrt(resid_emp_var_v2_no_wgt_sm)

sort qtridx

gen date = mdy(qq*3,1,yy)

format date %tdCCYY.NN
sort date

save "$intpath/quarterly_emp_vol_measures.dta", replace


keep yy qq initial_claims_ratio resid_emp_vol_sm resid_emp_vol_no_wgt
gen timeidx = yy + qq/4 -1/8

outsheet using "$intpath/emp_vol_graph_data_fullsample.csv", replace


** ===========================================================================================



gen qtridx = yy*4 + qq
drop if qtridx == .

merge 1:1 yy qq using "$intpath/estimated_linindices3.dta"
drop _merge

merge 1:1 qtridx using "$intpath/qtrly_combo_rp_forecasts.dta"
drop _merge

preserve
	keep yy qq combo_ind_* initial_claims_ratio resid_emp_vol_no_wgt
	outsheet using "$intpath/estimated_linindices_all.csv", comma replace
restore

sort qtridx


tsset qtridx


local mean1 l.combo_ind_2
local mean2 l(1/2).combo_ind_2
local mean3 l(1/4).combo_ind_2

local mean4 l.combo_ind_2 l.initial_claims_ratio
local mean5 l(1/2).combo_ind_2 l(1/2).initial_claims_ratio
local mean6 l(1/4).combo_ind_2 l(1/4).initial_claims_ratio



local mean1b l.initial_claims_ratio
local mean2b l(1/2).initial_claims_ratio
local mean3b l(1/4).initial_claims_ratio

local mean4b l.combo_ind_2 l.initial_claims_ratio
local mean5b l(1/2).combo_ind_2 l(1/2).initial_claims_ratio
local mean6b l(1/4).combo_ind_2 l(1/4).initial_claims_ratio


local i 1
di "`mean`i''"



* step 1: get residuals


gen in_sample = 0
replace in_sample = 1 if l4.initial_claims_ratio ~= . & combo_ind_2 ~= . & initial_claims_ratio ~= .


foreach i of numlist 1/6 {
	quietly reg combo_ind_2 `mean`i'' if in_sample == 1
	predict resid_`i' if in_sample == 1, r  
	egen std_resid_`i' = sd(resid_`i')
	replace std_resid_`i' =  resid_`i' / std_resid_`i' 
	
	
	local r2_`i' = trim("`: display %10.1f 100*e(r2)'")
	di "`r2_`i''"
	
	
	gen abs_resid_`i' = abs(std_resid_`i')
	gen sqr_resid_`i' = std_resid_`i'^2
	
	
	
	quietly reg initial_claims_ratio `mean`i'b' if in_sample == 1
	predict resid_`i'b if in_sample == 1, r  
	egen std_resid_`i'b = sd(resid_`i'b)
	replace std_resid_`i'b =  resid_`i'b / std_resid_`i'b 
	
	local r2_`i'b = trim("`: display %10.1f 100*e(r2)'")
	di "`r2_`i'b'"
	
	gen abs_resid_`i'b = abs(std_resid_`i'b)
	gen sqr_resid_`i'b = std_resid_`i'b^2

	
	
}

di "`r2_1'"
di "`r2_4'"


egen std_combo_ind_2 = sd(combo_ind_2)
replace std_combo_ind_2 =  combo_ind_2 / std_combo_ind_2




* step 2: run regressions 
egen std_claims = sd(initial_claims_ratio)
replace std_claims = initial_claims_ratio / std_claims
egen std_vol = sd(resid_emp_vol_no_wgt)
replace std_vol = resid_emp_vol_no_wgt / std_vol

egen std_rp = sd(yhat_ew_v2)
replace std_rp = yhat_ew_v2 / std_rp


gen claims2 = initial_claims_ratio^2
gen xs_vol2 = resid_emp_vol_no_wgt^2

egen std_claims2 = sd(claims2)
replace std_claims2 = claims2 / std_claims2
egen std_vol2 = sd(xs_vol2)
replace std_vol2 = xs_vol2 / std_vol2


** These macros are used to tabulate output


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


local lag_length 4

eststo clear
foreach i of numlist 1/6 {	
	
	if `i' == 1 {
		local xlabel = "AR(1)"
	}
	if `i' == 2 {
		local xlabel = "AR(2)"
	}
	if `i' == 3 {
		local xlabel = "AR(4)"
	}
	if `i' == 4 {
		local xlabel = "VAR(1)"
	}
	if `i' == 5 {
		local xlabel = "VAR(2)"
	}
	if `i' == 6 {
		local xlabel = "VAR(4)"
	}

	
	
	gen x`i' = std_vol
	gen x`i'b = std_vol
	
	eststo m1_`i': quietly newey abs_resid_`i' x`i' if sqr_resid_6 ~= ., lag(`lag_length')	
	estadd r2_mat: m1_`i'
	eststo m1_`i'b: quietly newey abs_resid_`i'b x`i'b if sqr_resid_6 ~= ., lag(`lag_length')	
	estadd r2_mat: m1_`i'b

	
	replace x`i' = l.std_claims
	replace x`i'b = l.std_claims
	eststo m2_`i': quietly newey abs_resid_`i' x`i' if sqr_resid_6 ~= ., lag(`lag_length')
	estadd r2_mat: m2_`i'
	eststo m2_`i'b: quietly newey abs_resid_`i'b x`i'b if sqr_resid_6 ~= ., lag(`lag_length')
	estadd r2_mat: m2_`i'b
	
	
	replace x`i' = l.std_combo_ind_2
	replace x`i'b = l.std_combo_ind_2
	eststo m3_`i': quietly newey abs_resid_`i' x`i' if sqr_resid_6 ~= ., lag(`lag_length')
	estadd r2_mat: m3_`i'
	eststo m3_`i'b: quietly newey abs_resid_`i'b x`i'b if sqr_resid_6 ~= ., lag(`lag_length')
	estadd r2_mat: m3_`i'b

	eststo sp_`i': quietly reg abs_resid_`i'  if sqr_resid_6 ~= . , r
	
	replace x`i' = std_vol2
	replace x`i'b = std_vol2
	eststo m4_`i': quietly newey sqr_resid_`i' x`i' if sqr_resid_6 ~= ., lag(`lag_length')	
	estadd r2_mat: m4_`i'
	eststo m4_`i'b: quietly newey sqr_resid_`i'b x`i'b if sqr_resid_6 ~= ., lag(`lag_length')	
	estadd r2_mat: m4_`i'b

	replace x`i' = l.std_claims /*std_claims2*/
	replace x`i'b = l.std_claims /*std_claims2*/
	eststo m5_`i': quietly newey sqr_resid_`i' x`i' if sqr_resid_6 ~= ., lag(`lag_length')
	estadd r2_mat: m5_`i'
	eststo m5_`i'b: quietly newey sqr_resid_`i'b x`i'b if sqr_resid_6 ~= ., lag(`lag_length')
	estadd r2_mat: m5_`i'b

	
	
	replace x`i' = l.std_combo_ind_2
	replace x`i'b = l.std_combo_ind_2
	eststo m6_`i': quietly newey sqr_resid_`i' x`i' if sqr_resid_6 ~= ., lag(`lag_length')
	estadd r2_mat: m6_`i'
	eststo m6_`i'b: quietly newey sqr_resid_`i'b x`i'b if sqr_resid_6 ~= ., lag(`lag_length')
	estadd r2_mat: m6_`i'b

	local all_rows = "`all_rows'" + " stacked_`i'"
	
	label var x`i' "Skewness & `xlabel' & `r2_`i''"
	label var x`i'b "Claims & `xlabel' & `r2_`i'b'"

	
}

foreach i of numlist 1/6 {
	eststo stacked_`i': appendmodels_r2 m`i'_1  m`i'_2  m`i'_3 m`i'_4 m`i'_5 m`i'_6  ///
										m`i'_1b  m`i'_2b  m`i'_3b m`i'_4b m`i'_5b m`i'_6b 
	eststo stacked_`i'b: appendmodels_r2 m`i'_1b  m`i'_2b  m`i'_3b m`i'_4b m`i'_5b m`i'_6b 
}




	esttab stacked_3 stacked_2 stacked_1 sp_1 stacked_6 stacked_5 stacked_3, cells(t(fmt(2)) r2x100_mat(par([ ]) fmt(1)) ) label ///
		stats(N r2, label(N R2) fmt(0 3))drop( _cons) 



	esttab stacked_2 stacked_3 stacked_1 sp_1 stacked_5 stacked_6 stacked_3 ///
			using "$outpath/tableA6.tex", replace cells(t(fmt(2)) r2x100_mat(par([ ]) fmt(1)) ) label ///
		stats(N r2, label(N R2) fmt(0 3))drop( _cons) 	

reg combo_ind_2 l(1/2).combo_ind_2 l(1/2).initial_claims_ratio, r
test l.initial_claims_ratio l2.initial_claims_ratio 
reg initial_claims_ratio l(1/2).combo_ind_2 l(1/2).initial_claims_ratio, r
test l.combo_ind_2 l2.combo_ind_2


