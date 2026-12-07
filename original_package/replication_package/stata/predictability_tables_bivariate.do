
*cd "./Data"
set more off

global intpath "../Intermediates"

global outpath "../Results"


foreach tar_var in log_mktmrf log_smb log_dmf {

	
	** load in prepared factors data from predictability_tables.do
	use "$intpath/all_factors_prep.dta", clear
 

	** main change here:
	gen target_var = `tar_var'

	* choose horizon for forecast combinations (doesn't matter too much)
	tssmooth ma fc_dep = target_var, window(0 0 12)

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


	save "$intpath/pre_predictability_prep2_`tar_var'.dta", replace
	
}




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




foreach tar_var in log_mktmrf log_dmf log_smb {

	use "$intpath/pre_predictability_prep2_`tar_var'.dta", clear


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



	eststo clear

	eststo m1: quietly newey target_var l(1/2).target_var, lag(1)

	eststo m2: quietly newey target_var l(1/2).pred1, lag(1)

	estadd r2_mat: *

	eststo stacked: appendmodels_r2 m1 m2


	esttab m1 m2 stacked, cells(b(star fmt(2)) t(par fmt(2)) ) label ///
		stats(N, label(N) fmt(0)) drop(_cons) ///
		star(* 0.10 ** 0.05 *** 0.01) compress  ///
		title(Post 1967 Sample Estimates)


	** nominal returns first

	local ct = $npred+1
	foreach k of numlist 2/`ct' {
		local modelnum = `k' - 3

		gen claims_v`k' = pred1
		loc label_tmp: var l pred`k'
		label var claims_v`k' "`modelnum' & Claims"
		label var pred`k' "& `label_tmp' "
	}



	gen ret = 1200*target_var
	gen depvar = ret

	eststo clear

	local all_cols
	foreach portret of varlist target_var	{
		
		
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
			foreach k of numlist 4/`ct' {
				eststo m`k': quietly newey depvar claims_v`k' pred`k' if in_sample == 1, lag(`nlag')
				local mod_list = "`mod_list'" + " m`k'"
			}
			estadd r2_mat: `mod_list'
			eststo `portret'_`h': appendmodels_r2 `mod_list'
			
			local all_cols = "`all_cols'" + " `portret'_`h'"
		}
		
	}

	
	if "`tar_var'" == "log_mktmrf" {
		local panel "A"
	}
	else if "`tar_var'" == "log_dmf" {
		local panel "B"
	}
	else if "`tar_var'" == "log_smb" {
		local panel "C"
	}


	esttab `all_cols' using "$outpath/tableA10panel`panel'.tex", replace cells(t(star fmt(2)) r2x100_mat(par([ ]) fmt(1)) ) label ///
		stats(N, label(N) fmt(0)) drop(_cons) ///
		star(* 0.10 ** 0.05 *** 0.01) compress  ///
		title(Post 1967 Sample Estimates)

	esttab `all_cols', cells(t(star fmt(2)) r2x100_mat(par([ ]) fmt(1)) ) label ///
		stats(N, label(N) fmt(0)) drop(_cons) ///
		star(* 0.10 ** 0.05 *** 0.01) compress  ///
		title(Post 1967 Sample Estimates)

}

