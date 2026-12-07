
set more off

cd "./Data"

* Generates Tables 5 and A9
do "../stata/predictability_tables.do"

* Generates Table A10
do "../stata/predictability_tables_bivariate.do"

* Generates Table A6
do "../stata/volatility_tests.do"

cd ..
