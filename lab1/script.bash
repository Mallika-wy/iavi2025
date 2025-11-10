python sweep_exposure_gain.py --vary exp --exposures 1000 2000 3000 4000 5000 6000 7000 8000 9000 10000 12000 15000 17000 20000 25000 30000 35000 40000 45000 50000 55000 60000 65000   --fixed-gain 8.0 --fixed-gamma 100 --frames-per-setting 3 --sleep 0.1
python sweep_exposure_gain.py --vary gain --gains 0.0 1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0 10.0 11.0 12.0 13.0 14.0 15.0 16.0 17.0 18.0 19.0 20.0 21.0 22.0 23.0 24.0 --fixed-exp 20000 --fixed-gamma 100 --frames-per-setting 3 --sleep 0.05
python sweep_exposure_gain.py --vary gamma --gammas 80 100 120 --fixed-exp 15000 --fixed-gain 1.5 --frames-per-setting 4 --sleep 0.2


python analysis_3.py result/bonus_exp --vary exp --outputdir result/bonus_exp_analysis --roi 1000 1000 1400 1400
python analysis_3.py result/bonus_gain --vary gain --outputdir result/bonus_gain_analysis --roi 1000 1000 1400 1400