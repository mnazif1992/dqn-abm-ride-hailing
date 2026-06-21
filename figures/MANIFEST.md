# Chapter 4 — Figure Manifest

Generated from existing saved data (no retraining). Language=en, DPI=300. Each figure exported as PNG+PDF+SVG.

| filename | thesis_fig_no | caption_fa | data_source_used | key_values_shown | validation |
|---|---|---|---|---|---|
| fig_4_01_hourly_demand | 4-01 | شکل ۴ـ۱: نمودار توزیع ساعتی تقاضا با دو قله‌ی صبح و عصر | data/raw/rides_farvardin_1403.csv (hour_of_day) | AM peak 8h, PM peak 17h, total 104770 | PASS |
| fig_4_02_spatial_demand | 4-02 | شکل ۴ـ۲: نقشه‌ی توزیع جغرافیایی تقاضا در ۱۴ ناحیه | data/processed/table_4_2_zone_statistics.csv + data/calibration/zones.json | 14 zones, 104770 trips | PASS |
| fig_4_03_cancellation_gamma | 4-03 | شکل ۴ـ۳: توزیع زمانی لغو مسافر با برازش توزیع گاما | raw CSV waiting_time_min where trip_status=cancelled_by_passenger | Gamma k=0.9973, θ=8.0871, mean=8.07min (= thesis targets.json) | PASS |
| fig_4_04_calibration_pom | 4-04 | شکل ۴ـ۴: مقایسه‌ی پنج الگوی هدف با مقادیر دستیافت‌شده‌ی ABM ـ MAPE هر شاخص با رنگ معنادار | experiments/results/calibration_summary.json | CR 1.0% / Cancel 3.0% / no_driver 3.9% (good); WT 44.5% / DU 31.1% (gap) | PASS |
| fig_4_05_baselines_cr | 4-05 | شکل ۴ـ۵: مقایسه‌ی چهار الگوریتم خط‌مبنا روی شاخص CR ـ میله‌های خطا انحراف معیار را نشان می‌دهند | final_comparison_v2.csv (Greedy real); thesis tables (Random/H-Batch/H-Resolve) | H-Batch 0.458±0.020, Random 0.6086±0.0152, Greedy 0.6099±0.0161, H-Resolve 0.624±0.025 | FALLBACK |
| fig_4_06_qnet_training | 4-06 | شکل ۴ـ۶: دینامیک آموزش Q-network در ۳۰۰ اپیزود ـ ۴ پانل (پاداش، خطای بلمن، Q-value، ε) | experiments/logs/dqn_training.csv | ε 0.99->0.050, final Q=7.81 | PASS |
| fig_4_07_qnet_valcr | 4-07 | شکل ۴ـ۷: تکامل val_CR در طول آموزش Q-network ـ ستاره‌ی قرمز نقطه‌ی CR-best را نشان می‌دهد | experiments/logs/dqn_training.csv (val rows) | red star ep300 (CR-best sweep mean 0.6250) | PASS |
| fig_4_08_qnet_checkpoints_box | 4-08 | شکل ۴ـ۸: مقایسه‌ی نقاط کنترلی Q-network روی ۱۰ بذر آزمون با نمودار جعبه‌ای | experiments/results/dqn_checkpoint_sweep.csv | ep300 mean 0.6250 | PASS |
| fig_4_09_vnet_training | 4-09 | شکل ۴ـ۹: دینامیک آموزش V-network در ۳۰۰ اپیزود ـ ۴ پانل (پاداش، خطای TD، V(s)، train_CR) | experiments/logs/v_training.csv | final train_CR=0.6117, V(s) -0.17->-4.49 | PASS |
| fig_4_10_vnet_valcr | 4-10 | شکل ۴ـ۱۰: تکامل val_CR در طول آموزش V-network ـ ستاره‌ی قرمز نقطه‌ی CR-best (ep109) | experiments/logs/v_training.csv (val_CR col) | red star ep109 val_CR=0.6217 | PASS |
| fig_4_11_qv_learning_overlay | 4-11 | شکل ۴ـ۱۱: مقایسه‌ی روند یادگیری Q-net و V-net در یک شکل واحد ـ خط آبی Q-net و خط نارنجی V-net | dqn_training.csv + v_training.csv (val_CR) | Q (blue) vs V (orange) val_CR | PASS |
| fig_4_12_sixmethods_box | 4-12 | شکل ۴ـ۱۲: توزیع CR شش روش روی ۱۰ بذر آزمون ـ نمودار جعبه‌ای با علامت لوزی قرمز برای میانگین و خط نقطه‌چین برای هدف کالیبراسیون | final_comparison_v2.csv (Greedy/Q/V real); thesis CIs (H-Batch/Random/H-Resolve) | means H-Batch .458/Random .6086/Greedy .6099/H-Resolve .624/Q .6250/V .6259 | FALLBACK |
| fig_4_13_paired_comparison | 4-13 | شکل ۴ـ۱۳: مقایسه‌های زوجی روی ۱۰ بذر آزمون ـ خطوط مشکی نازک نقاط زوجی هر بذر را به هم وصل می‌کنند | final_comparison_v2.csv + statistical_tests_v2.txt | G->Q W=46 p=0.0322 r=0.58 (7/10); G->V W=48 p=0.0186 r=0.66 (8/10); Q->V W=26 p=0.9219 r=0.03 (n.s.) | PASS |

## Notes per figure

- **fig_4_01_hourly_demand** [PASS]: bimodal AM peak=8h, PM peak=17h; total=104770
- **fig_4_02_spatial_demand** [PASS]: 14 zones, total trips=104770
- **fig_4_03_cancellation_gamma** [PASS]: Gamma re-fit k=0.9973 θ=8.0871 (thesis k=0.9973 θ=8.0871) exact match; mean=8.07 median=5.58 on n=104708 passengers
- **fig_4_04_calibration_pom** [PASS]: all 5 MAPE match thesis (good: CR/Cancel/no_driver; gap: WT/DU)
- **fig_4_05_baselines_cr** [FALLBACK]: Greedy real=0.6099±0.0161 (matches 0.6099±0.0161); Random/H-Batch/H-Resolve from thesis tables (per-seed arrays not saved)
- **fig_4_06_qnet_training** [PASS]: ε 0.99->0.050, final Q=7.81
- **fig_4_07_qnet_valcr** [PASS]: red star=ep300 (CR-best by 10-seed sweep, mean 0.6250); training-log val_CR at ep300=0.6169 (note: log-val peaks earlier at ep140)
- **fig_4_08_qnet_checkpoints_box** [PASS]: ep300 mean=0.6250 (expected 0.6250); real per-seed boxplot
- **fig_4_09_vnet_training** [PASS]: final train_CR=0.6117, V(s) -0.17->-4.49
- **fig_4_10_vnet_valcr** [PASS]: red star=ep109 val_CR=0.6217 (is log-val max)
- **fig_4_11_qv_learning_overlay** [PASS]: both validation curves overlaid (Q blue / V orange)
- **fig_4_12_sixmethods_box** [FALLBACK]: real boxes Greedy/Q/V (means match thesis); H-Batch/Random/H-Resolve as 95% CI (per-seed arrays not saved)
- **fig_4_13_paired_comparison** [PASS]: Wilcoxon p & effect-size r computed from real per-seed data reproduce the thesis values exactly (G->Q p=0.0322 r=0.58; G->V p=0.0186 r=0.64; Q->V p=0.922 r=0.03). NB thesis narrative win-counts should be corrected: G->Q data=7/10 vs thesis-text 8/10; G->V data=8/10 vs thesis-text 9/10
