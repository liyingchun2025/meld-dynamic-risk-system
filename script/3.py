# MELD 动态预警系统 打包为两个独立的 .py 文件
# 第一部分代码训练模型
# meld_dynamic_analysis.py
# -*- coding: utf-8 -*-
"""
MIMIC-IV: 3天内MELD动态变化分析（ΔMELD 与 Slope 预警价值）
输出：训练 GMM 模型 + scaler，用于临床预警系统
"""

import duckdb
import os
import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ================== 路径配置 ==================
db_path = r'd:\db\mimic4.duckdb'
output_dir = r"C:\Users\Lenovo\Desktop\passage1"
os.makedirs(output_dir, exist_ok=True)

# 输出文件路径
dynamic_csv = os.path.join(output_dir, "mimic_iv_meld_dynamic_features.csv")
fig3_path = os.path.join(output_dir, "fig3_meld_trajectories_sample.png")
fig4_path = os.path.join(output_dir, "fig4_delta_meld_vs_mortality.png")
table2_path = os.path.join(output_dir, "table2_dynamic_meld_summary.csv")
gmm_plot_path = os.path.join(output_dir, "gmm_trajectory_clusters.png")

# ================== 连接数据库 ==================
con = duckdb.connect(db_path)
print("✅ 开始连接 mimic4.duckdb —— 动态MELD分析")

# ================== SQL 查询：提取72h内所有完整MELD测量 ==================
query_dynamic = """
WITH 
first_icu_stays AS (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY hadm_id ORDER BY intime) AS rn
    FROM icustays
),
first_icu AS (
    SELECT subject_id, hadm_id, intime, outtime
    FROM first_icu_stays WHERE rn = 1
),
lab_items AS (
    SELECT itemid, label 
    FROM d_labitems 
    WHERE label IN ('Bilirubin, Total', 'INR(PT)', 'Creatinine')
),
labs AS (
    SELECT 
        le.subject_id,
        le.hadm_id,
        le.charttime::TIMESTAMP AS charttime,
        MAX(CASE WHEN li.label = 'Bilirubin, Total' THEN le.valuenum END) AS bilirubin,
        MAX(CASE WHEN li.label = 'INR(PT)' THEN le.valuenum END) AS inr,
        MAX(CASE WHEN li.label = 'Creatinine' THEN le.valuenum END) AS creatinine
    FROM labevents le
    JOIN lab_items li ON le.itemid = li.itemid
    WHERE le.valuenum IS NOT NULL
    GROUP BY le.subject_id, le.hadm_id, le.charttime
),
liver_transplant_codes AS (
    SELECT DISTINCT hadm_id FROM procedures_icd WHERE (icd_code = '1ZF00Z0' OR icd_code = '1ZF00Z1') AND icd_version = 10
),
warfarin_users AS (
    SELECT DISTINCT p.hadm_id FROM prescriptions p JOIN first_icu fi ON p.hadm_id = fi.hadm_id
    WHERE LOWER(p.drug) LIKE '%warfarin%' AND p.starttime <= fi.intime
),
hospice_admissions AS (
    SELECT hadm_id FROM admissions WHERE LOWER(insurance) LIKE '%hospice%' OR LOWER(admission_type) LIKE '%hospice%'
),
hospice_diagnoses AS (
    SELECT DISTINCT d.hadm_id FROM diagnoses_icd d
    JOIN d_icd_diagnoses dict ON d.icd_code = dict.icd_code AND d.icd_version = dict.icd_version
    WHERE LOWER(dict.long_title) LIKE '%palliative%'
       OR LOWER(dict.long_title) LIKE '%hospice%'
       OR LOWER(dict.long_title) LIKE '%comfort care%'
),
icu_labs AS (
    SELECT 
        l.subject_id, l.hadm_id, l.charttime, l.bilirubin, l.inr, l.creatinine, fi.intime,
        EXTRACT(EPOCH FROM (l.charttime - fi.intime)) / 3600.0 AS hours_since_icu
    FROM labs l
    JOIN first_icu fi ON l.hadm_id = fi.hadm_id
    WHERE l.charttime >= fi.intime 
      AND l.charttime <= fi.intime + INTERVAL '72 HOURS'
      AND l.bilirubin IS NOT NULL AND l.inr IS NOT NULL AND l.creatinine IS NOT NULL
),
filtered_cohort AS (
    SELECT * FROM icu_labs
    WHERE hadm_id NOT IN (SELECT hadm_id FROM liver_transplant_codes)
      AND hadm_id NOT IN (SELECT hadm_id FROM warfarin_users)
      AND hadm_id NOT IN (SELECT hadm_id FROM hospice_admissions)
      AND hadm_id NOT IN (SELECT hadm_id FROM hospice_diagnoses)
),
ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (PARTITION BY hadm_id ORDER BY charttime) AS rn
    FROM filtered_cohort
)
SELECT * FROM ranked ORDER BY hadm_id, charttime
"""

df_dynamic = con.execute(query_dynamic).fetch_df()
print(f"📊 提取 {len(df_dynamic)} 条MELD记录")

# ================== 计算 MELD ==================
def calc_meld(bil, inr, cre):
    try:
        bil = max(float(bil), 1.0)
        inr = max(float(inr), 1.0)
        cre = max(float(cre), 0.1)
        return round(3.78 * np.log(bil) + 11.2 * np.log(inr) + 9.57 * np.log(cre) + 6.43, 2)
    except:
        return np.nan

df_dynamic['meld'] = df_dynamic.apply(lambda x: calc_meld(x['bilirubin'], x['inr'], x['creatinine']), axis=1)
df_dynamic = df_dynamic.dropna(subset=['meld'])
print(f"✅ 有效MELD记录数：{len(df_dynamic)}")

# ================== 生成动态特征 ==================
dynamic_summary = []
for hadm_id, group in df_dynamic.groupby('hadm_id'):
    if len(group) < 2: continue
    times_h = group['hours_since_icu'].values
    melds = group['meld'].values
    delta_meld = melds.max() - melds[0]
    duration_days = (times_h[-1] - times_h[0]) / 24.0
    slope_per_day = delta_meld / duration_days if duration_days > 0 else np.nan
    dynamic_summary.append({
        'hadm_id': hadm_id,
        'n_measurements': len(group),
        'baseline_meld': melds[0],
        'peak_meld': melds.max(),
        'delta_meld': delta_meld,
        'duration_hours': times_h[-1] - times_h[0],
        'slope_per_day': slope_per_day
    })

df_summary = pd.DataFrame(dynamic_summary)
deaths = con.execute("""
    SELECT hadm_id, hospital_expire_flag,
           EXTRACT(EPOCH FROM (dischtime - admittime)) / 86400.0 AS hosp_day
    FROM admissions
""").fetch_df()
df_final = df_summary.merge(deaths, on='hadm_id', how='left')
df_final = df_final.dropna(subset=['slope_per_day', 'hospital_expire_flag'])
df_final.round(3).to_csv(dynamic_csv, index=False)
print(f"💾 动态特征已保存: {dynamic_csv}")

# ================== 图3：轨迹示例 ==================
sample_hadms = df_final.sample(n=8, random_state=42)['hadm_id'].tolist()
sample_data = df_dynamic[df_dynamic['hadm_id'].isin(sample_hadms)]
plt.figure(figsize=(12, 8))
for hid, grp in sample_data.groupby('hadm_id'):
    grp = grp.sort_values('hours_since_icu')
    expire = df_final[df_final['hadm_id'] == hid]['hospital_expire_flag'].iloc[0]
    color = 'red' if expire else 'blue'
    plt.plot(grp['hours_since_icu'], grp['meld'], marker='o', color=color, alpha=0.7)
plt.xlabel('ICU入院后时间（小时）'); plt.ylabel('MELD 评分')
plt.title('图3：MELD动态轨迹（红=死亡，蓝=存活）')
plt.grid(True, alpha=0.3); plt.tight_layout(); plt.savefig(fig3_path, dpi=300); plt.close()

# ================== GMM 轨迹分型 ==================
time_points = np.linspace(0, 72, 13)
X_traj, valid_hadms = [], []

for hadm_id, group in df_dynamic.groupby('hadm_id'):
    if len(group) < 2: continue
    group = group.sort_values('hours_since_icu')
    try:
        meld_interp = np.interp(time_points, group['hours_since_icu'], group['meld'])
        X_traj.append(meld_interp)
        valid_hadms.append(hadm_id)
    except: continue

X_traj = np.array(X_traj)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_traj)

gmm = GaussianMixture(n_components=3, random_state=42)
cluster_labels = gmm.fit_predict(X_scaled)
df_gmm = pd.DataFrame({'hadm_id': valid_hadms, 'gmm_cluster': cluster_labels})
df_final = df_final.merge(df_gmm, on='hadm_id', how='left')

# 保存模型
joblib.dump(scaler, os.path.join(output_dir, "gmm_scaler.pkl"))
joblib.dump(gmm, os.path.join(output_dir, "gmm_model.pkl"))
np.save(os.path.join(output_dir, "gmm_time_points.npy"), time_points)
np.save(os.path.join(output_dir, "gmm_cluster_centers.npy"), scaler.inverse_transform(gmm.means_))

print(f"✅ GMM 模型与 scaler 已保存至: {output_dir}")

# 绘图
plt.figure(figsize=(10, 6))
for i in range(3):
    cluster_data = X_traj[df_gmm['gmm_cluster'] == i]
    plt.plot(time_points, cluster_data.mean(axis=0), label=f'Group {i+1}', linewidth=3)
plt.xlabel('时间（小时）'); plt.ylabel('MELD'); plt.title('GMM识别的MELD轨迹模式')
plt.legend(); plt.grid(True); plt.tight_layout(); plt.savefig(gmm_plot_path, dpi=300); plt.close()

con.close()
print("✅ 所有分析完成！模型已保存")