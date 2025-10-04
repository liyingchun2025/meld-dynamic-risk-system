# -*- coding: utf-8 -*-
"""
MIMIC-IV: 3天内MELD动态变化分析（ΔMELD 与 Slope 预警价值）
升级版：支持 GMM 轨迹分型 + 机器学习预测 + Cox 生存分析
"""

import duckdb
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import shap  # pip install shap

# 可选：潜类别轨迹模型（GMM）
try:
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler

    GMM_AVAILABLE = True
except ImportError:
    GMM_AVAILABLE = False
    print("⚠️ 未安装 sklearn.mixture，跳过GMM分析。pip install scikit-learn")

# 可选：生存分析
try:
    from lifelines import CoxPHFitter
    from lifelines import KaplanMeierFitter

    SURVIVAL_AVAILABLE = True
except ImportError:
    SURVIVAL_AVAILABLE = False
    print("⚠️ 未安装 lifelines，跳过生存分析。pip install lifelines")

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ================== 路径配置 ==================
db_path = r'd:\db\mimic4.duckdb'
output_dir = r"C:\Users\Lenovo\Desktop\passage1"
os.makedirs(output_dir, exist_ok=True)

# 输出文件
dynamic_csv = os.path.join(output_dir, "mimic_iv_meld_dynamic_features.csv")
fig3_path = os.path.join(output_dir, "fig3_meld_trajectories_sample.png")
fig4_path = os.path.join(output_dir, "fig4_delta_meld_vs_mortality.png")
table2_path = os.path.join(output_dir, "table2_dynamic_meld_summary.csv")
auc_compare_path = os.path.join(output_dir, "auc_comparison_static_vs_dynamic.png")
gmm_plot_path = os.path.join(output_dir, "gmm_trajectory_clusters.png")
km_plot_path = os.path.join(output_dir, "km_survival_by_gmm_group.png")

# ================== 连接数据库 ==================
con = duckdb.connect(db_path)
print("✅ 开始连接 mimic4.duckdb —— 动态MELD分析（升级版）")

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

try:
    df_dynamic = con.execute(query_dynamic).fetch_df()
    print(f"📊 成功提取 {len(df_dynamic)} 条经偏倚控制后的MELD测量记录")
except Exception as e:
    print("❌ 动态数据查询失败：", e)
    con.close()
    exit()

if df_dynamic.empty:
    print("❌ 无符合条件的数据，请检查条件")
    con.close()
    exit()


# ================== 计算 MELD 分数 ==================
def calc_meld(bil, inr, cre):
    try:
        bil = float(bil);
        inr = float(inr);
        cre = float(cre)
        bil_clamp = max(bil, 1.0)
        inr_clamp = max(inr, 1.0)
        cre_clamp = max(cre, 0.1)
        meld_raw = (3.78 * np.log(bil_clamp) +
                    11.2 * np.log(inr_clamp) +
                    9.57 * np.log(cre_clamp) +
                    6.43)
        return round(max(meld_raw, 6.0), 2)
    except:
        return np.nan


df_dynamic['meld'] = df_dynamic.apply(
    lambda x: calc_meld(x['bilirubin'], x['inr'], x['creatinine']), axis=1
)
df_dynamic = df_dynamic.dropna(subset=['meld'])
print(f"✅ 有效MELD记录数：{len(df_dynamic)}")

# ================== 生成动态特征 ==================
dynamic_summary = []
grouped = df_dynamic.groupby('hadm_id')
for hadm_id, group in grouped:
    if len(group) < 2:
        continue
    times_h = group['hours_since_icu'].values
    melds = group['meld'].values
    duration_days = (times_h[-1] - times_h[0]) / 24.0
    delta_meld = melds.max() - melds[0]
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
print(f"📊 共 {len(df_summary)} 名患者具有 ≥2 次MELD测量")

# ================== 合并结局与住院时长 ==================
deaths = con.execute("""
    SELECT hadm_id, hospital_expire_flag,
           EXTRACT(EPOCH FROM (dischtime - admittime)) / 86400.0 AS hosp_day  -- 住院天数
    FROM admissions
""").fetch_df()

df_final = df_summary.merge(deaths, on='hadm_id', how='left')
df_final = df_final.dropna(subset=['slope_per_day', 'hospital_expire_flag'])  # 去除无效行

# 保存
df_final.round(3).to_csv(dynamic_csv, index=False)
print(f"💾 动态MELD特征已保存: {dynamic_csv}")

# ================== 图3：MELD轨迹示例 ==================
sample_hadms = df_final.sample(n=8, random_state=42)['hadm_id'].tolist()
sample_data = df_dynamic[df_dynamic['hadm_id'].isin(sample_hadms)]
plt.figure(figsize=(12, 8))
for hid, grp in sample_data.groupby('hadm_id'):
    grp = grp.sort_values('hours_since_icu')
    expire = df_final[df_final['hadm_id'] == hid]['hospital_expire_flag'].iloc[0]
    color = 'red' if expire else 'blue'
    plt.plot(grp['hours_since_icu'], grp['meld'], marker='o', color=color, alpha=0.7)
plt.xlabel('ICU入院后时间（小时）');
plt.ylabel('MELD 评分')
plt.title('图3：8名患者的MELD动态轨迹（红=死亡，蓝=存活）')
plt.grid(True, alpha=0.3);
plt.tight_layout();
plt.savefig(fig3_path, dpi=300);
plt.show()

# ================== 图4：ΔMELD 箱线图 ==================
plt.figure(figsize=(8, 6))
sns.boxplot(data=df_final, x='hospital_expire_flag', y='delta_meld', hue='hospital_expire_flag',
            palette='Oranges', legend=False)
plt.xticks([0, 1], ['存活', '死亡'])
plt.xticks([0, 1], ['存活', '死亡']);
plt.ylabel('ΔMELD');
plt.title('图4：ΔMELD 与院内死亡')
plt.grid(True, alpha=0.3);
plt.tight_layout();
plt.savefig(fig4_path, dpi=300);
plt.show()

_, p_val = mannwhitneyu(
    df_final[df_final['hospital_expire_flag'] == 0]['delta_meld'].dropna(),
    df_final[df_final['hospital_expire_flag'] == 1]['delta_meld'].dropna()
)
print(f"🔹 ΔMELD 差异 p-value: {p_val:.2e}")

# ================== 表2：描述性统计 ==================
table2 = pd.DataFrame([
    ["测量次数", f"{df_final['n_measurements'].mean():.1f}±{df_final['n_measurements'].std():.1f}"],
    ["基线MELD", f"{df_final['baseline_meld'].mean():.1f}±{df_final['baseline_meld'].std():.1f}"],
    ["峰值MELD", f"{df_final['peak_meld'].mean():.1f}±{df_final['peak_meld'].std():.1f}"],
    ["ΔMELD", f"{df_final['delta_meld'].mean():.1f}±{df_final['delta_meld'].std():.1f}"],
    ["每日斜率", f"{df_final['slope_per_day'].mean():.1f}±{df_final['slope_per_day'].std():.1f}"]
], columns=["变量", "均值 ± 标准差"])
table2.to_csv(table2_path, index=False, encoding='utf-8-sig')
print("📊 表2已保存")

# ================== AUC对比 ==================
auc_baseline = roc_auc_score(df_final['hospital_expire_flag'], df_final['baseline_meld'])
auc_peak = roc_auc_score(df_final['hospital_expire_flag'], df_final['peak_meld'])
auc_delta = roc_auc_score(df_final['hospital_expire_flag'], df_final['delta_meld'])
auc_slope = roc_auc_score(df_final['hospital_expire_flag'], df_final['slope_per_day'])




# === 打印 AUC 结果到后台 ===
print("\n📊 AUC 预测效能对比（死亡结局）：")
print(f"  Baseline MELD: {auc_baseline:.3f}")
print(f"  Peak MELD:     {auc_peak:.3f}")
print(f"  ΔMELD:         {auc_delta:.3f}")
print(f"  Slope:         {auc_slope:.3f}")

# 可选：找出最优模型
auc_dict = {
    'Baseline': auc_baseline,
    'Peak': auc_peak,
    'ΔMELD': auc_delta,
    'Slope': auc_slope
}
best_model = max(auc_dict, key=auc_dict.get)
print(f"\n🏆 最优单变量预测指标: {best_model} (AUC = {auc_dict[best_model]:.3f})")







plt.figure(figsize=(10, 6))
models = ['Baseline', 'Peak', 'ΔMELD', 'Slope']
aucs = [auc_baseline, auc_peak, auc_delta, auc_slope]
bars = plt.bar(models, aucs, color=['gray', 'gray', 'orange', 'red'], alpha=0.7)
for bar, val in zip(bars, aucs): plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f'{val:.3f}',
                                          ha='center')
plt.ylabel('AUC');
plt.title('不同MELD指标预测死亡AUC对比');
plt.ylim(0, 1);
plt.grid(True, axis='y')
plt.tight_layout();
plt.savefig(auc_compare_path, dpi=300);
plt.show()

# ================== 🔹 新增1：潜类别轨迹模型（GMM）==================
if GMM_AVAILABLE:
    # 构建轨迹矩阵（插值到固定时间点）
    time_points = np.linspace(0, 72, 13)  # 每6小时一个点
    X_traj = []
    valid_hadms = []

    for hadm_id, group in df_dynamic.groupby('hadm_id'):
        if len(group) < 2: continue
        group = group.sort_values('hours_since_icu')
        try:
            meld_interp = np.interp(time_points, group['hours_since_icu'], group['meld'])
            X_traj.append(meld_interp)
            valid_hadms.append(hadm_id)
        except:
            continue

    X_traj = np.array(X_traj)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_traj)

    # GMM聚类（假设3类）
    gmm = GaussianMixture(n_components=3, random_state=42)
    cluster_labels = gmm.fit_predict(X_scaled)
    df_gmm = pd.DataFrame({'hadm_id': valid_hadms, 'gmm_cluster': cluster_labels})

    # 合并到主表
    df_final = df_final.merge(df_gmm, on='hadm_id', how='left')

    # 绘图
    plt.figure(figsize=(10, 6))
    for i in range(3):
        cluster_data = X_traj[df_gmm['gmm_cluster'] == i]
        plt.plot(time_points, cluster_data.mean(axis=0), label=f'Cluster {i + 1}', linewidth=3)
    plt.xlabel('时间（小时）');
    plt.ylabel('MELD');
    plt.title('GMM识别的MELD轨迹模式')
    plt.legend();
    plt.grid(True);
    plt.tight_layout();
    plt.savefig(gmm_plot_path, dpi=300);
    plt.show()

    print(f"🟢 GMM完成：识别出3类MELD轨迹模式")


# ================== 🔹 新增2：机器学习预测模型 + SHAP ==================
# ✅ 安全使用 SHAP
# 在 SHAP 之前添加模型训练
X = df_final[['baseline_meld', 'delta_meld', 'slope_per_day', 'peak_meld']]
y = df_final['hospital_expire_flag']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
try:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test, check_additivity=False)
    shap_values_class1 = shap_values[1]  # positive class

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values_class1, X_test, show=False)
    plt.title("SHAP: 各特征对死亡预测的贡献")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_summary.png"), dpi=300)
    plt.show()
except Exception as e:
    print("❌ SHAP 绘图失败:", str(e))
if SURVIVAL_AVAILABLE and 'hosp_day' in df_final.columns:
    # 数据准备
    df_cox = df_final[['slope_per_day', 'delta_meld', 'baseline_meld', 'hosp_day', 'hospital_expire_flag']].dropna()

    # 过滤极端值
    df_cox = df_cox[np.isfinite(df_cox['slope_per_day'])]
    df_cox = df_cox[(df_cox['slope_per_day'] > -50) & (df_cox['slope_per_day'] < 50)]  # 合理范围

    # 标准化
    scaler = StandardScaler()
    covariates = ['slope_per_day', 'delta_meld', 'baseline_meld', 'hosp_day']
    df_cox[covariates] = scaler.fit_transform(df_cox[covariates])
    df_cox['event'] = df_cox['hospital_expire_flag'].astype(bool)

    # 拟合模型（加正则化）
    cph = CoxPHFitter(penalizer=0.1)
    try:
        cph.fit(df_cox[covariates + ['event']], duration_col='hosp_day', event_col='event')
        print("\n🟢 Cox 模型结果（正则化+标准化）:")
        print(cph.summary[['coef', 'p']])
    except Exception as e:
        print("❌ Cox 模型拟合失败:", str(e))

    # KM 曲线（如果GMM成功）
    if 'gmm_cluster' in df_final.columns:
        df_km = df_final[['gmm_cluster', 'hosp_day', 'hospital_expire_flag']].dropna()
        df_km['event'] = df_km['hospital_expire_flag'].astype(bool)

        plt.figure(figsize=(8, 6))
        kmf = KaplanMeierFitter()
        for group in sorted(df_km['gmm_cluster'].unique()):
            subset = df_km[df_km['gmm_cluster'] == group]
            kmf.fit(subset['hosp_day'], event_observed=subset['event'], label=f'GMM Group {int(group)+1}')
            kmf.plot_survival_function()
        plt.title('不同MELD轨迹组的生存曲线（Kaplan-Meier）')
        plt.ylabel('生存概率'); plt.xlabel('住院天数')
        plt.grid(True); plt.tight_layout()
        plt.savefig(km_plot_path, dpi=300)
        plt.show()
# ================== 🔹 新增2：机器学习预测模型 + SHAP（兼容性增强版）==================
print("🔹 开始训练随机森林模型并解释SHAP...")
X = df_final[['baseline_meld', 'delta_meld', 'slope_per_day', 'peak_meld']]
y = df_final['hospital_expire_flag']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 训练模型
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

try:
    # 兼容写法：不再传 check_additivity 给 __init__
    explainer = shap.TreeExplainer(model, X_train)  # 背景数据提升准确性
    shap_values = explainer.shap_values(X_test, check_additivity=False)  # 只在 .shap_values() 中禁用检查

    # 处理二分类输出：取正类（class 1）的 SHAP 值
    if isinstance(shap_values, list) and len(shap_values) == 2:
        shap_values_display = shap_values[1]  # 正类（死亡）的 SHAP 值
    else:
        shap_values_display = shap_values  # 某些情况下直接返回单个数组（如回归或特殊版本）

    # 确保维度匹配
    assert shap_values_display.shape[0] == X_test.shape[0], "样本数不一致"
    assert shap_values_display.shape[1] == X_test.shape[1], "特征数不一致"

    # 绘制 summary plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values_display, X_test, show=False)
    plt.title("SHAP: 各特征对死亡预测的贡献")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_summary.png"), dpi=300)
    plt.show()

    print("✅ SHAP 图已成功生成")

except Exception as e:
    print(f"❌ SHAP 失败: {str(e)}")
    import traceback
    traceback.print_exc()

    # ================== 🔹 新增2：机器学习预测模型 + SHAP（优化保存版）==================
    print("🔹 开始训练随机森林模型并解释SHAP...")
    X = df_final[['baseline_meld', 'delta_meld', 'slope_per_day', 'peak_meld']]
    y = df_final['hospital_expire_flag']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # 训练模型
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    try:
        # 使用背景数据提升SHAP解释质量
        explainer = shap.TreeExplainer(model, X_train.sample(min(50, len(X_train)), random_state=42))
        shap_values = explainer.shap_values(X_test, check_additivity=False)

        # 处理二分类：取正类（死亡）的SHAP值
        if isinstance(shap_values, list) and len(shap_values) == 2:
            shap_values_display = shap_values[1]  # 正类
        else:
            shap_values_display = shap_values

        # --- 1. 生成 Summary Plot ---
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values_display, X_test, show=False)
        plt.title("SHAP: 各特征对死亡预测的贡献", pad=20)
        plt.tight_layout()
        shap_summary_path = os.path.join(output_dir, "shap_summary.png")
        plt.savefig(shap_summary_path, dpi=300, bbox_inches='tight')
        plt.close()  # 关闭图形，释放内存
        print(f"✅ SHAP summary plot 已保存至: {shap_summary_path}")

        # --- 2. 生成 Bar Plot（全局重要性）---
        plt.figure(figsize=(8, 6))
        shap.summary_plot(shap_values_display, X_test, plot_type="bar", show=False)
        plt.title("SHAP: 特征重要性排序")
        plt.tight_layout()
        shap_bar_path = os.path.join(output_dir, "shap_importance.png")
        plt.savefig(shap_bar_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ SHAP importance bar plot 已保存至: {shap_bar_path}")

        # --- 3. 单样本决策路径图（Force Plot 示例）---
        # 可选：保存一个典型患者的解释图
        sample_idx = 0
        plt.figure(figsize=(12, 4))
        shap.force_plot(
            explainer.expected_value[1],
            shap_values_display[sample_idx],
            X_test.iloc[sample_idx],
            matplotlib=True,
            show=False
        )
        plt.savefig(os.path.join(output_dir, "shap_force_plot_sample.png"), dpi=300, bbox_inches='tight',
                    pad_inches=0.1)
        plt.close()
        print("✅ SHAP force plot 示例已保存")

    except Exception as e:
        print(f"❌ SHAP 分析失败: {str(e)}")
        import traceback

        traceback.print_exc()

# ================== 结束 ==================
con.close()
print("✅ 所有分析完成！升级版支持GMM、ML、Cox模型")