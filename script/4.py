# MELD 动态预警系统 打包为两个独立的 .py 文件
# 第一部分代码训练模型
# meld_risk_engine.py
# -*- coding: utf-8 -*-
"""
🚨 MELD 动态预警系统 v1.0（基于真实训练模型）
输入：72小时内多次 lab 值
输出：轨迹分型 + 风险等级 + 干预建议
"""

import numpy as np
from scipy.interpolate import interp1d
import joblib
import os

# ================== 加载真实训练的 GMM 模型 ==================
model_dir = r"C:\Users\Lenovo\Desktop\passage1"  # 修改为你实际的路径

try:
    TIME_POINTS = np.load(os.path.join(model_dir, "gmm_time_points.npy"))
    scaler = joblib.load(os.path.join(model_dir, "gmm_scaler.pkl"))
    gmm = joblib.load(os.path.join(model_dir, "gmm_model.pkl"))
    cluster_centers_raw = np.load(os.path.join(model_dir, "gmm_cluster_centers.npy"))

    def classify_trend(profile):
        if np.all(np.diff(profile) > -0.5):
            return "缓慢持续恶化（亚急性失代偿）"
        elif profile[6] > profile[0] and profile[-1] > profile[6]:
            return "快速急剧恶化（急性肝衰样）"
        elif profile[-1] < profile[5]:
            return "先恶化后改善（治疗响应型）"
        else:
            return "复杂波动型"

    CLUSTER_INTERPRETATIONS = [classify_trend(cluster_centers_raw[i]) for i in range(3)]

    print("🟢 成功加载真实 GMM 模型！")
except Exception as e:
    raise RuntimeError(f"❌ 无法加载模型，请先运行分析脚本: {e}")


# ================== 工具函数 ==================
def calc_meld(bil, inr, cre):
    try:
        bil, inr, cre = max(float(bil), 1.0), max(float(inr), 1.0), max(float(cre), 0.1)
        return round(3.78 * np.log(bil) + 11.2 * np.log(inr) + 9.57 * np.log(cre) + 6.43, 2)
    except:
        return np.nan

def extract_dynamic_features(times_h, melds):
    if len(melds) < 2:
        return None, None, None
    delta = max(melds) - melds[0]  # ✅ 使用 max(list)
    days = (times_h[-1] - times_h[0]) / 24.0
    slope = delta / days if days > 0 else np.nan
    return melds[0], delta, slope


# ================== 主函数 ==================
def predict_meld_trajectory(lab_data):
    if len(lab_data) < 2:
        return {"error": "至少需要2次测量"}

    times_h, melds = [], []
    for obs in lab_data:
        t, b, i, c = obs['hours'], obs['bil'], obs['inr'], obs['cre']
        m = calc_meld(b, i, c)
        if not np.isnan(m):
            times_h.append(float(t))
            melds.append(m)

    if len(melds) < 2:
        return {"error": "MELD计算失败"}

    baseline, delta, slope = extract_dynamic_features(times_h, melds)

    try:
        f_interp = interp1d(times_h, melds, kind='linear', fill_value="extrapolate")
        meld_interp = f_interp(TIME_POINTS)
    except Exception as e:
        return {"error": f"插值失败: {str(e)}"}

    X_scaled = scaler.transform([meld_interp])
    cluster_label = gmm.predict(X_scaled)[0]

    alarm_delta = delta > 5
    alarm_slope = slope > 10 if not np.isnan(slope) else False
    high_risk = alarm_delta or alarm_slope

    interventions = {
        0: "🟢 趋势稳定或缓慢进展\n• 继续当前治疗\n• 每日监测",
        1: "🔴 急剧恶化型\n⚠️ 高度警惕急性肝衰竭\n• 立即多学科会诊\n• 评估人工肝支持",
        2: "🟡 改善型\n• 继续有效治疗\n• 加强康复"
    }

    return {
        "patient_summary": {
            "measurements": len(times_h),
            "time_span_hours": round(times_h[-1] - times_h[0], 1),
            "baseline_meld": round(baseline, 2),
            "peak_meld": round(max(melds), 2),
            "delta_meld": round(delta, 2),
            "slope_per_day": round(slope, 2) if not np.isnan(slope) else "N/A"
        },
        "trajectory_cluster": int(cluster_label),
        "cluster_interpretation": CLUSTER_INTERPRETATIONS[cluster_label],
        "alerts": {
            "delta_meld_exceed_5": alarm_delta,
            "slope_exceed_10": alarm_slope,
            "high_risk_flag": high_risk
        },
        "clinical_recommendations": interventions.get(cluster_label, "请结合临床判断"),
        "risk_report": (
            f"【MELD动态风险评估】\n"
            f"患者于ICU入院后{round(times_h[-1],1)}小时内完成{len(times_h)}次评估。\n"
            f"初始MELD={baseline:.1f}，最高达{max(melds):.1f}，ΔMELD={delta:.1f}，"
            f"每日斜率{'已' if alarm_slope else '未'}超过10分/天。\n"
            f"轨迹类型：{CLUSTER_INTERPRETATIONS[cluster_label][:6]}。\n"
            f"⚠️ {'存在显著恶化趋势，需紧急干预' if high_risk else '目前趋势相对可控'}。"
        )
    }


# ================== 示例 ==================
if __name__ == "__main__":
    patient_demo = [
        {'hours': 0,  'bil': 2.5, 'inr': 1.8, 'cre': 1.5},
        {'hours': 12, 'bil': 3.0, 'inr': 2.0, 'cre': 1.8},
        {'hours': 24, 'bil': 4.0, 'inr': 2.5, 'cre': 2.2},
        {'hours': 48, 'bil': 6.0, 'inr': 3.0, 'cre': 2.8},
        {'hours': 72, 'bil': 7.5, 'inr': 3.5, 'cre': 3.2}
    ]

    result = predict_meld_trajectory(patient_demo)
    if "error" in result:
        print("❌:", result["error"])
    else:
        print("\n" + "="*50)
        print("✅ MELD 动态预警系统输出")
        print("="*50)
        print(f"📌 轨迹类型: {result['trajectory_cluster']+1} - {result['cluster_interpretation']}")
        print(f"📊 动态特征: {result['patient_summary']}")
        print(f"🚨 报警: ΔMELD>5={result['alerts']['delta_meld_exceed_5']}, Slope>10={result['alerts']['slope_exceed_10']}")
        print(f"\n💡 建议:\n{result['clinical_recommendations']}")
        print(f"\n📋 报告:\n{result['risk_report']}")