import streamlit as st
import numpy as np
import pandas as pd

# --- 1. 核心预测引擎 (Logistic 回归) ---
def predict_sln_risk(features):
    # 截距 (Intercept)
    intercept = -0.1875
    
    # 16个特征对应的系数 B
    betas = np.array([
        -0.0142,  # 1. Age
         0.5726,  # 2. LVI
        -0.0019,  # 3. AR
        -0.0032,  # 4. P53
        -0.1660,  # 5. Grade_2.0
        -0.6415,  # 6. Grade_3.0
         0.6747,  # 7. TILs_Cat_Low
         0.4752,  # 8. TILs_Cat_Mod
        -0.4240,  # 9. Molecular_Subtype_Luminal_A
        -0.1526,  # 10. Molecular_Subtype_Luminal_B
        -0.5121,  # 11. Molecular_Subtype_TNBC
         0.5508,  # 12. T_Stage_T2 (>2cm)
        -0.5454,  # 13. Tumor_Location_InnerDown
        -0.7119,  # 14. Tumor_Location_InnerUp
        -0.3525,  # 15. Tumor_Location_OuterDown
        -0.0400   # 16. Tumor_Location_OuterUp
    ])
    
    # 计算 z 值并映射到概率 P
    z = intercept + np.dot(features, betas)
    probability = 1 / (1 + np.exp(-z))
    return probability

# --- 2. 页面 UI 配置 ---
st.set_page_config(page_title="SLN 临床决策支持系统", layout="wide")
st.title("🏥  乳腺癌 SLN 转移风险评估与决策支持系统")
st.caption("基于机器学习预测模型，整合 SOUND/INSEMA 试验豁免逻辑")

# --- 3. 侧边栏表单 (强制校验模式) ---
with st.sidebar.form("medical_form"):
    st.header("📥 患者病理数据录入")
    
    age = st.number_input("1. 年龄 (Age)", 18, 100, value=None, placeholder="必填")
    size = st.number_input("2. 肿瘤直径 (cm)", 0.1, 5.0, value=None, placeholder="必填")
    ar = st.number_input("3. AR 阳性率 (%)", 0.0, 100.0, value=None, placeholder="必填")
    p53 = st.number_input("4. P53 阳性率 (%)", 0.0, 100.0, value=None, placeholder="必填")
    
    lvi = st.selectbox("5. 脉管侵犯 (LVI)", ["请选择", "阴性", "阳性"])
    grade = st.selectbox("6. 组织学分级", ["请选择", "G1", "G2", "G3"])
    subtype = st.selectbox("7. 分子分型", ["请选择", "HER2_Pos", "Luminal_A", "Luminal_B", "TNBC"])
    tils = st.selectbox("8. TILs 分级", ["请选择", "High", "Mod", "Low"])
    loc = st.selectbox("9. 肿瘤部位", ["请选择", "Center", "InnerUp", "InnerDown", "OuterUp", "OuterDown"])
    
    submit_btn = st.form_submit_button("⚡ 开始综合评估")

# --- 4. 核心逻辑处理 ---
if submit_btn:
    # 强制校验
    check_num = [age, size, ar, p53]
    check_select = [lvi, grade, subtype, tils, loc]
    
    if any(v is None for v in check_num) or "请选择" in check_select:
        st.error("🚫 错误：所有临床指标均为必填项，请补全后再评估。")
    else:
        # 特征翻译 (哑变量转换)
        X = [
            age, 
            1 if lvi == "阳性" else 0, 
            ar, 
            p53,
            1 if grade == "G2" else 0, 1 if grade == "G3" else 0,
            1 if tils == "Low" else 0, 1 if tils == "Mod" else 0,
            1 if subtype == "Luminal_A" else 0, 
            1 if subtype == "Luminal_B" else 0, 
            1 if subtype == "TNBC" else 0,
            1 if size > 2.0 else 0,
            1 if loc == "InnerDown" else 0, 
            1 if loc == "InnerUp" else 0,
            1 if loc == "OuterDown" else 0, 
            1 if loc == "OuterUp" else 0
        ]
        
        prob = predict_sln_risk(np.array(X))
        
        # --- 风险分层与建议逻辑 ---
        if prob < 0.10:
            risk_tag = "低风险 (Low Risk)"
            color = "#28a745" # 绿色
            advice = "💡 **建议：考虑豁免前哨淋巴结活检 (SLNB)。** 预测转移率极低，豁免 SLNB 对远期生存影响微弱。"
        
        elif 0.10 <= prob <= 0.30:
            risk_tag = "中等风险 (Intermediate Risk)"
            color = "#ff8c00" # 橙色
            
            # 判断是否符合 SOUND/INSEMA 个体化豁免标准
            is_eligible_exemption = (age >= 70 and size <= 2.0 and (subtype in ["Luminal_A", "Luminal_B"]))
            
            if is_eligible_exemption:
                advice = ("💡 **建议：个体化处理。** 该患者符合 **SOUND/INSEMA 试验** 豁免标准（≥70岁、T1期、HR+/HER2-），即便处于中等风险区间，仍可考虑豁免前哨淋巴结活检。")
            else:
                advice = "💡 **建议：常规行 SLNB。** 患者暂不符合当前临床试验的豁免标准，建议通过活检明确腋窝分期。"
        
        else:
            risk_tag = "高风险 (High Risk)"
            color = "#dc3545" # 红色
            advice = "💡 预测转移风险较高，建议行标准 SLNB。"

        # --- 结果渲染 ---
        st.markdown(f"""
            <div style="background-color:{color}; padding:30px; border-radius:15px; text-align:center; color:white;">
                <h1 style="margin:0; font-size:4em;">{prob:.1%}</h1>
                <p style="font-size:1.5em; margin:0; font-weight:bold;">风险评级：{risk_tag}</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.info(advice)

st.markdown("---")
st.caption("⚠️ 本系统基于机器学习模型构建，临床建议仅供科研参考。最终诊疗方案应由经治医师根据患者实际情况、医院规范及患者意愿综合制定。")