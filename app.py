import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. تحميل الموديل والـ Scaler
model = joblib.load('water_filtration_xgb_model.pkl')
scaler = joblib.load('water_scaler.pkl')

# إعدادات الصفحة
st.set_page_config(page_title="Water Filtration AI Predictor", page_icon="💧", layout="centered")

st.title("💧 نظام ذكي للتنبؤ بعكارة مياه المخرج (Water Filtration AI)")
st.write("هذا التطبيق يستخدم الذكاء الاصطناعي (XGBoost) للتنبؤ بقيم العكارة المستقبلية بناءً على القراءات الحالية للفلاتر.")

st.markdown("---")

# 2. تصميم مدخلات المستخدم (الـ 7 أعمدة المطابقة لتدريب الموديل)
st.subheader("🎛️ أدخل قراءات المستشعرات الحالية:")

col1, col2 = st.columns(2)

with col1:
    turbidity = st.number_input("قراءة العكارة الحالية (Turbidity)", min_value=0.0, max_value=20.0, value=3.5)
    inlet_turbidity = st.number_input("عكارة الدخول (Inlet Turbidity)", min_value=0.0, max_value=30.0, value=10.0)
    outlet_turbidity = st.number_input("قراءة المخرج (Outlet Turbidity)", min_value=0.0, max_value=20.0, value=3.5)
    removal_efficiency = st.number_input("كفاءة الإزالة (Removal Efficiency %)", min_value=0.0, max_value=100.0, value=60.0)

with col2:
    simulated_usage_index = st.number_input("مؤشر الاستخدام المحاكي", min_value=0, max_value=5000, value=1000)
    inlet_turbidity_5min = st.number_input("عكارة الدخول خلال 5 دقائق", min_value=0.0, max_value=30.0, value=10.0)
    outlet_turbidity_lag1 = st.number_input("قراءة المخرج السابقة (Lag1)", min_value=0.0, max_value=20.0, value=3.4)

# 3. زر التنبؤ
if st.button("🚀 توقع العكارة المستقبلية (Predict)", use_container_width=True):
    # تجميع الـ 7 مدخلات بنفس ترتيب التدريب بالضبط
    input_data = np.array([[
        turbidity,
        inlet_turbidity,
        outlet_turbidity,
        removal_efficiency,
        simulated_usage_index,
        inlet_turbidity_5min,
        outlet_turbidity_lag1
    ]])

    # تحجيم البيانات باستخدام نفس الـ Scaler
    input_scaled = scaler.transform(input_data)

    # التنبؤ بالموديل
    prediction = model.predict(input_scaled)

    # عرض النتيجة
    st.success(f"✅ التنبؤ بقيمة العكارة المتوقعة (Outlet Turbidity): **{prediction[0]:.4f} NTU**")

    if prediction[0] < 5.0:
        st.info("🟢 حالة المياه: مقبولة وآمنة ضمن الحدود المعيارية.")
    else:
        st.warning("⚠️ تنبيه: مستوى العكارة مرتفع، يحتاج الفلتر إلى صيانة أو فحص!")

st.markdown("---")
st.markdown("💡 *مشروع تخرج - تقنية تنقية المياه بالذكاء الاصطناعي*")
