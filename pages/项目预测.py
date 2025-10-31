import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import os

# 确保中文显示正常
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]

# 设置页面配置
st.set_page_config(
    page_title="期末成绩预测",
    page_icon="🔮",
    layout="wide"
)

@st.cache_resource  # 缓存模型，避免每次运行都重新训练
def train_model():
    """训练模型并返回模型和标准化器"""
    try:
        # 加载数据集
        if not os.path.exists('student_data_adjusted_rounded.csv'):
            st.error("找不到数据文件 'student_data_adjusted_rounded.csv'，请确保该文件在当前目录下")
            return None, None
        
        df = pd.read_csv('student_data_adjusted_rounded.csv')
        
        # 检查必要的列是否存在
        required_columns = ['每周学习时长（小时）', '上课出勤率', '期中考试分数', '作业完成率', '期末考试分数']
        for col in required_columns:
            if col not in df.columns:
                st.error(f"数据文件中缺少必要的列: {col}")
                return None, None
        
        # 提取特征和目标变量
        X = df[['每周学习时长（小时）', '上课出勤率', '期中考试分数', '作业完成率']]
        y = df['期末考试分数']

        # 特征标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

        # 训练随机森林回归模型
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # 模型评估
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        st.sidebar.markdown(f"**模型平均绝对误差**：{mae:.2f} 分")  # 侧边栏展示模型性能
        
        return model, scaler
    
    except Exception as e:
        st.error(f"模型训练过程中出错: {str(e)}")
        return None, None

def predict_grade(model, scaler, study_hours, attendance, midterm, homework):
    """预测成绩函数"""
    if model is None or scaler is None:
        return None
    
    try:
        # 将出勤率和作业完成率从百分比转换为小数（因为数据集中可能使用的是小数）
        attendance = attendance / 100.0
        homework = homework / 100.0
        
        # 特征标准化（与训练时保持一致）
        X_test = np.array([[study_hours, attendance, midterm, homework]])
        X_test_scaled = scaler.transform(X_test)
        pred = model.predict(X_test_scaled)[0]
        # 限制分数在0-100之间
        pred_clipped = max(0, min(pred, 100))
        return round(pred_clipped, 1)
    except Exception as e:
        st.error(f"预测过程中出错: {str(e)}")
        return None

def show_grade_prediction():
    """显示成绩预测页面"""
    st.title("🔮 期末成绩预测")
    st.markdown("请输入学生的学习信息，系统将预测其期末成绩并提供学习建议")

    # 训练模型
    model, scaler = train_model()
    
    # 如果模型训练失败，显示提示信息并退出
    if model is None or scaler is None:
        st.warning("模型加载失败，无法进行预测。请检查数据文件后重试。")
        return

    # 输入表单
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            student_id = st.text_input("学号", value="1231231")
            gender = st.selectbox("性别", ["男", "女"])
            major = st.selectbox("专业", ["信息系统", "人工智能", "计算机", "数据科学", "大数据管理", "软件工程"])
        with col2:
            study_hours = st.slider("每周学习时长(小时)", 0, 50, 10)
            attendance = st.slider("上课出勤率(%)", 0, 100, 100)
            midterm = st.slider("期中考试分数", 0, 100, 40)
            homework = st.slider("作业完成率(%)", 0, 100, 80)
        
        submit = st.form_submit_button("预测期末成绩", type="primary")

    # 预测结果展示
    if submit:
        pred_grade = predict_grade(model, scaler, study_hours, attendance, midterm, homework)
        
        if pred_grade is not None:
            st.subheader("🎯 预测结果")
            st.markdown(f"**预测期末成绩：{pred_grade} 分**")
            
            # 更细化的学习建议
            if pred_grade >= 90:
                st.success("学习建议：你已处于顶尖水平，可尝试挑战学科竞赛或深入研究领域难题，进一步提升学术竞争力！")
                # 使用通用图片链接，避免依赖特定图片
                st.image("images/congratulations.png", 
                         caption="顶尖水平学习建议", use_container_width=True)
            elif pred_grade >= 80:
                st.success("学习建议：保持当前学习节奏，针对薄弱知识点进行专题突破，有望冲刺更高分！")
                st.image("images/congratulations.png", 
                         caption="高分段学习建议", use_container_width=True)
            elif pred_grade >= 70:
                st.info("学习建议：巩固基础知识点，定期进行错题复盘，期末可稳定提分！")
                st.image("images/congratulations.png", 
                         caption="中分段学习建议", use_container_width=True)
            elif pred_grade >= 60:
                st.info("学习建议：加强知识体系梳理，多参与课堂互动，重点弥补中期考试的失分点！")
                st.image("images/congratulations.png", 
                         caption="及格线附近学习建议", use_container_width=True)
            else:
                st.warning("学习建议：需制定详细的学习计划，优先掌握核心知识点，及时向老师和同学求助，全力冲刺及格线！")
                st.image("images/congratulations.png", 
                         caption="待提升学习建议", use_container_width=True)

# 主程序入口
if __name__ == "__main__":
    show_grade_prediction()
    
