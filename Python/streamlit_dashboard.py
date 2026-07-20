"""
AI Student Impact Analytics Dashboard
Comprehensive Streamlit app with Machine Learning models and interactive analytics
"""

import streamlit as st
import os
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
from scipy.stats import norm
from scipy.stats import normaltest
import matplotlib.pyplot as plt
from scipy.stats import f_oneway
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import statsmodels.formula.api as smf
import plotly.express as px
from scipy.stats import ttest_rel
from scipy.stats import spearmanr
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Machine Learning imports
from scipy.stats import pearsonr
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error, precision_recall_fscore_support
import pickle
from io import BytesIO

st.set_page_config(
    page_title="AI Student Impact Dashboard",
    page_icon="C:/Users/mauri/OneDrive/Desktop/Projects/Project Photos/ai_student_dashboard_icon.png",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
        .main {
            background-color: #f8f9fa;
        }
        
        h1, h2, h3 {
            color: #1f4788;
            font-weight: 600;
        }
        
        .metric-card {
            background: linear-gradient(135deg, #1f4788 0%, #3498db 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            margin: 10px 0;
        }
        
        .success-box {
            background: #d4edda;
            border-left: 4px solid #27ae60;
            padding: 15px;
            border-radius: 5px;
            margin: 10px 0;
        }
        
        .warning-box {
            background: #fff3cd;
            border-left: 4px solid #f39c12;
            padding: 15px;
            border-radius: 5px;
            margin: 10px 0;
        }
        
        .danger-box {
            background: #f8d7da;
            border-left: 4px solid #e74c3c;
            padding: 15px;
            border-radius: 5px;
            margin: 10px 0;
        }
        
        .stTabs [data-baseweb="tab-list"] {
            gap: 10px;
        }
        
        .stTabs [data-baseweb="tab"] {
            background-color: #ecf0f1;
            border-radius: 5px 5px 0px 0px;
            color: #1f4788;
            font-weight: 600;
        }
        .metric-card{
            background: linear-gradient(135deg,#ffffff,#f8fafc);
            padding:20px;
            border-radius:18px;
            box-shadow:0 6px 18px rgba(0,0,0,0.08);
            border-top:2px solid;
            transition:0.3s;
            text-align:center;
       }

        .metric-card:hover{
            transform:translateY(-4px);
            box-shadow:0 12px 28px rgba(0,0,0,0.12);
      }

       .metric-title{
            font-size:15px;
            color:#6b7280;
            font-weight:600;
            margin-bottom:8px;
        }

        .metric-value{
            font-size:34px;
            font-weight:800;
            margin-bottom:8px;
        }

       .metric-sub{
           font-size:14px;
           color:#64748b;
        }

        .blue{border-color:#3b82f6;}
        .green{border-color:#10b981;}
        .red{border-color:#ef4444;}
        .purple{border-color:#8b5cf6;}

        .blue .metric-value{color:#2563eb;}
        .green .metric-value{color:#059669;}
        .red .metric-value{color:#dc2626;}
        .purple .metric-value{color:#7c3aed;}
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# LOAD AND PREPARE DATA
# ============================================================================

@st.cache_data
def load_data():
    """Load and prepare the dataset"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "ai_student_impact_dataset.csv")
    df = pd.read_csv(csv_path)
    
    # Create derived features
    df['GPA_Improvement'] = df['Post_Semester_GPA'] - df['Pre_Semester_GPA']
    df['AI_Usage_Category'] = pd.cut(df['Weekly_GenAI_Hours'],
                                      bins=[0, 5, 10, 15, 25, 40],
                                      labels=['Very Low (0-5h)', 'Low (5-10h)', 'Medium (10-15h)',
                                             'High (15-25h)', 'Very High (25-40h)'])
    
    return df

@st.cache_resource
def prepare_ml_data(df):
    """Prepare data for machine learning"""
    ml_df = df.copy()
    
    le_dict = {}
    categorical_cols = ['Major_Category', 'Year_of_Study', 'Primary_Use_Case', 
                       'Prompt_Engineering_Skill', 'Institutional_Policy', 'Burnout_Risk_Level']
    
    for col in categorical_cols:
        le = LabelEncoder()
        ml_df[col + '_encoded'] = le.fit_transform(ml_df[col])
        le_dict[col] = le
    
    return ml_df, le_dict

# Load data
df = load_data()
ml_df, le_dict = prepare_ml_data(df)

# ============================================================================
# SIDEBAR NAVIGATION
# ============================================================================


st.sidebar.markdown(
    """
    <div style="text-align:center; padding:10px 0;">
        <h1 style="color:#1f77b4; margin-bottom:0;">AI Student Impact</h1>
        <p style="color:gray; margin-top:0;">
            AI Impact on Academic Performance, Learning Outcomes, and Burnout Risk: Analytics and Predictive Modeling Dashboard.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.markdown("---")

# =============================================================================
# DATASET SUMMARY
# =============================================================================

st.sidebar.subheader("Dataset Summary")

col1, col2, col3 = st.sidebar.columns(3)

with col1:
    st.markdown("""
    <div style="
        background-color:#f8f9fa;
        padding:10px;
        border-radius:12px;
        text-align:center;
        border-top:2px solid #1f77b4;
        box-shadow:0 2px 8px rgba(0,0,0,0.08);
    ">
        <div style="font-size:12px; color:#6c757d;">Students</div>
        <div style="font-size:30px; font-weight:bold; color:#1f77b4;">50K</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div style="
        background-color:#f8f9fa;
        padding:10px;
        border-radius:12px;
        text-align:center;
        border-top:2px solid #1f77b4;
        box-shadow:0 2px 8px rgba(0,0,0,0.08);
    ">
        <div style="font-size:12px; color:#6c757d;">Features</div>
        <div style="font-size:30px; font-weight:bold; color:#1f77b4;">16</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div style="
        background-color:#f8f9fa;
        padding:10px;
        border-radius:12px;
        text-align:center;
        border-top:2px solid #1f77b4;
        box-shadow:0 2px 8px rgba(0,0,0,0.08);
    ">
        <div style="font-size:12px; color:#6c757d;">Completeness</div>
        <div style="font-size:30px; font-weight:bold; color:#1f77b4;">100%</div>
    </div>
    """, unsafe_allow_html=True)

st.sidebar.success("Clean dataset with no missing values")

st.sidebar.markdown("---")

# =============================================================================
# DASHBOARD FEATURES
# =============================================================================

st.sidebar.subheader("Dashboard Modules")

st.sidebar.markdown("""
- **Dataset Exploration**
- **Advanced Analytics**
- **Machine Learning Models**
- **GPA Prediction Tool**
- **Research Insights**
""")

st.sidebar.markdown("---")
# =============================================================================
# KEY RESEARCH FINDINGS
# =============================================================================

st.sidebar.subheader("Key Findings")

st.sidebar.success("""
**Academic Improvement**

• **87.52%** of students improved their GPA after AI-assisted learning.
""")

st.sidebar.info("""
**Average GPA Gain**

• Mean improvement: **+0.20 GPA points**
""")

st.sidebar.warning("""
**Burnout Risk**

Heavy AI users (25+ hours/week) experienced approximately **83% burnout risk**.
""")

st.sidebar.error("""
**Dependency Risk**

Excessive AI reliance is associated with reduced independent learning and critical thinking.
""")

st.sidebar.markdown("---")

# =============================================================================
# RECOMMENDED AI USAGE
# =============================================================================

st.sidebar.subheader("Recommended Usage")

st.sidebar.markdown("""
**Optimal:** **5–15 hours/week**

Students within this range achieved the strongest academic improvement while maintaining lower burnout and dependency levels.
""")

st.sidebar.progress(0.60)

st.sidebar.caption("Optimal AI engagement window")

st.sidebar.markdown("---")

# =============================================================================
# MACHINE LEARNING
# =============================================================================

st.sidebar.subheader("Machine Learning")

st.sidebar.markdown("""
**Models Included**

- Linear Regression
- Random Forest
- Gradient Boosting
""")

st.sidebar.markdown("---")

# =============================================================================
# QUICK INSIGHTS
# =============================================================================

st.sidebar.markdown("""
<div style="display:flex; align-items:flex-start; margin-bottom:10px;">
    <span style="color:#28a745; font-size:18px; width:22px; flex-shrink:0;">➜</span>
    <span><b>Moderate AI use</b> improves academic performance.</span>
</div>

<div style="display:flex; align-items:flex-start; margin-bottom:10px;">
    <span style="color:#28a745; font-size:18px; width:22px; flex-shrink:0;">➜</span>
    <span><b>Prompt engineering</b> significantly enhances learning effectiveness.</span>
</div>

<div style="display:flex; align-items:flex-start; margin-bottom:10px;">
    <span style="color:#28a745; font-size:18px; width:22px; flex-shrink:0;">➜</span>
    <span><b>AI should support, not replace,</b> critical thinking and independent learning.</span>
</div>

<div style="display:flex; align-items:flex-start;">
    <span style="color:#28a745; font-size:18px; width:22px; flex-shrink:0;">➜</span>
    <span><b>Responsible AI use</b> leads to the best long-term academic outcomes.</span>
</div>
""", unsafe_allow_html=True)

# =============================================================================
# ABOUT
# =============================================================================

st.sidebar.subheader("About")

st.sidebar.caption("""
This dashboard explores the relationship between AI-assisted learning,
academic performance, burnout, and student dependency using machine learning
and interactive analytics.
""")

# ============================================================================
# MAIN DASHBOARD - TABS
# ============================================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Dataset Overview & Exploration",
    "Advanced Analytics",
    "Machine Learning Models",
    "Predictions",
    "Insights"
])

# ============================================================================
# TAB 1: OVERVIEW & DATA EXPLORATION
# ============================================================================

with tab1:
    st.title("Dataset Overview & Exploration")
    
    
    avg_gpa = (df['Post_Semester_GPA'] - df['Pre_Semester_GPA']).mean()
    improved = (df['Post_Semester_GPA'] > df['Pre_Semester_GPA']).sum()/len(df)*100
    avg_skill = df['Skill_Retention_Score'].mean()
    skill_std = df['Skill_Retention_Score'].std()

    burnout_high = (df['Burnout_Risk_Level']=="High").sum()/len(df)*100
    burnout_students = (df['Burnout_Risk_Level']=="High").sum()

    avg_ai = df['Perceived_AI_Dependency'].mean()
    ai_std = df['Perceived_AI_Dependency'].std()

    col1,col2,col3,col4 = st.columns(4)

    with col1:
       st.markdown(f"""
                   <div class="metric-card blue">
                   <div class="metric-title">Avg GPA Imp.</div> 
                   <div class="metric-value">+{avg_gpa:.3f}</div>
                   <div class="metric-sub">{improved:.1f}% Stud. improved</div>
                   <div class="metric-sub" style="color:blue;">9/10 had a positive GPA change</div>
                   </div>""", unsafe_allow_html=True)

    with col2:
       st.markdown(f"""
                   <div class="metric-card green">
                   <div class="metric-title">Avg Skill Retention</div>
                   <div class="metric-value">{avg_skill:.1f}</div>
                   <div class="metric-sub">Std. Dev. ±{skill_std:.1f}</div>
                   <div class="metric-sub" style="color:green;">Retained at ~76%</div>
                   </div>""", unsafe_allow_html=True)

    with col3:
       st.markdown(f"""
                   <div class="metric-card red">
                   <div class="metric-title">High Burnout Risk</div>
                   <div class="metric-value">{burnout_high:.1f}%</div>
                   <div class="metric-sub">{burnout_students:,} students</div>
                   <div class="metric-sub" style="color:red;">1 in 4 at risk</div> 
                   </div>""", unsafe_allow_html=True)

    with col4:
       st.markdown(f"""
                   <div class="metric-card purple">
                   <div class="metric-title">Avg AI Dependency</div>
                   <div class="metric-value">{avg_ai:.1f}</div>
                   <div class="metric-sub">Std. Dev. ±{ai_std:.1f}</div>
                   <div class="metric-sub" style="color:purple;">35% of the max possible dependency</div> 
                   </div>""", unsafe_allow_html=True)

    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("Student Majors: STEM Leads, Arts Trails")
        major_counts = df['Major_Category'].value_counts()
        fig = px.pie(
        values=major_counts.values,
        names=major_counts.index,
        color_discrete_sequence=['#1f4788', '#e74c3c', '#27ae60', '#f39c12', '#3498db'],
        hole=0.3)  # makes it a donut chart, easier to read
        
        fig.update_traces(
           textinfo="percent+label",  # show both % and category
           pull=[0.05]*len(major_counts),  # slight separation for all slices
           marker=dict(line=dict(color="white", width=2))  # clean slice borders
           )

        fig.update_layout(
          showlegend=False,
          font=dict(size=14),
          template="plotly_white",
          height=400)
        st.plotly_chart(fig, use_container_width=True)

    
    with col2:
        st.markdown("Burnout Risk Levels Across Students")
        burnout_order = ['Low','Medium','High']
        burnout_counts = df['Burnout_Risk_Level'].value_counts().reindex(burnout_order)

         # Calculate percentages
        burnout_percent = (burnout_counts / burnout_counts.sum() * 100).round(1)

        fig = go.Figure()
        fig.add_trace(go.Bar(
           x=burnout_counts.index,
           y=burnout_counts.values,
           marker_color=['#27ae60', '#f39c12', '#e74c3c'],  # green, orange, red
           text=[f"{p}%" for p in burnout_percent],          # show percentages
           textposition="outside"))
        
        fig.update_layout(
           xaxis_title="Burnout Risk",
           yaxis_title="Number of Students",
           bargap=0.2,
           template="plotly_white",
           showlegend=False,
           height=400,
           margin=dict(l=30, r=20, t=40, b=30))

        st.plotly_chart(fig, use_container_width=True)
    
    with col3:
        st.markdown("Graduate and Senior Students Show Greatest GPA Gains")
        # Calculate average improvement by year of study
        gpa_trend = df.groupby('Year_of_Study').apply(
           lambda x: (x['Post_Semester_GPA'] - x['Pre_Semester_GPA']).mean()
           ).reset_index(name='Avg_Improvement')
        
        # Convert averages to percentages of the maximum
        gpa_percent = (gpa_trend['Avg_Improvement'] / gpa_trend['Avg_Improvement'].sum() * 100).round(1)

        # Build lollipop chart
        fig = go.Figure()

        # Add stems (lines from 0 to value)
        fig.add_trace(go.Scatter(
           x=gpa_trend['Year_of_Study'],
           y=gpa_trend['Avg_Improvement'],
           mode='lines',
           line=dict(color='lightblue', width=4),
           showlegend=False))

         # Add dots (values at the end of stems)
        fig.add_trace(go.Scatter(
           x=gpa_trend['Year_of_Study'],
           y=gpa_trend['Avg_Improvement'],
           mode='markers+text',
           marker=dict(size=12, color='darkblue'),
           text=[f"{val:.1f}%" for val in gpa_percent],  # show % labels
           textposition="top center",
           showlegend=False)) 
        fig.update_layout(
           title="",
           title_x=0.5,
           xaxis_title="Year of Study",
           yaxis_title="Average GPA Improvement",
           template="plotly_white",
           height=400,
           margin=dict(l=30, r=20, t=40, b=30))
        
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
        
    with col1:
        st.markdown("Distribution of Skill Retention Scores by Tool Diversity")

        # Map numeric levels to descriptive names
        diversity_map = {
           1: "Minimal Use",
           2: "Limited Use",
           3: "Moderate Use",
           4: "Broad Use",
           5: "Extensive Use"}

        # Define colors for each level
        colors = {
           1: "red",
           2: "orange",
           3: "yellowgreen",
           4: "blue",
           5: "purple"}

        fig = go.Figure()

        # Add box plots for each Tool Diversity level
        for level, label in diversity_map.items():
            subset = df[df['Tool_Diversity'] == level]
            fig.add_trace(go.Box(
                x=[level]*len(subset),  # numeric x-axis
                y=subset['Skill_Retention_Score'],
                name=label,             # legend shows descriptive label
        boxmean="sd",
        marker=dict(color=colors[level]),
        line=dict(width=2)))

        # Layout refinements
        fig.update_layout(
           xaxis=dict(
              title="Tool Diversity (Numeric Levels)",
              tickmode="array",
              tickvals=[1, 2, 3, 4, 5],
              ticktext=[1, 2, 3, 4, 5]  # keep numbers on axis
            ),
            yaxis_title="Skill Retention Score",
            template="plotly_white",
            height=450,
            margin=dict(l=30, r=20, t=40, b=30))

        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("AI Dependancy Scores")
        
        ai_burnout = (df.groupby("Burnout_Risk_Level", sort=False)["Perceived_AI_Dependency"].mean()
                      .reindex(["Low", "Medium", "High"]))

        # Convert averages to percentages of the maximum
        ai_percent = (ai_burnout / ai_burnout.sum() * 100).round(1)

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=["Low", "Medium", "High"],
            y=ai_burnout.values,  # keep actual averages for bar height
            marker_color=["#27ae60", "#f39c12", "#e74c3c"],
            text=[f"{p}%" for p in ai_percent],  # show % labels
            textposition="outside"))

        fig.update_layout(
            showlegend=False,
            xaxis_title="Burnout Risk Level",
            yaxis_title="Average AI Dependency",
            height=400,
            bargap=0.2,
            margin=dict(l=30, r=20, t=40, b=30),
            template="plotly_white")

        st.plotly_chart(fig, use_container_width=True)

    with col3:
        # ==========================================================
        # GPA Difference
        # ==========================================================
        df["GPA_Difference"] = (
            df["Post_Semester_GPA"] -df["Pre_Semester_GPA"])

        # D'Agostino-Pearson Normality Test
        stat, p = normaltest(df["GPA_Difference"])
        decision = (
            "Normal Distribution (Fail to Reject H₀)"
            if p > 0.05
            else "Non-Normal Distribution (Reject H₀)")

# ==========================================================
# Histogram
# ==========================================================

        fig = go.Figure()

        fig.add_trace(go.Histogram(
            x=df["GPA_Difference"],
            nbinsx=40,
            marker=dict(
                color="#2E86C1",
                line=dict(color="white", width=1)),
            opacity=0.90,
            name="Difference Scores"))

# Mean line
        fig.add_vline(
            x=df["GPA_Difference"].mean(),
            line_color="#E74C3C",
            line_dash="dash",
            line_width=3)

# ==========================================================
# Statistics Box
# ==========================================================

        fig.add_annotation(
            x=0.98,
            y=0.98,
            xref="paper",
            yref="paper",
            xanchor="right",
            yanchor="top",
            align="left",
            showarrow=False,
            bordercolor="#1B2631",
            borderwidth=2,
            borderpad=8,
            bgcolor="rgba(255,255,255,0.95)",
            font=dict(size=13, color="#1B2631"),
            text=(
                "<b>D'Agostino-Pearson Test</b><br><br>"
                f"<b>Statistic:</b> {stat:.3f}<br>"
                f"<b>P-value:</b> {p:.4g}<br><br>"
                f"<b>Decision:</b><br>{decision}"))

# ==========================================================
# Layout
# ==========================================================

        fig.update_layout(
            title=dict(
                text="<b>Distribution of GPA Difference Scores (Post − Pre)</b>",
                x=0.5,
                xanchor="center",
                font=dict(size=22, color="#1B2631")),
            template="plotly_white",
            height=450,
            bargap=0.08,
            xaxis=dict(
                title="<b>GPA Difference (Post − Pre)</b>",
                title_font=dict(size=15),
                tickfont=dict(size=12)),
            yaxis=dict(
                title="<b>Frequency</b>",
                title_font=dict(size=15),
                tickfont=dict(size=12)))
        st.plotly_chart(fig, use_container_width=True)
    
    variables = [
            ("Weekly_GenAI_Hours", "Weekly GenAI Hours", "#2E86C1"),
            ("Traditional_Study_Hours", "Traditional Study Hours", "#27AE60"),
            ("Skill_Retention_Score", "Skill Retention Score", "#E67E22")]
        
    fig, axes = plt.subplots(1, 3, figsize=(18, 8))
        
    for ax, (col, title, color) in zip(axes, variables):
            
            data = df[col].dropna()
            
            # Mean and standard deviation
            mu = data.mean()
            sigma = data.std()

           # Normality test
            stat, p = normaltest(data)

           # Histogram
            ax.hist(
                data,
                bins=30,
                density=True,
                color=color,
                alpha=0.75,
                edgecolor="black",
                linewidth=0.8,
                label="Observed Distribution")

           # Normal distribution curve
            x = np.linspace(data.min(), data.max(), 500)
            y = norm.pdf(x, mu, sigma)

            ax.plot(
                x,
                y,
                color="#C0392B",
                linewidth=3,
                label="Normal Distribution")

          # Titles
            ax.set_title(
                title,
                fontsize=15,
                fontweight="bold",
                color="#1B2631",
                pad=12)

            ax.set_xlabel(
               title,
               fontsize=12,
               fontweight="bold",
               color="#1B2631")

            ax.set_ylabel(
                "Density",
                fontsize=12,
                fontweight="bold",
                color="#1B2631")

           # Tick formatting
            ax.tick_params(labelsize=10)

            for tick in ax.get_xticklabels():
                tick.set_fontweight("bold")

            for tick in ax.get_yticklabels():
                tick.set_fontweight("bold")

            ax.grid(True, linestyle="--", alpha=0.30)

            # Normality test annotation
            decision = "Normal" if p > 0.05 else "Not Normal"

            ax.text(
                0.98,
                0.96,
                f"D'Agostino K² = {stat:.2f}\n"
                f"p = {'<0.001' if p < 0.001 else f'{p:.3f}'}\n"
                f"{decision}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=10,
                fontweight="bold",
                bbox=dict(
                    facecolor="white",
                    edgecolor="gray",
                    alpha=0.9,
                    boxstyle="round"))

            ax.legend(frameon=False)

    fig.suptitle(
            "Histogram with Fitted Normal Distribution Curves for Continuous Variables",
            fontsize=20,
            fontweight="bold",
            color="#1B2631",
            y=1.03)

    plt.tight_layout()

    st.pyplot(fig)
     

    st.markdown("---")
    
    st.subheader("Raw Data Exploration")

    col1, col2 = st.columns(2)

    with col1:
      majors = df['Major_Category'].unique().tolist()
      filter_major = st.multiselect(
         "Filter by Major",
         ["All"] + majors,
         default=["All"]
     )

    with col2:
      burnout_levels = ['Low', 'Medium', 'High']
      filter_burnout = st.multiselect(
         "Filter by Burnout Risk",
         ["All"] + burnout_levels,
         default=["All"]
     )

    # Apply filters
    if "All" in filter_major:
     selected_majors = majors
    else:
     selected_majors = filter_major

    if "All" in filter_burnout:
     selected_burnout = burnout_levels
    else:
     selected_burnout = filter_burnout

    filtered_df = df[
         (df['Major_Category'].isin(selected_majors)) &
         (df['Burnout_Risk_Level'].isin(selected_burnout))
]

    st.dataframe(
     filtered_df[['Student_ID',
     'Major_Category', 'Year_of_Study',	'Pre_Semester_GPA',	
     'Weekly_GenAI_Hours',	'Primary_Use_Case',	'Prompt_Engineering_Skill',
     'Tool_Diversity','Paid_Subscription','Traditional_Study_Hours',
     'Perceived_AI_Dependency','Institutional_Policy','Anxiety_Level_During_Exams',
     'Post_Semester_GPA','Skill_Retention_Score','Burnout_Risk_Level']].head(100),
     use_container_width=True
)


# ========================================================================
# FOOTER
# ========================================================================
    
st.markdown("""
    <div style="text-align: center; color: #666; padding: 20px 0; border-top: 1px solid #e0e0e0; margin-top: 30px;">
        <p><strong>AI Student Impact Analytics Dashboard</strong> | <em>Evidence-Based Insights for Stakeholders</em></p>
        <p style="font-size: 0.9em;">Dataset: 50,000 students | 16 variables | ML models with real-time predictions | Powered by regression & classification frameworks</p>
        <p style="font-size: 0.85em; color: #999;">Recommendations grounded in correlation analysis, PEARSON r*** (p < 0.001), feature importance matrices, and 50,000-student empirical validation.</p>
    </div>
    """, unsafe_allow_html=True)
    


# ============================================================================
# TAB 2: ANALYTICS & VISUALIZATIONS
# ============================================================================

with tab2:
    st.title("Advanced Analytics")

    # Create subtabs
    subtab1, subtab2, subtab3, subtab4, subtab5 = st.tabs([
        "Academic Performance Analysis",
        "AI Usage Patterns & Behavior",
        "Burnout Risk & Mental Health",
        "Skill Retention & Learning Outcomes",
        "Stratified Analysis"

    ])

    # ------------------------------------------------------------------------
    # 1. Academic Performance Analysis
    # ------------------------------------------------------------------------
    
    with subtab1:
        st.subheader("GPA Impact Overview")
        col1, col2 = st.columns(2)
        with col1:
            # Long-format dataframe
            gpa_long = pd.DataFrame({
                "Semester": ["Pre Semester GPA"] * len(df) + ["Post Semester GPA"] * len(df),
                "GPA": pd.concat(
                    [df["Pre_Semester_GPA"], df["Post_Semester_GPA"]],
                    ignore_index=True
                    )})
            # Calculate descriptive statistics
            stats = (
                gpa_long.groupby("Semester")["GPA"]
                .agg(["mean", "std"])
                .reset_index())
            # Create boxplot
            fig = px.box(
                gpa_long,x="Semester",y="GPA",color="Semester",
                color_discrete_map={"Pre Semester GPA": "#EDB21B",
                                    "Post Semester GPA": "#1BE5EC"},
                                    points="outliers",
                                    notched=True,
                                    title="<b>Pre- vs. Post-Semester GPA Distribution</b>")
            # Show mean
            fig.update_traces(
                boxmean=True,
                width=0.55,
                marker=dict(size=4))
            
            # Add Mean ± SD labels
            for _, row in stats.iterrows():
                fig.add_annotation(x=row["Semester"],
                                   y=row["mean"] + row["std"] + 0.03,
                                   text=f"<b>Mean ± SD</b><br>{row['mean']:.3f} ± {row['std']:.3f}",
                                   showarrow=False,
                                   bgcolor="rgba(255,255,255,0.85)",
                                   bordercolor="gray",
                                   borderwidth=1,
                                   borderpad=4,
                                   font=dict(size=12))
            fig.update_layout(
                template="plotly_white",
                height=400,
                showlegend=False,
                title=dict(
                    text="<b>Pre- vs. Post-Semester GPA Distribution</b>",
                    x=0.5,
                    xanchor="center",
                    y=0.97,
                    yanchor="top",
                    font=dict(size=20)),
                xaxis_title="<b>Assessment Period</b>",
                yaxis_title="<b>Grade Point Average (GPA)</b>",
                font=dict(size=13),
                plot_bgcolor="#FAFAFA",
                paper_bgcolor="white",
                margin=dict(l=40, r=40, t=80, b=40))
            fig.update_xaxes(
                tickfont=dict(size=13, family="Arial Black"))
            fig.update_yaxes(
                tickfont=dict(size=12, family="Arial Black"),
                range=[
                    min(gpa_long["GPA"]) - 0.1,
                    max(gpa_long["GPA"]) + 0.15])
            st.plotly_chart(fig, use_container_width=True)

            t_stat, p_value = ttest_rel(
                df["Pre_Semester_GPA"],
                df["Post_Semester_GPA"])
            print(f"T-statistic: {t_stat:.3f}")
            print(f"P-value: {p_value:.6e}")
            # Equivalent F statistic
            F_stat = t_stat ** 2
            print(f"Equivalent F-statistic: {F_stat:.3f}")

            decision = (
                "Mean Difference is Statistically Significant"
                if p_value < 0.05
                else "Mean Difference is Not Statistically Significant")
            st.markdown(f"""
                        <table style="
                        width:100%;
                        border-collapse:collapse;
                        font-size:16px;
                        border:2px solid #ddd;">
                        <thead>
                        <tr style="background-color:#f5f5f5;"> 
                        <th style="padding:2px; border:2px solid #ddd; width:40%; text-align:left;">Measure</th>
                        <th style="padding:2px; border:2px solid #ddd; width:60%; text-align:left;">Value</th>
                        </tr>
                        </thead>
                        <tbody>
                        <tr>
                        <td style="padding:2px; border:2px solid #ddd;"><b>T-statistic</b></td>
                        <td style="padding:2px; border:2px solid #ddd;">{t_stat:.3f}</td>
                        </tr>
                        <tr>
                        <td style="padding:2px; border:2px solid #ddd;"><b>Equivalent F-statistic</b></td>
                        <td style="padding:2px; border:2px solid #ddd;">{F_stat:.3f}</td>
                        </tr>
                        <tr>
                        <td style="padding:2px; border:2px solid #ddd;"><b>P-value</b></td>
                        <td style="padding:2px; border:2px solid #ddd;">
                        {"&lt; 0.001" if p_value < 0.001 else f"{p_value:.4f}"}
                        </td>
                        </tr>
                        <tr>
                        <td style="padding:2px; border:2px solid #ddd;"><b>Decision</b></td>
                        <td style="
                        padding:2px;
                        border:2px solid #ddd;
                        white-space:normal;
                        word-wrap:break-word;
                        font-weight:bold;
                        color:{'#28a745' if p_value < 0.05 else '#dc3545'};">
                        {decision}
                        </td>
                        </tr>
                        </tbody></table>
                        """, unsafe_allow_html=True)
        
        with col2:
            summary = pd.DataFrame({
                "Metric": [
                    "Mean",
                    "Std Dev",
                    "Median",
                    "Min-Max Range",
                    "Students Improved"],
                "Pre-Semester GPA": [
                    f"{df['Pre_Semester_GPA'].mean():.3f}",
                    f"{df['Pre_Semester_GPA'].std():.3f}",
                    f"{df['Pre_Semester_GPA'].median():.3f}",
                    f"{df['Pre_Semester_GPA'].min():.1f} - {df['Pre_Semester_GPA'].max():.1f}",
                    "-"],
                "Post-Semester GPA": [
                    f"{df['Post_Semester_GPA'].mean():.3f}",
                    f"{df['Post_Semester_GPA'].std():.3f}",
                    f"{df['Post_Semester_GPA'].median():.3f}",
                    f"{df['Post_Semester_GPA'].min():.1f} - {df['Post_Semester_GPA'].max():.1f}",
                    f"{(df['Post_Semester_GPA'] > df['Pre_Semester_GPA']).mean()*100:.2f}%"]})
            st.dataframe(summary, use_container_width=True, hide_index=True)
        
            # ===============================================
            # Distribution of Student Outcomes
            # ===============================================
            

            gpa_change = df["Post_Semester_GPA"] - df["Pre_Semester_GPA"]
            improved = (gpa_change > 0).sum()
            declined = (gpa_change < 0).sum()
            unchanged = (gpa_change == 0).sum()
            total = len(df)
            improved_pct = improved / total * 100
            declined_pct = declined / total * 100
            unchanged_pct = unchanged / total * 100
            avg_gain = gpa_change[gpa_change > 0].mean()
            avg_loss = gpa_change[gpa_change < 0].mean()
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=["Improved", "Declined", "Unchanged"],
                y=[improved, declined, unchanged],
                orientation="v",
                marker_color=["#2ECC71", "#E74C3C", "#95A5A6"],
            text=[
                f"{improved_pct:.2f}%<br>ΔGPA: +{avg_gain:.3f}",
                f"{declined_pct:.2f}%<br>ΔGPA: {avg_loss:.3f}",
                f"{unchanged_pct:.2f}%<br>ΔGPA: 0.000"],
            textposition=["inside", "outside", "outside"],  # different per bar
            customdata=[
                [improved_pct, avg_gain],
                [declined_pct, avg_loss],
                [unchanged_pct, 0]],
            hovertemplate=
            "<b>%{y}</b><br>" +
            "Students: %{x:,}<br>" +
            "Percentage: %{customdata[0]:.2f}%<br>" +
            "Average GPA Change: %{customdata[1]:+.3f}" +
            "<extra></extra>"))
            fig.update_layout(
                title="Distribution of Student Outcomes",
                xaxis_title="",
                yaxis_title="Number of Students",
                showlegend=False,
                height=400,
                template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        st.subheader("Academic Performance Trends by Major and Year of Study")
        col1, col2 = st.columns(2)
        with col1:
            # Calculate average GPA by major from the dataset
            major_perf = (
                df.groupby("Major_Category", observed=True)
                .agg(
                    Pre_GPA=("Pre_Semester_GPA", "mean"),
                    Post_GPA=("Post_Semester_GPA", "mean"))
                    .reset_index()
                    .rename(columns={"Major_Category": "Major"}))
            
            # GPA improvement
            major_perf["Change"] = major_perf["Post_GPA"] - major_perf["Pre_GPA"]
            fig = go.Figure()

            # Pre-semester GPA
            fig.add_trace(
                go.Bar(
                    x=major_perf["Major"],
                    y=major_perf["Pre_GPA"],
                    name="Pre-Semester GPA",
                    marker_color="#9AA5B1"      # Professional slate gray
                    ))
            
            # Post-semester GPA
            fig.add_trace(
                go.Bar(
                    x=major_perf["Major"],
                    y=major_perf["Post_GPA"],
                    name="Post-Semester GPA",
                    marker_color="#1565C0",
                    text=[f"<b>+{c:.3f}</b>" for c in major_perf["Change"]],
                    textposition="outside",
                    textfont=dict(size=12, color="black")))
                 
            fig.update_layout(
                    title=dict(
                        text="<b>Academic Performance Improved Across All Major Disciplines<br>"
                        "Average Pre- and Post-Semester GPA by Major Category</b>",
                        x=0.5,
                        xanchor="center",
                        font=dict(size=20)
                    ),
                    barmode="group",
                    xaxis_title="<b>Major Category</b>",
                    yaxis_title="<b>Average GPA</b>",
                    yaxis=dict(range=[3.0, 3.5]),
                    height=400,
                    template="plotly_white",
                    plot_bgcolor="#F8FAFC",
                    paper_bgcolor="white",
                    legend=dict(
                        orientation="h",
                        y=1.08,
                        x=0.5,
                        xanchor="center",
                        font=dict(size=12)),)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
           # ============================================================================
           # # GPA PERFORMANCE BY YEAR OF STUDY
           # # ============================================================================
           year_perf = (
               df.groupby("Year_of_Study", observed=True)
               .agg(
                   Students=("Student_ID", "count"),
                   Pre_GPA=("Pre_Semester_GPA", "mean"),
                   Post_GPA=("Post_Semester_GPA", "mean"),
                   Improved=(
                       "Post_Semester_GPA",
                       lambda x: (
                           x > df.loc[x.index, "Pre_Semester_GPA"]
                           ).mean() * 100))
                .reset_index()
                .rename(columns={
                    "Year_of_Study": "Year",
                    "Improved": "Improvement"}))
                    
                # Preserve logical ordering
           order = ["Freshman", "Sophomore", "Junior", "Senior", "Graduate"]
           year_perf["Year"] = pd.Categorical(
               year_perf["Year"],
               categories=order,
               ordered=True)
               
           year_perf = year_perf.sort_values("Year")
           
           fig = make_subplots(specs=[[{"secondary_y": True}]])

# ------------------------------------------------------------------
# Pre GPA
# ------------------------------------------------------------------
           fig.add_trace(
               go.Bar(
                   x=year_perf["Year"],
                   y=year_perf["Pre_GPA"],
                   name="Pre-Semester GPA",
                   marker_color="#9AA5B1",
                   text=[f"<b>{x:.3f}</b>" for x in year_perf["Pre_GPA"]],
                   textposition="outside",),
                   secondary_y=False)

# ------------------------------------------------------------------
# Post GPA
# ------------------------------------------------------------------
           fig.add_trace(
               go.Bar(
                   x=year_perf["Year"],
                   y=year_perf["Post_GPA"],
                   name="Post-Semester GPA",
                   marker_color="#1565C0",
                   text=[f"<b>{x:.3f}</b>" for x in year_perf["Post_GPA"]],
                   textposition="outside",),
                   secondary_y=False)

# ------------------------------------------------------------------
# % Improved
# ------------------------------------------------------------------
           fig.add_trace(
               go.Scatter(
                   x=year_perf["Year"],
                   y=year_perf["Improvement"],
                   mode="lines+markers+text",
                   name="Students Improved (%)",
                   line=dict(color="#E74C3C", width=1.5, dash="dot"),
                   marker=dict(size=10),
                   text=[f"<b>{x:.1f}%</b>" for x in year_perf["Improvement"]],
                   textposition="top center",
                   textfont=dict(
                      color="#E74C3C",   # Text color
                      size=11,family="Arial Black")),secondary_y=True)

# ------------------------------------------------------------------
# Student count annotations
# ------------------------------------------------------------------
           for _, row in year_perf.iterrows():
               fig.add_annotation(
                   x=row["Year"],
                   y=row["Post_GPA"] + 0.12,
                   text=f"<b>n={row['Students']:,}</b>",
                   showarrow=False,
                   font=dict(size=11, color="#F392DD"))

           fig.update_layout(
               title=dict(
                   text="<b>Academic Performance Improves Consistently <br> Across All Years of Study</b>",
                   x=0.5,
                   xanchor="center",
                   font=dict(size=20)),
                barmode="group",
                template="plotly_white",
                height=400,
                legend=dict(
                    orientation="h",
                    y=1.0,
                    x=0.5,
                    xanchor="center"),)

           fig.update_yaxes(
               title_text="<b>Average GPA</b>",
               secondary_y=False,
               range=[
                   year_perf["Pre_GPA"].min() - 0.2,
                   year_perf["Post_GPA"].max() + 0.3])

           fig.update_yaxes(
               title_text="<b>Students Improved (%)</b>",
               secondary_y=True,
               range=[
                   year_perf["Improvement"].min() - 2,
                   year_perf["Improvement"].max() + 2
               ])

           st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        # ==========================================
        # Pearson Correlation Analysis with Significance
        # ==========================================

        corr_vars = [
            "Pre_Semester_GPA",
            "Skill_Retention_Score",
            "Traditional_Study_Hours",
            "Tool_Diversity",
            "Perceived_AI_Dependency",
            "Anxiety_Level_During_Exams",
            "Weekly_GenAI_Hours",
            "Paid_Subscription"]
        
        df_corr = df.copy()

        # Convert subscription to numeric
        if df_corr["Paid_Subscription"].dtype == "object":
            df_corr["Paid_Subscription"] = (
                df_corr["Paid_Subscription"]
                .astype(str)
                .str.upper()
                .map({"YES":1, "NO":0, "TRUE":1, "FALSE":0}))

        results = []

        for var in corr_vars:
            temp = df_corr[[var, "Post_Semester_GPA"]].dropna()
            r, p = pearsonr(temp[var], temp["Post_Semester_GPA"])
            if p < 0.001:
                sig = "***"
            elif p < 0.01:
                sig = "**"
            elif p < 0.05:
                sig = "*"
            else:
                sig = ""

            results.append({
                "Variable": var.replace("_", " "),
                "r": r,
                "p": p,
                "sig": sig})

        corr_df = (
            pd.DataFrame(results).sort_values("r")
)

# ----------------------------------------------------------
# Colors
# ----------------------------------------------------------

        colors = []
        for r in corr_df["r"]:
            if r >= 0.70:
                colors.append("#006D2C")      # Very strong
            elif r >= 0.30:
                colors.append("#2ECC71")      # Moderate
            elif r >= 0.10:
                colors.append("#82E0AA")      # Weak
            elif r >= 0:
                colors.append("#D5F5E3")      # Very weak
            else:
                colors.append("#E74C3C")      # Negative

# ==========================================================
# Plot
# ==========================================================

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
            x=corr_df["r"],
            y=corr_df["Variable"],
            orientation="h",
            marker=dict(
                color=colors,
                line=dict(color="black", width=0.6)),
            hovertemplate=
            "<b>%{y}</b><br>" +
            "Pearson r: <b>%{x:.3f}</b><br>" +
            "p-value: %{customdata[0]:.4g}<br>" +
            "Significance: %{customdata[1]}" +
            "<extra></extra>",
            customdata=np.stack(
                (corr_df["p"], corr_df["sig"]),
                axis=-1)))

# ----------------------------------------------------------
# Correlation labels
# ----------------------------------------------------------

        for _, row in corr_df.iterrows():

         fig.add_annotation(
           x=row["r"] + 0.02 if row["r"] >= 0 else row["r"] - 0.02,
           y=row["Variable"],
           text=f"<b>{row['r']:.3f}{row['sig']}</b>",
           showarrow=False,
           xanchor="left" if row["r"] >= 0 else "right",
           font=dict(
             size=12,
             color="#1B2631"))

# Zero line
        fig.add_vline(
            x=0,
            line_dash="dash",
            line_width=2,
            line_color="black")

# ==========================================================
# Layout
# ==========================================================

        fig.update_layout(
            title=dict(
                text="<b>Pearson Correlations with Post-Semester GPA</b>",
                x=0.5,
                xanchor="center",
                font=dict(
                   size=22,
                   color="#1B2631")),

            template="plotly_white",
            height=560,
            margin=dict(
               l=240,
               r=70,
               t=80,
               b=60),
            showlegend=False,

            xaxis=dict(
                title="<b>Pearson Correlation Coefficient (r)</b>",
                title_font=dict(size=15),
                tickfont=dict(size=12, family="Arial Black"),
                   range=[-0.1, 1.0],
            zeroline=False),

            yaxis=dict(
                title="",
                tickfont=dict(size=12, family="Arial Black")))
        
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        # ==========================================================
        # Spearman Rank Correlation Analysis
        # ==========================================================
        corr_vars = [
            "Pre_Semester_GPA",
            "Skill_Retention_Score",
            "Traditional_Study_Hours",
            "Tool_Diversity",
            "Perceived_AI_Dependency",
            "Anxiety_Level_During_Exams",
            "Weekly_GenAI_Hours",
            "Paid_Subscription"]
        
        df_corr = df.copy()

        # Convert subscription to numeric
        if df_corr["Paid_Subscription"].dtype == "object":
            df_corr["Paid_Subscription"] = (
                df_corr["Paid_Subscription"]
                .astype(str)
                .str.upper()
                .map({"YES":1, "NO":0, "TRUE":1, "FALSE":0})
                )
        results = []
        for var in corr_vars:
                temp = df_corr[[var, "Post_Semester_GPA"]].dropna()
                rho, p = spearmanr(
                    temp[var],
                    temp["Post_Semester_GPA"])
                if p < 0.001:
                    sig = "***"
                elif p < 0.01:
                    sig = "**"
                elif p < 0.05:
                    sig = "*"
                else:
                    sig = ""
                results.append({
                    "Variable": var.replace("_", " "),
                    "rho": rho,
                    "p": p,
                    "sig": sig})
        corr_df = (
                    pd.DataFrame(results)
                    .sort_values("rho"))

# ==========================================================
# Colors
# ==========================================================

        colors = []
        for rho in corr_df["rho"]:
            if rho >= 0.30:
                colors.append("#2ECC71")      # Strong positive
            elif rho >= 0.10:
                colors.append("#82E0AA")      # Moderate positive
            elif rho >= 0:
                colors.append("#AED6F1")      # Weak positive
            else:
                colors.append("#E74C3C")      # Negative

# ==========================================================
# Plot
# ==========================================================

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=corr_df["rho"],
            y=corr_df["Variable"],
            orientation="h",
            marker_color=colors,
            customdata=np.stack(
                (corr_df["p"], corr_df["sig"]),
                axis=-1),
            
            hovertemplate=
            "<b>%{y}</b><br>"
            "Spearman ρ: %{x:.3f}<br>"
            "p-value: %{customdata[0]:.4g}<br>"
            "Significance: %{customdata[1]}"
            "<extra></extra>"))

# Labels
        for _, row in corr_df.iterrows():

         fig.add_annotation(
             x=row["rho"] + 0.015 if row["rho"] >= 0 else row["rho"] - 0.015,
             y=row["Variable"],
             text=f"<b>ρ={row['rho']:.3f}{row['sig']}</b>",
             showarrow=False,
             xanchor="left" if row["rho"] >= 0 else "right",
             font=dict(size=11, color="#2C3E50"))

        fig.add_vline(
             x=0,
             line_dash="dash",
             line_color="black",
             line_width=2)

        fig.update_layout(
            title=dict(
                text="<b>Spearman Rank Correlations with Post-Semester GPA</b>",
                x=0.5,
                font=dict(size=20, color="#1B2631")),
            template="plotly_white",
            height=500,
            showlegend=False,
            margin=dict(l=220, r=90),
            xaxis=dict(
                title="<b>Spearman Rank Correlation Coefficient (ρ)</b>",
                title_font=dict(size=14, color="#1B2631"),
                tickfont=dict(size=11, family="Arial Black")),
            yaxis=dict(
                title="",
                tickfont=dict(size=11, family="Arial Black")))
        st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------------------------------------
    # 2. AI Usage Patterns & Behavior
    # ------------------------------------------------------------------------
    with subtab2:
        st.subheader("Usage Intensity Distribution")
        st.markdown("")
        col1, col2 = st.columns(2)

        with col1:
           # ============================================================================
           # # Usage Intensity Distribution
           # # ============================================================================
           bins = [0, 5, 10, 15, 25, 40]
           labels = ["0–5 hrs", "5–10 hrs", "10–15 hrs", "15–25 hrs", "25–40 hrs"]
           
           df["Usage_Category"] = pd.cut(
               df["Weekly_GenAI_Hours"],
               bins=bins,
               labels=labels,
               include_lowest=True)
           
           usage = (
               df.groupby("Usage_Category", observed=True)
               .agg(
                   Students=("Student_ID", "count"),
                   GPA=("Post_Semester_GPA", "mean"),
                   Retention=("Skill_Retention_Score", "mean")
                   ).reset_index())
           usage["Percentage"] = usage["Students"] / usage["Students"].sum() * 100
           
           fig = make_subplots(specs=[[{"secondary_y": True}]])
           
           # ------------------------------------------------------------------
           # # Student Distribution
           # # ------------------------------------------------------------------
           fig.add_trace(
               go.Bar(
                   x=usage["Usage_Category"],
                   y=usage["Students"],
                   name="Students",
                   marker=dict(
                       color="#3680CE",
                       line=dict(color="#2C3E50", width=1.5)),
                       text=[
                           f"<b>{s:,}<br>({p:.1f}%)</b>"
                           for s, p in zip(usage["Students"], usage["Percentage"])],
                    textposition=["inside", "outside", "outside", "outside", "outside"],
                    textfont=dict(color=["white", "#233F3B", "#233F3B", "#233F3B", "#233F3B"],size=11),
                    hovertemplate=
                    "<b>%{x}</b><br>" +
                    "Students: %{y:,}<br>" +
                    "Percentage: %{customdata:.1f}%<extra></extra>",
                    customdata=usage["Percentage"]),secondary_y=False)

           # ------------------------------------------------------------------
           # GPA
           # ------------------------------------------------------------------

           fig.add_trace(
               go.Scatter(
                   x=usage["Usage_Category"],
                   y=usage["GPA"],
                   mode="lines+markers+text",
                   name="Average GPA",
                   line=dict(color="#27AE60", width=3),
                   marker=dict(size=9),
                   text=[f"<b>{g:.3f}</b>" for g in usage["GPA"]],
                   textposition="top center",
                   textfont=dict(
                       color="#145A32",
                       size=12,
                       family="Arial Black")
                    ),secondary_y=True)

           # ------------------------------------------------------------------
           # Skill Retention
           # ------------------------------------------------------------------

           fig.add_trace(
               go.Scatter(
                   x=usage["Usage_Category"],
                   y=usage["Retention"],
                   mode="lines+markers+text",
                   name="Skill Retention",
                   line=dict(color="#E74C3C", width=3, dash="dash"),
                   marker=dict(size=9),
                   text=[f"<b>{r:.1f}</b>" for r in usage["Retention"]],
                   textposition="bottom center",
                   textfont=dict(
                       color="#922B21",
                       size=12,
                       family="Arial Black")
                    ),secondary_y=True)

           # ------------------------------------------------------------------
           # Layout
           # ------------------------------------------------------------------

           fig.update_yaxes(
               title="<b>Number of Students</b>",
               secondary_y=False,
               title_font=dict(size=14, color="#2C3E50"),
               tickfont=dict(size=11))
           
           fig.update_yaxes(
               title="<b>Average GPA / Skill Retention</b>",
               secondary_y=True,
               title_font=dict(size=14, color="#2C3E50"),
               tickfont=dict(size=11))
           
           fig.update_xaxes(
               title="<b>Weekly GenAI Usage</b>",
               title_font=dict(size=14, color="#2C3E50"),
               tickfont=dict(size=12, family="Arial Black"))
           
           fig.update_layout(
               title=dict(
                   text="<b>Distribution of Students Across Weekly GenAI Usage Levels</b>",
                   x=0.5,
                   xanchor="center",
                   font=dict(
                       size=20,
                       color="#1B2631")),
                template="plotly_white",
                height=450,
                bargap=0.22,
                legend=dict(
                        orientation="h",
                        y=1.10,
                        x=0.5,
                        xanchor="center",
                        font=dict(size=12)))
           
           st.plotly_chart(fig, use_container_width=True)
    
        with col2:
            # Percentage of students by use case
            use_cases = (
                df.groupby("Primary_Use_Case")
                .agg(
                    Students=("Student_ID", "count"),
                    Primary_Discipline=("Major_Category", lambda x: x.mode().iat[0]))
                    .reset_index())
            
            use_cases["Percentage"] = (
                use_cases["Students"] / len(df) * 100)
            
            # Learning impact classification
            impact_map = {
                "Debugging/Troubleshooting": "High",
                "Ideation/Brainstorming": "High",
                "Copywriting/Drafting": "Moderate",
                "Summarizing/Reading": "Moderate",
                "Direct Answer Generation": "Low"}
            
            use_cases["Impact"] = (
                use_cases["Primary_Use_Case"]
                .map(impact_map)
                .fillna("Moderate")
                )
            
            # Sort from highest percentage
            use_cases = use_cases.sort_values(
                "Percentage",
                ascending=True)
            
            color_map = {
                "High": "#2ECC71",
                "Moderate": "#F39C12",
                "Low": "#E74C3C"
                }
            
            fig = go.Figure()
            # Horizontal stems
            for _, row in use_cases.iterrows():
             fig.add_trace(go.Scatter(
                x=[0, row["Percentage"]],
                y=[row["Primary_Use_Case"], row["Primary_Use_Case"]], 
                mode="lines",line=dict(color="lightgray", width=3),
                showlegend=False,
                hoverinfo="skip"))

            # Lollipop markers
            fig.add_trace(go.Scatter(
                x=use_cases["Percentage"],
                y=use_cases["Primary_Use_Case"],
                mode="markers+text",
                marker=dict(
                    size=18,
                    color=[color_map[i] for i in use_cases["Impact"]],
                    line=dict(color="white", width=2)),
                    text=[f"{p:.2f}% {d}"
                          for p, d in zip(use_cases["Percentage"], use_cases["Primary_Discipline"])],
                textposition="top left",
                customdata=use_cases[["Impact", "Primary_Discipline"]],
                hovertemplate=
                "<b>%{y}</b><br>" +
                "Students: %{x:.2f}%<br>" +
                "Primary Discipline: %{customdata[1]}<br>" +
                "Learning Impact: %{customdata[0]}<extra></extra>"))
            
            fig.update_xaxes(
                title_text="<b>Percentage of Students (%)</b>",
                title_font=dict(size=13, color="#1B2631", family="Arial Black"),
                tickfont=dict(size=11, family="Arial Black", color="#1B2631"))
            
            fig.update_yaxes(
                tickfont=dict(size=11, family="Arial Black", color="#1B2631"))

            fig.update_layout(
                title=dict(
                   text="<b>Primary Use Cases of Generative AI</b>",
                   x=0.5,
                   xanchor="center",
                   font=dict(size=20, color="#1B2631")),
                template="plotly_white",
                height=450,
                yaxis_title="",
                showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")

       # =====================================================
       # Calculate metrics from the dataset
       # =====================================================

        avg_tools = df["Tool_Diversity"].mean()
        std_tools = df["Tool_Diversity"].std()

        # Subscription
        paid_pct = (df["Paid_Subscription"].astype(str).str.upper().eq("TRUE").mean() * 100)
        free_pct = 100 - paid_pct

        # Tool diversity groups
        tool_groups = pd.cut(
            df["Tool_Diversity"],
            bins=[0, 1, 2, 3, 4, np.inf],
            labels=["1 Tools","2 Tools","3 Tools", "4 Tools", "5+ Tools"],
            include_lowest=True)

        tool_dist = tool_groups.value_counts().sort_index()
        tool_pct = tool_dist / len(df) * 100

# =====================================================
# Figure
# =====================================================

        fig = make_subplots(
            rows=1,
            cols=2,
            specs=[[{"type": "domain"}, {"type": "xy"}]],
            subplot_titles=("Paid Subscription", "Tool Diversity Distribution"))

# ---------------- Donut ----------------

        fig.add_trace(
            go.Pie(
                labels=["Paid", "Free"],
                values=[paid_pct, free_pct],
                hole=0.60,
                marker=dict(colors=["#ECC724", "#54EC35"]),
                textinfo="percent+label",
                hovertemplate="<b>%{label}</b><br>%{value:.2f}%<extra></extra>"),
                row=1,
                col=1)

# ---------------- Bar ----------------

        fig.add_trace(
            go.Bar(
                x=tool_pct.index,
                y=tool_pct.values,
                marker_color=["#AED6F1","#8DCBF5","#3796D5", "#298BCD", "#08588D"],
                text=[f"<b>{x:.1f}%</b>" for x in tool_pct.values],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>%{y:.2f}% of students<extra></extra>"),
                row=1,
                col=2)

# ---------------- Annotation ----------------

        fig.add_annotation(x=0.9,y=1.2,xref="paper",yref="paper",
                           text=(
                               f"<b>Average Tools per Student:</b> "
                               f"{avg_tools:.2f} ± {std_tools:.2f}"),
                            showarrow=False,
                            font=dict(size=15))

        fig.update_xaxes(
                title_text="<b>Percentage of Students (%)</b>",
                title_font=dict(size=13, color="#1B2631", family="Arial Black"),
                tickfont=dict(size=11, family="Arial Black", color="#1B2631"))
            
        fig.update_yaxes(
            title_text="<b>Students (%)</b>",row=1,col=2,
            title_font=dict(size=13, color="#1B2631", family="Arial Black"),
            tickfont=dict(size=11, family="Arial Black", color="#1B2631"))

        fig.update_layout(
            title="Tool Diversity and Access",
            template="plotly_white",height=450,
            showlegend=False)

        st.plotly_chart(fig, use_container_width=True)


    # ------------------------------------------------------------------------
    # 3. Burnout Risk & Mental Health
    # ------------------------------------------------------------------------
    with subtab3:

        st.subheader("Burnout Risk Distribution")
        st.markdown("")
        col1, col2 = st.columns(2)

        with col1:
            burnout = (
                df["Burnout_Risk_Level"]
                .value_counts()
                .reindex(["Low", "Medium", "High"]))

            burnout_pct = burnout / len(df) * 100

            assessment = {
                "Low": "Healthy, manageable stress",
                "Medium": "Elevated but controllable",
                "High": "⚠ Requires intervention"}

            colors = {
                "Low": "#2ECC71",
                "Medium": "#F39C12",
                "High": "#E74C3C"}

            fig = go.Figure()

            fig.add_trace(go.Bar(
                y=["Low Risk", "Medium Risk", "High Risk"],
                x=burnout.values,
                orientation="h",
                marker_color=[
                    colors["Low"],
                    colors["Medium"],
                    colors["High"]
                ],
                text=[
                    f"{p:.2f}%"
                for p in burnout_pct.values],
                textposition="outside",
                customdata=np.column_stack((
                burnout_pct.values,
                [assessment["Low"], assessment["Medium"], assessment["High"]])),
                hovertemplate=
                "<b>%{y}</b><br>" +
                "Students: %{x:,}<br>" +
                "Percentage: %{customdata[0]:.2f}%<br>" +
                "Assessment: %{customdata[1]}<extra></extra>"))

            fig.update_layout(
                title="Burnout Risk Distribution",
                xaxis_title="Number of Students",
                yaxis_title="",
                template="plotly_white",
                showlegend=False,
                height=450)

            st.plotly_chart(fig, use_container_width=True)
# =====================================================
# Non-linear AI Usage vs GPA & Burnout
# =====================================================
        with col2:
            # Create usage categories
            bins = [0, 5, 10, 15, 25, 40]
            labels = ["0–5 hrs","5–10 hrs","10–15 hrs","15–25 hrs","25–40 hrs"]
            df["Usage_Category"] = pd.cut(
                df["Weekly_GenAI_Hours"],
                bins=bins,
                labels=labels,
                include_lowest=True
            )
            summary = (
                df.groupby("Usage_Category", observed=True)
                .agg(
                    Students=("Student_ID", "count"),
                    Avg_GPA=("Post_Semester_GPA", "mean"),
                    Skill_Retention=("Skill_Retention_Score", "mean"),
                    High_Burnout=(
                        "Burnout_Risk_Level",
                        lambda x: (x == "High").mean() * 100))
                    .reset_index())

            fig = make_subplots(specs=[[{"secondary_y": True}]])

            # GPA (LEFT axis)
            fig.add_trace(
                go.Scatter(
                    x=summary["Usage_Category"],
                    y=summary["Avg_GPA"],
                    mode="lines+markers",
                    name="Average GPA",
                    line=dict(color="#3498DB", width=2),
                    marker=dict(size=10),
                    text=[f"{g:.3f}" for g in summary["Avg_GPA"]],
                    textposition="top center",),secondary_y=False)
            
            # Skill Retention (RIGHT axis)
            fig.add_trace(
                go.Scatter(
                    x=summary["Usage_Category"],
                    y=summary["Skill_Retention"],
                    mode="lines+markers",
                    name="Skill Retention",
                    line=dict(color="#2ECC71", width=2),
                    marker=dict(size=10),
                    text=[f"{s:.1f}" for s in summary["Skill_Retention"]],
                    textposition="top center",),secondary_y=True)
            # Burnout (RIGHT axis)
            fig.add_trace(
                go.Scatter(
                    x=summary["Usage_Category"],
                    y=summary["High_Burnout"],
                    mode="lines+markers",
                    name="High Burnout (%)",
                    line=dict(color="#E74C3C", width=2),
                    marker=dict(size=10),
                    text=[f"{b:.1f}%" for b in summary["High_Burnout"]],
                    textposition="bottom center",),secondary_y=True)
            # Highlight optimal point
            opt_idx = summary["Avg_GPA"].idxmax()

            fig.add_annotation(
                x=summary.loc[opt_idx, "Usage_Category"],
                y=summary.loc[opt_idx, "Avg_GPA"],
                text="⭐ <b>Optimal GPA</b>",
                showarrow=False,
                arrowhead=2,
                ay=-40)
            
            # Highlight highest Skill Retention
            opt_skill_idx = summary["Skill_Retention"].idxmax()

            fig.add_annotation(
                x=summary.loc[opt_skill_idx, "Usage_Category"],
                y=summary.loc[opt_skill_idx, "Skill_Retention"], 
                text="Peak Skill Retention",
                showarrow=False,
                arrowhead=2,
                ay=40
                )
            # Highlight crisis zone
            fig.add_annotation(
                x=summary.iloc[-1]["Usage_Category"], 
                y=summary.iloc[-1]["High_Burnout"],
                text="<b>⚠ Crisis Zone</b>",
                showarrow=False,
                arrowhead=2,
                ay=-50,
                yref="y2")
            fig.update_yaxes(
                title_text="<b>Average GPA</b>",
                tickfont=dict(family="Times New Roman",
                   size=12,color="black"),
                secondary_y=False,
                range=[3.2, 3.45])
            fig.update_yaxes(
                title_text="<b>Skill Retention (Avg) / High Burnout (%)</b>",
                tickfont=dict(family="Times New Roman",
                   size=12,color="black"),
                showgrid=True,
                gridcolor="#E8E8E8",
                zeroline=False,
                secondary_y=True,
                range=[0, 100])
            fig.update_xaxes(
                tickfont=dict(family="Times New Roman",
                   size=12,color="black"),
                showgrid=True,
                gridcolor="#E8E8E8",
                zeroline=False)
            fig.update_layout(
                title=dict(
                    text="AI Usage Intensity vs. Academic Performance,<br>"
                    "Skill Retention and Burnout Risk",
                    x=0.5,
                    xanchor="center",
                    font=dict(size=18, family="Times New Roman")),
                template="simple_white",
                paper_bgcolor="white",
                plot_bgcolor="white",
                font=dict(
                   family="Times New Roman",
                   size=13,color="black"),
                hovermode="x unified",
                height=550,
                legend=dict(
                    orientation="h",x=0.5,xanchor="center",y=1))

            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
    
    # ------------------------------------------------------------------------
    # Burnout Risk Escalation Curve
    # ------------------------------------------------------------------------
        st.subheader("Burnout Risk Escalation Curve")
        st.markdown("")
        col1, col2 = st.columns(2)

        with col1:
            bins = [0, 5, 10, 15, 25, 40]
            labels = ["0–5", "5–10", "10–15", "15–25", "25–40"]
            df["Usage_Category"] = pd.cut(
                df["Weekly_GenAI_Hours"],
                bins=bins,
                labels=labels,
                include_lowest=True
            )
            burnout_curve = (
                df.groupby("Usage_Category", observed=True)
                .agg(
                    High_Burnout=(
                        "Burnout_Risk_Level",
                        lambda x: (x == "High").mean() * 100),
                        Students=("Student_ID", "count"))
                    .reset_index())
            fig = go.Figure()

            # Escalation curve
            fig.add_trace(go.Scatter(
                x=burnout_curve["Usage_Category"],
                y=burnout_curve["High_Burnout"],
                mode="lines+markers+text",
                line=dict(color="#E74C3C", width=4),
                marker=dict(size=12),
                text=[f"{x:.1f}%" for x in burnout_curve["High_Burnout"]],
                textposition="top center",
                customdata=burnout_curve["Students"],
                hovertemplate=
                "<b>%{x} hrs/week</b><br>" +
                "High Burnout: %{y:.1f}%<br>" +
                "Students: %{customdata:,}<extra></extra>",
                name="High Burnout Risk"))
            # Shade danger zone (>15 hrs/week)
            fig.add_vrect(
                x0=2.5,
                x1=4.5,
                fillcolor="red",
                opacity=0.08,
                line_width=0)

            # Optimal point
            fig.add_annotation(
                x="10–15",
                y=burnout_curve.loc[
                    burnout_curve["Usage_Category"] == "10–15",
                    "High_Burnout"].values[0],text="Optimal Usage",
                    showarrow=True,ay=-45)

            # Crisis point
            fig.add_annotation(
                x="25–40",
                y=burnout_curve.loc[
                    burnout_curve["Usage_Category"] == "25–40",
                    "High_Burnout"
                ].values[0],
                text="⚠ Crisis Zone",
                showarrow=True,
                ay=-55
            )

            fig.update_layout(
                title="Burnout Risk Escalation Curve",
                xaxis_title="Weekly AI Usage (Hours)",
                yaxis_title="Students at High Burnout Risk (%)",
                yaxis=dict(range=[0, 100]),
                template="plotly_white",
                hovermode="x unified",
                height=500)

            fig.update_layout(
                title="Burnout Risk Escalation Curve",
                xaxis_title="Weekly AI Usage (Hours)",
                yaxis_title="Students at High Burnout Risk (%)",
                yaxis=dict(range=[0, 100]),
                template="plotly_white",
                hovermode="x unified",
                height=450)

            st.plotly_chart(fig, use_container_width=True)
# =====================================================
# AI Dependency Analysis
# =====================================================
        with col2:
            dependency = (
                df.groupby("Perceived_AI_Dependency", observed=True)
                .agg(
                    Students=("Student_ID", "count"),
                    High_Burnout=(
                        "Burnout_Risk_Level",
                        lambda x: (x == "High").mean() * 100),
                        Skill_Retention=("Skill_Retention_Score", "mean"))
                    .reset_index())

            fig = make_subplots(specs=[[{"secondary_y": True}]])

            # High Burnout %
            fig.add_trace(
                go.Scatter(
                    x=dependency["Perceived_AI_Dependency"],
                    y=dependency["High_Burnout"],
                    mode="lines+markers",
                    name="High Burnout (%)",
                    line=dict(color="#E74C3C", width=4),
                    marker=dict(size=9),
                    text=[f"{x:.1f}%" for x in dependency["High_Burnout"]],
                    textposition="top center",
                    customdata=dependency["Students"],
                    hovertemplate=
                    "<b>Dependency: %{x}</b><br>" +
                    "Students: %{customdata:,}<br>" +
                    "High Burnout: %{y:.1f}%<extra></extra>"),
                    secondary_y=False)

            # Skill Retention
            fig.add_trace(
                go.Scatter(
                    x=dependency["Perceived_AI_Dependency"],
                    y=dependency["Skill_Retention"],
                    mode="lines+markers",
                    name="Skill Retention",
                    line=dict(color="#3498DB", width=4, dash="dash"),
                    marker=dict(size=9),
                    text=[f"{x:.1f}" for x in dependency["Skill_Retention"]],
                    textposition="bottom center",
                    hovertemplate=
                    "<b>Dependency: %{x}</b><br>" +
                    "Skill Retention: %{y:.2f}<extra></extra>"),
                    secondary_y=True)

            # Moderate dependency annotation
            fig.add_annotation(
                x=5,
                y=dependency.loc[
                    dependency["Perceived_AI_Dependency"] == 5,
                    "High_Burnout"
                    ].iloc[0],
                    text="Moderate Dependency",
                    showarrow=True,
                      ay=-40)

            # High dependency annotation
            fig.add_annotation(
                x=10,
                y=dependency.loc[
                    dependency["Perceived_AI_Dependency"] == 10,
                    "High_Burnout"
                ].iloc[0],
                text="⚠ Severe Risk",
                showarrow=True,
                ay=-50)

            fig.update_yaxes(
                title_text="High Burnout Risk (%)",
                range=[0, 100],
                secondary_y=False)

            fig.update_yaxes(
                title_text="Average Skill Retention",
                range=[
                    dependency["Skill_Retention"].min() - 2,
                    dependency["Skill_Retention"].max() + 2],
                    secondary_y=True)
            

            fig.update_layout(
                title="AI Dependency, Burnout Risk and Skill Retention",
                xaxis_title="Perceived AI Dependency (1 = Very Low, 10 = Very High)",
                template="plotly_white",
                hovermode="x unified",
                height=450,
                legend=dict(
                    orientation="h",x=0.5,xanchor="center",y=1.12))

            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
            
        st.markdown("#### Nonlinear Relationship Between Weekly Generative AI Usage and Academic Performance")
        
        col1, col2 = st.columns(2)
        with col1:
            X = df[["Weekly_GenAI_Hours"]]
            y = df["Post_Semester_GPA"]
            poly = PolynomialFeatures(degree=2, include_bias=False)
            X_poly = poly.fit_transform(X)

            model = LinearRegression()
            model.fit(X_poly, y)
            
            x_range = np.linspace(
                X.min(),
                X.max(),
                300
                ).reshape(-1,1)

            y_pred = model.predict(poly.transform(x_range))

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=df["Weekly_GenAI_Hours"],
                y=df["Post_Semester_GPA"],
                mode="markers",
                marker=dict(size=5,color="#5DADE2"),
                name="Students"))

            fig.add_trace(go.Scatter(
                x=x_range.flatten(),
                y=y_pred,
                mode="lines",
                line=dict(color="#E74C3C",width=4),
                name="Polynomial Fit"))

            fig.update_layout(
                title=dict(
                    text="<b>Quadratic Relationship Btwn Weekly GenAI Usage & <br>Post-Semester GPA</b></b>",
                    x=0.5,
                    xanchor="center",
                    y=0.96,
                    yanchor="top",
                    font=dict(
                         size=22,
                         color="#1B2631",
                         family="Arial")),
                         
                    template="plotly_white",
                    height=450,
                    margin=dict(l=70,r=40,t=90,b=70),
                    plot_bgcolor="white",
                    paper_bgcolor="white",

                    xaxis=dict(
                        title="<b>Weekly GenAI Usage (Hours)</b>",
                        title_font=dict(
                            size=16,
                            color="#1B2631"),
                        tickfont=dict(
                            size=12,
                            color="#1B2631",
                            family="Arial Black"),
                            
                        showgrid=True,
                        gridcolor="rgba(0,0,0,0.08)",
                        zeroline=False,
                        showline=True,
                        linewidth=1.5,
                        linecolor="black",
                        mirror=False),
                        
                        yaxis=dict(
                            title="<b>Post-Semester GPA</b>",
                            title_font=dict(
                                size=16,
                                color="#1B2631"),
                                tickfont=dict(
                                size=12,
                                color="#1B2631",
                                family="Arial Black"),
                                
                            showgrid=True,
                            gridcolor="rgba(0,0,0,0.08)",
                            zeroline=False,
                            showline=True,
                            linewidth=1.5,
                            linecolor="black"
                            ),
                            
                        legend=dict(
                            orientation="h",
                            y=1.08,
                            x=0.5,
                            xanchor="center",
                            bgcolor="rgba(255,255,255,0.8)",
                            bordercolor="lightgray",
                            borderwidth=1,
                            font=dict(
                                size=12,
                                color="#1B2631")),
                            
                            hovermode="closest")
            
            st.plotly_chart(fig,use_container_width=True)

        with col2:
            X = df[["Weekly_GenAI_Hours"]]
            y = df["Post_Semester_GPA"]
            model = make_pipeline(
                SplineTransformer(
                    degree=3,
                    knots=np.array([[5],[15],[25]])),
            LinearRegression())
            
            model.fit(X,y)
            x_grid = np.linspace(0,40,400).reshape(-1,1)
            y_grid = model.predict(x_grid)

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=df["Weekly_GenAI_Hours"],
                y=df["Post_Semester_GPA"],
                mode="markers",
                marker=dict(size=4,color="lightgray"),
                name="Students"))

            fig.add_trace(go.Scatter(
                x=x_grid.flatten(),
                y=y_grid,
                mode="lines",
                line=dict(width=4,color="#27AE60"),
                name="Spline Fit"))
            for k in [5,15,25]:
                fig.add_vline(
                    x=k,
                    line_dash="dash",
                    line_color="red")
            
            fig.update_layout(
                title=dict(
                    text="<b>Spline Regression of Weekly GenAI Usage vs <br>Post-Semester GPA</b>",
                    x=0.5,
                    xanchor="center",
                    y=0.96,
                    yanchor="top",
                    font=dict(
                         size=22,
                         color="#1B2631",
                         family="Arial")),
                         
                    template="plotly_white",
                    height=450,
                    margin=dict(l=70,r=40,t=90,b=70),
                    plot_bgcolor="white",
                    paper_bgcolor="white",

                    xaxis=dict(
                        title="<b>Weekly GenAI Usage (Hours)</b>",
                        title_font=dict(
                            size=16,
                            color="#1B2631"),
                        tickfont=dict(
                            size=12,
                            color="#1B2631",
                            family="Arial Black"),
                            
                        showgrid=True,
                        gridcolor="rgba(0,0,0,0.08)",
                        zeroline=False,
                        showline=True,
                        linewidth=1.5,
                        linecolor="black",
                        mirror=False),
                        
                        yaxis=dict(
                            title="<b>Post-Semester GPA</b>",
                            title_font=dict(
                                size=16,
                                color="#1B2631"),
                                tickfont=dict(
                                size=12,
                                color="#1B2631",
                                family="Arial Black"),
                                
                            showgrid=True,
                            gridcolor="rgba(0,0,0,0.08)",
                            zeroline=False,
                            showline=True,
                            linewidth=1.5,
                            linecolor="black"
                            ),
                            
                        legend=dict(
                            orientation="h",
                            y=1.08,
                            x=0.5,
                            xanchor="center",
                            bgcolor="rgba(255,255,255,0.8)",
                            bordercolor="lightgray",
                            borderwidth=1,
                            font=dict(
                                size=12,
                                color="#1B2631")),
                            
                            hovermode="closest")
            
            st.plotly_chart(fig, use_container_width=True)
        
        
        # ------------------------------------------------------------------
        # # Prepare data
        # # ------------------------------------------------------------------
        corr_df = df.copy()
        
        # Burnout score
        burnout_map = {
            "Low": 1,
            "Medium": 2,
            "High": 3}
        
        corr_df["Burnout_Score"] = corr_df["Burnout_Risk_Level"].map(burnout_map)

        corr_df["Prompt_Engineering_Skill"] = (
            corr_df["Prompt_Engineering_Skill"]
            .astype(str)
            .str.strip()
            .str.title()
            .map({
                "Beginner": 1,
                "Intermediate": 2,
                "Advanced": 3}))
        
        # Paid subscription
        
        if corr_df["Paid_Subscription"].dtype == object:
            corr_df["Paid_Subscription"] = (
                corr_df["Paid_Subscription"]
                .astype(str)
                .str.upper()
                .map({"YES":1,"NO":0,"TRUE":1,"FALSE":0}))
            
        # Prompt engineering
        if corr_df["Prompt_Engineering_Skill"].dtype == object:
            corr_df["Prompt_Engineering_Skill"] = (
                corr_df["Prompt_Engineering_Skill"]
                .map({
                    "Beginner":1,
                    "Intermediate":2,
                    "Advanced":3}))

# ==========================================================
# Variables
# ==========================================================

        variables = [
            "Pre_Semester_GPA",
            "Post_Semester_GPA",
            "Weekly_GenAI_Hours",
            "Traditional_Study_Hours",
            "Skill_Retention_Score",
            "Perceived_AI_Dependency",
            "Prompt_Engineering_Skill",
            "Tool_Diversity",
            "Anxiety_Level_During_Exams",
            "Paid_Subscription"]
        
        results = []
        for var in variables:
            temp = corr_df[[var, "Burnout_Score"]].dropna()
            rho, p = spearmanr(
                temp[var],
                temp["Burnout_Score"])
            if p < 0.001:
                sig = "***"
            elif p < 0.01:
                sig = "**"
            elif p < 0.05:
                sig = "*"
            else:
                sig = ""
                
            results.append({
                "Variable": var.replace("_", " "),
                "rho": rho,
                "p": p,
                "sig": sig})
            corr_plot = (
                pd.DataFrame(results)
                .sort_values("rho"))

# ==========================================================
# Colors
# ==========================================================

        colors = []
        for r in corr_plot["rho"]:
            if r >= 0.50:
                colors.append("#E74C3C")      # Strong positive
            elif r >= 0.30:
                colors.append("#F39C12")      # Moderate positive
            elif r >= 0:
                colors.append("#F8C471")      # Weak positive
            elif r >= -0.30:
                colors.append("#85C1E9")      # Weak negative
            else:
                 colors.append("#2874A6")      # Strong negative

# ==========================================================
# Plot
# ==========================================================

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=corr_plot["rho"],
                y=corr_plot["Variable"],
                orientation="h",
                marker_color=colors,
            textposition="outside",
            cliponaxis=False,
            
            customdata=np.stack(
                (corr_plot["p"], corr_plot["sig"]),
                axis=-1),
                
            hovertemplate=
            "<b>%{y}</b><br>" +
            "Spearman ρ: %{x:.3f}<br>" +
            "p-value: %{customdata[0]:.4g}<br>" +
            "Significance: %{customdata[1]}" +
            "<extra></extra>"))

        fig.add_vline(
            x=0,
            line_dash="dash",
            line_color="black",
            line_width=2)
        for _, row in corr_plot.iterrows():
            fig.add_annotation(
                x=row["rho"] + 0.015 if row["rho"] >= 0 else row["rho"] - 0.015,
                y=row["Variable"],
                text=f"<b>ρ={row['rho']:.3f}{row['sig']}</b>",
                showarrow=False,
                xanchor="left" if row["rho"] >= 0 else "right",
                font=dict(size=11, color="#2C3E50"))
        fig.update_layout(
            title=dict(
                text="<b>Spearman Rank Correlations with Burnout Risk</b>",
                x=0.5,
                font=dict(size=20, color="#1B2631"),
                xanchor="center"),
            
            template="plotly_white",
            height=600,
            margin=dict(l=220, r=80),
            showlegend=False,
            xaxis=dict(
                title="<b>Spearman Correlation Coefficient (ρ)</b>",
                tickfont=dict(size=11, family="Arial Black"),
                title_font=dict(size=13, color="#1B2631")),
            yaxis=dict(
                title="",
                tickfont=dict(size=11, family="Arial Black")))
        
        st.plotly_chart(fig, use_container_width=True)

# ==========================================================
# Burnout Summary Table
# ==========================================================

        summary = corr_plot.copy()

        # Rename columns
        summary = summary.rename(columns={
            "rho": "Spearman ρ",
            "p": "P-value",
            "sig": "Significance"})

        # Correlation strength
        def strength(r):
            r = abs(r)
            if r >= 0.70:
              return "Very Strong"
            elif r >= 0.50:
              return "Strong"
            elif r >= 0.30:
              return "Moderate"
            elif r >= 0.10:
              return "Weak"
            else:
              return "Negligible"
    
        summary["Strength"] = summary["Spearman ρ"].apply(strength)
        summary["Direction"] = summary["Spearman ρ"].apply(
           lambda x: "Positive" if x > 0 else "Negative")

        # Sort by absolute correlation
        summary = summary.sort_values(
            by="Spearman ρ",
            key=lambda x: x.abs(),
            ascending=False)

       # Format values
        summary["Spearman ρ"] = summary["Spearman ρ"].map(lambda x: f"{x:+.3f}")

        summary["P-value"] = summary["P-value"].apply(
           lambda x: "<0.001" if x < 0.001 else f"{x:.4f}")

        summary["Variable"] = summary["Variable"].str.replace("_", " ")

        # Display
        st.subheader("Correlation of Variables with Burnout Risk")
    
        st.dataframe(
            summary[
            [
            "Variable",
            "Spearman ρ",
            "Strength",
            "Direction",
            "P-value",
            "Significance"
            ]
            ],
            hide_index=True,
            use_container_width=True)

    # ------------------------------------------------------------------------
    # 4. SKILL RETENTION AND LEARNING OUTCOMES
    # ------------------------------------------------------------------------
    with subtab4:
        st.subheader("SKILL RETENTION AND LEARNING OUTCOMES")
        st.markdown("")
        col1, col2 = st.columns(2)
        with col1:
          # Categorize retention scores
          bins = [0, 60, 70, 80, 90, 100]
          labels = [
              "Below 60<br>(Poor)",
              "60–70<br>(Fair)",
              "70–80<br>(Good)",
              "80–90<br>(Very Good)",
              "90–100<br>(Excellent)"]
          retention_groups = pd.cut(
              df["Skill_Retention_Score"],
              bins=bins,
              labels=labels,
              include_lowest=True)

          retention_dist = retention_groups.value_counts().sort_index()
          retention_pct = retention_dist / len(df) * 100

        # Professional color palette
          colors = [
              "#C0392B",   # Poor
              "#E67E22",   # Fair
              "#F1C40F",   # Good
              "#27AE60",   # Very Good
              "#1E8449"    # Excellent
              ]

          fig = go.Figure()

          fig.add_trace(
              go.Bar(
              x=retention_dist.index,
              y=retention_dist.values,
              marker=dict(
                  color=colors,
                  line=dict(color="white", width=2)),

              text=[
                  f"<b>{p:.1f}%</b>"
                  for p in retention_pct],
              textposition="outside",
              textfont=dict(
                  size=13,
                  color="#1B2631",
                  family="Arial Black"),

              customdata=np.column_stack(
                  (
                      retention_pct,
                      retention_dist
                      )),

              hovertemplate=
              "<b>%{x}</b><br>" +
              "Students: %{customdata[1]:,}<br>" +
              "Percentage: %{customdata[0]:.2f}%<extra></extra>"))

          fig.update_layout(
              title=dict(
                  text="<b>Distribution of Students Across Skill Retention <br>Performance Levels</b>",
                  x=0.5,
                  xanchor="center",
                  font=dict(
                      size=20,
                      color="#1B2631")),

          template="plotly_white",
          height=400,
          bargap=0.28,
          plot_bgcolor="white",
          paper_bgcolor="white",
          xaxis=dict(
              title="<b>Skill Retention Performance Category</b>",
              title_font=dict(
                  size=14,
                  color="#1B2631"),
              tickfont=dict(
                  size=12,family="Arial Black",color="#1B2631"),
              showgrid=False),

          yaxis=dict(
              title="<b>Number of Students</b>",
              title_font=dict(
                  size=14,
                  color="#1B2631"),
              tickfont=dict(size=12,family="Arial Black",color="#1B2631"),
              gridcolor="rgba(0,0,0,0.08)",
              zeroline=False
              ))
          st.plotly_chart(fig, use_container_width=True)
# =====================================================
#Retention by Discipline (Right)
# =====================================================
        with col2:
            # Average Skill Retention by Discipline
            discipline = (
                df.groupby("Major_Category")
                .agg(
                    Mean=("Skill_Retention_Score", "mean"),
                    SD=("Skill_Retention_Score", "std"))
                .round(2)
                .sort_values("Mean", ascending=False))

           # Professional colors
            colors = [
                "#1B9E77",
                "#2E86C1",
                "#5DADE2",
                "#F5B041",
                "#E67E22"]

            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                x=discipline.index,
                y=discipline["Mean"],
                marker=dict(
                    color=colors[:len(discipline)],
                    line=dict(color="white", width=2)),

               error_y=dict(
                   type="data",
                   array=discipline["SD"],
                   visible=True,
                   color="#2C3E50",
                   thickness=1.8,
                   width=6),

               text=[
                   f"<b>{x:.2f}</b>"
                   for x in discipline["Mean"]],
                   
                textposition="outside",
                textfont=dict(
                    size=13,
                    family="Arial Black",
                    color="#1B2631"),

                hovertemplate=
                "<b>%{x}</b><br>"
                "Average Retention: <b>%{y:.2f}</b><br>"
                "Standard Deviation: <b>%{error_y.array:.2f}</b>"
                "<extra></extra>"))

            fig.update_layout(
                title=dict(
                    text="<b>Average Skill Retention Across Academic <br>Disciplines</b>",
                    x=0.5,
                    xanchor="center",
                    font=dict(
                        size=21,
                        color="#1B2631")),
                    template="plotly_white",
                    height=400,

                    bargap=0.28,

                    plot_bgcolor="white",
                    paper_bgcolor="white",
                    xaxis=dict(
                        title="<b>Academic Discipline</b>",
                        title_font=dict(
                            size=14,
                            color="#1B2631"),
                        
                        tickfont=dict(
                            size=12,
                            family="Arial Black",
                            color="#1B2631"),
                            showgrid=False),
                        yaxis=dict(
                            title="<b>Average Skill Retention Score</b>",
                            title_font=dict(
                                size=14,
                                color="#1B2631"),
                            tickfont=dict(
                                size=12,
                                family="Arial Black",
                                color="#1B2631"),
                                gridcolor="rgba(0,0,0,0.08)",
                                zeroline=False))
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
    # ------------------------------------------------------------------------
    # Prompt Engineering Skill Impact
    # ------------------------------------------------------------------------
        st.subheader("Prompt Engineering Skill Impact")
        st.markdown("")
        col1, col2 = st.columns(2)

        with col1:
           prompt_summary = (
              df.groupby("Prompt_Engineering_Skill", observed=True)
              .agg(
                 Students=("Student_ID", "count"),
                 Avg_GPA=("Post_Semester_GPA", "mean"),
                 Avg_Retention=("Skill_Retention_Score", "mean"))
                .reindex(["Beginner", "Intermediate", "Advanced"])
                .reset_index())
           baseline = prompt_summary.loc[
              prompt_summary["Prompt_Engineering_Skill"] == "Beginner",
              "Avg_Retention"].iloc[0]
           prompt_summary["Improvement"] = (
              prompt_summary["Avg_Retention"] - baseline)

           fig = make_subplots(specs=[[{"secondary_y": True}]])

           # GPA
           fig.add_trace(
              go.Bar(
                 x=prompt_summary["Prompt_Engineering_Skill"],
                 y=prompt_summary["Avg_GPA"],
                 name="Average GPA",
                 marker_color="#3498DB",
                 text=[f"{x:.3f}" for x in prompt_summary["Avg_GPA"]],
                 textposition="outside",
                 customdata=prompt_summary["Students"],
                 hovertemplate=
                 "<b>%{x}</b><br>" +
                 "Students: %{customdata:,}<br>" +
                 "Average GPA: %{y:.3f}<extra></extra>"),
                 secondary_y=False)

         # Retention
           fig.add_trace(
              go.Scatter(
                 x=prompt_summary["Prompt_Engineering_Skill"],
                 y=prompt_summary["Avg_Retention"],
                 mode="lines+markers+text",
                 name="Retention Score",
                 line=dict(color="#2ECC71", width=4),
                 marker=dict(size=11),
                 text=[
                    f"{x:.1f}"
                    for x in prompt_summary["Avg_Retention"]],
                textposition="top center",
                hovertemplate=
                    "<b>%{x}</b><br>" +
                    "Retention: %{y:.2f}<extra></extra>"),
                secondary_y=True)

         # Improvement labels
           for _, row in prompt_summary.iterrows():
              if row["Prompt_Engineering_Skill"] != "Beginner":
                 fig.add_annotation(
                    x=row["Prompt_Engineering_Skill"],
                    y=row["Avg_Retention"],
                    text=f"+{row['Improvement']:.2f}",
                    showarrow=False,
                    yshift=25,
                    font=dict(color="green", size=12))

           fig.update_yaxes(
              title_text="Average GPA",
              secondary_y=False,
              range=[3.2, 3.5])

           fig.update_yaxes(
              title_text="Retention Score",
              secondary_y=True)
           fig.update_layout(
              title="Impact of Prompt Engineering Skill on Academic Outcomes",
              template="plotly_white",
              hovermode="x unified",
              height=500,
              legend=dict(
                 orientation="h",
                 x=0.5,
                 xanchor="center",y=1.12))
           st.plotly_chart(fig, use_container_width=True)
# =====================================================
# INSTITUTIONAL POLICY ANALYSIS
# =====================================================
        with col2:
            policy_summary = (
               df.groupby("Institutional_Policy", observed=True)
               .agg(
                  GPA=("Post_Semester_GPA", "mean"),
                  Retention=("Skill_Retention_Score", "mean"),
                  Burnout=("Burnout_Risk_Level",
                   lambda x: (x == "High").mean()*100),
                   Dependency=("Perceived_AI_Dependency", "mean"))
                   .reindex([
                      "Allowed_With_Citation",
                      "Actively_Encouraged",
                      "Strict_Ban"]))

           # Copy for normalization
            heatmap = policy_summary.copy()

           # Higher is better
            for col in ["GPA", "Retention"]:
                heatmap[col] = (
                    (heatmap[col] - heatmap[col].min()) /
                    (heatmap[col].max() - heatmap[col].min())
                ) * 100

            # Lower is better
            for col in ["Burnout", "Dependency"]:
               heatmap[col] = (
                  (heatmap[col].max() - heatmap[col]) /
                  (heatmap[col].max() - heatmap[col].min())) * 100

            fig = go.Figure(go.Heatmap(
               z=heatmap.T.values,
               x=heatmap.index,
               y=heatmap.columns,
               colorscale="RdYlGn",
               zmin=0,
               zmax=100,
               text=np.round(policy_summary.T.values,2),
               texttemplate="%{text}",
               textfont=dict(size=12),
               hovertemplate=
               "<b>%{x}</b><br>" +
               "%{y}: %{text}<extra></extra>"))

            fig.update_layout(
               title="Institutional Policy Performance Comparison",
               xaxis_title="Institutional Policy",
               yaxis_title="Outcome Metric",
               template="plotly_white",
               height=500)
            st.plotly_chart(fig, use_container_width=True)
        
        st.dataframe(
           policy_summary.reset_index().rename(columns={
              "Institutional_Policy": "Policy",
              "GPA": "Mean GPA",
              "Retention": "Skill Retention",
              "Burnout": "High Burnout (%)",
              "Dependency": "AI Dependency"}).round(2),
              use_container_width=True,hide_index=True
              )


    with subtab5:
        st.markdown("""
                    <h2 style='text-align:center;color:#1B2631;font-weight:800'>
                    Statistical Testing of Academic Performance Across Student Subgroups
                    </h2>

                    <p style='text-align:center;font-size:17px'>
                    Examination of post-semester GPA differences across academic discipline, 
                    year of study, and institutional AI policies using one-way ANOVA with 
                    post-hoc Tukey HSD pairwise comparisons.
                    </p>""", unsafe_allow_html=True)

    # =====================================================
    # Box plots
    # =====================================================
        st.markdown("---")
        st.markdown("## **One-Way ANOVA Analyses**")
        st.markdown("One-way analysis of variance (ANOVA) was conducted to examine whether post-semester GPA differed significantly across student subgroups. This approach tests the null hypothesis that all group means are equal, providing an omnibus test of overall differences. Three distinct stratifications were examined: academic discipline, year of study, and institutional AI policy environment. Statistical significance was evaluated at α = 0.05.")

        col1, col2, col3 = st.columns(3)

        with col1:
            groups = [
                group["Post_Semester_GPA"].dropna()
                for _, group in df.groupby("Major_Category")]
            
            F, p = f_oneway(*groups)
            p_text = "<0.001" if p < 0.001 else f"{p:.4f}"

# -------------------------------------------------------
# Box Plot
# -------------------------------------------------------
            fig = px.box(
              df,
              x="Major_Category",
              y="Post_Semester_GPA",
              color="Major_Category",
              points=False,
              template="plotly_white")

            fig.update_layout(
              title=dict(
                text="<b>Post-Semester GPA Across Academic <br>Disciplines(ANOVA TEST)</b>",
                x=0.5,
                xanchor="center",
                font=dict(size=20, color="#1B2631")),
              showlegend=False,
              height=450,
              xaxis_title="<b>Academic Discipline</b>",
              yaxis_title="<b>Post-Semester GPA</b>",
              xaxis=dict(
                title_font=dict(size=14),
                tickfont=dict(size=12, family="Arial Black")),
              yaxis=dict(
                title_font=dict(size=14),
                tickfont=dict(size=12, family="Arial Black")))

# -------------------------------------------------------
# ANOVA Results Box
# -------------------------------------------------------
            fig.add_annotation(
              x=0.98,
              y=0.98,
              xref="paper",
              yref="paper",
              showarrow=False,
              align="left",
              bgcolor="white",
              bordercolor="#1B2631",
              borderwidth=1.5,
              borderpad=6,
              font=dict(size=13, color="#1B2631"),
              text=(
                f"<b>One-Way ANOVA</b><br>"
                f"F = {F:.3f}<br>"
                f"p = {p_text}"))
            st.plotly_chart(fig, use_container_width=True)

         # ==========================================================
# One-Way ANOVA: Year of Study
# ==========================================================
        with col2:
            groups = [
              group["Post_Semester_GPA"].dropna()
              for _, group in df.groupby("Year_of_Study")]
        
            F, p = f_oneway(*groups)
            p_text = "<0.001" if p < 0.001 else f"{p:.4f}"


# ==========================================================
# Box Plot
# ==========================================================

            fig = px.box(
              df,
              x="Year_of_Study",
              y="Post_Semester_GPA",
              color="Year_of_Study",
              points=False,
              template="plotly_white")

            fig.update_layout(
              title=dict(
                text="<b>Post-Semester GPA Across Year of Study</b>",
                x=0.5,
                xanchor="center",
                font=dict(size=20, color="#1B2631")),
              showlegend=False,
              height=450,
              xaxis_title="<b>Year of Study</b>",
              yaxis_title="<b>Post-Semester GPA</b>",
              xaxis=dict(
                title_font=dict(size=14),
                tickfont=dict(size=12, family="Arial Black")),
              yaxis=dict(
                title_font=dict(size=14),
                tickfont=dict(size=12, family="Arial Black")))

# ==========================================================
# ANOVA Annotation
# ==========================================================

            fig.add_annotation(
              x=0.98,
              y=0.98,
              xref="paper",
              yref="paper",
              showarrow=False,
              align="left",
              bgcolor="white",
              bordercolor="#1B2631",
              borderwidth=1.5,
              borderpad=6,
              font=dict(size=13, color="#1B2631"),
              text=(
                "<b>One-Way ANOVA</b><br>"
                f"F = {F:.3f}<br>"
                f"p = {p_text}"))
        
            st.plotly_chart(fig, use_container_width=True)
            
        
        with col3:
        # ==========================================================
        # One-Way ANOVA: Institutional Policy
        # ==========================================================
            groups = [
              group["Post_Semester_GPA"].dropna()
              for _, group in df.groupby("Institutional_Policy")]
            F, p = f_oneway(*groups)
            p_text = "<0.001" if p < 0.001 else f"{p:.4f}"

# ==========================================================
# Box Plot
# ==========================================================

            fig = px.box(
              df,
              x="Institutional_Policy",
              y="Post_Semester_GPA",
              color="Institutional_Policy",
              points=False,
              template="plotly_white")

            fig.update_layout(
              title=dict(
                text="<b>Post-Semester GPA Across <br>Institutional Policies</b>",
                x=0.5,
                xanchor="center",
                font=dict(size=20, color="#1B2631")),
              showlegend=False,
              height=450,
              xaxis_title="<b>Institutional Policy</b>",
              yaxis_title="<b>Post-Semester GPA</b>",
              xaxis=dict(
                title_font=dict(size=14),
                tickfont=dict(size=12, family="Arial Black")),
              yaxis=dict(
                title_font=dict(size=14),
                tickfont=dict(size=12, family="Arial Black")))

# ==========================================================
# ANOVA Results
# ==========================================================

            fig.add_annotation(
              x=0.98,
              y=0.98,
              xref="paper",
              yref="paper",
              showarrow=False,
              align="left",
              bgcolor="white",
              bordercolor="#1B2631",
              borderwidth=1.5,
              borderpad=6,
              font=dict(size=13, color="#1B2631"),
              text=(
                "<b>One-Way ANOVA</b><br>"
                f"F = {F:.3f}<br>"
                f"p = {p_text}"))
        
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
            
    
     # =====================================================
    # HD Results
    # =====================================================

        st.markdown("## **Post-hoc Tukey HSD Pairwise Comparisons**")
        st.markdown("Following significant ANOVA results, post-hoc pairwise comparisons using Tukey's Honestly Significant Difference (HSD) test were performed to identify which specific group pairs differed significantly. This approach controls for family-wise error rate while conducting multiple comparisons. The Tukey HSD test provides both mean differences and 95% confidence intervals for each pairwise contrast, with adjusted p-values indicating statistical significance at the 0.05 level.")
        tukey = pairwise_tukeyhsd(
            endog=df["Post_Semester_GPA"],
            groups=df["Major_Category"],
            alpha=0.05)
        tukey_df = pd.DataFrame(
        tukey.summary().data[1:],
        columns=tukey.summary().data[0])
    
        
        # Rename columns
        tukey_df = tukey_df.rename(columns={
            "group1": "Category 1",
            "group2": "Category 2",
            "meandiff": "Mean Difference",
            "p-adj": "Adjusted p-value",
            "lower": "Lower CI",
            "upper": "Upper CI",
            "reject": "Significant"})

        # Format numeric columns
        for col in ["Mean Difference", "Adjusted p-value", "Lower CI", "Upper CI"]:
            tukey_df[col] = tukey_df[col].astype(float).round(4)

        # Display in Streamlit
        st.markdown("### **Post-Semester GPA Across Academic Disciplines**")
        st.subheader("**Post-hoc Tukey HSD Pairwise Test**")
        st.dataframe(
            tukey_df,
            hide_index=True,
            use_container_width=True)
        
        st.markdown("---")
        
        tukey = pairwise_tukeyhsd(
            endog=df["Post_Semester_GPA"],
            groups=df["Year_of_Study"],
            alpha=0.05)

        tukey_df = pd.DataFrame(
            tukey.summary().data[1:],
            columns=tukey.summary().data[0])


        st.markdown("### **Post-Semester GPA Across Year of Study**")
        st.subheader("**Post-hoc Tukey HSD Pairwise Test**")
        tukey_df = tukey_df.rename(columns={
            "group1": "Year 1",
            "group2": "Year 2",
            "meandiff": "Mean Difference",
            "p-adj": "Adjusted p-value",
            "lower": "Lower CI",
            "upper": "Upper CI",
            "reject": "Significant"})
        
        st.dataframe(
            tukey_df,
            use_container_width=True,
            hide_index=True)
        
        st.markdown("---")

        
        tukey = pairwise_tukeyhsd(
            endog=df["Post_Semester_GPA"],
            groups=df["Institutional_Policy"],
            alpha=0.05)

        tukey_df = pd.DataFrame(
            tukey.summary().data[1:],
            columns=tukey.summary().data[0])

        st.markdown("### **Post-Semester GPA Across Institutional Policies**")
        st.subheader("**Post-hoc Tukey HSD Pairwise Test**")

        tukey_df = tukey_df.rename(columns={
            "group1": "Policy 1",
            "group2": "Policy 2",
            "meandiff": "Mean Difference",
            "p-adj": "Adjusted p-value",
            "lower": "Lower CI",
            "upper": "Upper CI",
            "reject": "Significant"})

        # Shorten values in Policy columns
        value_map = {
            "Actively_Encouraged": "Encouraged",
            "Allowed_With_Citation": "Citation",
            "Strict_Ban": "Strict Ban"}
        tukey_df["Policy 1"] = tukey_df["Policy 1"].replace(value_map)
        tukey_df["Policy 2"] = tukey_df["Policy 2"].replace(value_map)

        # Format numeric columns
        for col in ["Mean Difference", "Adjusted p-value", "Lower CI", "Upper CI"]:
            tukey_df[col] = tukey_df[col].astype(float).round(4)

        # Display compact dataframe
        st.dataframe(
            tukey_df,
            hide_index=True,
            use_container_width=True)


# ============================================================================
# CUSTOM STYLING
# ============================================================================
st.markdown("""
    <style>
    .metric-card1 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .metric-card-success {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
    }
    .metric-card-warning {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
    }
    .metric-value1 {
        font-size: 32px;
        font-weight: bold;
        margin: 10px 0;
    }
    .metric-label1 {
        font-size: 14px;
        opacity: 0.9;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .insight-box1 {
        background: #f0f4ff;
        border-left: 4px solid #667eea;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .warning-box {
        background: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .success-box {
        background: #d4edda;
        border-left: 4px solid #28a745;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# TAB 3: MACHINE LEARNING MODELS
# ============================================================================

with tab3:
    st.title("Machine Learning Models")
    
    model_type = st.radio(
        "Select Prediction Task",
        ["GPA Prediction", "Burnout Classification", "Skill Retention"],
        horizontal=True
    )
    
    st.markdown("---")
    
    # ============================================================================
    # 1. GPA PREDICTION
    # ============================================================================
    if model_type == "GPA Prediction":
        st.markdown("### Predicting Post-Semester GPA")
        st.write("Advanced machine learning models to predict student GPA based on study patterns and AI tool usage.")
        
        X = ml_df[['Pre_Semester_GPA', 'Weekly_GenAI_Hours', 'Traditional_Study_Hours',
                   'Perceived_AI_Dependency', 'Tool_Diversity', 'Anxiety_Level_During_Exams',
                   'Prompt_Engineering_Skill_encoded', 'Institutional_Policy_encoded']]
        y = ml_df['Post_Semester_GPA']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        models = {
            'Linear Regression': LinearRegression(),
            'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
        }
        
        results = {}
        for name, model in models.items():
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            mape = mean_absolute_percentage_error(y_test, y_pred)
            
            results[name] = {
                'model': model,
                'y_pred': y_pred,
                'r2': r2,
                'rmse': rmse,
                'mse': mse,
                'mae': mae,
                'mape': mape,
                'residuals': y_test - y_pred
            }
        
        # Find best model
        best_model_name = max(results.items(), key=lambda x: x[1]["r2"])[0]
        best_metrics = results[best_model_name]
        
        # ========== TOP METRICS SECTION ==========
        st.markdown("#### Model Performance Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card1 metric-card-success">
                <div class="metric-label1">Best Model</div>
                <div class="metric-value1">{best_model_name.split()[0]}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card1">
                <div class="metric-label1">R² Score</div>
                <div class="metric-value1">{best_metrics['r2']:.3f}</div>
                <div style="font-size: 12px;">Explains {best_metrics['r2']*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card1">
                <div class="metric-label1">RMSE</div>
                <div class="metric-value1">{best_metrics['rmse']:.3f}</div>
                <div style="font-size: 12px;">GPA Points</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="metric-card1">
                <div class="metric-label1">MAE</div>
                <div class="metric-value1">{best_metrics['mae']:.3f}</div>
                <div style="font-size: 12px;">Avg Error</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")

        
        
        
        # ========== DETAILED COMPARISON TABLE ==========
        st.markdown("#### Model Comparison Summary")
        
        comparison_df = pd.DataFrame({
            'Model': list(results.keys()),
            'R² Score': [results[m]['r2'] for m in results.keys()],
            'RMSE': [results[m]['rmse'] for m in results.keys()],
            'MAE': [results[m]['mae'] for m in results.keys()],
            'MAPE (%)': [results[m]['mape'] * 100 for m in results.keys()],
        }).sort_values('R² Score', ascending=False)
        
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)
        
        st.markdown("---")
        
        # ========== FEATURE IMPORTANCE ==========
        st.markdown("#### Feature Importance Analysis")
        
        rf_model = results["Random Forest"]["model"]
        feature_importance = pd.DataFrame({
            "Feature": X.columns,
            "Importance": rf_model.feature_importances_
        }).sort_values("Importance", ascending=False)
        
        col_feat1, col_feat2 = st.columns([2, 1])
        
        with col_feat1:
            fig_importance = go.Figure()
            fig_importance.add_trace(go.Bar(
                y=feature_importance['Feature'],
                x=feature_importance['Importance'],
                orientation='h',
                marker=dict(
                    color=feature_importance['Importance'],
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Importance Score")
                ),
                text=[f"{val:.4f}" for val in feature_importance['Importance']],
                textposition='auto',
                hovertemplate='<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>'
            ))
            
            fig_importance.update_layout(
                title='Which Factors Drive GPA Most?',
                xaxis_title='Importance Score',
                yaxis_title='',
                height=400,
                showlegend=False,
                plot_bgcolor='rgba(240, 240, 240, 0.3)',
                paper_bgcolor='white',
                font=dict(family="Arial, sans-serif", size=12),
                margin=dict(l=220)
            )
            
            st.plotly_chart(fig_importance, use_container_width=True)
        
        with col_feat2:
            top_3 = feature_importance.head(3)
            st.markdown("**🔝 Top 3 Predictors:**")
            for idx, (_, row) in enumerate(top_3.iterrows(), 1):
                st.markdown(f"{idx}. **{row['Feature']}**  \n   {row['Importance']:.1%} importance")
            
            st.markdown(f"""
            <div class="insight-box" style="margin-top: 20px;">
                <b>💬 Key Insight:</b> Pre-semester performance and study methods 
                are the strongest predictors of post-semester success.
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # ========== COMPREHENSIVE METRICS COMPARISON ==========
        st.markdown("#### Detailed Metrics Comparison")
        
        fig_metrics = make_subplots(
            rows=2, cols=2,
            subplot_titles=('R² Score', 'RMSE (Error)', 'MAE (Avg Error)', 'MAPE (%)'),
            specs=[[{'type': 'bar'}, {'type': 'bar'}], [{'type': 'bar'}, {'type': 'bar'}]],
            vertical_spacing=0.15,
            horizontal_spacing=0.12
        )
        
        model_names = list(results.keys())
        r2_values = [results[m]['r2'] for m in model_names]
        rmse_values = [results[m]['rmse'] for m in model_names]
        mae_values = [results[m]['mae'] for m in model_names]
        mape_values = [results[m]['mape'] * 100 for m in model_names]
        
        colors = ['#667eea' if name == best_model_name else '#a0aec0' for name in model_names]
        
        fig_metrics.add_trace(
            go.Bar(x=model_names, y=r2_values, marker_color=colors,
                   text=[f"{v:.4f}" for v in r2_values], textposition='auto',
                   hovertemplate='<b>%{x}</b><br>R²: %{y:.4f}<extra></extra>',
                   showlegend=False),
            row=1, col=1
        )
        fig_metrics.update_yaxes(range=[0, 1], row=1, col=1)
        
        fig_metrics.add_trace(
            go.Bar(x=model_names, y=rmse_values, marker_color=colors,
                   text=[f"{v:.4f}" for v in rmse_values], textposition='auto',
                   hovertemplate='<b>%{x}</b><br>RMSE: %{y:.4f}<extra></extra>',
                   showlegend=False),
            row=1, col=2
        )
        
        fig_metrics.add_trace(
            go.Bar(x=model_names, y=mae_values, marker_color=colors,
                   text=[f"{v:.4f}" for v in mae_values], textposition='auto',
                   hovertemplate='<b>%{x}</b><br>MAE: %{y:.4f}<extra></extra>',
                   showlegend=False),
            row=2, col=1
        )
        
        fig_metrics.add_trace(
            go.Bar(x=model_names, y=mape_values, marker_color=colors,
                   text=[f"{v:.2f}%" for v in mape_values], textposition='auto',
                   hovertemplate='<b>%{x}</b><br>MAPE: %{y:.2f}%<extra></extra>',
                   showlegend=False),
            row=2, col=2
        )
        
        fig_metrics.update_yaxes(title_text="Score", row=1, col=1)
        fig_metrics.update_yaxes(title_text="GPA Points", row=1, col=2)
        fig_metrics.update_yaxes(title_text="GPA Points", row=2, col=1)
        fig_metrics.update_yaxes(title_text="Percentage", row=2, col=2)
        
        fig_metrics.update_layout(
            height=600,
            title_text="Performance Metrics Comparison",
            plot_bgcolor='rgba(240, 240, 240, 0.2)',
            paper_bgcolor='white',
            font=dict(family="Arial, sans-serif", size=11)
        )
        
        st.plotly_chart(fig_metrics, use_container_width=True)
        
        st.markdown("---")
        
        # ========== RESIDUAL & ERROR ANALYSIS ==========
        st.markdown("#### Prediction Accuracy Analysis")
        
        best_preds = results[best_model_name]['y_pred']
        residuals = results[best_model_name]['residuals']
        
        col_residual1, col_residual2 = st.columns(2)
        
        with col_residual1:
            fig_residuals = go.Figure()
            
            fig_residuals.add_trace(go.Scatter(
                x=best_preds,
                y=residuals,
                mode='markers',
                marker=dict(
                    size=8,
                    color=residuals,
                    colorscale='RdBu',
                    showscale=True,
                    colorbar=dict(title="Residual"),
                    line=dict(width=1, color='white'),
                    opacity=0.7
                ),
                text=[f"Pred: {pred:.2f}<br>Error: {res:.2f}" 
                      for pred, res in zip(best_preds, residuals)],
                hovertemplate='%{text}<extra></extra>',
                name='Errors'
            ))
            
            fig_residuals.add_hline(y=0, line_dash="dash", line_color="darkred", line_width=2)
            fig_residuals.add_hline(y=residuals.std(), line_dash="dot", line_color="orange", opacity=0.5)
            fig_residuals.add_hline(y=-residuals.std(), line_dash="dot", line_color="orange", opacity=0.5)
            
            fig_residuals.update_layout(
                title='Residuals vs Predicted GPA',
                xaxis_title='Predicted GPA',
                yaxis_title='Prediction Error',
                height=450,
                plot_bgcolor='rgba(240, 240, 240, 0.3)',
                paper_bgcolor='white',
                font=dict(family="Arial, sans-serif", size=12),
                showlegend=False
            )
            
            st.plotly_chart(fig_residuals, use_container_width=True)
        
        with col_residual2:
            fig_dist = go.Figure()
            
            fig_dist.add_trace(go.Histogram(
                x=residuals,
                nbinsx=20,
                marker=dict(
                    color='rgba(102, 126, 234, 0.7)',
                    line=dict(color='rgba(102, 126, 234, 1.0)', width=1.5)
                ),
                name='Error Distribution',
                hovertemplate='Error Range: %{x:.3f}<br>Count: %{y}<extra></extra>'
            ))
            
            mean_res = residuals.mean()
            std_res = residuals.std()
            x_range = np.linspace(residuals.min(), residuals.max(), 100)
            y_normal = (1 / (std_res * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_range - mean_res) / std_res) ** 2)
            y_normal = y_normal * len(residuals) * (residuals.max() - residuals.min()) / 20
            
            fig_dist.add_trace(go.Scatter(
                x=x_range,
                y=y_normal,
                mode='lines',
                name='Normal Dist.',
                line=dict(color='red', width=3)
            ))
            
            fig_dist.update_layout(
                title='Error Distribution',
                xaxis_title='Prediction Error (GPA Points)',
                yaxis_title='Frequency',
                height=450,
                plot_bgcolor='rgba(240, 240, 240, 0.3)',
                paper_bgcolor='white',
                font=dict(family="Arial, sans-serif", size=12),
                legend=dict(x=0.65, y=0.95)
            )
            
            st.plotly_chart(fig_dist, use_container_width=True)
        
        # Error Statistics
        st.markdown("#### Error Statistics")
        
        col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
        
        with col_stat1:
            st.metric("Median Error", f"{np.median(np.abs(residuals)):.3f} GPA")
        with col_stat2:
            st.metric("Max Error", f"{np.max(np.abs(residuals)):.3f} GPA")
        with col_stat3:
            pct_0_5 = (np.abs(residuals) <= 0.5).sum() / len(residuals) * 100
            st.metric("Within ±0.5", f"{pct_0_5:.1f}%")
        with col_stat4:
            pct_1_0 = (np.abs(residuals) <= 1.0).sum() / len(residuals) * 100
            st.metric("Within ±1.0", f"{pct_1_0:.1f}%")
        
        st.markdown("---")
        
        # ========== INDIVIDUAL MODEL DETAILS ==========
        st.markdown("#### Model Details")
        
        tabs = st.tabs(list(results.keys()))
        
        for tab, model_name in zip(tabs, results.keys()):
            with tab:
                metrics = results[model_name]
                
                if metrics['r2'] >= 0.90:
                    rating = "⭐⭐⭐⭐⭐ Excellent"
                elif metrics['r2'] >= 0.80:
                    rating = "⭐⭐⭐⭐ Strong"
                elif metrics['r2'] >= 0.70:
                    rating = "⭐⭐⭐ Good"
                else:
                    rating = "⭐⭐ Moderate"
                
                st.markdown(f"### {rating}")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"""
                    **Performance Metrics:**
                    - **R² Score:** {metrics['r2']:.4f}
                    - **RMSE:** {metrics['rmse']:.4f} GPA
                    - **MAE:** {metrics['mae']:.4f} GPA
                    - **MAPE:** {metrics['mape']*100:.2f}%
                    """)
                
                with col2:
                    st.markdown(f"""
                    **What This Means:**
                    - Explains {metrics['r2']*100:.1f}% of variation
                    - Avg error: ±{metrics['mae']:.3f} GPA
                    - Worst case: ±{metrics['rmse']:.3f} GPA
                    - Error is {metrics['mape']*100:.1f}% of actual
                    """)
    
    # ============================================================================
    # 2. BURNOUT CLASSIFICATION
    # ============================================================================
    elif model_type == "Burnout Classification":
        st.markdown("### Predicting Burnout Risk")
        st.write("Classification models to identify students at risk of burnout based on AI tool usage patterns and stress indicators.")
        
        X = ml_df[['Weekly_GenAI_Hours', 'Perceived_AI_Dependency', 'Traditional_Study_Hours',
                   'Anxiety_Level_During_Exams', 'Post_Semester_GPA', 'Tool_Diversity']]
        y = ml_df['Burnout_Risk_Level_encoded']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        clf_models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        }
        
        clf_results = {}
        for name, model in clf_models.items():
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_pred_proba = model.predict_proba(X_test_scaled)
            
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='weighted')
            precision = precision_recall_fscore_support(y_test, y_pred, average='weighted')[0]
            recall = precision_recall_fscore_support(y_test, y_pred, average='weighted')[1]
            
            clf_results[name] = {
                'model': model,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba,
                'accuracy': accuracy,
                'f1': f1,
                'precision': precision,
                'recall': recall,
                'cm': confusion_matrix(y_test, y_pred)
            }
        
        best_clf_name = max(clf_results.items(), key=lambda x: x[1]["f1"])[0]
        best_clf_metrics = clf_results[best_clf_name]
        
        # ========== TOP METRICS ==========
        st.markdown("#### Model Performance Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card1 metric-card-success">
                <div class="metric-label1">Best Model</div>
                <div class="metric-value1">{best_clf_name.split()[0]}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card1">
                <div class="metric-label1">Accuracy</div>
                <div class="metric-value1">{best_clf_metrics['accuracy']:.3f}</div>
                <div style="font-size: 12px;">{best_clf_metrics['accuracy']*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card1">
                <div class="metric-label1">F1 Score</div>
                <div class="metric-value1">{best_clf_metrics['f1']:.3f}</div>
                <div style="font-size: 12px;">Weighted</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="metric-card1">
                <div class="metric-label1">Precision</div>
                <div class="metric-value1">{best_clf_metrics['precision']:.3f}</div>
                <div style="font-size: 12px;">Avg</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # ========== COMPARISON TABLE ==========
        st.markdown("#### Model Comparison")
        
        clf_comparison_df = pd.DataFrame({
            'Model': list(clf_results.keys()),
            'Accuracy': [clf_results[m]['accuracy'] for m in clf_results.keys()],
            'F1 Score': [clf_results[m]['f1'] for m in clf_results.keys()],
            'Precision': [clf_results[m]['precision'] for m in clf_results.keys()],
            'Recall': [clf_results[m]['recall'] for m in clf_results.keys()]
        }).sort_values('F1 Score', ascending=False)
        
        st.dataframe(clf_comparison_df, use_container_width=True, hide_index=True)
        
        st.markdown("---")
        
        # ========== CONFUSION MATRICES ==========
        st.markdown("#### Classification Performance")
        
        burnout_labels = ['Low Risk', 'Medium Risk', 'High Risk']
        
        col_cm1, col_cm2 = st.columns(2)
        
        for idx, (model_name, metrics) in enumerate(clf_results.items()):
            fig = go.Figure(data=go.Heatmap(
                z=metrics['cm'],
                x=burnout_labels,
                y=burnout_labels,
                text=metrics['cm'],
                texttemplate='%{text}',
                textfont={"size": 14},
                colorscale='Blues',
                hovertemplate='Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>'
            ))
            
            fig.update_layout(
                title=f'{model_name} - Confusion Matrix',
                xaxis_title='Predicted Burnout Level',
                yaxis_title='Actual Burnout Level',
                height=450,
                paper_bgcolor='white'
            )
            
            with col_cm1 if idx == 0 else col_cm2:
                st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")

        col_feat1, col_feat2 = st.columns([2, 1])
        
        with col_feat1:
            # ========== FEATURE IMPORTANCE ==========
            st.markdown("#### Feature Importance")
        
            rf_clf = clf_results['Random Forest']['model']
            feature_importance_clf = pd.DataFrame({
                "Feature": X.columns,
                "Importance": rf_clf.feature_importances_
            }).sort_values("Importance", ascending=False)
        
            fig_feat_clf = go.Figure()
            fig_feat_clf.add_trace(go.Bar(
                y=feature_importance_clf['Feature'],
                x=feature_importance_clf['Importance'],
                orientation='h',
                marker=dict(
                    color=feature_importance_clf['Importance'],
                    colorscale='Plasma',
                    showscale=True,
                    colorbar=dict(title="Importance")),
                text=[f"{val:.4f}" for val in feature_importance_clf['Importance']],
                textposition='auto',
                hovertemplate='<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>'))
        
            fig_feat_clf.update_layout(
                title='Which Factors Predict Burnout Risk?',
                xaxis_title='Importance Score',
                yaxis_title='',
                height=400,
                plot_bgcolor='rgba(240, 240, 240, 0.3)',
                paper_bgcolor='white',
                margin=dict(l=200))
        
            st.plotly_chart(fig_feat_clf, use_container_width=True)
        
        with col_feat2:
            top_3 = feature_importance_clf.head(3)
            st.markdown("**🔝 Top 3 Predictors:**")
            for idx, (_, row) in enumerate(top_3.iterrows(), 1):
                st.markdown(f"{idx}. **{row['Feature']}**  \n   {row['Importance']:.1%} importance")
            
            st.markdown(f"""
            <div class="insight-box" style="margin-top: 20px;">
                <b>💬 Key Insight:</b> Weekly_GenAI_Hours and Perceived_AI_Dependency
                are the strongest predictors of burnout risk.
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # ========== METRICS COMPARISON CHART ==========
        st.markdown("#### Performance Metrics Comparison")
        
        fig_clf_metrics = make_subplots(
            rows=1, cols=4,
            subplot_titles=('Accuracy', 'F1 Score', 'Precision', 'Recall'),
            specs=[[{'type': 'bar'}, {'type': 'bar'}, {'type': 'bar'}, {'type': 'bar'}]]
        )
        
        model_names_clf = list(clf_results.keys())
        colors_clf = ['#667eea' if name == best_clf_name else '#a0aec0' for name in model_names_clf]
        
        metrics_data = [
            ([clf_results[m]['accuracy'] for m in model_names_clf], 'Accuracy'),
            ([clf_results[m]['f1'] for m in model_names_clf], 'F1 Score'),
            ([clf_results[m]['precision'] for m in model_names_clf], 'Precision'),
            ([clf_results[m]['recall'] for m in model_names_clf], 'Recall')
        ]
        
        for col_idx, (values, metric_name) in enumerate(metrics_data, 1):
            fig_clf_metrics.add_trace(
                go.Bar(x=model_names_clf, y=values, marker_color=colors_clf,
                       text=[f"{v:.4f}" for v in values], textposition='auto',
                       hovertemplate='<b>%{x}</b><br>' + metric_name + ': %{y:.4f}<extra></extra>',
                       showlegend=False),
                row=1, col=col_idx
            )
            fig_clf_metrics.update_yaxes(range=[0, 1], row=1, col=col_idx)
        
        fig_clf_metrics.update_layout(
            height=400,
            title_text="Classification Metrics Comparison",
            plot_bgcolor='rgba(240, 240, 240, 0.2)',
            paper_bgcolor='white',
            font=dict(family="Arial, sans-serif", size=11)
        )
        
        st.plotly_chart(fig_clf_metrics, use_container_width=True)
        
        st.markdown("---")
        
        # ========== MODEL DETAILS ==========
        st.markdown("#### Model Details")
        
        tabs_clf = st.tabs(list(clf_results.keys()))
        
        for tab_clf, model_name in zip(tabs_clf, clf_results.keys()):
            with tab_clf:
                metrics = clf_results[model_name]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"""
                    **Classification Metrics:**
                    - **Accuracy:** {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)
                    - **F1 Score:** {metrics['f1']:.4f}
                    - **Precision:** {metrics['precision']:.4f}
                    - **Recall:** {metrics['recall']:.4f}
                    """)
                
                with col2:
                    st.markdown(f"""
                    **What This Means:**
                    - Correctly classifies {metrics['accuracy']*100:.1f}% of students
                    - F1 balances precision and recall
                    - Precision: How many identified risks are real
                    - Recall: How many actual risks are caught
                    """)
    
    # ============================================================================
    # 3. SKILL RETENTION
    # ============================================================================
    else:
        st.markdown("### Predicting Skill Retention Score")
        st.write("Regression models to predict how well students will retain learned skills based on learning patterns and demographics.")
        
        X = ml_df[['Weekly_GenAI_Hours', 'Perceived_AI_Dependency', 
                   'Prompt_Engineering_Skill_encoded', 'Pre_Semester_GPA',
                   'Anxiety_Level_During_Exams', 'Major_Category_encoded']]
        y = ml_df['Skill_Retention_Score']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        retention_models = {
            'Linear Regression': LinearRegression(),
            'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
        }
        
        retention_results = {}
        for name, model in retention_models.items():
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            mape = mean_absolute_percentage_error(y_test, y_pred)
            
            retention_results[name] = {
                'model': model,
                'y_pred': y_pred,
                'r2': r2,
                'rmse': rmse,
                'mae': mae,
                'mape': mape,
                'residuals': y_test - y_pred
            }
        
        best_retention_name = max(retention_results.items(), key=lambda x: x[1]["r2"])[0]
        best_retention_metrics = retention_results[best_retention_name]
        
        # ========== TOP METRICS ==========
        st.markdown("#### Model Performance Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card1 metric-card-success">
                <div class="metric-label1">Best Model</div>
                <div class="metric-value1">{best_retention_name.split()[0]}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card1">
                <div class="metric-label1">R² Score</div>
                <div class="metric-value1">{best_retention_metrics['r2']:.3f}</div>
                <div style="font-size: 12px;">Explains {best_retention_metrics['r2']*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card1">
                <div class="metric-label1">RMSE</div>
                <div class="metric-value1">{best_retention_metrics['rmse']:.3f}</div>
                <div style="font-size: 12px;">Retention %</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="metric-card1">
                <div class="metric-label1">MAE</div>
                <div class="metric-value1">{best_retention_metrics['mae']:.3f}</div>
                <div style="font-size: 12px;">Avg Error</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # ========== COMPARISON TABLE ==========
        st.markdown("#### Model Comparison Summary")
        
        retention_comparison_df = pd.DataFrame({
            'Model': list(retention_results.keys()),
            'R² Score': [retention_results[m]['r2'] for m in retention_results.keys()],
            'RMSE': [retention_results[m]['rmse'] for m in retention_results.keys()],
            'MAE': [retention_results[m]['mae'] for m in retention_results.keys()],
            'MAPE (%)': [retention_results[m]['mape'] * 100 for m in retention_results.keys()],
        }).sort_values('R² Score', ascending=False)
        
        st.dataframe(retention_comparison_df, use_container_width=True, hide_index=True)
        
        st.markdown("---")

        # ========== FEATURE IMPORTANCE ==========
        st.markdown("#### Feature Importance Analysis")
        
        rf_ret_model = retention_results["Random Forest"]["model"]
        feature_importance_ret = pd.DataFrame({
            "Feature": X.columns,
            "Importance": rf_ret_model.feature_importances_
        }).sort_values("Importance", ascending=False)
        
        col_ret_feat1, col_ret_feat2 = st.columns([2, 1])
        
        with col_ret_feat1:
            fig_ret_feat = go.Figure()
            fig_ret_feat.add_trace(go.Bar(
                y=feature_importance_ret['Feature'],
                x=feature_importance_ret['Importance'],
                orientation='h',
                marker=dict(
                    color=feature_importance_ret['Importance'],
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Importance Score")
                ),
                text=[f"{val:.4f}" for val in feature_importance_ret['Importance']],
                textposition='auto',
                hovertemplate='<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>'
            ))
            
            fig_ret_feat.update_layout(
                title='What Drives Skill Retention?',
                xaxis_title='Importance Score',
                yaxis_title='',
                height=400,
                plot_bgcolor='rgba(240, 240, 240, 0.3)',
                paper_bgcolor='white',
                margin=dict(l=220)
            )
            
            st.plotly_chart(fig_ret_feat, use_container_width=True)
        
        with col_ret_feat2:
            top_3_ret = feature_importance_ret.head(3)
            st.markdown("**🔝 Top 3 Factors:**")
            for idx, (_, row) in enumerate(top_3_ret.iterrows(), 1):
                st.markdown(f"{idx}. **{row['Feature']}**  \n   {row['Importance']:.1%}")
            
            st.markdown(f"""
            <div class="insight-box" style="margin-top: 20px;">
                <b>💬 Key Insight:</b> Prompt_Engineering_Skill_encoded and Weekly_GenAI_Hours
                are the strongest predictors of burnout risk.
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # ========== METRICS COMPARISON ==========
        st.markdown("#### Detailed Metrics Comparison")
        
        fig_retention_metrics = make_subplots(
            rows=2, cols=2,
            subplot_titles=('R² Score', 'RMSE', 'MAE', 'MAPE (%)'),
            specs=[[{'type': 'bar'}, {'type': 'bar'}], [{'type': 'bar'}, {'type': 'bar'}]],
            vertical_spacing=0.15,
            horizontal_spacing=0.12
        )
        
        model_names_ret = list(retention_results.keys())
        r2_values_ret = [retention_results[m]['r2'] for m in model_names_ret]
        rmse_values_ret = [retention_results[m]['rmse'] for m in model_names_ret]
        mae_values_ret = [retention_results[m]['mae'] for m in model_names_ret]
        mape_values_ret = [retention_results[m]['mape'] * 100 for m in model_names_ret]
        
        colors_ret = ['#667eea' if name == best_retention_name else '#a0aec0' for name in model_names_ret]
        
        fig_retention_metrics.add_trace(
            go.Bar(x=model_names_ret, y=r2_values_ret, marker_color=colors_ret,
                   text=[f"{v:.4f}" for v in r2_values_ret], textposition='auto',
                   showlegend=False),
            row=1, col=1
        )
        fig_retention_metrics.update_yaxes(range=[0, 1], row=1, col=1)
        
        fig_retention_metrics.add_trace(
            go.Bar(x=model_names_ret, y=rmse_values_ret, marker_color=colors_ret,
                   text=[f"{v:.4f}" for v in rmse_values_ret], textposition='auto',
                   showlegend=False),
            row=1, col=2
        )
        
        fig_retention_metrics.add_trace(
            go.Bar(x=model_names_ret, y=mae_values_ret, marker_color=colors_ret,
                   text=[f"{v:.4f}" for v in mae_values_ret], textposition='auto',
                   showlegend=False),
            row=2, col=1
        )
        
        fig_retention_metrics.add_trace(
            go.Bar(x=model_names_ret, y=mape_values_ret, marker_color=colors_ret,
                   text=[f"{v:.2f}%" for v in mape_values_ret], textposition='auto',
                   showlegend=False),
            row=2, col=2
        )
        
        fig_retention_metrics.update_yaxes(title_text="Score", row=1, col=1)
        fig_retention_metrics.update_yaxes(title_text="Retention %", row=1, col=2)
        fig_retention_metrics.update_yaxes(title_text="Retention %", row=2, col=1)
        fig_retention_metrics.update_yaxes(title_text="Percentage", row=2, col=2)
        
        fig_retention_metrics.update_layout(
            height=600,
            title_text="Performance Metrics Comparison",
            plot_bgcolor='rgba(240, 240, 240, 0.2)',
            paper_bgcolor='white',
            font=dict(family="Arial, sans-serif", size=11)
        )
        
        st.plotly_chart(fig_retention_metrics, use_container_width=True)
        
        st.markdown("---")
        
        # ========== RESIDUAL ANALYSIS ==========
        st.markdown("#### Prediction Accuracy Analysis")
        
        best_ret_preds = retention_results[best_retention_name]['y_pred']
        retention_residuals = retention_results[best_retention_name]['residuals']
        
        col_ret_res1, col_ret_res2 = st.columns(2)
        
        with col_ret_res1:
            fig_ret_residuals = go.Figure()
            
            fig_ret_residuals.add_trace(go.Scatter(
                x=best_ret_preds,
                y=retention_residuals,
                mode='markers',
                marker=dict(
                    size=8,
                    color=retention_residuals,
                    colorscale='RdBu',
                    showscale=True,
                    colorbar=dict(title="Residual"),
                    line=dict(width=1, color='white'),
                    opacity=0.7
                ),
                text=[f"Pred: {pred:.2f}<br>Error: {res:.2f}" 
                      for pred, res in zip(best_ret_preds, retention_residuals)],
                hovertemplate='%{text}<extra></extra>'
            ))
            
            fig_ret_residuals.add_hline(y=0, line_dash="dash", line_color="darkred", line_width=2)
            
            fig_ret_residuals.update_layout(
                title='Residuals vs Predicted Retention',
                xaxis_title='Predicted Skill Retention Score',
                yaxis_title='Prediction Error',
                height=450,
                plot_bgcolor='rgba(240, 240, 240, 0.3)',
                paper_bgcolor='white',
                showlegend=False
            )
            
            st.plotly_chart(fig_ret_residuals, use_container_width=True)
        
        with col_ret_res2:
            fig_ret_dist = go.Figure()
            
            fig_ret_dist.add_trace(go.Histogram(
                x=retention_residuals,
                nbinsx=20,
                marker=dict(
                    color='rgba(102, 126, 234, 0.7)',
                    line=dict(color='rgba(102, 126, 234, 1.0)', width=1.5)
                ),
                name='Error Distribution'
            ))
            
            mean_ret_res = retention_residuals.mean()
            std_ret_res = retention_residuals.std()
            x_ret_range = np.linspace(retention_residuals.min(), retention_residuals.max(), 100)
            y_ret_normal = (1 / (std_ret_res * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_ret_range - mean_ret_res) / std_ret_res) ** 2)
            y_ret_normal = y_ret_normal * len(retention_residuals) * (retention_residuals.max() - retention_residuals.min()) / 20
            
            fig_ret_dist.add_trace(go.Scatter(
                x=x_ret_range,
                y=y_ret_normal,
                mode='lines',
                name='Normal Distribution',
                line=dict(color='red', width=3)
            ))
            
            fig_ret_dist.update_layout(
                title='Error Distribution',
                xaxis_title='Prediction Error',
                yaxis_title='Frequency',
                height=450,
                plot_bgcolor='rgba(240, 240, 240, 0.3)',
                paper_bgcolor='white',
                legend=dict(x=0.65, y=0.95)
            )
            
            st.plotly_chart(fig_ret_dist, use_container_width=True)
        
        # Error Statistics
        st.markdown("#### Error Statistics")
        
        col_ret_stat1, col_ret_stat2, col_ret_stat3, col_ret_stat4 = st.columns(4)
        
        with col_ret_stat1:
            st.metric("Median Error", f"{np.median(np.abs(retention_residuals)):.3f}")
        with col_ret_stat2:
            st.metric("Max Error", f"{np.max(np.abs(retention_residuals)):.3f}")
        with col_ret_stat3:
            pct_ret_5 = (np.abs(retention_residuals) <= 5).sum() / len(retention_residuals) * 100
            st.metric("Within ±5%", f"{pct_ret_5:.1f}%")
        with col_ret_stat4:
            pct_ret_10 = (np.abs(retention_residuals) <= 10).sum() / len(retention_residuals) * 100
            st.metric("Within ±10%", f"{pct_ret_10:.1f}%")
        
        st.markdown("---")
        
        # ========== MODEL DETAILS ==========
        st.markdown("#### Model Details")
        
        tabs_ret = st.tabs(list(retention_results.keys()))
        
        for tab_ret, model_name in zip(tabs_ret, retention_results.keys()):
            with tab_ret:
                metrics = retention_results[model_name]
                
                if metrics['r2'] >= 0.90:
                    rating = "⭐⭐⭐⭐⭐ Excellent"
                elif metrics['r2'] >= 0.80:
                    rating = "⭐⭐⭐⭐ Strong"
                elif metrics['r2'] >= 0.70:
                    rating = "⭐⭐⭐ Good"
                else:
                    rating = "⭐⭐ Moderate"
                
                st.markdown(f"### {rating}")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"""
                    **Performance Metrics:**
                    - **R² Score:** {metrics['r2']:.4f}
                    - **RMSE:** {metrics['rmse']:.4f}
                    - **MAE:** {metrics['mae']:.4f}
                    - **MAPE:** {metrics['mape']*100:.2f}%
                    """)
                
                with col2:
                    st.markdown(f"""
                    **Interpretation:**
                    - Explains {metrics['r2']*100:.1f}% of retention variation
                    - Average prediction error: ±{metrics['mae']:.2f}%
                    - Relative error: {metrics['mape']*100:.1f}%
                    - Model consistency: {(1-metrics['mape'])*100:.1f}%
                    """)


# ============================================================================
# CUSTOM STYLING
# ============================================================================
st.markdown("""
    <style>
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 25px;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 8px 16px rgba(0,0,0,0.15);
        margin: 10px 0;
    }
    .prediction-card-success {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
    }
    .prediction-card-warning {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
    }
    .prediction-card-info {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .prediction-value {
        font-size: 48px;
        font-weight: bold;
        margin: 15px 0;
        letter-spacing: 2px;
    }
    .prediction-label {
        font-size: 16px;
        opacity: 0.95;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 600;
    }
    .prediction-subtitle {
        font-size: 14px;
        opacity: 0.85;
        margin-top: 8px;
    }
    .insight-panel {
        background: #f0f4ff;
        border-left: 5px solid #667eea;
        padding: 20px;
        border-radius: 8px;
        margin: 15px 0;
    }
    .comparison-metric {
        background: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
        border: 1px solid #e9ecef;
    }
    .recommendation-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        margin: 15px 0;
    }
    .success-recommendation {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
    }
    .warning-recommendation {
        background: linear-gradient(135deg, #f39c12 0%, #e74c3c 100%);
    }
    .feature-slider-label {
        font-weight: 600;
        font-size: 13px;
        color: #333;
        margin-bottom: 5px;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# TAB 4: PREDICTIONS INTERFACE
# ============================================================================

st.markdown("""
<style>
    /* Root Design Tokens */
    :root {
        --primary-dark: #1e293b;
        --primary-light: #f8fafc;
        --accent-blue: #3b82f6;
        --accent-blue-light: #eff6ff;
        --success: #10b981;
        --warning: #f59e0b;
        --danger: #ef4444;
        --neutral-200: #e2e8f0;
        --neutral-300: #cbd5e1;
        --neutral-500: #64748b;
        --neutral-600: #475569;
        --border-radius: 12px;
        --transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    
    /* Typography & Spacing */
    body {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
        color: var(--primary-dark);
        line-height: 1.6;
    }
    
    /* Section Header */
    .results-header {
        margin: 0.8rem 0 0.8rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid var(--neutral-200);
    }
    
    .results-header h2 {
        font-size: 1.75rem;
        font-weight: 700;
        color: var(--primary-dark);
        margin: 0;
        letter-spacing: -0.5px;
    }
    
    .results-header p {
        font-size: 0.95rem;
        color: var(--neutral-500);
        margin: 0.5rem 0 0 0;
    }
    
    /* Prediction Cards - Enhanced */
    .prediction-card {
        background: white;
        border-radius: var(--border-radius);
        padding: 1.75rem 1.5rem;
        border: 1px solid var(--neutral-200);
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        transition: var(--transition);
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        height: 100%;
        position: relative;
        overflow: hidden;
    }
    
    .prediction-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, var(--accent-blue), transparent);
        opacity: 0;
        transition: opacity 0.3s ease;
    }
    
    .prediction-card:hover {
        border-color: var(--neutral-300);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
    }
    
    .prediction-card:hover::before {
        opacity: 1;
    }
    
    .prediction-card-info::before {
        background: linear-gradient(90deg, var(--accent-blue), var(--accent-blue)) !important;
    }
    
    /* Card Content */
    .prediction-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: var(--neutral-600);
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.75rem;
        display: block;
    }
    
    .prediction-value {
        font-size: 2.5rem;
        font-weight: 800;
        color: var(--primary-dark);
        line-height: 1;
        margin-bottom: 0.5rem;
        letter-spacing: -1px;
    }
    
    .prediction-subtitle {
        font-size: 0.9rem;
        color: var(--neutral-500);
        font-weight: 500;
    }
    
    /* Risk Status Cards */
    .risk-low {
        background: linear-gradient(135deg, #ecfdf5 0%, #f0fdf4 100%);
        border-color: #d1fae5;
    }
    
    .risk-low .prediction-value {
        color: var(--success);
    }
    
    .risk-moderate {
        background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
        border-color: #fde68a;
    }
    
    .risk-moderate .prediction-value {
        color: var(--warning);
    }
    
    .risk-high {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border-color: #fecaca;
    }
    
    .risk-high .prediction-value {
        color: var(--danger);
    }
    
    /* Analysis Section */
    .analysis-section {
        margin-top: 2.5rem;
        padding-top: 2rem;
        border-top: 2px solid var(--neutral-200);
    }
    
    .analysis-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: var(--primary-dark);
        margin-bottom: 1.75rem;
        letter-spacing: -0.3px;
    }
    
    .chart-container {
        background: white;
        border-radius: var(--border-radius);
        border: 1px solid var(--neutral-200);
        padding: 1.5rem;
        margin-bottom: 1.5rem;
    }
    
    .chart-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: var(--primary-dark);
        margin-bottom: 1rem;
        letter-spacing: -0.2px;
    }
    
    /* Insights & Recommendations */
    .insights-container {
        background: white;
        border-radius: var(--border-radius);
        border: 1px solid var(--neutral-200);
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        margin-top: 0;
        margin-bottom: 0;
        margin-left: 1;
        margin-right: 0;
        overflow: hidden;
    }
    
    .insights-panel {
        padding-top: 1rem;
        padding-bottom: 1rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }
    
    .insights-panel:first-child {
        border-bottom: 2px solid var(--neutral-200);
    }
    
    .insights-panel h4 {
        font-size: 1.5rem;
        font-weight: 700;
        color: var(--primary-dark);
        margin: 0 0 0.75rem 0;
        padding-bottom: 0;
        margin-top: 0rem;
        margin-bottom: 0rem
        margin-left: 1rem
        border-bottom: none;
        letter-spacing: -0.2px;
    }
    
    .insight-item,
    .recommendation-item {
        display: flex;
        align-items: flex-start;
        margin-bottom: 0.75rem;
        padding: 0.5rem;
        border-radius: 8px;
        background: var(--primary-light);
        transition: var(--transition);
    }
    
    .insight-item:hover,
    .recommendation-item:hover {
        background: var(--accent-blue-light);
        transform: translateX(4px);
    }
    
    .insight-item::before,
    .recommendation-item::before {
        content: '';
        display: inline-block;
        width: 20px;
        height: 20px;
        min-width: 20px;
        margin-right: 0.5rem;
        margin-top: 2px;
        background-size: contain;
        background-repeat: no-repeat;
    }
    
    .insight-item::before {
        background-image: url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="%2310b981" stroke-width="2"><circle cx="12" cy="12" r="10"/><polyline points="12 16 12 12 9 9"/></circle></svg>');
    }
    
    .recommendation-item::before {
        background-image: url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="%233b82f6" stroke-width="2"><path d="M13 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/><polyline points="13 2 13 9 20 9"/></polyline></svg>');
    }
    
    .insight-text,
    .recommendation-text {
        font-size: 0.95rem;
        line-height: 1.6;
        color: var(--primary-dark);
        word-wrap: break-word;
        overflow-wrap: break-word;
    }
    
    /* Section description text */
    .section-description {
        color: #64748b;
        font-size: 0.95rem;
        line-height: 1.6;
        margin-bottom: 1.75rem;
        font-weight: 400;
    }
    
    .chart-description {
        color: #64748b;
        font-size: 0.9rem;
        margin-bottom: 1rem;
        line-height: 1.6;
    }
    
    /* Panel section headers */
    .insights-panel h4 {
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    
    /* Divider */
    .section-divider {
        height: 2px;
        background: linear-gradient(90deg, var(--neutral-200), transparent);
        margin: 2.5rem 0;
        border: none;
    }
</style>
""", unsafe_allow_html=True)

with tab4:
    st.title("Make Predictions")
    
    prediction_type = st.radio(
        "Select Prediction Type",
        ["Predict Student GPA", "Assess Burnout Risk", "Estimate Skill Retention"],
        horizontal=True
    )
    
    st.markdown("---")
    
    # ============================================================================
    # 1. GPA PREDICTION
    # ============================================================================
    if prediction_type == "Predict Student GPA":
        st.markdown("### Student GPA Prediction Model")
        st.write("Enter student details to predict post-semester GPA performance.")
        
        # Prepare dataset for context
        X = ml_df[['Pre_Semester_GPA', 'Weekly_GenAI_Hours', 'Traditional_Study_Hours',
                   'Perceived_AI_Dependency', 'Tool_Diversity', 'Anxiety_Level_During_Exams',
                   'Prompt_Engineering_Skill_encoded', 'Institutional_Policy_encoded']]
        y = ml_df['Post_Semester_GPA']
        
        # Calculate dataset statistics for reference
        dataset_stats = {
            'avg_gpa': y.mean(),
            'max_gpa': y.max(),
            'min_gpa': y.min(),
            'std_gpa': y.std()
        }

        
        st.markdown("#### Student Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            pre_gpa = st.slider("Pre-Semester GPA", 1.0, 4.0, 3.2, 0.1, 
                               help="Student's GPA from previous semester")
            
            st.markdown("**Study Patterns**")
            study_hours = st.slider("Traditional Study Hours/Week", 0.0, 40.0, 12.0, 0.5,
                                   help="Hours spent on traditional learning methods per week")
            
            weekly_ai = st.slider("Weekly GenAI Hours", 0.0, 40.0, 8.0, 0.5,
                                 help="Hours spent using AI tools per week")
            
            tool_diversity = st.slider("Number of AI Tools Used", 1, 5, 3,
                                      help="How many different AI tools student uses (1-5)")
        
        with col2:
            ai_dependency = st.slider("AI Dependency Level (1-10)", 1, 10, 3,
                                     help="How much student relies on AI tools (1=Not at all, 10=Completely dependent)")
            
            anxiety = st.slider("Exam Anxiety Level (1-10)", 1, 10, 4,
                               help="Student's anxiety during exams (1=None, 10=Severe)")
            
            st.markdown("**Skills & Policies**")
            prompt_skill = st.selectbox("Prompt Engineering Skill Level", 
                                       ["Beginner", "Intermediate", "Advanced"],
                                       help="Proficiency in writing effective AI prompts")
            
            policy = st.selectbox("Institutional AI Policy", 
                                 ["Allowed_With_Citation", "Strictly_Ban", "Actively_Encouraged"],
                                 help="University's stance on AI tool usage")
        
        # Prediction button
        if st.button("Generate GPA Prediction", use_container_width=True, key="gpa_predict"):
            
            # Encode categorical variables
            prompt_skill_map = {"Beginner": 0, "Intermediate": 1, "Advanced": 2}
            policy_map = {"Allowed_With_Citation": 0, "Strictly_Ban": 1, "Actively_Encouraged": 2}
            
            input_data = np.array([[pre_gpa, weekly_ai, study_hours, ai_dependency, tool_diversity,
                                  anxiety, prompt_skill_map[prompt_skill], policy_map[policy]]])
            
            # Train model
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            model = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
            model.fit(X_train_scaled, y_train)
            
            # Make prediction
            input_scaled = scaler.transform(input_data)
            prediction = model.predict(input_scaled)[0]
            
            # Calculate model confidence (R² on test set)
            y_pred_test = model.predict(X_test_scaled)
            model_r2 = r2_score(y_test, y_pred_test)
            confidence = model_r2 * 100
            
            st.markdown("---")
             
# ============================================================================
# PREDICTION RESULTS SECTION
# ============================================================================
            st.markdown("""
                        <div class="results-header">
                        <h2>Prediction Results</h2>
                        <p>
                        Comprehensive analysis of predicted post-semester academic performance 
                        based on your current study habits, AI tool usage, and academic metrics. 
                        This forecast uses machine learning to estimate your likely GPA trajectory
                        and highlight key factors that may impact your success.
                        </p></div>""", unsafe_allow_html=True)
            
            # Main prediction display
            col1, col2, col3 = st.columns(3, gap="medium")
            with col1:
                st.markdown(f"""
                            <div class="prediction-card prediction-card-info">
                            <div class="prediction-label">Predicted Post-Semester GPA</div>
                            <div class="prediction-value">{prediction:.2f}</div>
                            <div class="prediction-subtitle">Your estimated GPA at the end of this semester based on current trajectory</div>
                            </div>""", unsafe_allow_html=True)
            
            with col2:
                # Determine performance category
                if prediction >= 3.5:
                    risk = "Low Risk"
                    risk_class = "risk-low"
                elif prediction >= 3.0:
                    risk = "Moderate"
                    risk_class = "risk-moderate"
                else:
                    risk = "High Risk"
                    risk_class = "risk-high"

                risk_colors = {
                'Low Risk': '#10b981',
                'Medium Risk': '#f59e0b',
                'High Risk': '#ef4444'}
                st.markdown(f"""
                            <div class="prediction-card {risk_class} style="border-left: 6px solid {risk_colors[risk]}; padding: 1rem; margin-bottom: 1rem;">">
                            <div class="prediction-label">Risk Status</div>
                            <div style="font-size: 1.25rem; font-weight: 700; color: var(--primary-dark); margin-bottom: 0.5rem;">{risk}</div>
                            <div class="prediction-subtitle">Assessment of academic performance sustainability</div>
                            </div>""", unsafe_allow_html=True)
            with col3:
                st.markdown(f"""
                            <div class="prediction-card">
                            <div class="prediction-label">Model Confidence</div>
                            <div class="prediction-value">{confidence:.1f}%</div>
                            <div class="prediction-subtitle">Statistical reliability of this forecast based on model training data</div>
                            </div>""", unsafe_allow_html=True)
                
            st.markdown("""
                        <div class="analysis-section">
                        <h3 class="analysis-title">Detailed Analysis</h3>
                        <p style="color: #64748b; font-size: 0.95rem; margin-bottom: 1.75rem; line-height: 1.6;">
                        This section provides deeper insights into your predicted academic performance, 
                        comparing your trajectory against historical dataset benchmarks while also 
                        visualizing the confidence interval of the prediction model. It highlights not 
                        only where you currently stand but also the degree of certainty behind the forecast, 
                        offering a clearer perspective on potential outcomes and areas of improvement.
                        </p></div>""", unsafe_allow_html=True)
            
            # Comparison with dataset
            col1, col2 = st.columns(2, gap="medium")
            with col1:
                st.markdown("""
                            <div class="chart-container">
                            <div class="chart-title">Performance Comparison</div>
                            <p style="color: #64748b; font-size: 0.9rem; margin-bottom: 1rem;">
                            Your predicted GPA benchmarked against the distribution from the full dataset. This shows where your forecast falls relative to average, maximum, and minimum performance in our training cohort.
                            </p></div>""", unsafe_allow_html=True)
                
                # FIXED: Properly formed dictionary with opening brace and comma
                comparison_data = {
                    'Metric': ['Predicted GPA', 'Dataset Average', 'Dataset Max', 'Dataset Min'],
                    'Value': [float(prediction), float(dataset_stats['avg_gpa']), 
                             float(dataset_stats['max_gpa']), float(dataset_stats['min_gpa'])]
                }
                comparison_df = pd.DataFrame(comparison_data)
                
                fig_comparison = go.Figure()
                
                fig_comparison.add_trace(go.Bar(
                    y=comparison_df['Metric'].tolist(),
                    x=comparison_df['Value'].tolist(),
                    orientation='h',
                    marker=dict(
                        color=['#3b82f6' if i == 0 else '#cbd5e1' for i in range(len(comparison_df))],
                        line=dict(color='rgba(0,0,0,0)', width=0),
                        cornerradius=6),
                    text=[f"{v:.2f}" for v in comparison_df['Value']],
                    textposition='auto',
                    textfont=dict(size=12, color='#1e293b', family='system-ui'),
                    hovertemplate='<b>%{y}</b><br>GPA: %{x:.2f}<extra></extra>',
                    hoverlabel=dict(bgcolor='white', font=dict(color='#1e293b', size=12))))
                
                # ✅ FIXED: Use nested dict syntax for axis titles
                fig_comparison.update_layout(
                    xaxis=dict(
                        title=dict(text='GPA Score', font=dict(size=12, color='#64748b')),
                        showgrid=True,
                        gridwidth=1,
                        gridcolor='rgba(226, 232, 240, 0.5)',
                        zeroline=False
                    ),
                    yaxis=dict(
                        showgrid=False
                    ),
                    height=400,
                    plot_bgcolor='rgba(248, 250, 252, 1)',
                    paper_bgcolor='white',
                    showlegend=False,
                    margin=dict(l=140, r=20, t=20, b=40),
                    font=dict(family='system-ui', color='#1e293b'),
                    hovermode='closest')
                st.plotly_chart(fig_comparison, use_container_width=True, config={'displayModeBar': False})
            
            with col2:
                st.markdown("""
                            <div class="chart-container">
                            <div class="chart-title">Prediction Confidence Range</div>
                            <p style="color: #64748b; font-size: 0.9rem; margin-bottom: 1rem;">
                            Gauge showing your predicted GPA relative to the 1.0–4.0 scale. The colored zones indicate risk levels: red (below 2.0), orange (2.0–3.0), green (3.0–3.5), and optimal (above 3.5). The red threshold marks 3.5 as a strong GPA target.
                            </p></div>""", unsafe_allow_html=True)
                # Calculate confidence interval
                lower_bound = max(1.0, prediction - 0.5)
                upper_bound = min(4.0, prediction + 0.5)
                
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=float(prediction),
                    title={'text': "Predicted GPA", 'font': {'size': 14, 'color': '#64748b'}},
                    delta={'reference': float(dataset_stats['avg_gpa']), 'suffix': " from avg", 'font': {'size': 12}},
                    number={'font': {'size': 36, 'color': '#1e293b', 'family': 'system-ui'}, 'valueformat': '.2f'},
                    gauge={
                        'axis': {'range': [1, 4], 'tickcolor': '#cbd5e1'},
                        'bar': {'color': "#3b82f6", 'thickness': 0.8},
                        'bgcolor': 'white',
                        'borderwidth': 2,
                        'bordercolor': '#e2e8f0',
                        'steps': [
                            {'range': [1, 2], 'color': "rgba(239, 68, 68, 0.1)"},
                            {'range': [2, 3], 'color': "rgba(245, 158, 11, 0.1)"},
                            {'range': [3, 3.5], 'color': "rgba(34, 197, 94, 0.1)"},
                            {'range': [3.5, 4], 'color': "rgba(16, 185, 129, 0.1)"}],
                        'threshold': {
                            'line': {'color': "#ef4444", 'width': 3},
                            'thickness': 0.8,
                            'value': 3.5}}))
                
                fig_gauge.update_layout(
                    height=400,
                    paper_bgcolor='white',
                    plot_bgcolor='white',
                    font=dict(color="#1e293b", size=12, family='system-ui'),
                    margin=dict(l=20, r=20, t=50, b=20))
                st.plotly_chart(fig_gauge, use_container_width=True, config={'displayModeBar': False})
            
            st.markdown("""
            <div class="analysis-section">
            <h3 class="analysis-title">Key Insights & Recommendations</h3>
            <p style="color: #64748b; font-size: 0.95rem; margin-bottom: 1.75rem; line-height: 1.6;">
            Based on your input data, the model has identified specific patterns that may impact your academic success. Review the insights below to understand key factors in your prediction, then consider the actionable recommendations tailored to your situation.
            </p>
            </div>""", unsafe_allow_html=True)
            
            insights = []
            recommendations = []
            if pre_gpa < 2.5:
                insights.append("Your previous GPA is below 2.5, which suggests you may be struggling with foundational concepts or study strategies. This is a critical threshold that typically requires targeted academic intervention.")
                recommendations.append("Enroll in tutoring services or academic coaching programs that focus on study skills, time management, and content mastery. Many institutions offer free peer tutoring and study groups.")
            
            if weekly_ai > 20 and anxiety > 7:
                insights.append("Your combination of heavy AI tool usage (over 20 hours weekly) paired with high anxiety levels suggests you may be developing an unhealthy reliance on AI assistance, potentially undermining deep learning.")
                recommendations.append("Establish \"AI-free\" study blocks where you work independently first, then use AI to verify or supplement your work. This builds confidence and genuine understanding of material.")
            
            if study_hours < 5:
                insights.append("Your weekly study time falls below 5 hours, which is significantly below the recommended 10–15 hours for maintaining competitive academic performance at the university level.")
                recommendations.append("Create a structured study schedule with specific, time-blocked sessions for each course. Start with 5 hours weekly and gradually increase to 10–12 hours as you build better study habits.")
            
            if ai_dependency > 7 and prompt_skill == "Beginner":
                insights.append("You're heavily dependent on AI tools (dependency score above 7) while still at a beginner level with prompt engineering. This mismatch often leads to poor-quality outputs that waste time and confuse learning.")
                recommendations.append("Invest time in formal prompt engineering training through online courses or workshops. Platforms like Coursera and edX offer micro-credentials in AI literacy and effective tool usage.")
            
            if tool_diversity > 4:
                insights.append("You're using over 4 different academic tools simultaneously. While variety can be beneficial, managing too many platforms often leads to context-switching costs and reduced productivity.")
                recommendations.append("Audit your current tools and identify your top 2–3 that deliver the most value. Master those deeply rather than spreading effort across many mediocre implementations.")
            
            if not insights:
                insights.append("Your study patterns show balance across multiple dimensions: reasonable AI usage, adequate study time, and appropriate tool selection. This suggests you're making intentional, thoughtful choices about your learning approach.")
                recommendations.append("Maintain your current habits and continue monitoring your progress. Regular self-assessment will help you catch any emerging issues early and adjust as coursework demands increase.")
            
            st.markdown("""
            <div class="insights-container">
            <div class="insights-panel">
            <h4>Key Insights</h4>
            """, unsafe_allow_html=True)
            
            for insight in insights:
                st.markdown(f"""
                <div class="insight-item">
                <div class="insight-text">{insight}</div>
                </div>""", unsafe_allow_html=True)
            
            st.markdown("""
            </div>
            <div class="insights-container">
            <div class="insights-panel">
            <h4>Recommendations</h4>
            """, unsafe_allow_html=True)
            for rec in recommendations:
                st.markdown(f"""
                <div class="recommendation-item">
                <div class="recommendation-text">{rec}</div>
                </div>""", unsafe_allow_html=True)
            st.markdown("""</div></div></div>""", unsafe_allow_html=True)
            # Input feature visualization
            
            st.markdown("""
                        <div class="analysis-section">
                        <h3 class="analysis-title">What Drives Your GPA?</h3>
                        <p style="color: #64748b; font-size: 0.95rem; margin-bottom: 1.75rem; line-height: 1.6;">
                        Analysis of which factors most strongly influence your predicted post-semester GPA. Features are 
                        ranked by model importance—darker red indicates stronger predictive power for academic performance.
                        </p></div>""", unsafe_allow_html=True)

            importances = model.feature_importances_
            normalized_importances = importances / importances.sum()  # Convert to percentages
            feature_data = {
                'Feature': ['Pre-Semester GPA', 'Weekly AI Hours', 'Study Hours', 'AI Dependency', 
                'Tool Diversity', 'Exam Anxiety','Prompt_Engineering_Skill_encoded', 'Institutional_Policy_encoded'],
                'Value': [pre_gpa, weekly_ai, study_hours, ai_dependency, tool_diversity, anxiety],
                'Importance':  normalized_importances.tolist()}  # ✅ From model, not hardcoded
            
            fig_features = go.Figure()
            # Normalize importance for color scaling
            norm_importance = [imp * 100 for imp in feature_data['Importance']]

            # Create hover text with value and importance
            hover_text = [f"<b>{feature}</b><br>Value: {val}<br>Importance: {imp:.2f}%" 
                          for feature, val, imp in zip(feature_data['Feature'], feature_data['Value'], norm_importance)]

            fig_features.add_trace(go.Scatter(
                x=feature_data['Value'],
                y=feature_data['Feature'],
                mode='markers+lines+text',
                marker=dict(
                    size=16,
                    color=norm_importance,
                    colorscale='Turbo',
                    showscale=True,
                    colorbar=dict(title='Importance %', thickness=15, len=0.7)),
                line=dict(color='lightgray', width=2),
                text=[f"<b>{val}</b><br>({imp:.2f}%)" for val, imp in zip(feature_data['Value'], norm_importance)],
                textposition='middle right',
                textfont=dict(size=11, color='black', family='Arial Black'),
                hovertext=hover_text,
                hoverinfo='text',
                orientation='h'))

            fig_features.update_layout(
                title='<b>Student Profile: Feature Values (colored by importance)</b>',
                xaxis_title='<b>Input Value</b>',
                yaxis_title='<b>Features</b>',
                height=450,
                showlegend=False,
                hovermode='closest',
                font=dict(size=12, family='Arial, sans-serif'),
                yaxis=dict(tickfont=dict(size=12, family='Arial Black')),
               xaxis=dict(tickfont=dict(size=11)))

            st.plotly_chart(fig_features, use_container_width=True)
    
    # ============================================================================
    # 2. BURNOUT CLASSIFICATION
    # ============================================================================
    elif prediction_type == "Assess Burnout Risk":
        st.markdown("""
                    <div class="results-header">
                    <h2>Student Burnout Risk Assessment</h2>
                    <p>Evaluation of academic burnout risk based on workload 
                    intensity, stress levels, and engagement patterns with AI tools. Burnout 
                    is a serious concern affecting student wellbeing and academic outcomes. 
                    This assessment helps identify risk factors early so you can take preventive action.</p>
                    <h3 class="analysis-title">Burnout Risk Factors</h3>
                    <p style="color: #64748b; font-size: 0.95rem; margin-bottom: 0.5rem; line-height: 1.6;">
                    Input your current situation across multiple dimensions to assess your burnout risk. 
                    </p>
                    </div>""", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            weekly_ai_b = st.slider("Weekly GenAI Hours", 0, 40, 8, key="burnout_ai",
                           help="Total hours spent using AI tools per week")
            
            study_b = st.slider("Traditional Study Hours/Week", 0, 40, 12, key="burnout_study",
                           help="Hours spent on traditional learning activities per week")
            
            tools_b = st.slider("Number of AI Tools Used", 1, 5, 3, key="burnout_tools",
                           help="How many different AI tools you actively use")
        
        with col2:
            anxiety_b = st.slider("Exam Anxiety Level (1-10)", 1, 10, 4, key="burnout_anx",
                             help="Your typical stress/anxiety level during exams")
            
            ai_dep_b = st.slider("AI Dependency Level (1-10)", 1, 10, 3, key="burnout_dep",
                            help="How much you rely on AI tools to complete coursework")
            
            gpa_b = st.slider("Current Semester GPA", 1.0, 4.0, 3.3, key="burnout_gpa",
                         help="Your academic performance this semester")
            
        if st.button("Assess Burnout Risk", use_container_width=True, key="burnout_predict"):
                # Prepare input data
                input_data_b = np.array([[weekly_ai_b, ai_dep_b, study_b, anxiety_b, gpa_b, tools_b]])
                
                # Train model (using ml_df)
                X_b = ml_df[['Weekly_GenAI_Hours', 'Perceived_AI_Dependency', 'Traditional_Study_Hours',
                     'Anxiety_Level_During_Exams', 'Post_Semester_GPA', 'Tool_Diversity']]
                y_b = ml_df['Burnout_Risk_Level_encoded']
                
                burnout_dist = ml_df['Burnout_Risk_Level'].value_counts()
                
                X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(X_b, y_b, test_size=0.2, random_state=42)
                scaler_b = StandardScaler()
                X_train_scaled_b = scaler_b.fit_transform(X_train_b)
                X_test_scaled_b = scaler_b.transform(X_test_b)
                
                clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
                clf.fit(X_train_scaled_b, y_train_b)
                
                input_scaled_b = scaler_b.transform(input_data_b)
                prediction_b = clf.predict(input_scaled_b)[0]
                probabilities = clf.predict_proba(input_scaled_b)[0]
                
                burnout_labels = ['Low Risk', 'Medium Risk', 'High Risk']
                predicted_label = burnout_labels[prediction_b]
                
                y_pred_test = clf.predict(X_test_scaled_b)
                model_f1 = f1_score(y_test_b, y_pred_test, average='weighted')
                confidence_burnout = model_f1 * 100

                st.markdown("---")
                
                
                st.markdown("""
                            <div class="results-header">
                            <h2>Your Burnout Risk Assessment Results</h2>
                            <p>Based on your input data and advanced predictive modeling, here is your 
                            personalized burnout risk evaluation. This analysis not only highlights your
                             current risk level but also uncovers underlying drivers such as workload balance, 
                            study efficiency, and AI tool dependency. Alongside the forecast, you’ll 
                            receive actionable recommendations designed to strengthen resilience, 
                            optimize learning strategies, and support long-term academic success.</p>
                            </div>""", unsafe_allow_html=True)
                
                # Main prediction cards
                col1, col2, col3 = st.columns(3)
                
                risk_colors = {
                'Low Risk': '#10b981',
                'Medium Risk': '#f59e0b',
                'High Risk': '#ef4444'}
                
                with col1:
                    st.markdown(f"""
                    <div class="prediction-card">
                    <div class="prediction-label">Model Confidence</div>
                    <div class="prediction-value">{confidence_burnout:.1f}%</div>
                    <div class="prediction-subtitle">Statistical reliability of prediction</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    color = risk_colors[predicted_label]
                    st.markdown(f"""
                    <div class="prediction-card" style="background: linear-gradient(135deg, {color}15 0%, {color}25 100%); border-color: {color}40;">
                    <div class="prediction-label">Burnout Risk Level</div>
                    <div style="font-size: 1.25rem; font-weight: 700; color: {color};">{predicted_label}</div>
                    <div class="prediction-subtitle">Risk Assessment</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    highest_prob_idx = np.argmax(probabilities)
                    highest_prob = probabilities[highest_prob_idx] * 100
                    st.markdown(f"""
                    <div class="prediction-card">
                    <div class="prediction-label">Peak Probability</div>
                    <div class="prediction-value">{highest_prob:.1f}%</div>
                    <div class="prediction-subtitle">Strongest prediction indicator</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("---")

                st.markdown("""
                            <div class="analysis-section">
                            <h3 class="analysis-title">Burnout Risk Analysis</h3>
                            <p style="color: #64748b; font-size: 0.95rem; margin-bottom: 1.75rem; line-height: 1.6;">
                            Two perspectives on your predicted burnout risk: your individual probability distribution 
                            (left) and how your profile compares to the average student (right).
                            </p></div>""", unsafe_allow_html=True)
        
                col1, col2 = st.columns(2, gap="medium")
                
                with col1:
                    st.markdown("""
                                <div class="chart-container">
                                <div class="chart-title">Risk Probability Distribution</div>
                                <p style="color: #64748b; font-size: 1.1rem; margin-bottom: 1rem;">
                                Visually presents predicted probabilities across all defined 
                                risk levels, displaying separate horizontal bars for high, 
                                medium, and low risk categories with their respective probabilities (%) values.
                                </p>
                                </div>""", unsafe_allow_html=True)
                    fig_probs = go.Figure()
                    fig_probs.add_trace(go.Bar(
                        y=burnout_labels,
                        x=probabilities * 100,
                        orientation='h',
                        marker=dict(
                           color=['#10b981', '#f59e0b', '#ef4444'],
                           cornerradius=6),
                        text=[f"{p:.1f}%" for p in probabilities * 100],
                        textposition='auto',
                        textfont=dict(size=12, color='#1e293b', family='system-ui'),
                        hovertemplate='<b>%{y}</b><br>Probability: %{x:.1f}%<extra></extra>',
                        hoverlabel=dict(bgcolor='white', font=dict(color='#1e293b', size=12))))
            
                    # ✅ FIXED: Use nested dict syntax
                    fig_probs.update_layout(
                        xaxis=dict(
                          title=dict(text='Probability (%)', font=dict(size=12, color="#020b18")),
                          range=[0, 100],
                          showgrid=True,
                          gridwidth=1,
                          gridcolor='rgba(226, 232, 240, 0.5)'),
                        yaxis=dict(
                        showgrid=False),
                        height=450,
                        plot_bgcolor='rgba(248, 250, 252, 1)',
                        paper_bgcolor='white',
                        showlegend=False,
                        margin=dict(l=120, r=20, t=20, b=40),
                        font=dict(family='system-ui', color="#020915"),
                        hovermode='closest')
                    st.plotly_chart(fig_probs, use_container_width=True, config={'displayModeBar': False})
 
                with col2:
                    st.markdown("""
                                <div class="chart-container">
                                <div class="chart-title">Your Risk vs Dataset Average</div>
                                <p style="color: #64748b; font-size: 1.1rem; margin-bottom: 1rem;">
                                Comparison of predicted risk probabilities against the average 
                                risk distribution of the dataset, showing side‑by‑side bars for low, 
                                medium, and high risk categories with percentage values."
                                </p>
                                </div>""", unsafe_allow_html=True)
    
                    # Calculate percentages
                    if 'Low' in burnout_dist.index:
                        low_pct = (burnout_dist['Low'] / len(ml_df)) * 100
                    else:
                        low_pct = 0
                    if 'Medium' in burnout_dist.index:
                        med_pct = (burnout_dist['Medium'] / len(ml_df)) * 100
                    else:
                        med_pct = 0
                    if 'High' in burnout_dist.index:
                       high_pct = (burnout_dist['High'] / len(ml_df)) * 100
                    else:
                       high_pct = 0
    
                    fig_comparison_burnout = go.Figure()
    
                    fig_comparison_burnout.add_trace(go.Bar(
                        name='Your Profile',
                        x=burnout_labels,
                        y=probabilities * 100,
                        marker=dict(color=['#10b981', '#f59e0b', '#ef4444'], cornerradius=6),
                        text=[f"{p:.1f}%" for p in probabilities * 100],
                        textposition='auto',
                        textfont=dict(size=11, color="#020a15", family='system-ui')))
    
                    fig_comparison_burnout.add_trace(go.Bar(
                        name='Dataset Average',
                        x=burnout_labels,
                        y=[low_pct, med_pct, high_pct],
                        marker=dict(
                          color=['rgba(16, 185, 129, 0.3)', 'rgba(245, 158, 11, 0.3)', 'rgba(239, 68, 68, 0.3)'],
                          cornerradius=6),
                        text=[f"{p:.1f}%" for p in [low_pct, med_pct, high_pct]],
                        textposition='auto',
                        textfont=dict(size=11, color="#020813", family='system-ui')))
    
                    # ✅ FIXED: Use nested dict syntax (NOT xaxis_titlefont)
                    fig_comparison_burnout.update_layout(
                        xaxis=dict(
                          title=dict(text='Risk Level', font=dict(size=12, color="#051832"))),
                        yaxis=dict(
                          title=dict(text='Probability (%)', font=dict(size=12, color="#041122")),
                        showgrid=True,
                        gridwidth=1,
                        gridcolor='rgba(226, 232, 240, 0.5)'),
                        height=450,
                        plot_bgcolor='rgba(248, 250, 252, 1)',
                        paper_bgcolor='white',
                        barmode='group',
                        margin=dict(l=60, r=20, t=20, b=40),
                        font=dict(family='system-ui', color="#051328"),
                        hovermode='closest')
                    st.plotly_chart(fig_comparison_burnout, use_container_width=True, config={'displayModeBar': False})

                    st.markdown('<div></div>', unsafe_allow_html=True)
        
                st.markdown("""
                            <div class="analysis-section">
                            <h3 class="analysis-title">Personalized Recommendations</h3>
                            <p style="color: #64748b; font-size: 0.95rem; margin-bottom: 1.75rem; line-height: 1.6;">
                            Based on your risk level and specific input factors, here are targeted recommendations to help prevent or reduce burnout and improve your overall wellbeing.
                            </p></div>""", unsafe_allow_html=True)
        
                recommendations_burnout = []
                if prediction_b == 2:  # High risk
                    recommendations_burnout.append("🔴<b>URGENT ACTION REQUIRED:</b> Consider scheduling a meeting with an academic advisor or campus counselor as soon as possible. High burnout risk requires professional support to develop a recovery strategy.")
                    if weekly_ai_b > 25:
                       recommendations_burnout.append("Reduce your weekly AI tool usage by 25–30% to free up mental bandwidth and allow for genuine rest. Over-reliance on tools accelerates burnout.")
                    if anxiety_b > 7:
                       recommendations_burnout.append("Prioritize stress management: explore campus mental health services, practice mindfulness meditation daily (15 minutes), or engage in physical exercise to regulate anxiety.")
                    if study_b > 30:
                       recommendations_burnout.append("Reduce total study hours immediately. Burnout often stems from over-work. Aim for 20–25 focused hours per week with significant breaks, rather than 30+ hours of diminished focus.")
                    if ai_dep_b > 7:
                       recommendations_burnout.append("Reduce AI dependency by practicing independent problem-solving before consulting AI tools. This reclaims agency and rebuilds confidence in your abilities.")
                elif prediction_b == 1:  # Medium risk
                    recommendations_burnout.append("🟡 <b>MONITOR CLOSELY:</b> Your burnout risk is moderate. Take proactive steps now to prevent escalation. Implement one or two changes this week.")
                    if weekly_ai_b > 20:
                      recommendations_burnout.append("Gradually reduce AI tool usage from 20+ hours to 15–18 hours per week. Set specific \"AI-free\" study sessions where you work independently.")
                    if anxiety_b > 6:
                      recommendations_burnout.append("Develop better coping strategies for exam anxiety: try progressive muscle relaxation, cognitive reframing, or join a peer study group for emotional support.")
                    recommendations_burnout.append("Establish a firm work–life boundary: designate one full day per week as completely study-free. Use that time for hobbies, friends, or rest.")
                    recommendations_burnout.append("Track your energy levels daily. If you notice persistent fatigue, loss of motivation, or cynicism, escalate to campus counseling.")
        
                else:  # Low risk
                    recommendations_burnout.append("🟢 **EXCELLENT:** Your burnout risk is low. Your work–life balance and stress management are healthy. Keep up the good habits!")
                    recommendations_burnout.append("Continue your current routines. Your patterns around AI usage, study time, and stress management are sustainable.")
                    recommendations_burnout.append("Consider becoming a peer mentor or study group leader—sharing your successful strategies can benefit others and reinforce your own resilience.")
                    recommendations_burnout.append("Stay vigilant: maintain regular check-ins on your mental health and adjust if circumstances change (e.g., course load increase, life stressors).")
        
                st.markdown("""
                            <div class="insights-container">
                            <div class="insights-panel">
                            <h4>💭 Burnout Insights</h4>""", unsafe_allow_html=True)
        
               # Generate burnout-specific insights
                burnout_insights = []
                if weekly_ai_b > 25 and study_b > 30:
                    burnout_insights.append("Your combined workload (AI usage + traditional study) exceeds 55 hours per week—unsustainable for any student. This is a primary burnout driver.")
                if anxiety_b > 7 and ai_dep_b > 7:
                    burnout_insights.append("High anxiety combined with high AI dependency suggests a cycle: anxiety drives tool use, which may prevent genuine skill-building, perpetuating anxiety.")
                if gpa_b < 2.5:
                    burnout_insights.append("Lower academic performance despite high effort often indicates inefficient study strategies or cognitive overload—both precursors to burnout.")
                if tools_b > 4:
                    burnout_insights.append("Using 5+ different tools significantly increases cognitive switching costs and administrative overhead, contributing to mental fatigue.")
                if not burnout_insights:
                    burnout_insights.append("Your burnout risk factors appear isolated rather than compounded. Strategic intervention in one area could reduce overall risk.")
        
                for insight in burnout_insights:
                    st.markdown(f"""
                                <div class="insight-item">
                                <div class="insight-text">{insight}</div>
                                </div>""", unsafe_allow_html=True)
        
                st.markdown("""
                            </div>
                            <div class="insights-container">
                            <div class="insights-panel">
                            <h4> Action Steps</h4>
                            """, unsafe_allow_html=True)
        
                for rec in recommendations_burnout:
                    st.markdown(f"""
                    <div class="recommendation-item">
                    <div class="recommendation-text">{rec}</div>
                    </div>""", unsafe_allow_html=True)

                st.markdown('<div></div></div>', unsafe_allow_html=True)

                st.markdown("""
                            <div class="analysis-section">
                            <h3 class="analysis-title">What Predicts Student Burnout?</h3>
                            <p style="color: #64748b; font-size: 0.95rem; margin-bottom: 1.75rem; line-height: 1.6;">
                            Key factors influencing burnout risk based on student behavior and emotional indicators. 
                            Darker orange markers indicate stronger predictive power—these are the areas to monitor and support.
                            </p></div>""", unsafe_allow_html=True)
                
                # Extract feature importances from the trained model
                feature_names_b = ['Weekly_GenAI_Hours', 'Perceived_AI_Dependency', 'Traditional_Study_Hours',
                     'Anxiety_Level_During_Exams', 'Post_Semester_GPA', 'Tool_Diversity']
                input_values_b = [weekly_ai_b, ai_dep_b, study_b, anxiety_b, gpa_b, tools_b]

                # Get importances directly from the model
                importances_b = clf.feature_importances_
                normalized_importances_b = (importances_b / importances_b.sum()).tolist()

                # Create feature data
                feature_data_b = {
                  'Feature': feature_names_b,
                  'Value': input_values_b,
                  'Importance': normalized_importances_b}

               # Create the chart
                fig_burnout = go.Figure()

                norm_importance_b = [imp * 100 for imp in feature_data_b['Importance']]

                hover_text_b = [f"<b>{feature}</b><br>Value: {val}<br>Importance: {imp:.2f}%" 
                                for feature, val, imp in zip(feature_data_b['Feature'], feature_data_b['Value'], norm_importance_b)]

                fig_burnout.add_trace(go.Scatter(
                    x=feature_data_b['Value'],
                    y=feature_data_b['Feature'],
                    mode='markers+lines+text',
                    marker=dict(
                        size=16,
                        color=norm_importance_b,
                        colorscale='Turbo',  # Orange for burnout theme
                        showscale=True,
                        colorbar=dict(title='Importance %', thickness=15, len=0.7)),
                    line=dict(color='lightgray', width=2),
                    text=[f"<b>{val}</b><br>({imp:.2f}%)" for val, imp in zip(feature_data_b['Value'], norm_importance_b)],
                    textposition='middle right',
                    textfont=dict(size=11, color='black', family='Arial Black'),
                    hovertext=hover_text_b,
                    hoverinfo='text',
                    orientation='h'))

                fig_burnout.update_layout(
                    title='<b>Burnout Risk Factors: Feature Importance</b>',
                    xaxis_title='<b>Input Value</b>',
                    yaxis_title='<b>Risk Factors</b>',
                    height=450,
                    showlegend=False,
                    hovermode='closest',
                    font=dict(size=12, family='Arial, sans-serif'),
                    yaxis=dict(tickfont=dict(size=12, family='Arial Black')),
                    xaxis=dict(tickfont=dict(size=11)))
                st.plotly_chart(fig_burnout, use_container_width=True)
                
            
                                
 
# ============================================================================
# 3. SKILL RETENTION PREDICTION
# ============================================================================
    else:  # Predict Skill Retention
        st.markdown("""
                    <div class="results-header">
                    <h2>Skill Retention Prediction</h2>
                    <p>Forecast how well you will retain and master skills learned this semester 
                    based on your learning profile, engagement with AI tools, and academic foundation. 
                    </p>
                    <h3 class="analysis-title">Your Learning Profile</h3>
                    <p style="color: #64748b; font-size: 0.95rem; margin-bottom: 0.5rem; line-height: 1.6;">
                    Enter details on learning, AI skills, stress, and academics for a personalized retention forecast.
                    </p>
                    </div>""", unsafe_allow_html=True)
    
        col1, col2 = st.columns(2)
        
        with col1:
            weekly_ai_s = st.slider("Weekly GenAI Hours", 0, 40, 8, key="retention_ai",
                               help="Hours spent using AI tools for learning activities per week")
        
            prompt_skill_s = st.selectbox("Prompt Engineering Skill Level", 
                                     ["Beginner", "Intermediate", "Advanced"],
                                     key="retention_prompt",
                                     help="Your ability to craft effective AI prompts for learning")
        
            gpa_s = st.slider("Pre-Semester GPA", 1.0, 4.0, 3.2, key="retention_gpa",
                         help="Your academic performance entering this semester")
    
        with col2:
            ai_dep_s = st.slider("AI Dependency Level (1-10)", 1, 10, 3, key="retention_dep",
                            help="How much you rely on AI tools versus independent learning")
        
            anxiety_s = st.slider("Exam Anxiety (1-10)", 1, 10, 4, key="retention_anx",
                             help="Typical stress experienced during exams")
        
            major_s = st.selectbox("Major Category", 
                              ["STEM", "Business", "Liberal Arts", "Engineering", "Health"],
                              key="retention_major",
                              help="Your primary field of study")
    
        if st.button("Predict Skill Retention", use_container_width=True, key="retention_predict"):
            # Encode variables
            prompt_map_s = {"Beginner": 0, "Intermediate": 1, "Advanced": 2}
            major_map_s = {"STEM": 0, "Business": 1, "Liberal Arts": 2, "Engineering": 3, "Health": 4}
        
            input_data_s = np.array([[weekly_ai_s, ai_dep_s, prompt_map_s[prompt_skill_s], 
                gpa_s, anxiety_s, major_map_s[major_s]]])
        
            # Train model
            X_s = ml_df[['Weekly_GenAI_Hours', 'Perceived_AI_Dependency', 
                'Prompt_Engineering_Skill_encoded', 'Pre_Semester_GPA',
                'Anxiety_Level_During_Exams', 'Major_Category_encoded']]
            y_s = ml_df['Skill_Retention_Score']
                
            retention_stats = {
                'avg': y_s.mean(),
                'max': y_s.max(),
                'min': y_s.min(),
                'std': y_s.std()}
                
            X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_s, y_s, test_size=0.2, random_state=42)
            scaler_s = StandardScaler()
            X_train_scaled_s = scaler_s.fit_transform(X_train_s)
            X_test_scaled_s = scaler_s.transform(X_test_s)
        
            model_s = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
            model_s.fit(X_train_scaled_s, y_train_s)
        
            input_scaled_s = scaler_s.transform(input_data_s)
            prediction_s = model_s.predict(input_scaled_s)[0]
                
            y_pred_test_s = model_s.predict(X_test_scaled_s)
            model_r2_s = r2_score(y_test_s, y_pred_test_s)
            confidence_s = model_r2_s * 100
            st.markdown('<div></div>', unsafe_allow_html=True)
                
            st.markdown("""
                        <div class="results-header">
                        <h2>Your Skill Retention Forecast</h2>
                        <p>Personalized prediction of how well you will retain and apply the foundational knowledge 
                        and skills learned this semester, with deeper insights into the specific factors that support 
                        or limit your ability to retain knowledge. This forecast evaluates how your study patterns, 
                        AI tool usage, anxiety levels, and prompt engineering proficiency collectively influence your 
                        long-term skill retention—recognizing that retaining core competencies is just as important 
                        as achieving strong grades. </div>""", unsafe_allow_html=True)
                
            # Main result cards
            col1, col2, col3 = st.columns(3)
                
            with col1:
                st.markdown(f"""
                    <div class="prediction-card prediction-card-info">
                    <div class="prediction-label">Predicted Retention Score</div>
                    <div class="prediction-value">{prediction_s:.1f}%</div>
                    <div class="prediction-subtitle">Expected skill retention at semester end</div>
                    </div>""", unsafe_allow_html=True)
                
            with col2:                   
                # Retention category
                if prediction_s >= 80:                        
                    retention_level = "Excellent"
                    gradient = "linear-gradient(135deg, #10b981 0%, #6ee7b7 100%)"
                    level_color = "#10b981"  # Primary color from gradient
                elif prediction_s >= 65:
                    retention_level = "Good"                       
                    gradient = "linear-gradient(135deg, #3b82f6 0%, #60a5fa 100%)"
                    level_color = "#3b82f6"
                elif prediction_s >= 50:                        
                    retention_level = "Fair"
                    gradient = "linear-gradient(135deg, #f59e0b 0%, #fbbf24 100%)"
                    level_color = "#f59e0b"
                else:                        
                   retention_level = "Poor"
                   gradient = "linear-gradient(135deg, #ef4444 0%, #f87171 100%)"
                   level_color = "#ef4444"
    
                st.markdown(f"""                    
                            <div class="prediction-card" style="background: {gradient}20; border: 1.5px solid {level_color};">                   
                            <div class="prediction-label">Retention Level</div>                                      
                            <div style="font-size: 1.25rem; font-weight: 700; color: {level_color}; margin-bottom: 0.5rem;">{retention_level}</div>                    
                            <div class="prediction-subtitle">Performance category</div>                   
                            </div>""", unsafe_allow_html=True)                         
            with col3:                    
                st.markdown(f"""                    
                            <div class="prediction-card">                    
                            <div class="prediction-label">Model Confidence</div>                    
                            <div class="prediction-value">{confidence_s:.1f}%</div>                    
                            <div class="prediction-subtitle">Prediction reliability (R² score)</div>                    
                            </div>""", unsafe_allow_html=True)
                                
                st.markdown('<div></div>', unsafe_allow_html=True)
                
            st.markdown("""
                            <div class="analysis-section">
                            <h3 class="analysis-title">Retention Analysis</h3>
                            <p style="color: #64748b; font-size: 0.95rem; margin-bottom: 1.75rem; line-height: 1.6;">
                            Your predicted retention score compared against the distribution of 
                            all students in the training dataset, clearly showing where you fall 
                            relative to peers.
                            </p></div>""", unsafe_allow_html=True)
                
            col1, col2 = st.columns(2, gap="medium")
                
            with col1:
                st.markdown("""
                            <div class="chart-container">
                            <div class="chart-title">Performance vs Dataset</div>
                            <p style="color: #64748b; font-size: 0.9rem; margin-bottom: 1rem;">
                            Your predicted retention score compared against the distribution of all students in our training dataset, showing where you fall relative to peers.
                            </p></div>""", unsafe_allow_html=True)
            
                comparison_s_data = {
                    'Metric': ['Your Prediction', 'Dataset Average', 'Dataset Best', 'Dataset Worst'],
                    'Score': [prediction_s, retention_stats['avg'], retention_stats['max'], retention_stats['min']]}
                
                fig_comp_s = go.Figure()
                
                fig_comp_s.add_trace(go.Bar(
                        y=comparison_s_data['Metric'],
                        x=comparison_s_data['Score'],
                        orientation='h',
                        marker=dict(
                            color=['#3b82f6' if i == 0 else '#cbd5e1' for i in range(len(comparison_s_data['Metric']))],
                            line=dict(color='rgba(0,0,0,0)', width=0),
                            cornerradius=6),
                        text=[f"{v:.1f}%" for v in comparison_s_data['Score']],
                        textposition='auto',
                        textfont=dict(size=12, color='#1e293b', family='system-ui'),
                        hovertemplate='<b>%{y}</b><br>Score: %{x:.1f}%<extra></extra>',
                        hoverlabel=dict(bgcolor='white', font=dict(color='#1e293b', size=12))))
                
                # ✅ FIXED: Use nested dict syntax
                fig_comp_s.update_layout(
                        xaxis=dict(
                           title=dict(text='Retention Score (%)', font=dict(size=12, color='#64748b')),
                           showgrid=True,
                           gridwidth=1,
                           gridcolor='rgba(226, 232, 240, 0.5)',
                           zeroline=False),
                        yaxis=dict(
                           showgrid=False),
                        height=400,
                        plot_bgcolor='rgba(248, 250, 252, 1)',
                        paper_bgcolor='white',
                        showlegend=False,
                        margin=dict(l=140, r=20, t=20, b=40),
                        font=dict(family='system-ui', color='#1e293b'),
                        hovermode='closest')
                
                st.plotly_chart(fig_comp_s, use_container_width=True, config={'displayModeBar': False})
                
            with col2:
                st.markdown("""
                                <div class="chart-container">
                                <div class="chart-title">Retention Confidence Gauge</div>
                                <p style="color: #64748b; font-size: 0.9rem; margin-bottom: 1rem;">
                                Skill retention score displayed on a 0–100 scale. Green zones (75–100) represent excellent long-term skill retention; red zones (0–25) indicate at-risk retention.
                                </p></div>""", unsafe_allow_html=True)
            
                fig_gauge_s = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=prediction_s,
                    title={'text': "Skill Retention (%)", 'font': {'size': 14, 'color': '#64748b'}},
                    number={'font': {'size': 36, 'color': '#1e293b', 'family': 'system-ui'}, 'valueformat': '.1f'},
                    gauge={
                    'axis': {'range': [0, 100], 'tickcolor': '#cbd5e1'},
                    'bar': {'color': "#3b82f6", 'thickness': 0.8},
                    'bgcolor': 'white',
                    'borderwidth': 2,
                    'bordercolor': '#e2e8f0',
                    'steps': [
                    {'range': [0, 25], 'color': "rgba(239, 68, 68, 0.1)"},
                    {'range': [25, 50], 'color': "rgba(245, 158, 11, 0.1)"},
                    {'range': [50, 75], 'color': "rgba(34, 197, 94, 0.1)"},
                    {'range': [75, 100], 'color': "rgba(16, 185, 129, 0.1)"}
                    ],
                    'threshold': {
                    'line': {'color': "#ef4444", 'width': 3},
                    'thickness': 0.8,
                    'value': 75
                    }
                    }
                    ))
                    
                fig_gauge_s.update_layout(
                    height=400,
                    paper_bgcolor='white',
                    plot_bgcolor='white',
                    font=dict(color="#1e293b", size=12, family='system-ui'),
                    margin=dict(l=20, r=20, t=50, b=20)
                    )
                    
                st.plotly_chart(fig_gauge_s, use_container_width=True, config={'displayModeBar': False})
                
            st.markdown('<div></div>', unsafe_allow_html=True)
                
            st.markdown("""
                            <div class="analysis-section">
                            <h3 class="analysis-title">Retention Insights & Recommendations</h3>
                            <p style="color: #64748b; font-size: 0.95rem; margin-bottom: 1.75rem; line-height: 1.6;">
                            Specific, actionable recommendations tailored to your learning profile to maximize skill retention and long-term mastery.
                            </p></div>""", unsafe_allow_html=True)
                
            insights_s = []
            recommendations_s = []
        
            if prompt_skill_s == "Advanced":
                    insights_s.append("Your advanced prompt engineering skills give you a significant advantage in using AI tools effectively. You're able to extract high-quality outputs that support genuine learning.")
                    recommendations_s.append("Leverage your skills by teaching peers prompt engineering basics. This reinforces your own mastery and creates a multiplier effect for learning outcomes.")
            elif prompt_skill_s == "Beginner":
                    insights_s.append("Beginner-level prompt skills limit the effectiveness of AI-assisted learning. Poor prompts lead to weak outputs, wasting study time and confusing content mastery.")
                    recommendations_s.append("Invest 5–10 hours this semester in structured prompt engineering training. Platforms like Coursera offer free micro-courses; improved prompts directly improve retention.")
            else:  # Intermediate
                    insights_s.append("Your intermediate prompt skills support effective AI usage. Continue building competency to unlock even stronger learning outcomes.")
                    recommendations_s.append("Practice prompt iteration: refine prompts based on output quality, and document what works. Each cycle strengthens both skill and retention.")
                
            if gpa_s >= 3.5:
                    insights_s.append("Excellent academic foundation. Strong GPA correlates with effective study habits and knowledge consolidation—a strong predictor of skill retention.")
            elif gpa_s < 2.5:
                    insights_s.append("Lower pre-semester GPA suggests foundational gaps or inefficient study strategies. Addressing these will improve retention this semester.")
                    recommendations_s.append("Focus on foundational concepts before advanced topics. Use spaced repetition and active recall techniques—proven to improve long-term retention.")
            else:
                    insights_s.append("Solid academic foundation. Build on this by refining your learning methods to maximize retention.")
                
            if weekly_ai_s > 20:
                    insights_s.append("High AI tool usage supports retention when paired with good prompt skills. You're getting substantial learning assistance.")
                    recommendations_s.append("Ensure AI usage is supplementing, not replacing, independent thinking. Use AI to explain concepts after you've attempted them yourself.")
            elif weekly_ai_s < 3:
                    insights_s.append("Limited AI tool usage—you may be missing opportunities for accelerated learning and skill practice.")
                    recommendations_s.append("Allocate 8–12 hours weekly to intentional AI-assisted learning. Use AI for tutoring, practice problem generation, and concept explanation.")
                
            if ai_dep_s > 8:
                    insights_s.append("Very high AI dependency—you may be outsourcing thinking rather than developing skills. This undermines genuine retention.")
                    recommendations_s.append("Practice independent problem-solving first, then consult AI. Aim to spend 60% of effort on independent work, 40% on AI-assisted verification and refinement.")
                
            if anxiety_s > 7:
                    insights_s.append("High exam anxiety interferes with encoding and retrieval of learned material, reducing retention. Stress management directly impacts skill retention.")
                    recommendations_s.append("Incorporate calming practices into your study routine: 5 minutes of deep breathing before study sessions, or practice relaxation techniques weekly.")
                
            if not insights_s:
                    insights_s.append("Your learning profile is well-balanced across prompt skills, AI usage, academic foundation, and stress management. Retention should be strong.")
                    recommendations_s.append("Maintain your current approach. Consider adopting spaced repetition schedules to further optimize long-term retention.")
                
            st.markdown("""
            <div class="insights-container">
            <div class="insights-panel">
            <h4>Retention Insights</h4>
            """, unsafe_allow_html=True)
            
            for insight in insights_s:
                st.markdown(f"""
                <div class="insight-item">
                <div class="insight-text">{insight}</div>
                </div>""", unsafe_allow_html=True)
            
            st.markdown("""
            </div>
            <div class="insights-container">
            <div class="insights-panel">
            <h4>Recommendations</h4>
            """, unsafe_allow_html=True)
            
            for rec in recommendations_s:
                st.markdown(f"""
                <div class="recommendation-item">
                <div class="recommendation-text">{rec}</div>
                </div>""", unsafe_allow_html=True)
            
                
            st.markdown('<div></div></div>', unsafe_allow_html=True)
                
            st.markdown("""
                            <div class="analysis-section">
                            <h3 class="analysis-title">What Drives Skill Retention?</h3>
                            <p style="color: #64748b; font-size: 0.95rem; margin-bottom: 1.75rem; line-height: 1.6;">
                            Analysis of factors that most strongly influence whether students retain foundational skills 
                            while using generative AI. Features are ranked by model importance—darker blue indicates stronger 
                            predictive power for skill retention outcomes.</p></div>""", unsafe_allow_html=True)
                
                
            # Extract feature importances from the trained model
            feature_names_s = ['Weekly GenAI Hours', 'AI Dependency', 'Prompt Engineering Skill',
                               'Pre-Semester GPA', 'Exam Anxiety', 'Major Category']
            
            input_values_s = [weekly_ai_s, ai_dep_s, prompt_map_s[prompt_skill_s], 
                              gpa_s, anxiety_s, major_map_s[major_s]]

            # Get importances directly from the model
            importances_s = model_s.feature_importances_
            normalized_importances_s = (importances_s / importances_s.sum()).tolist()

            # Create feature data
            feature_data_s = {
                'Feature': feature_names_s,
                'Value': input_values_s,
                'Importance': normalized_importances_s}

            # Create the chart
            fig_retention = go.Figure()

            norm_importance_s = [imp * 100 for imp in feature_data_s['Importance']]

            hover_text_s = [f"<b>{feature}</b><br>Value: {val}<br>Importance: {imp:.2f}%" 
                            for feature, val, imp in zip(feature_data_s['Feature'], feature_data_s['Value'], norm_importance_s)]

            fig_retention.add_trace(go.Scatter(
                x=feature_data_s['Value'],
                y=feature_data_s['Feature'],
                mode='markers+lines+text',
                marker=dict(
                    size=16,
                    color=norm_importance_s,
                    colorscale='Turbo',  # Blue for skill retention theme
                    showscale=True,
                    colorbar=dict(title='Importance %', thickness=15, len=0.7)),
                line=dict(color='lightgray', width=2),
                text=[f"<b>{val}</b><br>({imp:.2f}%)" for val, imp in zip(feature_data_s['Value'], norm_importance_s)],
                textposition='middle right',
                textfont=dict(size=11, color='black', family='Arial Black'),
                hovertext=hover_text_s,
                hoverinfo='text',
                orientation='h'))

            fig_retention.update_layout(
                title='<b>Skill Retention Drivers: Feature Importance</b>',
                xaxis_title='<b>Input Value</b>',
                yaxis_title='<b>Retention Factors</b>',
                height=450,
                showlegend=False,
                hovermode='closest',
                font=dict(size=12, family='Arial, sans-serif'),
                yaxis=dict(tickfont=dict(size=12, family='Arial Black')),
                xaxis=dict(tickfont=dict(size=11)))
            
            st.plotly_chart(fig_retention, use_container_width=True)
    
   

# ============================================================================
# TAB 5: KEY INSIGHTS & RECOMMENDATIONS (ENHANCED)
# ============================================================================

with tab5:
    st.title("Key Insights & Recommendations")

    #Create subtabs within tab5
    subtab1, subtab2 = st.tabs([
        "Key Insights",
        "Stakeholder Recommendations"
    ])
    
    
    # ========================================================================
    # SECTION 1: CRITICAL FINDINGS WITH STATISTICAL CONTEXT
    # ========================================================================
    with subtab1:
        st.subheader("Critical Findings: The Data-Driven Reality")
    
        col1, col2, col3 = st.columns(3)
    
        with col1:
            st.markdown("""
                    <div style="background:#fff8f0;border-top:2px solid #fd7e14;border-radius:12px;
                    padding:20px;box-shadow:0 2px 8px rgba(0,0,0,.08);height:100%;">
                    
                    <h5 style="margin-top:0;color:#fd7e14;">Non-Linear Burnout Escalation</h5>
                    
                    <p style="text-align:justify;line-height:1.7;">
                    AI usage hours reveal a counterintuitive pattern where burnout risk does not increase
                    linearly instead, it plateaus safely in a narrow <strong>"Optimal Window"</strong> before accelerating
                    into a crisis zone that negates all academic gains.
                    </p>
                     
                    <h6 style="margin-bottom:8px;color:#0d6efd;">Window</h6>
                    <ul style="line-height:1.8;padding-left:22px;">
                    <li><strong>5–10 hrs/week:</strong> 19% high burnout | <strong>Peak GPA (+0.203)</strong></li>
                    <li><strong>10–15 hrs/week:</strong> 34.1% high burnout | <em>Risk doubles</em></li>
                    <li><strong>25–40 hrs/week:</strong> 83.1% high burnout | <strong>GPA plummets back to baseline</strong></li>
                    </ul>
                    </div>
                    """, unsafe_allow_html=True)


        with col2:
            st.markdown("""
                    <div style="background:#fff8f8;border-top:2px solid #dc3545;border-radius:12px;
                    padding:20px;box-shadow:0 2px 8px rgba(0,0,0,.08);height:100%;">
                    
                    <h5 style="margin-top:0;color:#dc3545;">Dependency Crisis</h5>
                    <p style="text-align:justify;line-height:1.7;">
                    High perceived AI dependency (6+/10) creates a catastrophic shift in outcomes;
                    students exceeding this threshold experience a <strong>65% surge in dependency metrics</strong>
                    coupled with <strong>skill retention plummeting to 62%</strong>—erasing all protective academic benefits
                    gained from moderate tool usage.
                    </p>
                    
                    <h6 style="margin-bottom:8px;color:#0d6efd;">At Extreme Dependency</h6>
                    <ul style="line-height:1.8;padding-left:22px;">
                    <li><strong>94.7%</strong> experience high burnout.</li>
                    <li><strong>Skill retention:</strong> 62% (vs. 76% at moderate use).</li>
                    <li><strong>GPA advantage:</strong> None—actually negative.</li>
                    </ul>
                    </div>
                    """, unsafe_allow_html=True)


        with col3:
            st.markdown("""
                    <div style="background:#f8fff8;border-top:2px solid #28a745;border-radius:12px;
                    padding:20px;box-shadow:0 2px 8px rgba(0,0,0,.08);height:100%;">
                    
                    <h5 style="margin-top:0;color:#28a745;">Trilemma: No Escape Without Balance</h5>
                    <p style="text-align:justify;line-height:1.7;">
                    The data reveals a structural three-way tension where students cannot simultaneously
                    optimize for heavy AI usage, low burnout, and high skill retention—this forces a
                    deliberate trade-off where the only path to all three goals is <strong>restrained, purposeful usage</strong>
                    complemented by <strong>robust traditional study habits</strong>.
                    </p>
                    
                    <h6 style="margin-bottom:8px;color:#0d6efd;">The Protection Factor</h6>
                    <ul style="line-height:1.8;padding-left:22px;">
                    <li><strong>Traditional study hours:</strong> −0.136 correlation with burnout.</li>
                    <li><strong>Weekly GenAI hours:</strong> +0.469 correlation (strongest predictor).</li>
                    </ul>
                    </div>
                    """, unsafe_allow_html=True)
        
        st.markdown("---")
    
    # ========================================================================
    # SECTION 2: STATISTICAL DRIVERS & BEHAVIORAL CORRELATIONS
    # ========================================================================
    
        st.subheader("What Actually Drives Student Outcomes? Statistical Evidence")
        
        driver_data = {
            'Factor': [
              'Weekly GenAI Hours',
              'Pre-Semester GPA',
              'Traditional Study Hours',
              'Perceived AI Dependency',
              'Prompt Engineering Skill',
              'Anxiety Level During Exams',
              'Tool Diversity'],
            'Burnout Impact': [
              '+0.469 (Strongest)',
              '-0.096 (Mild Protection)',
              '-0.136 (Strongest Shield)',
              '+0.369 (High Risk)',
              'N/A',
              '+0.165 (Stressor)',
              '-0.007 (Negligible)'],
            'GPA Importance': [
              '0.90%',
              '95.12% (Dominant)',
              '2.89%',
              '0.26%',
              '0.36%',
              'N/A',
              '0.14%'],
            'Actionability': [
              '🟥 High Control',
              '🟩 Historical Anchor',
              '🟥 High Control',
              '🟥 Observable Signal',
              '🟥 High Control',
              '🟨 Moderate Control',
              '⬛ Irrelevant']}
    
        driver_df = pd.DataFrame(driver_data)
        st.dataframe(driver_df, use_container_width=True, hide_index=True)
    
        st.markdown("""
                <div style="background:#f8f9ff;border-left:2px solid #0d6efd;border-radius:12px;
                padding:22px;margin-top:10px;box-shadow:0 2px 8px rgba(0,0,0,0.08);">
                
                <h5 style="margin-top:0;color:#0d6efd;">Key Takeaway</h5>
                <p style="text-align:justify; line-height:1.8; margin-bottom:0;">
                The data unambiguously shows that <em>tool proliferation</em> 
                (using 3–5 different AI platforms) has virtually no relationship with burnout 
                or performance outcomes (<strong>correlation = -0.007</strong>), disproving the 
                intuition that students are overwhelmed by software complexity. Instead, the sheer 
                <em>volume of hours</em> spent offloading cognitive work (<strong>r = +0.469</strong>) 
                is the singular dominant driver of both burnout risk and skill degradation, while 
                <em>traditional offline study hours</em> serve as the strongest operational buffer 
                against psychological strain.
                </p>
                </div>
                """, unsafe_allow_html=True)
    
        st.markdown("---")
    
    # ========================================================================
    # SECTION 3: PROMPT ENGINEERING & SKILL RETENTION MULTIPLIER
    # ========================================================================
    
        st.subheader("The Hidden Multiplier: Advanced Prompt Engineering Transforms Outcomes")
    
        skill_comparison = {
            'User Level': ['Beginner', 'Intermediate', 'Advanced'],
            'Avg GPA': [3.334, 3.334, 3.389],
            'Skill Retention': [71.1, 75.8, 82.1],
            'Retention Gain': ['Baseline', '+4.7 pts (+6.6%)', '+11 pts (+15.5%)'],
            'Strategic Implication': [
              'AI as shortcut delivery system (stunts learning)',
              'AI as assistant (neutral learning environment)',
              'AI as pedagogical framework (accelerates mastery)']}
    
        skill_df = pd.DataFrame(skill_comparison)
        st.dataframe(skill_df, use_container_width=True, hide_index=True)

        st.markdown("""
                <div style="background:#f8fff8;border-left:2px solid #28a745;border-radius:12px;
                padding:22px;margin-top:10px;box-shadow:0 2px 8px rgba(0,0,0,0.08);">
                
                <h5 style="margin-top:0;color:#28a745;">The Insight</h5>
                <p style="text-align:justify; line-height:1.8; margin-bottom:0;">
                Investing in prompt engineering proficiency fundamentally reframes how students 
                interact with generative AI transforming it from a <em>cognitive shortcut that 
                erodes learning</em> into an <em>interactive tutoring system that enhances 
                mastery</em>. Advanced users gain a <strong>+11 point skill retention advantage</strong> 
                (82.1 vs. 71.1) with minimal additional GPA impact, suggesting that the real 
                competitive edge comes from deeper learning rather than raw task automation.
                </p>
                </div>
                """, unsafe_allow_html=True)
    
    
        st.markdown("---")
    
    # ========================================================================
    # SECTION 4: POLICY IMPACT ANALYSIS
    # ========================================================================
    
        st.subheader("Institutional Policy Paradox: Why Bans Backfire")

        policy_outcomes = {
            'Policy': [
                'Allowed with Citation',
                'Actively Encouraged',
                'Strict Ban'
            ],
            'Avg GPA': [3.35, 3.35, 3.33],
            'Skill Retention': [75.91, 76.13, 74.99],
            'High Burnout %': ['23.83%', '23.77%', '29.76%'],
            'Dependency Score': [3.51, 3.52, 3.48]
        }
        
        policy_df = pd.DataFrame(policy_outcomes)
        st.dataframe(policy_df, use_container_width=True, hide_index=True)
    
        
    
        st.markdown("""
                 <div style="background:#f8fff8;border-top:2px solid #28a745;border-radius:12px;
                 padding:20px;box-shadow:0 2px 8px rgba(0,0,0,.08);height:100%;">

                 <h5 style="margin-top:0;color:#28a745;">The Evidence</h5>
                 <ol style="list-style-type:decimal;padding-left:30px;line-height:1.8;">
                 <li><strong>Strict Bans</strong> <span style="color:#dc3545;">&#10007;</span> No reduction in dependency.</li>
                 <li><strong>Strict Bans</strong> <span style="color:#dc3545;">&#10007;</span> No GPA improvement (+0.02 lower).</li>
                 <li><strong>Strict Bans</strong> <span style="color:#dc3545;">&#10007;</span> <strong>25% burnout increase</strong> (strongest negative outcome).</li>
                 <li><strong>Actively Encouraged Policy</strong> <span style="color:#28a745;">&#10003;</span> Highest skill retention (76.13%).</li>
                 <li><strong>Allowed with Citation Policy</strong> <span style="color:#28a745;">&#10003;</span> Best balance between burnout reduction and skill retention.</li>
                 </ol>
                 </div>
                 """, unsafe_allow_html=True)
        
        st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)  # Gap
        
        st.markdown("""
                 <div style="background:#fff8f8;border-top:2px solid #dc3545;border-radius:12px;
                 padding:20px;box-shadow:0 2px 8px rgba(0,0,0,.08);height:100%;">
                 
                 <h5 style="margin-top:0;color:#dc3545;">The Paradox</h5>
                 <p style="text-align:justify;line-height:1.7;">
                 Implementing a <strong>Strict Ban</strong> does <em>not</em> reduce dependency 
                 metrics (remaining at 3.48—virtually identical to permissive policies), 
                 yet it <strong>surges high burnout by 25% to 29.76%</strong>. This counterintuitive 
                 result suggests that prohibition frameworks generate <em>anxiety and friction</em> 
                 around enforcement rather than productive learning environments, essentially 
                 punishing students without addressing root causes.
                 </p>
                 </div>
                 """, unsafe_allow_html=True)
        



        st.markdown("---")

        # ========================================================================
    # SECTION 6: KEY METRICS EXECUTIVE SUMMARY
    # ========================================================================
    
        st.subheader("Executive Summary: 50,000-Student Dataset Key Metrics")
    
        summary_data_expanded = {
            'Metric': [
              'Students Improved GPA',
              'Avg GPA Improvement',
              'Optimal AI Usage Window',
              'High Burnout at Optimal Use',
              'High Burnout at Heavy Use',
              'Burnout Risk Multiplier',
              'Students at High Burnout Risk',
              'Advanced Users Retention Gain',
              'Strongest Burnout Driver (Weekly GenAI Hours)',
              'Strongest Protective Factor (Traditional Study Hours)',
              'Policy Effect on Burnout (Ban vs. Citation)',
              'Tool Diversity Impact on Outcomes'],
            'Value': [
              '87.52% (43,760 students)',
              '+0.203 points (+2.6% baseline)',
              '5-15 hours/week',
              '19-34.1% (19% optimal)',
              '83.1% (at 25-40 hrs/week)',
              '7.9× increase from low to high use',
              '24.97% (12,487 students)',
              '+11 points (+15.5%) vs. beginners',
              '+0.469 correlation (r***)',
              '-0.136 correlation (strongest buffer)',
              '+25% burnout increase (ban worse)',
              '-0.007 correlation (negligible)'],
            'Strategic Implication': [
              'Widespread positive outcomes overall',
              'Meaningful but modest absolute gains',
              'Evidence-based usage ceiling',
              'Manageable risk level',
              'Unsustainable and counterproductive',
              'Usage volume matters enormously',
              'Urgent mental health intervention needed',
              'Prompt engineering is a skill multiplier',
              'Primary burnout control point',
              'Offline study is non-negotiable',
              'Prohibition is counterproductive',
              'Using 3 vs. 5 tools is irrelevant']}
    
        summary_expanded_df = pd.DataFrame(summary_data_expanded)
        st.dataframe(summary_expanded_df, use_container_width=True, hide_index=True)
        
        st.markdown("---")
    
    # ========================================================================
    # SECTION 7: CLOSING SYNTHESIS
    # ========================================================================
    
        st.markdown("""
                <style>
                .synthesis-card{
                 background:#fafafa;
                 border-left:2px solid #0d6efd;
                 border-radius:12px;
                 padding:20px;
                 margin-bottom:18px;
                 box-shadow:0 2px 8px rgba(0,0,0,0.08);
                }
                .synthesis-number{
                 width:42px;
                 height:42px;
                 background:#0d6efd;
                 color:white;
                 border-radius:50%;
                 display:flex;
                 align-items:center;
                 justify-content:center;
                 font-size:20px;
                 font-weight:bold;
                 flex-shrink:0;
                 margin-right:18px;
                }
                .synthesis-row{
                 display:flex;
                 align-items:flex-start;
                }
                .synthesis-title{
                 font-size:1.1rem;
                 font-weight:700;
                 margin-bottom:8px;
                 color:#0d6efd;
                }
                .synthesis-text{
                 text-align:justify;
                 line-height:1.8;
                }
                </style>
                
            <h3 style="margin-bottom:20px;">The Bottom Line: A Three-Part Synthesis</h3>
            <div class="synthesis-card">
            <div class="synthesis-row">
            <div class="synthesis-number">1</div>
            <div>
            <div class="synthesis-title">
            Volume, Not Variety, Drives Outcomes
            </div>
            <div class="synthesis-text">
            Using 3 AI tools vs. 5 tools has virtually zero impact (r = -0.007), whereas using AI for
            5 hours vs. 25 hours per week determines whether students thrive or burn out. Policymakers
            and institutions have been fixating on the wrong variable; it's not <em>which</em> tools students
            use, it's <em>how much time</em> they spend on tool-mediated work without reciprocal offline processing.
            </div>
            </div>
            </div>
            </div>
                
            <div class="synthesis-card">
            <div class="synthesis-row">
            
            <div class="synthesis-number">2</div>
            <div>
                
            <div class="synthesis-title">
            The Skill Retention Multiplier is Real
            </div>
                
            <div class="synthesis-text">
            Students who master prompt engineering and use AI for iterative reasoning (debugging,
            brainstorming, synthesis) see a <strong>+11-point skill retention boost</strong> compared
            to those who treat AI as a shortcut. This suggests that the competitive edge belongs to
            students who <em>learn to think differently with AI</em>, not those who merely use it more.
            </div>
            
            </div>
            </div>
            </div>
            <div class="synthesis-card">
            <div class="synthesis-row">
                
            <div class="synthesis-number">3</div>
            <div>
            <div class="synthesis-title">
            Prohibition Paradoxically Worsens Outcomes
            </div>
            <div class="synthesis-text">
            Strict bans increase burnout by 25%, generate enforcement anxiety, and fail to reduce
            dependency. The evidence-based alternative; <strong>"Allowed with Citation"</strong> paired
            with explicit usage guidelines and digital literacy training; produces better outcomes across
            all measured dimensions (burnout, GPA, and skill retention).
            </div>
            </div>
            </div>
            </div>
            """, unsafe_allow_html=True)
    
    # ========================================================================
    # SECTION 5: STAKEHOLDER RECOMMENDATIONS WITH RATIONALE
    # ========================================================================
    with subtab2:
        st.subheader("Evidence-Based Recommendations by Stakeholder")
    
        stakeholder = st.radio(
            "Select Stakeholder Group",
            ["Students", "Educators", "Institutions", "Policymakers"],
            horizontal=True
    )
    
        if stakeholder == "Students":
            st.markdown("""
                    <style>
                    .rec-card{
                    background:#fafafa;
                    border-radius:12px;
                    padding:20px;
                    margin-bottom:18px;
                    box-shadow:0 2px 8px rgba(0,0,0,.08);
                    border-left:2px solid #28a745;}
                    
                    .rec-card-danger{
                    background:#fff8f8;
                    border-radius:12px;
                    padding:20px;
                    margin-bottom:18px;
                    box-shadow:0 2px 8px rgba(0,0,0,.08);
                    border-left:2px solid #dc3545;}
                    
                    .rec-title{
                    font-size:20px;
                    font-weight:700;
                    margin-bottom:12px;}
                    
                    .rec-action{
                    color:#0d6efd;
                    font-weight:700;
                    margin-top:15px;}
                    
                    .rec-card ul,
                    .rec-card-danger ul{
                    margin-top:8px;
                    padding-left:22px;}
                    
                    .rec-card li,
                    .rec-card-danger li{
                    margin-bottom:6px;
                    line-height:1.6;}
                    
                    </style>
                    """, unsafe_allow_html=True)
        
            st.markdown("""
                    <h3> For Students: The Science-Backed Playbook</h3>
                    <div class="rec-card">
                    <div class="rec-title">
                    <span style="color:#28a745;">&#10003;</span>
                    DO: Operate in the Optimal Window (5–15 hours/week)
                    </div>
                    
                    <p>
                    The empirical evidence is unambiguous—the peak academic ROI occurs at 
                    <strong>5-10 hours/week</strong> where students achieve GPA gains of <strong>+0.203</strong> 
                    with only 19% high burnout risk. Extending usage to 10-15 hours/week 
                    maintains solid outcomes but doubles burnout risk; exceeding 20 hours/week 
                    triggers cascading negative effects that eventually neutralize all academic 
                    gains by 25-40 hours/week (83.1% burnout, GPA back to baseline).
                    </p>
                    
                    <div class="rec-action">Action Items</div>
                    <ul>
                    <li>Set a weekly AI usage budget of <strong>10–12 hours</strong> (middle of optimal range).</li>
                    <li>Track your weekly usage using built-in tool analytics.</li>
                    <li>Schedule AI sessions in advance; avoid continuous/informal usage throughout the day.</li>
                    </ul>
                    </div>
                    
                    <div class="rec-card">
                    <div class="rec-title">
                    <span style="color:#28a745;">&#10003;</span>
                    DO: Master High-Value Use Cases
                    </div>
                    
                    <p>
                    The report identifies that AI is most effective for <strong>debugging/troubleshooting</strong> 
                    (24.59% adoption, high skill gain), <strong>ideation/brainstorming</strong> 
                    (21.44% adoption, creative leverage), and <strong>summarizing/synthesizing</strong> 
                    (17.27% adoption, time efficiency). These use cases build <em>scaffolding 
                    skills</em> that transfer to novel problems, whereas direct answer generation 
                    (12.68% adoption) demonstrates the weakest learning outcomes and highest dependency risk.
                    </p>
                    
                    <div class="rec-action">Action Items</div>
                    <ul>
                    <li>Use AI for <strong>iterative problem-solving</strong>, not direct answers.</li>
                    <li>Treat AI outputs as <em>starting points for critical analysis</em>, not final submissions.</li>
                    <li>Deliberately avoid asking AI to generate complete solutions or essays.</li>
                    </ul>
                    </div>
                    
                    <div class="rec-card">
                    <div class="rec-title">
                    <span style="color:#28a745;">&#10003;</span>
                    DO: Develop Advanced Prompt Engineering Skills
                    </div>
                    
                    <p>
                    Students with advanced prompt engineering proficiency demonstrate a 
                    <strong>+11 point skill retention advantage</strong> (82.1 vs. 71.1 for beginners) 
                    and perceive AI as a pedagogical partner rather than a cognitive crutch. This skill 
                    multiplier effect suggests that the competitive edge belongs to those who <em>
                    master how to interact</em> with AI, not those who merely use it.
                    </p>
                    
                    <div class="rec-action">Action Items</div>
                    <ul>
                    <li>Invest 2–3 hours/week in prompt engineering courses or self-study.</li>
                    <li>Practice specificity, step-by-step reasoning, roleplay framing and iterative refinement.</li>
                    <li>Track how prompt quality directly impacts output value (your feedback loop).</li>
                    </ul>
                    </div>
                    
                    <div class="rec-card">
                    <div class="rec-title">
                    <span style="color:#28a745;">&#10003;</span>
                    DO: Monitor Your Dependency Score and Burnout Signals
                    </div>
                    
                    <p>
                    Students with AI dependency scores above 6/10 experience a <strong>structural collapse</strong> 
                    in skill retention (62%) and spike in burnout (94.7%). Early warning signs include 
                    relying on AI for routine tasks without trying independent problem-solving, feeling 
                    anxiety when AI is unavailable, and noticing that your performance on <em>non-AI tasks</em>
                     has deteriorated.</p>
                    
                    <div class="rec-action">Action Items</div>
                    <ul>
                    <li>Use the dashboard's AI Dependency tracker (self-reported 1-10 scale).</li>
                    <li>If your score exceeds 5, intentionally increase non-AI study blocks (20-30 min uninterrupted work).</li>
                    <li>Maintain offline study hours at 10+ hours/week as a burnout buffer.</li>
                    </ul>
                    </div>
                    

                    <div class="rec-card-danger">
                    <div class="rec-title">
                    <span style="color:#dc3545;">&#10007;</span>
                    DON'T: Exceed 20 Hours/Week (The Diminishing Returns Cliff)
                    </div>
                    <p>
                    Beyond 20 hours/week, every additional hour of AI usage correlates with increased burnout and decreased skill retention, with negligible GPA gains. The data shows a non-linear acceleration where 25-40 hours/week produces an 83.1% burnout rate and actually *reduces* GPA back to baseline (3.2).
                    </p>
                    </div>
                    
                    <div class="rec-card-danger">
                    <div class="rec-title">
                    <span style="color:#dc3545;">&#10007;</span>
                    DON'T: Rely on "Direct Answer Generation" (The Skill Killer)
                    </div>
                    <p>
                    Using AI to generate complete answers, full essay drafts, or homework submissions without critical engagement produces the lowest skill retention outcomes and highest dependency. The cognitive trade-off is that you trade short-term task completion for long-term learning degradation.
                    </p>
                    </div>

                    <div class="rec-card-danger">
                    <div class="rec-title">
                    <span style="color:#dc3545;">&#10007;</span>
                    DON'T: Ignore Burnout Signals or Skip Traditional Study
                    </div>
                    <p>
                    The strongest protective factor against burnout is <em>traditional offline study hours</em> (r = -0.136), which serves as a more powerful buffer than reducing AI usage itself. Paradoxically, some students attempt to substitute AI for structured thinking time, which backfires dramatically.
                    </p>
                    </div>
                    """, unsafe_allow_html=True)
        
    
        elif stakeholder == "Educators":
            st.markdown("""
                    <style>
                    .educator-card{
                     background:#fafafa;
                     border-left:2px solid #28a745;
                     border-radius:12px;
                     padding:22px;
                     margin-bottom:20px;
                     box-shadow:0 2px 8px rgba(0,0,0,0.08);
                    }

                    .educator-title{
                     font-size:1.15rem;
                     font-weight:700;
                     margin-bottom:12px;
                    }

                    .educator-subtitle{
                     color:#0d6efd;
                     font-weight:700;
                     margin-top:15px;
                     margin-bottom:8px;
                    }

                    .educator-card p{
                     text-align:justify;
                     line-height:1.7;
                     margin-bottom:12px;
                    }

                    .educator-card ul{
                     margin-top:8px;
                     padding-left:24px;
                    }

                    .educator-card li{
                     margin-bottom:8px;
                     line-height:1.6;
                    }
                    </style>
                    <h3>For Educators: Design for Mastery, Not Automation</h3>
                    <div class="educator-card">
                    <div class="educator-title">
                    <span style="color:#28a745;font-size:20px;">&#10003;</span>
                    DO: Teach Explicitly Which AI Use Cases Are Beneficial
                    </div>
                    
                    <p>
                    Rather than banning or ignoring AI, the evidence strongly supports explicit 
                    instruction on <em>how and when</em> to use these tools productively.Students 
                    need scaffolding to understand that debugging, ideation, and summarization are 
                    high-value use cases, while direct answer generation is a skill trap. Your 
                    teaching becomes a <em>guardrail against dependency</em> rather than prohibition.
                    </p>
                    
                    <div class="educator-subtitle">
                    Curriculum Integration
                    </div>
                    
                    <ul>
                    <li>Embed lessons on "responsible AI workflows" in Week 2-3 of your course</li>
                    <li>Show examples of low-value vs. high-value prompts with learning outcome data</li>
                    <li>Assign reflection exercises where students evaluate their own AI usage effectiveness</li>
                    </ul>
                    
                    </div>
                    <hr>
                        
                    <div class="educator-card">
                    <div class="educator-title">
                    <span style="color:#28a745;font-size:20px;">&#10003;</span>
                    DO: Model Responsible AI Use Yourself
                    </div>
                    <p>
                    Educators who demonstrate thoughtful AI integration 
                    (using it for brainstorming lessons, not replacing grading; leveraging 
                    it for creating diverse practice problems, not automating feedback) 
                    set a powerful cultural norm. Students internalize your AI literacy model.
                    </p>
                    </div>
                    <hr>
                    
                    <div class="educator-card">
                    <div class="educator-title">
                    <span style="color:#28a745;font-size:20px;">&#10003;</span>
                    DO: Assess for Deep Learning, Not Answer Correctness
                    </div>
                    
                    <p>
                    Shift your assessment strategy to evaluate <em>reasoning, transfer, and problem-solving process</em> rather than just final answers.
                    This automatically disadvantages students who rely on AI for direct answers while rewarding those who use it as a thinking tool.
                    The format change (move from multiple-choice/short-answer to open-ended written justifications) raises the bar against pure automation.
                    </p>
                    
                    <div class="educator-subtitle">
                    Assessment Redesign
                    </div>
                    
                    <ul>
                    <li>Include "explain your reasoning" and "why did you choose this approach" components</li>
                    <li>Use Socratic follow-up questions orally to verify understanding depth</li>
                    <li>Weight problem-solving process and intermediate steps equally with final answers</li>
                    </ul>
                    
                    </div>
                    <hr>

                    <div class="educator-card">
                    <div class="educator-title">
                    <span style="color:#28a745;font-size:20px;">&#10003;</span>
                    DO: Support Students Showing AI Dependency Signals
                    </div>
                    <p>
                    Watch for students who:
                    </p>
                    <ol>
                    <li>Submit work that lacks personal analysis or voice.</li>
                    <li>Struggle with follow-up questions about their own submissions.</li>
                    <li>Show anxiety around in-class or timed assessments.</li>
                    <li>Report using AI 20+ hours/week.</li>
                    </ol>
                    
                    <p>
                    These are high-risk students who benefit from <em>structured guidance</em> rather than judgment.
                    </p>
                    
                    <div class="educator-subtitle">
                    Intervention Strategy
                    </div>
                    
                    <ul>
                    <li>Offer optional office hours focused on "healthy AI workflows"</li>
                    <li>Recommend the prompt engineering skills pathway</li>
                    <li>Connect students to campus mental health resources for burnout</li>
                    </ul>
                    
                    </div>
                    <hr>
                    
                    <div class="educator-card">
                    <div class="educator-title">
                    <span style="color:#28a745;font-size:20px;">&#10003;</span>
                    DO: Design Assignments AI Cannot Fully Solve
                    </div>
                    
                    <p>
                    The most effective pedagogical approach is to <em>structurally require</em> 
                    human judgment and creativity. This isn't prohibition—it's intentional 
                    course design.
                    </p>
                    
                    <div class="educator-subtitle">
                    Assignment Design Principles
                    </div>
                    
                    <ul>
                    <li>Include AI-free assessments (closed-book exams, in-class problem-solving)</li>
                    <li>Create assignments that require applying novel concepts to <em>unique, personalized scenarios</em> (AI struggles with true novelty)</li>
                    <li>Emphasize transfer to domains the model has never seen</li>
                    <li>Use "show your work" requirements that expose where AI was or wasn't appropriate</li>
                    </ul>
                    
                    </div>
                    
                    """, unsafe_allow_html=True)
        
        elif stakeholder == "Institutions":
            st.markdown("""
                    <style>
                    .institution-card{
                     background:#fafafa;
                     border-radius:12px;
                     padding:22px;
                     margin-bottom:20px;
                     box-shadow:0 2px 8px rgba(0,0,0,0.08);
                    }
                    .institution-do{
                     border-left:2px solid #28a745;
                    }
                    .institution-dont{
                     border-left:2px solid #dc3545;
                     background:#fff8f8;
                    }
                    .institution-title{
                     font-size:1.15rem;
                     font-weight:700;
                     margin-bottom:12px;
                    }
                    .institution-subtitle{
                     color:#0d6efd;
                     font-weight:700;
                     margin-top:15px;
                     margin-bottom:8px;
                    }
                    .institution-card p{
                     text-align:justify;
                     line-height:1.7;
                     margin-bottom:12px;
                    }
                    .institution-card ul{
                     padding-left:24px;
                    }
                    .institution-card li{
                     margin-bottom:8px;
                     line-height:1.6;
                    }
                    </style>
                    <h3>For Institutions: Policy as Intervention, Not Prohibition</h3>
                    <div class="institution-card institution-do">
                    <div class="institution-title">
                    <span style="color:#28a745;font-size:20px;">&#10003;</span>
                    DO: Adopt the "Allowed with Citation" Policy Framework
                    </div>
                    <p>
                    The empirical evidence is decisive: the <strong>"Allowed with Citation"</strong> 
                    policy yields the best overall outcomes across burnout (23.83%), 
                    skill retention (75.91%), and GPA (3.35), while avoiding the 
                    backfire effects of prohibition. This policy acknowledges AI's reality 
                    while creating transparency and accountability.
                    </p>
                    
                    <div class="institution-subtitle">
                    Policy Language
                    </div>
                    
                    <ul>
                    <li>"AI tools are permitted in this course with explicit disclosure of where they were used and for what purpose"</li>
                    <li>"Citations should note which tool was used (e.g., ChatGPT, Claude, etc.) and the specific task"</li>
                    <li>"Grading rubrics reward thoughtful AI integration, not mere automation"</li>
                    </ul>
                    
                    </div>
                    <hr>
                    <div class="institution-card institution-dont">
                    <div class="institution-title">
                    <span style="color:#dc3545;font-size:20px;">&#10007;</span>
                    DO NOT: Implement Strict Bans (They Backfire)
                    </div>
                    
                    <p>
                    The data is unambiguous—strict bans <strong>increase high burnout by 25% to 
                    29.76%</strong> without reducing dependency or improving outcomes. Bans 
                    create anxiety, enforcement friction, and underground behavior while doing 
                    nothing to address root causes. A ban essentially says "this tool exists 
                    and is powerful, but you can't learn to use it responsibly here"; a message 
                    that contradicts good pedagogy.
                    </p>
                    
                    <div class="institution-subtitle">
                    Why Bans Fail
                    </div>
                    
                    <ul>
                    <li>No reduction in dependency (3.48 under ban vs. 3.51-3.52 under permissive policies)</li>
                    <li>Highest burnout outcome (29.76% vs. 23.8% with citation policies)</li>
                    <li>Creates "shadow usage" where students use AI secretly without guidance</li>
                    </ul>
                    
                    </div>
                    <hr>
                    <div class="institution-card institution-do">
                    <div class="institution-title">
                    <span style="color:#28a745;font-size:20px;">&#10003;</span>
                    DO: Provide Clear Usage Guidelines (10-15 hours/week)
                    </div>
                    
                    <p>
                    Institutional communications should explicitly recommend the <strong>optimal 
                    usage window</strong> (5-15 hours/week) with supporting data. This shifts the 
                    narrative from "are you using AI?" to "are you using it wisely?"
                    </p>
                    
                    <div class="institution-subtitle">
                    Guidance Framework
                    </div>
                    
                    <ul>
                    <li><strong>Optimal Zone (5-15 hrs/week):</strong> Sweet spot for GPA gains with manageable burnout</li>
                    <li><strong>Caution Zone (15-25 hrs/week):</strong> Burnout risk rising (55.8% high burnout at 25 hrs)</li>
                    <li><strong>Crisis Zone (25+ hrs/week):</strong> Severe burnout (83.1%) and skill degradation; academic gains reversed</li>
                    </ul>
                    
                    </div>
                    <hr>
                    <div class="institution-card institution-do">
                    <div class="institution-title">
                    <span style="color:#28a745;font-size:20px;">&#10003;</span>
                    DO: Invest in Digital Literacy & Prompt Engineering Programs
                    </div>
                    
                    <p>
                    The data shows a <strong>+11 point skill retention multiplier</strong> for 
                    advanced prompt engineering users. Offering institution-wide workshops on 
                    "AI literacy" and "prompt engineering fundamentals" is a direct, high-ROI 
                    intervention that shifts students toward the mastery pathway.
                    </p>
                    
                    <div class="institution-subtitle">
                    Program Components
                    </div>
                    
                    <ul>
                    <li><strong>Weeks 1-2:</strong> Foundations (what is an LLM, limitations, hallucination risks)</li>
                    <li><strong>Weeks 3-5:</strong> Prompt engineering fundamentals (specificity, iteration, step-by-step reasoning)</li>
                    <li><strong>Weeks 6-8:</strong> Discipline-specific applications (debugging for CS, research synthesis for humanities, etc.)</li>
                    <li>Mandatory attendance for students with dependency scores 6+ or burnout signals</li>
                    </ul>
                    
                    </div>
                    <hr>
                    
                    <div class="institution-card institution-do">
                    <div class="institution-title">
                    <span style="color:#28a745;font-size:20px;">&#10003;</span>
                    DO: Ensure Universal Access to AI Tools
                    </div>
                    
                    <p>
                    Currently, <strong>42.3% of students pay for premium tiers</strong> while 57.7% 
                    use free versions. Ensure equitable access by offering institutional licenses 
                    or credits to all students, preventing a two-tier system where wealthier 
                    students have better tools and outcomes. This is an equity issue with 
                    measurable impact.
                    </p>
                    
                    </div>
                    <hr>
                    <div class="institution-card institution-do">
                    <div class="institution-title">
                    <span style="color:#28a745;font-size:20px;">&#10003;</span>
                    DO: Create Mental Health & Burnout Support Infrastructure
                    </div>
                    
                    <p>
                    With 25% of students in high burnout risk and a direct correlation between AI usage intensity 
                    and psychological strain, institutions should proactively integrate
                     AI-usage discussions into campus mental health protocols.
                    </p>
                    
                    <div class="institution-subtitle">
                    Support Structure
                    </div>
                    
                    <ul>
                    <li>Train counselors on recognizing AI dependency as a burnout driver</li>
                    <li>Offer workshops on "healthy technology boundaries" or "digital wellness"</li>
                    <li>Create drop-in "AI usage review" sessions where students get feedback on their workflows</li>
                    </ul>
                    </div>
                    """, unsafe_allow_html=True)
    
        else:  # Policymakers
            st.markdown("""
                    <style>
                    .policy-card{
                     background:#fafafa;
                     border-radius:12px;
                     padding:22px;
                     margin-bottom:20px;
                     box-shadow:0 2px 8px rgba(0,0,0,0.08);
                    }
                    .policy-do{
                     border-left:2px solid #28a745;
                    }
                    .policy-dont{
                     border-left:2px solid #dc3545;
                     background:#fff8f8;
                    }
                    .policy-title{
                     font-size:1.15rem;
                     font-weight:700;
                     margin-bottom:12px;
                    }
                    .policy-subtitle{
                     color:#0d6efd;
                     font-weight:700;
                     margin-top:15px;
                     margin-bottom:8px;
                    }
                    .policy-card p{
                     text-align:justify;
                     line-height:1.7;
                     margin-bottom:12px;
                    }
                    .policy-card ul{
                     padding-left:24px;
                    }
                    .policy-card li{
                     margin-bottom:8px;
                     line-height:1.6;
                    }
                    </style>
                    <h3>For Policymakers: Building Sustainable AI Literacy Infrastructure</h3>
                    <div class="policy-card policy-do">
                    <div class="policy-title">
                    <span style="color:#28a745;font-size:20px;">&#10003;</span>
                    Prioritize: Permit with Responsibility (Not Prohibition)
                    </div>
                    
                    <p>
                    The national evidence from 50,000 students is clear; banning AI in education increases student 
                    burnout, creates enforcement friction, and does nothing to reduce dependency. 
                    Instead, policymakers should mandate that institutions adopt <strong>
                    "Allowed with Citation"</strong> frameworks paired with concrete usage guidelines. 
                    The policy shift costs nothing and measurably improves outcomes across burnout, 
                    skill retention, and academic performance.
                    </p>
                    
                    <div class="policy-subtitle">
                    Policy Recommendation
                    </div>
                    <ul>
                    <li>State/national policy should <em>permit</em> AI in educational settings with institutional citation/disclosure requirements.</li>
                    <li>Guidance should emphasize the <strong>5-15 hour/week optimal window</strong> with burnout risk data.</li>
                    <li>Policy should explicitly reject blanket bans as evidence-contraindicated.</li>
                    </ul>
                    
                    </div>
                    <hr>
                    <div class="policy-card policy-do">
                    <div class="policy-title">
                    <span style="color:#28a745;font-size:20px;">&#10003;</span>
                    Prioritize: Fund Digital Literacy as Foundational Infrastructure
                    </div>
                    
                    <p>
                    Just as literacy programs are infrastructure investments, digital literacy and prompt 
                    engineering proficiency must become foundational competencies. 
                    The 15% skill retention advantage for advanced users (82.1 vs. 71.1) 
                    suggests that students who learn <em>how to think with AI</em> gain a 
                    durable competitive edge.
                    </p>
                    
                    <div class="policy-subtitle">
                    Funding Mechanisms
                    </div>
                    <ul>
                    <li>Direct grants to school districts/universities for AI literacy curriculum development.</li>
                    <li>Teacher training programs on integrating AI responsibly into pedagogy.</li>
                    <li>Creation of open-source prompt engineering curricula (eliminate vendor lock-in).</li>
                    <li>Scholarships for students to complete certification programs.</li>
                    </ul>
                    </div>
                    <hr>
                    
                    <div class="policy-card policy-do">
                    <div class="policy-title">
                    <span style="color:#28a745;font-size:20px;">&#10003;</span>
                    Prioritize: Ensure Equitable Access (No Cost Barriers)
                    </div>
                    
                    <p>
                    With 42.3% of students paying for premium AI access, there is a clear stratification 
                    where wealthy students have superior tools. National or state policies 
                    should ensure that all students have access to at least one high-quality 
                    AI tool via institutional subscriptions or subsidies. This is a <em>civil 
                    rights issue</em> framed as a technology policy.
                    </p>
                    
                    <div class="policy-subtitle">
                    Policy Framework
                    </div>
                    <ul>
                    <li>Require institutions receiving public funding to provide universal AI tool access.</li>
                    <li>Subsidize or negotiate group licensing for affordable access to premium models.</li>
                    <li>Prevent vendor monopolies by requiring multi-tool institutional strategies.</li>
                    </ul>
                    </div>
                    <hr>
                    
                    <div class="policy-card policy-do">
                    <div class="policy-title">
                    <span style="color:#28a745;font-size:20px;">&#10003;</span>
                    Prioritize: Support Longitudinal Research on AI's Long-Term Educational Impact
                    </div>
                    <p>
                    This dataset captures cross-sectional outcomes in one academic term. Policymakers 
                    should fund multi-year longitudinal studies tracking students' 
                    AI usage patterns, skill development, career outcomes, and earnings trajectories. 
                    Do advanced users earn more? Do they retain skills longer in workplace settings? 
                    These questions require years of data.
                    </p>

                    <div class="policy-subtitle">
                    Research Agenda
                    </div>
                    <ul>
                    <li>Fund 5-year longitudinal studies tracking cohorts from first year through post-graduation.</li>
                    <li>Collect data on workplace skill transfer (does high skill retention translate to job performance?).</li>
                    <li>Compare lifetime earnings of high-skill vs. high-dependency graduates.</li>
                    <li>Track psychological outcomes and burnout resolution post-graduation.</li>
                    </ul>
                    </div>
                    <hr>

                    <div class="policy-card policy-dont">
                    <div class="policy-title">
                    <span style="color:#dc3545;font-size:20px;">&#10007;</span>
                    Avoid: One-Size-Fits-All Policies
                    </div>
                    <p>
                    Different disciplines, student populations, and institution types have 
                    different optimal AI integration strategies. Computer 
                    science has different pedagogy than literature; students 
                    with STEM backgrounds differ from humanities students. 
                    Policy frameworks should be <em>flexible blueprints</em>,
                    not rigid mandates.
                    </p>
                    
                    <div class="policy-subtitle">
                    Anti-Pattern
                    </div>
                    <ul>
                    <li><span style="color:#dc3545;font-size:20px;">&#10007;</span>"All AI use is prohibited institution-wide"</li>
                    <li><span style="color:#dc3545;font-size:20px;">&#10007;</span> "All courses must use AI for every assignment"</li>
                    <li><span style="color:#28a745;font-size:20px;">&#10003;</span> "Institutions must adopt a usage framework that meets these evidence-based criteria"</li>
                    </ul>
                    </div>
                    <hr>
                    
                    <div class="policy-card policy-dont">
                    <div class="policy-title">
                    <span style="color:#dc3545;font-size:20px;">&#10007;</span>
                    Avoid: Ignoring Equity Issues
                    </div>
                    <p>
                    The data shows a clear bifurcation between students with premium tool access and 
                    free-tier users. Without intentional intervention, AI's productivity gains will 
                    accrue only to wealthy students, widening the achievement gap. This is not a technology 
                    problem, it's a <em>policy choice</em>.
                    </p>
                    </div>
                    """, unsafe_allow_html=True)
    
    
    
    
    