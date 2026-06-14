"""
🎓 E-Learning Multi-Agent System Dashboard
============================================
Interactive dashboard for the MAS recommendation system.

Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Page config
st.set_page_config(
    page_title="E-Learning MAS Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Import components
from components.student_panel import render_student_panel
from components.agent_graph import render_agent_graph
from components.recommendations import render_recommendations
from components.xai_explorer import render_xai_explorer
from components.learning_path import render_learning_path
from components.quiz_player import render_quiz_player
from utils.pipeline_runner import PipelineRunner

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .agent-status {
        display: inline-block;
        padding: 0.25rem 0.5rem;
        border-radius: 15px;
        font-size: 0.8rem;
        margin: 0.2rem;
    }
    .status-complete { background-color: #4CAF50; color: white; }
    .status-running { background-color: #FF9800; color: white; }
    .status-pending { background-color: #9E9E9E; color: white; }
    .recommendation-card {
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        transition: transform 0.2s;
    }
    .recommendation-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .hit-badge {
        background-color: #4CAF50;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 10px;
        font-size: 0.7rem;
    }
    .quiz-option {
        padding: 0.5rem 1rem;
        margin: 0.3rem 0;
        border: 2px solid #e0e0e0;
        border-radius: 8px;
        cursor: pointer;
    }
    .quiz-correct { border-color: #4CAF50; background-color: #E8F5E9; }
    .quiz-wrong { border-color: #F44336; background-color: #FFEBEE; }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables."""
    if 'pipeline_results' not in st.session_state:
        st.session_state.pipeline_results = None
    if 'pipeline_running' not in st.session_state:
        st.session_state.pipeline_running = False
    if 'agent_status' not in st.session_state:
        st.session_state.agent_status = {
            'profiling': 'pending',
            'recommendation': 'pending',
            'xai': 'pending',
            'path_planning': 'pending',
            'content_gen': 'pending'
        }
    if 'selected_student' not in st.session_state:
        st.session_state.selected_student = None
    if 'custom_profile' not in st.session_state:
        st.session_state.custom_profile = None
    if 'quiz_state' not in st.session_state:
        st.session_state.quiz_state = {
            'current_question': 0,
            'answers': {},
            'submitted': {},
            'score': 0,
            'total_answered': 0
        }
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    if 'data' not in st.session_state:
        st.session_state.data = None


def load_data():
    """Load OULAD dataset."""
    if st.session_state.data_loaded:
        return st.session_state.data
    
    data_path = "data/oulad"
    data = {}
    
    files = {
        'student_info': 'studentInfo.csv',
        'student_vle': 'studentVle.csv',
        'student_assessment': 'studentAssessment.csv',
        'vle': 'vle.csv'
    }
    
    for key, filename in files.items():
        filepath = os.path.join(data_path, filename)
        if os.path.exists(filepath):
            data[key] = pd.read_csv(filepath)
        else:
            data[key] = pd.DataFrame()
    
    st.session_state.data = data
    st.session_state.data_loaded = True
    return data


def main():
    """Main application."""
    init_session_state()
    
    # Header
    st.markdown('<p class="main-header">🎓 E-Learning Multi-Agent System</p>', unsafe_allow_html=True)
    
    # Subtitle
    st.markdown("""
    <p style="text-align: center; color: #666; margin-bottom: 2rem;">
        Intelligent Learning Recommendations powered by AI Agents
    </p>
    """, unsafe_allow_html=True)
    
    # Load data
    with st.spinner("Loading OULAD dataset..."):
        data = load_data()
    
    if not data.get('student_info') is not None or len(data.get('student_info', [])) == 0:
        st.error("⚠️ OULAD dataset not found! Please ensure data is in `data/oulad/` folder.")
        st.info("Download from: https://analyse.kmi.open.ac.uk/open_dataset")
        return
    
    # Sidebar - Student Panel
    with st.sidebar:
        student_id, custom_profile, use_custom = render_student_panel(data)
        st.session_state.selected_student = student_id
        st.session_state.custom_profile = custom_profile if use_custom else None
        
        st.divider()
        
        # Run Pipeline Button
        if st.button("🚀 Run Full Pipeline", type="primary", use_container_width=True):
            st.session_state.pipeline_running = True
            st.session_state.agent_status = {k: 'pending' for k in st.session_state.agent_status}
        
        # Agent Status
        st.markdown("### Agent Status")
        status_cols = st.columns(5)
        agent_names = ['Prof', 'Rec', 'XAI', 'Path', 'Gen']
        agent_keys = ['profiling', 'recommendation', 'xai', 'path_planning', 'content_gen']
        
        for col, name, key in zip(status_cols, agent_names, agent_keys):
            status = st.session_state.agent_status[key]
            if status == 'complete':
                col.markdown(f"✅")
            elif status == 'running':
                col.markdown(f"🔄")
            else:
                col.markdown(f"⏳")
            col.caption(name)
    
    # Run pipeline if triggered
    if st.session_state.pipeline_running:
        run_pipeline(data, student_id, custom_profile if use_custom else None)
        st.session_state.pipeline_running = False
    
    # Main Content
    if st.session_state.pipeline_results:
        results = st.session_state.pipeline_results
        
        # Agent Interaction Graph
        st.markdown("### 🔗 Agent Interaction Flow")
        render_agent_graph(st.session_state.agent_status)
        
        st.divider()
        
        # Two column layout
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # Recommendations
            st.markdown("### 📚 Personalized Recommendations")
            if results.get('recommendations'):
                render_recommendations(results['recommendations'], results.get('rec_metrics', {}))
        
        with col2:
            # XAI Explorer
            st.markdown("### 🔍 Explainable AI Insights")
            if results.get('explanations'):
                render_xai_explorer(results['explanations'], results.get('profile'))
        
        st.divider()
        
        # Bottom row
        col3, col4 = st.columns([1, 1])
        
        with col3:
            # Learning Path
            st.markdown("### 🛤️ Personalized Learning Path")
            if results.get('learning_path'):
                render_learning_path(results['learning_path'])
        
        with col4:
            # Interactive Quiz
            st.markdown("### 📝 Interactive Quiz")
            if results.get('content') and results['content'].get('quizzes'):
                render_quiz_player(results['content']['quizzes'])
    
    else:
        # Welcome screen
        st.markdown("""
        <div style="text-align: center; padding: 3rem; background: linear-gradient(135deg, #2c3e50 0%, #4a6491 100%); border-radius: 15px; margin: 2rem 0;">
            <h2>👋 Welcome to the E-Learning MAS Dashboard</h2>
            <p style="font-size: 1.1rem; color: #666;">
                Select a student from the sidebar and click <b>Run Full Pipeline</b> to get started.
            </p>
            <br>
            <p>This system uses 5 intelligent agents:</p>
            <div style="display: flex; justify-content: center; gap: 1rem; flex-wrap: wrap; margin-top: 1rem;">
                <span style="background: #E3F2FD; padding: 0.5rem 1rem; border-radius: 20px;">👤 Profiling</span>
                <span style="background: #E8F5E9; padding: 0.5rem 1rem; border-radius: 20px;">📚 Recommendation</span>
                <span style="background: #FFF3E0; padding: 0.5rem 1rem; border-radius: 20px;">🔍 Explainability</span>
                <span style="background: #F3E5F5; padding: 0.5rem 1rem; border-radius: 20px;">🛤️ Path Planning</span>
                <span style="background: #E0F7FA; padding: 0.5rem 1rem; border-radius: 20px;">📝 Content Gen</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Show technologies
        with st.expander("🛠️ Technologies Used"):
            tech_col1, tech_col2 = st.columns(2)
            with tech_col1:
                st.markdown("""
                **Machine Learning:**
                - SVD Matrix Factorization (Collaborative Filtering)
                - TF-IDF (Content-Based Filtering)
                - K-Means Clustering (Student Profiling)
                - Gradient Boosting (Prediction Model)
                """)
            with tech_col2:
                st.markdown("""
                **Explainable AI:**
                - SHAP (Feature Importance)
                - LIME (Local Explanations)
                - DiCE (Counterfactual Explanations)
                - LLM (Natural Language)
                """)


def run_pipeline(data, student_id, custom_profile=None):
    """Run the full agent pipeline with progress updates."""
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    runner = PipelineRunner(data)
    
    try:
        # 1. Profiling Agent
        status_text.text("🔄 Running Profiling Agent...")
        st.session_state.agent_status['profiling'] = 'running'
        profile = runner.run_profiling(student_id, custom_profile)
        st.session_state.agent_status['profiling'] = 'complete'
        progress_bar.progress(20)
        
        # 2. Recommendation Agent
        status_text.text("🔄 Running Recommendation Agent...")
        st.session_state.agent_status['recommendation'] = 'running'
        recommendations, rec_metrics = runner.run_recommendations(student_id, profile)
        st.session_state.agent_status['recommendation'] = 'complete'
        progress_bar.progress(40)
        
        # 3. XAI Agent
        status_text.text("🔄 Running XAI Agent...")
        st.session_state.agent_status['xai'] = 'running'
        explanations = runner.run_xai(student_id, profile, recommendations)
        st.session_state.agent_status['xai'] = 'complete'
        progress_bar.progress(60)
        
        # 4. Path Planning Agent
        status_text.text("🔄 Running Path Planning Agent...")
        st.session_state.agent_status['path_planning'] = 'running'
        learning_path = runner.run_path_planning(student_id, profile)
        st.session_state.agent_status['path_planning'] = 'complete'
        progress_bar.progress(80)
        
        # 5. Content Generator
        status_text.text("🔄 Running Content Generator...")
        st.session_state.agent_status['content_gen'] = 'running'
        content = runner.run_content_generation(learning_path)
        st.session_state.agent_status['content_gen'] = 'complete'
        progress_bar.progress(100)
        
        # Store results
        st.session_state.pipeline_results = {
            'profile': profile,
            'recommendations': recommendations,
            'rec_metrics': rec_metrics,
            'explanations': explanations,
            'learning_path': learning_path,
            'content': content
        }
        
        status_text.text("✅ Pipeline Complete!")
        st.success("All agents completed successfully!")
        
    except Exception as e:
        st.error(f"Pipeline error: {str(e)}")
        import traceback
        st.code(traceback.format_exc())


if __name__ == "__main__":
    main()
