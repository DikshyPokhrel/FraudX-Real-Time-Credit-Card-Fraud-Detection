import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import time
import os
import sys
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import Config

st.set_page_config(
    page_title="FraudX",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

if 'filter_mode' not in st.session_state:
    st.session_state.filter_mode = "All"

st.markdown("""
    <style>
    [data-testid="stAppViewContainer"] { background-color: #050505; color: #ffffff; }
    [data-testid="stHeader"] { background: rgba(0,0,0,0); }
    
    .metric-card {
        background-color: #111111;
        padding: 25px;
        border-radius: 8px;
        border: 1px solid #222222;
        min-height: 150px;
        position: relative;
        transition: 0.3s;
    }
    .metric-card:hover { border-color: #ff4b4b; cursor: pointer; }
    
    .metric-label { 
        color: #aaaaaa; 
        font-size: 0.9rem; 
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .metric-value { 
        color: #ffffff; 
        font-size: 2.5rem; 
        font-weight: 700;
    }

    .stButton button {
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: transparent !important;
        border: none !important;
        color: transparent !important;
        z-index: 10;
    }
    
    .stTabs [data-baseweb="tab-list"] { gap: 24px; }
    .stTabs [data-baseweb="tab"] { font-weight: 600; color: #888888; }
    .stTabs [aria-selected="true"] { color: #ff4b4b !important; border-bottom-color: #ff4b4b !important; }
    
    .stExpander { border: 1px solid #ff4b4b22 !important; }
    .stExpander summary { color: #ff4b4b !important; font-weight: bold !important; }
    .alert-text { color: #ff4b4b; font-weight: bold; }
    </style>
""", unsafe_allow_html=True)

st.sidebar.title("FraudX")
st.sidebar.divider()

st.sidebar.subheader("Feed Settings")
refresh_rate = st.sidebar.slider("Refresh (sec)", 1, 10, 2)
is_active = st.sidebar.toggle("System Active", value=True)
refresh_mode = "Live Feed"

st.sidebar.divider()
if st.sidebar.button("Reset Filters"):
    st.session_state.filter_mode = "All"
    st.rerun()

@st.cache_data(ttl=2)
def load_processed_data():
    if not os.path.exists(Config.STREAM_OUTPUT_DIR):
        return pd.DataFrame()
        
    # Get files but don't join paths yet to save memory
    try:
        all_files = [f for f in os.listdir(Config.STREAM_OUTPUT_DIR) if f.endswith(".json")]
        if not all_files: return pd.DataFrame()
        
        # Sort by filename if filenames contain timestamps (sink_0.json, sink_1.json, etc)
        # Otherwise sort by modification time. 
        # Using modification time on a limited set first
        all_files.sort(key=lambda x: os.path.getmtime(os.path.join(Config.STREAM_OUTPUT_DIR, x)), reverse=True)
        latest_files = all_files[:200] # Limit to 200 for maximum snappiness
        
        records = []
        for f_name in latest_files:
            try:
                with open(os.path.join(Config.STREAM_OUTPUT_DIR, f_name), "r") as f:
                    records.append(json.load(f))
            except: continue
        
        if not records: return pd.DataFrame()
        
        df = pd.DataFrame(records)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df.sort_values(by="timestamp", ascending=False)
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

st.title("FraudX: Real-Time Detection")
st.markdown("Enterprise-grade fraud intelligence and risk analysis.")

tab1, tab2, tab3 = st.tabs(["Command Center", "Analytics", "Intelligence"])

df = load_processed_data()

with tab1:
    if df.empty:
        st.warning("No data found. Ensure the Streaming Engine is running.")
    else:
        total_tx = len(df)
        blocked_tx = len(df[df['prediction'] == 1.0])
        fraud_rate = (blocked_tx / total_tx * 100) if total_tx > 0 else 0
        total_vol = df['Amount'].sum()

        m1, m2, m3, m4 = st.columns(4)
        
        with m1:
            st.markdown(f'<div class="metric-card"><div class="metric-label">PROCESSED</div><div class="metric-value">{total_tx:,}</div>', unsafe_allow_html=True)
            if st.button(" ", key="btn_processed"):
                st.session_state.filter_mode = "All"
            st.markdown('</div>', unsafe_allow_html=True)
            
        with m2:
            st.markdown(f'<div class="metric-card"><div class="metric-label">BLOCKED</div><div class="metric-value">{blocked_tx:,}</div>', unsafe_allow_html=True)
            if st.button("  ", key="btn_blocked"):
                st.session_state.filter_mode = "Blocked"
            st.markdown('</div>', unsafe_allow_html=True)
            
        with m3:
            st.markdown(f'<div class="metric-card"><div class="metric-label">RISK RATE</div><div class="metric-value">{fraud_rate:.2f}%</div></div>', unsafe_allow_html=True)
        with m4:
            st.markdown(f'<div class="metric-card"><div class="metric-label">VOLUME</div><div class="metric-value">${total_vol:,.2f}</div></div>', unsafe_allow_html=True)

        st.divider()

        filtered_df = df.copy()
        if st.session_state.filter_mode == "Blocked":
            filtered_df = df[df['prediction'] == 1.0]

        col_feed, col_alerts = st.columns([2, 1])
        
        with col_feed:
            st.subheader(f"Live Feed: {st.session_state.filter_mode}")
            display_df = filtered_df.head(50).copy()
            display_df['Decision'] = display_df['prediction'].apply(lambda x: "BLOCKED" if x == 1.0 else "APPROVED")
            
            event = st.dataframe(
                display_df[['timestamp', 'Amount', 'fraud_risk', 'Decision', 'transaction_id']], 
                use_container_width=True, 
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row"
            )

        with col_alerts:
            st.subheader("Critical Alerts")
            with st.container(height=400):
                frauds = df[df['prediction'] == 1.0]
                if frauds.empty:
                    st.success("No threats detected.")
                else:
                    for _, row in frauds.iterrows():
                        with st.expander(f"Alert: {row['transaction_id']}"):
                            st.markdown(f"""
                                <div class="alert-text">
                                Risk Score: {row['fraud_risk']*100:.1f}%<br>
                                Amount: ${row['Amount']:.2f}
                                </div>
                            """, unsafe_allow_html=True)
                            if 'features' in row:
                                st.write("**Key Indicators:**")
                                f_cols = st.columns(3)
                                feat_subset = list(row['features'].items())[:3]
                                for i, (k, v) in enumerate(feat_subset):
                                    # Rename V1, V2... to Behavioral Marker 1, 2...
                                    display_name = k.replace('V', 'Behavioral Marker ') if k.startswith('V') else k
                                    val_str = f"{v:.3f}" if isinstance(v, (int, float)) else str(v)
                                    f_cols[i].markdown(f"**{display_name}**\n{val_str}")

        if event.selection.rows:
            selected_row_idx = event.selection.rows[0]
            selected_tx = display_df.iloc[selected_row_idx]
            
            st.divider()
            st.subheader(f"Investigation: {selected_tx['transaction_id']}")
            
            d_col1, d_col2 = st.columns([1, 2])
            with d_col1:
                st.write(f"**Timestamp:** {selected_tx['timestamp']}")
                st.write(f"**Decision:** {selected_tx['Decision']}")
                st.write(f"**Risk:** {selected_tx['fraud_risk']:.4f}")
                st.write(f"**Amount:** ${selected_tx['Amount']:.2f}")
            
            with d_col2:
                if 'features' in selected_tx and isinstance(selected_tx['features'], dict):
                    st.write("**Full Feature Profile**")
                    f_data = selected_tx['features']
                    # Display as a clean grid instead of raw code/dataframe
                    f_cols = st.columns(4)
                    for i, (k, v) in enumerate(f_data.items()):
                        if k in ['Amount', 'Time']: continue
                        with f_cols[i % 4]:
                            # Rename V1, V2... to Behavioral Marker 1, 2...
                            display_name = k.replace('V', 'Behavioral Marker ') if k.startswith('V') else k
                            st.caption(display_name)
                            st.write(f"{v:.4f}" if isinstance(v, (int, float)) else v)

with tab2:
    if not df.empty:
        c1, c2 = st.columns(2)
        with c1:
            fig_pie = px.pie(
                df, names='status', title='Decision Split',
                color='status', color_discrete_map={'APPROVED':'#00ffcc', 'BLOCKED':'#ff4b4b'},
                hole=0.4
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with c2:
            df_t = df.set_index('timestamp').resample('30s')['Amount'].sum().reset_index()
            fig_line = px.line(df_t, x='timestamp', y='Amount', title='Transaction Volume')
            fig_line.update_traces(line_color='#ff4b4b')
            st.plotly_chart(fig_line, use_container_width=True)

with tab3:
    metrics_path = os.path.join(Config.MODEL_DIR, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
        
        st.metric("Model PR-AUC", f"{metrics['pr_auc']:.4f}")
        
        cm = metrics['confusion_matrix']
        fig_cm = px.imshow(
            cm, labels=dict(x="Predicted", y="Actual", color="Count"),
            x=['Normal', 'Fraud'], y=['Normal', 'Fraud'], text_auto=True,
            title="Performance Matrix", color_continuous_scale='Greys'
        )
        st.plotly_chart(fig_cm, use_container_width=True)
        
        fi_data = pd.DataFrame({
            'Feature': list(metrics['feature_importance'].keys()),
            'Importance': list(metrics['feature_importance'].values())
        }).sort_values(by='Importance', ascending=False).head(10)
        
        fig_fi = px.bar(fi_data, x='Importance', y='Feature', orientation='h', title="Top Fraud Predictors")
        st.plotly_chart(fig_fi, use_container_width=True)

# Only refresh if the system is active and the user is NOT investigating a specific transaction
is_investigating = False
try:
    if 'event' in locals() and event.selection.rows:
        is_investigating = True
except: pass

if refresh_mode == "Live Feed" and is_active:
    time.sleep(refresh_rate)
    if not is_investigating:
        st.rerun()
    else:
        st.info("💡 Auto-refresh paused during investigation. Deselect to resume live feed.")