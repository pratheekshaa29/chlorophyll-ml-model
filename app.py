from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='River Chlorophyll Estimation', layout='wide')
@st.cache_resource
def load_model():
    return joblib.load(ROOT / 'chlorophyll_model.joblib')

b = load_model()
features = b['features']
ranges = b['training_ranges']
st.title('Satellite-based River Chlorophyll Estimation')
st.warning('Experimental US river model: estimates fluorescence-derived chlorophyll, not confirmed chlorophyll-a, HAB occurrence, toxins or future blooms. Not validated for Indian rivers.')
page = st.sidebar.radio('Module', ['Overview', 'Single prediction', 'Batch prediction', 'Model interpretation', 'Methodology'])
st.sidebar.markdown('[River quality assessment](https://wbrmbaknqlliqlgsyhbgkp.streamlit.app/)')

def predict(df):
    x = df[features].apply(pd.to_numeric, errors='coerce')
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError('All spectral inputs must be finite numbers.')
    outside = pd.DataFrame({f: (x[f] < ranges[f]['min']) | (x[f] > ranges[f]['max']) for f in features})
    with np.errstate(over='ignore', invalid='ignore'):
        y = np.maximum(b['model'].predict(x), 0)
    if not np.isfinite(y).all():
        raise ValueError('Non-finite predictions: check spectral input compatibility.')
    return y, outside.any(axis=1)

if page == 'Overview':
    cols = st.columns(3)
    for c,k in zip(cols,['R2','MAE','RMSE']):
        c.metric(k, f"{b['metrics'][k]:.3f}" + (' µg/L' if k != 'R2' else ''))
    st.dataframe(pd.read_csv(ROOT/'final_model_metrics.csv'))
    p = pd.read_csv(ROOT/'final_predictions.csv')
    st.subheader('Held-out test observations')
    st.scatter_chart(p, x='Actual_Chlorophyll', y='Predicted_Chlorophyll')
    st.dataframe(pd.read_csv(ROOT/'final_station_metrics.csv'))
elif page == 'Single prediction':
    st.info('Use only spectral values processed exactly as in the USGS training dataset. Defaults are individual training medians, not a real observation.')
    with st.form('spectral'):
        cols = st.columns(3)
        vals = {f: cols[i%3].number_input(f, value=float(ranges[f]['median']), format='%.8f') for i,f in enumerate(features)}
        submitted = st.form_submit_button('Estimate chlorophyll')
    if submitted:
        try:
            y, flag = predict(pd.DataFrame([vals]))
            st.metric('Estimated chlorophyll', f'{y[0]:.3f} µg/L')
            if flag.iloc[0]: st.warning('One or more inputs are outside training ranges. Prediction is extrapolative.')
            st.caption('Individual in-range inputs do not guarantee a realistic spectral combination.')
        except Exception as e: st.error(str(e))
elif page == 'Batch prediction':
    st.info('Upload a CSV with the 11 compatible processed spectral columns. The template contains headers only.')
    st.download_button('Download CSV template', pd.DataFrame(columns=features).to_csv(index=False), 'spectral_template.csv', 'text/csv')
    file = st.file_uploader('Spectral CSV', type=['csv'])
    if file is not None:
        try:
            df = pd.read_csv(file)
            if df.empty: raise ValueError('CSV has no observations.')
            missing = [f for f in features if f not in df]
            if missing: raise ValueError('Missing columns: '+', '.join(missing))
            y, flag = predict(df)
            df['Predicted_Chlorophyll_ug_L'] = y
            df['Outside_Training_Range'] = flag
            st.write(f'{flag.sum()} rows outside training ranges.')
            st.dataframe(df)
            st.download_button('Download predictions', df.to_csv(index=False), 'chlorophyll_predictions.csv', 'text/csv')
        except Exception as e: st.error(str(e))
elif page == 'Model interpretation':
    c = pd.read_csv(ROOT/'ridge_coefficients.csv')
    st.bar_chart(c, x='Feature', y='Absolute_Coefficient')
    st.dataframe(c)
    st.caption('Standardized coefficients in log-target space; not causal importance. Correlated spectral bands complicate interpretation.')
else:
    st.markdown('**Source:** [USGS matched Sentinel-2 water quality dataset](https://doi.org/10.5066/P1A7T4FV). Parameter 32316, fluorescence-derived chlorophyll. Chronological held-out evaluation; 11 processed spectral bands. Exact satellite preprocessing and scaling must match the training source. This is not a live satellite retrieval or a bloom forecast.')
    st.write('Training ranges:')
    st.dataframe(pd.DataFrame(ranges).T)
