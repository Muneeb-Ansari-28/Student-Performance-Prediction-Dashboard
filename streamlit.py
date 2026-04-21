
import streamlit as st
import pandas as pd, numpy as np
import os
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ————————————————————————
# Sidebar Navigation
# ————————————————————————
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Main Dashboard", "Diagrams & Results"])

# ————————————————————————
# Page 1: Main Dashboard
# ————————————————————————
if page == "Main Dashboard":

    st.title("Student Marks Predictor - Quick Dashboard (preview)")

    CSV_PATH = "cleaned_marks_dataset_updated.csv"

    try:
        df = pd.read_csv(CSV_PATH)
    except FileNotFoundError:
        st.error(f"Preprocessed CSV not found: {CSV_PATH}. Please run the notebook to create it.")
        st.stop()

    st.write("Data shape:", df.shape)
    rq = st.selectbox("Choose Research Question", ['S_I','S_II','Final'])
    if rq:
        if rq=='S_I':
            feats = ['assignments_sum','quizzes_sum']
        elif rq=='S_II':
            feats = ['assignments_sum','quizzes_sum','S_I']
        else:
            feats = ['assignments_sum','quizzes_sum','S_I','S_II']
        st.write("Features used:", feats)
        data = df[feats + [rq]].dropna()
        X = data[feats]; y = data[rq]
        if len(X) < 10:
            st.warning("Not enough data to train reliably.")
        else:
            X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=123)
            model = Pipeline([('scaler', StandardScaler()), ('lr', LinearRegression())])
            model.fit(X_train, y_train)
            ypred = model.predict(X_test)
            st.write("MAE:", mean_absolute_error(y_test, ypred))
            st.write("RMSE:", np.sqrt(mean_squared_error(y_test, ypred)))
            st.write("R2:", r2_score(y_test, ypred))
            st.line_chart(pd.DataFrame({'actual': y_test.values, 'pred': ypred}).reset_index(drop=True))

    st.markdown("---")
    st.subheader("Complete Model Performance Summary")

    RESULTS_CSV = "model_results_summary.csv"

    try:
        results_df = pd.read_csv(RESULTS_CSV)
        numeric_cols = ['MAE', 'RMSE', 'R2', 'train_R2', 
                        'MAE_boot_mean', 'MAE_CI_low', 'MAE_CI_high']
        results_df[numeric_cols] = results_df[numeric_cols].round(4)

        def style_rows(row):
            styles = [''] * len(row)
            rq_group = results_df[results_df['RQ'] == row['RQ']]
            if not rq_group.empty:
                best_idx = rq_group['MAE_boot_mean'].idxmin()
                if row.name == best_idx:
                    styles = ['background-color: #d4edda; font-weight: bold'] * len(row)
            if row['Model'] == 'RandomForest':
                styles = ['background-color: #2c3e50; color: white; font-weight: bold'] * len(row)
                if 'background-color: #d4edda' in styles[0]:
                    styles = ['background-color: #2c3e50; color: white; font-weight: bold; border: 3px solid #f39c12'] * len(row)
            return styles

        styled_df = (results_df
                     .style
                     .apply(style_rows, axis=1)
                     .format({col: '{:.4f}' for col in numeric_cols})
                     .set_properties(**{'text-align': 'center'})
                     .set_table_styles([
                         {'selector': 'th', 'props': [('background-color', '#34495e'), 
                                                      ('color', 'white'), 
                                                      ('font-weight', 'bold')]},
                     ]))

        st.dataframe(styled_df, use_container_width=True)

    except FileNotFoundError:
        st.warning(f"Results summary not found: {RESULTS_CSV}. It will appear once you run the full analysis.")
    except Exception as e:
        st.error(f"Error loading results table: {e}")

# ————————————————————————
# Page 2: Diagrams & Results
# ————————————————————————
else:  
    st.title("Diagrams & Visual Results")

    image_files = {
        "results.png":               "Distribution of Marks (Histograms – Assignments, Quizzes, S_I, S_II, Final)",
        "cor-matrix.png":            "Correlation Matrix (Student-ID, S_I, S_II, Final, Quizzes, Assignments)",
        "actvspreds1linear.png":     "Actual vs Predicted – S_I (Linear Regression)",
        "actvspreds2linear.png":     "Actual vs Predicted – S_II (Linear Regression)",
        "actvspredfinalrandom.png":  "Actual vs Predicted – Final (Random Forest)",
        "process.png":               "Assignment Workflow / Process Diagram"
    }

    st.markdown("### All Generated Visualizations")

    found_any = False
    for filename, caption in image_files.items():
        if os.path.exists(filename):
            st.image(filename, caption=caption, use_container_width=True)  # Fixed here
            found_any = True
        else:
            st.warning(f"Image not found: `{filename}` → Will appear after generation")

    if not found_any:
        st.info("No images found yet. Run your analysis notebook to generate the plots!")

    st.markdown("---")
    st.info("Use the sidebar ← to go back to **Main Dashboard**")

# Footer
st.sidebar.markdown("---")
st.sidebar.caption("Student Marks Predictor – Predictive Modeling Dashboard")