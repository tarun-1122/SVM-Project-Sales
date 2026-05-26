
import streamlit as st
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score


def run_svm_regression(numeric_df):

    st.subheader("📈 SVM Regression")

    target_column = st.selectbox(
        "Select Regression Target",
        numeric_df.columns,
        key="regression"
    )

    feature_columns = [
        col for col in numeric_df.columns
        if col != target_column
    ]

    X = numeric_df[feature_columns]

    y = numeric_df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = SVR()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mse = mean_squared_error(
        y_test,
        predictions
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    st.metric("Regression R² Score", f"{r2:.3f}")

    st.metric("Regression MSE", f"{mse:.3f}")

    st.write("### Actual vs Predicted Regression")

    fig_reg = go.Figure()

    fig_reg.add_trace(
        go.Scatter(
            x=y_test,
            y=predictions,
            mode='markers',
            name='Predictions'
        )
    )

    fig_reg.update_layout(
        template="plotly_dark",
        title="Actual vs Predicted Regression",
        xaxis_title="Actual Values",
        yaxis_title="Predicted Values"
    )

    st.plotly_chart(fig_reg, use_container_width=True)
