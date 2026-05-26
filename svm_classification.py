
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix


def run_svm_classification(numeric_df):

    st.subheader("🤖 SVM Classification")

    target_column = st.selectbox(
        "Select Classification Target",
        numeric_df.columns,
        key="classification"
    )

    feature_columns = [
        col for col in numeric_df.columns
        if col != target_column
    ]

    X = numeric_df[feature_columns]

    median_value = numeric_df[target_column].median()

    y = (
        numeric_df[target_column] > median_value
    ).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = SVC()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    cm = confusion_matrix(y_test, predictions)

    st.metric(
        "Classification Accuracy",
        f"{accuracy:.3f}"
    )

    st.write("### Confusion Matrix")

    fig_cm = px.imshow(
        cm,
        text_auto=True,
        template="plotly_dark",
        title="Confusion Matrix"
    )

    st.plotly_chart(fig_cm, use_container_width=True)

    st.write("### Actual vs Predicted")

    fig_scatter = go.Figure()

    fig_scatter.add_trace(
        go.Scatter(
            x=y_test,
            y=predictions,
            mode='markers',
            name='Predictions'
        )
    )

    fig_scatter.update_layout(
        template="plotly_dark",
        title="Actual vs Predicted Classification",
        xaxis_title="Actual",
        yaxis_title="Predicted"
    )

    st.plotly_chart(fig_scatter, use_container_width=True)
