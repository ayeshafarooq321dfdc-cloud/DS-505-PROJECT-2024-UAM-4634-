import streamlit as st
import pandas as pd
import plotly.express as px
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

st.set_page_config(
    page_title="Mobile Accessories Recommendation System",
    page_icon="📱",
    layout="wide"
)

def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = (
        frame.columns.astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )
    return frame

@st.cache_data
def load_data():
    transactions = pd.read_csv("data/mobile_accessories_transactions.csv")
    catalogue = pd.read_csv("data/mobile_accessories_product_catalogue.csv")
    return normalize_columns(transactions), normalize_columns(catalogue)

try:
    df, products = load_data()
except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.info("Check that both CSV files are inside the data folder and their filenames are correct.")
    st.stop()

required_columns = {
    "basket_id", "customer_id", "timestamp", "product_id",
    "product_name", "category", "price_pkr", "quantity"
}
missing_columns = required_columns - set(df.columns)
if missing_columns:
    st.error(
        f"Transactions CSV is missing columns: {', '.join(sorted(missing_columns))}. "
        f"Found columns: {', '.join(df.columns)}"
    )
    st.stop()

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df["price_pkr"] = pd.to_numeric(df["price_pkr"], errors="coerce")
df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
df = df.dropna(subset=[
    "basket_id", "customer_id", "product_id", "product_name",
    "category", "price_pkr", "quantity"
]).copy()
df["sales"] = df["price_pkr"] * df["quantity"]

@st.cache_data
def make_basket(data):
    basket = pd.crosstab(data["basket_id"], data["product_name"])
    return basket.gt(0)

revenue = df["sales"].sum()
orders = df["basket_id"].nunique()
customers = df["customer_id"].nunique()
product_count = products["product_id"].nunique() if "product_id" in products.columns else len(products)

st.sidebar.title("📱 Project Navigation")
page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Product Recommendation",
        "Apriori Algorithm",
        "FP-Growth Algorithm",
        "Sales Analysis",
        "Product Catalogue",
        "Data Quality"
    ]
)

st.title("📱 Mobile Accessories Product Recommendation System")
st.caption("AI-Based Product Recommendations and Business Analytics")
st.divider()

if page == "Dashboard":
    st.header("Business Dashboard")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue", f"Rs. {revenue:,.0f}")
    c2.metric("Total Orders", f"{orders:,}")
    c3.metric("Total Customers", f"{customers:,}")
    c4.metric("Total Products", f"{product_count:,}")

    col1, col2 = st.columns(2)
    with col1:
        top = df.groupby("product_name")["quantity"].sum().nlargest(10).reset_index()
        fig = px.bar(top, x="quantity", y="product_name", orientation="h",
                     title="Top 10 Most Purchased Products")
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        category = df.groupby("category")["sales"].sum().reset_index()
        fig = px.pie(category, names="category", values="sales",
                     title="Category-wise Revenue", hole=0.4)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Monthly Revenue Trend")
    monthly = df.dropna(subset=["timestamp"]).copy()
    monthly["month"] = monthly["timestamp"].dt.to_period("M").astype(str)
    monthly_sales = monthly.groupby("month")["sales"].sum().reset_index()
    fig = px.line(monthly_sales, x="month", y="sales", markers=True,
                  title="Monthly Revenue")
    st.plotly_chart(fig, use_container_width=True)

elif page == "Product Recommendation":
    st.header("🎯 Product Recommendation System")
    st.write("Select a product to find products purchased together in the same shopping basket.")
    selected = st.selectbox("Select Product", sorted(df["product_name"].unique()))

    if st.button("Recommend Products"):
        basket = make_basket(df)
        selected_baskets = basket.index[basket[selected]]
        recommendations = (
            basket.loc[selected_baskets].sum().drop(selected, errors="ignore")
            .sort_values(ascending=False).head(10)
        )
        result = recommendations[recommendations > 0].rename_axis(
            "Recommended Product"
        ).reset_index(name="Common Baskets")

        if result.empty:
            st.warning("No related products found for this product.")
        else:
            st.success("Recommendations generated!")
            st.dataframe(result, use_container_width=True, hide_index=True)
            fig = px.bar(result, x="Common Baskets", y="Recommended Product",
                         orientation="h", title="Frequently Purchased Together")
            st.plotly_chart(fig, use_container_width=True)

elif page in ["Apriori Algorithm", "FP-Growth Algorithm"]:
    st.header("🔗 " + page)
    support = st.slider("Minimum Support", 0.001, 0.10, 0.005, 0.001)
    confidence = st.slider("Minimum Confidence", 0.05, 1.0, 0.10, 0.05)

    if st.button("Run " + ("Apriori" if page == "Apriori Algorithm" else "FP-Growth")):
        basket = make_basket(df)
        if page == "Apriori Algorithm":
            frequent = apriori(basket, min_support=support, use_colnames=True)
        else:
            frequent = fpgrowth(basket, min_support=support, use_colnames=True)

        if frequent.empty:
            st.warning("No frequent itemsets found. Try lowering minimum support.")
        else:
            display = frequent.copy()
            display["itemsets"] = display["itemsets"].apply(lambda x: ", ".join(sorted(x)))
            st.subheader("Frequent Itemsets")
            st.dataframe(display.sort_values("support", ascending=False),
                         use_container_width=True, hide_index=True)

            try:
                rules = association_rules(
                    frequent, metric="confidence", min_threshold=confidence
                )
            except Exception:
                rules = pd.DataFrame()

            if rules.empty:
                st.warning("No association rules found. Try lowering minimum confidence.")
            else:
                rules["antecedents"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
                rules["consequents"] = rules["consequents"].apply(lambda x: ", ".join(sorted(x)))
                st.subheader("Association Rules")
                st.dataframe(
                    rules[["antecedents", "consequents", "support", "confidence", "lift"]]
                    .sort_values("lift", ascending=False),
                    use_container_width=True,
                    hide_index=True
                )

elif page == "Sales Analysis":
    st.header("💰 Sales Analysis")
    col1, col2 = st.columns(2)
    with col1:
        sales = df.groupby("product_name")["sales"].sum().nlargest(10).reset_index()
        fig = px.bar(sales, x="sales", y="product_name", orientation="h",
                     title="Top 10 Products by Revenue")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        customer_sales = df.groupby("customer_id")["sales"].sum().nlargest(10).reset_index()
        fig = px.bar(customer_sales, x="customer_id", y="sales",
                     title="Top 10 Customers by Revenue")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Category-wise Sales")
    category_sales = df.groupby("category")["sales"].sum().reset_index()
    st.dataframe(category_sales.sort_values("sales", ascending=False),
                 use_container_width=True, hide_index=True)

elif page == "Product Catalogue":
    st.header("📦 Product Catalogue")
    selected_category = st.selectbox(
        "Select Category", ["All"] + sorted(products["category"].dropna().unique())
    )
    filtered = products if selected_category == "All" else products[
        products["category"] == selected_category
    ]
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.metric("Available Products", len(filtered))

elif page == "Data Quality":
    st.header("🧹 Data Quality Report")
    st.subheader("Missing Values")
    missing = df.isnull().sum().rename_axis("Column").reset_index(name="Missing Values")
    st.dataframe(missing, use_container_width=True, hide_index=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Duplicate Rows", int(df.duplicated().sum()))
    c2.metric("Total Records", len(df))
    c3.metric("Unique Products", df["product_name"].nunique())
    st.subheader("Transaction Dataset")
    st.dataframe(df.head(20), use_container_width=True, hide_index=True)
    st.subheader("Product Catalogue")
    st.dataframe(products, use_container_width=True, hide_index=True)

st.divider()
st.caption("BS Data Science | Mobile Accessories Product Recommendation System")
