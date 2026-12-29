# Mobile Accessories Product Recommendation System

A Streamlit dashboard for mobile accessories sales analysis and product recommendations.

## Project structure

```text
Mobile-Accessories-Recommendation-System/
├── app.py
├── requirements.txt
├── README.md
└── data/
    ├── mobile_accessories_transactions.csv
    └── mobile_accessories_product_catalogue.csv
```

## Run locally

1. Install Python.
2. Open a terminal in this project folder.
3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Put both CSV files in the `data` folder using the exact filenames shown above.
5. Start the dashboard:

   ```bash
   streamlit run app.py
   ```

## Dashboard sections

- Business Dashboard
- Product Recommendation
- Apriori Algorithm
- FP-Growth Algorithm
- Sales Analysis
- Product Catalogue
- Data Quality

## Dataset columns

The transactions CSV should contain:
`basket_id`, `customer_id`, `timestamp`, `product_id`, `product_name`, `category`, `price_pkr`, `quantity`.

The product catalogue CSV should contain:
`product_id`, `product_name`, `category`, `price_pkr`.
