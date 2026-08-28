from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from dash import Dash, Input, Output, State, callback, dcc, html
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Cars.csv"
MODEL_PATH = BASE_DIR / "car_price_model.pkl"
ENCODER_PATH = BASE_DIR / "encoder.pkl"

NUMERIC_FEATURES = ["year", "km_driven", "mileage", "engine", "max_power", "seats"]
CATEGORICAL_FEATURES = ["fuel", "seller_type", "transmission", "brand"]
OPTIONAL_FEATURES = ["mileage", "engine", "max_power", "seats"]
REQUIRED_LABELS = {
    "year": "Year",
    "km_driven": "Kilometers driven",
    "fuel": "Fuel",
    "seller_type": "Seller type",
    "transmission": "Transmission",
    "owner": "Owner",
    "brand": "Brand",
}
OWNER_MAPPING = {
    "First Owner": 1,
    "Second Owner": 2,
    "Third Owner": 3,
    "Fourth & Above Owner": 4,
}


def clean_training_data():
    df = pd.read_csv(DATA_PATH)
    df = df[df["fuel"].isin(["Diesel", "Petrol"])].reset_index(drop=True)

    df["mileage"] = pd.to_numeric(df["mileage"].astype(str).str.split(" ").str[0], errors="coerce")
    df["engine"] = pd.to_numeric(df["engine"].astype(str).str.split(" ").str[0], errors="coerce")
    df["max_power"] = pd.to_numeric(df["max_power"].astype(str).str.split(" ").str[0], errors="coerce")
    df["brand"] = df["name"].astype(str).str.split(" ").str[0]
    df["owner"] = df["owner"].map({**OWNER_MAPPING, "Test Drive Car": 5})
    df = df[df["owner"] != 5].reset_index(drop=True)
    df = df.drop(columns=["name", "torque"])

    return df


def load_assets():
    df = clean_training_data()
    X = df.drop(columns=["selling_price"])
    y = np.log(df["selling_price"])
    X_train, _, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    defaults = {
        "numeric": {col: float(X_train[col].median()) for col in NUMERIC_FEATURES},
        "categorical": {col: X_train[col].mode().iloc[0] for col in CATEGORICAL_FEATURES},
        "owner": int(X_train["owner"].mode().iloc[0]),
    }

    choices = {
        "fuel": sorted(X_train["fuel"].dropna().unique()),
        "seller_type": sorted(X_train["seller_type"].dropna().unique()),
        "transmission": sorted(X_train["transmission"].dropna().unique()),
        "brand": sorted(X_train["brand"].dropna().unique()),
    }

    with open(MODEL_PATH, "rb") as model_file:
        model = pickle.load(model_file)

    with open(ENCODER_PATH, "rb") as encoder_file:
        encoder = pickle.load(encoder_file)

    return model, encoder, defaults, choices


model, encoder, defaults, choices = load_assets()
encoded_columns = encoder.get_feature_names_out(CATEGORICAL_FEATURES)

app = Dash(__name__)
server = app.server


def field_label(label, optional=False):
    if optional:
        return html.Span([label, html.Small("Optional")])

    return html.Span([label, html.Small("Required")])


def number_input(input_id, label, placeholder, step="any", min_value=None, optional=False):
    return html.Label(
        className="field",
        children=[
            field_label(label, optional),
            dcc.Input(
                id=input_id,
                type="number",
                placeholder=placeholder,
                step=step,
                min=min_value,
                required=not optional,
                className="control",
            ),
        ],
    )


def dropdown(input_id, label, options, placeholder, optional=False):
    return html.Label(
        className="field",
        children=[
            field_label(label, optional),
            dcc.Dropdown(
                id=input_id,
                options=[{"label": option, "value": option} for option in options],
                placeholder=placeholder,
                clearable=optional,
                className="dropdown",
            ),
        ],
    )


app.layout = html.Div(
    className="page-shell",
    children=[
        html.Div(
            className="app-frame",
            children=[
                html.Div(
                    className="intro",
                    children=[
                        html.P("Used car valuation"),
                        html.H1("Car Price Predictor"),
                        html.Div(
                            "Enter the required car details. Mileage, engine, max power, and seats can be left blank.",
                            className="intro-copy",
                        ),
                    ],
                ),
                html.Div(
                    className="workspace",
                    children=[
                        html.Div(
                            className="form-panel",
                            children=[
                                html.Div(
                                    className="form-grid",
                                    children=[
                                        number_input("year", "Year", "2018", step=1, min_value=1980),
                                        number_input("km_driven", "Kilometers driven", "45000", step=1000, min_value=0),
                                        dropdown("fuel", "Fuel", choices["fuel"], "Select fuel"),
                                        dropdown("seller_type", "Seller type", choices["seller_type"], "Select seller"),
                                        dropdown("transmission", "Transmission", choices["transmission"], "Select transmission"),
                                        dropdown("owner", "Owner", list(OWNER_MAPPING.keys()), "Select owner"),
                                        number_input("mileage", "Mileage", "18.5", min_value=0, optional=True),
                                        number_input("engine", "Engine CC", "1197", step=1, min_value=0, optional=True),
                                        number_input("max_power", "Max power bhp", "82", min_value=0, optional=True),
                                        number_input("seats", "Seats", "5", step=1, min_value=1, optional=True),
                                        dropdown("brand", "Brand", choices["brand"], "Select brand"),
                                    ],
                                ),
                                html.Button("Predict price", id="predict-button", n_clicks=0, className="submit-button"),
                            ],
                        ),
                        html.Div(
                            className="result-panel",
                            children=[
                                html.Div("Estimated selling price", className="result-label"),
                                html.Div(id="prediction-output", className="prediction-output"),
                            ],
                        ),
                    ],
                ),
            ],
        )
    ],
)


@callback(
    Output("prediction-output", "children"),
    Input("predict-button", "n_clicks"),
    State("year", "value"),
    State("km_driven", "value"),
    State("fuel", "value"),
    State("seller_type", "value"),
    State("transmission", "value"),
    State("owner", "value"),
    State("mileage", "value"),
    State("engine", "value"),
    State("max_power", "value"),
    State("seats", "value"),
    State("brand", "value"),
)
def predict_price(n_clicks, year, km_driven, fuel, seller_type, transmission, owner, mileage, engine, max_power, seats, brand):
    if not n_clicks:
        return html.Span("Your prediction will appear here.", className="muted-result")

    required_values = {
        "year": year,
        "km_driven": km_driven,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "brand": brand,
    }
    missing = [REQUIRED_LABELS[field] for field, value in required_values.items() if value in (None, "")]
    if missing:
        return html.Div(
            [
                html.Div("Please complete the required fields.", className="validation-title"),
                html.Div(", ".join(missing), className="validation-message"),
            ]
        )

    numeric_values = {
        "year": year,
        "km_driven": km_driven,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "seats": seats,
    }
    numeric_values = {
        col: defaults["numeric"][col] if value in (None, "") else float(value)
        for col, value in numeric_values.items()
    }

    category_values = {
        "fuel": fuel or defaults["categorical"]["fuel"],
        "seller_type": seller_type or defaults["categorical"]["seller_type"],
        "transmission": transmission or defaults["categorical"]["transmission"],
        "brand": brand or defaults["categorical"]["brand"],
    }
    owner_value = OWNER_MAPPING.get(owner, defaults["owner"])

    raw_input = pd.DataFrame([{**numeric_values, "owner": owner_value, **category_values}])
    encoded = encoder.transform(raw_input[CATEGORICAL_FEATURES])
    encoded_df = pd.DataFrame(encoded, columns=encoded_columns, index=raw_input.index)
    model_input = pd.concat([raw_input.drop(columns=CATEGORICAL_FEATURES), encoded_df], axis=1)

    if hasattr(model, "feature_names_in_"):
        model_input = model_input.reindex(columns=model.feature_names_in_, fill_value=0)

    log_price = model.predict(model_input)[0]
    price = np.exp(log_price)

    return html.Div(
        [
            html.Div(f"Rs. {price:,.0f}", className="price"),
            html.Div("Based on the trained random forest model", className="result-note"),
        ]
    )


app.index_string = """
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>Car Price Predictor</title>
        {%favicon%}
        {%css%}
        <style>
            :root {
                --ink: #172026;
                --muted: #68727d;
                --line: #d9e0e7;
                --paper: #ffffff;
                --field: #f7f9fb;
                --accent: #1f7a68;
                --accent-dark: #15594c;
                --wash: #eef3f6;
            }

            * { box-sizing: border-box; }

            body {
                margin: 0;
                color: var(--ink);
                background: linear-gradient(180deg, #f3f6f8 0%, #e8eef2 100%);
                font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            }

            .page-shell {
                min-height: 100vh;
                padding: 48px 20px;
            }

            .app-frame {
                width: min(1080px, 100%);
                margin: 0 auto;
            }

            .intro {
                margin-bottom: 24px;
            }

            .intro p {
                margin: 0 0 8px;
                color: var(--accent-dark);
                font-size: 13px;
                font-weight: 700;
                letter-spacing: 0;
                text-transform: uppercase;
            }

            .intro h1 {
                margin: 0;
                font-size: clamp(34px, 5vw, 56px);
                line-height: 1;
                letter-spacing: 0;
            }

            .intro-copy {
                max-width: 620px;
                margin-top: 14px;
                color: var(--muted);
                font-size: 17px;
                line-height: 1.55;
            }

            .workspace {
                display: grid;
                grid-template-columns: minmax(0, 1fr) 340px;
                gap: 20px;
                align-items: start;
            }

            .form-panel,
            .result-panel {
                background: var(--paper);
                border: 1px solid var(--line);
                border-radius: 8px;
                box-shadow: 0 18px 44px rgba(23, 32, 38, 0.08);
            }

            .form-panel {
                padding: 24px;
            }

            .form-grid {
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 16px;
            }

            .field {
                display: grid;
                gap: 7px;
                min-width: 0;
            }

            .field span {
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 10px;
                color: #35414a;
                font-size: 13px;
                font-weight: 700;
            }

            .field small {
                color: var(--muted);
                font-size: 11px;
                font-weight: 700;
                text-transform: uppercase;
            }

            .control,
            .Select-control {
                width: 100%;
                min-height: 44px;
                border: 1px solid var(--line) !important;
                border-radius: 6px !important;
                background: var(--field) !important;
                box-shadow: none !important;
                font-size: 15px;
            }

            .control {
                padding: 0 12px;
                color: var(--ink);
            }

            .control:focus,
            .Select.is-focused > .Select-control {
                border-color: var(--accent) !important;
                outline: none;
            }

            .Select-placeholder,
            .Select-value-label {
                line-height: 42px !important;
            }

            .submit-button {
                width: 100%;
                height: 48px;
                margin-top: 22px;
                border: 0;
                border-radius: 6px;
                color: white;
                background: var(--accent);
                font-size: 15px;
                font-weight: 800;
                cursor: pointer;
            }

            .submit-button:hover {
                background: var(--accent-dark);
            }

            .result-panel {
                position: sticky;
                top: 24px;
                padding: 24px;
            }

            .result-label {
                color: var(--muted);
                font-size: 13px;
                font-weight: 800;
                text-transform: uppercase;
            }

            .prediction-output {
                min-height: 120px;
                display: flex;
                align-items: center;
                margin-top: 18px;
            }

            .muted-result,
            .result-note {
                color: var(--muted);
                line-height: 1.5;
            }

            .validation-title {
                color: #9f3f2f;
                font-size: 17px;
                font-weight: 800;
            }

            .validation-message {
                margin-top: 8px;
                color: var(--muted);
                line-height: 1.5;
            }

            .price {
                font-size: 34px;
                font-weight: 850;
                line-height: 1.1;
                letter-spacing: 0;
            }

            .result-note {
                margin-top: 10px;
                font-size: 14px;
            }

            @media (max-width: 860px) {
                .page-shell {
                    padding: 30px 14px;
                }

                .workspace {
                    grid-template-columns: 1fr;
                }

                .result-panel {
                    position: static;
                }
            }

            @media (max-width: 620px) {
                .form-panel,
                .result-panel {
                    padding: 18px;
                }

                .form-grid {
                    grid-template-columns: 1fr;
                }

                .intro-copy {
                    font-size: 15px;
                }
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
"""


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8050, debug=True)
