import os
import re
import json
import sqlite3
from datetime import datetime
from typing import Optional, Tuple, Dict, Any, List

import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash

# ----------------------------
# App setup
# ----------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, "app.db")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
ALLOWED_EXTENSIONS = {"csv"}

app = Flask(__name__)
app.secret_key = "dev-secret-change-this"  # change for production


# ----------------------------
# Helpers: DB
# ----------------------------
def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_column(conn: sqlite3.Connection, table: str, col: str, col_type: str) -> None:
    """Add a column if it doesn't exist (simple migration helper)."""
    cols = [r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]
    if col not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_type}")


def init_db() -> None:
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS datasets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_name TEXT NOT NULL,
            stored_name TEXT NOT NULL,
            uploaded_at TEXT NOT NULL
        )
    """)

    # add mapping_json if missing
    ensure_column(conn, "datasets", "mapping_json", "TEXT")

    conn.commit()
    conn.close()


def insert_dataset(original_name: str, stored_name: str) -> None:
    conn = get_conn()
    conn.execute(
        "INSERT INTO datasets (original_name, stored_name, uploaded_at, mapping_json) VALUES (?, ?, ?, ?)",
        (original_name, stored_name, datetime.now().isoformat(timespec="seconds"), None),
    )
    conn.commit()
    conn.close()


def get_latest_dataset_row() -> Optional[sqlite3.Row]:
    conn = get_conn()
    row = conn.execute(
        "SELECT id, original_name, stored_name, uploaded_at, mapping_json FROM datasets ORDER BY id DESC LIMIT 1"
    ).fetchone()
    conn.close()
    return row


def get_all_datasets() -> List[sqlite3.Row]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT id, original_name, stored_name, uploaded_at, mapping_json FROM datasets ORDER BY id DESC"
    ).fetchall()
    conn.close()
    return rows


def update_dataset_mapping(dataset_id: int, mapping: Dict[str, Any]) -> None:
    conn = get_conn()
    conn.execute(
        "UPDATE datasets SET mapping_json = ? WHERE id = ?",
        (json.dumps(mapping, ensure_ascii=False), dataset_id),
    )
    conn.commit()
    conn.close()


# ----------------------------
# Helpers: CSV / DataFrame
# ----------------------------
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names:
      - strip
      - lower
      - spaces & hyphens -> underscore
      - collapse multiple underscores
    """
    df = df.copy()
    normed = []
    for c in df.columns:
        s = str(c).strip().lower()
        s = s.replace(" ", "_").replace("-", "_")
        s = re.sub(r"_+", "_", s)
        normed.append(s)
    df.columns = normed
    return df


def read_csv_safely(path: str) -> pd.DataFrame:
    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin1"]
    last_err = None
    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc, sep=None, engine="python")
            return df
        except Exception as e:
            last_err = e
    raise last_err


def load_latest_dataframe() -> Tuple[Optional[pd.DataFrame], Optional[sqlite3.Row]]:
    latest = get_latest_dataset_row()
    if not latest:
        return None, None

    file_path = os.path.join(UPLOAD_DIR, latest["stored_name"])
    if not os.path.exists(file_path):
        return None, latest

    df = read_csv_safely(file_path)
    df = normalize_columns(df)
    return df, latest


def clean_numeric_series(s: pd.Series) -> pd.Series:
    """
    Make numeric parsing robust for values like:
      "$ 32,370.00" or "32,370.00" or "  -  "
    """
    x = s.astype(str).str.strip()

    # common "empty" markers
    x = x.replace({"": None, "nan": None, "None": None, "-": None, "—": None})

    # remove currency symbols and commas and spaces
    x = x.str.replace(r"[\$,€£]", "", regex=True)
    x = x.str.replace(",", "", regex=False)

    # sometimes data has things like "$\n32,370.00" in HTML rendering -> remove whitespace
    x = x.str.replace(r"\s+", "", regex=True)

    return pd.to_numeric(x, errors="coerce")


def safe_sum(df: pd.DataFrame, col: str) -> float:
    if col not in df.columns:
        return 0.0
    s = clean_numeric_series(df[col]).fillna(0.0)
    return float(s.sum())


def safe_mean(df: pd.DataFrame, col: str) -> float:
    if col not in df.columns:
        return 0.0
    s = clean_numeric_series(df[col])
    if s.dropna().empty:
        return 0.0
    return float(s.mean())


# ----------------------------
# Mapping + Auto-detect
# ----------------------------
MAPPING_KEYS = [
    "date_col",      # a real date column
    "sales_col",     # required for KPIs/chart
    "profit_col",
    "qty_col",
    "discount_col",
    "order_id_col",
    "customer_id_col",
    "segment_col",
    "category_col",
    "region_col",
    "year_col",      # optional if no date
    "month_col",     # optional if no date
]


def parse_mapping_json(row: Optional[sqlite3.Row]) -> Dict[str, Any]:
    if not row:
        return {}
    raw = row["mapping_json"]
    if not raw:
        return {}
    try:
        m = json.loads(raw)
        return m if isinstance(m, dict) else {}
    except Exception:
        return {}


def first_existing(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def auto_detect_mapping(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Best-effort automatic mapping for common datasets.
    User can override in /mapping.
    """
    mapping = {k: None for k in MAPPING_KEYS}

    mapping["sales_col"] = first_existing(df, [
        "sales", "total_sales", "revenue", "gross_sales", "retail_sales", "warehouse_sales"
    ])
    mapping["profit_col"] = first_existing(df, [
        "profit", "net_profit", "gross_profit"
    ])
    mapping["qty_col"] = first_existing(df, [
        "quantity", "qty", "units_sold", "unit_sold", "units"
    ])
    mapping["discount_col"] = first_existing(df, [
        "discount", "discounts", "discount_rate"
    ])

    mapping["date_col"] = first_existing(df, [
        "order_date", "date", "day", "transaction_date"
    ])
    mapping["year_col"] = first_existing(df, ["year", "yr"])
    mapping["month_col"] = first_existing(df, ["month", "mn", "mo"])

    mapping["segment_col"] = first_existing(df, ["segment", "customer_segment"])
    mapping["category_col"] = first_existing(df, ["category", "product_category", "item_type", "product"])
    mapping["region_col"] = first_existing(df, ["region", "country", "state", "city"])

    mapping["order_id_col"] = first_existing(df, ["order_id", "orderid", "invoice_id"])
    mapping["customer_id_col"] = first_existing(df, ["customer_id", "customerid", "client_id"])

    return mapping


def standardize_with_mapping(df: pd.DataFrame, mapping: Dict[str, Any]) -> pd.DataFrame:
    """
    Create a standardized dataframe with canonical column names used by KPIs/chart/filters:
      - order_date
      - sales
      - profit
      - quantity
      - discount
      - order_id
      - customer_id
      - segment
      - category
      - region
      - year / month (optional)
    """
    out = df.copy()

    # rename chosen columns to standard names (only if the chosen column exists)
    rename_map = {}
    def add_rename(key: str, std_name: str):
        col = mapping.get(key)
        if col and col in out.columns:
            rename_map[col] = std_name

    add_rename("date_col", "order_date")
    add_rename("sales_col", "sales")
    add_rename("profit_col", "profit")
    add_rename("qty_col", "quantity")
    add_rename("discount_col", "discount")
    add_rename("order_id_col", "order_id")
    add_rename("customer_id_col", "customer_id")
    add_rename("segment_col", "segment")
    add_rename("category_col", "category")
    add_rename("region_col", "region")
    add_rename("year_col", "year")
    add_rename("month_col", "month")

    out = out.rename(columns=rename_map)

    # if no order_date but year/month exist, build an order_date for chart/filter
    if "order_date" not in out.columns:
        if "year" in out.columns and "month" in out.columns:
            y = pd.to_numeric(out["year"], errors="coerce")
            m = pd.to_numeric(out["month"], errors="coerce")
            # build first day of month
            out["order_date"] = pd.to_datetime(
                y.astype("Int64").astype(str) + "-" + m.astype("Int64").astype(str) + "-01",
                errors="coerce"
            )

    return out


# ----------------------------
# KPIs + Chart
# ----------------------------
def build_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    total_sales = safe_sum(df, "sales")
    total_profit = safe_sum(df, "profit")
    profit_margin = (total_profit / total_sales * 100.0) if total_sales else 0.0

    orders = int(df["order_id"].nunique()) if "order_id" in df.columns else int(len(df))
    customers = int(df["customer_id"].nunique()) if "customer_id" in df.columns else 0
    total_qty = safe_sum(df, "quantity")
    avg_discount = safe_mean(df, "discount")

    top_category = ""
    if "category" in df.columns and "sales" in df.columns:
        tmp = df[["category", "sales"]].copy()
        tmp["sales"] = clean_numeric_series(tmp["sales"]).fillna(0.0)
        g = tmp.groupby("category")["sales"].sum().sort_values(ascending=False)
        if len(g) > 0:
            top_category = str(g.index[0])

    return {
        "total_sales": round(total_sales, 2),
        "total_profit": round(total_profit, 2),
        "profit_margin": round(profit_margin, 2),
        "orders": orders,
        "customers": customers,
        "avg_discount": round(avg_discount, 4),
        "total_qty": round(total_qty, 2),
        "top_category": top_category if top_category else "N/A",
    }


def build_sales_chart(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """
    Chart data:
      - If order_date exists -> group by date (daily)
      - If only year/month built into order_date -> it will be monthly dates -> still works
    """
    if "order_date" not in df.columns or "sales" not in df.columns:
        return None

    tmp = df[["order_date", "sales"]].copy()
    tmp["order_date"] = pd.to_datetime(tmp["order_date"], errors="coerce")
    tmp = tmp[tmp["order_date"].notna()]
    if tmp.empty:
        return None

    tmp["sales"] = clean_numeric_series(tmp["sales"]).fillna(0.0)

    # If the data looks monthly (many same day=1 and day component always 1), label as YYYY-MM
    is_monthly = False
    if tmp["order_date"].dt.day.nunique(dropna=True) == 1 and int(tmp["order_date"].dt.day.dropna().iloc[0]) == 1:
        # likely synthetic month-start dates
        is_monthly = True

    if is_monthly:
        tmp["bucket"] = tmp["order_date"].dt.to_period("M").dt.to_timestamp()
        grouped = tmp.groupby("bucket")["sales"].sum().reset_index()
        labels = [d.strftime("%Y-%m") for d in grouped["bucket"].tolist()]
        values = [float(v) for v in grouped["sales"].tolist()]
        return {"labels": labels, "values": values, "granularity": "monthly"}

    tmp["bucket"] = tmp["order_date"].dt.date
    grouped = tmp.groupby("bucket")["sales"].sum().reset_index()
    labels = [d.strftime("%Y-%m-%d") for d in grouped["bucket"].tolist()]
    values = [float(v) for v in grouped["sales"].tolist()]
    return {"labels": labels, "values": values, "granularity": "daily"}


# ----------------------------
# Filters
# ----------------------------
def get_filter_options(df: pd.DataFrame) -> Dict[str, List[str]]:
    segments = sorted(df["segment"].dropna().astype(str).unique().tolist()) if "segment" in df.columns else []
    categories = sorted(df["category"].dropna().astype(str).unique().tolist()) if "category" in df.columns else []
    regions = sorted(df["region"].dropna().astype(str).unique().tolist()) if "region" in df.columns else []
    return {"segments": segments, "categories": categories, "regions": regions}


def apply_filters(df: pd.DataFrame, args: Dict[str, str]) -> pd.DataFrame:
    filtered = df.copy()

    start = (args.get("start") or "").strip()
    end = (args.get("end") or "").strip()

    if "order_date" in filtered.columns:
        filtered["order_date"] = pd.to_datetime(filtered["order_date"], errors="coerce")

        if start:
            start_dt = pd.to_datetime(start, errors="coerce")
            if pd.notna(start_dt):
                filtered = filtered[filtered["order_date"] >= start_dt]

        if end:
            end_dt = pd.to_datetime(end, errors="coerce")
            if pd.notna(end_dt):
                filtered = filtered[filtered["order_date"] <= end_dt]

    segment = (args.get("segment") or "").strip()
    category = (args.get("category") or "").strip()
    region = (args.get("region") or "").strip()

    # treat "All" and "" as no filter
    if segment and segment.lower() != "all" and "segment" in filtered.columns:
        filtered = filtered[filtered["segment"].astype(str) == segment]

    if category and category.lower() != "all" and "category" in filtered.columns:
        filtered = filtered[filtered["category"].astype(str) == category]

    if region and region.lower() != "all" and "region" in filtered.columns:
        filtered = filtered[filtered["region"].astype(str) == region]

    return filtered


# ----------------------------
# Routes
# ----------------------------
@app.route("/")
def home():
    datasets = get_all_datasets()
    latest = get_latest_dataset_row()
    return render_template("index.html", datasets=datasets, latest=latest)


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "GET":
        return render_template("upload.html")

    if "file" not in request.files:
        flash("No file part in the request.", "error")
        return redirect(url_for("upload"))

    file = request.files["file"]
    if file.filename == "":
        flash("No file selected.", "error")
        return redirect(url_for("upload"))

    if not allowed_file(file.filename):
        flash("Only CSV files are allowed.", "error")
        return redirect(url_for("upload"))

    original_name = file.filename
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = original_name.replace(" ", "_")
    stored_name = f"{stamp}_{safe_name}"
    save_path = os.path.join(UPLOAD_DIR, stored_name)

    try:
        file.save(save_path)

        # Validate readable CSV
        df = read_csv_safely(save_path)
        df = normalize_columns(df)

        insert_dataset(original_name, stored_name)

        # auto-detect mapping for this dataset and store it
        latest = get_latest_dataset_row()
        if latest:
            detected = auto_detect_mapping(df)
            update_dataset_mapping(int(latest["id"]), detected)

        flash("Upload successful.", "ok")
        return redirect(url_for("dashboard"))

    except Exception:
        try:
            if os.path.exists(save_path):
                os.remove(save_path)
        except Exception:
            pass
        flash("Could not read this CSV. Check delimiter or encoding.", "error")
        return redirect(url_for("upload"))


@app.route("/mapping", methods=["GET", "POST"])
def mapping():
    df, latest = load_latest_dataframe()
    if df is None or df.empty or latest is None:
        flash("No dataset found. Upload a CSV first.", "error")
        return redirect(url_for("upload"))

    dataset_id = int(latest["id"])
    saved = parse_mapping_json(latest)

    # for dropdowns
    cols = sorted(df.columns.tolist())

    if request.method == "POST":
        new_map: Dict[str, Any] = {}
        for k in MAPPING_KEYS:
            v = (request.form.get(k) or "").strip()
            new_map[k] = v if v and v.lower() != "none" else None

        # enforce sales required (otherwise KPI/chart meaningless)
        if not new_map.get("sales_col"):
            flash("Sales column is required. Please pick a sales column.", "error")
            return redirect(url_for("mapping"))

        update_dataset_mapping(dataset_id, new_map)
        flash("Mapping saved.", "ok")

        # if user clicked "go dashboard" we can redirect
        go = (request.form.get("go") or "").strip()
        if go == "1":
            return redirect(url_for("dashboard"))

        return redirect(url_for("mapping"))

    # GET
    if not saved:
        saved = auto_detect_mapping(df)

    return render_template(
        "mapping.html",
        latest=latest,
        cols=cols,
        mapping=saved
    )


@app.route("/dashboard")
def dashboard():
    df_raw, latest = load_latest_dataframe()

    if df_raw is None or df_raw.empty or latest is None:
        return render_template(
            "dashboard.html",
            latest=latest,
            kpis=None,
            chart=None,
            preview=[],
            segments=[],
            categories=[],
            regions=[],
            selected={"start": "", "end": "", "segment": "All", "category": "All", "region": "All"},
        )

    # load mapping (saved or auto-detect)
    mapping = parse_mapping_json(latest)
    if not mapping:
        mapping = auto_detect_mapping(df_raw)
        update_dataset_mapping(int(latest["id"]), mapping)

    # standardize df using mapping
    df = standardize_with_mapping(df_raw, mapping)

    selected = {
        "start": request.args.get("start", ""),
        "end": request.args.get("end", ""),
        "segment": request.args.get("segment", "All"),
        "category": request.args.get("category", "All"),
        "region": request.args.get("region", "All"),
    }

    filtered = apply_filters(df, selected)

    # KPIs and chart from standardized columns
    kpis = build_kpis(filtered)
    chart = build_sales_chart(filtered)

    # Preview: show original columns (more useful for you) but limited rows
    preview = df_raw.head(10).to_dict(orient="records")

    options = get_filter_options(df)  # standardized filter columns

    return render_template(
        "dashboard.html",
        latest=latest,
        kpis=kpis,
        chart=chart,
        preview=preview,
        segments=options["segments"],
        categories=options["categories"],
        regions=options["regions"],
        selected=selected,
        mapping=mapping
    )


@app.route("/local")
def local():
    return {
        "base_dir": BASE_DIR,
        "db_path": DB_PATH,
        "upload_dir": UPLOAD_DIR
    }


if __name__ == "__main__":
    init_db()
    app.run(host="127.0.0.1", port=5000, debug=True)
