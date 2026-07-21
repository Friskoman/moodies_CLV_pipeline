import marimo

__generated_with = "0.20.2"
app = marimo.App(width="medium")


# ── Cell 1: Imports ────────────────────────────────────────────────────────
@app.cell
def _():
    import json
    import time
    from pathlib import Path
    import pandas as pd
    import requests
    return json, pd, requests, time, Path


# ── Cell 2: Credentials & global variables ────────────────────────────────
@app.cell
def _(json, Path, requests):
    _API_KEYS_DIR = Path(__file__).resolve().parents[2] / "data" / "API_keys"
    with open(_API_KEYS_DIR / "shopify_API.json") as _f:
        ACCESS_TOKEN = json.load(_f)["API_key"]

    SHOP_DOMAIN = "moodies-undies.myshopify.com"
    API_VERSION  = "2025-01"
    GRAPHQL_URL  = f"https://{SHOP_DOMAIN}/admin/api/{API_VERSION}/graphql.json"
    HEADERS = {
        "Content-Type"           : "application/json",
        "X-Shopify-Access-Token" : ACCESS_TOKEN,
    }
    SESSION = requests.Session()
    SESSION.headers.update(HEADERS)

    BULK_QUERY_CUSTOMERS = """
{
  customers {
    edges {
      node {
        id firstName lastName email phone createdAt updatedAt
        defaultAddress { city country countryCode zip }
        emailMarketingConsent { marketingState }
        smsMarketingConsent   { marketingState }
        numberOfOrders
        amountSpent { amount currencyCode }
        tags verifiedEmail
      }
    }
  }
}
"""

    BULK_QUERY_ORDERS = """
{
  orders {
    edges {
      node {
        id name email createdAt cancelledAt cancelReason
        customer { id }
        totalPriceSet         { shopMoney { amount currencyCode } }
        totalDiscountsSet     { shopMoney { amount currencyCode } }
        totalShippingPriceSet { shopMoney { amount currencyCode } }
        totalTaxSet           { shopMoney { amount currencyCode } }
        totalRefundedSet      { shopMoney { amount currencyCode } }
        displayFinancialStatus displayFulfillmentStatus returnStatus
        sourceName discountCodes
        shippingAddress { country countryCode }
      }
    }
  }
}
"""

    BULK_QUERY_LINE_ITEMS = """
{
  orders {
    edges {
      node {
        id
        lineItems {
          edges {
            node {
              id quantity sku
              discountedUnitPriceSet { shopMoney { amount currencyCode } }
              totalDiscountSet       { shopMoney { amount currencyCode } }
              product { id title productType tags }
            }
          }
        }
      }
    }
  }
}
"""

    BULK_STATUS_QUERY = """
query {
  currentBulkOperation {
    id status errorCode createdAt completedAt
    objectCount fileSize url partialDataUrl
  }
}
"""

    BULK_CANCEL_MUTATION = """
mutation BulkOperationCancel($id: ID!) {
  bulkOperationCancel(id: $id) {
    bulkOperation { id status }
    userErrors { field message }
  }
}
"""

    BULK_NODE_QUERY = """
query BulkOperationNode($id: ID!) {
  node(id: $id) {
    ... on BulkOperation {
      id status errorCode url
    }
  }
}
"""

    return (
        ACCESS_TOKEN, API_VERSION, BULK_CANCEL_MUTATION, BULK_NODE_QUERY,
        BULK_QUERY_CUSTOMERS, BULK_QUERY_LINE_ITEMS, BULK_QUERY_ORDERS,
        BULK_STATUS_QUERY, GRAPHQL_URL, HEADERS, SESSION, SHOP_DOMAIN,
    )


# ── Cell 3: Functions ──────────────────────────────────────────────────────
@app.cell
def _(
    BULK_CANCEL_MUTATION, BULK_NODE_QUERY, BULK_QUERY_CUSTOMERS,
    BULK_QUERY_LINE_ITEMS, BULK_QUERY_ORDERS, BULK_STATUS_QUERY,
    GRAPHQL_URL, SESSION, json, pd, requests, time,
):
    def bulk_start(query: str) -> str:
        result  = SESSION.post(GRAPHQL_URL, json={"query": BULK_STATUS_QUERY}, timeout=60)
        current = result.json()["data"]["currentBulkOperation"]

        if current and current["status"] in ("RUNNING", "CREATED"):
            SESSION.post(
                GRAPHQL_URL,
                json={"query": BULK_CANCEL_MUTATION, "variables": {"id": current["id"]}},
                timeout=60,
            )
            for _ in range(30):
                time.sleep(3)
                chk    = SESSION.post(GRAPHQL_URL, json={"query": BULK_STATUS_QUERY}, timeout=60).json()
                chk_op = chk["data"]["currentBulkOperation"]
                if not chk_op or chk_op["status"] not in ("RUNNING", "CREATED", "CANCELING"):
                    break
            else:
                raise Exception("Timed out waiting for bulk operation to cancel")

        mutation = f"""
        mutation {{
          bulkOperationRunQuery(query: \"\"\"{query}\"\"\") {{
            bulkOperation {{ id status }}
            userErrors {{ field message }}
          }}
        }}
        """
        result      = SESSION.post(GRAPHQL_URL, json={"query": mutation}, timeout=60).json()
        user_errors = result["data"]["bulkOperationRunQuery"]["userErrors"]
        if user_errors:
            raise Exception(f"Bulk operation errors: {user_errors}")
        return result["data"]["bulkOperationRunQuery"]["bulkOperation"]["id"]

    def bulk_poll(op_id: str, poll_interval: int = 5) -> str:
        time.sleep(2)
        while True:
            result = SESSION.post(
                GRAPHQL_URL,
                json={"query": BULK_NODE_QUERY, "variables": {"id": op_id}},
                timeout=60,
            ).json()
            op = result["data"]["node"]
            if op is None:
                time.sleep(poll_interval)
                continue
            status = op["status"]
            if status == "COMPLETED":
                return op["url"]
            elif status in ("FAILED", "CANCELED"):
                raise Exception(f"Bulk operation failed: {status} — {op.get('errorCode')}")
            time.sleep(poll_interval)

    def load_customers(url: str) -> list:
        # Plain requests.get — the GCS signed URL must NOT receive Shopify auth headers
        resp = requests.get(url, stream=True, timeout=300)
        resp.raise_for_status()
        rows = []
        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            obj = json.loads(raw_line)
            if "Customer/" in obj.get("id", ""):
                rows.append(obj)
        return rows

    def load_orders(url: str) -> list:
        resp = requests.get(url, stream=True, timeout=300)
        resp.raise_for_status()
        rows = []
        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            obj = json.loads(raw_line)
            if "Order/" in obj.get("id", "") and obj.get("__parentId") is None:
                rows.append(obj)
        return rows

    def load_line_items(url: str) -> list:
        resp = requests.get(url, stream=True, timeout=300)
        resp.raise_for_status()
        order_ids = set()
        rows      = []
        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            obj       = json.loads(raw_line)
            gid       = obj.get("id", "")
            parent_id = obj.get("__parentId")
            if "Order/" in gid and parent_id is None:
                order_ids.add(gid)
            elif "LineItem/" in gid and parent_id in order_ids:
                rows.append((parent_id, obj))
        return rows

    def _extract_money(obj, key="shopMoney"):
        if obj and key in obj:
            return float(obj[key].get("amount", 0))
        return None

    def customers_to_df(raw_rows: list) -> pd.DataFrame:
        parsed = []
        for obj in raw_rows:
            addr    = obj.get("defaultAddress") or {}
            email_c = obj.get("emailMarketingConsent") or {}
            sms_c   = obj.get("smsMarketingConsent") or {}
            parsed.append({
                "customer_id"           : obj.get("id"),
                "first_name"            : obj.get("firstName"),
                "last_name"             : obj.get("lastName"),
                "email"                 : obj.get("email"),
                "phone"                 : obj.get("phone"),
                "created_at"            : obj.get("createdAt"),
                "updated_at"            : obj.get("updatedAt"),
                "city"                  : addr.get("city"),
                "country"               : addr.get("country"),
                "country_code"          : addr.get("countryCode"),
                "zip"                   : addr.get("zip"),
                "email_marketing_state" : email_c.get("marketingState"),
                "sms_marketing_state"   : sms_c.get("marketingState"),
                "number_of_orders"      : obj.get("numberOfOrders"),
                "total_spent"           : float(obj["amountSpent"]["amount"]) if obj.get("amountSpent") else None,
                "currency"              : obj["amountSpent"]["currencyCode"] if obj.get("amountSpent") else None,
                "tags"                  : ", ".join(obj.get("tags", [])),
                "verified_email"        : obj.get("verifiedEmail"),
            })
        df = pd.DataFrame(parsed)
        df["number_of_orders"] = pd.to_numeric(df["number_of_orders"], errors="coerce").astype("Int32")
        for col in ["created_at", "updated_at"]:
            df[col] = pd.to_datetime(df[col], utc=True)
        for col in ["email_marketing_state", "sms_marketing_state", "country_code", "currency"]:
            df[col] = df[col].astype("category")
        return df

    def orders_to_df(raw_rows: list) -> pd.DataFrame:
        parsed = []
        for obj in raw_rows:
            parsed.append({
                "customer_id"           : (obj.get("customer") or {}).get("id"),
                "order_id"              : obj.get("id"),
                "order_name"            : obj.get("name"),
                "guest_email"           : obj.get("email"),
                "order_created_at"      : obj.get("createdAt"),
                "order_cancelled_at"    : obj.get("cancelledAt"),
                "cancel_reason"         : obj.get("cancelReason"),
                "total_price"           : _extract_money(obj.get("totalPriceSet")),
                "total_discounts"       : _extract_money(obj.get("totalDiscountsSet")),
                "total_shipping"        : _extract_money(obj.get("totalShippingPriceSet")),
                "total_tax"             : _extract_money(obj.get("totalTaxSet")),
                "total_refunded"        : _extract_money(obj.get("totalRefundedSet")),
                "financial_status"      : obj.get("displayFinancialStatus"),
                "fulfillment_status"    : obj.get("displayFulfillmentStatus"),
                "return_status"         : obj.get("returnStatus"),
                "source_name"           : obj.get("sourceName"),
                "discount_codes"        : ", ".join(obj.get("discountCodes", [])),
                "shipping_country"      : (obj.get("shippingAddress") or {}).get("country"),
                "shipping_country_code" : (obj.get("shippingAddress") or {}).get("countryCode"),
            })
        df = pd.DataFrame(parsed)
        for col in ["order_created_at", "order_cancelled_at"]:
            df[col] = pd.to_datetime(df[col], utc=True)
        for col in ["financial_status", "fulfillment_status", "return_status",
                    "source_name", "cancel_reason", "shipping_country_code"]:
            df[col] = df[col].astype("category")
        return df

    def line_items_to_df(raw_rows: list) -> pd.DataFrame:
        parsed = []
        for parent_id, obj in raw_rows:
            product = obj.get("product") or {}
            parsed.append({
                "order_id"              : parent_id,
                "line_item_id"          : obj.get("id"),
                "product_id"            : product.get("id"),
                "product_title"         : product.get("title"),
                "product_type"          : product.get("productType"),
                "product_tags"          : ", ".join(product.get("tags", [])),
                "sku"                   : obj.get("sku"),
                "quantity"              : obj.get("quantity"),
                "discounted_unit_price" : _extract_money(obj.get("discountedUnitPriceSet")),
                "total_discount"        : _extract_money(obj.get("totalDiscountSet")),
            })
        df = pd.DataFrame(parsed)
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").astype("Int32")
        df["product_type"] = df["product_type"].astype("category")
        return df

    def run_shopify_pipeline():
        """Run all three bulk operations and return (df_customers, df_orders, df_line_items)."""
        op_id        = bulk_start(BULK_QUERY_CUSTOMERS)
        df_customers = customers_to_df(load_customers(bulk_poll(op_id)))

        op_id     = bulk_start(BULK_QUERY_ORDERS)
        df_orders = orders_to_df(load_orders(bulk_poll(op_id)))

        op_id         = bulk_start(BULK_QUERY_LINE_ITEMS)
        df_line_items = line_items_to_df(load_line_items(bulk_poll(op_id)))

        return df_customers, df_orders, df_line_items

    return (run_shopify_pipeline,)


# ── Cell 4: Main ───────────────────────────────────────────────────────────
@app.cell
def _(run_shopify_pipeline):
    df_customers, df_orders, df_line_items = run_shopify_pipeline()
    return df_customers, df_line_items, df_orders


@app.cell
def _(df_customers):
    df_customers
    return


@app.cell
def _(df_line_items):
    df_line_items
    return


@app.cell
def _(df_orders, pd):
    df_orders[
        df_orders["order_created_at"] >= pd.Timestamp("2026-03-17", tz="UTC")
    ]
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
