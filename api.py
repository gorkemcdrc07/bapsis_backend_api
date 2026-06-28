from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import tempfile
import traceback
import pandas as pd
import json
import os

from truck_routing_v18 import TariffEngine

app = FastAPI(title="Bapsis Backend API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"ok": True}


def safe_int(v, default=0):
    try:
        if pd.isna(v):
            return default
        return int(v)
    except Exception:
        return default


def safe_float(v, default=0.0):
    try:
        if pd.isna(v):
            return default
        return float(v)
    except Exception:
        return default


def dataframe_to_records(df: pd.DataFrame):
    if df is None or df.empty:
        return []

    clean_df = df.copy()

    for col in clean_df.columns:
        clean_df[col] = clean_df[col].where(pd.notnull(clean_df[col]), None)

    return clean_df.to_dict(orient="records")


def build_totals(summary_df: pd.DataFrame, truck_capacity: float):
    if summary_df is None or summary_df.empty:
        return {
            "total_cost": 0,
            "total_pallets": 0,
            "avg_utilization_pct": 0,
            "fleet_utilization_pct": 0,
            "truck_count": 0,
        }

    total_cost = safe_float(summary_df["total_cost"].sum())
    total_pallets = safe_float(summary_df["total_pallets"].sum())

    avg_util = 0
    if "utilization_%" in summary_df.columns:
        avg_util = safe_float(summary_df["utilization_%"].mean())

    truck_count = len(summary_df)

    fleet_util = 0
    if truck_count > 0 and truck_capacity > 0:
        fleet_util = (total_pallets / (truck_count * truck_capacity)) * 100

    return {
        "total_cost": round(total_cost, 2),
        "total_pallets": round(total_pallets, 2),
        "avg_utilization_pct": round(avg_util, 1),
        "fleet_utilization_pct": round(fleet_util, 1),
        "truck_count": truck_count,
    }


def build_manual_plan(orders):
    plan = {}
    truck_loads = {}

    for index, order in enumerate(orders, start=1):
        stops = [
            order.get("varis1"),
            order.get("varis2"),
            order.get("varis3"),
            order.get("varis4"),
        ]

        stops = [str(x).strip() for x in stops if x and str(x).strip()]

        if not stops:
            continue

        truck_name = f"Truck{index}"
        plan[truck_name] = stops
        truck_loads[truck_name] = safe_int(order.get("palet"), 1)

    return plan, truck_loads


def get_available_dates(engine):
    if not hasattr(engine, "demands") or engine.demands is None or engine.demands.empty:
        return []

    if "date" not in engine.demands.columns:
        return []

    return (
        pd.to_datetime(engine.demands["date"], errors="coerce")
        .dt.strftime("%Y-%m-%d")
        .dropna()
        .unique()
        .tolist()
    )


@app.post("/plan")
async def plan(
    data_file: UploadFile = File(...),
    demand_file: UploadFile = File(...),
    selected_date: str = Form(...),
    strategy: str = Form("greedy"),
    max_stops: int = Form(3),
    fixed_cost: float = Form(0),
):
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            data_path = os.path.join(
                tmpdir,
                data_file.filename or "TruckRoutingData.xlsx"
            )

            demand_path = os.path.join(
                tmpdir,
                demand_file.filename or "TruckRoutingDemands.xlsx"
            )

            with open(data_path, "wb") as f:
                f.write(await data_file.read())

            with open(demand_path, "wb") as f:
                f.write(await demand_file.read())

            engine = TariffEngine(data_path, demand_path)

            available_dates = get_available_dates(engine)
            run_date = selected_date

            if selected_date not in available_dates and available_dates:
                run_date = available_dates[0]

            print("\n======================")
            print("SELECTED DATE:", selected_date)
            print("AVAILABLE DATES:", available_dates)
            print("RUN DATE:", run_date)
            print("DEMAND COLUMNS:", engine.demands.columns.tolist())
            print("FIRST 10 DEMANDS:")
            print(engine.demands.head(10))
            print("======================\n")

            engine.params["max_stops_per_truck"] = max_stops
            engine.params["vehicle_fixed_cost"] = fixed_cost

            if strategy == "ortools":
                plan_data = engine.optimize_with_ortools(run_date)
            else:
                plan_data = engine.allocate_greedy(run_date)

            summary = engine.multi_truck_costs(plan_data)

            if isinstance(summary, pd.DataFrame) and not summary.empty:
                summary = summary.sort_values(
                    "total_cost",
                    ascending=False
                ).reset_index(drop=True)

                totals = build_totals(
                    summary,
                    safe_float(engine.truck_capacity, 33)
                )

                summary_records = dataframe_to_records(summary)
            else:
                totals = build_totals(
                    pd.DataFrame(),
                    safe_float(engine.truck_capacity, 33)
                )
                summary_records = []

            return {
                "plan": plan_data,
                "summary": summary_records,
                "totals": totals,
                "truck_capacity": safe_int(getattr(engine, "truck_capacity", 33), 33),
                "depot_name": getattr(engine, "depot_name", ""),
                "selected_date": selected_date,
                "run_date": run_date,
                "available_dates": available_dates,
                "missing_tariffs": sorted(list(getattr(engine, "missing_tariffs", set()))),
            }

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "error": str(e),
                "traceback": traceback.format_exc(),
            },
        )


@app.post("/manual-plan")
async def manual_plan(
    data_file: UploadFile = File(...),
    orders_json: str = Form(...),
):
    try:
        orders = json.loads(orders_json)

        if not isinstance(orders, list):
            return JSONResponse(
                status_code=400,
                content={"error": "orders_json must be a list."},
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            data_path = os.path.join(
                tmpdir,
                data_file.filename or "TruckRoutingData.xlsx"
            )

            demand_path = os.path.join(
                tmpdir,
                "ManualDemands.xlsx"
            )

            with open(data_path, "wb") as f:
                f.write(await data_file.read())

            empty_demands = pd.DataFrame(
                columns=["date", "wh_name", "demand_units"]
            )

            with pd.ExcelWriter(demand_path, engine="openpyxl") as writer:
                empty_demands.to_excel(
                    writer,
                    sheet_name="Demands",
                    index=False
                )

            engine = TariffEngine(data_path, demand_path)

            plan_data, truck_loads = build_manual_plan(orders)
            engine.last_truck_loads = truck_loads

            summary = engine.multi_truck_costs(plan_data)

            if isinstance(summary, pd.DataFrame) and not summary.empty:
                summary = summary.sort_values(
                    "total_cost",
                    ascending=False
                ).reset_index(drop=True)

                totals = build_totals(
                    summary,
                    safe_float(engine.truck_capacity, 33)
                )

                summary_records = dataframe_to_records(summary)
            else:
                totals = build_totals(
                    pd.DataFrame(),
                    safe_float(engine.truck_capacity, 33)
                )
                summary_records = []

            return {
                "plan": plan_data,
                "summary": summary_records,
                "totals": totals,
                "truck_capacity": safe_int(getattr(engine, "truck_capacity", 33), 33),
                "depot_name": getattr(engine, "depot_name", ""),
                "missing_tariffs": sorted(list(getattr(engine, "missing_tariffs", set()))),
            }

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "error": str(e),
                "traceback": traceback.format_exc(),
            },
        )