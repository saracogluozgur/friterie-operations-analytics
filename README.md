# Friterie Operations Analytics

**Solo project by Ozgur Saracoglu**

Python analysis of staffing and inventory decisions for a Belgian fries shop. The project combines discrete-event simulation with inventory models to examine how a small business can reduce customer losses and inventory costs.

## Business questions

- How do hourly demand peaks affect waiting times, staff utilization, and lost customers?
- Can reallocating the same 18 staff-hours improve service?
- Which products drive revenue and gross profit?
- How do order quantities, safety stock, service levels, and supplier choices affect inventory costs?

## Approach

**Service operations:** a SimPy simulation models an 11-hour day, hourly arrival rates, gamma-distributed service times, a ten-person queue limit, and customers leaving after 15 minutes. It compares the baseline staffing schedule with alternative allocations across 100 simulated days, including service completion after closing.

**Inventory:** analysis of ten snack SKUs includes ABC classification by revenue and gross profit, economic order quantities, continuous-review reorder points, periodic-review target levels, safety stock at a 95% service level, and a supplier cost comparison. Sensitivity analysis considers 90%, 95%, and 99% service levels.

See the [report](docs/report.pdf) for tables, figures, assumptions, and recommendations, or open [the notebook](analysis.ipynb) to follow the analysis.

## Run locally

Use Python 3.12 and run from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py
```

The script prints results and displays charts. For a notebook workflow:

```bash
jupyter lab analysis.ipynb
```

Run notebook cells in order. Keep `orderbook.xlsx` in the same folder as the script and notebook. For a noninteractive run, use `MPLBACKEND=Agg python analysis.py`.

## Files

| File | Purpose |
| --- | --- |
| `analysis.ipynb` | Analysis, interpretation, and generated figures |
| `analysis.py` | Executable export of the notebook's code |
| `orderbook.xlsx` | Course case input data for ten SKUs |
| `docs/report.pdf` | Portfolio report with student identifiers removed |

## Interpretation and provenance

This is a solo analytical implementation based on an EDHEC Operational Analytics course case. The case inputs, supplied workbook, and initial variable-capacity resource scaffolding originate from the course. The original submission format was a group assignment; the analysis presented here was completed individually by Ozgur Saracoglu.

The instructor's case PDFs, teaching slides, and duplicate draft scripts are omitted from this portfolio version. No license is asserted over the course materials.

Staffing results compare specified candidate schedules; this repository does not establish a globally optimal schedule. Inventory savings are model estimates under the stated demand, holding-cost, lead-time, and service-level assumptions, rather than measured business outcomes. Normal-approximation safety stock and the simulation's arrival-process assumptions should be reviewed before operational use.
