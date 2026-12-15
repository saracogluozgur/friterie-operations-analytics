"""Queueing and inventory analysis for the Friterie course case.

Analysis by Ozgur Saracoglu; resource scaffolding adapted from course starter code.
"""

import simpy#simulation library
import statistics#used for general statistics
import matplotlib#used for plotting
import numpy as np#used for mathematical calculation
import pandas#working with dataframes
#The default simpy resource implementation does not allow to model a time-dependent capacity
from simpy.resources.resource import Resource, Request, Release
from simpy.core import BoundClass
from simpy.resources.base import BaseResource
from functools import partial, wraps



#we overloaded the basic resource class and make it mutable in order that it can handle changing capacity throughout the day
class VariableResource(BaseResource):
    def __init__(self, env, capacity):
        super(VariableResource, self).__init__(env, capacity)
        self.users = []
        self.queue = self.put_queue

    @property
    def count(self):
        return len(self.users)

    request = BoundClass(Request)
    release = BoundClass(Release)

    def _do_put(self, event):
        if len(self.users) < self.capacity:
            self.users.append(event)
            event.usage_since = self._env.now
            event.succeed()

    def _do_get(self, event):
        try:
            self.users.remove(event.request)
        except ValueError:
            pass
        event.succeed()

    def _change_capacity(self, capacity):#this function will allow you to change the capacity 
        self._capacity = capacity
        


seed=1 #seed to start the random number sequence
nbrtimeslots=11#11 timeslots of 1 hour per day
nbrdays=100#number of days the simulation will be run
arrivalrates=np.array([3.0,12.0,35.0,12.0,9.0,6.0,6.0,28.0,35.0,12.0,12.0])#arrival rates per timeslot of 60 minutes
interarrival_mean=60/arrivalrates                                         
service_mean=4.0 # mean service time in minutes                      
service_stdev=0.5 #standard deviation of the service time in minutes
service_kappa = (service_mean/service_stdev)**2 #shape parameter of the gamma distribution
service_theta = service_stdev**2.0/service_mean#scale parameter of the gamma distribution
servers=2 #number of servers during the first timeslot
serverschedule=np.array([2,2,3,1,1,1,1,1,2,2,2])#original schedule
sim_time = 11*60#in minutes, full day at the friterie consists of 11 working hours

class customerdata:
    def __init__(self, arrivaltime,waitingtime,lost,servicetime): 
        self.arrivaltime = arrivaltime 
        self.waitingtime = waitingtime
        self.lost = lost
        self.servicetime=servicetime
#this list will store all customer information for a single day
customers=[]
#this list will store all customer information over all simulated days
customersdaily=[]

class resourcedata:
    def __init__(self, time,inuse,inqueue): 
        self.time = time #moment in time when there is a change in resource usage
        self.inuse = inuse#number of resources used
        self.inqueue = inqueue#number of customers requesting a resource
#this list will store all resource information for a single day
resources=[]
#this list will store all resource information over all simulated days
resourcesdaily=[]

#wrapper and monitor to obtain resource information everytime there is a change in resource usage/request
def patch_resource(resource, pre=None, post=None):
    def get_wrapper(func):
        # Generate a wrapper for put/get/request/release
        @wraps(func)
        def wrapper(*args, **kwargs):
            # This is the actual wrapper
            # Call "pre" callback
            if pre:
                pre(resource)
            # Perform actual operation
            ret = func(*args, **kwargs)
            # Call "post" callback
            if post:
                post(resource)
            return ret
        return wrapper

     # Replace the original operations with our wrapper
    for name in ['put', 'get', 'request', 'release']:
         if hasattr(resource, name):
             setattr(resource, name, get_wrapper(getattr(resource, name)))

def monitor(resource):
     """This is our monitoring callback."""
     resources.append(resourcedata(resource._env.now,resource.count,len(resource.queue)))


# --- Case rules (from assignment) ---
MAX_QUEUE_LEN = 10      # maximum queue length
RENEGE_TIME = 15        # customers leave after 15 minutes waiting
# Keep a large day span so after-closing service completion does not overlap next day timestamps.
DAY_SPAN = sim_time * 10

def current_timeslot(minute_now):
    """Return the current timeslot index (0..10) based on simulation time in minutes."""
    slot = int(minute_now // 60)
    if slot < 0:
        slot = 0
    if slot >= nbrtimeslots:
        slot = nbrtimeslots - 1
    return slot

def sample_service_time():
    """Gamma service time with given kappa (shape) and theta (scale)."""
    # Service time: mean = 4 min, std = 0.5 min (Gamma distribution)
    # shape = (mean/std)^2 = 64, scale = std^2/mean = 0.0625
    return np.random.gamma(shape=service_kappa, scale=service_theta)

def customer(env, server, day_index, cust_id):
    """
    Customer process:
    - Balk if queue already at MAX_QUEUE_LEN
    - Otherwise request server, but renege after RENEGE_TIME minutes
    - If served, record waiting and service time
    """
    arrivaltime = env.now
    queue_len = len(server.queue)

    # Balking: if queue full, customer is lost immediately
    if queue_len >= MAX_QUEUE_LEN:
        customers.append(customerdata(arrivaltime + day_index * DAY_SPAN, 0.0, 1, 0.0))
        return

    req = server.request()

    # Wait for either service start OR reneging timeout
    results = yield req | env.timeout(RENEGE_TIME)

    if req not in results:
        # Reneged: did not get served in time
        try:
            req.cancel()
        except Exception:
            pass
        waitingtime = env.now - arrivaltime
        customers.append(customerdata(arrivaltime + day_index * DAY_SPAN, waitingtime, 1, 0.0))
        return

    waitingtime = env.now - arrivaltime
    servicetime = sample_service_time()
    yield env.timeout(servicetime)
    server.release(req)

    customers.append(customerdata(arrivaltime + day_index * DAY_SPAN, waitingtime, 0, servicetime))

def customer_arrivals(env, server, day_index):
    """
    Time-dependent arrival process:
    Interarrival times are exponential with mean interarrival_mean[timeslot].
    """
    cust_id = 0
    while env.now < sim_time:
        slot = current_timeslot(env.now)
        ia = np.random.exponential(scale=interarrival_mean[slot])
        yield env.timeout(ia)
        if env.now < sim_time:
            cust_id += 1
            env.process(customer(env, server, day_index, cust_id))

def capacity_changer(env, server):
    """
    Change capacity (number of servers) each hour based on serverschedule.
    """
    for slot in range(nbrtimeslots):
        server._change_capacity(int(serverschedule[slot]))
        monitor(server)
        yield env.timeout(60)

def run_one_day(day_index):
    """
    Run a single day and continue service after 21:00 until the system is empty.
    """
    customers.clear()
    resources.clear()

    env = simpy.Environment()
    server = VariableResource(env, int(serverschedule[0]))

    patch_resource(server, post=monitor)
    monitor(server)

    env.process(capacity_changer(env, server))
    env.process(customer_arrivals(env, server, day_index))

    # 1) Opening period: no new arrivals after 21:00.
    env.run(until=sim_time)

    # 2) Closing rule: keep serving until queue + service are empty.
    while server.count > 0 or len(server.queue) > 0:
        env.run(until=env.now + 1.0)

    for c in customers:
        customersdaily.append(c)
    for r in resources:
        resourcesdaily.append(resourcedata(r.time + day_index * DAY_SPAN, r.inuse, r.inqueue))


import numpy as np
import matplotlib.pyplot as plt
import math

# Figure A1: Arrival rate by timeslot (case input)
timeslot_labels = [
    '10-11', '11-12', '12-13', '13-14', '14-15', '15-16',
    '16-17', '17-18', '18-19', '19-20', '20-21'
]

plt.figure(figsize=(10, 4))
plt.bar(timeslot_labels, arrivalrates, color='#1f77b4')
plt.title('Figure A1 - Arrival Rate by Timeslot')
plt.xlabel('Timeslot')
plt.ylabel('Arrivals per hour')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Figure A2: Service-time histogram + fitted gamma density
np.random.seed(42)
service_samples = np.random.gamma(shape=service_kappa, scale=service_theta, size=5000)

x = np.linspace(0.5, 8.0, 500)
# Numerically stable log-pdf for Gamma(k, theta)
log_pdf = (
    (service_kappa - 1.0) * np.log(x)
    - (x / service_theta)
    - math.lgamma(service_kappa)
    - service_kappa * np.log(service_theta)
)
gamma_pdf = np.exp(log_pdf)

plt.figure(figsize=(10, 4))
plt.hist(service_samples, bins=40, density=True, alpha=0.6, color='#6baed6', label='Simulated service times')
plt.plot(x, gamma_pdf, color='#d62728', linewidth=2.0, label='Fitted Gamma density')
plt.title('Figure A2 - Service Time Distribution (Gamma)')
plt.xlabel('Service time (minutes)')
plt.ylabel('Density')
plt.legend()
plt.tight_layout()
plt.show()


import matplotlib.pyplot as plt

def _allocate_interval_to_slots(day_start, t_start, t_end, inuse_value, serverschedule_used, busy_time, cap_time):
    """Allocate one time interval to hourly slots accurately."""
    t = t_start
    while t < t_end:
        rel = t - day_start
        if rel >= sim_time:
            break
        slot = int(rel // 60)
        slot_end = day_start + min((slot + 1) * 60, sim_time)
        chunk_end = min(t_end, slot_end)
        dt = chunk_end - t
        if dt > 0:
            busy_time[slot] += inuse_value * dt
            cap_time[slot] += float(serverschedule_used[slot]) * dt
        t = chunk_end

def compute_kpis(serverschedule_used):
    """
    Compute per-timeslot KPIs:
    - avg waiting time (served only)
    - % lost (balked + reneged) / total arrivals
    - utilization (time-weighted inuse / capacity, slot-accurate)
    """
    cdf = pandas.DataFrame([
        {
            "arrivaltime": c.arrivaltime,
            "waitingtime": c.waitingtime,
            "lost": c.lost,
            "servicetime": c.servicetime,
        }
        for c in customersdaily
    ])

    cdf["time_in_day"] = cdf["arrivaltime"] % DAY_SPAN
    cdf["slot"] = (cdf["time_in_day"] // 60).astype(int)

    arrivals_by_slot = cdf.groupby("slot").size()
    lost_by_slot = cdf.groupby("slot")["lost"].sum()

    served = cdf[cdf["lost"] == 0].copy()
    wt_by_slot = served.groupby("slot")["waitingtime"].mean()

    lost_pct_by_slot = (lost_by_slot / arrivals_by_slot) * 100

    rdf = pandas.DataFrame([
        {"time": r.time, "inuse": r.inuse, "inqueue": r.inqueue}
        for r in resourcesdaily
    ])

    busy_time = np.zeros(nbrtimeslots, dtype=float)
    cap_time = np.zeros(nbrtimeslots, dtype=float)

    if not rdf.empty:
        rdf = rdf.sort_values(["time"]).reset_index(drop=True)

        for d in range(nbrdays):
            day_start = d * DAY_SPAN
            day_end = day_start + DAY_SPAN
            open_end = day_start + sim_time

            day_events = rdf[(rdf["time"] >= day_start) & (rdf["time"] < day_end)]
            if day_events.empty:
                continue

            times = day_events["time"].to_numpy()
            inuses = day_events["inuse"].to_numpy()

            for i in range(len(times) - 1):
                seg_start = max(times[i], day_start)
                seg_end = min(times[i + 1], open_end)
                if seg_end > seg_start:
                    _allocate_interval_to_slots(
                        day_start,
                        seg_start,
                        seg_end,
                        inuses[i],
                        serverschedule_used,
                        busy_time,
                        cap_time,
                    )

            # Tail interval until closing time with last known in-use level.
            tail_start = max(times[-1], day_start)
            tail_end = open_end
            if tail_end > tail_start:
                _allocate_interval_to_slots(
                    day_start,
                    tail_start,
                    tail_end,
                    inuses[-1],
                    serverschedule_used,
                    busy_time,
                    cap_time,
                )

    utilization_by_slot = np.divide(
        busy_time,
        cap_time,
        out=np.zeros_like(busy_time),
        where=cap_time > 0,
    )

    kpi = pandas.DataFrame({
        "Arrivals": arrivals_by_slot,
        "Lost_%": lost_pct_by_slot,
        "Avg_Wait_Served_Min": wt_by_slot,
        "Utilization": utilization_by_slot,
    }).fillna(0.0)

    kpi = kpi.reindex(range(nbrtimeslots)).fillna(0.0)
    kpi.index.name = "Timeslot(0=10-11,...,10=20-21)"
    return kpi

def simulate_and_report(schedule_name="Baseline", plot=True):
    """
    Run nbrdays simulation for the current global serverschedule and print KPIs.
    """
    customersdaily.clear()
    resourcesdaily.clear()

    for d in range(nbrdays):
        np.random.seed(seed + d)
        run_one_day(d)

    kpi = compute_kpis(serverschedule_used=serverschedule)

    print("\n========================================")
    print(f"RESULTS: {schedule_name}")
    print("Serverschedule:", serverschedule)
    print("========================================\n")
    print(kpi)

    if plot:
        kpi_plot = kpi.copy()
        kpi_plot["Avg_Wait_Served_Min"].plot(kind="bar", title=f"Avg Waiting Time (served) - {schedule_name}")
        plt.xlabel("Timeslot")
        plt.ylabel("Minutes")
        plt.show()

        kpi_plot["Lost_%"].plot(kind="bar", title=f"Lost Customers (%) - {schedule_name}")
        plt.xlabel("Timeslot")
        plt.ylabel("%")
        plt.show()

        kpi_plot["Utilization"].plot(kind="bar", title=f"Utilization - {schedule_name}")
        plt.xlabel("Timeslot")
        plt.ylabel("Utilization")
        plt.ylim(0, max(1.0, float(kpi_plot["Utilization"].max()) + 0.1))
        plt.show()

    return kpi


# ============================================================
# RUN BASELINE + FEASIBLE OPTIMAL (18H) + ECONOMICS
# ============================================================

if __name__ == "__main__":
    baseline_schedule = np.array([2, 2, 3, 1, 1, 1, 1, 1, 2, 2, 2])
    # Feasible optimal under constraints: total 18 staff-hours, max 3 workers per slot
    improved_schedule = np.array([2, 2, 3, 1, 1, 1, 1, 2, 3, 1, 1])

    # 1) Baseline
    serverschedule = baseline_schedule
    baseline_kpi = simulate_and_report("Baseline (Original Schedule)")

    # 2) Feasible improved schedule
    serverschedule = improved_schedule
    improved_kpi = simulate_and_report("Improved Schedule (Feasible Optimal 18H)")

    # 3) KPI comparison
    comparison = pandas.DataFrame({
        "Baseline_AvgWait": baseline_kpi["Avg_Wait_Served_Min"],
        "Improved_AvgWait": improved_kpi["Avg_Wait_Served_Min"],
        "Baseline_Lost%": baseline_kpi["Lost_%"],
        "Improved_Lost%": improved_kpi["Lost_%"],
        "Baseline_Util": baseline_kpi["Utilization"],
        "Improved_Util": improved_kpi["Utilization"],
    })
    print("\n========================================")
    print("BASELINE vs IMPROVED (per timeslot)")
    print("========================================\n")
    print(comparison)

    # 4) Economics summary (same labor hours, so this is pure contribution gain)
    contribution_per_customer = 10.0 * (1.0 - 0.30)  # average spend * margin after food cost
    wage_per_hour = 25.0

    def overall_reject_rate(kpi):
        return float((kpi["Arrivals"] * (kpi["Lost_%"] / 100.0)).sum() / kpi["Arrivals"].sum() * 100.0)

    def served_per_day(kpi):
        served_total = float((kpi["Arrivals"] * (1.0 - kpi["Lost_%"] / 100.0)).sum())
        return served_total / float(nbrdays)

    base_served_day = served_per_day(baseline_kpi)
    imp_served_day = served_per_day(improved_kpi)

    base_labor_day = float(baseline_schedule.sum()) * wage_per_hour
    imp_labor_day = float(improved_schedule.sum()) * wage_per_hour

    extra_daily_contribution = (imp_served_day - base_served_day) * contribution_per_customer
    extra_daily_labor = imp_labor_day - base_labor_day
    net_daily_impact = extra_daily_contribution - extra_daily_labor

    summary = pandas.DataFrame([{
        "Schedule": "Baseline",
        "Staff_Hours_Day": int(baseline_schedule.sum()),
        "Reject_Rate_%": round(overall_reject_rate(baseline_kpi), 3),
        "Served_Customers_Day": round(base_served_day, 2),
        "Labor_Cost_Day_€": round(base_labor_day, 2),
    }, {
        "Schedule": "Improved Feasible 18H",
        "Staff_Hours_Day": int(improved_schedule.sum()),
        "Reject_Rate_%": round(overall_reject_rate(improved_kpi), 3),
        "Served_Customers_Day": round(imp_served_day, 2),
        "Labor_Cost_Day_€": round(imp_labor_day, 2),
    }])

    print("\n========================================")
    print("PART A ECONOMICS SUMMARY")
    print("========================================\n")
    print(summary)
    print("\nExtra daily contribution (€):", round(extra_daily_contribution, 2))
    print("Extra daily labor cost (€):", round(extra_daily_labor, 2))
    print("Net daily impact (€):", round(net_daily_impact, 2))


import io
import contextlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Schedules used in report
baseline_schedule = np.array([2, 2, 3, 1, 1, 1, 1, 1, 2, 2, 2])
improved_schedule = np.array([2, 2, 3, 1, 1, 1, 1, 2, 3, 1, 1])  # feasible optimal 18h
alt_a_schedule = np.array([2, 2, 3, 1, 1, 1, 1, 2, 2, 2, 1])
alt_b_schedule = np.array([2, 2, 3, 1, 1, 1, 1, 1, 3, 2, 1])
alt_c_schedule = np.array([2, 2, 3, 1, 1, 1, 1, 2, 2, 1, 2])

# Sanity checks for feasibility
for name, sched in {
    'baseline': baseline_schedule,
    'improved': improved_schedule,
    'alt_a': alt_a_schedule,
    'alt_b': alt_b_schedule,
    'alt_c': alt_c_schedule,
}.items():
    assert int(np.sum(sched)) == 18, f'{name} violates 18h/day constraint'
    assert int(np.max(sched)) <= 3, f'{name} violates max 3 workers/slot constraint'

def _run_kpi_quiet(name, schedule):
    global serverschedule
    old = np.array(serverschedule)
    serverschedule = np.array(schedule)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        kpi = simulate_and_report(name, plot=False)
    serverschedule = old
    return kpi

def _overall_reject_rate(kpi):
    return float((kpi['Arrivals'] * (kpi['Lost_%'] / 100.0)).sum() / kpi['Arrivals'].sum() * 100.0)

def _weighted_wait(kpi):
    return float((kpi['Avg_Wait_Served_Min'] * kpi['Arrivals']).sum() / kpi['Arrivals'].sum())

def _served_per_day(kpi):
    return float((kpi['Arrivals'] * (1.0 - kpi['Lost_%'] / 100.0)).sum()) / float(nbrdays)

baseline_kpi_plot = _run_kpi_quiet('Baseline', baseline_schedule)
improved_kpi_plot = _run_kpi_quiet('Improved Feasible 18H', improved_schedule)

slot_labels = ['10-11','11-12','12-13','13-14','14-15','15-16','16-17','17-18','18-19','19-20','20-21']

# -----------------------------
# Table A1
# -----------------------------
table_a1 = pd.DataFrame({
    'Timeslot': slot_labels,
    'Baseline_Arrivals': baseline_kpi_plot['Arrivals'].values,
    'Baseline_Lost_%': np.round(baseline_kpi_plot['Lost_%'].values, 3),
    'Baseline_Wait_Min': np.round(baseline_kpi_plot['Avg_Wait_Served_Min'].values, 3),
    'Baseline_Util': np.round(baseline_kpi_plot['Utilization'].values, 3),
    'Improved_Arrivals': improved_kpi_plot['Arrivals'].values,
    'Improved_Lost_%': np.round(improved_kpi_plot['Lost_%'].values, 3),
    'Improved_Wait_Min': np.round(improved_kpi_plot['Avg_Wait_Served_Min'].values, 3),
    'Improved_Util': np.round(improved_kpi_plot['Utilization'].values, 3),
})
print('Table A1 - Baseline vs Improved KPI by timeslot')
print(table_a1.to_string(index=False))

x = np.arange(len(slot_labels))
width = 0.38

# -----------------------------
# Figure A3
# -----------------------------
plt.figure(figsize=(11, 4))
plt.bar(x - width/2, baseline_kpi_plot['Avg_Wait_Served_Min'].values, width, label='Baseline')
plt.bar(x + width/2, improved_kpi_plot['Avg_Wait_Served_Min'].values, width, label='Improved Feasible 18H')
plt.xticks(x, slot_labels, rotation=45)
plt.ylabel('Minutes')
plt.title('Figure A3 - Average Waiting Time by Timeslot')
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# Figure A4
# -----------------------------
plt.figure(figsize=(11, 4))
plt.bar(x - width/2, baseline_kpi_plot['Lost_%'].values, width, label='Baseline')
plt.bar(x + width/2, improved_kpi_plot['Lost_%'].values, width, label='Improved Feasible 18H')
plt.xticks(x, slot_labels, rotation=45)
plt.ylabel('Lost customers (%)')
plt.title('Figure A4 - Rejected Customers (%) by Timeslot')
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# Figure A5
# -----------------------------
plt.figure(figsize=(11, 4))
plt.bar(x - width/2, baseline_kpi_plot['Utilization'].values, width, label='Baseline')
plt.bar(x + width/2, improved_kpi_plot['Utilization'].values, width, label='Improved Feasible 18H')
plt.xticks(x, slot_labels, rotation=45)
plt.ylabel('Utilization')
plt.title('Figure A5 - Utilization by Timeslot')
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# Table A2 + Figure A6 (scenario economics)
# -----------------------------
scenarios = {
    'Baseline': baseline_schedule,
    'Improved Feasible 18H': improved_schedule,
    'Alt A (18h)': alt_a_schedule,
    'Alt B (18h)': alt_b_schedule,
    'Alt C (18h)': alt_c_schedule,
}
rows = []
for name, sched in scenarios.items():
    kpi = _run_kpi_quiet(name, sched)
    staff_hours = int(np.array(sched).sum())
    labor = staff_hours * 25.0
    rows.append({
        'Scenario': name,
        'Staff_Hours_Day': staff_hours,
        'Reject_%': _overall_reject_rate(kpi),
        'Weighted_Wait_Min': _weighted_wait(kpi),
        'Served_Day': _served_per_day(kpi),
        'Labor_Day_EUR': labor,
    })

scenario_df = pd.DataFrame(rows)
base_row = scenario_df[scenario_df['Scenario'] == 'Baseline'].iloc[0]
scenario_df['Extra_Contribution_EUR'] = (scenario_df['Served_Day'] - base_row['Served_Day']) * 7.0
scenario_df['Net_vs_Baseline_EUR_Day'] = scenario_df['Extra_Contribution_EUR'] - (scenario_df['Labor_Day_EUR'] - base_row['Labor_Day_EUR'])

print('\nTable A2 - Schedule scenario comparison and economics')
print(scenario_df.round(3).to_string(index=False))

plt.figure(figsize=(9, 4))
plt.bar(scenario_df['Scenario'], scenario_df['Net_vs_Baseline_EUR_Day'], color=['#777777', '#2ca02c', '#ff7f0e', '#1f77b4', '#d62728'])
plt.axhline(0, color='black', linewidth=1)
plt.ylabel('EUR per day vs baseline')
plt.title('Figure A6 - Net Daily Impact by Feasible 18H Scenarios')
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()



    # ============================================================
#                    PART B STARTS HERE
# ============================================================

import os
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# CONTROL WHAT TO RUN
# -----------------------------
RUN_PART_A = True   # keep True if you want Part A simulation to run
RUN_PART_B = True   # run Part B when executing full notebook

# If you only want Part B now, set:
# RUN_PART_A = False
# RUN_PART_B = True

# -----------------------------
# PART B - INVENTORY MANAGEMENT
# -----------------------------


def run_part_b_inventory():
    # -----------------------------
    # 0) Inputs from the case (Exhibit 1 + instructions)
    # -----------------------------
    SERVICE_LEVEL = 0.95
    Z_95 = 1.645  # approx z for 95% (one-sided)
    HOLDING_COST_PER_UNIT_PER_DAY = 0.1
    DAYS_PER_YEAR = 365
    REVIEW_PERIOD_DAYS = 7  # periodic review each 7 days

    # Supplier order costs (case text)
    CO_VET = 40  # Frikandel current supplier
    CO_OLI = 5   # other snacks supplier

    # Snack mapping (Exhibit 4 order)
    sku_to_snack = {
        "sku1": "Frikandel",
        "sku2": "Dutch Bitterballs (4 pieces)",
        "sku3": "Mexican Specialty",
        "sku4": "Boulet (2 pieces)",
        "sku5": "Meat Skewer",
        "sku6": "Shrimp Croquettes",
        "sku7": "Chicken Specialty",
        "sku8": "Loempia",
        "sku9": "Dutch Bitterballs vegetarian (4 pieces)",
        "sku10": "Garlic sausage",
    }

    # Exhibit 1: Price & Material cost
    # NOTE: Frikandel material cost: VET=0.40 ; if switching to OLI add +0.03 => 0.43
    snack_params = {
        "Frikandel": {"policy": "Continuous", "price": 1.80, "mat_cost_vet": 0.40, "mat_cost_oli": 0.43},
        "Dutch Bitterballs (4 pieces)": {"policy": "Periodic", "price": 2.20, "mat_cost": 0.38},
        "Mexican Specialty": {"policy": "Periodic", "price": 3.20, "mat_cost": 1.10},
        "Boulet (2 pieces)": {"policy": "Periodic", "price": 2.50, "mat_cost": 0.90},
        "Meat Skewer": {"policy": "Periodic", "price": 6.00, "mat_cost": 2.00},
        "Shrimp Croquettes": {"policy": "Periodic", "price": 4.80, "mat_cost": 1.50},
        "Chicken Specialty": {"policy": "Periodic", "price": 2.70, "mat_cost": 1.00},
        "Loempia": {"policy": "Periodic", "price": 4.00, "mat_cost": 2.00},
        "Dutch Bitterballs vegetarian (4 pieces)": {"policy": "Periodic", "price": 2.30, "mat_cost": 0.40},
        "Garlic sausage": {"policy": "Periodic", "price": 3.60, "mat_cost": 1.20},
    }

    # -----------------------------
    # 1) Load Excel (orderbook.xlsx) from SAME folder as this .py file
    # -----------------------------
    script_dir = os.path.dirname(os.path.abspath(__file__))
    FILEPATH = os.path.join(script_dir, "orderbook.xlsx")

    if not os.path.exists(FILEPATH):
        raise FileNotFoundError(
            f"orderbook.xlsx not found in the same folder as your .py file.\n"
            f"Expected here: {FILEPATH}\n"
            f"Fix: put orderbook.xlsx in: {script_dir}"
        )

    xls = pd.ExcelFile(FILEPATH)
    sheets = xls.sheet_names

    sku_sheets = [s for s in sheets if str(s).strip().lower().startswith("sku")]
    if not sku_sheets:
        raise ValueError("No SKU sheets found. Sheet names should be like sku1, sku2, ... sku10")

    def clean_df(df):
        df = df.copy()
        df.columns = [str(c).strip().lower() for c in df.columns]
        return df

    sku_data = {}
    for sh in sku_sheets:
        df = pd.read_excel(FILEPATH, sheet_name=sh)
        sku_data[str(sh).strip().lower()] = clean_df(df)

    # -----------------------------
    # 2) Helpers
    # -----------------------------
    def safe_col(df, colname, default=0.0):
        if colname in df.columns:
            return df[colname].fillna(default)
        return pd.Series([default] * len(df))

    def estimate_lead_time(df, fallback_mean=1.5, fallback_std=0.5):
        if "lead" in df.columns:
            lead_vals = df["lead"].dropna()
            lead_vals = lead_vals[lead_vals > 0]
            if len(lead_vals) >= 5:
                std = float(lead_vals.std(ddof=1))
                return float(lead_vals.mean()), (std if std > 0 else 0.1)
        return fallback_mean, fallback_std

    def annualize_daily(mu_day):
        return float(mu_day) * DAYS_PER_YEAR

    def eoq(D_annual, Co, h_annual):
        if D_annual <= 0:
            return 0.0
        return math.sqrt((2 * D_annual * Co) / h_annual)

    def rop_continuous(mu_day, sigma_day, L_mean, z=Z_95):
        return mu_day * L_mean + z * sigma_day * math.sqrt(L_mean)

    def target_level_periodic(mu_day, sigma_day, L_mean, R=REVIEW_PERIOD_DAYS, z=Z_95):
        P = R + L_mean
        return mu_day * P + z * sigma_day * math.sqrt(P)

    # -----------------------------
    # 3) Build metrics per SKU
    # -----------------------------
    rows = []
    abc_rows = []

    h_annual = HOLDING_COST_PER_UNIT_PER_DAY * DAYS_PER_YEAR

    for sku, df in sku_data.items():
        snack = sku_to_snack.get(sku, sku)
        params = snack_params.get(snack, {})

        inventory = safe_col(df, "inventory", 0.0)
        order_qty = safe_col(df, "order", 0.0)
        demand = safe_col(df, "demand", 0.0)
        lost = safe_col(df, "lostdemand", 0.0)
        served = (demand - lost).clip(lower=0)

        # Observed costs from data
        holding_cost_obs = float(inventory.sum()) * HOLDING_COST_PER_UNIT_PER_DAY
        n_orders = int((order_qty > 0).sum())

        # Ordering cost per order
        if snack == "Frikandel":
            Co = CO_VET
            mat_cost = params.get("mat_cost_vet", np.nan)
        else:
            Co = CO_OLI
            mat_cost = params.get("mat_cost", np.nan)

        ordering_cost_obs = n_orders * Co

        # Demand stats
        mu_day = float(demand.mean())
        sigma_day = float(demand.std(ddof=1)) if float(demand.std(ddof=1)) > 0 else 0.0
        D_annual = annualize_daily(mu_day)

        # Lead time stats
        L_mean, L_std = estimate_lead_time(df)

        # Policy computations
        policy = str(params.get("policy", "Unknown"))
        Q_star = eoq(D_annual, Co, h_annual)

        if policy.lower().startswith("cont"):
            ROP = rop_continuous(mu_day, sigma_day, L_mean)
            T_level = np.nan
            safety_stock = Z_95 * sigma_day * math.sqrt(L_mean)
            exp_order_cost = (D_annual / Q_star) * Co if Q_star > 0 else np.nan
            exp_hold_cost = (Q_star / 2.0 + safety_stock) * h_annual
        else:
            ROP = np.nan
            T_level = target_level_periodic(mu_day, sigma_day, L_mean, REVIEW_PERIOD_DAYS)
            safety_stock = Z_95 * sigma_day * math.sqrt(REVIEW_PERIOD_DAYS + L_mean)
            exp_order_cost = (DAYS_PER_YEAR / REVIEW_PERIOD_DAYS) * Co
            exp_hold_cost = (mu_day * REVIEW_PERIOD_DAYS / 2.0 + safety_stock) * h_annual

        exp_total_inv_cost = exp_order_cost + exp_hold_cost

        # Revenue / margin for ABC
        price = params.get("price", np.nan)
        revenue = float((served * price).sum()) if pd.notna(price) else np.nan
        gross_margin = float((served * (price - mat_cost)).sum()) if (pd.notna(price) and pd.notna(mat_cost)) else np.nan

        rows.append({
            "SKU": sku,
            "Snack": snack,
            "Policy": policy,
            "Mean daily demand": round(mu_day, 3),
            "Std daily demand": round(sigma_day, 3),
            "Lead time mean (days)": round(L_mean, 3),
            "Co (€/order)": Co,
            "EOQ Q*": round(Q_star, 2),
            "ROP (continuous)": round(ROP, 2) if pd.notna(ROP) else np.nan,
            "Target T (periodic)": round(T_level, 2) if pd.notna(T_level) else np.nan,
            "Observed holding cost (€)": round(holding_cost_obs, 2),
            "Observed ordering cost (€)": round(ordering_cost_obs, 2),
            "Observed total inv cost (€)": round(holding_cost_obs + ordering_cost_obs, 2),
            "Expected annual inv cost (€)": round(float(exp_total_inv_cost), 2) if pd.notna(exp_total_inv_cost) else np.nan,
            "Revenue (€)": round(revenue, 2) if pd.notna(revenue) else np.nan,
            "Gross margin (€)": round(gross_margin, 2) if pd.notna(gross_margin) else np.nan,
        })

        abc_rows.append({
            "Snack": snack,
            "Revenue (€)": revenue,
            "Gross margin (€)": gross_margin
        })

    results_df = pd.DataFrame(rows).sort_values("SKU")
    abc_df = pd.DataFrame(abc_rows).dropna(subset=["Revenue (€)"]).sort_values("Revenue (€)", ascending=False).reset_index(drop=True)

    # -----------------------------
    # 4) ABC analysis (Pareto by Revenue)
    # -----------------------------
    abc_df["Revenue share"] = abc_df["Revenue (€)"] / abc_df["Revenue (€)"].sum()
    abc_df["Cumulative share"] = abc_df["Revenue share"].cumsum()

    def abc_class(cum):
        if cum <= 0.80:
            return "A"
        elif cum <= 0.95:
            return "B"
        else:
            return "C"

    abc_df["ABC class"] = abc_df["Cumulative share"].apply(abc_class)

    print("\n============================")
    print("PART B: ABC (Pareto) by Revenue")
    print("============================")
    print(abc_df[["Snack", "Revenue (€)", "Revenue share", "Cumulative share", "ABC class"]])

    plt.figure()
    plt.plot(np.arange(1, len(abc_df) + 1), abc_df["Cumulative share"], marker="o")
    plt.axhline(0.80, linestyle="--")
    plt.axhline(0.95, linestyle="--")
    plt.xticks(np.arange(1, len(abc_df) + 1), abc_df["Snack"], rotation=75, ha="right")
    plt.ylabel("Cumulative revenue share")
    plt.title("ABC / Pareto curve (Revenue)")
    plt.tight_layout()
    plt.show()

    # -----------------------------
    # 5) Print all inventory results
    # -----------------------------
    print("\n========================================")
    print("PART B: Inventory Results (EOQ / ROP / Target Level at 95% SL)")
    print("========================================")
    print(results_df)

    # -----------------------------
    # 6) Supplier change scenario for Frikandel (VET -> OLI)
    # -----------------------------
    fr_df = sku_data.get("sku1", None)
    if fr_df is not None:
        demand = safe_col(fr_df, "demand", 0.0)
        mu_day = float(demand.mean())
        sigma_day = float(demand.std(ddof=1)) if float(demand.std(ddof=1)) > 0 else 0.0
        D_annual = annualize_daily(mu_day)

        # Lead time for OLI: estimate from other SKUs
        lead_means = []
        for sku, df in sku_data.items():
            if sku != "sku1":
                Lm, _ = estimate_lead_time(df)
                lead_means.append(Lm)
        oli_L_mean = float(np.mean(lead_means)) if lead_means else 1.5

        # Current VET scenario
        Q_vet = eoq(D_annual, CO_VET, h_annual)
        ROP_vet = rop_continuous(mu_day, sigma_day, L_mean=7.0)  # case says ~7 days
        ss_vet = Z_95 * sigma_day * math.sqrt(7.0)
        exp_vet = (D_annual / Q_vet) * CO_VET + (Q_vet / 2.0 + ss_vet) * h_annual

        # Switch to OLI scenario
        Q_oli = eoq(D_annual, CO_OLI, h_annual)
        ROP_oli = rop_continuous(mu_day, sigma_day, L_mean=oli_L_mean)
        ss_oli = Z_95 * sigma_day * math.sqrt(oli_L_mean)
        exp_oli = (D_annual / Q_oli) * CO_OLI + (Q_oli / 2.0 + ss_oli) * h_annual

        scenario = pd.DataFrame([
            {
                "Scenario": "Frikandel - Current supplier VET",
                "Co (€/order)": CO_VET,
                "Lead time mean (days)": 7.0,
                "Material cost (€)": snack_params["Frikandel"]["mat_cost_vet"],
                "EOQ Q*": round(Q_vet, 2),
                "ROP (95% SL)": round(ROP_vet, 2),
                "Expected annual inv cost (€)": round(exp_vet, 2),
            },
            {
                "Scenario": "Frikandel - Switch to OLI",
                "Co (€/order)": CO_OLI,
                "Lead time mean (days)": round(oli_L_mean, 2),
                "Material cost (€)": snack_params["Frikandel"]["mat_cost_oli"],
                "EOQ Q*": round(Q_oli, 2),
                "ROP (95% SL)": round(ROP_oli, 2),
                "Expected annual inv cost (€)": round(exp_oli, 2),
            },
        ])

        print("\n========================================")
        print("PART B: Frikandel Supplier Change (VET -> OLI)")
        print("========================================")
        print(scenario)

    return results_df, abc_df


from pathlib import Path

if "__file__" not in globals():
    __file__ = str((Path.cwd() / "analysis.py").resolve())



# -----------------------------
# MAIN: Run selected parts
# -----------------------------
if __name__ == "__main__":
    # Part A (your simulation) already exists above.
    # We just control whether it runs or not.
    if RUN_PART_A:
        # If your Part A already has its own if __name__ == "__main__": block,
        # it will run anyway. To avoid double-run, set RUN_PART_A=False while doing Part B.
        pass

    if RUN_PART_B:
        run_part_b_inventory()

import io
import contextlib
from pathlib import Path
from statistics import NormalDist
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Run Part B silently to capture result dataframes
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    results_df_plot, abc_df_plot = run_part_b_inventory()

# -----------------------------
# Table B1 + Figure B1 (ABC)
# -----------------------------
abc_table = abc_df_plot[['Snack', 'Revenue (€)', 'Revenue share', 'Cumulative share', 'ABC class']].copy()
print('Table B1 - ABC classification by revenue')
print(abc_table.to_string(index=False))

# -----------------------------
# Table B1.2 (ABC by gross profit)
# -----------------------------
abc_profit = results_df_plot[['Snack', 'Gross margin (€)']].copy()
abc_profit = abc_profit.sort_values('Gross margin (€)', ascending=False).reset_index(drop=True)
abc_profit['Profit share'] = abc_profit['Gross margin (€)'] / abc_profit['Gross margin (€)'].sum()
abc_profit['Cumulative profit share'] = abc_profit['Profit share'].cumsum()

def _abc_class_from_cum(cum):
    if cum <= 0.80:
        return 'A'
    if cum <= 0.95:
        return 'B'
    return 'C'

abc_profit['ABC class (profit)'] = abc_profit['Cumulative profit share'].apply(_abc_class_from_cum)
print('\nTable B1.2 - ABC classification by gross profit')
print(abc_profit.to_string(index=False))

abc_sorted = abc_table.sort_values('Revenue (€)', ascending=False).reset_index(drop=True)
plt.figure(figsize=(10, 4))
plt.plot(np.arange(1, len(abc_sorted) + 1), abc_sorted['Cumulative share'], marker='o')
plt.axhline(0.80, linestyle='--')
plt.axhline(0.95, linestyle='--')
plt.xticks(np.arange(1, len(abc_sorted) + 1), abc_sorted['Snack'], rotation=75, ha='right')
plt.ylabel('Cumulative revenue share')
plt.title('Figure B1 - Pareto Curve (Revenue)')
plt.tight_layout()
plt.show()

# -----------------------------
# Table B2 (full SKU policy results + explicit safety stock)
# -----------------------------
table_b2 = results_df_plot.copy()

# Reconstruct safety stock (95%) from the same policy equations used in the model.
def _ss_from_row(row):
    mu = float(row['Mean daily demand'])
    L = float(row['Lead time mean (days)'])
    if str(row['Policy']).lower().startswith('cont'):
        rop = row['ROP (continuous)']
        if pd.notna(rop):
            return float(rop) - mu * L
        return np.nan
    tgt = row['Target T (periodic)']
    if pd.notna(tgt):
        return float(tgt) - mu * (7.0 + L)
    return np.nan

table_b2['Safety_Stock_95'] = table_b2.apply(_ss_from_row, axis=1)

table_b2_cols = [
    'SKU', 'Snack', 'Policy', 'EOQ Q*', 'ROP (continuous)', 'Target T (periodic)', 'Safety_Stock_95',
    'Observed total inv cost (€)', 'Expected annual inv cost (€)'
]
print('\nTable B2 - SKU inventory policy outputs (including Safety_Stock_95)')
print(table_b2[table_b2_cols].round(2).to_string(index=False))

# -----------------------------
# Table B3 + Figure B2 (savings by SKU)
# -----------------------------
b3 = results_df_plot.copy()
b3['SavingsPotential_vs_observed'] = b3['Observed total inv cost (€)'] - b3['Expected annual inv cost (€)']
b3_sorted = b3.sort_values('SavingsPotential_vs_observed', ascending=False)
print('\nTable B3 - SKU savings potential ranking')
print(b3_sorted[['SKU', 'Snack', 'SavingsPotential_vs_observed']].to_string(index=False))

plt.figure(figsize=(11, 4))
xs = np.arange(len(results_df_plot))
plt.bar(xs - 0.2, results_df_plot['Observed total inv cost (€)'], width=0.4, label='Observed')
plt.bar(xs + 0.2, results_df_plot['Expected annual inv cost (€)'], width=0.4, label='Expected (95% SL)')
plt.xticks(xs, results_df_plot['SKU'], rotation=45)
plt.ylabel('EUR')
plt.title('Figure B2 - Observed vs Expected Inventory Cost by SKU')
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# Figure B3 (service-level sensitivity)
# -----------------------------
script_dir = Path(__file__).resolve().parent
fp = script_dir / 'orderbook.xlsx'
xls = pd.ExcelFile(fp)

sku_to_snack = {
    'sku1': 'Frikandel',
    'sku2': 'Dutch Bitterballs (4 pieces)',
    'sku3': 'Mexican Specialty',
    'sku4': 'Boulet (2 pieces)',
    'sku5': 'Meat Skewer',
    'sku6': 'Shrimp Croquettes',
    'sku7': 'Chicken Specialty',
    'sku8': 'Loempia',
    'sku9': 'Dutch Bitterballs vegetarian (4 pieces)',
    'sku10': 'Garlic sausage',
}

H = 0.1
DAYS = 365
R = 7
h_annual = H * DAYS

def _clean(df):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df

def _lead_mean(df):
    if 'lead' in df.columns:
        lv = df['lead'].dropna()
        lv = lv[lv > 0]
        if len(lv) >= 5:
            return float(lv.mean())
    return 1.5

sku_data = {}
for s in xls.sheet_names:
    sl = str(s).strip().lower()
    if sl.startswith('sku'):
        sku_data[sl] = _clean(pd.read_excel(fp, sheet_name=s))

levels = [0.90, 0.95, 0.99]
costs = []
for sl in levels:
    z = NormalDist().inv_cdf(sl)
    total = 0.0
    for sku, dfk in sku_data.items():
        snack = sku_to_snack.get(sku, sku)
        policy = 'Continuous' if snack == 'Frikandel' else 'Periodic'
        demand = dfk['demand'] if 'demand' in dfk.columns else pd.Series([0] * len(dfk))
        mu = float(demand.mean())
        sig = float(demand.std(ddof=1)) if float(demand.std(ddof=1)) > 0 else 0.0
        D = mu * DAYS
        L = _lead_mean(dfk)
        Co = 40.0 if snack == 'Frikandel' else 5.0
        if policy == 'Continuous':
            Q = ((2 * D * Co) / h_annual) ** 0.5 if D > 0 else 0.0
            ss = z * sig * (L ** 0.5)
            exp_cost = (D / Q) * Co + (Q / 2.0 + ss) * h_annual if Q > 0 else 0.0
        else:
            ss = z * sig * ((R + L) ** 0.5)
            exp_cost = (DAYS / R) * Co + (mu * R / 2.0 + ss) * h_annual
        total += exp_cost
    costs.append(total)

sens_df = pd.DataFrame({'Service_Level': levels, 'Expected_Total_Cost_EUR': costs})
print('\nFigure B3 data - service-level sensitivity')
print(sens_df.to_string(index=False))

plt.figure(figsize=(6, 4))
plt.plot([int(l * 100) for l in levels], costs, marker='o')
plt.xlabel('Service level (%)')
plt.ylabel('Expected total inventory cost (EUR)')
plt.title('Figure B3 - Expected Total Cost vs Service Level')
plt.tight_layout()
plt.show()

# -----------------------------
# Table B4 + Figure B4 (Frikandel supplier scenario)
# -----------------------------
fr = sku_data['sku1']
mu = float(fr['demand'].mean())
sig = float(fr['demand'].std(ddof=1))
D = mu * DAYS
z = 1.645
Co_vet = 40.0
Co_oli = 5.0
mat_vet = 0.40
mat_oli = 0.43
Qv = ((2 * D * Co_vet) / h_annual) ** 0.5
Qo = ((2 * D * Co_oli) / h_annual) ** 0.5

lead_vals = []
for k, d in sku_data.items():
    if k != 'sku1':
        lead_vals.append(_lead_mean(d))
oli_L = float(np.mean(lead_vals)) if lead_vals else 1.5

order_v = (D / Qv) * Co_vet
hold_v = (Qv / 2.0 + z * sig * (7.0 ** 0.5)) * h_annual
material_v = D * mat_vet

order_o = (D / Qo) * Co_oli
hold_o = (Qo / 2.0 + z * sig * (oli_L ** 0.5)) * h_annual
material_o = D * mat_oli

table_b4 = pd.DataFrame([
    {
        'Scenario': 'VET',
        'Ordering_Cost_EUR': order_v,
        'Holding_Cost_EUR': hold_v,
        'Material_Cost_EUR': material_v,
        'Total_Cost_EUR': order_v + hold_v + material_v,
    },
    {
        'Scenario': 'OLI',
        'Ordering_Cost_EUR': order_o,
        'Holding_Cost_EUR': hold_o,
        'Material_Cost_EUR': material_o,
        'Total_Cost_EUR': order_o + hold_o + material_o,
    },
])

print('\nTable B4 - Frikandel supplier cost scenario')
print(table_b4.round(2).to_string(index=False))

labels = table_b4['Scenario'].tolist()
ord_vals = table_b4['Ordering_Cost_EUR'].values
hold_vals = table_b4['Holding_Cost_EUR'].values
mat_vals = table_b4['Material_Cost_EUR'].values

plt.figure(figsize=(7, 4))
plt.bar(labels, ord_vals, label='Ordering')
plt.bar(labels, hold_vals, bottom=ord_vals, label='Holding')
plt.bar(labels, mat_vals, bottom=ord_vals + hold_vals, label='Material')
plt.ylabel('Annual cost (EUR)')
plt.title('Figure B4 - Frikandel Cost Components by Supplier')
plt.legend()
plt.tight_layout()
plt.show()

