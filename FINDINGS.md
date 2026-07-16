# Process Mining Findings — Decarbonizing Travel (Celonis Capstone)

Based on the process mining analysis of the travel event log (`public_trip_event_log.csv`) and the master dataset (`public_trip_data.csv`), here are the key insights, bottlenecks, and recommendations.

---

## 1. Process Bottlenecks and Inefficiencies

1. **Booking-to-Submission Latency (~5 Days):**
   * **Observation:** The transition from `Book Mode of Transportation` to `Book Lodging` takes **2.13 days** (mean), and from `Book Lodging` to `Submit Travel Request` takes another **2.99 days** (mean).
   * **Impact:** Employees take a total of **5.12 days** on average just to submit a travel request after starting the booking. This sequential, manual entry process delays formal request submission and increases the risk of price inflation and inventory loss.

2. **High Rework Latency on Flight Disruptions (~20 Days):**
   * **Observation:** Flight cancellations (1,153 events) and flight changes (2,222 events) occur frequently. The transition from booking mode to `Flight Cancellation` takes **20.24 days** on average, and `Flight Change` takes **19.48 days** on average.
   * **Impact:** Once a flight is disrupted or changed, the cycle time to resolve it and book alternative transport is extremely long, leading to travel delays and significant administrative overhead.

3. **Booking Lead Time Gap (~17 Days):**
   * **Observation:** The average duration between `Receive Confirmation` and `Take Departure Flight` is **17.21 days** (median **19.32 days**).
   * **Impact:** While booking 2.5 weeks in advance is reasonable, there is room to improve this lead time. Booking earlier (e.g., >21 days in advance) typically yields much lower ticket prices and a wider selection of direct, lower-emission flights.

---

## 2. Actionable Recommendations

1. **Mandatory Rail-First Policy for Regional Travel:**
   * **Insight:** **100%** of train trips in the dataset are classified as Low Carbon (`HighCarbon = 0`). In contrast, **21.4%** of Economy flights, **56.4%** of Business class flights, and **62.9%** of First Class flights are High Carbon.
   * **Action:** Mandate that all business travel for distances under 500 km (or routes with high-speed rail connections) must be booked via train instead of flight.

2. **Tighten Controls on Out-of-Policy Bookings:**
   * **Insight:** Out-of-policy bookings (`OutOfPolicy = Yes`) have a **38.5%** rate of being High Carbon, compared to only **22.0%** for in-policy bookings.
   * **Action:** Implement a hard-block in the booking system for high-carbon out-of-policy choices, requiring director-level approval before the travel request can be submitted.

3. **Deploy a Unified Travel Booking Portal:**
   * **Insight:** The booking-to-submission bottleneck (~5 days) is driven by disconnected steps.
   * **Action:** Integrate transportation and lodging booking into a single-session wizard that automatically aggregates and submits the travel request for approval in one click, reducing latency to <1 day.

4. **Promote Low-Emission Rental Vehicles:**
   * **Insight:** Electric rentals (`Fiat 500 electric`) have a **5.1%** High Carbon rate, compared to hybrid (`BMW 3 plugin hybrid`, **10.4%**) and diesel (`BMW 3 diesel`, **10.7%**).
   * **Action:** Restructure the corporate rental car policy to default to electric vehicles (EVs) or smaller petrol/diesel vehicles, restricting SUVs and luxury diesel classes.

---

## 3. Conformance and Process Deviation Issues

* **High Process Variability:** The process has **358 unique variants** across 65,289 cases.
* **Low Strict Conformance:** Only **7.63%** of cases follow the standard path (Variant #1: Book -> Lodging -> Request -> Approve -> Confirm -> Departure -> Return -> Expense -> Approve -> Reimburse) exactly.
* **Non-Linear Booking Sequences:** We observed negative minimum durations for transitions like `Book Lodging -> Submit Travel Request` (-15.4 days), indicating that lodging is sometimes booked out-of-sequence (e.g., after submission or even after travel), violating standard corporate compliance procedures.
* **Abandoned/Truncated Cases:** Variant #3 (representing **3.16%** of cases) starts with `Manager Preapproved -> Trip Extension` and stops at `Submit Travel Request` without ever completing travel or expenses, highlighting incomplete or abandoned trips that clutter the system.
