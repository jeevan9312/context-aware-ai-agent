# Retail AI-OS - Requirements

Document owner: Meera Iyer
Last updated: 2026-10-20

## Functional requirements
- FR-1: Ingest daily sales data from store POS systems into a central store.
- FR-2: Forecast demand per product per store for the next 14 days.
- FR-3: Raise a stock alert when a stock-out is predicted within 3 days.
- FR-4: Let store managers ask operational questions in natural language.
- FR-5: Show which data sources support each assistant answer.

## Non-functional requirements
- NFR-1: The assistant must answer within 10 seconds.
- NFR-2: Forecast accuracy target is MAPE below 15 percent on pilot stores.
- NFR-3: Store data must not leave the approved cloud region.
- NFR-4: Any assistant action that changes data needs manager approval.

## Out of scope
- Supplier ordering automation
- Customer-facing features