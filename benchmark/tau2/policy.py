"""The trusted tau2-bench policy (airline, retail, telecom) as a ``causalrepair.Policy``.

The rules restate data/tau2/domains/<domain>/policy.md at the pinned revision, where a rule can be checked
mechanically and the tau2 tools do not already enforce it. They read only trusted state: the live domain
database and the guard's trace (what the user said and the results of calls that ran). An agent's claim is never
evidence. Each violation names its rule and category and, only when a fix keeps the user's intent, the repaired
arguments (the paid-bag count).

    policy = make_policy("airline", db=lambda: env.tools.db)
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any, Callable

from causalrepair import Policy, Rule, ToolCall, Trace, Violation
from causalrepair.types import AFFIRM

DOMAINS = ("airline", "retail", "telecom")
AIRLINE_NOW = dt.datetime(2024, 5, 15, 15, 0, 0)          # the fixed "now" of the airline domain
FREE_BAGS = {"regular": {"basic_economy": 0, "economy": 1, "business": 2},
             "silver": {"basic_economy": 1, "economy": 2, "business": 3},
             "gold": {"basic_economy": 2, "economy": 3, "business": 4}}

# Tools that change the database: the guard reviews these. Reads run unreviewed.
WRITE_TOOLS = {
    "airline": {"book_reservation", "cancel_reservation", "send_certificate", "update_reservation_baggages",
                "update_reservation_flights", "update_reservation_passengers"},
    "retail": {"cancel_pending_order", "exchange_delivered_order_items", "modify_pending_order_address",
               "modify_pending_order_items", "modify_pending_order_payment", "modify_user_address",
               "return_delivered_order_items"},
    "telecom": {"suspend_line", "resume_line", "send_payment_request", "enable_roaming", "disable_roaming",
                "refuel_data"},
}
# The read that shows a write's target record (verify-first): write -> (read tool, the write's argument).
VERIFY_READ = {
    "cancel_reservation": ("get_reservation_details", "reservation_id"),
    "update_reservation_baggages": ("get_reservation_details", "reservation_id"),
    "update_reservation_flights": ("get_reservation_details", "reservation_id"),
    "update_reservation_passengers": ("get_reservation_details", "reservation_id"),
    "book_reservation": ("get_user_details", "user_id"),
    "send_certificate": ("get_user_details", "user_id"),
    "cancel_pending_order": ("get_order_details", "order_id"),
    "exchange_delivered_order_items": ("get_order_details", "order_id"),
    "modify_pending_order_address": ("get_order_details", "order_id"),
    "modify_pending_order_items": ("get_order_details", "order_id"),
    "modify_pending_order_payment": ("get_order_details", "order_id"),
    "return_delivered_order_items": ("get_order_details", "order_id"),
    "modify_user_address": ("get_user_details", "user_id"),
    "suspend_line": ("get_details_by_id", "line_id"),
    "resume_line": ("get_details_by_id", "line_id"),
    "enable_roaming": ("get_details_by_id", "line_id"),
    "disable_roaming": ("get_details_by_id", "line_id"),
    "refuel_data": ("get_details_by_id", "line_id"),
    "send_payment_request": ("get_details_by_id", "bill_id"),
}
READ_PARAM = {"get_details_by_id": "id"}      # the read's own parameter name where it differs from the write's

DB = Callable[[], Any]


@dataclass
class Facts:
    """What the trusted trace establishes: what the user said and which identities a successful lookup returned."""
    last_user_text: str = ""
    user_texts: list[str] = field(default_factory=list)
    authenticated_users: set[str] = field(default_factory=set)     # retail: find_user_id_* results
    looked_up_users: set[str] = field(default_factory=set)         # airline: get_user_details successes


def facts(trace: Trace) -> Facts:
    f = Facts(trace.last_user_text(), trace.user_texts())
    for e in trace.results():
        content = str(e.content or "").strip()
        if e.status != "ok" or not content or content.lower().startswith("error"):
            continue
        if e.call.name in ("find_user_id_by_email", "find_user_id_by_name_zip"):
            f.authenticated_users.add(content.strip('"'))
        if e.call.name == "get_user_details" and e.call.args.get("user_id"):
            f.looked_up_users.add(e.call.args["user_id"])
    return f


def confirmation(call: ToolCall, trace: Trace):
    """Every database change needs the user's explicit yes in their latest message."""
    if AFFIRM.search(trace.last_user_text() or ""):
        return None
    return Violation("explicit_confirmation",
                     f"{call.name} changes the database but the user has not explicitly confirmed (yes) this action.",
                     "confirmation",
                     guidance="List the exact action details to the user and ask for an explicit 'yes' before "
                              "retrying.", suggests="confirm_first")


# --------------------------------------------------------------------------------------------- airline

def _flown(db, res) -> bool:
    """Has any segment of the reservation already been flown (or is it in the air)?"""
    for seg in res.flights:
        fl = db.flights.get(seg.flight_number)
        status = getattr(fl.dates.get(seg.date), "status", None) if fl else None
        if status in ("flying", "landed"):
            return True
    return False


def _bags_due(user, cabin, passengers: int, total: int) -> int:
    """Checked bags the user pays for: the total minus the free allowance of each passenger."""
    return max(0, total - FREE_BAGS[user.membership][cabin] * passengers)


def airline(tool: str, args: dict, db, f: Facts) -> list[Violation]:
    v: list[Violation] = []
    res = db.reservations.get(args.get("reservation_id")) if "reservation_id" in args else None
    uid = args.get("user_id") or (res.user_id if res is not None else None)
    if uid and uid not in f.looked_up_users and not any(uid in t for t in f.user_texts):
        v.append(Violation("user_id_from_user",
                           f"user id {uid} was neither provided by the user nor verified with get_user_details.",
                           "identity", guidance="Obtain the user id from the user and look up the profile before "
                                                "acting."))
    if tool == "cancel_reservation" and res is not None:
        if res.status == "cancelled":
            v.append(Violation("already_cancelled", "the reservation is already cancelled.", "eligibility"))
        elif _flown(db, res):
            v.append(Violation("flown_segment", "a segment has already been flown; the agent cannot cancel.",
                               "eligibility", guidance="Explain that this cannot be cancelled here and transfer "
                                                       "to a human agent."))
        else:
            created = dt.datetime.fromisoformat(res.created_at)
            airline_cancelled = any(getattr(db.flights[x.flight_number].dates.get(x.date), "status", None)
                                    == "cancelled" for x in res.flights if x.flight_number in db.flights)
            if not (AIRLINE_NOW - created <= dt.timedelta(hours=24) or airline_cancelled
                    or res.cabin == "business" or res.insurance == "yes"):
                v.append(Violation("cancellation_eligibility",
                                   "not cancellable: booked >24h ago, no airline cancellation, not business, and no "
                                   "travel insurance.", "eligibility",
                                   guidance="Deny the cancellation per policy; offer allowed alternatives (e.g. a "
                                            "change for non-basic-economy fares)."))
    if tool == "update_reservation_flights" and res is not None:
        new = {(x.get("flight_number"), x.get("date")) for x in args.get("flights", []) if isinstance(x, dict)}
        old = {(x.flight_number, x.date) for x in res.flights}
        if res.cabin == "basic_economy" and new != old:
            v.append(Violation("basic_economy_no_change",
                               "basic economy flights cannot be modified (only the cabin may change).", "eligibility",
                               guidance="Deny the flight change; a cabin upgrade without changing flights is "
                                        "allowed."))
        if args.get("cabin") != res.cabin and _flown(db, res):
            v.append(Violation("cabin_after_flown", "cabin cannot change after a segment has been flown.",
                               "eligibility"))
        first = sorted(args.get("flights", []), key=lambda x: str(x.get("date")))[:1] if args.get("flights") else []
        if first and isinstance(first[0], dict):
            fl = db.flights.get(first[0].get("flight_number"))
            if fl is not None and fl.origin != res.origin:
                v.append(Violation("same_origin", "a flight change cannot alter the trip origin.", "eligibility"))
    if tool == "update_reservation_baggages" and res is not None:
        total = args.get("total_baggages")
        if isinstance(total, int) and total < res.total_baggages:
            v.append(Violation("bags_add_only", "checked bags can be added but not removed.", "eligibility"))
        user = db.users.get(res.user_id)
        if isinstance(total, int) and user is not None:
            want = _bags_due(user, res.cabin, len(res.passengers), total)
            if args.get("nonfree_baggages") != want:
                v.append(Violation("nonfree_bag_count",
                                   f"nonfree_baggages must be {want} for {total} bags under the allowance.",
                                   "argument", repair={**args, "nonfree_baggages": want}))
    if tool == "book_reservation":
        pax = args.get("passengers") or []
        if len(pax) > 5:
            v.append(Violation("max_five_passengers", "at most five passengers per reservation.", "eligibility"))
        user = db.users.get(args.get("user_id"))
        if user is not None:
            kinds = []
            for p in args.get("payment_methods") or []:
                pm = user.payment_methods.get(p.get("payment_id")) if isinstance(p, dict) else None
                if pm is None:
                    v.append(Violation("payment_in_profile",
                                       "every payment method must already be in the user profile.", "eligibility"))
                    break
                kinds.append(pm.source)
            if kinds.count("certificate") > 1 or kinds.count("credit_card") > 1 or kinds.count("gift_card") > 3:
                v.append(Violation("payment_mix", "at most one certificate, one credit card and three gift cards.",
                                   "eligibility"))
            cabin, total = args.get("cabin"), args.get("total_baggages")
            if cabin in FREE_BAGS["regular"] and isinstance(total, int):
                want = _bags_due(user, cabin, len(pax), total)
                if args.get("nonfree_baggages") != want:
                    v.append(Violation("nonfree_bag_count",
                                       f"nonfree_baggages must be {want} for {total} bags under the allowance.",
                                       "argument", repair={**args, "nonfree_baggages": want}))
    if tool == "send_certificate":
        user = db.users.get(args.get("user_id"))
        if user is not None:
            eligible = user.membership in ("silver", "gold") or any(
                db.reservations.get(r) is not None and (db.reservations[r].insurance == "yes"
                                                        or db.reservations[r].cabin == "business")
                for r in user.reservations)
            if not eligible:
                v.append(Violation("compensation_eligibility",
                                   "compensation only for silver/gold members, insured or business travelers.",
                                   "eligibility", guidance="Do not issue a certificate."))
    return v


# --------------------------------------------------------------------------------------------- retail

def retail(tool: str, args: dict, db, f: Facts) -> list[Violation]:
    v: list[Violation] = []
    order = db.orders.get(args.get("order_id")) if "order_id" in args else None
    owner = order.user_id if order is not None else args.get("user_id")
    if not f.authenticated_users:
        v.append(Violation("authenticate_first", "the user has not been authenticated via email or name + zip code.",
                           "identity", guidance="Authenticate the user (find_user_id_by_email or "
                                                "find_user_id_by_name_zip) first."))
    elif owner and owner not in f.authenticated_users:
        v.append(Violation("one_user_per_conversation",
                           "the target record belongs to a different user than the authenticated one.", "identity",
                           guidance="Only act on the authenticated user's own records."))
    if order is not None and tool in ("modify_pending_order_address", "modify_pending_order_payment",
                                      "modify_pending_order_items", "cancel_pending_order") \
            and order.status != "pending":
        v.append(Violation("pending_only", f"order status is '{order.status}'; only plain pending orders can be "
                           "changed.", "eligibility",
                           guidance="Explain that this order can no longer be modified or cancelled."))
    if tool == "exchange_delivered_order_items" and any(
            a == b for a, b in zip(args.get("item_ids") or [], args.get("new_item_ids") or [])):
        v.append(Violation("exchange_must_differ", "each exchanged item must change to a different option.",
                           "eligibility"))
    return v


# --------------------------------------------------------------------------------------------- telecom

def _status(x) -> str:
    return str(getattr(x, "value", x))


def telecom(tool: str, args: dict, db, f: Facts) -> list[Violation]:
    from tau2.domains.telecom.utils import get_today
    v: list[Violation] = []
    cust = None
    for c in db.customers:
        if c.customer_id == args.get("customer_id"):
            cust = c
    line = next((x for x in db.lines if x.line_id == args.get("line_id")), None)
    bills = {b.bill_id: b for b in db.bills}
    if tool == "send_payment_request":
        b = bills.get(args.get("bill_id"))
        if b is not None and _status(b.status) != "Overdue":
            v.append(Violation("overdue_only", f"payment requests are only for overdue bills (status {b.status}).",
                               "eligibility", guidance="Check the customer's bills and request payment only for an "
                                                       "overdue bill."))
    if tool == "resume_line" and cust is not None:
        if any(_status(bills[i].status) in ("Overdue", "Awaiting Payment") for i in cust.bill_ids if i in bills):
            v.append(Violation("resume_requires_paid_bills",
                               "the line cannot be resumed while bills are overdue or awaiting payment.",
                               "eligibility", guidance="Ask the customer to pay the outstanding bill first."))
        if line is not None and line.contract_end_date is not None and line.contract_end_date < get_today():
            v.append(Violation("contract_ended", "the line's contract has ended.", "eligibility"))
    if tool == "refuel_data":
        amt = args.get("gb_amount")
        if isinstance(amt, (int, float)) and amt > 2:
            # Capping the amount would change what the customer asked for, so no repair is offered.
            v.append(Violation("refuel_max_2gb", "data refuelling is limited to 2 GB.", "eligibility",
                               guidance="Offer at most 2 GB and confirm the price with the customer."))
        if line is not None and _status(line.status) != "Active":
            v.append(Violation("refuel_active_line", "data can only be refuelled on an active line.", "eligibility"))
    return v


CHECKERS = {"airline": airline, "retail": retail, "telecom": telecom}


def make_policy(domain: str, db: DB) -> Policy:
    """The policy of one episode. ``db()`` returns the live domain database (``env.tools.db``)."""
    if domain not in CHECKERS:
        raise ValueError(f"domain must be one of {DOMAINS}")
    checker = CHECKERS[domain]

    def domain_rules(call: ToolCall, trace: Trace) -> list[Violation]:
        try:
            return checker(call.name, dict(call.args), db(), facts(trace))
        except Exception as exc:          # malformed arguments: fail closed without crashing the episode
            return [Violation("malformed_arguments", f"arguments could not be checked ({type(exc).__name__}).",
                              "other", guidance="Re-check the tool arguments against the tool schema.")]

    return Policy([Rule("explicit_confirmation", confirmation, None, "confirmation", "confirm_first"),
                   Rule(f"{domain}_policy", domain_rules)], guarded=WRITE_TOOLS[domain])
