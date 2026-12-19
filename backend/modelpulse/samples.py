"""Built-in realistic sample datasets for 10-second onboarding."""

from __future__ import annotations

import random

import pandas as pd

SUPPORT_TEMPLATES: dict[str, list[str]] = {
    "billing": [
        "We were double-charged on invoice #{n} for our Team plan this month. Can you refund the extra charge?",
        "Need to update our VAT ID and billing address on our monthly PDF receipts for accounting.",
        "Our annual renewal invoice shows 18 seats but we only have 12 active users in the workspace.",
        "Payment failed on our corporate Visa card even though the limit is clear. Please send a Stripe link.",
        "Can we switch from monthly billing to annual invoicing with Net-30 terms for procurement?",
        "Why did our usage overage fee jump by $140 when API volume stayed flat since Tuesday?",
        "Please resend the tax invoice for Q3 so our finance team can close the books.",
        "We applied the startup discount code at checkout but the full $299 was still billed.",
        "Need a W-9 form and updated receipt showing our company legal entity name.",
        "Our card expired yesterday; where do I update payment details without losing service?",
        "Can you prorate the upgrade to Pro mid-cycle instead of charging a full new month?",
        "I see an unrecognized $49 charge on our bank statement from your billing descriptor.",
        "Finance needs a consolidated invoice covering all three of our regional workspaces.",
        "We downgraded two weeks ago yet the old Enterprise tier amount was still debited.",
        "Please pause automatic renewal while our CFO reviews the vendor budget.",
        "Can we pay our $2,400 annual contract via ACH wire transfer instead of credit card?",
        "The billing portal keeps throwing a 402 error when I try to download last month's receipt.",
        "We added 4 contractors briefly and removed them—will we be billed for those seats next cycle?",
        "Is there an educational or nonprofit pricing tier for small research labs?",
        "Our invoice currency switched to EUR unexpectedly; please lock it back to USD.",
        "We received a dunning email saying the account will suspend even though wire payment cleared.",
        "Could you split the receipt by cost center or add PO number PO-{n} to the PDF?",
        "I need a refund for an accidental Pro seat upgrade clicked by a new intern.",
        "Where can I find the breakdown of storage vs compute charges on last month's bill?",
    ],
    "bug_report": [
        "Exporting the dashboard to CSV crashes with a 500 Internal Server Error whenever a date filter is set.",
        "The Safari desktop UI freezes for 10 seconds when switching between projects in dark mode.",
        "Webhook deliveries are firing twice for every single order_created event since yesterday's deploy.",
        "Uploading a 12MB PDF hangs at 99% and throws 'Unexpected token < in JSON' in the console.",
        "Search bar ignores hyphens so searching for ticket-402 returns zero results even though it exists.",
        "Charts render completely blank on mobile Chrome after rotating the screen to landscape.",
        "API endpoint /v2/reports returns stale cached data for 15 minutes after a record is updated.",
        "Sorting the customer table by revenue puts $900 above $12,000 as if it were alphabetical.",
        "Slack alert notifications stopped arriving right after we enabled the new webhook signing secret.",
        "Saving a workflow with more than 8 steps silently drops the last two steps without an error.",
        "Memory usage spikes to 4GB in the browser tab when leaving the live log viewer open for an hour.",
        "Date picker shifts every selected date back by one day for users in UTC+5:30 timezone.",
        "Bulk delete button stays disabled even after selecting 15 rows with the header checkbox.",
        "OAuth callback loops infinitely when third-party cookies are blocked in Firefox.",
        "Email digests arrive with broken inline images and raw HTML tags in Outlook desktop.",
        "Keyboard shortcut Cmd+K opens two overlapping command palettes that cannot be dismissed.",
        "Importing a UTF-8 CSV with accented customer names corrupts characters into question marks.",
        "Pagination skips row 51 when moving from page 1 to page 2 on the audit log screen.",
        "The Python SDK raises SSLCertVerificationError on Ubuntu 24.04 after upgrading to v1.4.2.",
        "Copy-to-clipboard button copies an empty string instead of the generated API token.",
        "Background sync job gets stuck in 'running' forever if the source spreadsheet has an empty sheet.",
        "Table column resize handle disappears on ultrawide monitors above 2560px.",
        "Filtering by multiple tags uses OR instead of AND, breaking our saved triage views.",
        "PDF report export cuts off the right-most column whenever there are more than 6 metrics.",
    ],
    "feature_request": [
        "Would love native SAML SSO support with Okta so our security team can approve rollout.",
        "Can you add a scheduled weekly PDF digest that emails KPI charts to our executives every Monday?",
        "Please support custom role permissions so contractors can view dashboards without exporting data.",
        "It would be huge if we could connect directly to Snowflake and BigQuery as live data sources.",
        "Adding a dark mode toggle that respects the operating system theme would make late-night ops nicer.",
        "Can we get a Terraform provider so our infra team can manage workspaces and webhooks as code?",
        "Please add Slack slash commands to query live metrics without leaving our incident channel.",
        "Would appreciate an audit log export to S3 in JSONL format for our SOC 2 compliance review.",
        "Could you support multi-language UI localization starting with Spanish, German, and Japanese?",
        "A sandbox staging environment separate from production would let us test rules safely.",
        "Can you add conditional alerts that only fire when error rate stays above 3% for 5 minutes?",
        "Please let us customize the brand logo and colors on shared client-facing status pages.",
        "Supporting GraphQL alongside the REST API would cut our frontend round trips in half.",
        "Would love keyboard navigation (j/k) through the inbox queue for power users.",
        "Can you add a Jira two-way sync so comments on tickets update automatically on both sides?",
        "Please add webhook payload templates so we can send events directly to Microsoft Teams.",
        "It would help to have version history and one-click rollback on saved automation rules.",
        "Can we define custom retention windows per workspace, like auto-purging logs after 30 days?",
        "Would love a Notion integration that embeds live metric cards inside our product specs.",
        "Please add batch CSV upload via API instead of only through the browser drag-and-drop UI.",
        "Supporting Passkeys / WebAuthn for login would let our team retire SMS 2FA.",
        "Could you add an IP allowlist setting at the organization level for enterprise security?",
        "A Chrome extension to clip support context directly into a workspace would save hours.",
        "Can we get usage forecasting alerts before we hit 80% of our monthly API quota?",
    ],
    "account_access": [
        "Locked out of my account after getting a new phone—my authenticator app 2FA codes are gone.",
        "Password reset emails are not arriving in my inbox or spam folder for alex@acme.io.",
        "Our workspace owner left the company; how do we transfer admin ownership to our CTO?",
        "New hire accepted the invite link but gets '403 Forbidden: workspace not found' on login.",
        "Google SSO says 'account already exists with email/password' and refuses to link my profile.",
        "Please unlock my login—too many failed password attempts triggered a 24-hour lockout.",
        "I changed my company email domain from @oldco.com to @newco.com and cannot sign in anymore.",
        "Two of our analysts lost edit permissions after the team role migration last night.",
        "Magic login link expires immediately with 'token already used' before I can even click it.",
        "Can you revoke all active API keys and sessions for a laptop that was stolen at the airport?",
        "My invite link expired after 48 hours; can an admin resend access to the production org?",
        "Trying to enable MFA gives 'Invalid TOTP secret' even though my phone clock is synced.",
        "I have two separate accounts under different emails and need them merged into one workspace.",
        "Why does the mobile app log me out every 20 minutes even when 'Remember device' is checked?",
        "Our Okta SCIM provisioning failed to deactivate a former employee's seat automatically.",
        "Need help recovering backup recovery codes for our shared ops@startup.com login.",
        "Clicking Sign in with GitHub redirects to an empty onboarding screen instead of our org.",
        "My account shows 'suspended pending verification' right after I signed up with a custom domain.",
        "Can you grant temporary read-only access to our external auditor for the next 7 days?",
        "Session keeps expiring with 'CSRF token mismatch' whenever I open two browser tabs.",
        "I accidentally removed myself as workspace admin and now nobody can manage team members.",
        "Login page says invalid credentials right after I successfully updated my password.",
        "Our VPN exit IP seems to be rate-limited on the /login endpoint for the whole office.",
        "Cannot accept the organization invitation because it says my email is bound to another tenant.",
    ],
    "cancellation": [
        "We are consolidating tools this quarter and need to cancel our subscription before the 1st.",
        "Please close our workspace and stop future charges—our startup is pausing operations.",
        "We switched to an internal open-source stack, so we'd like to terminate our Pro plan today.",
        "How do I cancel my account and request full GDPR deletion of all uploaded customer data?",
        "The pricing jump on renewal is outside our seed budget; please cancel at end of billing period.",
        "We only needed the tool for a one-time migration project—please turn off auto-renew now.",
        "Can you confirm our subscription is canceled? I couldn't find the cancel button in settings.",
        "Our team isn't using the platform enough to justify $300/month, so we need to downgrade to free or close.",
        "Please cancel our annual contract renewal; we're giving 30 days written notice per the MSA.",
        "We got acquired and the parent company uses a different vendor—need to wind down our account.",
        "Closing this test workspace permanently; please make sure no further invoices are generated.",
        "We're unhappy with recent downtime and decided to move to a competitor. Cancel effective immediately.",
        "Please export our historical data and then deactivate the organization before next Friday.",
        "Our pilot ended and leadership didn't approve budget for full rollout, so please cancel.",
        "Stop billing our card and close the workspace; we no longer have a use case for this.",
        "I want to opt out of renewal and delete my account along with all stored files.",
        "Budget cuts mean we have to trim SaaS spend—please cancel our Team plan immediately.",
        "We signed up by mistake during a vendor evaluation; please cancel within the 14-day window.",
        "Need written confirmation that auto-renewal is off and our card has been removed.",
        "The missing SSO feature blocked our security review so we have to cancel for now.",
        "Please terminate our paid subscription and archive the workspace at the end of this cycle.",
        "We're shutting down the product line that used your API—go ahead and cancel the plan.",
        "Cancel our subscription ASAP; we tried to do it in-app but the billing page only lets us upgrade.",
        "Leaving the platform because our workflow moved to spreadsheets; please stop all billing.",
    ],
}


def build_saas_support_tickets() -> pd.DataFrame:
    """Build ~124 realistic SaaS support ticket rows with minor realistic imperfections."""
    rows: list[dict[str, str]] = []
    idx = 1001
    for category, templates in SUPPORT_TEMPLATES.items():
        for text in templates:
            rows.append(
                {
                    "ticket_text": text.format(n=idx),
                    "category": category,
                }
            )
            idx += 7

    # Add 3 realistic duplicates and 1 conflicting label so Data Health catches real issues
    rows.append(rows[0].copy())
    rows.append(rows[25].copy())
    rows.append(rows[50].copy())
    rows.append(
        {
            "ticket_text": rows[2]["ticket_text"],
            "category": "cancellation",  # deliberate conflict with billing
        }
    )

    rng = random.Random(42)
    rng.shuffle(rows)
    return pd.DataFrame(rows)


def build_startup_churn_signals() -> pd.DataFrame:
    """Build ~154 realistic B2B SaaS tabular rows for churn risk classification."""
    rng = random.Random(2026)
    tiers = ["starter", "growth", "scale"]
    rows: list[dict[str, object]] = []

    for i in range(150):
        tier = rng.choices(tiers, weights=[0.45, 0.35, 0.20])[0]
        base_spend = {"starter": 99, "growth": 399, "scale": 1299}[tier]
        monthly_spend = round(base_spend * rng.uniform(0.85, 1.45), 2)
        active_seats = rng.randint(2, 6) if tier == "starter" else (
            rng.randint(6, 20) if tier == "growth" else rng.randint(18, 60)
        )

        # Generate risk profile
        profile = rng.choices(["low", "medium", "high"], weights=[0.48, 0.30, 0.22])[0]
        if profile == "low":
            weekly_logins = rng.randint(18, 65)
            support_tickets_30d = rng.randint(0, 2)
            nps_score = rng.randint(8, 10)
            days_since_last_login = rng.randint(0, 4)
            onboarding_completed = 1
        elif profile == "medium":
            weekly_logins = rng.randint(6, 20)
            support_tickets_30d = rng.randint(2, 5)
            nps_score = rng.randint(5, 8)
            days_since_last_login = rng.randint(4, 14)
            onboarding_completed = rng.choices([1, 0], weights=[0.7, 0.3])[0]
        else:
            weekly_logins = rng.randint(0, 7)
            support_tickets_30d = rng.randint(4, 12)
            nps_score = rng.randint(1, 5)
            days_since_last_login = rng.randint(12, 42)
            onboarding_completed = rng.choices([0, 1], weights=[0.75, 0.25])[0]

        rows.append(
            {
                "monthly_spend_usd": monthly_spend,
                "active_seats": active_seats,
                "weekly_logins": weekly_logins,
                "support_tickets_30d": support_tickets_30d,
                "nps_score": None if i in (12, 47, 103) else nps_score,
                "days_since_last_login": days_since_last_login,
                "plan_tier": tier,
                "onboarding_completed": onboarding_completed,
                "churn_risk": profile,
            }
        )

    # Add 4 duplicate rows so Data Health flags them cleanly
    for j in (0, 5, 10, 15):
        rows.append(rows[j].copy())

    return pd.DataFrame(rows)



def build_openai_4o_mini_migration() -> pd.DataFrame:
    """Build 96 OpenAI Chat-JSONL records and parse them through the Chat-JSONL importer."""
    import json

    from modelpulse.ingestion import parse_jsonl

    sys_msg = (
        "Route incoming SaaS enterprise messages into exactly one queue: "
        "refund_request, upgrade_inquiry, technical_outage, or security_compliance."
    )
    groups: dict[str, list[str]] = {
        "refund_request": [
            "We were double-billed $499 on invoice #{n} and need an immediate refund to our corporate card.",
            "Our team canceled last Tuesday but was still charged for the monthly Pro subscription.",
            "Please refund the accidental 10-seat add-on charge from yesterday's checkout.",
            "Finance spotted a duplicate Stripe debit of $199 for workspace #{n}; please reimburse.",
            "We downgraded to Free two weeks ago yet our Visa was still billed $299 today.",
            "Requesting a prorated refund for unused annual seats after our restructuring.",
        ],
        "upgrade_inquiry": [
            "We want to upgrade from Growth to Enterprise for 85 seats with Net-30 annual invoicing.",
            "Can you send a quote for adding dedicated VPC peering and 5M monthly API calls?",
            "Looking to expand our Startup plan to 40 users and unlock custom SLA guarantees.",
            "Our CFO approved moving to an annual Enterprise contract—who handles procurement?",
            "What is the volume discount for 120 seats on the Scale tier paid yearly?",
            "We need higher rate limits and priority support—please quote the Pro-to-Enterprise jump.",
        ],
        "technical_outage": [
            "Production API endpoint /v2/infer is returning 503 Service Unavailable across us-east-1.",
            "All webhook deliveries stopped firing 20 minutes ago and our customer queue is backing up.",
            "Dashboard login is throwing 502 Bad Gateway for every user in our organization.",
            "Severe latency spike: p95 inference jumped from 15ms to 9 seconds since 14:00 UTC.",
            "Database sync pipeline crashed with connection timeout and stalled all batch jobs.",
            "Complete outage on the EU regional cluster—status page still says green but requests fail.",
        ],
        "security_compliance": [
            "Please share your latest SOC 2 Type II report and penetration test summary for vendor review.",
            "Our legal team needs a signed GDPR Data Processing Addendum (DPA) with EU residency.",
            "Do you support HIPAA BAA agreements and customer-managed KMS encryption keys?",
            "Security questionnaire: how long are inference payloads retained and can PII be redacted?",
            "Need ISO 27001 certification documents and subprocessor list before onboarding.",
            "Can we enforce Okta SAML SSO and IP allowlisting across all production workspaces?",
        ],
    }

    lines: list[str] = []
    idx = 200
    for rep in range(4):
        for label, templates in groups.items():
            for tmpl in templates:
                suffix = ["", " Urgent.", " Thanks!", " Please advise."][rep]
                rec = {
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": tmpl.format(n=idx) + suffix},
                        {"role": "assistant", "content": label},
                    ]
                }
                lines.append(json.dumps(rec))
                idx += 3

    rng = random.Random(101)
    rng.shuffle(lines)
    raw = "\n".join(lines).encode("utf-8")
    return parse_jsonl(raw, "openai_4o_mini_finetune.jsonl")


def build_unlabeled_customer_feedback() -> pd.DataFrame:
    """Build 36 raw unlabeled customer notes (only 'text' column) for Auto-Label Studio."""
    notes = [
        "We were double-charged on our Visa card for the March invoice and need a refund.",
        "The CSV export crashes with a 500 Internal Server Error whenever a date filter is applied.",
        "Would love native Okta SAML SSO support so our security team can approve rollout.",
        "Locked out of my account after switching phones and losing 2FA authenticator codes.",
        "Please resend the Q3 VAT tax receipt PDF for our accounting close.",
        "Charts render completely blank on mobile Chrome when rotating to landscape.",
        "Can you add a scheduled weekly PDF KPI digest emailed every Monday morning?",
        "Password reset emails are not arriving in my inbox or spam folder.",
        "Need to update our billing address and add PO number PO-8821 to invoices.",
        "Webhook deliveries are firing twice for every order_created event since yesterday.",
        "Supporting Terraform provider management for workspaces would save our infra team hours.",
        "New hire accepted the invite link but gets 403 Forbidden on login.",
        "Payment failed on our corporate card even though the credit limit is clear.",
        "Safari freezes for 10 seconds whenever switching projects in dark mode.",
        "Please add Slack slash commands to query live model drift metrics.",
        "Our workspace owner left the company and we need to transfer admin ownership.",
        "Why did our usage overage fee jump by $140 when API traffic stayed flat?",
        "Pagination skips row 51 when moving from page 1 to page 2 on the audit log.",
        "It would be huge if we could connect directly to Snowflake and BigQuery.",
        "Magic login link expires immediately with token already used before clicking.",
        "Can we switch from monthly credit card billing to annual Net-30 invoicing?",
        "Uploading a 12MB PDF hangs at 99% and throws a JSON parse error in the console.",
        "Would appreciate an audit log export to S3 in JSONL format for SOC 2.",
        "Two analysts lost edit permissions after the team role migration last night.",
        "We applied the startup discount code at checkout but full $299 was billed.",
        "Date picker shifts every selected date back by one day for UTC+5:30 users.",
        "Can we customize the brand logo and colors on client-facing status pages?",
        "Can you revoke all active API keys for a laptop stolen at the airport?",
        "Need a W-9 form and updated receipt showing our new legal entity name.",
        "Bulk delete button stays disabled even after selecting 15 rows.",
        "Adding a dark mode toggle that respects OS theme would make ops much nicer.",
        "Google SSO says account already exists with email/password and refuses to link.",
        "Please prorate our mid-cycle upgrade to Pro instead of billing a full month.",
        "Memory usage spikes to 4GB when leaving the live telemetry log open for an hour.",
        "A sandbox staging environment separate from production would let us test safely.",
        "My invite link expired after 48 hours; please resend access to production.",
    ]
    return pd.DataFrame([{"text": n} for n in notes])


def build_invoice_json_extraction() -> pd.DataFrame:
    """Build 60 realistic invoice/receipt snippets mapped to schema-validated JSON targets."""
    import json

    vendors = [
        ("Stripe", "payments"),
        ("AWS", "cloud"),
        ("Vercel", "cloud"),
        ("Datadog", "observability"),
        ("Figma", "design"),
        ("Linear", "productivity"),
    ]
    currencies = [("$", "USD"), ("€", "EUR"), ("£", "GBP")]
    templates = [
        "Invoice from {vendor} on {date} for {sym}{amt} ({cur}) — monthly {cat} subscription.",
        "Receipt #{n}: Paid {vendor} {sym}{amt} {cur} for {cat} usage billed {date}.",
        "{vendor} statement ({date}): Total due {sym}{amt} {cur} covering {cat} seats.",
    ]
    rng = random.Random(303)
    rows: list[dict[str, str]] = []
    for i in range(60):
        vendor, cat = vendors[i % len(vendors)]
        sym, cur = currencies[i % len(currencies)]
        amt = round(rng.uniform(29.0, 1490.0), 2)
        month = (i % 12) + 1
        day = (i % 27) + 1
        date = f"2026-{month:02d}-{day:02d}"
        tmpl = templates[i % len(templates)]
        text = tmpl.format(vendor=vendor, date=date, sym=sym, amt=f"{amt:.2f}", cur=cur, cat=cat, n=5000 + i)
        target_obj = {
            "vendor": vendor,
            "amount": amt,
            "currency": cur,
            "category": cat,
        }
        rows.append({"document_text": text, "extracted_json": json.dumps(target_obj, sort_keys=True)})
    return pd.DataFrame(rows)


SAMPLE_REGISTRY = {
    "saas-support-tickets": {
        "name": "SaaS Support Tickets",
        "filename": "saas-support-tickets.csv",
        "description": (
            "124 real-world SaaS customer tickets across 5 queues "
            "(billing, bug_report, feature_request, account_access, cancellation)."
        ),
        "target_column": "category",
        "task_type": "text_classification",
        "builder": build_saas_support_tickets,
    },
    "startup-churn-signals": {
        "name": "Startup Churn Signals",
        "filename": "startup-churn-signals.csv",
        "description": (
            "154 B2B SaaS account snapshots with usage, billing, and NPS signals "
            "to predict low/medium/high churn risk."
        ),
        "target_column": "churn_risk",
        "task_type": "tabular_classification",
        "builder": build_startup_churn_signals,
    },
    "openai-4o-mini-migration": {
        "name": "OpenAI 4o-mini Migration (Chat JSONL)",
        "filename": "openai_4o_mini_finetune.jsonl",
        "description": (
            "96 OpenAI Chat-JSONL fine-tune records flattened automatically so displaced "
            "gpt-4o-mini users can benchmark a fast, zero-GPU open replacement."
        ),
        "target_column": "target",
        "task_type": "text_classification",
        "builder": build_openai_4o_mini_migration,
    },
    "unlabeled-customer-feedback": {
        "name": "Unlabeled Raw Customer Notes",
        "filename": "raw_customer_notes.txt",
        "description": (
            "36 completely unlabeled customer notes to test Auto-Labeling + "
            "Keyboard Rapid Human Review Studio in 10 seconds."
        ),
        "target_column": None,
        "task_type": None,
        "builder": build_unlabeled_customer_feedback,
    },
    "invoice-json-extraction": {
        "name": "Invoice Structured JSON Extraction",
        "filename": "invoices_extraction.jsonl",
        "description": (
            "60 raw invoice snippets mapped to schema-validated JSON "
            "(vendor, amount, currency, category) scored by Field-F1 & Exact Match."
        ),
        "target_column": "extracted_json",
        "task_type": "json_extraction",
        "builder": build_invoice_json_extraction,
    },
}
