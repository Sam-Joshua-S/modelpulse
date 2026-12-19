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
}
