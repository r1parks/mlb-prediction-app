# Deployment & Operations Runbook (`mlb.bobparks.info`)

This guide covers provisioning Cloudflare DNS, R2, Cloudflare Pages, and GitHub Actions for `https://mlb.bobparks.info` (frontend) and `https://mlb-data.bobparks.info` (R2 data origin), assuming `bobparks.info` is registered with Squarespace.

---

## 1. Delegate `bobparks.info` DNS to Cloudflare (Keep Registration at Squarespace)

Cloudflare R2 Custom Domains (`mlb-data.bobparks.info`) require `bobparks.info` to be an **Active** DNS zone in Cloudflare. You do **not** need to transfer domain registration or billing away from Squarespace.

1. Sign in to [Cloudflare Dashboard](https://dash.cloudflare.com/) (Free plan) → **Add a domain** → enter `bobparks.info` → select **Free**.
2. **Audit imported DNS records carefully** before changing nameservers:
   - Compare every record Cloudflare scanned against Squarespace → **Domains** → `bobparks.info` → **DNS** → **DNS Settings**.
   - Make sure any existing website `A`/`CNAME` records and email `MX`/`TXT`/`SPF`/`DKIM` records are copied identically into Cloudflare (keep existing third-party web/mail records **DNS only / grey cloud** initially so nothing changes).
   - *Note:* If you currently use Squarespace's built-in email forwarding, it stops working once nameservers move; replace it with Cloudflare's free **Email Routing** if needed.
3. In Squarespace → **Domains** → `bobparks.info` → **DNS** → **Domain Nameservers**:
   - Disable **DNSSEC** first if enabled.
   - Choose **Use custom nameservers** and enter the two Cloudflare nameservers shown in your Cloudflare dashboard (e.g. `*.ns.cloudflare.com`), then save.
4. Wait for Cloudflare to mark `bobparks.info` as **Active** (typically 5–30 minutes; occasionally up to 24 hours).

---

## 2. Provision Cloudflare R2 Bucket (`mlb-data.bobparks.info`)

1. In Cloudflare Dashboard → **R2 Object Storage** → **Create bucket**:
   - Bucket name: `mlb-prediction-data` (or any name; record it as `R2_BUCKET`).
   - Location: Automatic (or WNAM/ENAM).
2. **Bind custom domain:**
   - Open bucket → **Settings** → **Public access** → **Custom Domains** → **Connect Domain**.
   - Enter `mlb-data.bobparks.info` → **Continue** → **Connect Domain**.
   - Cloudflare automatically creates the DNS record and provisions free Universal SSL (single-level subdomain).
   - Leave the `r2.dev` public dev URL disabled.
3. **Configure CORS policy:**
   - Bucket → **Settings** → **CORS Policy** → **Add CORS policy** and paste:

```json
[
  {
    "AllowedOrigins": [
      "https://mlb.bobparks.info",
      "http://localhost:5173",
      "http://127.0.0.1:5173"
    ],
    "AllowedMethods": ["GET", "HEAD"],
    "AllowedHeaders": ["Accept", "Content-Type"],
    "ExposeHeaders": ["ETag", "Cache-Control"],
    "MaxAgeSeconds": 3600
  }
]
```

4. **Create an R2 S3 API token:**
   - Cloudflare Dashboard → **R2 Object Storage** → **Manage R2 API Tokens** → **Create API Token**.
   - Permissions: **Object Read & Write**, scoped strictly to your `mlb-prediction-data` bucket.
   - Save the three values shown once:
     - **Account ID** (from the R2 Overview right sidebar / endpoint URL) → `R2_ACCOUNT_ID`
     - **Access Key ID** → `R2_ACCESS_KEY_ID`
     - **Secret Access Key** → `R2_SECRET_ACCESS_KEY`

---

## 3. Seed R2 with Verified 2021–2026 Archives & 2026 Backfill

From your local machine (where `data/archive/` and `data/snapshots/` already exist from Steps 2 & 6):

```bash
git pull origin main
source .venv/bin/activate
pip install -e ".[dev]"   # installs boto3

export R2_ACCOUNT_ID="<your-cloudflare-account-id>"
export R2_BUCKET="mlb-prediction-data"
export R2_ACCESS_KEY_ID="<your-r2-access-key-id>"
export R2_SECRET_ACCESS_KEY="<your-r2-secret-access-key>"

# Optional dry run first
python3 scripts/seed_r2.py --source-dir data --dry-run

# Upload archives & dated snapshots in parallel, then snapshots/index.json LAST
python3 scripts/seed_r2.py --source-dir data
```

Verify the public CDN endpoint responds with JSON and CORS headers:

```bash
curl -sI -H "Origin: https://mlb.bobparks.info" https://mlb-data.bobparks.info/snapshots/index.json
```

Confirm HTTP `200`, `content-type: application/json`, `cache-control: public, max-age=300`, and `access-control-allow-origin: https://mlb.bobparks.info`.

---

## 4. Deploy Static Frontend on Cloudflare Workers Static Assets (`mlb.bobparks.info`)

Cloudflare serves static SPAs directly via **Workers & Pages → + Create application** using [`web/wrangler.jsonc`](../web/wrangler.jsonc) (`assets.directory = "./dist"`, `not_found_handling = "single-page-application"`). Static asset requests are free and unlimited, and SPA fallback returns HTTP 200 for direct visits and refreshes on `/historical?date=2026-07-01`.

1. Cloudflare Dashboard → **Workers & Pages** → **+ Create application** → **Import a repository** → select `r1parks/mlb-prediction-app`.
2. Build & deploy configuration:
   - **Project name:** `mlb-prediction-app` (matches `web/wrangler.jsonc`)
   - **Build command:** `npm run build`
   - **Deploy command:** `npx wrangler deploy`
   - **Advanced settings → Path:** `web`
3. **Build variables (Environment variables):**
   - `VITE_DATA_BASE_URL` = `https://mlb-data.bobparks.info`
   - `NODE_VERSION` = `22`
4. Click **Deploy**.
5. **Bind custom domain:**
   - Open the deployed `mlb-prediction-app` project → **Settings** → **Domains & Routes** → **+ Add** → **Custom domain** → enter `mlb.bobparks.info` → **Add domain** (Cloudflare automatically adds the DNS record and provisions free SSL in your `bobparks.info` zone).

---

## 5. Configure GitHub Actions Secrets & Test Dispatch

1. In GitHub → `r1parks/mlb-prediction-app` → **Settings** → **Secrets and variables** → **Actions** → **New repository secret**, add:
   - `R2_ACCOUNT_ID`
   - `R2_BUCKET` (e.g. `mlb-prediction-data`)
   - `R2_ACCESS_KEY_ID`
   - `R2_SECRET_ACCESS_KEY`
2. Go to **Actions** → **Daily MLB Prediction Publish** → **Run workflow** (leave `mode: daily` and all optional inputs blank) and confirm it exits green (in winter after 2026 is seeded, it exercises the offseason no-op guard cleanly without duplicating dates).
3. Ensure GitHub Actions email failure notifications are enabled in GitHub **Settings → Notifications → Actions** so any failed daily run alerts you immediately.
