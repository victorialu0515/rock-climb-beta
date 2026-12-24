# Hosting on AWS

```
rockclimbbeta.ca ─ Route 53 ─ CloudFront (E3GD0LQXYGQV8U, HTTPS cert in ACM)
                                 ├─ /*      → S3 bucket rockclimbbeta-site (page + example photos, private via OAC)
                                 └─ /api/*  → Lambda function URL → rock-climb-beta (container image in ECR)
EventBridge rule rock-climb-beta-keep-warm: every 5 min → Lambda (keeps one copy loaded)
```

Everything is in **us-east-2** (the certificate is in us-east-1, as CloudFront requires).

## Deploying a change

```bash
colima start                 # or Docker Desktop
./deploy/deploy.sh           # rebuild + push the image, update Lambda, upload the page, warm it up
./deploy/deploy.sh --site    # page-only change (web/ or examples/): no image rebuild
```

## How it fits Lambda

- **Same image everywhere.** The `Dockerfile` adds the [Lambda Web Adapter](https://github.com/awslabs/aws-lambda-web-adapter)
  extension, which turns Lambda invocations into ordinary HTTP requests to the FastAPI server. Outside
  Lambda it does nothing, so `docker run` still works.
- **Cold starts.** The image is ~4.7 GB (mostly PyTorch). The example results are precomputed into
  `examples/results.json` and baked in, so examples are instant. The page calls `/api/warm` when someone
  opens "Your photos". The 5-minute EventBridge ping keeps one container's models loaded (non-HTTP events
  reach `POST /events` through the adapter). The page also retries an upload once if a cold copy times out.
- **Uploads.** Lambda function URLs accept at most 6 MB, so the page shrinks photos to 1920 px before
  sending them (the server works at that size anyway). Holds and pose run one after the other for
  uploads, so both hit the same warm copy.
- **Limits.** 3008 MB memory (this account's cap), 60 s timeout (CloudFront's origin read timeout).
  The account allows 10 concurrent Lambda runs. A warm upload takes ~3 s end to end.
- **Permissions.** The function role only has `AWSLambdaBasicExecutionRole` (logs). The function URL is
  public (`AuthType NONE`, plus `lambda:InvokeFunction` limited to `InvokedViaFunctionUrl`).
- **Cost.** Lambda use sits in the free tier at hobby traffic; ECR keeps the last 2 images (~$0.30/month).
  A $15/month budget alert is set on the account.

## One-time setup (already done)

1. ECR repository `rock-climb-beta` with a keep-last-2 lifecycle rule.
2. IAM role `rock-climb-beta-lambda` with `AWSLambdaBasicExecutionRole`.
3. Lambda `rock-climb-beta`: package type Image, x86_64, 3008 MB, 60 s, function URL with auth NONE.
4. CloudFront: origin `lambda-api` (the function URL, HTTPS only, 60 s read timeout) and a `/api/*`
   behaviour with the managed *CachingDisabled* cache policy and *AllViewerExceptHostHeader* origin
   request policy (a function URL rejects CloudFront's Host header).
5. EventBridge rule `rock-climb-beta-keep-warm`, `rate(5 minutes)`, target the function.
